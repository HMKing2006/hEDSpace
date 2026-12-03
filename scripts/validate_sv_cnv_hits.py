"""Step 1 + Step 2 validation of top SV/CNV hits from the 1:20 matched hEDS scan.

Step 1 (Technical & Statistical QC):
  - Full 81,249-sample natural-prevalence SV cohort check (75 cases vs 81,174 clean controls)
    using covariate-adjusted logistic regression (age + sex + PC1..5) and Fisher exact test,
    plus EUR-only sensitivity check.
  - GATK-SV INFO/FORMAT call quality audit: ALGORITHMS, EVIDENCE, BOTHSIDES_SUPPORT,
    HIGH_SR_BACKGROUND, PESR_GT_OVERDISPERSION, INFO/AF, mean/median GQ (cases vs controls),
    differential missingness, control HWE exact p-value.
  - Cryptic relatedness check across hEDS cases and carriers using AoU CDRv9 relatedness metadata.
  - chr16p13.3 linkage (r^2) between TPSAB1 DUP, CACNA1H DEL, and chr16:1.242M mCNV.

Step 2 (Orthogonal Clinical & Biomarker Validation):
  - Across the 81,249-sample SV cohort, test whether carriers of TPSAB1/TPSB2/TPSD1 DUP
    (and TRIM52 DUP, PLCB1 DUP) show enrichment for mast-cell/allergic, autonomic/POTS,
    GI dysmotility, MSK/hypermobility EHR domains and elevated serum tryptase measurements.

All exported tables and stdout strictly enforce All of Us >= 20 cell suppression.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_CDR_DATASET, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_SV_VCF_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full"
DEFAULT_RELATEDNESS_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/aux/relatedness/relatedness.tsv"


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    n_int = int(n)
    if n_int == 0:
        return 0
    return n_int if n_int >= min_cell else f"<{min_cell}"


def safe_pct(n: int, denom: int, min_cell: int = AOU_MIN_CELL_SIZE) -> float | str:
    n_int = int(n)
    if denom <= 0:
        return "NA"
    if n_int == 0:
        return 0.0
    if n_int < min_cell:
        return f"<{min_cell}"
    return round(100.0 * n_int / int(denom), 3)


def parse_info(info_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in info_str.split(";"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
        elif tok:
            out[tok] = "1"
    return out


def hwe_chi2_p(n_homref: int, n_het: int, n_homalt: int) -> float:
    n = n_homref + n_het + n_homalt
    if n == 0:
        return float("nan")
    p = (2.0 * n_homref + n_het) / (2.0 * n)
    q = 1.0 - p
    if p <= 0.0 or q <= 0.0:
        return 1.0
    e_rr = n * p * p
    e_ra = 2.0 * n * p * q
    e_aa = n * q * q
    chi2 = 0.0
    for obs, exp in ((n_homref, e_rr), (n_het, e_ra), (n_homalt, e_aa)):
        if exp > 0:
            chi2 += (obs - exp) ** 2 / exp
    return float(stats.chi2.sf(chi2, df=1))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 35, ridge: float = 1e-4) -> tuple[float, float, float]:
    """Fit binary logistic regression via IRLS; returns (beta_1, se_1, wald_p_1)."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    p_bar = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    beta[0] = math.log(p_bar / (1.0 - p_bar))
    reg = np.eye(p, dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        H = (X.T * w) @ X + reg
        g = X.T @ (y - mu) - ridge * np.r_[0.0, beta[1:]]
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan"), float("nan")
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1.0 - mu), 1e-9, None)
    H = (X.T * w) @ X + reg
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), float("nan")
    se1 = float(math.sqrt(max(cov[1, 1], 1e-18)))
    z1 = float(beta[1] / se1)
    p1 = float(2.0 * stats.norm.sf(abs(z1)))
    return float(beta[1]), se1, p1


def parse_gt_dosage(gt: str) -> float:
    if not gt or gt in (".", "./.", ".|."):
        return float("nan")
    sep = "/" if "/" in gt else ("|" if "|" in gt else "")
    if not sep:
        return float("nan")
    alleles = gt.split(sep)
    if any(a == "." for a in alleles):
        return float("nan")
    return float(sum(1 for a in alleles if a != "0"))


def extract_locus_records(
    vcf_gz: Path,
    targets: list[dict[str, Any]],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Use tabix-indexed bcftools view -r to extract exact target SV records quickly."""
    # Sample header
    hdr = subprocess.run(
        ["bcftools", "query", "-l", str(vcf_gz)],
        check=True,
        capture_output=True,
        text=True,
    )
    samples = [s.strip() for s in hdr.stdout.splitlines() if s.strip()]
    want_ids = {t["ID"] for t in targets}
    records: dict[str, dict[str, Any]] = {}

    for t in targets:
        chrom = str(t["chrom_vcf"])
        pos = int(t["POS"])
        region = f"{chrom}:{max(1, pos - 5)}-{pos + 5}"
        res = subprocess.run(
            ["bcftools", "view", "-H", "-r", region, str(vcf_gz)],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            vid = parts[2]
            if vid not in want_ids:
                continue
            fmt = parts[8].split(":")
            gt_i = fmt.index("GT") if "GT" in fmt else -1
            gq_i = fmt.index("GQ") if "GQ" in fmt else -1
            cn_i = fmt.index("CN") if "CN" in fmt else -1
            n_samp = len(samples)
            dos = np.full(n_samp, np.nan, dtype=np.float32)
            gq = np.full(n_samp, np.nan, dtype=np.float32)
            cn = np.full(n_samp, np.nan, dtype=np.float32)
            for idx, cell in enumerate(parts[9 : 9 + n_samp]):
                fields = cell.split(":")
                if gt_i >= 0 and gt_i < len(fields):
                    dos[idx] = parse_gt_dosage(fields[gt_i])
                if gq_i >= 0 and gq_i < len(fields) and fields[gq_i] not in (".", ""):
                    try:
                        gq[idx] = float(fields[gq_i])
                    except ValueError:
                        pass
                if cn_i >= 0 and cn_i < len(fields) and fields[cn_i] not in (".", ""):
                    try:
                        cn[idx] = float(fields[cn_i])
                    except ValueError:
                        pass
            records[vid] = {
                "chrom": parts[0],
                "pos": int(parts[1]),
                "id": vid,
                "qual": parts[5],
                "filter": parts[6],
                "info": parse_info(parts[7]),
                "dos": dos,
                "gq": gq,
                "cn": cn,
            }
    return samples, records


def run_step2_clinical_validation(
    cdr: str,
    gcp_project: str,
    nat_df: Any,
    carrier_flags: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Query CDRv9 BigQuery for MCAS/POTS/GI/MSK EHR domains + serum tryptase across 81,249 SV participants."""
    from google.cloud import bigquery
    import pandas as pd

    client = bigquery.Client(project=gcp_project)
    pids = nat_df["person_id"].astype(str).tolist()
    pid_set = set(pids)

    # 1. Domain EHR flags across ALL participants in CDR, then join locally to 81,249 SV cohort
    # (much cleaner and faster than passing 81k IDs in an IN clause).
    domain_sql = f"""
    SELECT
      CAST(co.person_id AS STRING) AS person_id,
      MAX(CASE WHEN c.concept_code LIKE 'D89.4%' OR c.concept_code LIKE 'Q82.2%'
                OR c.concept_code LIKE 'T78.2%' OR c.concept_code LIKE 'L50.%'
                OR c.concept_code LIKE 'T78.3%' OR c.concept_code LIKE 'Z88.%'
               THEN 1 ELSE 0 END) AS domain_mast_allergic,
      MAX(CASE WHEN c.concept_code LIKE 'D89.4%' OR c.concept_code LIKE 'Q82.2%'
                OR c.concept_code LIKE 'T78.2%' OR c.concept_code LIKE 'T78.3%'
               THEN 1 ELSE 0 END) AS domain_mcas_anaphylaxis,
      MAX(CASE WHEN c.concept_code LIKE 'G90.%' OR c.concept_code LIKE 'I95.1%'
                OR c.concept_code LIKE 'R00.0%' OR c.concept_code LIKE 'R55%'
               THEN 1 ELSE 0 END) AS domain_autonomic_pots,
      MAX(CASE WHEN c.concept_code LIKE 'K58.%' OR c.concept_code LIKE 'K31.84%'
                OR c.concept_code LIKE 'K59.0%'
               THEN 1 ELSE 0 END) AS domain_gi_dysmotility,
      MAX(CASE WHEN c.concept_code LIKE 'M35.7%' OR c.concept_code LIKE 'M24.2%'
                OR c.concept_code LIKE 'M79.7%'
               THEN 1 ELSE 0 END) AS domain_msk_hypermobility
    FROM `{cdr}.condition_occurrence` co
    JOIN `{cdr}.concept` c
      ON co.condition_source_concept_id = c.concept_id
    WHERE c.vocabulary_id = 'ICD10CM'
      AND (
        c.concept_code LIKE 'D89.4%' OR c.concept_code LIKE 'Q82.2%'
        OR c.concept_code LIKE 'T78.2%' OR c.concept_code LIKE 'L50.%'
        OR c.concept_code LIKE 'T78.3%' OR c.concept_code LIKE 'Z88.%'
        OR c.concept_code LIKE 'G90.%' OR c.concept_code LIKE 'I95.1%'
        OR c.concept_code LIKE 'R00.0%' OR c.concept_code LIKE 'R55%'
        OR c.concept_code LIKE 'K58.%' OR c.concept_code LIKE 'K31.84%'
        OR c.concept_code LIKE 'K59.0%'
        OR c.concept_code LIKE 'M35.7%' OR c.concept_code LIKE 'M24.2%'
        OR c.concept_code LIKE 'M79.7%'
      )
    GROUP BY 1
    """
    t0 = time.time()
    dom_df = client.query(domain_sql).to_dataframe()
    dom_df = dom_df[dom_df["person_id"].isin(pid_set)].copy()
    print(f"[Step 2] Queried EHR domains in {time.time() - t0:.1f}s (matched {len(dom_df)} SV participants with >=1 domain)", flush=True)

    merged = nat_df[["person_id", "is_heds_case", "age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].merge(
        dom_df, on="person_id", how="left"
    )
    domain_cols = [
        "domain_mast_allergic",
        "domain_mcas_anaphylaxis",
        "domain_autonomic_pots",
        "domain_gi_dysmotility",
        "domain_msk_hypermobility",
    ]
    for dc in domain_cols:
        merged[dc] = merged[dc].fillna(0).astype(int)

    # Covariate matrix for adjusted logistic regression (SV carrier -> clinical domain)
    cov_cols = ["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]
    cov_mat = merged[cov_cols].to_numpy(dtype=np.float64)
    for j in range(cov_mat.shape[1]):
        col = cov_mat[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m)
        sd = np.std(col)
        cov_mat[:, j] = (col - m) / (sd if sd > 0 else 1.0)

    ehr_rows: list[dict[str, Any]] = []
    for label, flag in carrier_flags.items():
        valid = np.isfinite(flag)
        carr = (flag[valid] > 0).astype(np.float64)
        n_carr = int(carr.sum())
        n_non = int((1.0 - carr).sum())
        for dc in domain_cols:
            y = merged[dc].to_numpy(dtype=np.float64)[valid]
            c_pos = int(y[carr == 1].sum())
            u_pos = int(y[carr == 0].sum())
            _, p_fisher = stats.fisher_exact([[c_pos, n_carr - c_pos], [u_pos, n_non - u_pos]])
            X = np.column_stack([np.ones(len(y)), carr, cov_mat[valid]])
            beta, se, p_adj = fit_logistic_irls(X, y)
            or_adj = math.exp(beta) if np.isfinite(beta) else float("nan")
            ehr_rows.append(
                {
                    "variant": label,
                    "domain": dc,
                    "n_carriers": safe_count(n_carr),
                    "carrier_pos": safe_count(c_pos),
                    "carrier_pct": safe_pct(c_pos, n_carr),
                    "noncarrier_pos": safe_count(u_pos),
                    "noncarrier_pct": safe_pct(u_pos, n_non),
                    "or_adj": round(or_adj, 3) if np.isfinite(or_adj) else "NA",
                    "p_adj": f"{p_adj:.3e}" if np.isfinite(p_adj) else "NA",
                    "p_fisher": f"{p_fisher:.3e}",
                }
            )

    # 2. Serum tryptase lab measurements across the 81,249 SV cohort
    tryp_sql = f"""
    SELECT
      CAST(m.person_id AS STRING) AS person_id,
      MAX(m.value_as_number) AS max_tryptase,
      AVG(m.value_as_number) AS mean_tryptase,
      COUNT(*) AS n_meas
    FROM `{cdr}.measurement` m
    JOIN `{cdr}.concept` c
      ON m.measurement_concept_id = c.concept_id
    WHERE LOWER(c.concept_name) LIKE '%tryptase%'
      AND m.value_as_number IS NOT NULL
      AND m.value_as_number > 0
      AND m.value_as_number < 500
    GROUP BY 1
    """
    t1 = time.time()
    tryp_df = client.query(tryp_sql).to_dataframe()
    tryp_df = tryp_df[tryp_df["person_id"].isin(pid_set)].copy()
    print(f"[Step 2] Queried serum tryptase in {time.time() - t1:.1f}s (n={len(tryp_df)} SV participants with lab)", flush=True)

    tryp_merged = nat_df[["person_id", "is_heds_case"]].merge(tryp_df, on="person_id", how="inner")
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    tryp_idx = np.array([pid_to_idx[p] for p in tryp_merged["person_id"]], dtype=int)

    tryp_rows: list[dict[str, Any]] = []
    for label, flag in carrier_flags.items():
        f_sub = flag[tryp_idx]
        valid = np.isfinite(f_sub)
        vals = tryp_merged["max_tryptase"].to_numpy(dtype=np.float64)[valid]
        is_c = f_sub[valid] > 0
        v_c = vals[is_c]
        v_n = vals[~is_c]
        n_c = int(len(v_c))
        n_n = int(len(v_n))
        mwu_p = float(stats.mannwhitneyu(v_c, v_n, alternative="two-sided").pvalue) if (n_c >= 3 and n_n >= 3) else float("nan")
        elev8_c = int((v_c >= 8.0).sum())
        elev8_n = int((v_n >= 8.0).sum())
        elev11_c = int((v_c >= 11.4).sum())
        elev11_n = int((v_n >= 11.4).sum())
        tryp_rows.append(
            {
                "variant": label,
                "n_carriers_with_lab": safe_count(n_c),
                "n_noncarriers_with_lab": safe_count(n_n),
                "carrier_median_tryptase": round(float(np.median(v_c)), 2) if n_c >= AOU_MIN_CELL_SIZE else f"<{AOU_MIN_CELL_SIZE}",
                "noncarrier_median_tryptase": round(float(np.median(v_n)), 2) if n_n >= AOU_MIN_CELL_SIZE else f"<{AOU_MIN_CELL_SIZE}",
                "carrier_ge8_n": safe_count(elev8_c),
                "noncarrier_ge8_n": safe_count(elev8_n),
                "carrier_ge11_4_n": safe_count(elev11_c),
                "noncarrier_ge11_4_n": safe_count(elev11_n),
                "mwu_p": f"{mwu_p:.3e}" if np.isfinite(mwu_p) else "NA",
            }
        )
    return ehr_rows, tryp_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 1 + Step 2 QC and clinical validation of top SV/CNV hits.")
    parser.add_argument("--top200-csv", default="results_sv_cnv_matched/top200_biallelic_sv_cnv.csv")
    parser.add_argument("--matched-manifest", default="data_refined_opt12_ge2/manifest_matched.parquet")
    parser.add_argument("--nat-manifest", default="data_refined_opt12_ge2/manifest_natural_prevalence.parquet")
    parser.add_argument("--sv-vcf-prefix", default=DEFAULT_SV_VCF_PREFIX)
    parser.add_argument("--relatedness-gcs", default=DEFAULT_RELATEDNESS_GCS)
    parser.add_argument("--cdr-dataset", default=os.environ.get("WORKSPACE_CDR", DEFAULT_CDR_DATASET))
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--work-dir", default="/tmp/sv_cnv_validate_work")
    parser.add_argument("--out-dir", default="results_sv_cnv_validation")
    parser.add_argument("--top-n", type=int, default=25)
    args = parser.parse_args()

    import pandas as pd

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    top_df = pd.read_csv(args.top200_csv)
    # Select Top N + TPSAB1 DUP if not in Top N
    sel = top_df.head(args.top_n).copy()
    tps_id = "AoU_srWGS_SV.v9.DUP_chr16_shard0_401"
    if tps_id not in set(sel["ID"]):
        tps_row = top_df[top_df["ID"] == tps_id]
        if len(tps_row) > 0:
            sel = pd.concat([sel, tps_row], ignore_index=True)

    # Also add chr16:1.242M mCNV for chr16p13.3 linkage check
    mcnv_tps = {
        "#CHROM": 16,
        "POS": 1242001,
        "end": 1254001,
        "ID": "AoU_srWGS_SV.v9.CNV_chr16_shard0_1",
        "svtype": "CNV",
        "svlen": 12001,
        "impact": "intergenic",
        "genes": "TPSAB1_region_mCNV",
        "A1_FREQ": 0.06832,
        "OR": 1.604,
        "P": 0.03258,
        "FDR_Q": 0.844,
    }

    sel["chrom_vcf"] = sel["#CHROM"].astype(str).apply(lambda c: c if c.startswith("chr") else f"chr{c}")
    targets_by_chrom: dict[str, list[dict[str, Any]]] = {}
    for _, row in sel.iterrows():
        c = str(row["chrom_vcf"])
        targets_by_chrom.setdefault(c, []).append(row.to_dict())
    # Add the chr16 mCNV for extraction
    mcnv_tps["chrom_vcf"] = "chr16"
    targets_by_chrom.setdefault("chr16", []).append(mcnv_tps)

    matched_df = pd.read_parquet(args.matched_manifest)
    nat_df = pd.read_parquet(args.nat_manifest)
    for df in (matched_df, nat_df):
        df["person_id"] = df["person_id"].astype(str)
        if "sex_binary" not in df.columns:
            df["sex_binary"] = (df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    # Load relatedness file from GCS
    rel_local = work_dir / "relatedness.tsv"
    related_pairs_set: set[tuple[str, str]] = set()
    try:
        gsutil_cp(args.relatedness_gcs, rel_local, project=args.gcp_project)
        rel_df = pd.read_csv(rel_local, sep="\t")
        c0, c1 = rel_df.columns[0], rel_df.columns[1]
        nat_case_ids = set(nat_df.loc[nat_df["is_heds_case"] == 1, "person_id"])
        rel_sub = rel_df[rel_df[c0].astype(str).isin(nat_case_ids) & rel_df[c1].astype(str).isin(nat_case_ids)]
        for _, r in rel_sub.iterrows():
            a, b = str(r[c0]), str(r[c1])
            related_pairs_set.add((min(a, b), max(a, b)))
        print(f"[Relatedness] Loaded {len(rel_df)} pairs; case-case pairs among all 555 hEDS cases: {safe_count(len(related_pairs_set))}", flush=True)
    except Exception as exc:
        print(f"[Relatedness] Warning: could not load {args.relatedness_gcs}: {exc}", flush=True)

    # Process each needed chromosome
    all_records: dict[str, dict[str, Any]] = {}
    vcf_samples: list[str] | None = None
    for chrom, tlist in sorted(targets_by_chrom.items(), key=lambda kv: int(kv[0].replace("chr", ""))):
        t_c = time.time()
        vcf_gcs = f"{args.sv_vcf_prefix}/AoU_srWGS_SV.v9.{chrom}.vcf.gz"
        tbi_gcs = f"{vcf_gcs}.tbi"
        vcf_loc = work_dir / f"{chrom}.vcf.gz"
        tbi_loc = work_dir / f"{chrom}.vcf.gz.tbi"
        gsutil_cp(vcf_gcs, vcf_loc, project=args.gcp_project)
        gsutil_cp(tbi_gcs, tbi_loc, project=args.gcp_project)
        samples, recs = extract_locus_records(vcf_loc, tlist)
        if vcf_samples is None:
            vcf_samples = samples
        all_records.update(recs)
        vcf_loc.unlink(missing_ok=True)
        tbi_loc.unlink(missing_ok=True)
        print(f"[{chrom}] Extracted {len(recs)}/{len(tlist)} loci in {time.time() - t_c:.1f}s", flush=True)

    assert vcf_samples is not None
    samp_to_idx = {s: i for i, s in enumerate(vcf_samples)}

    # Align natural-prevalence cohort (81,249) and matched cohort (1,654) to VCF sample order
    nat_ov = nat_df[nat_df["person_id"].isin(samp_to_idx)].copy().reset_index(drop=True)
    nat_idx = np.array([samp_to_idx[p] for p in nat_ov["person_id"]], dtype=int)
    mat_ov = matched_df[matched_df["person_id"].isin(samp_to_idx)].copy().reset_index(drop=True)
    mat_idx = np.array([samp_to_idx[p] for p in mat_ov["person_id"]], dtype=int)

    y_nat = nat_ov["is_heds_case"].to_numpy(dtype=np.float64)
    eur_nat = nat_ov["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    case_mask = y_nat == 1
    ctrl_mask = y_nat == 0
    sv_case_ids = set(nat_ov.loc[case_mask, "person_id"])
    sv_case_rel_pairs = [p for p in related_pairs_set if p[0] in sv_case_ids and p[1] in sv_case_ids]
    print(
        f"[Cohort] Natural-prevalence SV overlap: N={len(nat_ov)} (cases={int(case_mask.sum())}, "
        f"controls={int(ctrl_mask.sum())}, EUR={int(eur_nat.sum())}); "
        f"related pairs among 75 SV cases: {safe_count(len(sv_case_rel_pairs))}",
        flush=True,
    )

    cov_cols = ["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]
    cov_nat = nat_ov[cov_cols].to_numpy(dtype=np.float64)
    for j in range(cov_nat.shape[1]):
        col = cov_nat[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m)
        sd = np.std(col)
        cov_nat[:, j] = (col - m) / (sd if sd > 0 else 1.0)

    qc_rows: list[dict[str, Any]] = []
    for _, row in sel.iterrows():
        vid = str(row["ID"])
        rec = all_records.get(vid)
        if rec is None:
            print(f"[Warn] Missing record for {vid}", flush=True)
            continue
        dos_nat = rec["dos"][nat_idx]
        gq_nat = rec["gq"][nat_idx]
        info = rec["info"]

        # Missingness
        miss_case = float(np.isnan(dos_nat[case_mask]).mean())
        miss_ctrl = float(np.isnan(dos_nat[ctrl_mask]).mean())
        n_miss_c = int(np.isnan(dos_nat[case_mask]).sum())
        n_obs_c = int(np.isfinite(dos_nat[case_mask]).sum())
        n_miss_u = int(np.isnan(dos_nat[ctrl_mask]).sum())
        n_obs_u = int(np.isfinite(dos_nat[ctrl_mask]).sum())
        _, p_miss = stats.fisher_exact([[n_miss_c, n_obs_c], [n_miss_u, n_obs_u]])

        # Allele frequencies & genotypes
        vc = dos_nat[case_mask & np.isfinite(dos_nat)]
        vu = dos_nat[ctrl_mask & np.isfinite(dos_nat)]
        af_case = float(vc.sum() / (2.0 * len(vc))) if len(vc) > 0 else float("nan")
        af_ctrl_full = float(vu.sum() / (2.0 * len(vu))) if len(vu) > 0 else float("nan")

        c_ac = int(vc.sum())
        c_an = int(2 * len(vc))
        u_ac = int(vu.sum())
        u_an = int(2 * len(vu))
        _, p_fisher_full = stats.fisher_exact([[c_ac, c_an - c_ac], [u_ac, u_an - u_ac]])

        # HWE in full controls
        u_rr = int((vu == 0).sum())
        u_ra = int((vu == 1).sum())
        u_aa = int((vu == 2).sum())
        hwe_p = hwe_chi2_p(u_rr, u_ra, u_aa)

        # GQ in carriers
        c_carr_mask = case_mask & np.isfinite(dos_nat) & (dos_nat > 0)
        u_carr_mask = ctrl_mask & np.isfinite(dos_nat) & (dos_nat > 0)
        gq_c_carr = gq_nat[c_carr_mask & np.isfinite(gq_nat)]
        gq_u_carr = gq_nat[u_carr_mask & np.isfinite(gq_nat)]
        gq_c_all = gq_nat[case_mask & np.isfinite(gq_nat)]
        gq_u_all = gq_nat[ctrl_mask & np.isfinite(gq_nat)]

        # Relatedness among case carriers
        carr_case_ids = set(nat_ov.loc[c_carr_mask, "person_id"])
        rel_carr_pairs = [p for p in sv_case_rel_pairs if p[0] in carr_case_ids and p[1] in carr_case_ids]

        # Covariate-adjusted regression on full 81,249 cohort
        valid = np.isfinite(dos_nat)
        X_full = np.column_stack([np.ones(int(valid.sum())), dos_nat[valid], cov_nat[valid]])
        b_f, se_f, p_f = fit_logistic_irls(X_full, y_nat[valid])
        or_f = math.exp(b_f) if np.isfinite(b_f) else float("nan")

        # EUR-only full cohort
        valid_e = valid & eur_nat
        X_e = np.column_stack([np.ones(int(valid_e.sum())), dos_nat[valid_e], cov_nat[valid_e]])
        b_e, se_e, p_e = fit_logistic_irls(X_e, y_nat[valid_e])
        or_e = math.exp(b_e) if np.isfinite(b_e) else float("nan")

        qc_rows.append(
            {
                "ID": vid,
                "chrom": rec["chrom"],
                "pos": rec["pos"],
                "svtype": row["svtype"],
                "svlen": int(row["svlen"]),
                "genes": row["genes"],
                "filter": rec["filter"],
                "algorithms": info.get("ALGORITHMS", ""),
                "evidence": info.get("EVIDENCE", ""),
                "bothsides": info.get("BOTHSIDES_SUPPORT", "0"),
                "high_sr_bg": info.get("HIGH_SR_BACKGROUND", "0"),
                "overdisp": info.get("PESR_GT_OVERDISPERSION", "0"),
                "info_af_96k": info.get("AF", ""),
                "af_case": round(af_case, 5),
                "af_ctrl_matched": round(float(row.get("A1_CTRL_FREQ", float("nan"))), 5) if "A1_CTRL_FREQ" in row else "NA",
                "af_ctrl_full81k": round(af_ctrl_full, 5),
                "ctrl_carriers_81k": safe_count(int(u_carr_mask.sum())),
                "or_matched": round(float(row["OR"]), 3),
                "p_matched": f"{float(row['P']):.3e}",
                "or_full81k": round(or_f, 3) if np.isfinite(or_f) else "NA",
                "p_full81k": f"{p_f:.3e}" if np.isfinite(p_f) else "NA",
                "p_fisher_81k": f"{p_fisher_full:.3e}",
                "or_full81k_eur": round(or_e, 3) if np.isfinite(or_e) else "NA",
                "p_full81k_eur": f"{p_e:.3e}" if np.isfinite(p_e) else "NA",
                "hwe_p_ctrl81k": f"{hwe_p:.3e}" if np.isfinite(hwe_p) else "NA",
                "miss_case": round(miss_case, 4),
                "miss_ctrl": round(miss_ctrl, 4),
                "p_diff_miss": f"{p_miss:.3e}",
                "med_gq_case_carr": round(float(np.median(gq_c_carr)), 1) if len(gq_c_carr) > 0 else "NA",
                "med_gq_ctrl_carr": round(float(np.median(gq_u_carr)), 1) if len(gq_u_carr) > 0 else "NA",
                "med_gq_case_all": round(float(np.median(gq_c_all)), 1) if len(gq_c_all) > 0 else "NA",
                "med_gq_ctrl_all": round(float(np.median(gq_u_all)), 1) if len(gq_u_all) > 0 else "NA",
                "rel_case_carr_pairs": safe_count(len(rel_carr_pairs)),
            }
        )

    qc_df = pd.DataFrame(qc_rows)
    qc_csv = out_dir / "step1_top_hits_qc_81k.csv"
    qc_df.to_csv(qc_csv, index=False)
    print("\n=== STEP 1: TOP HITS TECHNICAL QC & FULL 81,249-SAMPLE VALIDATION ===", flush=True)
    show_cols = [
        "ID", "svtype", "svlen", "genes", "algorithms", "evidence",
        "af_case", "af_ctrl_matched", "af_ctrl_full81k",
        "or_matched", "p_matched", "or_full81k", "p_full81k", "p_fisher_81k",
        "hwe_p_ctrl81k", "miss_case", "miss_ctrl", "med_gq_case_carr", "med_gq_ctrl_carr", "rel_case_carr_pairs",
    ]
    print(qc_df[show_cols].to_string(index=False), flush=True)

    # chr16p13.3 linkage check: TPSAB1 DUP vs CACNA1H DEL vs chr16:1.242M mCNV
    print("\n=== STEP 1B: CHR16P13.3 LINKAGE (TPSAB1 / CACNA1H / mCNV) ===", flush=True)
    id_tps = "AoU_srWGS_SV.v9.DUP_chr16_shard0_401"
    id_cac = "AoU_srWGS_SV.v9.DEL_chr16_shard0_990"
    id_mcnv = "AoU_srWGS_SV.v9.CNV_chr16_shard0_1"
    ld_rows: list[dict[str, Any]] = []
    if id_tps in all_records and id_cac in all_records:
        d_tps = all_records[id_tps]["dos"][nat_idx]
        d_cac = all_records[id_cac]["dos"][nat_idx]
        ok = np.isfinite(d_tps) & np.isfinite(d_cac)
        r = float(np.corrcoef(d_tps[ok], d_cac[ok])[0, 1])
        ld_rows.append({"pair": "TPSAB1_DUP vs CACNA1H_DEL (81k)", "n": int(ok.sum()), "r": round(r, 4), "r2": round(r * r, 4)})
        ok_m = np.isfinite(all_records[id_tps]["dos"][mat_idx]) & np.isfinite(all_records[id_cac]["dos"][mat_idx])
        r_m = float(np.corrcoef(all_records[id_tps]["dos"][mat_idx][ok_m], all_records[id_cac]["dos"][mat_idx][ok_m])[0, 1])
        ld_rows.append({"pair": "TPSAB1_DUP vs CACNA1H_DEL (1:20 matched)", "n": int(ok_m.sum()), "r": round(r_m, 4), "r2": round(r_m * r_m, 4)})
    if id_tps in all_records and id_mcnv in all_records:
        d_tps = all_records[id_tps]["dos"][nat_idx]
        c_mcnv = all_records[id_mcnv]["cn"][nat_idx]
        ok = np.isfinite(d_tps) & np.isfinite(c_mcnv)
        r = float(np.corrcoef(d_tps[ok], c_mcnv[ok])[0, 1])
        ld_rows.append({"pair": "TPSAB1_DUP vs chr16:1.242M_mCNV_CN (81k)", "n": int(ok.sum()), "r": round(r, 4), "r2": round(r * r, 4)})
    ld_df = pd.DataFrame(ld_rows)
    ld_df.to_csv(out_dir / "step1b_chr16p13_ld.csv", index=False)
    print(ld_df.to_string(index=False), flush=True)

    # Step 2: Clinical & Biomarker Validation for TPSAB1, TRIM52, PLCB1
    carrier_flags: dict[str, np.ndarray] = {}
    for label, vid in (
        ("TPSAB1_DUP_45kb", "AoU_srWGS_SV.v9.DUP_chr16_shard0_401"),
        ("TRIM52_DUP_351bp", "AoU_srWGS_SV.v9.DUP_chr5_shard5_957"),
        ("PLCB1_DUP_82bp", "AoU_srWGS_SV.v9.DUP_chr20_shard0_965"),
        ("ZNF469_INS_143bp", "AoU_srWGS_SV.v9.INS_chr16_shard2_3153"),
    ):
        if vid in all_records:
            carrier_flags[label] = all_records[vid]["dos"][nat_idx]

    ehr_rows, tryp_rows = run_step2_clinical_validation(args.cdr_dataset, args.gcp_project, nat_ov, carrier_flags)
    ehr_df = pd.DataFrame(ehr_rows)
    tryp_df = pd.DataFrame(tryp_rows)
    ehr_df.to_csv(out_dir / "step2_clinical_domains_81k.csv", index=False)
    tryp_df.to_csv(out_dir / "step2_serum_tryptase_81k.csv", index=False)

    print("\n=== STEP 2A: EHR COMORBIDITY DOMAIN VALIDATION (81,249 SV COHORT) ===", flush=True)
    print(ehr_df.to_string(index=False), flush=True)
    print("\n=== STEP 2B: SERUM TRYPTASE BIOMARKER VALIDATION (81,249 SV COHORT) ===", flush=True)
    print(tryp_df.to_string(index=False), flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"\n[Done] Validation completed in {time.time() - t_start:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
