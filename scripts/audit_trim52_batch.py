"""Audit whether TRIM52 (351 bp subtelomeric chr5q35.3 DUP) survives adjustment for AoU sequencing & batch metadata.

Tests BOTH:
  Part A: Discovery 81,249-sample SV cohort (75 hEDS cases vs 81,174 clean controls, GATK-SV genotypes)
  Part B: 100% Independent 480-case CRAM cohort (480 hEDS cases vs 960 independent matched controls,
          streamed with samtools bedcov on the 3 TRIM52 windows using the calibrated ratio >= 1.2742 threshold)

Adjusts sequentially for:
  - Model 0 (Baseline): age + sex + PC1..PC5
  - Model 1 (+ Sequencing Center / Site): + one-hot(site_id / genome_center)
  - Model 2 (+ Coverage & Technical QC): + mean_coverage + numeric WGS QC metrics from genomic_metrics.tsv
  - Model 3 (+ Biosample Year / Release Batch): + collection year / release batch (if present)
  - Within-site stratified check (carrier rates in cases vs controls per sequencing center, AoU >= 20 masked)

All exported tables and stdout strictly enforce All of Us >= 20 cell suppression.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_SV_CHR5_VCF = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v9.chr5.vcf.gz"
DEFAULT_CRAM_MANIFEST = "gs://vwb-aou-datasets-controlled/v9/wgs/cram/manifest.csv"
DEFAULT_QC_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc"
DEFAULT_REF_FASTA_GCS = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta"
TRIM52_ID = "AoU_srWGS_SV.v9.DUP_chr5_shard5_957"
TRIM52_THRESH = 1.2742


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


def safe_exp(x: float) -> float:
    if not np.isfinite(x):
        return float("nan")
    return math.exp(float(np.clip(x, -30.0, 30.0)))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 60, ridge: float = 1e-3) -> tuple[float, float, float]:
    """Damped IRLS binary logistic regression; returns (beta_1, se_1, wald_p_1)."""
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
        step = np.clip(step, -5.0, 5.0)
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


def standardize_matrix(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    for j in range(out.shape[1]):
        col = out[:, j]
        m = np.nanmean(col) if np.isfinite(col).any() else 0.0
        col = np.where(np.isfinite(col), col, m)
        sd = float(np.std(col))
        out[:, j] = (col - m) / (sd if sd > 1e-12 else 1.0)
    return out


class TokenManager:
    def __init__(self, refresh_sec: int = 1200) -> None:
        self._lock = threading.Lock()
        self._refresh_sec = refresh_sec
        self._token = ""
        self._ts = 0.0

    def get(self) -> str:
        with self._lock:
            now = time.time()
            if not self._token or (now - self._ts) > self._refresh_sec:
                res = subprocess.run(["gcloud", "auth", "print-access-token"], check=True, capture_output=True, text=True)
                self._token = res.stdout.strip()
                self._ts = now
            return self._token


def load_genomic_metrics(qc_prefix: str, gcp_project: str, work_dir: Path) -> Any:
    """Locate and load CDRv9 genomic_metrics.tsv from aux/qc/."""
    import pandas as pd

    ls_res = subprocess.run(
        ["gsutil", "-u", gcp_project, "ls", f"{qc_prefix}/"],
        check=True,
        capture_output=True,
        text=True,
    )
    uris = [u.strip() for u in ls_res.stdout.splitlines() if u.strip()]
    print(f"[QC] Files in {qc_prefix}: {[Path(u).name for u in uris]}", flush=True)

    target_uri = None
    for u in uris:
        if "genomic_metrics" in Path(u).name.lower():
            target_uri = u
            break
    if target_uri is None:
        raise FileNotFoundError(f"Could not find genomic_metrics file in {qc_prefix}: {uris}")

    loc = work_dir / Path(target_uri).name
    gsutil_cp(target_uri, loc, project=gcp_project)
    sep = "\t" if loc.name.endswith(".tsv") or loc.name.endswith(".tsv.gz") else ","
    df = pd.read_csv(loc, sep=sep, low_memory=False)
    id_col = None
    for cand in ("research_id", "person_id", "sample_id", "s"):
        if cand in df.columns:
            id_col = cand
            break
    if id_col is None:
        id_col = df.columns[0]
    df["person_id"] = df[id_col].astype(str)
    print(f"[QC] Loaded {loc.name}: rows={len(df)}, id_col={id_col}, cols={list(df.columns)}", flush=True)
    return df


def build_metadata_blocks(df: Any) -> tuple[dict[str, np.ndarray], str | None]:
    """Identify site/center, technical QC numeric cols, and batch/year cols dynamically."""
    import pandas as pd

    blocks: dict[str, np.ndarray] = {}

    # 1. Sequencing center / site column
    site_col = None
    for cand in ("site_id", "genome_center", "sequencing_center", "center"):
        if cand in df.columns and df[cand].notna().sum() > 0:
            site_col = cand
            break
    if site_col is not None:
        s = df[site_col].fillna("MISSING").astype(str)
        dummies = pd.get_dummies(s, drop_first=True, dtype=float)
        if dummies.shape[1] > 0:
            blocks["site"] = dummies.to_numpy(dtype=np.float64)
            print(f"[Meta] Site column: {site_col} (levels={list(s.value_counts().index)})", flush=True)

    # 2. Numeric WGS technical QC columns (coverage, chimera, insert size, aligned pct, etc.)
    num_cands = [
        "mean_coverage", "genome_coverage", "aligned_q30_bases", "chimera_rate",
        "pct_chimeras", "mean_insert_size", "median_insert_size", "contamination",
        "freemix", "biosample_collection_year", "sex_concordance", "dragen_sex_ploidy",
    ]
    found_num: list[str] = []
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ("coverage", "chimera", "insert", "freemix", "contam", "mapped", "q30", "duplicat", "read_length")):
            if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().sum() > 0.5 * len(df):
                if float(df[c].std(skipna=True)) > 1e-12:
                    found_num.append(c)
    if found_num:
        blocks["tech_qc"] = standardize_matrix(df[found_num].to_numpy(dtype=np.float64))
        print(f"[Meta] Numeric WGS QC cols ({len(found_num)}): {found_num}", flush=True)

    # 3. Other categorical batch / version / year columns
    batch_dummies_list = []
    batch_cols_used = []
    for c in df.columns:
        cl = c.lower()
        if c == site_col or c in ("person_id", "research_id", "sample_id", "s"):
            continue
        if any(k in cl for k in ("version", "batch", "dragen", "pcr", "lib", "flowcell", "date", "year", "release", "biosample_type", "sample_source")):
            vals = df[c].fillna("MISSING").astype(str)
            if "date" in cl:
                vals = vals.str.slice(0, 4)
            n_uniq = vals.nunique()
            if 2 <= n_uniq <= 25:
                d = pd.get_dummies(vals, prefix=c, drop_first=True, dtype=float)
                batch_dummies_list.append(d.to_numpy(dtype=np.float64))
                batch_cols_used.append(f"{c}({n_uniq})")
    if batch_dummies_list:
        blocks["batch"] = np.hstack(batch_dummies_list)
        print(f"[Meta] Categorical batch/year cols: {batch_cols_used}", flush=True)

    return blocks, site_col


def run_nested_models(
    df: Any,
    x_col: str,
    cohort_label: str,
    blocks: dict[str, np.ndarray],
    site_col: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run nested models (Baseline, +Site, +Site+TechQC, +Site+TechQC+Batch) + within-site breakdown."""
    cov_base = standardize_matrix(df[["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].to_numpy(dtype=np.float64))
    y = df["is_heds_case"].to_numpy(dtype=np.float64)
    x = df[x_col].to_numpy(dtype=np.float64)
    eur = df["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    ok = np.isfinite(x)

    model_specs: list[tuple[str, list[str]]] = [
        ("M0_baseline_age_sex_PC1-5", []),
    ]
    if "site" in blocks:
        model_specs.append(("M1_plus_seq_center", ["site"]))
    if "tech_qc" in blocks:
        model_specs.append(("M2_plus_site_and_wgs_qc", [k for k in ("site", "tech_qc") if k in blocks]))
    if "batch" in blocks:
        model_specs.append(("M3_plus_site_qc_and_batch", [k for k in ("site", "tech_qc", "batch") if k in blocks]))

    model_rows: list[dict[str, Any]] = []
    for mname, bkeys in model_specs:
        mats = [np.ones(len(df)), x, cov_base] + [blocks[k] for k in bkeys]
        X = np.column_stack(mats)
        b, se, p = fit_logistic_irls(X[ok], y[ok])
        ok_e = ok & eur
        be, see, pe = fit_logistic_irls(X[ok_e], y[ok_e])
        model_rows.append(
            {
                "cohort": cohort_label,
                "model": mname,
                "n_total": int(ok.sum()),
                "n_cases": int((y[ok] == 1).sum()),
                "n_covars": int(X.shape[1] - 2),
                "or_all": round(safe_exp(b), 3),
                "p_all": f"{p:.3e}" if np.isfinite(p) else "NA",
                "or_eur": round(safe_exp(be), 3),
                "p_eur": f"{pe:.3e}" if np.isfinite(pe) else "NA",
            }
        )

    # Stratified by sequencing site (AoU >= 20 compliant)
    site_rows: list[dict[str, Any]] = []
    if site_col is not None:
        s_vals = df[site_col].fillna("MISSING").astype(str)
        for sval, grp in df[ok].groupby(s_vals[ok]):
            yc = grp["is_heds_case"].to_numpy(dtype=int)
            xc = (grp[x_col].to_numpy(dtype=np.float64) > 0).astype(int)
            n_case = int((yc == 1).sum())
            n_ctrl = int((yc == 0).sum())
            c_pos = int(((yc == 1) & (xc == 1)).sum())
            u_pos = int(((yc == 0) & (xc == 1)).sum())
            if n_case > 0 and n_ctrl > 0:
                _, p_f = stats.fisher_exact([[c_pos, n_case - c_pos], [u_pos, n_ctrl - u_pos]])
                a, b_c, c_c, d_c = c_pos, n_case - c_pos, u_pos, n_ctrl - u_pos
                or_s = ((a + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5)) if min(a, b_c, c_c, d_c) == 0 else (a * d_c) / (b_c * c_c)
            else:
                p_f, or_s = float("nan"), float("nan")
            site_rows.append(
                {
                    "cohort": cohort_label,
                    "site": str(sval),
                    "n_cases": safe_count(n_case),
                    "n_ctrls": safe_count(n_ctrl),
                    "case_carriers": safe_count(c_pos),
                    "case_carrier_pct": safe_pct(c_pos, n_case),
                    "ctrl_carriers": safe_count(u_pos),
                    "ctrl_carrier_pct": safe_pct(u_pos, n_ctrl),
                    "site_or": round(or_s, 3) if np.isfinite(or_s) else "NA",
                    "site_p_fisher": f"{p_f:.3e}" if np.isfinite(p_f) else "NA",
                }
            )
    return model_rows, site_rows


def stream_trim52_one(
    person_id: str,
    cram_uri: str,
    crai_uri: str,
    bed_path: Path,
    ref_fa: Path,
    gcp_project: str,
    tok_mgr: TokenManager,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["GCS_OAUTH_TOKEN"] = tok_mgr.get()
    env["GCS_REQUESTER_PAYS_PROJECT"] = gcp_project
    uri_idx = f"{cram_uri}##idx##{crai_uri}"
    for attempt in range(2):
        try:
            res = subprocess.run(
                ["samtools", "bedcov", "--reference", str(ref_fa), str(bed_path), uri_idx],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if res.returncode != 0:
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                return {"person_id": person_id, "ok": 0}
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            if len(lines) != 3:
                return {"person_id": person_id, "ok": 0}
            fl = float(lines[0].split("\t")[-1]) / 5000.0
            sv = float(lines[1].split("\t")[-1]) / 351.0
            fr = float(lines[2].split("\t")[-1]) / 5000.0
            flank = 0.5 * (fl + fr)
            ratio = (sv / flank) if flank > 1.0 else float("nan")
            return {"person_id": person_id, "ok": 1, "trim52_ratio": ratio, "trim52_call": float(ratio >= TRIM52_THRESH) if np.isfinite(ratio) else float("nan")}
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return {"person_id": person_id, "ok": 0}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit TRIM52 DUP against AoU sequencing center / QC / batch metadata.")
    parser.add_argument("--nat-manifest", default="data_refined_opt12_ge2/manifest_natural_prevalence.parquet")
    parser.add_argument("--matched-manifest", default="data_refined_opt12_ge2/manifest_matched.parquet")
    parser.add_argument("--sv-chr5-vcf", default=DEFAULT_SV_CHR5_VCF)
    parser.add_argument("--cram-manifest-gcs", default=DEFAULT_CRAM_MANIFEST)
    parser.add_argument("--qc-prefix", default=DEFAULT_QC_PREFIX)
    parser.add_argument("--ref-fasta-gcs", default=DEFAULT_REF_FASTA_GCS)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--n-rep-controls", type=int, default=960)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", default="/tmp/trim52_batch_audit_work")
    parser.add_argument("--out-dir", default="results_trim52_batch_audit")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load manifests & genomic_metrics.tsv
    nat_df = pd.read_parquet(args.nat_manifest)
    mat_df = pd.read_parquet(args.matched_manifest)
    for df in (nat_df, mat_df):
        df["person_id"] = df["person_id"].astype(str)
        if "is_heds_case" not in df.columns and "label" in df.columns:
            df["is_heds_case"] = df["label"].astype(int)
        if "sex_binary" not in df.columns:
            df["sex_binary"] = (df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    qc_df = load_genomic_metrics(args.qc_prefix, args.gcp_project, work_dir)

    # 2. Part A: Extract TRIM52 from chr5 GATK-SV VCF (81,249 natural-prevalence cohort)
    vcf_loc = work_dir / "chr5.vcf.gz"
    tbi_loc = work_dir / "chr5.vcf.gz.tbi"
    gsutil_cp(args.sv_chr5_vcf, vcf_loc, project=args.gcp_project)
    gsutil_cp(f"{args.sv_chr5_vcf}.tbi", tbi_loc, project=args.gcp_project)
    hdr = subprocess.run(["bcftools", "query", "-l", str(vcf_loc)], check=True, capture_output=True, text=True)
    sv_samples = [s.strip() for s in hdr.stdout.splitlines() if s.strip()]
    sv_idx_map = {s: i for i, s in enumerate(sv_samples)}

    res = subprocess.run(
        ["bcftools", "view", "-H", "-r", "chr5:181272732-181272742", str(vcf_loc)],
        check=True,
        capture_output=True,
        text=True,
    )
    trim52_dos = None
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 10 and parts[2] == TRIM52_ID:
            fmt = parts[8].split(":")
            gt_i = fmt.index("GT") if "GT" in fmt else 0
            trim52_dos = np.array([parse_gt_dosage(c.split(":")[gt_i]) for c in parts[9 : 9 + len(sv_samples)]], dtype=np.float64)
            break
    vcf_loc.unlink(missing_ok=True)
    tbi_loc.unlink(missing_ok=True)
    assert trim52_dos is not None, f"Could not find {TRIM52_ID}"

    disc_df = nat_df[nat_df["person_id"].isin(sv_idx_map)].copy().reset_index(drop=True)
    disc_df["trim52_dos"] = trim52_dos[np.array([sv_idx_map[p] for p in disc_df["person_id"]], dtype=int)]
    disc_df = disc_df.merge(qc_df, on="person_id", how="left")
    disc_blocks, site_col = build_metadata_blocks(disc_df)
    m_rows_a, s_rows_a = run_nested_models(disc_df, "trim52_dos", "Discovery_81k_GATKSV", disc_blocks, site_col)

    # 3. Part B: Independent 480-case CRAM cohort (same seed=42 split as Method 1)
    cram_csv = work_dir / "cram_manifest.csv"
    gsutil_cp(args.cram_manifest_gcs, cram_csv, project=args.gcp_project)
    cram_df = pd.read_csv(cram_csv)
    cram_df["person_id"] = cram_df["person_id"].astype(str)
    rep_pool = mat_df[~mat_df["person_id"].isin(sv_idx_map)].merge(
        cram_df[["person_id", "cram_uri", "cram_index_uri"]], on="person_id", how="inner"
    )
    rep_cases = rep_pool[rep_pool["is_heds_case"] == 1].copy()
    rep_ctrls_all = rep_pool[rep_pool["is_heds_case"] == 0].copy()
    rng = np.random.default_rng(args.seed)
    pick_rc = rng.choice(len(rep_ctrls_all), size=min(args.n_rep_controls, len(rep_ctrls_all)), replace=False)
    rep_df = pd.concat([rep_cases, rep_ctrls_all.iloc[pick_rc]], ignore_index=True)

    # Ensure GRCh38 reference FASTA is available locally (reuse /tmp/ref_hg38 if already cached)
    ref_dir = Path("/tmp/ref_hg38")
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_fa = ref_dir / "Homo_sapiens_assembly38.fasta"
    ref_fai = ref_dir / "Homo_sapiens_assembly38.fasta.fai"
    if not ref_fa.exists():
        gsutil_cp(args.ref_fasta_gcs, ref_fa, project=args.gcp_project)
    if not ref_fai.exists():
        gsutil_cp(f"{args.ref_fasta_gcs}.fai", ref_fai, project=args.gcp_project)

    bed_path = work_dir / "trim52_3win.bed"
    bed_path.write_text(
        "chr5\t181266999\t181272000\tflank_l\n"
        "chr5\t181272736\t181273087\tsite\n"
        "chr5\t181273999\t181279000\tflank_r\n"
    )
    tok_mgr = TokenManager()
    print(f"[Part B] Streaming TRIM52 3-window CRAM depth for N={len(rep_df)} independent samples...", flush=True)
    recs: list[dict[str, Any]] = []
    t_s = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(stream_trim52_one, str(r.person_id), str(r.cram_uri), str(r.cram_index_uri), bed_path, ref_fa, args.gcp_project, tok_mgr)
            for r in rep_df.itertuples(index=False)
        ]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            recs.append(fut.result())
            done += 1
            if done % 300 == 0 or done == len(rep_df):
                print(f"  [Part B] {done}/{len(rep_df)} done ({done / max(time.time() - t_s, 0.1):.1f} CRAM/s)", flush=True)

    feat_df = pd.DataFrame([r for r in recs if r.get("ok") == 1])
    rep_m = rep_df.merge(feat_df, on="person_id", how="inner").merge(qc_df, on="person_id", how="left")
    rep_blocks, site_col_r = build_metadata_blocks(rep_m)
    m_rows_b, s_rows_b = run_nested_models(rep_m, "trim52_call", "Independent_480_CRAM", rep_blocks, site_col_r)

    models_df = pd.DataFrame(m_rows_a + m_rows_b)
    sites_df = pd.DataFrame(s_rows_a + s_rows_b)
    models_df.to_csv(out_dir / "trim52_nested_batch_models.csv", index=False)
    sites_df.to_csv(out_dir / "trim52_by_sequencing_site.csv", index=False)

    print("\n=== TRIM52 NESTED METADATA ADJUSTMENT MODELS ===", flush=True)
    print(models_df.to_string(index=False), flush=True)
    print("\n=== TRIM52 STRATIFIED BY SEQUENCING SITE ===", flush=True)
    print(sites_df.to_string(index=False), flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"\n[Done] TRIM52 metadata audit finished in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
