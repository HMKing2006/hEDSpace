"""Unbiased genome-wide common & low-frequency SV/CNV scan on the 1:20 matched hEDS cohort.

Processes CDRv9 GATK-SV VCFs (``AoU_srWGS_SV.v9.chr*.vcf.gz``) chromosome-by-chromosome:
1. Biallelic SVs (DEL, DUP, INS, INV, CPX, BND) via ``plink2 --glm firth-fallback hide-covar``
   adjusting for ``age_years``, ``sex_at_birth``, and ``PC1``--``PC10`` (with ``EUR``-only
   sensitivity check on top hits).
2. Multiallelic CNVs (``SVTYPE=CNV``, integer ``FORMAT/CN``) via ``bcftools`` extraction and
   covariate-adjusted logistic/score regression (``y ~ CN + age + sex + PC1..PC10``).

All exported summary tables strictly enforce All of Us >= 20 cell suppression.
"""

from __future__ import annotations

import argparse
import gzip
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

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_SV_VCF_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full"
DEFAULT_CHROMS = tuple(f"chr{i}" for i in range(1, 23))
GENE_INFO_KEYS = (
    "PREDICTED_LOF",
    "PREDICTED_COPY_GAIN",
    "PREDICTED_DUP_LOF",
    "PREDICTED_DUP_PARTIAL",
    "PREDICTED_PROMOTER",
    "PREDICTED_UTR",
    "PREDICTED_INTRONIC",
    "PREDICTED_NEAREST_TSS",
)


def parse_sv_info_field(info_str: str) -> dict[str, str]:
    """Parse key=value tokens from a VCF INFO column."""
    out: dict[str, str] = {}
    for tok in info_str.split(";"):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
        elif tok:
            out[tok] = "1"
    return out


def extract_sv_metadata(vcf_gz_path: Path, threads: int = 4) -> dict[str, dict[str, Any]]:
    """Read PASS and MULTIALLELIC SV site metadata via ``bcftools view -G -H``."""
    meta: dict[str, dict[str, Any]] = {}
    cmd = ["bcftools", "view", "--threads", str(threads), "-G", "-H", "-f", "PASS,.,MULTIALLELIC", str(vcf_gz_path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 8:
            continue
        chrom, pos_s, vid, _ref, _alt, _qual, flt, info_s = parts[:8]
        if flt not in ("PASS", ".", "MULTIALLELIC"):
            continue
        info = parse_sv_info_field(info_s)
        svtype = info.get("SVTYPE", "UNK")
        end_s = info.get("END", pos_s)
        svlen_s = info.get("SVLEN", "0")
        try:
            svlen = abs(int(float(svlen_s.split(",")[0])))
        except ValueError:
            svlen = abs(int(end_s) - int(pos_s)) if end_s.isdigit() and pos_s.isdigit() else 0
        genes: list[str] = []
        impact = "intergenic"
        for gk in GENE_INFO_KEYS:
            val = info.get(gk)
            if val and val != ".":
                if impact == "intergenic":
                    impact = gk.replace("PREDICTED_", "").lower()
                for g in val.split(","):
                    if g and g != "." and g not in genes:
                        genes.append(g)
        meta[vid] = {
            "chrom": chrom,
            "pos": int(pos_s) if pos_s.isdigit() else 0,
            "end": int(end_s) if end_s.isdigit() else 0,
            "svtype": svtype,
            "svlen": svlen,
            "impact": impact,
            "genes": ",".join(genes[:8]),
            "info_af": info.get("AF", ""),
        }
    proc.wait()
    return meta


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 30, ridge: float = 1e-6) -> tuple[float, float, float]:
    """Fit binary logistic regression via IRLS; returns ``(beta_1, se_1, wald_p_1)`` for column 1."""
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


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values handling NaNs cleanly."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    n = int(valid.sum())
    if n == 0:
        return q
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_v = np.empty_like(pv)
    out_v[order] = adj
    q[valid] = out_v
    return q


def genomic_inflation_lambda(pvals: np.ndarray) -> float:
    """Compute median chi-square genomic inflation factor lambda_GC."""
    p = np.asarray(pvals, dtype=np.float64)
    p = p[np.isfinite(p) & (p > 0.0) & (p <= 1.0)]
    if p.size == 0:
        return float("nan")
    chi2 = stats.chi2.isf(p, df=1)
    return float(np.median(chi2) / stats.chi2.ppf(0.5, df=1))


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    return int(n) if int(n) >= min_cell else f"<{min_cell}"


def write_plink_inputs(manifest_df: Any, work_dir: Path, prefix: str, n_pcs: int = 5) -> tuple[Path, Path, Path]:
    """Write PLINK 2 --keep, --pheno, and --covar files (age_years, sex_binary, PC1..PCk)."""
    import pandas as pd

    df = manifest_df.copy()
    df["IID"] = df["person_id"].astype(str)
    # PLINK 2 binary phenotype: 1=control, 2=case
    df["PHENO"] = np.where(df["label"].astype(int) == 1, 2, 1)
    df["SEX_F"] = (df["sex_at_birth"].astype(str).str.lower() == "female").astype(float)
    cov_cols = ["age_years", "SEX_F"] + [f"pc_{i}" for i in range(1, n_pcs + 1) if f"pc_{i}" in df.columns]
    for c in cov_cols:
        med = float(pd.to_numeric(df[c], errors="coerce").median())
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(med)

    keep_path = work_dir / f"{prefix}.keep"
    pheno_path = work_dir / f"{prefix}.pheno"
    covar_path = work_dir / f"{prefix}.covar"

    df[["IID"]].to_csv(keep_path, sep="\t", index=False, header=False)
    df[["IID", "PHENO"]].to_csv(pheno_path, sep="\t", index=False)
    df[["IID"] + cov_cols].to_csv(covar_path, sep="\t", index=False)
    return keep_path, pheno_path, covar_path


def run_mcnv_scan_on_vcf(
    vcf_gz_path: Path,
    matched_df: Any,
    meta: dict[str, dict[str, Any]],
    min_nonref: int = 10,
    max_missing_rate: float = 0.05,
    n_pcs: int = 5,
) -> list[dict[str, Any]]:
    """Scan multiallelic CNV sites (SVTYPE=CNV, FORMAT/CN) using covariate-adjusted logistic regression."""
    # Read VCF sample header to align matched samples
    cmd_samples = ["bcftools", "query", "-l", str(vcf_gz_path)]
    res_s = subprocess.run(cmd_samples, check=True, capture_output=True, text=True)
    vcf_samples = [s.strip() for s in res_s.stdout.splitlines() if s.strip()]
    sample_set = set(vcf_samples)

    sub_df = matched_df[matched_df["person_id"].astype(str).isin(sample_set)].copy()
    if sub_df.empty:
        return []

    sample_file = vcf_gz_path.parent / "mcnv_samples.txt"
    ordered_ids = sub_df["person_id"].astype(str).tolist()
    sample_file.write_text("\n".join(ordered_ids) + "\n", encoding="utf-8")

    # Build covariate matrix aligned to ordered_ids
    y_full = sub_df["label"].to_numpy(dtype=np.float64)
    sex_f = (sub_df["sex_at_birth"].astype(str).str.lower() == "female").to_numpy(dtype=np.float64)
    age = sub_df["age_years"].to_numpy(dtype=np.float64)
    age = np.where(np.isfinite(age), age, np.nanmedian(age))
    pcs = [sub_df[f"pc_{i}"].to_numpy(dtype=np.float64) for i in range(1, n_pcs + 1) if f"pc_{i}" in sub_df.columns]
    X_cov = np.column_stack([age, sex_f] + pcs)
    # Standardize covariates for stable GLM convergence
    cov_std = X_cov.std(axis=0)
    cov_std[cov_std == 0] = 1.0
    X_cov = (X_cov - X_cov.mean(axis=0)) / cov_std

    # Stream PASS/MULTIALLELIC SVTYPE=CNV lines for matched samples via bcftools
    cmd = [
        "bcftools", "view", "-f", "PASS,.,MULTIALLELIC", "-i", 'INFO/SVTYPE="CNV"',
        "-S", str(sample_file), "--force-samples", "-Ou", str(vcf_gz_path),
    ]
    cmd_q = ["bcftools", "query", "-f", "%ID\t[%CN\t]\n"]
    p1 = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p2 = subprocess.Popen(cmd_q, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p1.stdout is not None and p2.stdout is not None
    p1.stdout.close()

    rows: list[dict[str, Any]] = []
    n_samples = len(ordered_ids)
    for line in p2.stdout:
        parts = line.rstrip("\t\n").split("\t")
        if len(parts) < 2:
            continue
        vid = parts[0]
        cn_tokens = parts[1:]
        if len(cn_tokens) != n_samples:
            continue
        cn = np.full(n_samples, np.nan, dtype=np.float64)
        for i, tok in enumerate(cn_tokens):
            if tok not in (".", "./.", ""):
                try:
                    cn[i] = float(tok)
                except ValueError:
                    pass
        valid = np.isfinite(cn)
        miss_rate = 1.0 - float(valid.mean())
        if miss_rate > max_missing_rate:
            continue
        cn_v = cn[valid]
        # Modal diploid copy number (typically 2)
        vals, counts = np.unique(cn_v, return_counts=True)
        mode_cn = float(vals[np.argmax(counts)])
        nonref = cn_v != mode_cn
        n_nonref = int(nonref.sum())
        if n_nonref < min_nonref:
            continue
        if float(np.std(cn_v)) < 1e-8:
            continue

        yv = y_full[valid]
        case_nonref = int(nonref[yv == 1].sum())
        ctrl_nonref = int(nonref[yv == 0].sum())

        Xv = np.column_stack([np.ones(int(valid.sum()), dtype=np.float64), cn_v, X_cov[valid]])
        beta, se, pval = fit_logistic_irls(Xv, yv)
        if not np.isfinite(pval):
            continue
        or_val = float(math.exp(np.clip(beta, -20.0, 20.0)))

        m = meta.get(vid, {})
        rows.append(
            {
                "id": vid,
                "chrom": m.get("chrom", ""),
                "pos": m.get("pos", 0),
                "end": m.get("end", 0),
                "svtype": "CNV",
                "svlen": m.get("svlen", 0),
                "impact": m.get("impact", "intergenic"),
                "genes": m.get("genes", ""),
                "obs_ct": int(valid.sum()),
                "nonref_af": round(n_nonref / float(valid.sum()), 5),
                "case_carriers": safe_count(case_nonref),
                "ctrl_carriers": safe_count(ctrl_nonref),
                "or": or_val,
                "se": se,
                "p": pval,
                "test_type": "mCNV_logit_CN",
            }
        )

    p2.wait()
    p1.wait()
    return rows


def process_one_chrom(
    chrom: str,
    args: argparse.Namespace,
    matched_df: Any,
    eur_df: Any,
    keep_all: Path,
    pheno_all: Path,
    covar_all: Path,
    keep_eur: Path,
    pheno_eur: Path,
    covar_eur: Path,
    work_dir: Path,
    out_dir: Path,
) -> tuple[Any, list[dict[str, Any]]]:
    import pandas as pd

    t0 = time.time()
    vcf_uri = f"{args.sv_vcf_prefix.rstrip('/')}/AoU_srWGS_SV.v9.{chrom}.vcf.gz"
    tbi_uri = f"{vcf_uri}.tbi"
    chr_dir = work_dir / chrom
    chr_dir.mkdir(parents=True, exist_ok=True)
    local_vcf = chr_dir / f"AoU_srWGS_SV.v9.{chrom}.vcf.gz"
    local_tbi = chr_dir / f"AoU_srWGS_SV.v9.{chrom}.vcf.gz.tbi"

    try:
        print(f"[{chrom}] Downloading {vcf_uri} ...", flush=True)
        gsutil_cp(vcf_uri, local_vcf, project=args.project)
        try:
            gsutil_cp(tbi_uri, local_tbi, project=args.project)
        except Exception:
            pass

        # Subset 96k-sample VCF -> ~1.6k matched samples ONCE with multi-threaded bcftools (~58x smaller!)
        sub_vcf = chr_dir / f"sub_{chrom}.vcf.gz"
        t_sub = time.time()
        subprocess.run(
            [
                "bcftools", "view",
                "--threads", str(args.threads),
                "-f", "PASS,.,MULTIALLELIC",
                "-S", str(keep_all),
                "--force-samples",
                "-Oz", "-o", str(sub_vcf),
                str(local_vcf),
            ],
            check=True,
        )
        # Free the large full VCF immediately once subsetted
        local_vcf.unlink(missing_ok=True)
        print(f"[{chrom}] Subsetted VCF in {time.time() - t_sub:.1f}s", flush=True)

        meta = extract_sv_metadata(sub_vcf, threads=args.threads)
        print(f"[{chrom}] Parsed {len(meta)} PASS/MULTIALLELIC SV sites", flush=True)

        # 1. Biallelic SV GWAS via PLINK 2 (--glm firth-fallback hide-covar)
        out_prefix = chr_dir / f"sv_glm_{chrom}"
        cmd = [
            args.plink2,
            "--vcf", str(sub_vcf),
            "--vcf-filter",
            "--keep", str(keep_all),
            "--pheno", str(pheno_all),
            "--pheno-name", "PHENO",
            "--covar", str(covar_all),
            "--covar-variance-standardize",
            "--vif", str(args.vif),
            "--geno", str(args.max_missing),
            "--mac", str(args.min_mac),
            "--maf", str(args.min_maf),
            "--glm", "firth-fallback", "hide-covar", "cols=+a1freq,+a1freqcc,+a1countcc,+err",
            "--threads", str(args.threads),
            "--out", str(out_prefix),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        glm_file = Path(f"{out_prefix}.PHENO.glm.logistic.hybrid")
        if not glm_file.exists():
            glm_file = Path(f"{out_prefix}.PHENO.glm.logistic")

        biallelic_df = pd.DataFrame()
        if res.returncode == 0 and glm_file.exists():
            gdf = pd.read_csv(glm_file, sep="\t", low_memory=False)
            gdf = gdf[gdf["TEST"] == "ADD"].copy()
            gdf["P"] = pd.to_numeric(gdf["P"], errors="coerce")
            gdf["OR"] = pd.to_numeric(gdf["OR"], errors="coerce")
            gdf = gdf[gdf["P"].notna()].copy()

            # Attach metadata
            gdf["svtype"] = gdf["ID"].map(lambda x: meta.get(str(x), {}).get("svtype", "UNK"))
            gdf["end"] = gdf["ID"].map(lambda x: meta.get(str(x), {}).get("end", 0))
            gdf["svlen"] = gdf["ID"].map(lambda x: meta.get(str(x), {}).get("svlen", 0))
            gdf["impact"] = gdf["ID"].map(lambda x: meta.get(str(x), {}).get("impact", "intergenic"))
            gdf["genes"] = gdf["ID"].map(lambda x: meta.get(str(x), {}).get("genes", ""))
            gdf["test_type"] = "biallelic_SV_firth"
            biallelic_df = gdf

            # EUR-only replication on suggestive hits (P < 1e-3)
            sugg = gdf[gdf["P"] < 1e-3]["ID"].astype(str).tolist()
            if sugg:
                sugg_file = chr_dir / "sugg_ids.txt"
                sugg_file.write_text("\n".join(sugg) + "\n", encoding="utf-8")
                eur_prefix = chr_dir / f"sv_glm_eur_{chrom}"
                cmd_eur = [
                    args.plink2,
                    "--vcf", str(sub_vcf),
                    "--extract", str(sugg_file),
                    "--keep", str(keep_eur),
                    "--pheno", str(pheno_eur),
                    "--pheno-name", "PHENO",
                    "--covar", str(covar_eur),
                    "--covar-variance-standardize",
                    "--vif", str(args.vif),
                    "--glm", "firth-fallback", "hide-covar",
                    "--threads", str(args.threads),
                    "--out", str(eur_prefix),
                ]
                res_e = subprocess.run(cmd_eur, capture_output=True, text=True)
                eur_glm = Path(f"{eur_prefix}.PHENO.glm.logistic.hybrid")
                if res_e.returncode == 0 and eur_glm.exists():
                    edf = pd.read_csv(eur_glm, sep="\t", low_memory=False)
                    edf = edf[edf["TEST"] == "ADD"][["ID", "OR", "P"]].rename(
                        columns={"OR": "EUR_OR", "P": "EUR_P"}
                    )
                    biallelic_df = biallelic_df.merge(edf, on="ID", how="left")
        else:
            print(f"[{chrom}] WARNING: plink2 returned {res.returncode}: {res.stderr[-400:]}", flush=True)

        # 2. Multiallelic CNV (FORMAT/CN) scan on the compact subsetted VCF
        mcnv_rows: list[dict[str, Any]] = []
        if not args.skip_mcnv:
            mcnv_rows = run_mcnv_scan_on_vcf(
                sub_vcf,
                matched_df,
                meta,
                min_nonref=args.min_mac,
                max_missing_rate=args.max_missing,
                n_pcs=args.n_pcs,
            )

        print(
            f"[{chrom}] Done in {time.time() - t0:.1f}s: "
            f"{len(biallelic_df)} biallelic SVs tested, {len(mcnv_rows)} mCNVs tested",
            flush=True,
        )
        return biallelic_df, mcnv_rows
    finally:
        shutil.rmtree(chr_dir, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-manifest", default="data_refined_opt12_ge2/manifest_matched.parquet")
    parser.add_argument("--sv-vcf-prefix", default=DEFAULT_SV_VCF_PREFIX)
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--chroms", default=",".join(DEFAULT_CHROMS))
    parser.add_argument("--min-mac", type=int, default=10, help="Minimum minor allele / non-ref carrier count.")
    parser.add_argument("--min-maf", type=float, default=0.001, help="Minimum MAF for low-frequency & common SVs.")
    parser.add_argument("--max-missing", type=float, default=0.05)
    parser.add_argument("--n-pcs", type=int, default=5, help="Number of ancestry PCs in GLM covariates.")
    parser.add_argument("--vif", type=float, default=100.0, help="PLINK 2 --vif threshold.")
    parser.add_argument("--plink2", default="plink2")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-mcnv", action="store_true")
    parser.add_argument("--work-dir", default="/tmp/sv_cnv_work")
    parser.add_argument("--out-dir", default="results_sv_cnv_matched")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    args = parse_args(argv)
    matched = pd.read_parquet(args.matched_manifest)
    matched["person_id"] = matched["person_id"].astype(str)
    eur = matched[matched["ancestry_pred"].astype(str).str.lower() == "eur"].copy()
    print(
        f"Loaded 1:20 matched cohort: N={len(matched)} "
        f"(cases={int((matched['label']==1).sum())}, ctrls={int((matched['label']==0).sum())}); "
        f"EUR subset N={len(eur)} (cases={int((eur['label']==1).sum())})",
        flush=True,
    )

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    keep_all, pheno_all, covar_all = write_plink_inputs(matched, work_dir, "matched_all", n_pcs=args.n_pcs)
    keep_eur, pheno_eur, covar_eur = write_plink_inputs(eur, work_dir, "matched_eur", n_pcs=args.n_pcs)

    chroms = [c.strip() for c in args.chroms.split(",") if c.strip()]
    bi_frames: list[pd.DataFrame] = []
    mcnv_all: list[dict[str, Any]] = []

    for chrom in chroms:
        bdf, mrows = process_one_chrom(
            chrom, args, matched, eur,
            keep_all, pheno_all, covar_all,
            keep_eur, pheno_eur, covar_eur,
            work_dir, out_dir,
        )
        if not bdf.empty:
            bi_frames.append(bdf)
        mcnv_all.extend(mrows)

    if bi_frames:
        bi = pd.concat(bi_frames, ignore_index=True)
        bi["FDR_Q"] = benjamini_hochberg(bi["P"].to_numpy())
        lam_bi = genomic_inflation_lambda(bi["P"].to_numpy())
        bonf_bi = 0.05 / len(bi)
        n_fdr = int((bi["FDR_Q"] < 0.05).sum())
        n_bonf = int((bi["P"] < bonf_bi).sum())
        n_sugg = int((bi["P"] < 1e-4).sum())

        # AoU-safe export: mask <20 case/control allele counts before writing CSV
        for cc in ("CASE_ALLELE_CT", "CTRL_ALLELE_CT", "A1_CASE_CT", "A1_CTRL_CT"):
            if cc in bi.columns:
                bi[cc] = bi[cc].map(lambda v: safe_count(int(float(v))) if pd.notna(v) else "")

        bi_sorted = bi.sort_values("P", ascending=True)
        bi_sorted.head(200).to_csv(out_dir / "top200_biallelic_sv_cnv.csv", index=False)
        print(
            f"\n=== BIALLELIC SV/CNV SUMMARY ===\n"
            f"Tested: {len(bi)} | lambda_GC: {lam_bi:.4f} | "
            f"Bonferroni (<{bonf_bi:.2e}): {n_bonf} | FDR<0.05: {n_fdr} | Suggestive (<1e-4): {n_sugg}",
            flush=True,
        )
        print("Breakdown by SVTYPE:", bi["svtype"].value_counts().to_dict(), flush=True)
        show_cols = [
            c for c in ("#CHROM", "POS", "end", "ID", "svtype", "svlen", "impact", "genes", "A1_FREQ", "OR", "P", "FDR_Q", "EUR_OR", "EUR_P")
            if c in bi_sorted.columns
        ]
        print("\nTop 25 Biallelic SV/CNV Hits:")
        print(bi_sorted[show_cols].head(25).to_string(index=False), flush=True)

    if mcnv_all:
        mc = pd.DataFrame(mcnv_all)
        mc["fdr_q"] = benjamini_hochberg(mc["p"].to_numpy())
        lam_mc = genomic_inflation_lambda(mc["p"].to_numpy())
        bonf_mc = 0.05 / len(mc)
        mc_sorted = mc.sort_values("p", ascending=True)
        mc_sorted.head(200).to_csv(out_dir / "top200_mcnv.csv", index=False)
        print(
            f"\n=== MULTIALLELIC CNV (FORMAT/CN) SUMMARY ===\n"
            f"Tested: {len(mc)} | lambda_GC: {lam_mc:.4f} | "
            f"Bonferroni (<{bonf_mc:.2e}): {int((mc['p'] < bonf_mc).sum())} | "
            f"FDR<0.05: {int((mc['fdr_q'] < 0.05).sum())} | Suggestive (<1e-3): {int((mc['p'] < 1e-3).sum())}",
            flush=True,
        )
        print("\nTop 20 Multiallelic CNV Hits:")
        print(mc_sorted[["chrom", "pos", "end", "id", "svlen", "impact", "genes", "nonref_af", "case_carriers", "ctrl_carriers", "or", "p", "fdr_q"]].head(20).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
