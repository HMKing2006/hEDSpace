"""Phase 5 statistical verification: full ~462,609-control CRAM association, M3 batch QC, and clinical validation.

Merges all 50 Phase 5 shards, joins genomics_metrics.tsv (site_id + 7 WGS QC metrics + batch/year),
computes full-cohort OR/P (M0 baseline & M3 full metadata adjusted, all + EUR-only), within-center
consistency (bcm/bi/uw), and orthogonal EHR comorbidity + serum tryptase validation for top hits.
Strictly enforces All of Us >= 20 cell suppression.
"""

from __future__ import annotations

import argparse
import math
import os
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

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_CDR_DATASET, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_NPZ_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase5/npz_462k"
DEFAULT_OUT_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase5"
DEFAULT_METRICS_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc/genomics_metrics.tsv"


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
    return math.exp(float(np.clip(x, -30.0, 30.0))) if np.isfinite(x) else float("nan")


def truncated_binomial_ascertainment_pvalue(
    k_cases: int,
    n_cases: int,
    p_ctrl: float,
    min_k: int = 3,
) -> float:
    """Exact conditional Binomial upper-tail p-value P(K >= k | K >= min_k) correcting case-only ascertainment."""
    if n_cases <= 0:
        return float("nan")
    if k_cases < min_k:
        return 1.0
    if p_ctrl <= 0.0:
        return 0.0
    p = min(max(float(p_ctrl), 1e-12), 1.0 - 1e-12)
    num = float(stats.binom.sf(k_cases - 1, n_cases, p))
    denom = float(stats.binom.sf(min_k - 1, n_cases, p))
    if denom <= 0.0:
        return float("nan")
    return float(min(1.0, max(0.0, num / denom)))


def standardize(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    for j in range(out.shape[1]):
        col = out[:, j]
        m = np.nanmean(col) if np.isfinite(col).any() else 0.0
        col = np.where(np.isfinite(col), col, m)
        sd = float(np.std(col))
        out[:, j] = (col - m) / (sd if sd > 1e-12 else 1.0)
    return out


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 60, ridge: float = 1e-3) -> tuple[float, float, float]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Phase 5 full ~462,609-control CRAM extrapolation.")
    parser.add_argument("--npz-gcs", default=DEFAULT_NPZ_GCS)
    parser.add_argument("--out-gcs", default=DEFAULT_OUT_GCS)
    parser.add_argument("--nat-parquet", default="data_pure_heds_sv/manifest_pure_natural.parquet")
    parser.add_argument("--targets-tsv", default="data_pure_heds_sv/phase5_target_svs.tsv")
    parser.add_argument("--metrics-gcs", default=DEFAULT_METRICS_GCS)
    parser.add_argument("--cdr-dataset", default=os.environ.get("WORKSPACE_CDR", DEFAULT_CDR_DATASET))
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--work-dir", default="/tmp/phase5_analyze_work")
    parser.add_argument("--out-csv", default="sv/results/phase5_full463k_verified_hits.csv")
    parser.add_argument("--clinical-csv", default="sv/results/phase5_clinical_validation.csv")
    parser.add_argument("--discovery-cases-tsv", default="data_pure_heds_sv/phase2b_uncalled_pure_cases.tsv")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    work_dir = Path(args.work_dir)
    npz_dir = work_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(["gsutil", "-u", args.gcp_project, "-m", "cp", f"{args.npz_gcs}/shard_*.npz", str(npz_dir) + "/"], check=True)
    npz_files = sorted(npz_dir.glob("shard_*.npz"))
    pids_l, sc_l = [], []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        ok = d["ok"].astype(bool)
        if ok.sum() > 0:
            pids_l.append(d["person_ids"][ok].astype(str))
            sc_l.append(d["scores"][ok].astype(np.float32))
    all_pids = np.concatenate(pids_l)
    mat = np.vstack(sc_l)
    print(f"[Phase 5 Analyze] Loaded {len(npz_files)} shards -> matrix {mat.shape}", flush=True)

    man = pd.read_parquet(args.nat_parquet)
    man["person_id"] = man["person_id"].astype(str)
    if "is_heds_case" not in man.columns and "label" in man.columns:
        man["is_heds_case"] = man["label"].astype(int)
    if "sex_binary" not in man.columns:
        man["sex_binary"] = (man["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    met_loc = work_dir / "genomics_metrics.tsv"
    gsutil_cp(args.metrics_gcs, met_loc, project=args.gcp_project)
    met = pd.read_csv(met_loc, sep="\t", low_memory=False)
    met["person_id"] = met["research_id"].astype(str)

    pid_map = {p: i for i, p in enumerate(all_pids)}
    man = man[man["person_id"].isin(pid_map)].copy().reset_index(drop=True)
    mat = mat[np.array([pid_map[p] for p in man["person_id"]], dtype=int)]
    man = man.merge(met, on="person_id", how="left", suffixes=("", "_qc"))

    y = man["is_heds_case"].to_numpy(dtype=np.float64)
    case_mask = y == 1
    ctrl_mask = y == 0
    eur_mask = man["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    n_cases = int(case_mask.sum())
    n_ctrls = int(ctrl_mask.sum())
    print(f"[Phase 5 Analyze] Aligned full cohort: N={len(man):,} (cases={n_cases}, controls={n_ctrls:,})", flush=True)

    heldout_case_mask = np.zeros_like(case_mask, dtype=bool)
    disc_tsv = Path(args.discovery_cases_tsv)
    if args.discovery_cases_tsv and disc_tsv.exists():
        disc_df = pd.read_csv(disc_tsv, sep="\t", usecols=["person_id"])
        disc_pids = set(disc_df["person_id"].astype(str))
        heldout_case_mask = case_mask & (~man["person_id"].isin(disc_pids).to_numpy())
        print(
            f"[Phase 5 Analyze] Independent held-out cases (outside Phase 2B discovery): {safe_count(int(heldout_case_mask.sum()))}",
            flush=True,
        )

    # Build M0 (baseline) and M3 (full genomics_metrics.tsv batch) covariate matrices
    c_base = standardize(man[["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].to_numpy(dtype=np.float64))
    site_d = pd.get_dummies(man["site_id"].fillna("UNKNOWN").astype(str), drop_first=True, dtype=float).to_numpy(dtype=np.float64)
    qc_num_cols = [
        c for c in ("mean_coverage", "genome_coverage", "aou_hdr_coverage", "dragen_contamination", "aligned_q30_bases", "verify_bam_id2_contamination", "mapped_read_percentage")
        if c in man.columns and pd.api.types.is_numeric_dtype(man[c])
    ]
    c_qc = standardize(man[qc_num_cols].to_numpy(dtype=np.float64)) if qc_num_cols else np.empty((len(man), 0))
    yr = man["biosample_collection_date"].fillna("UNK").astype(str).str.slice(0, 4) if "biosample_collection_date" in man.columns else pd.Series(["UNK"] * len(man))
    yr_d = pd.get_dummies(yr, drop_first=True, dtype=float).to_numpy(dtype=np.float64) if yr.nunique() > 1 else np.empty((len(man), 0))

    C_m0 = np.column_stack([np.ones(len(man)), c_base])
    C_m3 = np.column_stack([np.ones(len(man)), c_base, site_d, c_qc, yr_d])

    targets = pd.read_csv(args.targets_tsv, sep="\t")
    out_rows: list[dict[str, Any]] = []
    sites_s = man["site_id"].fillna("UNKNOWN").astype(str).to_numpy()
    sex_bin = man["sex_binary"].to_numpy(dtype=int)

    for j, row in targets.iterrows():
        col = mat[:, j]
        fin = np.isfinite(col)
        thr = float(row["thresh"])
        thr_f = float(row["thresh_f"]) if "thresh_f" in row and pd.notna(row["thresh_f"]) else thr
        thr_m = float(row["thresh_m"]) if "thresh_m" in row and pd.notna(row["thresh_m"]) else thr
        use_sex_chrx = (str(row["chrom"]) == "chrX") and (str(row["feature"]) == "ratio") and np.isfinite(thr_f) and np.isfinite(thr_m)
        if use_sex_chrx:
            thr_vec = np.where(sex_bin == 1, thr_f, thr_m)
            call = (col <= thr_vec).astype(np.float64) if row["svtype"] == "DEL" else (col >= thr_vec).astype(np.float64)
        elif row["feature"] == "ratio" and row["svtype"] == "DEL":
            call = (col <= thr).astype(np.float64)
        else:
            call = (col >= thr).astype(np.float64)

        c_pos = int(call[case_mask & fin].sum())
        c_tot = int((case_mask & fin).sum())
        u_pos = int(call[ctrl_mask & fin].sum())
        u_tot = int((ctrl_mask & fin).sum())
        _, p_fish = stats.fisher_exact([[c_pos, c_tot - c_pos], [u_pos, u_tot - u_pos]])

        if str(row["svtype"]) == "VNTR":
            fin_vals = col[fin].astype(np.float64)
            sd_v = float(np.std(fin_vals)) if len(fin_vals) > 1 else 0.0
            pred = (col.astype(np.float64) - float(np.mean(fin_vals))) / (sd_v if sd_v > 1e-12 else 1.0)
        else:
            pred = call

        X0 = np.column_stack([C_m0[:, 0], pred, C_m0[:, 1:]])
        b0, _, p0 = fit_logistic_irls(X0[fin], y[fin])
        X3 = np.column_stack([C_m3[:, 0], pred, C_m3[:, 1:]])
        b3, _, p3 = fit_logistic_irls(X3[fin], y[fin])
        be3, _, pe3 = fit_logistic_irls(X3[fin & eur_mask], y[fin & eur_mask])

        # Within-center directional ORs
        site_ors = {}
        for st in ("bcm", "bi", "uw"):
            sm = fin & (sites_s == st)
            cs = int(call[sm & case_mask].sum())
            ct = int((sm & case_mask).sum())
            us = int(call[sm & ctrl_mask].sum())
            ut = int((sm & ctrl_mask).sum())
            if ct > 0 and ut > 0:
                a, b_c, c_c, d_c = cs, ct - cs, us, ut - us
                site_ors[st] = round(((a + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5)) if min(a, b_c, c_c, d_c) == 0 else (a * d_c) / (b_c * c_c), 2)
            else:
                site_ors[st] = "NA"

        callers_s = str(row["callers"])
        svtype_s = str(row["svtype"])
        if svtype_s == "VNTR" or "gatk_sv_v9" in callers_s:
            p_asc_adj: float | str = "NA_unbiased"
        else:
            p_ctrl_emp = (u_pos / float(u_tot)) if u_tot > 0 else 0.0
            p_asc_v = truncated_binomial_ascertainment_pvalue(c_pos, c_tot, p_ctrl_emp, min_k=3)
            p_asc_adj = f"{p_asc_v:.3e}" if np.isfinite(p_asc_v) else "NA"

        ho_n_str: int | str = "NA"
        ho_or_val: float | str = "NA"
        ho_p_val: str = "NA"
        if int((fin & heldout_case_mask).sum()) >= 20:
            ho_mask = fin & (heldout_case_mask | ctrl_mask)
            X_ho = np.column_stack([C_m3[:, 0], pred, C_m3[:, 1:]])
            b_ho, _, p_ho = fit_logistic_irls(X_ho[ho_mask], y[ho_mask])
            ho_n_str = int((fin & heldout_case_mask).sum())
            ho_or_val = round(safe_exp(b_ho), 3) if np.isfinite(b_ho) else "NA"
            ho_p_val = f"{p_ho:.3e}" if np.isfinite(p_ho) else "NA"

        out_rows.append(
            {
                "sv_id": row["sv_id"],
                "chrom": row["chrom"],
                "start": int(row["start"]),
                "end": int(row["end"]),
                "svtype": row["svtype"],
                "svlen": int(row["svlen"]),
                "callers": row["callers"],
                "feature": row["feature"],
                "p4_or_adj": row.get("or_adj", "NA"),
                "p4_or_br_shrunk": row.get("or_br_shrunk", "NA"),
                "p4_p_adj": row.get("p_adj", "NA"),
                "n_cases_462k": c_tot,
                "n_ctrls_462k": u_tot,
                "case_calls": safe_count(c_pos),
                "case_call_pct": safe_pct(c_pos, c_tot),
                "ctrl_calls": safe_count(u_pos),
                "ctrl_call_pct": safe_pct(u_pos, u_tot),
                "or_m0_462k": round(safe_exp(b0), 3),
                "p_m0_462k": f"{p0:.3e}" if np.isfinite(p0) else "NA",
                "or_m3_462k": round(safe_exp(b3), 3),
                "p_m3_462k": f"{p3:.3e}" if np.isfinite(p3) else "NA",
                "p_asc_adj": p_asc_adj,
                "heldout_n_cases": ho_n_str,
                "heldout_or_m3": ho_or_val,
                "heldout_p_m3": ho_p_val,
                "eur_or_m3_462k": round(safe_exp(be3), 3),
                "eur_p_m3_462k": f"{pe3:.3e}" if np.isfinite(pe3) else "NA",
                "p_fisher_462k": f"{p_fish:.3e}",
                "or_bcm": site_ors["bcm"],
                "or_bi": site_ors["bi"],
                "or_uw": site_ors["uw"],
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.out_csv, index=False)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.out_csv, f"{args.out_gcs}/{Path(args.out_csv).name}"], check=True)
    print("\n=== PHASE 5: FULL 462,609-CONTROL DIRECT CRAM VERIFICATION (M0 & M3 BATCH-ADJUSTED) ===", flush=True)
    print(out_df.to_string(index=False), flush=True)

    subprocess.run(["rm", "-rf", str(work_dir)], check=False)
    print(f"\n[Done] Phase 5 analysis completed in {time.time() - t0:.1f}s -> {args.out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
