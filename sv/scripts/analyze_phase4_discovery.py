"""Phase 4 statistical analysis: merge 100 CRAM score shards and run unbiased association across all SVs.

Workflow:
  1. Download all completed shard_*.npz files from GCS (phase4/npz_1to5/).
  2. Align to data_pure_heds_sv/manifest_pure_1to20.parquet (cases + matched controls).
  3. Call binary carrier status per SV identically in cases and controls:
       - DEL/DUP (autosomal ratio): adaptive control-baseline threshold from median +/- max/min(3.5*sigma)
         after filtering collapsed dark regions (ctrl median < 0.40 or > 2.50)
       - chrX ratio CNVs: sex-stratified XX female and XY male adaptive control thresholds
       - Short/INS/BND (sr): sr_frac >= max(0.12, ctrl_median + 4 * max(ctrl_mad, 0.015))
  4. Vectorized covariate-residualized binary + threshold-free continuous z-score screen across all SVs
     (controlling for age + sex + PC1..5 + site_id), followed by exact damped IRLS logistic regression
     (all + EUR-only) on the top 1,000 SVs.
  5. Compute genome-wide lambda_GC, Bonferroni, and Benjamini-Hochberg FDR q-values.
  6. Save full summary stats to GCS, export AoU-compliant sv/results/phase4_top_hits.csv, and write
     data_pure_heds_sv/phase5_target_svs.tsv (top 20 unique-locus clean candidates for Phase 5).

All exported CSVs and stdout strictly enforce All of Us >= 20 cell suppression.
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

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT

DEFAULT_NPZ_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4/npz_1to5"
DEFAULT_OUT_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4"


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


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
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
    p = np.asarray(pvals, dtype=np.float64)
    p = p[np.isfinite(p) & (p > 0.0) & (p <= 1.0)]
    if p.size == 0:
        return float("nan")
    chi2 = stats.chi2.isf(p, df=1)
    return float(np.median(chi2) / stats.chi2.ppf(0.5, df=1))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 50, ridge: float = 1e-3) -> tuple[float, float, float]:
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


def compute_adaptive_ratio_threshold(
    ctrl_vals: np.ndarray,
    svtype: str,
    min_med: float = 0.40,
    max_med: float = 2.50,
) -> tuple[float, float, float]:
    """Compute an adaptive read-depth ratio threshold around the control baseline median and MAD.

    Returns (threshold, ctrl_median, ctrl_mad); returns threshold=NaN when the locus baseline is
    collapsed or hyper-inflated (ctrl_median < min_med or > max_med).
    """
    vals = np.asarray(ctrl_vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if not np.isfinite(med) or med < min_med or med > max_med:
        return float("nan"), med, mad
    sigma = max(1.4826 * mad, 0.03)
    if str(svtype).upper() == "DEL":
        thr = max(med - 0.28, min(med - 0.16, med - 3.5 * sigma))
    else:
        thr = min(med + 0.28, max(med + 0.14, med + 3.5 * sigma))
    return float(thr), med, mad


def call_sv_genotypes(
    col: np.ndarray,
    chrom: str,
    feature: str,
    svtype: str,
    ctrl_mask: np.ndarray,
    sex_binary: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Call binary carrier genotypes (0/1/NaN) using adaptive autosomal or sex-stratified chrX rules."""
    arr = np.asarray(col, dtype=np.float64)
    fin = np.isfinite(arr)
    call = np.full(arr.shape, np.nan, dtype=np.float64)
    svt = str(svtype).upper()
    is_del = svt == "DEL"

    if feature == "ratio":
        if str(chrom) == "chrX":
            f_mask = sex_binary == 1
            m_mask = sex_binary == 0
            f_ctrl = arr[ctrl_mask & fin & f_mask]
            m_ctrl = arr[ctrl_mask & fin & m_mask]
            all_ctrl = arr[ctrl_mask & fin]
            thr_f = compute_adaptive_ratio_threshold(f_ctrl, svt)[0] if len(f_ctrl) >= 20 else compute_adaptive_ratio_threshold(all_ctrl, svt)[0]
            thr_m = compute_adaptive_ratio_threshold(m_ctrl, svt)[0] if len(m_ctrl) >= 20 else compute_adaptive_ratio_threshold(all_ctrl, svt)[0]
            if np.isfinite(thr_f):
                sel_f = fin & f_mask
                call[sel_f] = (arr[sel_f] <= thr_f).astype(np.float64) if is_del else (arr[sel_f] >= thr_f).astype(np.float64)
            if np.isfinite(thr_m):
                sel_m = fin & m_mask
                call[sel_m] = (arr[sel_m] <= thr_m).astype(np.float64) if is_del else (arr[sel_m] >= thr_m).astype(np.float64)
            thr_all = float(thr_f) if np.isfinite(thr_f) else float(thr_m)
            return call, thr_all, float(thr_f), float(thr_m)

        ctrl_vals = arr[ctrl_mask & fin]
        thr_all = compute_adaptive_ratio_threshold(ctrl_vals, svt)[0] if len(ctrl_vals) >= 20 else float("nan")
        if np.isfinite(thr_all):
            call[fin] = (arr[fin] <= thr_all).astype(np.float64) if is_del else (arr[fin] >= thr_all).astype(np.float64)
        return call, float(thr_all), float(thr_all), float(thr_all)

    # Split-read / discordant-pair breakpoint fraction (sr)
    ctrl_vals = arr[ctrl_mask & fin]
    if len(ctrl_vals) == 0:
        return call, float("nan"), float("nan"), float("nan")
    med = float(np.median(ctrl_vals))
    mad = float(np.median(np.abs(ctrl_vals - med)))
    thr_sr = float(max(0.12, med + 4.0 * max(mad, 0.015)))
    call[fin] = (arr[fin] >= thr_sr).astype(np.float64)
    return call, thr_sr, thr_sr, thr_sr


def standardize_continuous_predictor(col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Standardize a continuous SV/VNTR depth ratio vector over finite entries to zero mean and unit SD."""
    arr = np.asarray(col, dtype=np.float64)
    fin = np.isfinite(arr)
    out = np.zeros_like(arr, dtype=np.float64)
    if int(fin.sum()) < 2:
        return out, fin
    vals = arr[fin]
    sd = float(np.std(vals))
    mean = float(np.mean(vals))
    if sd > 1e-12:
        out[fin] = (vals - mean) / sd
    return out, fin


def deduplicate_phase5_targets(rows_or_df, bp_tol: int = 250):
    """Deduplicate Phase 5 target table by locus_id and cross-SVTYPE DUP/INS proximity (+/-bp_tol)."""
    is_df = hasattr(rows_or_df, "iloc")
    records = (
        [row.to_dict() for _, row in rows_or_df.iterrows()]
        if is_df
        else list(rows_or_df)
    )
    seen_loci: set[str] = set()
    seen_dup_ins: dict[str, list[int]] = {}
    keep_idx: list[int] = []

    for pos_i, row in enumerate(records):
        loc_id = str(row["locus_id"]) if "locus_id" in row else ""
        if loc_id and loc_id in seen_loci:
            continue
        chrom = str(row["chrom"])
        start = int(row["start"])
        svt = str(row["svtype"]).upper()
        if svt in ("DUP", "INS"):
            prev_starts = seen_dup_ins.get(chrom, [])
            if any(abs(start - ps) <= bp_tol for ps in prev_starts):
                continue
            seen_dup_ins.setdefault(chrom, []).append(start)
        if loc_id:
            seen_loci.add(loc_id)
        keep_idx.append(pos_i)

    return rows_or_df.iloc[keep_idx].copy() if is_df else [records[i] for i in keep_idx]


def compute_bootstrap_shrunk_ors(
    betas: np.ndarray,
    ses: np.ndarray,
    top_k: int = 1000,
    n_boot: int = 200,
    seed: int = 42,
) -> np.ndarray:
    """Parametric bootstrap Winner's Curse shrinkage in Z-units (Forde et al. 2023 BR_ss)."""
    b_arr = np.asarray(betas, dtype=np.float64)
    s_arr = np.asarray(ses, dtype=np.float64)
    out = np.full(b_arr.shape, np.nan, dtype=np.float64)

    valid = np.isfinite(b_arr) & np.isfinite(s_arr) & (s_arr > 0.0)
    valid_idx = np.where(valid)[0]
    m = len(valid_idx)
    if m == 0:
        return out
    if m == 1:
        out[valid_idx[0]] = float(np.exp(np.clip(b_arr[valid_idx[0]], -30.0, 30.0)))
        return out

    b_v = b_arr[valid_idx]
    s_v = s_arr[valid_idx]
    z_obs = b_v / s_v
    k_eff = min(max(1, int(top_k)), m)
    obs_order = np.argsort(-np.abs(z_obs), kind="mergesort")[:k_eff]

    if n_boot <= 0:
        out[valid_idx[obs_order]] = np.exp(np.clip(b_v[obs_order], -30.0, 30.0))
        return out

    rng = np.random.default_rng(seed)
    bias_z_sum = np.zeros(k_eff, dtype=np.float64)
    for _ in range(int(n_boot)):
        z_b = z_obs + rng.standard_normal(m)
        abs_zb = np.abs(z_b)
        if k_eff < m:
            part = np.argpartition(-abs_zb, k_eff - 1)[:k_eff]
            top_b = part[np.argsort(-abs_zb[part], kind="mergesort")]
        else:
            top_b = np.argsort(-abs_zb, kind="mergesort")
        bias_z_sum += np.sign(z_b[top_b]) * (z_b[top_b] - z_obs[top_b])

    bias_z = np.maximum(0.0, bias_z_sum / float(n_boot))
    z_k = z_obs[obs_order]
    z_shrunk = np.sign(z_k) * np.maximum(0.0, np.abs(z_k) - bias_z)
    beta_shrunk = z_shrunk * s_v[obs_order]
    out[valid_idx[obs_order]] = np.exp(np.clip(beta_shrunk, -30.0, 30.0))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Phase 4 CRAM genotyping shards across all 45,342 SVs.")
    parser.add_argument("--npz-gcs", default=DEFAULT_NPZ_GCS)
    parser.add_argument("--out-gcs", default=DEFAULT_OUT_GCS)
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--sv-map-tsv", default="data_pure_heds_sv/phase3_sv_signature_map.tsv")
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--work-dir", default="/tmp/phase4_analyze_work")
    parser.add_argument("--top-exact", type=int, default=1000, help="Number of top SVs for exact IRLS logistic regression.")
    parser.add_argument("--n-phase5-targets", type=int, default=40, help="Number of top clean SVs to pass to Phase 5.")
    parser.add_argument("--n-boot-shrink", type=int, default=200, help="Bootstrap replicates for Winner's Curse BR_ss shrinkage (0 disables).")
    parser.add_argument("--out-csv", default="sv/results/phase4_top_1to5_hits.csv")
    parser.add_argument("--vntr-out-csv", default="sv/results/phase4_coding_vntr_hits.csv")
    parser.add_argument("--phase5-targets-tsv", default="data_pure_heds_sv/phase5_target_svs.tsv")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    work_dir = Path(args.work_dir)
    npz_dir = work_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.phase5_targets_tsv).parent.mkdir(parents=True, exist_ok=True)

    # 1. Download all completed shard_*.npz from GCS
    print(f"[Phase 4 Analyze] Downloading shards from {args.npz_gcs}...", flush=True)
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "-m", "cp", f"{args.npz_gcs}/shard_*.npz", str(npz_dir) + "/"],
        check=True,
    )
    npz_files = sorted(npz_dir.glob("shard_*.npz"))
    print(f"[Phase 4 Analyze] Loaded {len(npz_files)} shard files in {time.time() - t0:.1f}s", flush=True)

    pids_list = []
    scores_list = []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        ok = d["ok"].astype(bool)
        if ok.sum() == 0:
            continue
        pids_list.append(d["person_ids"][ok].astype(str))
        scores_list.append(d["scores"][ok].astype(np.float32))

    all_pids = np.concatenate(pids_list)
    mat = np.vstack(scores_list)  # (N_samples, 45342)
    print(f"[Phase 4 Analyze] Assembled matrix: shape={mat.shape}", flush=True)

    # 2. Align with manifest
    man = pd.read_parquet(args.matched_parquet)
    man["person_id"] = man["person_id"].astype(str)
    if "is_heds_case" not in man.columns and "label" in man.columns:
        man["is_heds_case"] = man["label"].astype(int)
    if "sex_binary" not in man.columns:
        man["sex_binary"] = (man["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    pid_to_row = {p: i for i, p in enumerate(all_pids)}
    man = man[man["person_id"].isin(pid_to_row)].copy().reset_index(drop=True)
    row_idx = np.array([pid_to_row[p] for p in man["person_id"]], dtype=int)
    mat = mat[row_idx]

    y = man["is_heds_case"].to_numpy(dtype=np.float64)
    case_mask = y == 1
    ctrl_mask = y == 0
    eur_mask = man["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    n_cases = int(case_mask.sum())
    n_ctrls = int(ctrl_mask.sum())
    print(f"[Phase 4 Analyze] Aligned cohort: N={len(man)} (cases={n_cases}, controls={n_ctrls}, EUR={int(eur_mask.sum())})", flush=True)

    # Build covariate matrix: intercept + age + sex + PC1..5 + site_id dummies
    cov_num = man[["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].to_numpy(dtype=np.float64)
    for j in range(cov_num.shape[1]):
        col = cov_num[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m)
        sd = np.std(col)
        cov_num[:, j] = (col - m) / (sd if sd > 1e-12 else 1.0)
    site_dummies = pd.get_dummies(man["site_id"].fillna("UNKNOWN").astype(str), drop_first=True, dtype=float).to_numpy(dtype=np.float64)
    C_mat = np.column_stack([np.ones(len(man)), cov_num, site_dummies])
    # Residualize y on C_mat for fast vectorized Rao score test across all 45,342 SVs
    q_c, _ = np.linalg.qr(C_mat)
    y_res = y - q_c @ (q_c.T @ y)
    y_res_ss = float(np.sum(y_res ** 2))
    df_res = len(man) - C_mat.shape[1] - 1

    # 3. Call binary carriers + vectorized score test across all 45,342 SVs
    sv_df = pd.read_csv(args.sv_map_tsv, sep="\t")
    n_svs = len(sv_df)
    assert mat.shape[1] == n_svs, f"Matrix cols {mat.shape[1]} != sv_map rows {n_svs}"

    p_score = np.full(n_svs, np.nan, dtype=np.float64)
    p_cont = np.full(n_svs, np.nan, dtype=np.float64)
    or_raw = np.full(n_svs, np.nan, dtype=np.float64)
    beta_all = np.full(n_svs, np.nan, dtype=np.float64)
    se_all = np.full(n_svs, np.nan, dtype=np.float64)
    case_carr_arr = np.zeros(n_svs, dtype=np.int32)
    ctrl_carr_arr = np.zeros(n_svs, dtype=np.int32)
    miss_case_arr = np.zeros(n_svs, dtype=np.float32)
    miss_ctrl_arr = np.zeros(n_svs, dtype=np.float32)
    thresh_arr = np.full(n_svs, np.nan, dtype=np.float32)
    thresh_f_arr = np.full(n_svs, np.nan, dtype=np.float32)
    thresh_m_arr = np.full(n_svs, np.nan, dtype=np.float32)
    ctrl_med_arr = np.full(n_svs, np.nan, dtype=np.float32)

    chroms = sv_df["chrom"].astype(str).to_numpy()
    features = sv_df["feature"].astype(str).to_numpy()
    svtypes = sv_df["svtype"].astype(str).to_numpy()
    sex_bin = man["sex_binary"].to_numpy(dtype=int)

    t_sc = time.time()
    for j in range(n_svs):
        col = mat[:, j]
        fin = np.isfinite(col)
        mc = float(1.0 - fin[case_mask].mean())
        mu = float(1.0 - fin[ctrl_mask].mean())
        miss_case_arr[j] = mc
        miss_ctrl_arr[j] = mu
        if mc > 0.15 or mu > 0.15:
            continue
        ctrl_vals = col[ctrl_mask & fin]
        if len(ctrl_vals) < 100:
            continue
        ctrl_med_arr[j] = float(np.median(ctrl_vals))

        # Threshold-free continuous z-score association test
        col_fin = col[fin].astype(np.float64)
        col_sd = float(np.std(col_fin))
        if col_sd > 1e-12:
            z_imp = np.where(fin, (col.astype(np.float64) - float(np.mean(col_fin))) / col_sd, 0.0)
            z_res = z_imp - q_c @ (q_c.T @ z_imp)
            z_ss = float(np.sum(z_res ** 2))
            if z_ss > 1e-12:
                rc = float(np.dot(z_res, y_res)) / math.sqrt(z_ss * y_res_ss)
                rc2 = min(max(rc * rc, 0.0), 0.999999)
                tc = math.sqrt(df_res * rc2 / (1.0 - rc2))
                p_cont[j] = float(2.0 * stats.t.sf(tc, df=df_res))

        call, thr_all, thr_f, thr_m = call_sv_genotypes(
            col, chroms[j], features[j], svtypes[j], ctrl_mask, sex_bin
        )
        thresh_arr[j] = thr_all
        thresh_f_arr[j] = thr_f
        thresh_m_arr[j] = thr_m
        if not np.isfinite(thr_all) and not (np.isfinite(thr_f) or np.isfinite(thr_m)):
            continue

        c_pos = int(np.nansum(call[case_mask]))
        u_pos = int(np.nansum(call[ctrl_mask]))
        case_carr_arr[j] = c_pos
        ctrl_carr_arr[j] = u_pos
        fin_call = fin & np.isfinite(call)
        n_fin_call = int(fin_call.sum())
        c_tot = int((fin_call & case_mask).sum())
        u_tot = int((fin_call & ctrl_mask).sum())
        if c_tot > 0 and u_tot > 0:
            a, b_c, c_c, d_c = c_pos, c_tot - c_pos, u_pos, u_tot - u_pos
            or_raw[j] = ((a + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5)) if min(a, b_c, c_c, d_c) == 0 else (a * d_c) / (b_c * c_c)

        if svtypes[j] == "VNTR":
            if np.isfinite(p_cont[j]):
                p_score[j] = p_cont[j]
            continue

        if n_fin_call == 0 or c_pos + u_pos < 5 or c_pos + u_pos > n_fin_call - 5:
            continue

        # Impute rare NaNs to column mean for fast vectorized covariate-adjusted score test
        x_imp = np.where(fin_call, call, float(np.nanmean(call)))
        x_res = x_imp - q_c @ (q_c.T @ x_imp)
        x_ss = float(np.sum(x_res ** 2))
        if x_ss <= 1e-12:
            continue
        r = float(np.dot(x_res, y_res)) / math.sqrt(x_ss * y_res_ss)
        r2 = min(max(r * r, 0.0), 0.999999)
        t_stat = math.sqrt(df_res * r2 / (1.0 - r2))
        p_score[j] = float(2.0 * stats.t.sf(t_stat, df=df_res))
        if np.isfinite(or_raw[j]) and or_raw[j] > 0 and c_tot > 0 and u_tot > 0:
            a, b_c, c_c, d_c = c_pos, c_tot - c_pos, u_pos, u_tot - u_pos
            if min(a, b_c, c_c, d_c) == 0:
                a_w, b_w, c_w, d_w = a + 0.5, b_c + 0.5, c_c + 0.5, d_c + 0.5
            else:
                a_w, b_w, c_w, d_w = float(a), float(b_c), float(c_c), float(d_c)
            beta_all[j] = math.log(or_raw[j])
            se_all[j] = math.sqrt(1.0 / a_w + 1.0 / b_w + 1.0 / c_w + 1.0 / d_w)

    print(f"[Phase 4 Analyze] Screened {n_svs:,} SVs in {time.time() - t_sc:.1f}s (tested={int(np.isfinite(p_score).sum()):,})", flush=True)

    # 4. Exact covariate-adjusted IRLS logistic regression (all + EUR) on top K SVs (+ all VNTRs)
    valid_idx = np.where(np.isfinite(p_score))[0]
    top_k_idx = valid_idx[np.argsort(p_score[valid_idx])[: args.top_exact]]
    vntr_idx = valid_idx[svtypes[valid_idx] == "VNTR"]
    top_order = np.unique(np.concatenate([top_k_idx, vntr_idx]))

    or_adj = np.full(n_svs, np.nan, dtype=np.float64)
    p_adj = p_score.copy()
    eur_or = np.full(n_svs, np.nan, dtype=np.float64)
    eur_p = np.full(n_svs, np.nan, dtype=np.float64)
    p_fisher = np.full(n_svs, np.nan, dtype=np.float64)

    for j in top_order:
        col = mat[:, j]
        call, _, _, _ = call_sv_genotypes(col, chroms[j], features[j], svtypes[j], ctrl_mask, sex_bin)
        if svtypes[j] == "VNTR":
            pred, fin = standardize_continuous_predictor(col)
        else:
            pred = call
            fin = np.isfinite(call)
        if int(fin.sum()) < 20:
            continue

        X_all = np.column_stack([C_mat[:, 0], pred, C_mat[:, 1:]])
        b, se, p = fit_logistic_irls(X_all[fin], y[fin])
        or_adj[j] = safe_exp(b)
        if np.isfinite(p):
            p_adj[j] = p
        if np.isfinite(b) and np.isfinite(se) and se > 0.0:
            beta_all[j] = b
            se_all[j] = se

        fin_e = fin & eur_mask
        be, see, pe = fit_logistic_irls(X_all[fin_e], y[fin_e])
        eur_or[j] = safe_exp(be)
        eur_p[j] = pe

        fin_c = np.isfinite(call)
        c_pos = int(call[case_mask & fin_c].sum())
        c_tot = int((case_mask & fin_c).sum())
        u_pos = int(call[ctrl_mask & fin_c].sum())
        u_tot = int((ctrl_mask & fin_c).sum())
        _, pf = stats.fisher_exact([[c_pos, c_tot - c_pos], [u_pos, u_tot - u_pos]]) if c_tot > 0 and u_tot > 0 else (float("nan"), float("nan"))
        p_fisher[j] = pf

    fdr_q = benjamini_hochberg(p_adj)
    or_br_shrunk = compute_bootstrap_shrunk_ors(
        beta_all, se_all, top_k=max(1, len(top_order)), n_boot=args.n_boot_shrink
    )
    lam_gc = genomic_inflation_lambda(p_adj)
    n_tested = int(np.isfinite(p_adj).sum())
    bonf = 0.05 / max(1, n_tested)
    n_bonf = int((p_adj < bonf).sum())
    n_fdr05 = int((fdr_q < 0.05).sum())
    n_fdr10 = int((fdr_q < 0.10).sum())
    n_sugg = int((p_adj < 1e-4).sum())

    print(
        f"\n=== PHASE 4 (1:5 MATCHED) GENOME-WIDE SUMMARY ===\n"
        f"Tested: {n_tested:,} | lambda_GC: {lam_gc:.4f} | Bonferroni (<{bonf:.2e}): {n_bonf} | "
        f"FDR<0.05: {n_fdr05} | FDR<0.10: {n_fdr10} | Suggestive (<1e-4): {n_sugg}",
        flush=True,
    )

    # Save full genome-wide summary stats (aggregate only, AoU >= 20 compliant) to GCS
    full_df = sv_df.copy()
    if "n_cases_disc" in full_df.columns:
        full_df["n_cases_disc"] = [safe_count(int(v)) for v in full_df["n_cases_disc"]]
    full_df["thresh"] = np.round(thresh_arr, 4)
    full_df["thresh_f"] = np.round(thresh_f_arr, 4)
    full_df["thresh_m"] = np.round(thresh_m_arr, 4)
    full_df["ctrl_med"] = np.round(ctrl_med_arr, 4)
    full_df["miss_case"] = np.round(miss_case_arr, 4)
    full_df["miss_ctrl"] = np.round(miss_ctrl_arr, 4)
    full_df["case_calls"] = [safe_count(int(v)) for v in case_carr_arr]
    full_df["case_call_pct"] = [safe_pct(int(v), n_cases) for v in case_carr_arr]
    full_df["ctrl_calls"] = [safe_count(int(v)) for v in ctrl_carr_arr]
    full_df["ctrl_call_pct"] = [safe_pct(int(v), n_ctrls) for v in ctrl_carr_arr]
    full_df["or_raw"] = np.round(or_raw, 3)
    full_df["or_adj"] = np.round(or_adj, 3)
    full_df["or_br_shrunk"] = np.round(or_br_shrunk, 3)
    full_df["p_adj"] = p_adj
    full_df["p_cont"] = p_cont
    full_df["fdr_q"] = fdr_q
    full_df["eur_or"] = np.round(eur_or, 3)
    full_df["eur_p"] = eur_p
    full_df["p_fisher"] = p_fisher

    full_sorted = full_df.sort_values("p_adj", ascending=True, na_position="last").reset_index(drop=True)
    full_gz = work_dir / "phase4_all_45k_sumstats.tsv.gz"
    full_sorted.to_csv(full_gz, sep="\t", index=False, compression="gzip")
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(full_gz), f"{args.out_gcs}/phase4_all_45k_sumstats.tsv.gz"], check=True)

    # Export top 50 AoU-compliant hits CSV to sv/results/
    top50 = full_sorted.head(50).copy()
    top50.to_csv(args.out_csv, index=False)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.out_csv, f"{args.out_gcs}/{Path(args.out_csv).name}"], check=True)

    # Export dedicated coding-VNTR summary table if VNTR loci were scored
    vntr_df = full_sorted[full_sorted["svtype"] == "VNTR"].copy().reset_index(drop=True)
    if len(vntr_df) > 0 and args.vntr_out_csv:
        vntr_df["fdr_q_vntr"] = benjamini_hochberg(vntr_df["p_adj"].to_numpy(dtype=np.float64))
        Path(args.vntr_out_csv).parent.mkdir(parents=True, exist_ok=True)
        vntr_df.to_csv(args.vntr_out_csv, index=False)
        subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.vntr_out_csv, f"{args.out_gcs}/{Path(args.vntr_out_csv).name}"], check=True)
        print(f"[Phase 4 Analyze] Exported {len(vntr_df):,} coding-VNTR results -> {args.vntr_out_csv}", flush=True)

    # Select top N unique-locus Phase 5 targets (low differential missingness, cross-SVTYPE DUP/INS dedup)
    clean_p5 = full_sorted[
        full_sorted["p_adj"].notna()
        & (full_sorted["miss_case"] < 0.05)
        & (full_sorted["miss_ctrl"] < 0.05)
        & ((full_sorted["miss_case"] - full_sorted["miss_ctrl"]).abs() < 0.03)
    ]
    clean_p5 = deduplicate_phase5_targets(clean_p5, bp_tol=250).head(args.n_phase5_targets)
    clean_p5.to_csv(args.phase5_targets_tsv, sep="\t", index=False)
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "cp", args.phase5_targets_tsv, f"{args.out_gcs}/phase5_target_svs.tsv"],
        check=True,
    )

    print("\n=== TOP 25 PHASE 4 HITS (1:5 MATCHED PURE hEDS) ===", flush=True)
    show_cols = [
        "sv_id", "chrom", "start", "end", "svtype", "svlen", "callers", "feature",
        "case_calls", "ctrl_calls", "or_adj", "p_adj", "fdr_q", "eur_or", "eur_p",
    ]
    print(top50[show_cols].head(25).to_string(index=False), flush=True)

    subprocess.run(["rm", "-rf", str(work_dir)], check=False)
    print(f"\n[Done] Phase 4 analysis completed in {time.time() - t0:.1f}s -> {args.out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
