"""Cross-check Study A SV/CNV hits (AoU_srWGS_SV.v9) inside Study B's 45,342-SV map & Phase 4 CRAM matrix.

Evaluates whether Study A hits (TPSAB1, TRIM52, PLCB1, NUDT12, CACNA1H, BRD1, plus the top ~26 hits from
step1_top_hits_qc_81k.csv) are present in Study B's unbiased n>=3 case catalog and how they perform across:
  1. All aligned Phase 4 pure participants (526 cases vs 2,624 1:5 controls).
  2. Strictly independent unseen pure cases (in_gatk_sv == 0 cases vs 2,624 controls).
  3. Threshold-free continuous z-score regression + EUR-only + AoU Genome Center (bcm/bi/uw) ORs.
  4. Threshold-sensitivity sweeps for TPSAB1, TRIM52, NUDT12, and BRD1 (testing calibrated vs fixed cutoffs).

All exported CSVs and stdout strictly enforce All of Us >= 20 cell suppression and contain zero participant IDs.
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
from hedspace.pgen_io import gsutil_cp

DEFAULT_PHASE3_MAP_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase3/phase3_sv_signature_map.tsv"
DEFAULT_PHASE4_NPZ_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4/npz_1to5"
DEFAULT_PHASE4_OUT_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4"
DEFAULT_STEP1_QC_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_refined_opt12_ge2/sv_cnv_validation/step1_top_hits_qc_81k.csv"

# 6 priority Study A loci from sv/scripts/genotype_sv_from_crams.py
PRIORITY_STUDY_A_LOCI: list[dict[str, Any]] = [
    {
        "studyA_label": "TPSAB1_DUP_45kb",
        "studyA_id": "AoU_srWGS_SV.v9.DUP_chr16_shard0_401",
        "studyA_gene": "TPSAB1/TPSB2/TPSD1",
        "chrom": "chr16",
        "start": 1224738,
        "end": 1270363,
        "svtype": "DUP",
        "svlen": 45625,
    },
    {
        "studyA_label": "TRIM52_DUP_351bp",
        "studyA_id": "AoU_srWGS_SV.v9.DUP_chr5_shard5_957",
        "studyA_gene": "TRIM52",
        "chrom": "chr5",
        "start": 181272737,
        "end": 181273087,
        "svtype": "DUP",
        "svlen": 351,
    },
    {
        "studyA_label": "PLCB1_DUP_82bp",
        "studyA_id": "AoU_srWGS_SV.v9.DUP_chr20_shard0_965",
        "studyA_gene": "PLCB1",
        "chrom": "chr20",
        "start": 8594431,
        "end": 8594512,
        "svtype": "DUP",
        "svlen": 82,
    },
    {
        "studyA_label": "NUDT12_DEL_26.5kb",
        "studyA_id": "AoU_srWGS_SV.v9.DEL_chr5_shard2_7428",
        "studyA_gene": "NUDT12",
        "chrom": "chr5",
        "start": 104172426,
        "end": 104198882,
        "svtype": "DEL",
        "svlen": 26456,
    },
    {
        "studyA_label": "CACNA1H_DEL_98bp",
        "studyA_id": "AoU_srWGS_SV.v9.DEL_chr16_shard0_990",
        "studyA_gene": "CACNA1H",
        "chrom": "chr16",
        "start": 1173798,
        "end": 1173895,
        "svtype": "DEL",
        "svlen": 98,
    },
    {
        "studyA_label": "BRD1_DEL_5.8kb",
        "studyA_id": "AoU_srWGS_SV.v9.DEL_chr22_shard1_2216",
        "studyA_gene": "BRD1",
        "chrom": "chr22",
        "start": 49383495,
        "end": 49389335,
        "svtype": "DEL",
        "svlen": 5840,
    },
]

SENSITIVITY_TARGETS = {"TPSAB1_DUP_45kb", "TRIM52_DUP_351bp", "NUDT12_DEL_26.5kb", "BRD1_DEL_5.8kb"}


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


def norm_chrom(chrom: Any) -> str:
    s = str(chrom).strip()
    return s if s.startswith("chr") else f"chr{s}"


def haldane_or(c_pos: int, c_tot: int, u_pos: int, u_tot: int) -> float:
    if c_tot <= 0 or u_tot <= 0:
        return float("nan")
    a, b_c, c_c, d_c = c_pos, c_tot - c_pos, u_pos, u_tot - u_pos
    if min(a, b_c, c_c, d_c) == 0:
        return float(((a + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5)))
    return float((a * d_c) / (b_c * c_c))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 50, ridge: float = 1e-3) -> tuple[float, float, float]:
    """Damped IRLS logistic regression with small L2 ridge; returns (beta_1, se_1, p_1)."""
    if len(y) < 10 or float(np.sum(y == 1)) < 1 or float(np.sum(y == 0)) < 1:
        return float("nan"), float("nan"), float("nan")
    x1 = X[:, 1]
    if float(np.nanstd(x1)) <= 1e-12:
        return float("nan"), float("nan"), float("nan")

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


def load_study_a_loci(step1_csv: Path) -> list[dict[str, Any]]:
    import pandas as pd

    loci: list[dict[str, Any]] = list(PRIORITY_STUDY_A_LOCI)
    seen_ids = {str(r["studyA_id"]) for r in loci}

    if not step1_csv.exists():
        print("[CrossCheck] step1_top_hits_qc_81k.csv not found; using 6 priority loci only.", flush=True)
        return loci

    try:
        df = pd.read_csv(step1_csv)
    except Exception as exc:
        print(f"[CrossCheck] Warning: failed to read {step1_csv} ({exc}); using 6 priority loci only.", flush=True)
        return loci

    print(f"[CrossCheck] Loaded {len(df)} Study A hits from {step1_csv.name}; columns={list(df.columns)}", flush=True)
    for idx, row in df.iterrows():
        vid = str(row.get("ID") or row.get("id") or row.get("sv_id") or f"StudyA_row_{idx}")
        if vid in seen_ids:
            continue
        chrom_raw = row.get("chrom") or row.get("CHR") or row.get("#CHROM")
        pos_raw = row.get("start") if "start" in row and pd.notna(row["start"]) else row.get("pos") or row.get("POS")
        if pd.isna(chrom_raw) or pd.isna(pos_raw):
            continue
        start = int(pos_raw)
        svtype = str(row.get("svtype") or row.get("SVTYPE") or "UNK").upper()
        svlen_raw = row.get("svlen") if "svlen" in row and pd.notna(row["svlen"]) else row.get("SVLEN")
        svlen = abs(int(svlen_raw)) if pd.notna(svlen_raw) else 1
        if "end" in row and pd.notna(row["end"]):
            end = int(row["end"])
        else:
            end = start + (svlen if svtype in ("DEL", "DUP", "INV") and svlen > 1 else 1)
        gene = str(row.get("genes") or row.get("gene") or "").strip() or "intergenic"
        gene_short = gene.split(",")[0].strip() if gene not in ("", "nan", "None") else "intergenic"
        loci.append(
            {
                "studyA_label": f"{gene_short}_{svtype}_{svlen}bp",
                "studyA_id": vid,
                "studyA_gene": gene,
                "chrom": norm_chrom(chrom_raw),
                "start": start,
                "end": max(start + 1, end),
                "svtype": svtype,
                "svlen": svlen,
            }
        )
        seen_ids.add(vid)

    print(f"[CrossCheck] Total unique Study A loci to query: {len(loci)}", flush=True)
    return loci


def match_study_b_svs(locus: dict[str, Any], sv_df: Any) -> list[dict[str, Any]]:
    a_chr = locus["chrom"]
    a_s = int(locus["start"])
    a_e = max(a_s + 1, int(locus["end"]))
    a_len = max(1, int(locus["svlen"]))
    a_type = str(locus["svtype"]).upper()
    pad = 20000 if a_len >= 5000 else 5000

    sub = sv_df[
        (sv_df["chrom"] == a_chr)
        & (sv_df["end"] >= a_s - pad)
        & (sv_df["start"] <= a_e + pad)
    ]
    if len(sub) == 0:
        return []

    a_mid = 0.5 * (a_s + a_e)
    matches: list[dict[str, Any]] = []
    for idx, r in sub.iterrows():
        b_s = int(r["start"])
        b_e = max(b_s + 1, int(r["end"]))
        b_type = str(r["svtype"]).upper()
        b_mid = 0.5 * (b_s + b_e)
        inter = max(0, min(a_e, b_e) - max(a_s, b_s))
        union = max(1, max(a_e, b_e) - min(a_s, b_s))
        recip_ov = min(inter / max(1, a_e - a_s), inter / max(1, b_e - b_s))
        gap_dist = 0 if inter > 0 else min(abs(a_s - b_e), abs(b_s - a_e))
        mid_dist = abs(a_mid - b_mid)
        same_type = 1 if b_type == a_type else 0
        matches.append(
            {
                "sv_idx": int(idx),
                "sv_id": str(r["sv_id"]),
                "same_svtype": same_type,
                "recip_overlap": round(float(recip_ov), 4),
                "jaccard_overlap": round(float(inter / union), 4),
                "bp_dist": int(gap_dist),
                "mid_dist": round(float(mid_dist), 1),
            }
        )

    matches.sort(
        key=lambda m: (
            -m["same_svtype"],
            -m["recip_overlap"],
            m["bp_dist"],
            m["mid_dist"],
        )
    )
    return matches[:5]


def default_threshold(col: np.ndarray, ctrl_mask: np.ndarray, fin: np.ndarray, feature: str, svtype: str) -> float:
    if feature == "ratio":
        return 0.72 if svtype == "DEL" else 1.28
    ctrl_vals = col[ctrl_mask & fin]
    if len(ctrl_vals) == 0:
        return 0.12
    med = float(np.median(ctrl_vals))
    mad = float(np.median(np.abs(ctrl_vals - med)))
    return float(max(0.12, med + 4.0 * max(mad, 0.015)))


def call_from_threshold(col: np.ndarray, thr: float, feature: str, svtype: str) -> np.ndarray:
    if feature == "ratio" and svtype == "DEL":
        return (col <= thr).astype(np.float64)
    return (col >= thr).astype(np.float64)


def run_binary_metrics(
    call: np.ndarray,
    fin: np.ndarray,
    C_mat: np.ndarray,
    y: np.ndarray,
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    eur_mask: np.ndarray,
    indep_mask: np.ndarray,
    sites_s: np.ndarray,
) -> dict[str, Any]:
    # Full Phase 4 aligned cohort
    m_all = fin
    c_pos = int(call[m_all & case_mask].sum())
    c_tot = int((m_all & case_mask).sum())
    u_pos = int(call[m_all & ctrl_mask].sum())
    u_tot = int((m_all & ctrl_mask).sum())
    _, p_fish = stats.fisher_exact([[c_pos, c_tot - c_pos], [u_pos, u_tot - u_pos]]) if c_tot > 0 and u_tot > 0 else (float("nan"), float("nan"))

    X_all = np.column_stack([C_mat[:, 0], call, C_mat[:, 1:]])
    b_all, _, p_all = fit_logistic_irls(X_all[m_all], y[m_all])
    m_eur = m_all & eur_mask
    be, _, pe = fit_logistic_irls(X_all[m_eur], y[m_eur])

    site_ors: dict[str, Any] = {}
    for st in ("bcm", "bi", "uw"):
        sm = m_all & (sites_s == st)
        cs = int(call[sm & case_mask].sum())
        ct = int((sm & case_mask).sum())
        us = int(call[sm & ctrl_mask].sum())
        ut = int((sm & ctrl_mask).sum())
        sor = haldane_or(cs, ct, us, ut)
        site_ors[st] = round(sor, 2) if np.isfinite(sor) else "NA"

    # Strictly independent unseen cases (in_gatk_sv == 0 cases vs all 2,624 controls)
    m_ind = fin & indep_mask
    ic_pos = int(call[m_ind & case_mask].sum())
    ic_tot = int((m_ind & case_mask).sum())
    bi, _, pi = fit_logistic_irls(X_all[m_ind], y[m_ind])
    m_ind_e = m_ind & eur_mask
    bie, _, pie = fit_logistic_irls(X_all[m_ind_e], y[m_ind_e])

    return {
        "case_calls": safe_count(c_pos),
        "case_call_pct": safe_pct(c_pos, c_tot),
        "ctrl_calls": safe_count(u_pos),
        "ctrl_call_pct": safe_pct(u_pos, u_tot),
        "or_p4_all": round(safe_exp(b_all), 3) if np.isfinite(b_all) else "NA",
        "p_p4_all": f"{p_all:.3e}" if np.isfinite(p_all) else "NA",
        "eur_or_p4": round(safe_exp(be), 3) if np.isfinite(be) else "NA",
        "eur_p_p4": f"{pe:.3e}" if np.isfinite(pe) else "NA",
        "p_fisher_p4": f"{p_fish:.3e}" if np.isfinite(p_fish) else "NA",
        "or_bcm": site_ors["bcm"],
        "or_bi": site_ors["bi"],
        "or_uw": site_ors["uw"],
        "indep_case_calls": safe_count(ic_pos),
        "indep_case_pct": safe_pct(ic_pos, ic_tot),
        "or_p4_indep": round(safe_exp(bi), 3) if np.isfinite(bi) else "NA",
        "p_p4_indep": f"{pi:.3e}" if np.isfinite(pi) else "NA",
        "eur_or_indep": round(safe_exp(bie), 3) if np.isfinite(bie) else "NA",
        "eur_p_indep": f"{pie:.3e}" if np.isfinite(pie) else "NA",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-check Study A hits inside Study B Phase 3/4.")
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--sv-map-tsv", default="data_pure_heds_sv/phase3_sv_signature_map.tsv")
    parser.add_argument("--phase3-map-gcs", default=DEFAULT_PHASE3_MAP_GCS)
    parser.add_argument("--npz-gcs", default=DEFAULT_PHASE4_NPZ_GCS)
    parser.add_argument("--out-gcs", default=DEFAULT_PHASE4_OUT_GCS)
    parser.add_argument("--step1-qc-gcs", default=DEFAULT_STEP1_QC_GCS)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--work-dir", default="/tmp/crosscheck_work")
    parser.add_argument("--out-csv", default="sv/results/studyA_in_studyB_crosscheck.csv")
    parser.add_argument("--sens-csv", default="sv/results/studyA_in_studyB_threshold_sensitivity.csv")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    work_dir = Path(args.work_dir)
    npz_dir = work_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)

    # 1. Obtain Study A loci table (6 priority + top ~26 from step1_top_hits_qc_81k.csv if accessible)
    step1_local = work_dir / "step1_top_hits_qc_81k.csv"
    try:
        gsutil_cp(args.step1_qc_gcs, step1_local, project=args.gcp_project)
    except Exception as exc:
        print(f"[CrossCheck] Note: could not download {args.step1_qc_gcs} ({exc})", flush=True)
    study_a_loci = load_study_a_loci(step1_local)

    # 2. Load Study B Phase 3 SV map
    sv_map_path = Path(args.sv_map_tsv)
    if not sv_map_path.exists():
        sv_map_path = work_dir / "phase3_sv_signature_map.tsv"
        gsutil_cp(args.phase3_map_gcs, sv_map_path, project=args.gcp_project)
    sv_df = pd.read_csv(sv_map_path, sep="\t")
    sv_df["chrom"] = sv_df["chrom"].map(norm_chrom)
    print(f"[CrossCheck] Loaded Study B Phase 3 SV map: {len(sv_df):,} SVs from {sv_map_path}", flush=True)

    # 3. Download Phase 4 summary stats (for p4_rank & p4_fdr_q) and shards
    sumstats_gz = work_dir / "phase4_all_45k_sumstats.tsv.gz"
    gsutil_cp(f"{args.out_gcs}/phase4_all_45k_sumstats.tsv.gz", sumstats_gz, project=args.gcp_project)
    p4_df = pd.read_csv(sumstats_gz, sep="\t")
    tested_df = p4_df[p4_df["p_adj"].notna()].sort_values("p_adj", ascending=True).reset_index(drop=True)
    n_p4_tested = len(tested_df)
    rank_lookup = {str(sv_id): i + 1 for i, sv_id in enumerate(tested_df["sv_id"])}
    fdr_lookup = {str(r["sv_id"]): r["fdr_q"] for _, r in p4_df.iterrows()}
    print(f"[CrossCheck] Phase 4 tested SVs with finite p_adj: {n_p4_tested:,}", flush=True)

    print(f"[CrossCheck] Downloading Phase 4 shards from {args.npz_gcs}...", flush=True)
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "-m", "cp", f"{args.npz_gcs}/shard_*.npz", str(npz_dir) + "/"],
        check=True,
    )
    npz_files = sorted(npz_dir.glob("shard_*.npz"))
    pids_list, scores_list = [], []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        ok = d["ok"].astype(bool)
        if ok.sum() == 0:
            continue
        pids_list.append(d["person_ids"][ok].astype(str))
        scores_list.append(d["scores"][ok].astype(np.float32))
    all_pids = np.concatenate(pids_list)
    mat = np.vstack(scores_list)
    print(f"[CrossCheck] Assembled Phase 4 CRAM matrix: shape={mat.shape}", flush=True)

    # 4. Align to manifest_pure_1to20.parquet (matching analyze_phase4_discovery.py exactly)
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
    assert mat.shape[1] == len(sv_df), f"Matrix cols {mat.shape[1]} != sv_map rows {len(sv_df)}"

    y = man["is_heds_case"].to_numpy(dtype=np.float64)
    case_mask = y == 1
    ctrl_mask = y == 0
    eur_mask = man["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    if "in_gatk_sv" in man.columns:
        in_gatk = man["in_gatk_sv"].fillna(0).to_numpy(dtype=int) == 1
    else:
        in_gatk = np.zeros(len(man), dtype=bool)
    indep_mask = ctrl_mask | (case_mask & (~in_gatk))

    n_cases_all = int(case_mask.sum())
    n_cases_indep = int((case_mask & indep_mask).sum())
    n_ctrls = int(ctrl_mask.sum())
    print(
        f"[CrossCheck] Aligned cohort: N={len(man):,} (cases_all={n_cases_all}, cases_unseen={n_cases_indep}, controls={n_ctrls}, EUR={int(eur_mask.sum()):,})",
        flush=True,
    )

    cov_num = man[["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].to_numpy(dtype=np.float64)
    for j in range(cov_num.shape[1]):
        col = cov_num[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m)
        sd = np.std(col)
        cov_num[:, j] = (col - m) / (sd if sd > 1e-12 else 1.0)
    sites_s = man["site_id"].fillna("UNKNOWN").astype(str).to_numpy()
    site_dummies = pd.get_dummies(man["site_id"].fillna("UNKNOWN").astype(str), drop_first=True, dtype=float).to_numpy(dtype=np.float64)
    C_mat = np.column_stack([np.ones(len(man)), cov_num, site_dummies])

    # 5. Match & score each Study A hit
    crosscheck_rows: list[dict[str, Any]] = []
    sens_rows: list[dict[str, Any]] = []

    for locus in study_a_loci:
        matches = match_study_b_svs(locus, sv_df)
        if not matches:
            crosscheck_rows.append(
                {
                    "studyA_label": locus["studyA_label"],
                    "studyA_id": locus["studyA_id"],
                    "studyA_gene": locus["studyA_gene"],
                    "studyA_chrom": locus["chrom"],
                    "studyA_start": locus["start"],
                    "studyA_end": locus["end"],
                    "studyA_svtype": locus["svtype"],
                    "studyA_svlen": locus["svlen"],
                    "match_status": "NOT_IN_PHASE3_MAP",
                    "studyB_sv_id": "NONE",
                }
            )
            continue

        for m in matches:
            sv_idx = m["sv_idx"]
            sv_row = sv_df.iloc[sv_idx]
            sv_id = m["sv_id"]
            feature = str(sv_row["feature"])
            svtype = str(sv_row["svtype"])

            col = mat[:, sv_idx].astype(np.float64)
            fin = np.isfinite(col)
            thr_def = default_threshold(col, ctrl_mask, fin, feature, svtype)
            call_def = call_from_threshold(col, thr_def, feature, svtype)
            bin_stats = run_binary_metrics(call_def, fin, C_mat, y, case_mask, ctrl_mask, eur_mask, indep_mask, sites_s)

            # Threshold-free continuous z-scored score regression
            fin_vals = col[fin]
            sd_c = float(np.std(fin_vals)) if len(fin_vals) > 0 else 0.0
            z_col = np.where(fin, (col - float(np.mean(fin_vals))) / (sd_c if sd_c > 1e-12 else 1.0), 0.0) if len(fin_vals) > 0 else np.zeros_like(col)
            Xc = np.column_stack([C_mat[:, 0], z_col, C_mat[:, 1:]])
            bc_all, _, pc_all = fit_logistic_irls(Xc[fin], y[fin])
            bc_ind, _, pc_ind = fit_logistic_irls(Xc[fin & indep_mask], y[fin & indep_mask])

            med_case = round(float(np.median(col[fin & case_mask])), 4) if (fin & case_mask).any() else "NA"
            med_ctrl = round(float(np.median(col[fin & ctrl_mask])), 4) if (fin & ctrl_mask).any() else "NA"

            p4_rank = rank_lookup.get(sv_id, "NOT_TESTED")
            p4_fdr = fdr_lookup.get(sv_id, np.nan)

            crosscheck_rows.append(
                {
                    "studyA_label": locus["studyA_label"],
                    "studyA_id": locus["studyA_id"],
                    "studyA_gene": locus["studyA_gene"],
                    "studyA_chrom": locus["chrom"],
                    "studyA_start": locus["start"],
                    "studyA_end": locus["end"],
                    "studyA_svtype": locus["svtype"],
                    "studyA_svlen": locus["svlen"],
                    "match_status": "MATCHED",
                    "studyB_sv_id": sv_id,
                    "studyB_start": int(sv_row["start"]),
                    "studyB_end": int(sv_row["end"]),
                    "studyB_svtype": svtype,
                    "studyB_svlen": int(sv_row["svlen"]),
                    "studyB_callers": str(sv_row["callers"]),
                    "studyB_feature": feature,
                    "studyB_n_cases_disc": safe_count(int(sv_row["n_cases_disc"])),
                    "same_svtype": m["same_svtype"],
                    "recip_overlap": m["recip_overlap"],
                    "bp_dist": m["bp_dist"],
                    "p4_rank": p4_rank,
                    "p4_n_tested": n_p4_tested,
                    "p4_fdr_q": round(float(p4_fdr), 4) if pd.notna(p4_fdr) else "NA",
                    "default_thresh": round(thr_def, 4),
                    "miss_case": round(float(1.0 - fin[case_mask].mean()), 4),
                    "miss_ctrl": round(float(1.0 - fin[ctrl_mask].mean()), 4),
                    "med_score_case": med_case,
                    "med_score_ctrl": med_ctrl,
                    "cont_or_all": round(safe_exp(bc_all), 3) if np.isfinite(bc_all) else "NA",
                    "cont_p_all": f"{pc_all:.3e}" if np.isfinite(pc_all) else "NA",
                    "cont_or_indep": round(safe_exp(bc_ind), 3) if np.isfinite(bc_ind) else "NA",
                    "cont_p_indep": f"{pc_ind:.3e}" if np.isfinite(pc_ind) else "NA",
                    **bin_stats,
                }
            )

            # 6. Threshold sensitivity sweep for key Study A targets
            if locus["studyA_label"] in SENSITIVITY_TARGETS:
                if feature == "ratio" and svtype == "DUP":
                    thrs = [1.15, 1.184, 1.20, 1.24, 1.28]
                elif feature == "ratio" and svtype == "DEL":
                    thrs = [0.65, 0.72, 0.78, 0.82]
                else:
                    thrs = sorted({0.04, 0.08, 0.12, 0.20, round(thr_def, 4)})
                for thr in thrs:
                    call_t = call_from_threshold(col, float(thr), feature, svtype)
                    s_stats = run_binary_metrics(call_t, fin, C_mat, y, case_mask, ctrl_mask, eur_mask, indep_mask, sites_s)
                    sens_rows.append(
                        {
                            "studyA_label": locus["studyA_label"],
                            "studyB_sv_id": sv_id,
                            "studyB_svtype": svtype,
                            "studyB_svlen": int(sv_row["svlen"]),
                            "studyB_feature": feature,
                            "is_default_thresh": int(abs(float(thr) - thr_def) < 1e-4),
                            "thresh": round(float(thr), 4),
                            **s_stats,
                        }
                    )

    out_df = pd.DataFrame(crosscheck_rows)
    sens_df = pd.DataFrame(sens_rows)
    out_df.to_csv(args.out_csv, index=False)
    sens_df.to_csv(args.sens_csv, index=False)

    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.out_csv, f"{args.out_gcs}/{Path(args.out_csv).name}"], check=True)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.sens_csv, f"{args.out_gcs}/{Path(args.sens_csv).name}"], check=True)

    print("\n=== STUDY A LOCI IN STUDY B (ALL MATCHED PHASE 4 + INDEPENDENT UNSEEN) ===", flush=True)
    show_cols = [
        "studyA_label", "match_status", "studyB_sv_id", "studyB_svtype", "studyB_svlen",
        "studyB_feature", "bp_dist", "p4_rank", "case_calls", "ctrl_calls",
        "or_p4_all", "p_p4_all", "or_p4_indep", "p_p4_indep", "cont_or_all", "cont_p_all",
    ]
    avail_cols = [c for c in show_cols if c in out_df.columns]
    print(out_df[avail_cols].to_string(index=False), flush=True)

    print("\n=== THRESHOLD SENSITIVITY SWEEP (TPSAB1 / TRIM52 / NUDT12 / BRD1) ===", flush=True)
    if len(sens_df) > 0:
        s_cols = [
            "studyA_label", "studyB_sv_id", "studyB_feature", "thresh", "is_default_thresh",
            "case_calls", "case_call_pct", "ctrl_calls", "ctrl_call_pct",
            "or_p4_all", "p_p4_all", "indep_case_calls", "or_p4_indep", "p_p4_indep",
        ]
        print(sens_df[s_cols].to_string(index=False), flush=True)

    subprocess.run(["rm", "-rf", str(work_dir)], check=False)
    print(f"\n[Done] Study A -> Study B cross-check completed in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
