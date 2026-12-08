"""Statistical association analysis for Parascopy Tier 2 (1:5) & Tier 3 (463k M3-adjusted) CN outputs.

Evaluates continuous agCN dosage, continuous psCN_main dosage, binary paralog-specific loss
(pscn_main < ref_pscn), and binary aggregate gain (agcn > ref_agcn) per duplicated locus.
Strictly enforces All of Us >= 20 cell suppression on every exported CSV and stdout summary.
"""

from __future__ import annotations

import argparse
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
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_phase4_discovery import (
    benjamini_hochberg,
    compute_bootstrap_shrunk_ors,
    fit_logistic_irls,
    safe_count,
    safe_exp,
    safe_pct,
)
from hedspace.constants import DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_PARASCOPY_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/parascopy"
DEFAULT_METRICS_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc/genomics_metrics.tsv"


def summarize_cn_binary_counts(
    case_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    call_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute AoU >= 20 masked carrier counts, percentages, and exact Fisher p-value for a CN test."""
    fin = np.asarray(valid_mask, dtype=bool) if valid_mask is not None else np.ones_like(case_mask, dtype=bool)
    c_fin = fin & case_mask
    u_fin = fin & ctrl_mask
    c_pos = int((c_fin & call_mask).sum())
    c_tot = int(c_fin.sum())
    u_pos = int((u_fin & call_mask).sum())
    u_tot = int(u_fin.sum())
    _, p_fish = stats.fisher_exact([[c_pos, c_tot - c_pos], [u_pos, u_tot - u_pos]]) if c_tot > 0 and u_tot > 0 else (float("nan"), float("nan"))
    return {
        "case_calls": safe_count(c_pos),
        "case_call_pct": safe_pct(c_pos, c_tot),
        "ctrl_calls": safe_count(u_pos),
        "ctrl_call_pct": safe_pct(u_pos, u_tot),
        "p_fisher": p_fish,
    }


def _standardize(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m if np.isfinite(m) else 0.0)
        sd = float(np.std(col))
        out[:, j] = (col - np.mean(col)) / (sd if sd > 1e-12 else 1.0)
    return out


def _site_ors(call: np.ndarray, fin: np.ndarray, case_mask: np.ndarray, ctrl_mask: np.ndarray, sites_s: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for st in ("bcm", "bi", "uw"):
        sm = fin & (sites_s == st)
        cs = int((sm & case_mask & (call > 0)).sum())
        ct = int((sm & case_mask).sum())
        us = int((sm & ctrl_mask & (call > 0)).sum())
        ut = int((sm & ctrl_mask).sum())
        if ct > 0 and ut > 0:
            a, b_c, c_c, d_c = cs, ct - cs, us, ut - us
            or_v = ((a + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5)) if min(a, b_c, c_c, d_c) == 0 else (a * d_c) / (b_c * c_c)
            out[st] = round(float(or_v), 2)
        else:
            out[st] = "NA"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Parascopy Tier 2 (1:5) or Tier 3 (463k) CN shards.")
    parser.add_argument("--tier", type=int, required=True, choices=[2, 3])
    parser.add_argument("--gcs-prefix", default=DEFAULT_PARASCOPY_GCS)
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--nat-parquet", default="data_pure_heds_sv/manifest_pure_natural.parquet")
    parser.add_argument("--metrics-gcs", default=DEFAULT_METRICS_GCS)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--work-dir", default="/tmp/parascopy_analyze_work")
    parser.add_argument("--force-loci", default="TPSB2,C4A,RCCX_TNXB", help="Comma-separated priority loci to include in Tier 3 targets.")
    parser.add_argument("--targets-out", default="data_pure_heds_sv/parascopy_tier3_targets.txt")
    parser.add_argument("--out-csv", default="")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    out_csv = args.out_csv or (
        "sv/results/parascopy_tier2_1to5_hits.csv" if args.tier == 2 else "sv/results/parascopy_tier3_463k_verified.csv"
    )
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    npz_dir = work_dir / f"tier{args.tier}_npz"
    npz_dir.mkdir(parents=True, exist_ok=True)

    npz_gcs = f"{args.gcs_prefix}/tier{args.tier}_npz"
    subprocess.run(["gsutil", "-u", args.gcp_project, "-m", "cp", f"{npz_gcs}/shard_*.npz", str(npz_dir) + "/"], check=True)
    npz_files = sorted(npz_dir.glob("shard_*.npz"))
    pids_l, ag_l, ps_l, qp_l = [], [], [], []
    loci: list[str] = []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        if not loci:
            loci = [str(x) for x in d["loci"]]
        ok = d["ok"].astype(bool)
        if ok.sum() > 0:
            pids_l.append(d["person_ids"][ok].astype(str))
            ag_l.append(d["agcn"][ok].astype(np.float32))
            ps_l.append(d["pscn_main"][ok].astype(np.float32))
            qp_l.append(d["qual_pass"][ok].astype(np.uint8))

    all_pids = np.concatenate(pids_l)
    ag_mat = np.vstack(ag_l)
    ps_mat = np.vstack(ps_l)
    pid_map = {p: i for i, p in enumerate(all_pids)}

    man = pd.read_parquet(args.matched_parquet if args.tier == 2 else args.nat_parquet)
    man["person_id"] = man["person_id"].astype(str)
    if "is_heds_case" not in man.columns and "label" in man.columns:
        man["is_heds_case"] = man["label"].astype(int)
    if "sex_binary" not in man.columns:
        man["sex_binary"] = (man["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)
    man = man[man["person_id"].isin(pid_map)].copy().reset_index(drop=True)
    idx_arr = np.array([pid_map[p] for p in man["person_id"]], dtype=int)
    ag_mat = ag_mat[idx_arr]
    ps_mat = ps_mat[idx_arr]

    if args.tier == 3:
        met_loc = work_dir / "genomics_metrics.tsv"
        gsutil_cp(args.metrics_gcs, met_loc, project=args.gcp_project)
        met = pd.read_csv(met_loc, sep="\t", low_memory=False)
        met["person_id"] = met["research_id"].astype(str)
        man = man.merge(met, on="person_id", how="left", suffixes=("", "_qc"))

    y = man["is_heds_case"].to_numpy(dtype=np.float64)
    case_mask = y == 1
    ctrl_mask = y == 0
    eur_mask = man["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    sites_s = man["site_id"].fillna("UNKNOWN").astype(str).to_numpy()
    c_base = _standardize(man[["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]].to_numpy(dtype=np.float64))
    site_d = pd.get_dummies(man["site_id"].fillna("UNKNOWN").astype(str), drop_first=True, dtype=float).to_numpy(dtype=np.float64)

    if args.tier == 3:
        qc_cols = [c for c in ("mean_coverage", "genome_coverage", "aou_hdr_coverage", "dragen_contamination", "aligned_q30_bases", "verify_bam_id2_contamination", "mapped_read_percentage") if c in man.columns and pd.api.types.is_numeric_dtype(man[c])]
        c_qc = _standardize(man[qc_cols].to_numpy(dtype=np.float64)) if qc_cols else np.empty((len(man), 0))
        yr = man["biosample_collection_date"].fillna("UNK").astype(str).str.slice(0, 4) if "biosample_collection_date" in man.columns else pd.Series(["UNK"] * len(man))
        yr_d = pd.get_dummies(yr, drop_first=True, dtype=float).to_numpy(dtype=np.float64) if yr.nunique() > 1 else np.empty((len(man), 0))
        C_adj = np.column_stack([np.ones(len(man)), c_base, site_d, c_qc, yr_d])
    else:
        C_adj = np.column_stack([np.ones(len(man)), c_base, site_d])

    print(f"[Parascopy Tier {args.tier}] Aligned N={len(man):,} (cases={int(case_mask.sum())}, controls={int(ctrl_mask.sum()):,}), loci={len(loci)}", flush=True)

    rows: list[dict[str, Any]] = []
    ag_betas: list[float] = []
    ag_ses: list[float] = []
    for j, locus in enumerate(loci):
        ag = ag_mat[:, j].astype(np.float64)
        ps = ps_mat[:, j].astype(np.float64)
        fin_ag = np.isfinite(ag)
        fin_ps = np.isfinite(ps)
        if int((fin_ag & ctrl_mask).sum()) < 20:
            continue

        med_ag = float(np.median(ag[fin_ag & ctrl_mask]))
        ref_ag = round(med_ag)
        b_ag, se_ag, p_ag = fit_logistic_irls(np.column_stack([C_adj[fin_ag, 0], ag[fin_ag], C_adj[fin_ag, 1:]]), y[fin_ag])
        be_ag, _, pe_ag = fit_logistic_irls(np.column_stack([C_adj[fin_ag & eur_mask, 0], ag[fin_ag & eur_mask], C_adj[fin_ag & eur_mask, 1:]]), y[fin_ag & eur_mask])

        # Binary gain test on agCN (> median integer copy number)
        gain_call = np.where(fin_ag, (ag > ref_ag).astype(np.float64), np.nan)
        gain_sum = summarize_cn_binary_counts(case_mask, ctrl_mask, gain_call > 0, fin_ag)
        bg, _, pg = fit_logistic_irls(np.column_stack([C_adj[fin_ag, 0], gain_call[fin_ag], C_adj[fin_ag, 1:]]), y[fin_ag])
        gain_sites = _site_ors(gain_call, fin_ag, case_mask, ctrl_mask, sites_s)

        # Paralog-specific psCN_main dosage & binary loss test (< median integer paralog CN)
        med_ps = float(np.median(ps[fin_ps & ctrl_mask])) if int((fin_ps & ctrl_mask).sum()) >= 20 else float("nan")
        if np.isfinite(med_ps):
            ref_ps = round(med_ps)
            b_ps, _, p_ps = fit_logistic_irls(np.column_stack([C_adj[fin_ps, 0], ps[fin_ps], C_adj[fin_ps, 1:]]), y[fin_ps])
            loss_call = np.where(fin_ps, (ps < ref_ps).astype(np.float64), np.nan)
            loss_sum = summarize_cn_binary_counts(case_mask, ctrl_mask, loss_call > 0, fin_ps)
            bl, _, pl = fit_logistic_irls(np.column_stack([C_adj[fin_ps, 0], loss_call[fin_ps], C_adj[fin_ps, 1:]]), y[fin_ps])
        else:
            ref_ps, b_ps, p_ps, bl, pl = float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
            loss_sum = {"case_calls": "NA", "case_call_pct": "NA", "ctrl_calls": "NA", "ctrl_call_pct": "NA", "p_fisher": float("nan")}

        p_min = float(np.nanmin([p_ag, pg, p_ps, pl])) if any(np.isfinite(v) for v in (p_ag, pg, p_ps, pl)) else float("nan")
        ag_betas.append(float(b_ag))
        ag_ses.append(float(se_ag))
        rows.append(
            {
                "locus": locus,
                "miss_agcn": round(float(1.0 - fin_ag.mean()), 4),
                "miss_pscn": round(float(1.0 - fin_ps.mean()), 4),
                "ctrl_med_agcn": round(med_ag, 2),
                "ctrl_med_pscn": round(med_ps, 2) if np.isfinite(med_ps) else "NA",
                "or_agcn_dosage": round(safe_exp(b_ag), 3) if np.isfinite(b_ag) else "NA",
                "or_agcn_br_shrunk": "NA",
                "p_agcn_dosage": p_ag,
                "eur_or_agcn": round(safe_exp(be_ag), 3) if np.isfinite(be_ag) else "NA",
                "eur_p_agcn": pe_ag,
                "gain_case_calls": gain_sum["case_calls"],
                "gain_case_pct": gain_sum["case_call_pct"],
                "gain_ctrl_calls": gain_sum["ctrl_calls"],
                "gain_ctrl_pct": gain_sum["ctrl_call_pct"],
                "or_gain": round(safe_exp(bg), 3) if np.isfinite(bg) else "NA",
                "p_gain": pg,
                "gain_or_bcm": gain_sites["bcm"],
                "gain_or_bi": gain_sites["bi"],
                "gain_or_uw": gain_sites["uw"],
                "or_pscn_dosage": round(safe_exp(b_ps), 3) if np.isfinite(b_ps) else "NA",
                "p_pscn_dosage": p_ps,
                "loss_case_calls": loss_sum["case_calls"],
                "loss_case_pct": loss_sum["case_call_pct"],
                "loss_ctrl_calls": loss_sum["ctrl_calls"],
                "loss_ctrl_pct": loss_sum["ctrl_call_pct"],
                "or_loss": round(safe_exp(bl), 3) if np.isfinite(bl) else "NA",
                "p_loss": pl,
                "p_min": p_min,
            }
        )

    if rows:
        ag_shrunk = compute_bootstrap_shrunk_ors(
            np.asarray(ag_betas, dtype=np.float64),
            np.asarray(ag_ses, dtype=np.float64),
            top_k=len(rows),
            n_boot=200,
        )
        for row_d, s_or in zip(rows, ag_shrunk):
            row_d["or_agcn_br_shrunk"] = round(float(s_or), 3) if np.isfinite(s_or) else "NA"

    res_df = pd.DataFrame(rows).sort_values("p_min", ascending=True, na_position="last").reset_index(drop=True)
    if len(res_df) > 0:
        res_df["fdr_q_min"] = benjamini_hochberg(res_df["p_min"].to_numpy(dtype=np.float64))
    res_df.to_csv(out_csv, index=False)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", out_csv, f"{args.gcs_prefix}/{Path(out_csv).name}"], check=True)

    if args.tier == 2 and len(res_df) > 0:
        top_loci = list(res_df[res_df["p_min"] < 0.05].head(10)["locus"])
        for forced in [x.strip() for x in args.force_loci.split(",") if x.strip()]:
            if forced in loci and forced not in top_loci:
                top_loci.append(forced)
        Path(args.targets_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.targets_out).write_text("\n".join(top_loci[:12]) + "\n")
        print(f"[Parascopy Tier 2] Saved {len(top_loci[:12])} Tier 3 target loci -> {args.targets_out}", flush=True)

    print(f"\n=== PARASCOPY TIER {args.tier} RESULTS ({len(res_df)} LOCI) ===", flush=True)
    if len(res_df) > 0:
        print(res_df.head(20).to_string(index=False), flush=True)
    subprocess.run(["rm", "-rf", str(work_dir)], check=False)
    print(f"[Done] Parascopy Tier {args.tier} analysis completed in {time.time() - t0:.1f}s -> {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
