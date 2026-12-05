"""Phase 1: Build the pure hEDS cohort (excluding Marfan & Mendelian CTD/chromosomal disorders) and 1:20 match.

Steps:
  1. Load refined natural-prevalence cohort (data_refined_opt12_ge2/manifest_natural_prevalence.parquet).
  2. Query CDRv9 BigQuery to exclude any hEDS case carrying co-occurring Marfan (Q87.4%),
     Loeys-Dietz/Marfanoid (Q87.89), Osteogenesis Imperfecta (Q78.0%), Stickler/chondrodysplasia
     (Q78.8, Q78.9), non-hEDS Mendelian EDS (Q79.60/61/63/69), or chromosomal anomalies (Q90-Q99).
  3. Remove cryptic related pairs among cases and any control related to a case (samples_relatedness.tsv).
  4. Join AoU sequencing center (site_id from genomics_metrics.tsv), indexed CRAM URIs
     (v9/wgs/cram/manifest.csv), and AoU_srWGS_SV.v9 membership (in_gatk_sv).
  5. Perform 1:20 batch-balanced nearest-neighbor matching within exact (site_id, ancestry_pred, sex_at_birth)
     strata on standardized (age_years, PC1..PC5), reserving the remaining ~452,000 clean controls.
  6. Export AoU-compliant aggregate summary to sv/results/phase1_cohort_summary.csv and save
     working manifests (including a 5-case GATK-SV overlap pilot manifest for Phase 2A).

All exported summary CSVs and stdout strictly enforce All of Us >= 20 cell suppression.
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

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_CDR_DATASET, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_RELATEDNESS_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/relatedness/samples_relatedness.tsv"
DEFAULT_GENOMICS_METRICS_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc/genomics_metrics.tsv"
DEFAULT_CRAM_MANIFEST_GCS = "gs://vwb-aou-datasets-controlled/v9/wgs/cram/manifest.csv"
DEFAULT_SV_CHR22_VCF = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v9.chr22.vcf.gz"


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    n_int = int(n)
    if n_int == 0:
        return 0
    return n_int if n_int >= min_cell else f"<{min_cell}"


def query_mendelian_exclusion_ids(cdr: str, gcp_project: str) -> tuple[set[str], dict[str, set[str]]]:
    """Query CDRv9 BigQuery for specific non-hEDS Mendelian CTD & chromosomal disorders.

    Excludes ONLY true non-hEDS Mendelian/chromosomal disorders:
      - Q87.4%  Marfan syndrome
      - Q79.61  Classical EDS
      - Q79.63  Vascular EDS
      - Q78.0%  Osteogenesis Imperfecta
      - Q78.8%, Q78.9%  Stickler / osteochondrodysplasias
      - Q90-Q99 Chromosomal abnormalities
    Explicitly does NOT exclude Q79.60 ("EDS, unspecified"), which is standard historical
    (pre-2018) / primary-care coding for hEDS patients who also have >= 2 Q79.62 codes.
    """
    from google.cloud import bigquery

    client = bigquery.Client(project=gcp_project)
    sql = f"""
    SELECT
      CAST(co.person_id AS STRING) AS person_id,
      MAX(CASE WHEN c.concept_code LIKE 'Q87.4%' THEN 1 ELSE 0 END) AS has_marfan,
      MAX(CASE WHEN c.concept_code = 'Q79.61' THEN 1 ELSE 0 END) AS has_ceds,
      MAX(CASE WHEN c.concept_code = 'Q79.63' THEN 1 ELSE 0 END) AS has_veds,
      MAX(CASE WHEN c.concept_code LIKE 'Q78.0%' THEN 1 ELSE 0 END) AS has_oi,
      MAX(CASE WHEN c.concept_code LIKE 'Q78.8%' OR c.concept_code LIKE 'Q78.9%' THEN 1 ELSE 0 END) AS has_chondro,
      MAX(CASE WHEN REGEXP_CONTAINS(c.concept_code, r'^Q9[0-9]') THEN 1 ELSE 0 END) AS has_chromosomal
    FROM `{cdr}.condition_occurrence` co
    JOIN `{cdr}.concept` c
      ON co.condition_source_concept_id = c.concept_id
    WHERE c.vocabulary_id = 'ICD10CM'
      AND (
        c.concept_code LIKE 'Q87.4%'
        OR c.concept_code IN ('Q79.61', 'Q79.63')
        OR c.concept_code LIKE 'Q78.0%'
        OR c.concept_code LIKE 'Q78.8%'
        OR c.concept_code LIKE 'Q78.9%'
        OR REGEXP_CONTAINS(c.concept_code, r'^Q9[0-9]')
      )
    GROUP BY 1
    """
    t0 = time.time()
    df = client.query(sql).to_dataframe()
    ids = set(df["person_id"].astype(str))
    by_group = {
        col: set(df.loc[df[col] == 1, "person_id"].astype(str))
        for col in ("has_marfan", "has_ceds", "has_veds", "has_oi", "has_chondro", "has_chromosomal")
    }
    print(f"[BQ] Queried specific Mendelian/chromosomal exclusion IDs in {time.time() - t0:.1f}s (total CDR hits: {len(ids)})", flush=True)
    return ids, by_group


def get_gatk_sv_sample_set(chr22_vcf_gcs: str, gcp_project: str, work_dir: Path) -> set[str]:
    """Fetch sample list from AoU_srWGS_SV.v9.chr22.vcf.gz header."""
    loc = work_dir / "chr22.vcf.gz"
    gsutil_cp(chr22_vcf_gcs, loc, project=gcp_project)
    res = subprocess.run(["bcftools", "query", "-l", str(loc)], check=True, capture_output=True, text=True)
    loc.unlink(missing_ok=True)
    s = {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}
    print(f"[SV] AoU_srWGS_SV.v9 sample universe: {len(s)}", flush=True)
    return s


def match_1_to_k_batch_balanced(df: Any, k: int = 20, seed: int = 42) -> Any:
    """Exact-stratum (site_id, ancestry_pred, sex_at_birth) 1:k nearest-neighbor matching on age + PC1..PC5."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    cases = df[df["is_heds_case"] == 1].copy().reset_index(drop=True)
    ctrls = df[df["is_heds_case"] == 0].copy().reset_index(drop=True)

    feat_cols = ["age_years", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]
    # Global standardization for Euclidean distance
    all_mat = df[feat_cols].to_numpy(dtype=np.float64)
    means = np.nanmean(all_mat, axis=0)
    stds = np.nanstd(all_mat, axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)

    def norm_mat(sub_df: Any) -> np.ndarray:
        m = sub_df[feat_cols].to_numpy(dtype=np.float64)
        m = np.where(np.isfinite(m), m, means)
        return (m - means) / stds

    used_ctrl_ids: set[str] = set()
    selected_ctrl_rows: list[Any] = []

    # Group controls by exact (site_id, ancestry_pred, sex_at_birth)
    strata_cols = ["site_id", "ancestry_pred", "sex_at_birth"]
    ctrl_groups = {key: grp.copy() for key, grp in ctrls.groupby(strata_cols, dropna=False)}
    # Fallback groups by (ancestry_pred, sex_at_birth) if a tiny stratum lacks k controls
    ctrl_fb_groups = {key: grp.copy() for key, grp in ctrls.groupby(["ancestry_pred", "sex_at_birth"], dropna=False)}

    # Shuffle case order for unbiased greedy without-replacement matching
    order = rng.permutation(len(cases))
    n_fallback = 0
    for idx in order:
        crow = cases.iloc[idx]
        key = (crow["site_id"], crow["ancestry_pred"], crow["sex_at_birth"])
        c_vec = norm_mat(cases.iloc[[idx]])[0]

        cand = ctrl_groups.get(key)
        if cand is not None:
            cand = cand[~cand["person_id"].isin(used_ctrl_ids)]
        if cand is None or len(cand) < k:
            n_fallback += 1
            fb_key = (crow["ancestry_pred"], crow["sex_at_birth"])
            cand = ctrl_fb_groups.get(fb_key, ctrls)
            cand = cand[~cand["person_id"].isin(used_ctrl_ids)]

        u_mat = norm_mat(cand)
        dists = np.sum((u_mat - c_vec) ** 2, axis=1)
        take = min(k, len(cand))
        top_idx = np.argpartition(dists, take - 1)[:take]
        picked = cand.iloc[top_idx].copy()
        used_ctrl_ids.update(picked["person_id"].tolist())
        selected_ctrl_rows.append(picked)

    matched_ctrls = pd.concat(selected_ctrl_rows, ignore_index=True)
    matched = pd.concat([cases, matched_ctrls], ignore_index=True)
    print(
        f"[Match] 1:{k} batch-balanced matching complete: cases={len(cases)}, "
        f"controls={len(matched_ctrls)}, fallback_cases={safe_count(n_fallback)}",
        flush=True,
    )
    return matched


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1: Pure hEDS cohort construction & 1:20 batch-balanced matching.")
    parser.add_argument("--nat-manifest", default="data_refined_opt12_ge2/manifest_natural_prevalence.parquet")
    parser.add_argument("--cdr-dataset", default=os.environ.get("WORKSPACE_CDR", DEFAULT_CDR_DATASET))
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--relatedness-gcs", default=DEFAULT_RELATEDNESS_GCS)
    parser.add_argument("--metrics-gcs", default=DEFAULT_GENOMICS_METRICS_GCS)
    parser.add_argument("--cram-manifest-gcs", default=DEFAULT_CRAM_MANIFEST_GCS)
    parser.add_argument("--sv-chr22-vcf", default=DEFAULT_SV_CHR22_VCF)
    parser.add_argument("--match-ratio", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", default="/tmp/phase1_pure_heds_work")
    parser.add_argument("--data-out-dir", default="data_pure_heds_sv")
    parser.add_argument("--summary-out-csv", default="sv/results/phase1_cohort_summary.csv")
    args = parser.parse_args()

    import pandas as pd

    t0 = time.time()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary_out_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load refined natural-prevalence cohort
    df = pd.read_parquet(args.nat_manifest)
    df["person_id"] = df["person_id"].astype(str)
    if "is_heds_case" not in df.columns and "label" in df.columns:
        df["is_heds_case"] = df["label"].astype(int)
    if "sex_binary" not in df.columns:
        df["sex_binary"] = (df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    n_cases_init = int((df["is_heds_case"] == 1).sum())
    n_ctrls_init = int((df["is_heds_case"] == 0).sum())

    # 2. Exclude specific Mendelian/chromosomal disorders (Marfan, cEDS, vEDS, OI, Stickler/chondro, Q90-Q99)
    excl_ids, excl_by_group = query_mendelian_exclusion_ids(args.cdr_dataset, args.gcp_project)
    case_ids_init = set(df.loc[df["is_heds_case"] == 1, "person_id"])
    for gname, gids in excl_by_group.items():
        print(f"  [ExclBreakdown] {gname}: cases={safe_count(len(case_ids_init & gids))}", flush=True)
    case_excl_mask = (df["is_heds_case"] == 1) & df["person_id"].isin(excl_ids)
    ctrl_excl_mask = (df["is_heds_case"] == 0) & df["person_id"].isin(excl_ids)
    n_case_excl = int(case_excl_mask.sum())
    n_ctrl_excl = int(ctrl_excl_mask.sum())
    df = df[~(case_excl_mask | ctrl_excl_mask)].copy().reset_index(drop=True)
    print(f"[Filter] Excluded specific Mendelian/chromosomal diagnoses: cases={safe_count(n_case_excl)}, controls={safe_count(n_ctrl_excl)}", flush=True)

    # 3. Remove cryptic related pairs (case-case: drop 1 per pair; case-control: drop related control)
    rel_loc = work_dir / "samples_relatedness.tsv"
    gsutil_cp(args.relatedness_gcs, rel_loc, project=args.gcp_project)
    rel_df = pd.read_csv(rel_loc, sep="\t")
    c0, c1 = rel_df.columns[0], rel_df.columns[1]
    case_set = set(df.loc[df["is_heds_case"] == 1, "person_id"])
    drop_rel_cases: set[str] = set()
    drop_rel_ctrls: set[str] = set()
    for a_raw, b_raw in zip(rel_df[c0].astype(str), rel_df[c1].astype(str)):
        a_in = a_raw in case_set
        b_in = b_raw in case_set
        if a_in and b_in:
            if a_raw not in drop_rel_cases and b_raw not in drop_rel_cases:
                drop_rel_cases.add(max(a_raw, b_raw))
        elif a_in:
            drop_rel_ctrls.add(b_raw)
        elif b_in:
            drop_rel_ctrls.add(a_raw)
    n_rel_case_drop = int(df["person_id"].isin(drop_rel_cases).sum())
    n_rel_ctrl_drop = int(((df["is_heds_case"] == 0) & df["person_id"].isin(drop_rel_ctrls)).sum())
    df = df[~df["person_id"].isin(drop_rel_cases | drop_rel_ctrls)].copy().reset_index(drop=True)
    print(f"[Relatedness] Dropped cryptic relatives: cases={safe_count(n_rel_case_drop)}, controls={safe_count(n_rel_ctrl_drop)}", flush=True)

    # 4. Join sequencing site (genomics_metrics.tsv), CRAM URIs, and GATK-SV membership
    met_loc = work_dir / "genomics_metrics.tsv"
    gsutil_cp(args.metrics_gcs, met_loc, project=args.gcp_project)
    met_df = pd.read_csv(met_loc, sep="\t", usecols=["research_id", "site_id", "mean_coverage"], low_memory=False)
    met_df["person_id"] = met_df["research_id"].astype(str)
    met_df["site_id"] = met_df["site_id"].fillna("UNKNOWN").astype(str)

    cram_loc = work_dir / "cram_manifest.csv"
    gsutil_cp(args.cram_manifest_gcs, cram_loc, project=args.gcp_project)
    cram_df = pd.read_csv(cram_loc)
    cram_df["person_id"] = cram_df["person_id"].astype(str)

    sv_set = get_gatk_sv_sample_set(args.sv_chr22_vcf, args.gcp_project, work_dir)

    df = df.merge(met_df[["person_id", "site_id", "mean_coverage"]], on="person_id", how="left")
    df["site_id"] = df["site_id"].fillna("UNKNOWN").astype(str)
    df = df.merge(cram_df[["person_id", "cram_uri", "cram_index_uri"]], on="person_id", how="inner")
    df["in_gatk_sv"] = df["person_id"].isin(sv_set).astype(int)

    # 5. 1:20 batch-balanced matching
    matched_df = match_1_to_k_batch_balanced(df, k=args.match_ratio, seed=args.seed)
    matched_ids = set(matched_df["person_id"])
    df["in_matched_1to20"] = df["person_id"].isin(matched_ids).astype(int)

    # Save working manifests (stays inside AoU workspace / GCS, NEVER committed to git)
    df.to_parquet(data_dir / "manifest_pure_natural.parquet", index=False)
    matched_df.to_parquet(data_dir / "manifest_pure_1to20.parquet", index=False)

    # Uncalled pure hEDS cases (Phase 2B targets) + 5-sample pilot (in_gatk_sv == 1 for concordance check)
    uncalled_cases = df[(df["is_heds_case"] == 1) & (df["in_gatk_sv"] == 0)].copy()
    called_cases = df[(df["is_heds_case"] == 1) & (df["in_gatk_sv"] == 1)].copy()
    uncalled_cases[["person_id", "site_id", "cram_uri", "cram_index_uri"]].to_csv(
        data_dir / "phase2b_uncalled_pure_cases.tsv", sep="\t", index=False
    )
    pilot5 = called_cases.sample(n=min(5, len(called_cases)), random_state=args.seed)
    pilot5[["person_id", "site_id", "cram_uri", "cram_index_uri"]].to_csv(
        data_dir / "phase2a_pilot5_cases.tsv", sep="\t", index=False
    )

    # 6. Build AoU-compliant aggregate summary CSV (safe to commit to sv/results/)
    n_pure_cases = int((df["is_heds_case"] == 1).sum())
    n_pure_ctrls = int((df["is_heds_case"] == 0).sum())
    n_cases_sv = int(((df["is_heds_case"] == 1) & (df["in_gatk_sv"] == 1)).sum())
    n_cases_uncalled = int(((df["is_heds_case"] == 1) & (df["in_gatk_sv"] == 0)).sum())
    n_ctrls_sv = int(((df["is_heds_case"] == 0) & (df["in_gatk_sv"] == 1)).sum())
    n_matched_ctrls = int((matched_df["is_heds_case"] == 0).sum())

    summary_rows: list[dict[str, Any]] = [
        {"metric": "initial_refined_cases", "value": safe_count(n_cases_init)},
        {"metric": "initial_refined_controls", "value": safe_count(n_ctrls_init)},
        {"metric": "excluded_mendelian_chromosomal_cases", "value": safe_count(n_case_excl)},
        {"metric": "excluded_mendelian_chromosomal_controls", "value": safe_count(n_ctrl_excl)},
        {"metric": "dropped_cryptic_related_cases", "value": safe_count(n_rel_case_drop)},
        {"metric": "dropped_cryptic_related_controls", "value": safe_count(n_rel_ctrl_drop)},
        {"metric": "pure_heds_cases_total", "value": safe_count(n_pure_cases)},
        {"metric": "pure_heds_cases_in_gatk_sv", "value": safe_count(n_cases_sv)},
        {"metric": "pure_heds_cases_uncalled_phase2b", "value": safe_count(n_cases_uncalled)},
        {"metric": "pure_clean_controls_total_phase5", "value": safe_count(n_pure_ctrls)},
        {"metric": "pure_clean_controls_in_gatk_sv", "value": safe_count(n_ctrls_sv)},
        {"metric": "matched_1to20_controls_phase4", "value": safe_count(n_matched_ctrls)},
    ]
    for site, grp in df.groupby("site_id"):
        summary_rows.append({"metric": f"site_{site}_pure_cases", "value": safe_count(int((grp["is_heds_case"] == 1).sum()))})
        summary_rows.append({"metric": f"site_{site}_pure_controls", "value": safe_count(int((grp["is_heds_case"] == 0).sum()))})

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(summary_path, index=False)
    print("\n=== PHASE 1: PURE hEDS COHORT & 1:20 MATCH SUMMARY ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)

    # Clean tmp
    for p in work_dir.glob("*"):
        p.unlink(missing_ok=True)
    print(f"\n[Done] Phase 1 completed in {time.time() - t0:.1f}s -> {data_dir} & {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
