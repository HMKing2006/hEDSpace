"""Generate t-SNE and UMAP embeddings for SNPs/Indels, SVs/CNVs, and combined variant matrices.
 
Produces:
  1. Workbench-internal individual scatter plots + confounder diagnostics under ``outputs/embeddings/``.
  2. AoU-compliant exportable 2D KDE contour density plots under ``results/figures/`` and
     quantitative separation metrics under ``results/tables/``.
"""
 
from __future__ import annotations
 
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
 
import numpy as np
from scipy import sparse
 
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
 
from hedspace.compliance import check_dataframe_aou_compliance
from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT
from hedspace.embeddings import (
    build_covariate_design,
    combine_modalities,
    derive_sex_binary,
    plot_aou_compliant_density_grid,
    plot_confounder_diagnostics,
    plot_workbench_scatter_grid,
    preprocess_sparse_modality,
    preprocess_sv_matrix,
    resolve_n_jobs,
    run_panel_tasks,
)
 
DEFAULT_SV_NPZ_GCS = (
    "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4/npz_1to5"
)
DEFAULT_SV_MAP_GCS = (
    "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase3/phase3_sv_signature_map.tsv"
)
 
 
def _read_table(path: Path, columns: list[str] | None = None) -> Any:
    """Read parquet, csv, or tsv table, falling back to .csv/.tsv sibling if needed."""
    import pandas as pd
 
    p = Path(path)
    if not p.exists() and p.suffix == ".parquet":
        for alt_ext in (".csv", ".tsv"):
            alt = p.with_suffix(alt_ext)
            if alt.exists():
                p = alt
                break
    if not p.exists():
        raise FileNotFoundError(f"Table not found: {path}")
 
    suf = p.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(p, columns=columns)
    sep = "\t" if suf == ".tsv" else ","
    if columns is not None:
        return pd.read_csv(p, sep=sep, usecols=lambda c: c in set(columns))
    return pd.read_csv(p, sep=sep)
 
 
def _resolve_existing_path(explicit: str | None, candidates: tuple[str, ...]) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        if p.exists():
            return p
        for alt in (p.with_suffix(".csv"), p.with_suffix(".tsv")):
            if alt.exists():
                return alt
        return p
    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p
        for alt in (p.with_suffix(".csv"), p.with_suffix(".tsv")):
            if alt.exists():
                return alt
    return None
 
 
def _normalize_manifest(df: Any) -> Any:
    df = df.copy()
    df["person_id"] = df["person_id"].astype(str)
    if "label" not in df.columns and "is_heds_case" in df.columns:
        df["label"] = df["is_heds_case"].astype(int)
    df["label"] = df["label"].astype(int)
    df["sex_binary"] = derive_sex_binary(df)
    return df
 
 
def _apply_cohort_filter(df: Any, cohort: str) -> Any:
    if cohort == "eur_only" and "ancestry_pred" in df.columns:
        mask = df["ancestry_pred"].astype(str).str.upper() == "EUR"
        return df.loc[mask].copy().reset_index(drop=True)
    return df.reset_index(drop=True)
 
 
def _align_sparse_to_ids(
    X_raw: sparse.csr_matrix,
    samples_df: Any,
    person_ids: np.ndarray | list[str],
    source_name: str,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Align sparse rows to the subset of person_ids present in samples_df."""
    id_col = "person_id" if "person_id" in samples_df.columns else "sample_id"
    sample_index = {str(pid): idx for idx, pid in enumerate(samples_df[id_col].astype(str))}
    keep_manifest_idx: list[int] = []
    row_order: list[int] = []
    for m_idx, pid in enumerate(person_ids):
        key = str(pid)
        if key in sample_index:
            keep_manifest_idx.append(m_idx)
            row_order.append(sample_index[key])
    if not row_order:
        raise KeyError(f"Zero overlapping participants found in {source_name}.")
    return X_raw[row_order], np.asarray(keep_manifest_idx, dtype=np.int64)
 
 
def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
 
 
def _maybe_download_sv_assets(
    sv_npz_dir: Path,
    sv_map_tsv: Path,
    sv_npz_gcs: str,
    sv_map_gcs: str,
    gcp_project: str,
) -> None:
    if shutil.which("gsutil") is None:
        return
    if not sv_map_tsv.exists():
        sv_map_tsv.parent.mkdir(parents=True, exist_ok=True)
        print(f"[Download] Fetching SV map from {sv_map_gcs}...", flush=True)
        subprocess.run(
            ["gsutil", "-u", gcp_project, "cp", sv_map_gcs, str(sv_map_tsv)],
            check=False,
        )
    existing_shards = list(sv_npz_dir.glob("shard_*.npz")) if sv_npz_dir.exists() else []
    if not existing_shards:
        sv_npz_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Download] Fetching SV shards from {sv_npz_gcs}...", flush=True)
        subprocess.run(
            ["gsutil", "-u", gcp_project, "-m", "cp", f"{sv_npz_gcs}/shard_*.npz", str(sv_npz_dir) + "/"],
            check=False,
        )
 
 
def _load_sv_shards(sv_npz_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    shard_files = sorted(sv_npz_dir.glob("shard_*.npz"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.npz files found in {sv_npz_dir}")
    pids_list: list[np.ndarray] = []
    scores_list: list[np.ndarray] = []
    for f in shard_files:
        d = np.load(f, allow_pickle=True)
        ok = d["ok"].astype(bool)
        if not np.any(ok):
            continue
        pids_list.append(d["person_ids"][ok].astype(str))
        scores_list.append(d["scores"][ok].astype(np.float32))
    if not pids_list:
        raise ValueError(f"All SV shards in {sv_npz_dir} had ok=0.")
    return np.concatenate(pids_list), np.vstack(scores_list)
 
 
_METRIC_COL_ORDER = (
    "modality",
    "adjustment",
    "method",
    "space",
    "cohort",
    "n_cases",
    "n_controls",
    "n_total",
    "n_raw_features",
    "n_kept_features",
    "n_latent_dims",
    "silhouette_case_ctrl",
    "knn15_cv_roc_auc",
    "knn15_cv_pr_auc",
    "linear_cv_roc_auc",
    "linear_cv_pr_auc",
    "energy_distance",
    "energy_perm_p",
)
 
 
def _safe_cell_value(val: int, min_cell: int) -> int | str:
    if 0 < int(val) < int(min_cell):
        return f"<{min_cell}"
    return int(val)
 
 
def run_embedding_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Load available SNP/Indel & SV modalities, compute t-SNE & UMAP, evaluate, and plot."""
    import pandas as pd
 
    sv_manifest_path = _resolve_existing_path(
        args.sv_manifest,
        ("data_pure_heds_sv/manifest_pure_1to20.parquet",),
    )
    snp_manifest_path = _resolve_existing_path(
        args.snp_manifest,
        (
            "data_refined_opt12_ge2/manifest_matched.parquet",
            "data/manifest_matched.parquet",
            "data_refined_opt12_ge2/manifest_natural_prevalence.parquet",
            "data/manifest_natural_prevalence.parquet",
        ),
    )
    splits_path = _resolve_existing_path(
        args.splits,
        ("data/cv_splits_v1.parquet", "data_refined_opt12_ge2/cv_splits_v1.parquet"),
    )
 
    sv_manifest = (
        _apply_cohort_filter(_normalize_manifest(_read_table(sv_manifest_path)), args.cohort)
        if sv_manifest_path and sv_manifest_path.exists()
        else None
    )
    snp_manifest = (
        _apply_cohort_filter(_normalize_manifest(_read_table(snp_manifest_path)), args.cohort)
        if snp_manifest_path and snp_manifest_path.exists()
        else None
    )
    if snp_manifest is None and sv_manifest is not None:
        snp_manifest = sv_manifest.copy()
    if sv_manifest is None and snp_manifest is not None:
        sv_manifest = snp_manifest.copy()
    if snp_manifest is None and sv_manifest is None:
        raise FileNotFoundError(
            "No cohort manifest found. Provide --sv-manifest and/or --snp-manifest."
        )
 
    splits_df = _read_table(splits_path, columns=["person_id", "outer_fold"]) if splits_path and splits_path.exists() else None
    if splits_df is not None:
        splits_df["person_id"] = splits_df["person_id"].astype(str)
 
    # Store ready modalities as dicts:
    # {name, manifest_df, Z, stats, pid_to_row}
    modalities: list[dict[str, Any]] = []
    latent_by_key: dict[str, dict[str, Any]] = {}
 
    # 1. Stage 3 Rare Coding SNPs/Indels (Unbiased — zero label screening)
    s3_dir = Path(args.stage3_dir)
    s3_samp_path = _resolve_existing_path(str(s3_dir / "stage3_samples.parquet"), ())
    s3_plof_path = s3_dir / "stage3_plof_af_0p01_unweighted_count.npz"
    if s3_samp_path and s3_samp_path.exists() and s3_plof_path.exists():
        assert snp_manifest is not None
        s3_samples = _read_table(s3_samp_path)
        X_plof = sparse.load_npz(s3_plof_path).tocsr()
        s3_mis_path = s3_dir / "stage3_missense_revel_0p5_af_0p01_unweighted_count.npz"
        if s3_mis_path.exists():
            X_mis = sparse.load_npz(s3_mis_path).tocsr()
            X_s3_raw = (X_plof + X_mis).tocsr()
        else:
            X_s3_raw = X_plof
 
        try:
            X_s3_aligned, keep_idx = _align_sparse_to_ids(
                X_s3_raw, s3_samples, snp_manifest["person_id"].to_numpy(), str(s3_samp_path)
            )
            sub_man = snp_manifest.iloc[keep_idx].reset_index(drop=True)
            Z_s3, st_s3 = preprocess_sparse_modality(
                X_s3_aligned, n_components=args.n_pcs_per_modality, seed=args.seed
            )
            mod_name = "SNPs/Indels — Rare Coding (Stage 3, Unbiased)"
            rec = {
                "name": mod_name,
                "key": "stage3",
                "manifest_df": sub_man,
                "Z": Z_s3,
                "stats": st_s3,
                "pid_to_row": {p: i for i, p in enumerate(sub_man["person_id"])},
            }
            modalities.append(rec)
            latent_by_key["stage3"] = rec
            print(f"[Loaded] {mod_name}: N={len(sub_man)}, kept={st_s3['n_kept_features']}", flush=True)
        except Exception as exc:
            print(f"[Skip] Stage 3 Rare Coding: {exc}", flush=True)
 
    # 2. Stage 1 Common ACAF (Held-Out Fold k ONLY — leak-free)
    acaf_dir = Path(args.acaf_dir)
    r2_tag = f"{float(args.acaf_ld_r2):g}".replace(".", "p")
    s1_npz_path = acaf_dir / f"acaf_dosages_r2_{r2_tag}.npz"
    s1_samp_path = _resolve_existing_path(str(acaf_dir / "acaf_samples.parquet"), ())
    s1_cand_path = _resolve_existing_path(str(acaf_dir / f"acaf_fold_candidates_r2_{r2_tag}.parquet"), ())
    if s1_npz_path.exists() and s1_samp_path and s1_samp_path.exists():
        if splits_df is None or s1_cand_path is None or not s1_cand_path.exists():
            print(
                "[Warn] Skipping Stage 1 Common ACAF: --splits and acaf_fold_candidates are required "
                "to embed strictly on the held-out outer fold without screening leakage.",
                flush=True,
            )
        else:
            assert snp_manifest is not None
            fold_pids = set(
                splits_df.loc[splits_df["outer_fold"] == int(args.outer_fold), "person_id"].astype(str)
            )
            sub_fold_man = snp_manifest[snp_manifest["person_id"].isin(fold_pids)].reset_index(drop=True)
            cand_df = _read_table(s1_cand_path)
            fold_cols = cand_df.loc[cand_df["outer_fold"] == int(args.outer_fold)].sort_values("rank")[
                "var_col_idx"
            ].to_numpy(dtype=np.int64)
            if len(sub_fold_man) >= 6 and len(fold_cols) > 0:
                s1_samples = _read_table(s1_samp_path)
                X_s1_full = sparse.load_npz(s1_npz_path).tocsr()[:, fold_cols]
                try:
                    X_s1_aligned, keep_idx = _align_sparse_to_ids(
                        X_s1_full, s1_samples, sub_fold_man["person_id"].to_numpy(), str(s1_samp_path)
                    )
                    sub_man = sub_fold_man.iloc[keep_idx].reset_index(drop=True)
                    Z_s1, st_s1 = preprocess_sparse_modality(
                        X_s1_aligned, n_components=args.n_pcs_per_modality, seed=args.seed
                    )
                    mod_name = f"SNPs/Indels — Common ACAF (Stage 1, Fold {args.outer_fold} Held-Out)"
                    rec = {
                        "name": mod_name,
                        "key": "stage1",
                        "manifest_df": sub_man,
                        "Z": Z_s1,
                        "stats": st_s1,
                        "pid_to_row": {p: i for i, p in enumerate(sub_man["person_id"])},
                    }
                    modalities.append(rec)
                    latent_by_key["stage1"] = rec
                    print(f"[Loaded] {mod_name}: N={len(sub_man)}, kept={st_s1['n_kept_features']}", flush=True)
                except Exception as exc:
                    print(f"[Skip] Stage 1 Common ACAF: {exc}", flush=True)
 
    # 3. Stage 2 Exome Coding (Held-Out Fold k ONLY — leak-free)
    s2_dir = Path(args.stage2_dir)
    s2_npz_path = s2_dir / "stage2_nonsynonymous_plus_lof_dosage_sum.npz"
    if not s2_npz_path.exists():
        s2_npz_path = s2_dir / "stage2_all_coding_dosage_sum.npz"
    s2_samp_path = _resolve_existing_path(str(s2_dir / "stage2_samples.parquet"), ())
    s2_cand_path = _resolve_existing_path(str(s2_dir / "stage2_fold_candidates.parquet"), ())
    if s2_npz_path.exists() and s2_samp_path and s2_samp_path.exists():
        if splits_df is None or s2_cand_path is None or not s2_cand_path.exists():
            print(
                "[Warn] Skipping Stage 2 Exome Coding: --splits and stage2_fold_candidates are required "
                "to avoid fold-screening leakage.",
                flush=True,
            )
        else:
            assert snp_manifest is not None
            fold_pids = set(
                splits_df.loc[splits_df["outer_fold"] == int(args.outer_fold), "person_id"].astype(str)
            )
            sub_fold_man = snp_manifest[snp_manifest["person_id"].isin(fold_pids)].reset_index(drop=True)
            cand_df = _read_table(s2_cand_path)
            if "scope" in cand_df.columns:
                scope_name = "nonsynonymous_plus_lof" if "nonsynonymous" in s2_npz_path.name else "all_coding"
                scoped = cand_df[cand_df["scope"].astype(str) == scope_name]
                if not scoped.empty:
                    cand_df = scoped
            fold_cols = cand_df.loc[cand_df["outer_fold"] == int(args.outer_fold)].sort_values("rank")[
                "gene_col_idx"
            ].to_numpy(dtype=np.int64)
            if len(sub_fold_man) >= 6 and len(fold_cols) > 0:
                s2_samples = _read_table(s2_samp_path)
                X_s2_full = sparse.load_npz(s2_npz_path).tocsr()[:, fold_cols]
                try:
                    X_s2_aligned, keep_idx = _align_sparse_to_ids(
                        X_s2_full, s2_samples, sub_fold_man["person_id"].to_numpy(), str(s2_samp_path)
                    )
                    sub_man = sub_fold_man.iloc[keep_idx].reset_index(drop=True)
                    Z_s2, st_s2 = preprocess_sparse_modality(
                        X_s2_aligned, n_components=args.n_pcs_per_modality, seed=args.seed
                    )
                    mod_name = f"SNPs/Indels — Exome Coding (Stage 2, Fold {args.outer_fold} Held-Out)"
                    rec = {
                        "name": mod_name,
                        "key": "stage2",
                        "manifest_df": sub_man,
                        "Z": Z_s2,
                        "stats": st_s2,
                        "pid_to_row": {p: i for i, p in enumerate(sub_man["person_id"])},
                    }
                    modalities.append(rec)
                    latent_by_key["stage2"] = rec
                    print(f"[Loaded] {mod_name}: N={len(sub_man)}, kept={st_s2['n_kept_features']}", flush=True)
                except Exception as exc:
                    print(f"[Skip] Stage 2 Exome Coding: {exc}", flush=True)
 
    # 4. SVs/CNVs (Phase 4 CRAM Matrix)
    sv_npz_dir = Path(args.sv_npz_dir)
    sv_map_tsv = Path(args.sv_map_tsv)
    if args.download_sv:
        _maybe_download_sv_assets(sv_npz_dir, sv_map_tsv, args.sv_npz_gcs, args.sv_map_gcs, args.gcp_project)
 
    if sv_map_tsv.exists() and sv_npz_dir.exists() and list(sv_npz_dir.glob("shard_*.npz")):
        assert sv_manifest is not None
        try:
            sv_pids, sv_mat = _load_sv_shards(sv_npz_dir)
            sv_df = _read_table(sv_map_tsv)
            pid_to_sv_row = {p: i for i, p in enumerate(sv_pids)}
            sub_sv_man = sv_manifest[sv_manifest["person_id"].isin(pid_to_sv_row)].copy().reset_index(drop=True)
            if len(sub_sv_man) < 6:
                raise ValueError(f"Only {len(sub_sv_man)} SV manifest participants matched shards.")
            row_idx = np.array([pid_to_sv_row[p] for p in sub_sv_man["person_id"]], dtype=np.int64)
            sv_mat_aligned = sv_mat[row_idx]
            ctrl_mask = sub_sv_man["label"].to_numpy(dtype=np.int64) == 0
            sex_bin = sub_sv_man["sex_binary"].to_numpy(dtype=np.int64)
 
            Z_sv, st_sv = preprocess_sv_matrix(
                sv_mat_aligned,
                sv_df,
                ctrl_mask=ctrl_mask,
                sex_binary=sex_bin,
                mode=args.sv_mode,
                min_ctrl_freq=args.min_sv_ctrl_freq,
                include_chrx=args.include_chrx,
                n_components=args.n_pcs_per_modality,
                seed=args.seed,
            )
            sv_tag = "Polymorphic Autosomal" if args.sv_mode.startswith("polymorphic") and not args.include_chrx else args.sv_mode
            mod_name = f"SVs/CNVs — {sv_tag} (Phase 4 CRAM)"
            rec = {
                "name": mod_name,
                "key": "sv",
                "manifest_df": sub_sv_man,
                "Z": Z_sv,
                "stats": st_sv,
                "pid_to_row": {p: i for i, p in enumerate(sub_sv_man["person_id"])},
            }
            modalities.append(rec)
            latent_by_key["sv"] = rec
            print(f"[Loaded] {mod_name}: N={len(sub_sv_man)}, kept={st_sv['n_kept_features']}", flush=True)
        except Exception as exc:
            print(f"[Skip] SVs/CNVs: {exc}", flush=True)
    else:
        print(f"[Skip] SVs/CNVs: missing {sv_map_tsv} or shards in {sv_npz_dir}", flush=True)
 
    # 5. Combined Multimodal Embeddings
    if "stage3" in latent_by_key and "sv" in latent_by_key:
        r_s3 = latent_by_key["stage3"]
        r_sv = latent_by_key["sv"]
        shared_pids = [p for p in r_sv["manifest_df"]["person_id"] if p in r_s3["pid_to_row"]]
        if len(shared_pids) >= 6:
            idx_s3 = [r_s3["pid_to_row"][p] for p in shared_pids]
            idx_sv = [r_sv["pid_to_row"][p] for p in shared_pids]
            comb_man = r_sv["manifest_df"].iloc[idx_sv].reset_index(drop=True)
            Z_comb = combine_modalities([r_s3["Z"][idx_s3], r_sv["Z"][idx_sv]])
            st_comb = {
                "n_samples": len(comb_man),
                "n_raw_features": r_s3["stats"]["n_raw_features"] + r_sv["stats"]["n_raw_features"],
                "n_kept_features": r_s3["stats"]["n_kept_features"] + r_sv["stats"]["n_kept_features"],
                "n_components": Z_comb.shape[1],
            }
            mod_name = "Combined — Rare SNPs/Indels + SVs (Unbiased)"
            modalities.append(
                {
                    "name": mod_name,
                    "key": "combined_unbiased",
                    "manifest_df": comb_man,
                    "Z": Z_comb,
                    "stats": st_comb,
                    "pid_to_row": {p: i for i, p in enumerate(comb_man["person_id"])},
                }
            )
            print(f"[Built] {mod_name}: N={len(comb_man)}, dims={Z_comb.shape[1]}", flush=True)
 
    if "stage1" in latent_by_key and "stage3" in latent_by_key and "sv" in latent_by_key:
        r_s1 = latent_by_key["stage1"]
        r_s3 = latent_by_key["stage3"]
        r_sv = latent_by_key["sv"]
        shared_pids = [
            p for p in r_s1["manifest_df"]["person_id"] if p in r_s3["pid_to_row"] and p in r_sv["pid_to_row"]
        ]
        if len(shared_pids) >= 6:
            idx_s1 = [r_s1["pid_to_row"][p] for p in shared_pids]
            idx_s3 = [r_s3["pid_to_row"][p] for p in shared_pids]
            idx_sv = [r_sv["pid_to_row"][p] for p in shared_pids]
            comb_man = r_sv["manifest_df"].iloc[idx_sv].reset_index(drop=True)
            Z_comb = combine_modalities([r_s1["Z"][idx_s1], r_s3["Z"][idx_s3], r_sv["Z"][idx_sv]])
            st_comb = {
                "n_samples": len(comb_man),
                "n_raw_features": (
                    r_s1["stats"]["n_raw_features"]
                    + r_s3["stats"]["n_raw_features"]
                    + r_sv["stats"]["n_raw_features"]
                ),
                "n_kept_features": (
                    r_s1["stats"]["n_kept_features"]
                    + r_s3["stats"]["n_kept_features"]
                    + r_sv["stats"]["n_kept_features"]
                ),
                "n_components": Z_comb.shape[1],
            }
            mod_name = f"Combined — Common+Rare SNPs/Indels + SVs (Fold {args.outer_fold} Held-Out)"
            modalities.append(
                {
                    "name": mod_name,
                    "key": "combined_all_heldout",
                    "manifest_df": comb_man,
                    "Z": Z_comb,
                    "stats": st_comb,
                    "pid_to_row": {p: i for i, p in enumerate(comb_man["person_id"])},
                }
            )
            print(f"[Built] {mod_name}: N={len(comb_man)}, dims={Z_comb.shape[1]}", flush=True)
 
    # Fallback if only SVs were loaded alongside manifest PCs (no Stage 1-3 matrices on disk)
    if "sv" in latent_by_key and "stage3" not in latent_by_key and "stage1" not in latent_by_key:
        r_sv = latent_by_key["sv"]
        pc_cols = [f"pc_{i}" for i in range(1, 17) if f"pc_{i}" in r_sv["manifest_df"].columns]
        if pc_cols:
            Z_pc = r_sv["manifest_df"][pc_cols].fillna(0.0).to_numpy(dtype=np.float64)
            Z_comb = combine_modalities([Z_pc, r_sv["Z"]])
            st_comb = {
                "n_samples": len(r_sv["manifest_df"]),
                "n_raw_features": len(pc_cols) + r_sv["stats"]["n_raw_features"],
                "n_kept_features": len(pc_cols) + r_sv["stats"]["n_kept_features"],
                "n_components": Z_comb.shape[1],
            }
            mod_name = "Combined — Genome-Wide SNP PCs + SVs"
            modalities.append(
                {
                    "name": mod_name,
                    "key": "combined_pcs_sv",
                    "manifest_df": r_sv["manifest_df"],
                    "Z": Z_comb,
                    "stats": st_comb,
                    "pid_to_row": r_sv["pid_to_row"],
                }
            )
 
    if not modalities:
        raise RuntimeError(
            "No variant modalities could be loaded. Ensure Stage 1/2/3 matrices and/or Phase 4 SV shards are available."
        )
 
    out_dir = Path(args.out_dir)
    results_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
 
    metric_rows: list[dict[str, Any]] = []
    panels_by_adj: dict[str, list[dict[str, Any]]] = {"unadjusted": [], "covariate_residualized": []}
    diag_source: tuple[str, Any, dict[str, np.ndarray]] | None = None
 
    # Build one task per (modality, adjustment, method). Latent-PCA scoring is its own task so it can
    # overlap with the slower t-SNE/UMAP fits. Tasks run in parallel across CPUs (--n-jobs).
    methods = [str(m).lower() for m in args.methods]
    tasks: list[dict[str, Any]] = []
    for m_i, mod in enumerate(modalities):
        man_df = mod["manifest_df"]
        y = man_df["label"].to_numpy(dtype=np.int64)
        cov_mat = build_covariate_design(man_df, max_pcs=16)
        for adj in ("unadjusted", "covariate_residualized"):
            for mth in ["latent_pca", *methods]:
                tasks.append(
                    {
                        "task_id": (m_i, adj, mth),
                        "Z": mod["Z"],
                        "cov_mat": cov_mat,
                        "y": y,
                        "adjustment": adj,
                        "method": mth,
                        "seed": args.seed,
                        "n_permutations": args.n_permutations,
                        "perplexity": args.perplexity,
                        "umap_n_neighbors": args.umap_n_neighbors,
                        "umap_min_dist": args.umap_min_dist,
                    }
                )
 
    n_workers = resolve_n_jobs(args.n_jobs)
    print(
        f"[Run] {len(tasks)} panel tasks ({len(modalities)} modalities x 2 adjustments x "
        f"{1 + len(methods)} spaces) on {min(n_workers, len(tasks))} parallel workers...",
        flush=True,
    )
    t_start = time.perf_counter()
    task_results = run_panel_tasks(tasks, n_jobs=args.n_jobs, verbose=5 if n_workers > 1 else 0)
    print(f"[Run] Panel tasks finished in {time.perf_counter() - t_start:.1f}s", flush=True)
 
    # Assemble outputs in the original deterministic order.
    for m_i, mod in enumerate(modalities):
        man_df = mod["manifest_df"]
        y = man_df["label"].to_numpy(dtype=np.int64)
        n_cases = int((y == 1).sum())
        n_ctrls = int((y == 0).sum())
 
        for adj in ("unadjusted", "covariate_residualized"):
            base_row = {
                "modality": mod["name"],
                "adjustment": adj,
                "cohort": args.cohort,
                "n_cases": _safe_cell_value(n_cases, AOU_MIN_CELL_SIZE),
                "n_controls": _safe_cell_value(n_ctrls, AOU_MIN_CELL_SIZE),
                "n_total": _safe_cell_value(len(man_df), AOU_MIN_CELL_SIZE),
                "n_raw_features": mod["stats"]["n_raw_features"],
                "n_kept_features": mod["stats"]["n_kept_features"],
            }
            latent_res = task_results[(m_i, adj, "latent_pca")]
            row = {
                **base_row,
                "method": "latent_pca",
                "space": "latent",
                "n_latent_dims": latent_res["n_latent_dims"],
                **latent_res["metrics"],
            }
            # Keep the original CSV column order.
            metric_rows.append({k: row[k] for k in _METRIC_COL_ORDER if k in row})
 
            coords_map: dict[str, np.ndarray] = {}
            coords_df = pd.DataFrame({"person_id": man_df["person_id"].to_numpy(), "label": y})
            for mth in methods:
                res = task_results[(m_i, adj, mth)]
                coords = res["coords"]
                sep_m = res["metrics"]
                coords_map[mth] = coords
                coords_df[f"{mth}_1"] = coords[:, 0]
                coords_df[f"{mth}_2"] = coords[:, 1]
                row = {
                    **base_row,
                    "method": mth,
                    "space": "2d_embedding",
                    "n_latent_dims": res["n_latent_dims"],
                    **sep_m,
                }
                metric_rows.append({k: row[k] for k in _METRIC_COL_ORDER if k in row})
                panels_by_adj[adj].append(
                    {
                        "modality": mod["name"],
                        "adjustment": adj,
                        "method": mth,
                        "coords": coords,
                        "y": y,
                        "metrics": sep_m,
                    }
                )
 
            coords_out = out_dir / f"embedding_coords_{_slugify(mod['name'])}_{adj}.csv"
            coords_df.to_csv(coords_out, index=False)
 
            if adj == "unadjusted" and (diag_source is None or mod["key"].startswith("combined")):
                diag_source = (mod["name"], man_df, coords_map)
 
    # Save Workbench-internal scatter & confounder diagnostic figures
    written_paths: dict[str, Path] = {}
    for adj, fig_name in (
        ("unadjusted", "variant_embeddings_unadjusted_scatter.png"),
        ("covariate_residualized", "variant_embeddings_residualized_scatter.png"),
    ):
        if panels_by_adj[adj]:
            p_fig = plot_workbench_scatter_grid(
                panels_by_adj[adj],
                out_dir / fig_name,
                title=f"hEDS vs. Control Variant Embeddings ({adj.replace('_', ' ').title()}, {args.cohort})",
            )
            written_paths[f"scatter_{adj}"] = p_fig
 
    if diag_source is not None:
        diag_name, diag_man, diag_coords = diag_source
        p_diag = plot_confounder_diagnostics(
            diag_coords,
            diag_man,
            out_dir / "confounder_diagnostics.png",
            title=f"Confounder Diagnostics — {diag_name}",
        )
        written_paths["confounder_diagnostics"] = p_diag
 
    # Save AoU-compliant KDE contour density plot (only panels meeting >= 20 cases & controls)
    aou_panels: list[dict[str, Any]] = []
    for rec in panels_by_adj["unadjusted"] + panels_by_adj["covariate_residualized"]:
        y_arr = rec["y"]
        if int((y_arr == 1).sum()) >= AOU_MIN_CELL_SIZE and int((y_arr == 0).sum()) >= AOU_MIN_CELL_SIZE:
            adj_label = "Unadjusted" if rec["adjustment"] == "unadjusted" else "Residualized"
            aou_panels.append(
                {
                    **rec,
                    "modality": f"{rec['modality']} ({adj_label})",
                }
            )
    if aou_panels:
        p_aou_fig = plot_aou_compliant_density_grid(
            aou_panels,
            results_dir / "figures" / "variant_embeddings_tsne_umap_density.png",
            min_cell_size=AOU_MIN_CELL_SIZE,
            title=f"hEDS vs. Control Variant Embeddings (t-SNE & UMAP KDE Contours, {args.cohort})",
        )
        written_paths["aou_density_figure"] = p_aou_fig
    else:
        print(
            f"[Warn] No panels met AoU minimum cell size (>={AOU_MIN_CELL_SIZE} cases & controls) for exportable density figure.",
            flush=True,
        )
 
    metrics_df = pd.DataFrame(metric_rows)
    check_dataframe_aou_compliance(
        metrics_df,
        count_cols=["n_cases", "n_controls", "n_total"],
        min_cell_size=AOU_MIN_CELL_SIZE,
    )
    metrics_csv = results_dir / "tables" / "variant_embedding_separation.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    written_paths["separation_table"] = metrics_csv
 
    # Print summary table
    print("\n=== Variant Embedding Case/Control Separation Summary ===", flush=True)
    for _, row in metrics_df.iterrows():
        print(
            f"  {row['modality']} | {row['adjustment']} | {row['method']:10s} | "
            f"kNN-AUC={row['knn15_cv_roc_auc']:.3f} | Lin-AUC={row['linear_cv_roc_auc']:.3f} | "
            f"Sil={row['silhouette_case_ctrl']:.3f} | Energy-p={row['energy_perm_p']:.3g}",
            flush=True,
        )
 
    emb_2d = metrics_df[metrics_df["space"] == "2d_embedding"]
    if not emb_2d.empty:
        best_row = emb_2d.sort_values("knn15_cv_roc_auc", ascending=False).iloc[0]
        res_2d = emb_2d[emb_2d["adjustment"] == "covariate_residualized"]
        best_res_auc = float(res_2d["knn15_cv_roc_auc"].max()) if not res_2d.empty else float("nan")
        verdict = (
            "STRONG separation"
            if best_res_auc >= 0.75
            else ("WEAK/MODEST separation" if best_res_auc >= 0.60 else "NO global cluster separation")
        )
        print(
            f"\n[Verdict] {verdict} after covariate residualization "
            f"(max residualized 2D kNN ROC-AUC={best_res_auc:.3f}; "
            f"overall best={best_row['modality']} [{best_row['adjustment']}, {best_row['method']}] "
            f"kNN ROC-AUC={best_row['knn15_cv_roc_auc']:.3f}).",
            flush=True,
        )
 
    return {"metrics_df": metrics_df, "paths": written_paths}
 
 
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sv-manifest", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--snp-manifest", default=None)
    parser.add_argument("--splits", default=None)
    parser.add_argument("--acaf-dir", default="data/stage1_acaf")
    parser.add_argument("--acaf-ld-r2", type=float, default=0.1)
    parser.add_argument("--stage2-dir", default="data/exome_matrices/stage2")
    parser.add_argument("--stage3-dir", default="data/exome_matrices/stage3")
    parser.add_argument("--sv-map-tsv", default="data_pure_heds_sv/phase3_sv_signature_map.tsv")
    parser.add_argument("--sv-npz-dir", default="/tmp/phase4_analyze_work/npz")
    parser.add_argument("--sv-npz-gcs", default=DEFAULT_SV_NPZ_GCS)
    parser.add_argument("--sv-map-gcs", default=DEFAULT_SV_MAP_GCS)
    parser.add_argument("--download-sv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--cohort", choices=["sv_matched", "eur_only"], default="sv_matched")
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument(
        "--sv-mode",
        choices=["polymorphic_binary", "polymorphic_continuous", "all_qc_binary"],
        default="polymorphic_binary",
    )
    parser.add_argument("--min-sv-ctrl-freq", type=float, default=0.02)
    parser.add_argument("--include-chrx", action="store_true", default=False)
    parser.add_argument("--n-pcs-per-modality", type=int, default=30)
    parser.add_argument("--methods", nargs="+", choices=["tsne", "umap"], default=["tsne", "umap"])
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--umap-n-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.2)
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument("--out-dir", default="outputs/embeddings")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel workers for the per-panel t-SNE/UMAP/metrics work (-1 = all CPUs, 1 = serial). "
        "Results are identical for any value.",
    )
    return parser.parse_args(argv)
 
 
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_embedding_pipeline(args)
 
 
if __name__ == "__main__":
    main()
 