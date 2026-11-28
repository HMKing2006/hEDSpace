"""Phase 2 (Stage 1): Extract QC-filtered, LD-pruned, fold-screened ACAF dosages via Hail/Spark."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.cache import ArtifactStore
from hedspace.constants import DEFAULT_GCP_PROJECT, DEFAULT_GCS_ARTIFACTS_PREFIX


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--manifest", required=True, help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--splits", default=None, help="Path to cv_splits_v1.parquet for fold-internal screening")
    parser.add_argument("--acaf-mt", required=True, help="GCS path to CDRv9 dense ACAF MatrixTable")
    parser.add_argument("--out-dir", default="data/stage1_acaf", help="Cloud-only output directory")
    parser.add_argument(
        "--tmp-parquet-gcs",
        default=f"{DEFAULT_GCS_ARTIFACTS_PREFIX}/tmp_acaf_parquet",
        help="GCS temp Parquet directory for multi-node Spark entry export",
    )
    parser.add_argument("--ld-r2", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--bp-window-size", type=int, default=500_000)
    parser.add_argument("--pre-prune-per-fold", type=int, default=15000)
    parser.add_argument("--ld-sample-size", type=int, default=5000)
    parser.add_argument("--max-variants-per-fold", type=int, default=2000)
    parser.add_argument("--interval", default=None, help="Optional GRCh38 smoke-test interval (e.g. chr22)")
    parser.add_argument("--min-call-rate", type=float, default=0.98)
    parser.add_argument("--min-hwe-p", type=float, default=1e-6)
    parser.add_argument("--min-gq", type=int, default=20)
    parser.add_argument("--min-dp", type=int, default=10)
    parser.add_argument("--min-maf", type=float, default=0.01)
    parser.add_argument("--gcs-prefix", default=None, help="Optional gs://.../stage1_acaf prefix")
    return parser.parse_args(argv)


def _export_mt_to_sparse_csr(
    mt: Any,
    sample_id_to_row: dict[str, int],
    n_samples: int,
    out_npz: Path,
    out_variants_parquet: Path,
    tmp_parquet_gcs: str,
    local_tmp_dir: Path,
    extra_row_fields: list[str] | None = None,
) -> tuple[int, int, Any]:
    """Stream non-reference dosages from Hail via GCS Parquet into a uint8 sparse CSR matrix."""
    import hail as hl
    import pyarrow.dataset as ds

    mt_indexed = mt.add_row_index("var_idx")
    select_kwargs: dict[str, Any] = {
        "contig": mt_indexed.locus.contig,
        "position": mt_indexed.locus.position,
        "ref": mt_indexed.alleles[0],
        "alt": mt_indexed.alleles[1],
        "rsid": mt_indexed.rsid if "rsid" in mt_indexed.row else hl.missing(hl.tstr),
        "ctrl_af": mt_indexed.ctrl_af,
    }
    for f in extra_row_fields or []:
        if f in mt_indexed.row:
            select_kwargs[f] = mt_indexed[f]

    rows_df = mt_indexed.rows().select("var_idx", **select_kwargs).to_pandas()
    rows_df = rows_df.sort_values("var_idx").reset_index(drop=True)
    n_vars = len(rows_df)

    entries = (
        mt_indexed.filter_entries(hl.is_defined(mt_indexed.GT) & (mt_indexed.GT.n_alt_alleles() > 0))
        .entries()
        .select("var_idx", s=mt_indexed.s, dosage=mt_indexed.GT.n_alt_alleles())
    )
    entries.to_spark().write.mode("overwrite").parquet(tmp_parquet_gcs)

    if local_tmp_dir.exists():
        shutil.rmtree(local_tmp_dir)
    local_tmp_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gsutil", "-m", "cp", "-r", f"{tmp_parquet_gcs.rstrip('/')}/*", str(local_tmp_dir)], check=True)

    dataset = ds.dataset(str(local_tmp_dir), format="parquet")
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    scanner = dataset.scanner(columns=["s", "var_idx", "dosage"], batch_size=250_000)
    for batch in scanner.to_batches():
        s_arr = batch.column("s").to_pylist()
        row_chunks.append(np.fromiter((sample_id_to_row[str(x)] for x in s_arr), dtype=np.int32, count=len(s_arr)))
        col_chunks.append(batch.column("var_idx").to_numpy(zero_copy_only=False).astype(np.int32))
        val_chunks.append(batch.column("dosage").to_numpy(zero_copy_only=False).astype(np.uint8))

    if row_chunks:
        X_csr = sparse.csr_matrix(
            (np.concatenate(val_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
            shape=(n_samples, n_vars),
            dtype=np.uint8,
        )
    else:
        X_csr = sparse.csr_matrix((n_samples, n_vars), dtype=np.uint8)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_npz, X_csr)
    rows_df.to_parquet(out_variants_parquet, index=False)

    shutil.rmtree(local_tmp_dir, ignore_errors=True)
    subprocess.run(["gsutil", "-m", "rm", "-r", tmp_parquet_gcs], check=False)
    return X_csr.shape[0], X_csr.shape[1], rows_df


def _annotate_fold_abs_z(mt_in: Any, n_outer: int) -> Any:
    """Annotate per-outer-fold training-only Cochran-Armitage |z| array on each variant row."""
    import hail as hl

    def _fold_abs_z(fold_idx: int):
        in_train = mt_in.outer_fold != fold_idx
        stats = hl.agg.filter(
            in_train & hl.is_defined(mt_in.GT),
            hl.struct(
                n=hl.agg.count(),
                sum_y=hl.agg.sum(mt_in.label),
                sum_x=hl.agg.sum(mt_in.GT.n_alt_alleles()),
                sum_x2=hl.agg.sum(mt_in.GT.n_alt_alleles() ** 2),
                sum_xy=hl.agg.sum(mt_in.GT.n_alt_alleles() * mt_in.label),
            ),
        )
        n = hl.float64(stats.n)
        y_mean = hl.float64(stats.sum_y) / n
        ss_y = n * y_mean * (1.0 - y_mean)
        cov_num = hl.float64(stats.sum_xy) - y_mean * hl.float64(stats.sum_x)
        ss_x = hl.max(hl.float64(stats.sum_x2) - (hl.float64(stats.sum_x) ** 2) / n, 0.0)
        denom = hl.sqrt(ss_x * ss_y)
        return hl.if_else(denom > 1e-12, hl.abs(hl.sqrt(n) * (cov_num / denom)), 0.0)

    return mt_in.annotate_rows(fold_abs_z=hl.array([_fold_abs_z(f) for f in range(n_outer)]))


def _select_top_per_fold(
    mt_scored: Any,
    n_outer: int,
    max_variants_per_fold: int,
) -> tuple[Any, dict[int, list[tuple[Any, float]]]]:
    """Keep union of top ``max_variants_per_fold`` variants ranked by precomputed ``fold_abs_z``."""
    import hail as hl

    rows_ht = mt_scored.rows().select("fold_abs_z")
    top_sets: dict[int, list[tuple[Any, float]]] = {}
    union_keys: set[tuple[Any, Any]] = set()
    for f in range(n_outer):
        top_rows = (
            rows_ht.annotate(z=rows_ht.fold_abs_z[f])
            .order_by(hl.desc("z"))
            .take(max_variants_per_fold)
        )
        top_sets[f] = [((r.locus, r.alleles), float(r.z)) for r in top_rows]
        for k, _ in top_sets[f]:
            union_keys.add(k)

    if not union_keys:
        return mt_scored.filter_rows(False), top_sets

    union_ht = hl.Table.parallelize(
        [{"locus": k[0], "alleles": k[1]} for k in union_keys],
        hl.tstruct(locus=mt_scored.locus.dtype, alleles=mt_scored.alleles.dtype),
    ).key_by("locus", "alleles")

    mt_union = mt_scored.filter_rows(hl.is_defined(union_ht[mt_scored.row_key]))
    return mt_union, top_sets


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import hail as hl
    import pandas as pd

    manifest = pd.read_parquet(args.manifest, columns=["person_id", "label"])
    manifest["person_id"] = manifest["person_id"].astype(str)
    n_outer = 0
    if args.splits:
        splits_df = pd.read_parquet(args.splits, columns=["person_id", "outer_fold"])
        splits_df["person_id"] = splits_df["person_id"].astype(str)
        manifest = manifest.merge(splits_df, on="person_id", how="inner")
        n_outer = int(manifest["outer_fold"].max()) + 1

    sample_ids = manifest["person_id"].tolist()
    sample_id_to_row = {sid: idx for idx, sid in enumerate(sample_ids)}

    hl.init(
        default_reference="GRCh38",
        spark_conf={
            "spark.hadoop.fs.gs.requester.pays.mode": "AUTO",
            "spark.hadoop.fs.gs.requester.pays.project.id": args.project,
        },
        idempotent=True,
    )
    mt = hl.read_matrix_table(args.acaf_mt)

    if args.interval:
        mt = hl.filter_intervals(mt, [hl.parse_locus_interval(args.interval, reference_genome="GRCh38")])

    labels_ht = hl.Table.from_pandas(manifest).key_by("person_id")
    mt = mt.annotate_cols(
        label=labels_ht[mt.s].label,
        **(
            {"outer_fold": labels_ht[mt.s].outer_fold}
            if args.splits
            else {}
        ),
    )
    mt = mt.filter_cols(hl.is_defined(mt.label))

    # Autosomes only, PASS biallelic SNPs/indels
    mt = mt.filter_rows(mt.locus.in_autosome() & (hl.len(mt.alleles) == 2))
    if "filters" in mt.row:
        mt = mt.filter_rows(hl.is_defined(mt.filters) & (hl.len(mt.filters) == 0))
    mt = mt.filter_rows(hl.is_snp(mt.alleles[0], mt.alleles[1]) | hl.is_indel(mt.alleles[0], mt.alleles[1]))

    gt_ok = mt.GT.ploidy == 2
    if "GQ" in mt.entry:
        gt_ok = gt_ok & (mt.GQ >= args.min_gq)
    if "DP" in mt.entry:
        gt_ok = gt_ok & (mt.DP >= args.min_dp)
    mt = mt.annotate_entries(GT=hl.or_missing(gt_ok, mt.GT))

    def _group_qc(target_label: int):
        return hl.agg.filter(
            mt.label == target_label,
            hl.struct(
                call_rate=hl.agg.fraction(hl.is_defined(mt.GT)),
                qc=hl.agg.call_stats(mt.GT, mt.alleles),
                hwe=hl.agg.hardy_weinberg_test(mt.GT),
            ),
        )

    mt = mt.annotate_rows(case_qc=_group_qc(1), ctrl_qc=_group_qc(0))
    mt = mt.filter_rows(
        (mt.case_qc.call_rate >= args.min_call_rate)
        & (mt.ctrl_qc.call_rate >= args.min_call_rate)
        & (mt.ctrl_qc.hwe.p_value >= args.min_hwe_p)
        & (hl.min(mt.ctrl_qc.qc.AF[1], 1.0 - mt.ctrl_qc.qc.AF[1]) >= args.min_maf)
    )
    mt = mt.annotate_rows(ctrl_af=mt.ctrl_qc.qc.AF[1]).persist()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "acaf_samples.parquet"
    manifest[["person_id", "label"]].to_parquet(samples_path, index=False)

    store = ArtifactStore(out_dir, gcs_prefix=args.gcs_prefix) if args.gcs_prefix else None
    if store:
        store.upload_file(samples_path, "acaf_samples.parquet")

    # Clumping-first screening: compute fold |z| before LD pruning to avoid genome-wide hl.ld_prune
    if args.splits and n_outer > 0:
        mt_scored = _annotate_fold_abs_z(mt, n_outer=n_outer).persist()
        mt_pre, _ = _select_top_per_fold(mt_scored, n_outer=n_outer, max_variants_per_fold=args.pre_prune_per_fold)
        mt_pre = mt_pre.persist()
        mt_scored.unpersist()
        mt.unpersist()
    else:
        mt_pre = mt

    ctrl_ids = sorted(manifest.loc[manifest["label"] == 0, "person_id"].astype(str).tolist())
    rng = np.random.default_rng(20261128)
    if len(ctrl_ids) > args.ld_sample_size:
        ctrl_sample = rng.choice(ctrl_ids, size=args.ld_sample_size, replace=False).tolist()
    else:
        ctrl_sample = ctrl_ids
    ctrl_set = hl.literal(set(ctrl_sample))
    mt_ld_sub = mt_pre.filter_cols(ctrl_set.contains(mt_pre.s))

    for r2 in args.ld_r2:
        pruned_ht = hl.ld_prune(mt_ld_sub.GT, r2=float(r2), bp_window_size=args.bp_window_size)
        mt_pruned = mt_pre.filter_rows(hl.is_defined(pruned_ht[mt_pre.row_key]))

        top_sets = None
        if args.splits and n_outer > 0:
            mt_export, top_sets = _select_top_per_fold(
                mt_pruned, n_outer=n_outer, max_variants_per_fold=args.max_variants_per_fold
            )
        else:
            mt_export = mt_pruned

        r2_tag = f"{r2:g}".replace(".", "p")
        npz_path = out_dir / f"acaf_dosages_r2_{r2_tag}.npz"
        var_path = out_dir / f"acaf_variants_r2_{r2_tag}.parquet"
        tmp_gcs = f"{args.tmp_parquet_gcs.rstrip('/')}/r2_{r2_tag}"
        local_tmp = out_dir / f"_tmp_parquet_{r2_tag}"
        n_samp, n_var, rows_df = _export_mt_to_sparse_csr(
            mt_export, sample_id_to_row, len(sample_ids), npz_path, var_path, tmp_gcs, local_tmp
        )
        print(f"Exported ld_r2={r2}: shape=({n_samp}, {n_var}) -> {npz_path}")

        if top_sets is not None:
            key_to_col = {
                (str(c), int(p), str(r), str(a)): int(idx)
                for idx, c, p, r, a in zip(
                    rows_df["var_idx"],
                    rows_df["contig"],
                    rows_df["position"],
                    rows_df["ref"],
                    rows_df["alt"],
                )
            }
            cand_records: list[dict[str, Any]] = []
            for f, ranked_items in top_sets.items():
                for rank_i, ((loc, alleles), z_val) in enumerate(ranked_items):
                    k = (str(loc.contig), int(loc.position), str(alleles[0]), str(alleles[1]))
                    if k in key_to_col:
                        cand_records.append(
                            {
                                "outer_fold": f,
                                "rank": rank_i,
                                "var_col_idx": key_to_col[k],
                                "train_abs_z": z_val,
                            }
                        )
            cand_path = out_dir / f"acaf_fold_candidates_r2_{r2_tag}.parquet"
            pd.DataFrame(cand_records).to_parquet(cand_path, index=False)
            if store:
                store.upload_file(cand_path, cand_path.name)

        if store:
            store.upload_file(npz_path, npz_path.name)
            store.upload_file(var_path, var_path.name)


if __name__ == "__main__":
    main()
