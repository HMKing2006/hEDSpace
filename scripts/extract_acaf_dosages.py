"""Phase 2 (Stage 1): Extract QC-filtered, LD-pruned ACAF variant dosages via Hail/Spark."""

from __future__ import annotations

import argparse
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--acaf-mt", required=True, help="GCS path to CDRv9 dense ACAF MatrixTable")
    parser.add_argument("--out-dir", default="data/stage1_acaf", help="Cloud-only output directory")
    parser.add_argument("--ld-r2", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--bp-window-size", type=int, default=500_000)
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
) -> tuple[int, int]:
    """Stream non-reference dosages from a Hail MatrixTable into a compact CSR matrix."""
    import hail as hl
    import pandas as pd

    mt_indexed = mt.add_row_index("var_idx")
    rows_df = (
        mt_indexed.rows()
        .select(
            "var_idx",
            contig=mt_indexed.locus.contig,
            position=mt_indexed.locus.position,
            ref=mt_indexed.alleles[0],
            alt=mt_indexed.alleles[1],
            rsid=mt_indexed.rsid if "rsid" in mt_indexed.row else hl.missing(hl.tstr),
            ctrl_af=mt_indexed.ctrl_af,
        )
        .to_pandas()
    )
    rows_df = rows_df.sort_values("var_idx").reset_index(drop=True)
    n_vars = len(rows_df)

    # Extract only non-reference entries (dosage in {1, 2}) to avoid dense ~300k x M allocation
    entries = (
        mt_indexed.filter_entries(hl.is_defined(mt_indexed.GT) & (mt_indexed.GT.n_alt_alleles() > 0))
        .entries()
        .select("var_idx", s=mt_indexed.s, dosage=mt_indexed.GT.n_alt_alleles())
    )
    ent_df = entries.to_pandas()
    row_indices = ent_df["s"].astype(str).map(sample_id_to_row).to_numpy(dtype=np.int32)
    col_indices = ent_df["var_idx"].to_numpy(dtype=np.int32)
    values = ent_df["dosage"].to_numpy(dtype=np.float32)

    X_csr = sparse.csr_matrix((values, (row_indices, col_indices)), shape=(n_samples, n_vars), dtype=np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_npz, X_csr)
    rows_df.to_parquet(out_variants_parquet, index=False)
    return X_csr.shape[0], X_csr.shape[1]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import hail as hl
    import pandas as pd

    manifest = pd.read_parquet(args.manifest, columns=["person_id", "label"])
    manifest["person_id"] = manifest["person_id"].astype(str)
    sample_ids = manifest["person_id"].tolist()
    sample_id_to_row = {sid: idx for idx, sid in enumerate(sample_ids)}

    hl.init(default_reference="GRCh38")
    mt = hl.read_matrix_table(args.acaf_mt)

    if args.interval:
        mt = hl.filter_intervals(mt, [hl.parse_locus_interval(args.interval, reference_genome="GRCh38")])

    labels_ht = hl.Table.from_pandas(manifest).key_by("person_id")
    mt = mt.annotate_cols(label=labels_ht[mt.s].label)
    mt = mt.filter_cols(hl.is_defined(mt.label))

    # Autosomes only, PASS biallelic SNPs/indels
    mt = mt.filter_rows(mt.locus.in_autosome() & (hl.len(mt.alleles) == 2))
    if "filters" in mt.row:
        mt = mt.filter_rows(hl.is_defined(mt.filters) & (hl.len(mt.filters) == 0))
    mt = mt.filter_rows(hl.is_snp(mt.alleles[0], mt.alleles[1]) | hl.is_indel(mt.alleles[0], mt.alleles[1]))

    # Diploid & entry GQ/DP QC
    gt_ok = mt.GT.ploidy == 2
    if "GQ" in mt.entry:
        gt_ok = gt_ok & (mt.GQ >= args.min_gq)
    if "DP" in mt.entry:
        gt_ok = gt_ok & (mt.DP >= args.min_dp)
    mt = mt.annotate_entries(GT=hl.or_missing(gt_ok, mt.GT))

    # Group-specific call rate >= 0.98 and control HWE/MAF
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

    for r2 in args.ld_r2:
        pruned_ht = hl.ld_prune(mt.GT, r2=float(r2), bp_window_size=args.bp_window_size)
        mt_pruned = mt.filter_rows(hl.is_defined(pruned_ht[mt.row_key]))
        r2_tag = f"{r2:g}".replace(".", "p")
        npz_path = out_dir / f"acaf_dosages_r2_{r2_tag}.npz"
        var_path = out_dir / f"acaf_variants_r2_{r2_tag}.parquet"
        n_samp, n_var = _export_mt_to_sparse_csr(mt_pruned, sample_id_to_row, len(sample_ids), npz_path, var_path)
        print(f"Exported ld_r2={r2}: shape=({n_samp}, {n_var}) -> {npz_path}")
        if store:
            store.upload_file(npz_path, npz_path.name)
            store.upload_file(var_path, var_path.name)


if __name__ == "__main__":
    main()
