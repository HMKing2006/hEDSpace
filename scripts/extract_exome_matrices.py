"""Phase 2 (Stages 2 & 3): Single-pass Hail/Spark extractor for gene & rare-burden matrices."""

from __future__ import annotations

import argparse
import shutil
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

PLOF_CONSEQUENCES = (
    "stop_gained",
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
)
NONSYN_CONSEQUENCES = (
    *PLOF_CONSEQUENCES,
    "missense_variant",
    "inframe_insertion",
    "inframe_deletion",
    "protein_altering_variant",
    "start_lost",
    "stop_lost",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--exome-mt", required=True, help="GCS path to CDRv9 dense Exome MatrixTable")
    parser.add_argument("--vat-path", required=True, help="BigQuery project.dataset.table or gs:// VAT path")
    parser.add_argument("--out-dir", default="data/exome_matrices", help="Cloud-only output directory")
    parser.add_argument("--tmp-parquet-dir", default="data/exome_tmp_parquet", help="Temp Parquet staging dir")
    parser.add_argument("--interval", default=None, help="Optional GRCh38 smoke-test interval (e.g. chr22)")
    parser.add_argument("--min-call-rate", type=float, default=0.98)
    parser.add_argument("--min-gq", type=int, default=20)
    parser.add_argument("--min-dp", type=int, default=10)
    parser.add_argument("--gcs-prefix", default=None, help="Optional gs://.../exome_matrices prefix")
    return parser.parse_args(argv)


def _load_vat_hail_table(hl: Any, vat_path: str) -> Any:
    """Load variant_annotation_table_CDRv9 from BigQuery, Hail Table (.ht), or Parquet/TSV."""
    if vat_path.endswith(".ht") or vat_path.endswith(".ht/"):
        return hl.read_table(vat_path)
    if vat_path.startswith("gs://") or Path(vat_path).exists():
        if vat_path.endswith(".parquet") or "parquet" in vat_path:
            spark = hl.current_backend()._jbackend.sparkContext() if hasattr(hl.current_backend(), "_jbackend") else None
            _ = spark
            from pyspark.sql import SparkSession

            df = SparkSession.getActiveSession().read.parquet(vat_path)
            return hl.Table.from_spark(df)
        return hl.import_table(vat_path, impute=True)

    # BigQuery project.dataset.table via spark-bigquery connector
    from pyspark.sql import SparkSession

    spark = SparkSession.getActiveSession()
    df = spark.read.format("bigquery").option("table", vat_path).load()
    return hl.Table.from_spark(df)


def _normalize_vat_table(hl: Any, vat_ht: Any) -> Any:
    """Standardize locus, alleles, gene_symbol, consequence, af_max, revel, alphamissense, cadd."""
    fields = set(vat_ht.row)

    # Construct locus & alleles key if VAT uses contig/position/ref/alt columns
    if "locus" not in fields or "alleles" not in fields:
        contig_col = next(c for c in ("contig", "chrom", "chr") if c in fields)
        pos_col = next(c for c in ("position", "pos") if c in fields)
        ref_col = next(c for c in ("ref_allele", "ref", "reference") if c in fields)
        alt_col = next(c for c in ("alt_allele", "alt", "alternate") if c in fields)
        contig_expr = hl.if_else(
            hl.str(vat_ht[contig_col]).startswith("chr"),
            hl.str(vat_ht[contig_col]),
            hl.str("chr") + hl.str(vat_ht[contig_col]),
        )
        vat_ht = vat_ht.annotate(
            locus=hl.locus(contig_expr, hl.int32(vat_ht[pos_col]), reference_genome="GRCh38"),
            alleles=[hl.str(vat_ht[ref_col]), hl.str(vat_ht[alt_col])],
        )

    gene_col = next((c for c in ("gene_symbol", "SYMBOL", "gene") if c in vat_ht.row), None)
    csq_col = next((c for c in ("consequence", "Consequence", "most_severe_consequence") if c in vat_ht.row), None)
    if gene_col is None or csq_col is None:
        raise KeyError(f"VAT missing gene or consequence columns; found: {sorted(vat_ht.row)}")

    af_candidates = [
        hl.coalesce(hl.float64(vat_ht[c]), 0.0)
        for c in ("gnomad_all_af", "gnomad_af", "aou_af", "af", "AF", "gnomAD_AF")
        if c in vat_ht.row
    ]
    af_expr = hl.max(af_candidates) if af_candidates else hl.float64(0.0)

    revel_col = next((c for c in ("revel", "REVEL", "revel_score") if c in vat_ht.row), None)
    am_col = next((c for c in ("alphamissense_pathogenicity", "am_pathogenicity", "alphamissense_score") if c in vat_ht.row), None)
    cadd_col = next((c for c in ("cadd_phred", "CADD_PHRED", "cadd") if c in vat_ht.row), None)

    vat_ht = vat_ht.select(
        locus=vat_ht.locus,
        alleles=vat_ht.alleles,
        gene_symbol=hl.str(vat_ht[gene_col]),
        consequence=hl.str(vat_ht[csq_col]).lower(),
        vat_af_max=af_expr,
        revel=hl.coalesce(hl.float64(vat_ht[revel_col]), 0.0) if revel_col else hl.float64(0.0),
        alphamissense=hl.coalesce(hl.float64(vat_ht[am_col]), 0.0) if am_col else hl.float64(0.0),
        cadd=hl.coalesce(hl.float64(vat_ht[cadd_col]), 0.0) if cadd_col else hl.float64(0.0),
    )
    vat_ht = vat_ht.filter(hl.is_defined(vat_ht.gene_symbol) & (vat_ht.gene_symbol != ""))
    return vat_ht.key_by("locus", "alleles")


def _build_csr_dict_from_parquet(
    parquet_dir: Path,
    sample_id_to_row: dict[str, int],
    gene_to_col: dict[str, int],
    n_samples: int,
    n_genes: int,
    value_cols: list[str],
) -> dict[str, sparse.csr_matrix]:
    """Stream partitioned Spark Parquet entries in small batches into float32 sparse CSR matrices."""
    import pyarrow.dataset as ds

    dataset = ds.dataset(str(parquet_dir), format="parquet")
    acc: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        c: ([], [], []) for c in value_cols
    }

    scanner = dataset.scanner(columns=["s", "gene", *value_cols], batch_size=250_000)
    for batch in scanner.to_batches():
        s_arr = batch.column("s").to_pylist()
        g_arr = batch.column("gene").to_pylist()
        r_idx = np.fromiter((sample_id_to_row[str(x)] for x in s_arr), dtype=np.int32, count=len(s_arr))
        c_idx = np.fromiter((gene_to_col[str(g)] for g in g_arr), dtype=np.int32, count=len(g_arr))

        for col in value_cols:
            vals = batch.column(col).to_numpy(zero_copy_only=False).astype(np.float32)
            nz = vals != 0.0
            if np.any(nz):
                acc[col][0].append(r_idx[nz])
                acc[col][1].append(c_idx[nz])
                acc[col][2].append(vals[nz])

    out: dict[str, sparse.csr_matrix] = {}
    for col, (rs, cs, vs) in acc.items():
        if rs:
            r_all = np.concatenate(rs)
            c_all = np.concatenate(cs)
            v_all = np.concatenate(vs)
            mat = sparse.csr_matrix((v_all, (r_all, c_all)), shape=(n_samples, n_genes), dtype=np.float32)
        else:
            mat = sparse.csr_matrix((n_samples, n_genes), dtype=np.float32)
        out[col] = mat
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import hail as hl
    import pandas as pd

    manifest = pd.read_parquet(args.manifest, columns=["person_id", "label"])
    manifest["person_id"] = manifest["person_id"].astype(str)
    sample_ids = manifest["person_id"].tolist()
    sample_id_to_row = {sid: idx for idx, sid in enumerate(sample_ids)}

    hl.init(default_reference="GRCh38")
    mt = hl.read_matrix_table(args.exome_mt)
    if args.interval:
        mt = hl.filter_intervals(mt, [hl.parse_locus_interval(args.interval, reference_genome="GRCh38")])

    labels_ht = hl.Table.from_pandas(manifest).key_by("person_id")
    mt = mt.annotate_cols(label=labels_ht[mt.s].label)
    mt = mt.filter_cols(hl.is_defined(mt.label))

    # Autosome, PASS, biallelic SNP/indel, diploid + GQ/DP QC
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

    mt = mt.annotate_rows(
        case_cr=hl.agg.filter(mt.label == 1, hl.agg.fraction(hl.is_defined(mt.GT))),
        ctrl_cr=hl.agg.filter(mt.label == 0, hl.agg.fraction(hl.is_defined(mt.GT))),
        ctrl_af=hl.agg.filter(mt.label == 0, hl.agg.call_stats(mt.GT, mt.alleles).AF[1]),
    )
    mt = mt.filter_rows((mt.case_cr >= args.min_call_rate) & (mt.ctrl_cr >= args.min_call_rate))

    vat_ht = _normalize_vat_table(hl, _load_vat_hail_table(hl, args.vat_path))
    ann = vat_ht[mt.row_key]
    mt = mt.annotate_rows(
        gene=ann.gene_symbol,
        csq=ann.consequence,
        af_max=hl.max(ann.vat_af_max, hl.coalesce(mt.ctrl_af, 0.0)),
        revel=ann.revel,
        alphamissense=ann.alphamissense,
        cadd=ann.cadd,
    )
    mt = mt.filter_rows(hl.is_defined(mt.gene))

    is_plof = hl.literal(set(PLOF_CONSEQUENCES)).any(lambda p: mt.csq.contains(p))
    is_nonsyn = hl.literal(set(NONSYN_CONSEQUENCES)).any(lambda p: mt.csq.contains(p))
    is_mis = mt.csq.contains("missense_variant")
    inv_af_w = 1.0 / hl.sqrt(hl.max(mt.af_max, 1e-5))

    mt = mt.annotate_rows(
        is_plof=is_plof,
        is_nonsyn=is_nonsyn,
        is_mis_0p5=is_mis & (mt.revel >= 0.5),
        is_mis_0p7=is_mis & (mt.revel >= 0.7),
        is_mis_am_cadd=is_mis & ((mt.alphamissense >= 0.564) | (mt.cadd >= 20.0)),
        inv_af_w=inv_af_w,
    )

    # Single-pass gene-level aggregation in Spark across Stage 2 and Stage 3 definitions
    d = hl.coalesce(mt.GT.n_alt_alleles(), 0)
    agg_exprs: dict[str, Any] = {
        "s2_all_coding_dosage_sum": hl.agg.sum(d),
        "s2_nonsyn_dosage_sum": hl.agg.sum(hl.if_else(mt.is_nonsyn, d, 0)),
    }
    for af_cut, af_tag in ((0.01, "0p01"), (0.001, "0p001"), (0.0001, "0p0001")):
        in_af = mt.af_max < af_cut
        agg_exprs[f"s3_plof_af_{af_tag}_unweighted_count"] = hl.agg.sum(hl.if_else(in_af & mt.is_plof, d, 0))
        agg_exprs[f"s3_plof_af_{af_tag}_inverse_af_weighted"] = hl.agg.sum(
            hl.if_else(in_af & mt.is_plof, hl.float64(d) * mt.inv_af_w, 0.0)
        )
        for mis_name, mis_cond in (
            ("revel_0p5", mt.is_mis_0p5),
            ("revel_0p7", mt.is_mis_0p7),
            ("alphamissense_or_cadd20", mt.is_mis_am_cadd),
        ):
            agg_exprs[f"s3_missense_{mis_name}_af_{af_tag}_unweighted_count"] = hl.agg.sum(
                hl.if_else(in_af & mis_cond, d, 0)
            )
            agg_exprs[f"s3_missense_{mis_name}_af_{af_tag}_inverse_af_weighted"] = hl.agg.sum(
                hl.if_else(in_af & mis_cond, hl.float64(d) * mt.inv_af_w, 0.0)
            )

    gene_mt = mt.group_rows_by(gene=mt.gene).aggregate(**agg_exprs).persist()
    genes = sorted(gene_mt.rows().select().to_pandas()["gene"].astype(str).tolist())
    gene_to_col = {g: i for i, g in enumerate(genes)}

    value_cols = list(agg_exprs.keys())
    nz_cond = gene_mt.s2_all_coding_dosage_sum > 0
    ent_ht = gene_mt.filter_entries(nz_cond).entries().select("gene", s=gene_mt.s, **{c: gene_mt[c] for c in value_cols})

    tmp_dir = Path(args.tmp_parquet_dir)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    ent_ht.to_spark().write.mode("overwrite").parquet(str(tmp_dir))

    csrs = _build_csr_dict_from_parquet(tmp_dir, sample_id_to_row, gene_to_col, len(sample_ids), len(genes), value_cols)

    out_root = Path(args.out_dir)
    s2_dir = out_root / "stage2"
    s3_dir = out_root / "stage3"
    s2_dir.mkdir(parents=True, exist_ok=True)
    s3_dir.mkdir(parents=True, exist_ok=True)

    genes_df = pd.DataFrame({"gene": genes})
    genes_df.to_parquet(s2_dir / "stage2_genes.parquet", index=False)
    genes_df.to_parquet(s3_dir / "stage3_genes.parquet", index=False)
    manifest[["person_id", "label"]].to_parquet(s2_dir / "stage2_samples.parquet", index=False)
    manifest[["person_id", "label"]].to_parquet(s3_dir / "stage3_samples.parquet", index=False)

    # Save Stage 2 matrices (dosage_sum + binary_carrier)
    s2_map = {
        "all_coding": csrs["s2_all_coding_dosage_sum"],
        "nonsynonymous_plus_lof": csrs["s2_nonsyn_dosage_sum"],
    }
    for scope, mat in s2_map.items():
        sparse.save_npz(s2_dir / f"stage2_{scope}_dosage_sum.npz", mat)
        bin_mat = (mat > 0).astype(np.float32)
        bin_mat.eliminate_zeros()
        sparse.save_npz(s2_dir / f"stage2_{scope}_binary_carrier.npz", bin_mat)

    # Save Stage 3 matrices
    for col, mat in csrs.items():
        if col.startswith("s3_"):
            fname = col.replace("s3_", "stage3_") + ".npz"
            sparse.save_npz(s3_dir / fname, mat)

    if args.gcs_prefix:
        store = ArtifactStore(out_root, gcs_prefix=args.gcs_prefix)
        for sub in (s2_dir, s3_dir):
            for p in sub.iterdir():
                if p.is_file():
                    store.upload_file(p, f"{sub.name}/{p.name}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Exported Stage 2 & Stage 3 sparse matrices for {len(sample_ids)} samples x {len(genes)} genes.")


if __name__ == "__main__":
    main()
