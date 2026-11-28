"""Phase 2 (Stages 2 & 3): Canonical VAT export & single-pass Hail/Spark Exome extractor."""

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

DEFAULT_VAT_BQ_TABLE = "wb-silky-artichoke-2408.variant_annotation_table_CDRv9.v9_vat_bigquery"
DEFAULT_VAT_GCS_URI = f"{DEFAULT_GCS_ARTIFACTS_PREFIX}/vat_canonical_parquet/vat_*.parquet"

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


def build_vat_export_sql(vat_bq_table: str, vat_gcs_uri: str) -> str:
    """Build BigQuery EXPORT DATA SQL collapsing v9_vat_bigquery to 1 canonical row per variant."""
    return f"""
EXPORT DATA OPTIONS(
    uri='{vat_gcs_uri}',
    format='PARQUET',
    overwrite=true
) AS
SELECT
    contig,
    position,
    ref_allele,
    alt_allele,
    gene_symbol,
    LOWER(ARRAY_TO_STRING(consequence, ',')) AS consequence,
    GREATEST(
        COALESCE(gnomad_all_af, 0.0),
        COALESCE(gnomad_max_af, 0.0),
        COALESCE(gvs_all_af, 0.0),
        COALESCE(gvs_max_af, 0.0)
    ) AS vat_af_max,
    COALESCE(revel, 0.0) AS revel,
    CASE WHEN LoF = 'HC' THEN 1 ELSE 0 END AS lof_hc,
    GREATEST(
        COALESCE(splice_ai_acceptor_gain_score, 0.0),
        COALESCE(splice_ai_acceptor_loss_score, 0.0),
        COALESCE(splice_ai_donor_gain_score, 0.0),
        COALESCE(splice_ai_donor_loss_score, 0.0)
    ) AS splice_ai_max
FROM `{vat_bq_table}`
WHERE gene_symbol IS NOT NULL
  AND gene_symbol != ''
  AND contig IS NOT NULL
  AND position IS NOT NULL
  AND ref_allele IS NOT NULL
  AND alt_allele IS NOT NULL
QUALIFY ROW_NUMBER() OVER (
    PARTITION BY contig, position, ref_allele, alt_allele
    ORDER BY
        (mane_select_name IS NOT NULL) DESC,
        COALESCE(is_canonical_transcript, FALSE) DESC,
        (LoF = 'HC') DESC,
        COALESCE(revel, -1.0) DESC
) = 1
""".strip()


def export_canonical_vat_parquet(project: str, vat_bq_table: str, vat_gcs_uri: str) -> None:
    """Execute BigQuery EXPORT DATA to stage deduplicated canonical VAT Parquet in GCS."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    sql = build_vat_export_sql(vat_bq_table, vat_gcs_uri)
    print(f"Exporting canonical VAT Parquet from {vat_bq_table} -> {vat_gcs_uri} ...", flush=True)
    job = client.query(sql)
    job.result()
    print("Canonical VAT Parquet export complete.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-vat-only", action="store_true", help="Run BigQuery canonical VAT export and exit.")
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--vat-bq-table", default=DEFAULT_VAT_BQ_TABLE)
    parser.add_argument("--vat-gcs-uri", default=DEFAULT_VAT_GCS_URI)
    parser.add_argument("--manifest", help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--splits", default=None, help="Path to cv_splits_v1.parquet for Stage 2 fold screening")
    parser.add_argument("--max-stage2-genes-per-fold", type=int, default=2000)
    parser.add_argument("--exome-mt", help="GCS path to CDRv9 dense Exome MatrixTable")
    parser.add_argument("--vat-path", default=DEFAULT_VAT_GCS_URI, help="GCS Parquet glob, .ht, or BQ table")
    parser.add_argument("--out-dir", default="data/exome_matrices", help="Cloud-only output directory")
    parser.add_argument("--tmp-parquet-dir", default="data/exome_tmp_parquet", help="Local temp Parquet staging dir")
    parser.add_argument(
        "--tmp-parquet-gcs",
        default=f"{DEFAULT_GCS_ARTIFACTS_PREFIX}/tmp_exome_parquet",
        help="GCS temp Parquet directory for multi-node Spark entry export",
    )
    parser.add_argument("--interval", default=None, help="Optional GRCh38 smoke-test interval (e.g. chr22)")
    parser.add_argument("--min-call-rate", type=float, default=0.98)
    parser.add_argument("--min-gq", type=int, default=20)
    parser.add_argument("--min-dp", type=int, default=10)
    parser.add_argument("--gcs-prefix", default=None, help="Optional gs://.../exome_matrices prefix")
    return parser.parse_args(argv)


def _load_vat_hail_table(hl: Any, vat_path: str) -> Any:
    """Load pre-exported canonical VAT Parquet, Hail Table (.ht), or BigQuery table."""
    if vat_path.endswith(".ht") or vat_path.endswith(".ht/"):
        return hl.read_table(vat_path)
    if vat_path.startswith("gs://") or Path(vat_path).exists() or "*" in vat_path:
        from pyspark.sql import SparkSession

        spark = SparkSession.getActiveSession()
        if "parquet" in vat_path.lower() or vat_path.endswith(".parquet"):
            df = spark.read.parquet(vat_path)
            return hl.Table.from_spark(df)
        return hl.import_table(vat_path, impute=True)

    from pyspark.sql import SparkSession

    spark = SparkSession.getActiveSession()
    df = spark.read.format("bigquery").option("table", vat_path).load()
    return hl.Table.from_spark(df)


def _normalize_vat_table(hl: Any, vat_ht: Any) -> Any:
    """Normalize canonical VAT Parquet or raw v9_vat_bigquery columns to (locus, alleles)-keyed HT."""
    fields = set(vat_ht.row)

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

    # Handle ARRAY<STRING> consequence if loaded directly from raw BQ without canonical Parquet export
    csq_dtype = vat_ht[csq_col].dtype
    if isinstance(csq_dtype, hl.tarray):
        csq_expr = hl.delimit(vat_ht[csq_col], ",").lower()
    else:
        csq_expr = hl.str(vat_ht[csq_col]).lower()

    if "vat_af_max" in vat_ht.row:
        af_expr = hl.coalesce(hl.float64(vat_ht.vat_af_max), 0.0)
    else:
        af_candidates = [
            hl.coalesce(hl.float64(vat_ht[c]), 0.0)
            for c in ("gnomad_all_af", "gnomad_max_af", "gvs_all_af", "gvs_max_af")
            if c in vat_ht.row
        ]
        af_expr = hl.max(af_candidates) if af_candidates else hl.float64(0.0)

    if "lof_hc" in vat_ht.row:
        lof_expr = hl.coalesce(hl.int32(vat_ht.lof_hc), 0)
    elif "LoF" in vat_ht.row:
        lof_expr = hl.if_else(hl.coalesce(hl.str(vat_ht.LoF), "") == "HC", 1, 0)
    else:
        lof_expr = hl.int32(0)

    if "splice_ai_max" in vat_ht.row:
        splice_expr = hl.coalesce(hl.float64(vat_ht.splice_ai_max), 0.0)
    else:
        sai_cols = [
            hl.coalesce(hl.float64(vat_ht[c]), 0.0)
            for c in (
                "splice_ai_acceptor_gain_score",
                "splice_ai_acceptor_loss_score",
                "splice_ai_donor_gain_score",
                "splice_ai_donor_loss_score",
            )
            if c in vat_ht.row
        ]
        splice_expr = hl.max(sai_cols) if sai_cols else hl.float64(0.0)

    revel_expr = hl.coalesce(hl.float64(vat_ht.revel), 0.0) if "revel" in vat_ht.row else hl.float64(0.0)

    vat_ht = vat_ht.select(
        locus=vat_ht.locus,
        alleles=vat_ht.alleles,
        gene_symbol=hl.str(vat_ht[gene_col]),
        consequence=csq_expr,
        vat_af_max=af_expr,
        revel=revel_expr,
        lof_hc=lof_expr,
        splice_ai_max=splice_expr,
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
    dtype: Any = np.float32,
) -> dict[str, sparse.csr_matrix]:
    """Stream partitioned Spark Parquet entries in small batches into sparse CSR matrices."""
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
            raw_vals = batch.column(col).to_numpy(zero_copy_only=False)
            if dtype == np.uint8:
                vals = np.clip(np.rint(raw_vals), 0, 255).astype(np.uint8)
            else:
                vals = raw_vals.astype(dtype)
            nz = vals != 0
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
            mat = sparse.csr_matrix((v_all, (r_all, c_all)), shape=(n_samples, n_genes), dtype=dtype)
        else:
            mat = sparse.csr_matrix((n_samples, n_genes), dtype=dtype)
        out[col] = mat
    return out


def _stage_and_build_csrs(
    ent_ht: Any,
    tmp_gcs: str,
    tmp_dir: Path,
    sample_id_to_row: dict[str, int],
    gene_to_col: dict[str, int],
    n_samples: int,
    n_genes: int,
    value_cols: list[str],
    dtype: Any,
) -> dict[str, sparse.csr_matrix]:
    """Write Hail Table to GCS Parquet, copy locally, stream to CSR dict, and clean temp dirs."""
    ent_ht.to_spark().write.mode("overwrite").parquet(tmp_gcs)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gsutil", "-m", "cp", "-r", f"{tmp_gcs}/*", str(tmp_dir)], check=True)
    csrs = _build_csr_dict_from_parquet(
        tmp_dir, sample_id_to_row, gene_to_col, n_samples, n_genes, value_cols, dtype=dtype
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    subprocess.run(["gsutil", "-m", "rm", "-r", tmp_gcs], check=False)
    return csrs


def _select_stage2_fold_genes(
    hl: Any,
    gene_mt: Any,
    n_outer: int,
    max_genes_per_fold: int,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Compute training-only Cochran-Armitage |z| per outer fold for Stage 2 gene matrices."""
    def _fold_z(col_name: str, fold_idx: int):
        val = hl.float64(gene_mt[col_name])
        stats = hl.agg.filter(
            (gene_mt.outer_fold != fold_idx) & hl.is_defined(val),
            hl.struct(
                n=hl.agg.count(),
                sum_y=hl.agg.sum(gene_mt.label),
                sum_x=hl.agg.sum(val),
                sum_x2=hl.agg.sum(val * val),
                sum_xy=hl.agg.sum(val * gene_mt.label),
            ),
        )
        n = hl.float64(stats.n)
        y_mean = hl.float64(stats.sum_y) / n
        ss_y = n * y_mean * (1.0 - y_mean)
        cov_num = hl.float64(stats.sum_xy) - y_mean * hl.float64(stats.sum_x)
        ss_x = hl.max(hl.float64(stats.sum_x2) - (hl.float64(stats.sum_x) ** 2) / n, 0.0)
        denom = hl.sqrt(ss_x * ss_y)
        return hl.if_else(denom > 1e-12, hl.abs(hl.sqrt(n) * (cov_num / denom)), 0.0)

    scored_mt = gene_mt.annotate_rows(
        s2_z_all=hl.array([_fold_z("s2_all_coding_dosage_sum", f) for f in range(n_outer)]),
        s2_z_nonsyn=hl.array([_fold_z("s2_nonsyn_dosage_sum", f) for f in range(n_outer)]),
    ).persist()

    rows_ht = scored_mt.rows().select("s2_z_all", "s2_z_nonsyn")
    union_genes: set[str] = set()
    cand_records: list[dict[str, Any]] = []
    for f in range(n_outer):
        for scope_name, z_field in (
            ("all_coding", "s2_z_all"),
            ("nonsynonymous_plus_lof", "s2_z_nonsyn"),
        ):
            top_rows = rows_ht.annotate(z=rows_ht[z_field][f]).order_by(hl.desc("z")).take(max_genes_per_fold)
            for rank_i, row in enumerate(top_rows):
                g_name = str(row.gene)
                union_genes.add(g_name)
                cand_records.append(
                    {
                        "outer_fold": f,
                        "scope": scope_name,
                        "rank": rank_i,
                        "gene": g_name,
                        "train_abs_z": float(row.z),
                    }
                )
    scored_mt.unpersist()
    return union_genes, cand_records


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.export_vat_only:
        export_canonical_vat_parquet(args.project, args.vat_bq_table, args.vat_gcs_uri)
        return

    if not args.manifest or not args.exome_mt:
        raise SystemExit("--manifest and --exome-mt are required unless --export-vat-only is set.")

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
    mt = hl.read_matrix_table(args.exome_mt)
    if args.interval:
        mt = hl.filter_intervals(mt, [hl.parse_locus_interval(args.interval, reference_genome="GRCh38")])

    labels_ht = hl.Table.from_pandas(manifest).key_by("person_id")
    mt = mt.annotate_cols(
        label=labels_ht[mt.s].label,
        **({"outer_fold": labels_ht[mt.s].outer_fold} if args.splits else {}),
    )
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
        lof_hc=ann.lof_hc,
        splice_ai_max=ann.splice_ai_max,
    )
    mt = mt.filter_rows(hl.is_defined(mt.gene))

    is_plof = (mt.lof_hc == 1) | hl.literal(set(PLOF_CONSEQUENCES)).any(lambda p: mt.csq.contains(p))
    is_nonsyn = (mt.lof_hc == 1) | hl.literal(set(NONSYN_CONSEQUENCES)).any(lambda p: mt.csq.contains(p))
    is_mis = mt.csq.contains("missense_variant")
    inv_af_w = 1.0 / hl.sqrt(hl.max(mt.af_max, 1e-5))

    mt = mt.annotate_rows(
        is_plof=is_plof,
        is_nonsyn=is_nonsyn,
        is_mis_0p5=is_mis & (mt.revel >= 0.5),
        is_mis_0p7=is_mis & (mt.revel >= 0.7),
        is_mis_rev_sai=(is_mis & (mt.revel >= 0.5)) | (mt.splice_ai_max >= 0.2),
        inv_af_w=inv_af_w,
    )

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
            ("revel_0p5_or_spliceai", mt.is_mis_rev_sai),
        ):
            agg_exprs[f"s3_missense_{mis_name}_af_{af_tag}_unweighted_count"] = hl.agg.sum(
                hl.if_else(in_af & mis_cond, d, 0)
            )
            agg_exprs[f"s3_missense_{mis_name}_af_{af_tag}_inverse_af_weighted"] = hl.agg.sum(
                hl.if_else(in_af & mis_cond, hl.float64(d) * mt.inv_af_w, 0.0)
            )

    gene_mt = mt.group_rows_by(gene=mt.gene).aggregate(**agg_exprs).persist()
    all_genes = sorted(gene_mt.rows().select().to_pandas()["gene"].astype(str).tolist())
    tmp_gcs = args.tmp_parquet_gcs.rstrip("/")
    tmp_dir = Path(args.tmp_parquet_dir)

    out_root = Path(args.out_dir)
    s2_dir = out_root / "stage2"
    s3_dir = out_root / "stage3"
    s2_dir.mkdir(parents=True, exist_ok=True)
    s3_dir.mkdir(parents=True, exist_ok=True)
    manifest[["person_id", "label"]].to_parquet(s2_dir / "stage2_samples.parquet", index=False)
    manifest[["person_id", "label"]].to_parquet(s3_dir / "stage3_samples.parquet", index=False)

    # Split Stage 2 export: fold-screened genes (<= max_stage2_genes_per_fold per fold) as uint8 CSR
    s2_cols = ["s2_all_coding_dosage_sum", "s2_nonsyn_dosage_sum"]
    cand_records: list[dict[str, Any]] = []
    if args.splits and n_outer > 0:
        s2_union_genes, cand_records = _select_stage2_fold_genes(
            hl, gene_mt, n_outer=n_outer, max_genes_per_fold=args.max_stage2_genes_per_fold
        )
        s2_genes = sorted(s2_union_genes)
        gene_mt_s2 = gene_mt.filter_rows(hl.literal(s2_union_genes).contains(gene_mt.gene))
    else:
        s2_genes = all_genes
        gene_mt_s2 = gene_mt

    s2_gene_to_col = {g: i for i, g in enumerate(s2_genes)}
    s2_ent_ht = (
        gene_mt_s2.filter_entries(gene_mt_s2.s2_all_coding_dosage_sum > 0)
        .entries()
        .select("gene", s=gene_mt_s2.s, **{c: gene_mt_s2[c] for c in s2_cols})
    )
    s2_csrs = _stage_and_build_csrs(
        s2_ent_ht,
        tmp_gcs=f"{tmp_gcs}/stage2",
        tmp_dir=tmp_dir / "stage2",
        sample_id_to_row=sample_id_to_row,
        gene_to_col=s2_gene_to_col,
        n_samples=len(sample_ids),
        n_genes=len(s2_genes),
        value_cols=s2_cols,
        dtype=np.uint8,
    )
    pd.DataFrame({"gene": s2_genes}).to_parquet(s2_dir / "stage2_genes.parquet", index=False)
    s2_map = {
        "all_coding": s2_csrs["s2_all_coding_dosage_sum"],
        "nonsynonymous_plus_lof": s2_csrs["s2_nonsyn_dosage_sum"],
    }
    for scope, mat in s2_map.items():
        sparse.save_npz(s2_dir / f"stage2_{scope}_dosage_sum.npz", mat)
        bin_mat = (mat > 0).astype(np.uint8)
        bin_mat.eliminate_zeros()
        sparse.save_npz(s2_dir / f"stage2_{scope}_binary_carrier.npz", bin_mat)

    if cand_records:
        for rec in cand_records:
            rec["gene_col_idx"] = s2_gene_to_col[rec.pop("gene")]
        pd.DataFrame(cand_records).to_parquet(s2_dir / "stage2_fold_candidates.parquet", index=False)

    # Split Stage 3 export: rare-variant burdens (s3_any_rare > 0) across ALL genes as float32 CSR
    s3_cols = [c for c in agg_exprs if c.startswith("s3_")]
    s3_gene_to_col = {g: i for i, g in enumerate(all_genes)}
    s3_any_rare = hl.sum([hl.float64(gene_mt[c]) for c in s3_cols]) > 0.0
    s3_ent_ht = (
        gene_mt.filter_entries(s3_any_rare)
        .entries()
        .select("gene", s=gene_mt.s, **{c: gene_mt[c] for c in s3_cols})
    )
    s3_csrs = _stage_and_build_csrs(
        s3_ent_ht,
        tmp_gcs=f"{tmp_gcs}/stage3",
        tmp_dir=tmp_dir / "stage3",
        sample_id_to_row=sample_id_to_row,
        gene_to_col=s3_gene_to_col,
        n_samples=len(sample_ids),
        n_genes=len(all_genes),
        value_cols=s3_cols,
        dtype=np.float32,
    )
    pd.DataFrame({"gene": all_genes}).to_parquet(s3_dir / "stage3_genes.parquet", index=False)
    for col, mat in s3_csrs.items():
        fname = col.replace("s3_", "stage3_") + ".npz"
        sparse.save_npz(s3_dir / fname, mat)

    if args.gcs_prefix:
        store = ArtifactStore(out_root, gcs_prefix=args.gcs_prefix)
        for sub in (s2_dir, s3_dir):
            for p in sub.iterdir():
                if p.is_file():
                    store.upload_file(p, f"{sub.name}/{p.name}")

    gene_mt.unpersist()
    print(
        f"Exported Stage 2 ({len(sample_ids)} x {len(s2_genes)} genes, uint8) "
        f"& Stage 3 ({len(sample_ids)} x {len(all_genes)} genes, float32) sparse matrices."
    )


if __name__ == "__main__":
    main()
