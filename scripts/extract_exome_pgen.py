"""Phase 2 (Stages 2 & 3): Compact coding VAT export & parallel pgenlib Exome extraction."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from hedspace.pgen_io import (
    DEFAULT_AUTOSOMES,
    build_psam_alignment,
    dense_vector_fold_abs_z,
    discover_chr_pgen_assets,
    gsutil_cp,
    normalize_contig,
)

DEFAULT_VAT_BQ_TABLE = "wb-silky-artichoke-2408.variant_annotation_table_CDRv9.v9_vat_bigquery"
DEFAULT_CODING_VAT_GCS_URI = f"{DEFAULT_GCS_ARTIFACTS_PREFIX}/vat_coding_parquet/vat_*.parquet"
DEFAULT_EXOME_PGEN_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/exome/pgen"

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
CODING_AND_SPLICE_SQL_CONSEQUENCES = (
    *NONSYN_CONSEQUENCES,
    "synonymous_variant",
    "splice_region_variant",
    "stop_retained_variant",
    "coding_sequence_variant",
    "incomplete_terminal_codon_variant",
)

STAGE3_COL_NAMES: tuple[str, ...] = tuple(
    f"stage3_{mask}_af_{af_tag}_{w}"
    for af_tag in ("0p01", "0p001", "0p0001")
    for mask in (
        "plof",
        "missense_revel_0p5",
        "missense_revel_0p7",
        "missense_revel_0p5_or_spliceai",
    )
    for w in ("unweighted_count", "inverse_af_weighted")
)


def build_coding_vat_export_sql(vat_bq_table: str, vat_gcs_uri: str) -> str:
    """Build BigQuery EXPORT DATA SQL exporting deduplicated canonical coding/splice VAT rows."""
    csq_list = ", ".join(f"'{c}'" for c in CODING_AND_SPLICE_SQL_CONSEQUENCES)
    return f"""
EXPORT DATA OPTIONS(
    uri='{vat_gcs_uri}',
    format='PARQUET',
    overwrite=true
) AS
WITH canonical_vat AS (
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
        ) AS splice_ai_max,
        consequence AS csq_array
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
)
SELECT
    contig,
    position,
    ref_allele,
    alt_allele,
    gene_symbol,
    consequence,
    vat_af_max,
    revel,
    lof_hc,
    splice_ai_max
FROM canonical_vat
WHERE lof_hc = 1
   OR splice_ai_max >= 0.2
   OR EXISTS (
       SELECT 1 FROM UNNEST(csq_array) AS c
       WHERE LOWER(c) IN ({csq_list})
   )
""".strip()


def export_coding_vat_parquet(project: str, vat_bq_table: str, vat_gcs_uri: str) -> None:
    """Execute BigQuery EXPORT DATA to stage compact coding VAT Parquet in GCS."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    sql = build_coding_vat_export_sql(vat_bq_table, vat_gcs_uri)
    print(f"Exporting compact coding VAT Parquet from {vat_bq_table} -> {vat_gcs_uri} ...", flush=True)
    job = client.query(sql)
    job.result()
    print("Compact coding VAT Parquet export complete.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-coding-vat-only", action="store_true")
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--vat-bq-table", default=DEFAULT_VAT_BQ_TABLE)
    parser.add_argument("--vat-gcs-uri", default=DEFAULT_CODING_VAT_GCS_URI)
    parser.add_argument("--vat-local-dir", default="data/vat_coding_parquet")
    parser.add_argument("--manifest", help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--splits", default=None, help="Path to cv_splits_v1.parquet")
    parser.add_argument("--pgen-gcs-prefix", default=DEFAULT_EXOME_PGEN_PREFIX)
    parser.add_argument("--chroms", nargs="+", default=list(DEFAULT_AUTOSOMES))
    parser.add_argument("--work-dir", default="/tmp/pgen_s23")
    parser.add_argument("--out-dir", default="data/exome_matrices")
    parser.add_argument("--gcs-prefix", default=None)
    parser.add_argument("--max-stage2-genes-per-fold", type=int, default=2000)
    parser.add_argument("--min-call-rate", type=float, default=0.98)
    parser.add_argument("--workers", type=int, default=min(16, max(1, os.cpu_count() or 4)))
    return parser.parse_args(argv)


def _match_chr_pvar_with_vat(pvar_path: Path, vat_local_dir: Path, chrom: str) -> list[tuple[str, int, float, int]]:
    """Join ``chrK.pvar`` PASS biallelic variants against coding VAT Parquet.

    Returns rows sorted by ``(gene_symbol, pvar_idx)`` with compact bitmask flags:
    bit0=is_nonsyn, bit1=is_plof, bit2=is_mis_0p5, bit3=is_mis_0p7, bit4=is_mis_rev_sai.
    """
    import pyarrow.dataset as ds

    vat_ds = ds.dataset(str(vat_local_dir), format="parquet")
    c_no_chr = chrom[3:] if chrom.startswith("chr") else chrom
    vat_tbl = vat_ds.to_table(
        filter=ds.field("contig").isin([chrom, c_no_chr]),
        columns=["position", "ref_allele", "alt_allele", "gene_symbol", "consequence", "vat_af_max", "revel", "lof_hc", "splice_ai_max"],
    )
    vat_lookup: dict[tuple[int, str, str], tuple[str, float, int]] = {}
    pos_col = vat_tbl["position"].to_pylist()
    ref_col = vat_tbl["ref_allele"].to_pylist()
    alt_col = vat_tbl["alt_allele"].to_pylist()
    gene_col = vat_tbl["gene_symbol"].to_pylist()
    csq_col = vat_tbl["consequence"].to_pylist()
    af_col = vat_tbl["vat_af_max"].to_pylist()
    rev_col = vat_tbl["revel"].to_pylist()
    lof_col = vat_tbl["lof_hc"].to_pylist()
    sai_col = vat_tbl["splice_ai_max"].to_pylist()

    for pos, ref, alt, gene, csq, af, rev, lof, sai in zip(
        pos_col, ref_col, alt_col, gene_col, csq_col, af_col, rev_col, lof_col, sai_col
    ):
        csq_s = str(csq or "").lower()
        lof_i = int(lof or 0)
        rev_f = float(rev or 0.0)
        sai_f = float(sai or 0.0)
        is_plof = lof_i == 1 or any(p in csq_s for p in PLOF_CONSEQUENCES)
        is_nonsyn = is_plof or any(p in csq_s for p in NONSYN_CONSEQUENCES)
        is_mis = "missense_variant" in csq_s
        flags = (
            (1 if is_nonsyn else 0)
            | (2 if is_plof else 0)
            | (4 if (is_mis and rev_f >= 0.5) else 0)
            | (8 if (is_mis and rev_f >= 0.7) else 0)
            | (16 if ((is_mis and rev_f >= 0.5) or sai_f >= 0.2) else 0)
        )
        vat_lookup[(int(pos), str(ref), str(alt))] = (str(gene), float(af or 0.0), flags)

    matched: list[tuple[str, int, float, int]] = []
    col_map: dict[str, int] | None = None
    pvar_idx = 0
    with open(pvar_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw or raw.startswith("##"):
                continue
            line = raw.rstrip("\r\n")
            if line.startswith("#CHROM"):
                cols = line.lstrip("#").split("\t")
                col_map = {c: i for i, c in enumerate(cols)}
                continue
            parts = line.split("\t")
            if col_map is None:
                _, _, _, pos_s, alt, ref = parts[:6]
                flt = "PASS"
            else:
                pos_s = parts[col_map["POS"]]
                ref = parts[col_map["REF"]]
                alt = parts[col_map["ALT"]]
                flt = parts[col_map["FILTER"]] if "FILTER" in col_map else "PASS"

            if "," not in alt and flt in ("PASS", "."):
                hit = vat_lookup.get((int(pos_s), ref, alt))
                if hit is not None:
                    matched.append((hit[0], pvar_idx, hit[1], hit[2]))
            pvar_idx += 1

    matched.sort(key=lambda x: (x[0], x[1]))
    return matched


def _worker_accumulate_genes(payload: dict[str, Any]) -> dict[str, Any]:
    """Process a contiguous chunk of genes from one ``.pgen`` file inside one worker."""
    import pgenlib

    pgen_path: str = payload["pgen_path"]
    sorted_psam_idx: np.ndarray = payload["sorted_psam_idx"]
    order_by_psam: np.ndarray = payload["order_by_psam"]
    label_sorted: np.ndarray = payload["label_sorted"]
    outer_fold_sorted: np.ndarray = payload["outer_fold_sorted"]
    n_outer: int = payload["n_outer"]
    min_call_rate: float = payload["min_call_rate"]
    gene_groups: list[tuple[str, list[tuple[int, float, int]]]] = payload["gene_groups"]

    case_mask = label_sorted == 1
    ctrl_mask = label_sorted == 0
    n_cases = int(case_mask.sum())
    n_ctrls = int(ctrl_mask.sum())
    n_samples = len(sorted_psam_idx)

    fold_train_n = np.array([(outer_fold_sorted != f).sum() for f in range(n_outer)], dtype=np.float64)
    fold_train_y = np.array([label_sorted[outer_fold_sorted != f].sum() for f in range(n_outer)], dtype=np.float64)
    fold_train_y_mean = fold_train_y / fold_train_n
    fold_train_ss_y = fold_train_n * fold_train_y_mean * (1.0 - fold_train_y_mean)

    s2_all_rows: list[np.ndarray] = []
    s2_all_cols: list[np.ndarray] = []
    s2_all_vals: list[np.ndarray] = []
    s2_ns_rows: list[np.ndarray] = []
    s2_ns_cols: list[np.ndarray] = []
    s2_ns_vals: list[np.ndarray] = []

    s3_acc: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]] = {
        c: ([], [], []) for c in STAGE3_COL_NAMES
    }
    gene_records: list[dict[str, Any]] = []

    with pgenlib.PgenReader(pgen_path.encode("utf-8"), sample_subset=sorted_psam_idx) as reader:
        buf_dtype = np.int8
        try:
            tb = np.empty(n_samples, dtype=np.int8)
            reader.read(0, tb, allele_idx=1)
        except TypeError:
            buf_dtype = np.int32

        buf = np.empty(n_samples, dtype=buf_dtype)
        s2_all = np.zeros(n_samples, dtype=np.uint16)
        s2_ns = np.zeros(n_samples, dtype=np.uint16)

        for local_g_idx, (gene_name, variants) in enumerate(gene_groups):
            s2_all.fill(0)
            s2_ns.fill(0)
            s3_dense: dict[str, np.ndarray] = {}

            for v_idx, vat_af_max, flags in variants:
                reader.read(int(v_idx), buf, allele_idx=1)
                if n_cases > 0 and ((buf[case_mask] >= 0).sum() / n_cases) < min_call_rate:
                    continue
                ctrl_valid = buf[ctrl_mask] >= 0
                n_ctrl_valid = int(ctrl_valid.sum())
                if n_ctrls > 0 and (n_ctrl_valid / n_ctrls) < min_call_rate:
                    continue

                ctrl_vals = buf[ctrl_mask]
                ctrl_sum = int(ctrl_vals[ctrl_valid].sum()) if n_ctrl_valid > 0 else 0
                ctrl_af = (ctrl_sum / (2.0 * n_ctrl_valid)) if n_ctrl_valid > 0 else 0.0
                af_max = max(vat_af_max, ctrl_af)

                np.maximum(buf, 0, out=buf)
                nz = np.flatnonzero(buf)
                if nz.size == 0:
                    continue
                d_nz = buf[nz].astype(np.uint16)
                s2_all[nz] += d_nz
                if flags & 1:
                    s2_ns[nz] += d_nz

                if af_max < 0.01 and (flags & (2 | 4 | 8 | 16)):
                    w = 1.0 / math.sqrt(max(af_max, 1e-5))
                    d_f = d_nz.astype(np.float32)
                    dw_f = d_f * np.float32(w)
                    active_masks: list[str] = []
                    if flags & 2:
                        active_masks.append("plof")
                    if flags & 4:
                        active_masks.append("missense_revel_0p5")
                    if flags & 8:
                        active_masks.append("missense_revel_0p7")
                    if flags & 16:
                        active_masks.append("missense_revel_0p5_or_spliceai")

                    for af_cut, af_tag in ((0.01, "0p01"), (0.001, "0p001"), (0.0001, "0p0001")):
                        if af_max < af_cut:
                            for mname in active_masks:
                                cu = f"stage3_{mname}_af_{af_tag}_unweighted_count"
                                cw = f"stage3_{mname}_af_{af_tag}_inverse_af_weighted"
                                arr_u = s3_dense.get(cu)
                                if arr_u is None:
                                    arr_u = np.zeros(n_samples, dtype=np.float32)
                                    s3_dense[cu] = arr_u
                                arr_u[nz] += d_f
                                arr_w = s3_dense.get(cw)
                                if arr_w is None:
                                    arr_w = np.zeros(n_samples, dtype=np.float32)
                                    s3_dense[cw] = arr_w
                                arr_w[nz] += dw_f

            z_all = dense_vector_fold_abs_z(
                s2_all, label_sorted, outer_fold_sorted, n_outer, fold_train_n, fold_train_y_mean, fold_train_ss_y
            )
            z_ns = dense_vector_fold_abs_z(
                s2_ns, label_sorted, outer_fold_sorted, n_outer, fold_train_n, fold_train_y_mean, fold_train_ss_y
            )
            rec: dict[str, Any] = {"gene": gene_name, "local_col": local_g_idx}
            for f in range(n_outer):
                rec[f"z_all_{f}"] = float(z_all[f])
                rec[f"z_ns_{f}"] = float(z_ns[f])
            gene_records.append(rec)

            nz_all = np.flatnonzero(s2_all)
            if nz_all.size > 0:
                s2_all_rows.append(order_by_psam[nz_all].astype(np.int32))
                s2_all_cols.append(np.full(nz_all.size, local_g_idx, dtype=np.int32))
                s2_all_vals.append(np.minimum(s2_all[nz_all], 255).astype(np.uint8))

            nz_ns = np.flatnonzero(s2_ns)
            if nz_ns.size > 0:
                s2_ns_rows.append(order_by_psam[nz_ns].astype(np.int32))
                s2_ns_cols.append(np.full(nz_ns.size, local_g_idx, dtype=np.int32))
                s2_ns_vals.append(np.minimum(s2_ns[nz_ns], 255).astype(np.uint8))

            for cname, vec in s3_dense.items():
                nz_s3 = np.flatnonzero(vec)
                if nz_s3.size > 0:
                    s3_acc[cname][0].append(order_by_psam[nz_s3].astype(np.int32))
                    s3_acc[cname][1].append(np.full(nz_s3.size, local_g_idx, dtype=np.int32))
                    s3_acc[cname][2].append(vec[nz_s3].astype(np.float32))

    return {
        "n_genes": len(gene_groups),
        "gene_records": gene_records,
        "s2_all": (s2_all_rows, s2_all_cols, s2_all_vals),
        "s2_ns": (s2_ns_rows, s2_ns_cols, s2_ns_vals),
        "s3_acc": s3_acc,
    }


def _pack_csr(chunks: tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]], shape: tuple[int, int], dtype: Any) -> sparse.csr_matrix:
    rs, cs, vs = chunks
    if rs:
        return sparse.csr_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=shape, dtype=dtype)
    return sparse.csr_matrix(shape, dtype=dtype)


def _process_one_chrom_exome(
    chrom: str,
    uris: tuple[str, str, str],
    args: argparse.Namespace,
    manifest_df: Any,
    n_outer: int,
    work_dir: Path,
    chr_cache_dir: Path,
) -> None:
    import pandas as pd

    done_flag = chr_cache_dir / f"{chrom}.done"
    if done_flag.exists():
        print(f"[{chrom}] Using existing exome chromosome cache in {chr_cache_dir}", flush=True)
        return

    t0 = time.time()
    pgen_uri, pvar_uri, psam_uri = uris
    chr_work = work_dir / chrom
    chr_work.mkdir(parents=True, exist_ok=True)
    local_pgen = chr_work / Path(pgen_uri).name
    local_pvar = chr_work / Path(pvar_uri).name
    local_psam = chr_work / Path(psam_uri).name
    vat_local_dir = Path(args.vat_local_dir)

    try:
        print(f"[{chrom}] Downloading {pgen_uri} ...", flush=True)
        gsutil_cp(pgen_uri, local_pgen, project=args.project)
        gsutil_cp(pvar_uri, local_pvar, project=args.project)
        gsutil_cp(psam_uri, local_psam, project=args.project)

        align = build_psam_alignment(local_psam, manifest_df["person_id"].astype(str).tolist())
        matched = _match_chr_pvar_with_vat(local_pvar, vat_local_dir, chrom)

        gene_groups: list[tuple[str, list[tuple[int, float, int]]]] = []
        for g, pvar_idx, af_v, fl in matched:
            if not gene_groups or gene_groups[-1][0] != g:
                gene_groups.append((g, [(pvar_idx, af_v, fl)]))
            else:
                gene_groups[-1][1].append((pvar_idx, af_v, fl))

        n_samples = len(manifest_df)
        label_sorted = manifest_df["label"].to_numpy(dtype=np.int64)[align.order_by_psam]
        outer_fold_sorted = (
            manifest_df["outer_fold"].to_numpy(dtype=np.int64)[align.order_by_psam]
            if "outer_fold" in manifest_df.columns
            else np.zeros(n_samples, dtype=np.int64)
        )

        # Sort gene blocks by starting pvar_idx for sequential PGEN disk reads
        gene_groups.sort(key=lambda item: item[1][0][0])
        n_workers = max(1, min(args.workers, len(gene_groups)))
        chunk_sz = max(1, math.ceil(len(gene_groups) / n_workers)) if gene_groups else 1
        slices = [gene_groups[i : i + chunk_sz] for i in range(0, len(gene_groups), chunk_sz)]

        payloads = [
            {
                "pgen_path": str(local_pgen),
                "sorted_psam_idx": align.sorted_psam_idx,
                "order_by_psam": align.order_by_psam,
                "label_sorted": label_sorted,
                "outer_fold_sorted": outer_fold_sorted,
                "n_outer": n_outer,
                "min_call_rate": float(args.min_call_rate),
                "gene_groups": sl,
            }
            for sl in slices
            if sl
        ]

        if len(payloads) <= 1:
            results = [_worker_accumulate_genes(p) for p in payloads]
        else:
            with ProcessPoolExecutor(max_workers=len(payloads)) as ex:
                results = list(ex.map(_worker_accumulate_genes, payloads))

        all_gene_recs: list[dict[str, Any]] = []
        s2_all_mats: list[sparse.csr_matrix] = []
        s2_ns_mats: list[sparse.csr_matrix] = []
        s3_blocks: dict[str, list[sparse.csr_matrix]] = {c: [] for c in STAGE3_COL_NAMES}

        col_offset = 0
        for res in results:
            ng = res["n_genes"]
            for r in res["gene_records"]:
                r["local_col"] = r["local_col"] + col_offset
                all_gene_recs.append(r)
            s2_all_mats.append(_pack_csr(res["s2_all"], (n_samples, ng), np.uint8))
            s2_ns_mats.append(_pack_csr(res["s2_ns"], (n_samples, ng), np.uint8))
            for cname in STAGE3_COL_NAMES:
                s3_blocks[cname].append(_pack_csr(res["s3_acc"][cname], (n_samples, ng), np.float32))
            col_offset += ng

        n_chr_genes = col_offset
        X_s2_all = sparse.hstack(s2_all_mats, format="csr") if s2_all_mats else sparse.csr_matrix((n_samples, 0), dtype=np.uint8)
        X_s2_ns = sparse.hstack(s2_ns_mats, format="csr") if s2_ns_mats else sparse.csr_matrix((n_samples, 0), dtype=np.uint8)
        sparse.save_npz(chr_cache_dir / f"{chrom}_s2_all.npz", X_s2_all)
        sparse.save_npz(chr_cache_dir / f"{chrom}_s2_ns.npz", X_s2_ns)
        for cname in STAGE3_COL_NAMES:
            mat3 = sparse.hstack(s3_blocks[cname], format="csr") if s3_blocks[cname] else sparse.csr_matrix((n_samples, 0), dtype=np.float32)
            sparse.save_npz(chr_cache_dir / f"{chrom}_{cname}.npz", mat3)

        pd.DataFrame(all_gene_recs).to_parquet(chr_cache_dir / f"{chrom}_genes.parquet", index=False)
        done_flag.write_text(f"{n_chr_genes}\n")
        print(f"[{chrom}] Accumulated {n_chr_genes} genes in {time.time() - t0:.1f}s", flush=True)
    finally:
        shutil.rmtree(chr_work, ignore_errors=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.export_coding_vat_only:
        export_coding_vat_parquet(args.project, args.vat_bq_table, args.vat_gcs_uri)
        return

    if not args.manifest:
        raise SystemExit("--manifest is required unless --export-coding-vat-only is set.")

    import pandas as pd

    manifest = pd.read_parquet(args.manifest, columns=["person_id", "label"])
    manifest["person_id"] = manifest["person_id"].astype(str)
    if args.splits:
        splits_df = pd.read_parquet(args.splits, columns=["person_id", "outer_fold"])
        splits_df["person_id"] = splits_df["person_id"].astype(str)
        manifest = manifest.merge(splits_df, on="person_id", how="inner")
        n_outer = int(manifest["outer_fold"].max()) + 1
    else:
        n_outer = 1

    out_root = Path(args.out_dir)
    chr_cache_dir = out_root / "chr_cache"
    s2_dir = out_root / "stage2"
    s3_dir = out_root / "stage3"
    work_dir = Path(args.work_dir)
    for d in (chr_cache_dir, s2_dir, s3_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    chr_uris = discover_chr_pgen_assets(args.pgen_gcs_prefix, args.project, args.chroms)
    for chrom, uris in chr_uris.items():
        _process_one_chrom_exome(chrom, uris, args, manifest, n_outer, work_dir, chr_cache_dir)

    manifest[["person_id", "label"]].to_parquet(s2_dir / "stage2_samples.parquet", index=False)
    manifest[["person_id", "label"]].to_parquet(s3_dir / "stage3_samples.parquet", index=False)

    per_chr_genes: list[Any] = []
    for chrom in chr_uris:
        gdf = pd.read_parquet(chr_cache_dir / f"{chrom}_genes.parquet")
        if not gdf.empty:
            gdf["chrom"] = chrom
            per_chr_genes.append(gdf)
    all_genes_df = pd.concat(per_chr_genes, ignore_index=True)

    # Deduplicate any multi-chrom gene names deterministically; merge Stage 2 fold candidates
    cand_records: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, int]] = set()
    for f in range(n_outer):
        for scope_name, z_col in (("all_coding", f"z_all_{f}"), ("nonsynonymous_plus_lof", f"z_ns_{f}")):
            top_f = all_genes_df.sort_values(z_col, ascending=False).head(args.max_stage2_genes_per_fold)
            for rank_i, (_, r) in enumerate(top_f.iterrows()):
                key = (str(r["chrom"]), int(r["local_col"]))
                selected_keys.add(key)
                cand_records.append(
                    {
                        "outer_fold": f,
                        "scope": scope_name,
                        "rank": rank_i,
                        "key": key,
                        "train_abs_z": float(r[z_col]),
                    }
                )

    s2_blocks_all: list[sparse.csr_matrix] = []
    s2_blocks_ns: list[sparse.csr_matrix] = []
    s2_gene_names: list[str] = []
    key_to_s2_col: dict[tuple[str, int], int] = {}

    for chrom in chr_uris:
        cols_k = sorted(lc for c, lc in selected_keys if c == chrom)
        if not cols_k:
            continue
        gdf_c = all_genes_df[all_genes_df["chrom"] == chrom].set_index("local_col")
        s2_blocks_all.append(sparse.load_npz(chr_cache_dir / f"{chrom}_s2_all.npz").tocsr()[:, cols_k])
        s2_blocks_ns.append(sparse.load_npz(chr_cache_dir / f"{chrom}_s2_ns.npz").tocsr()[:, cols_k])
        for lc in cols_k:
            key_to_s2_col[(chrom, lc)] = len(s2_gene_names)
            s2_gene_names.append(str(gdf_c.loc[lc, "gene"]))

    X_s2_all_merged = sparse.hstack(s2_blocks_all, format="csr").astype(np.uint8)
    X_s2_ns_merged = sparse.hstack(s2_blocks_ns, format="csr").astype(np.uint8)

    pd.DataFrame({"gene": s2_gene_names}).to_parquet(s2_dir / "stage2_genes.parquet", index=False)
    for scope, mat in (("all_coding", X_s2_all_merged), ("nonsynonymous_plus_lof", X_s2_ns_merged)):
        sparse.save_npz(s2_dir / f"stage2_{scope}_dosage_sum.npz", mat)
        bin_mat = (mat > 0).astype(np.uint8)
        bin_mat.eliminate_zeros()
        sparse.save_npz(s2_dir / f"stage2_{scope}_binary_carrier.npz", bin_mat)

    for rec in cand_records:
        rec["gene_col_idx"] = key_to_s2_col[rec.pop("key")]
    pd.DataFrame(cand_records).to_parquet(s2_dir / "stage2_fold_candidates.parquet", index=False)

    # Merge Stage 3 across all chromosomes & genes
    s3_gene_names = all_genes_df["gene"].astype(str).tolist()
    pd.DataFrame({"gene": s3_gene_names}).to_parquet(s3_dir / "stage3_genes.parquet", index=False)
    for cname in STAGE3_COL_NAMES:
        blocks3 = [
            sparse.load_npz(chr_cache_dir / f"{chrom}_{cname}.npz").tocsr()
            for chrom in chr_uris
            if (chr_cache_dir / f"{chrom}_{cname}.npz").exists()
        ]
        X_s3 = sparse.hstack(blocks3, format="csr").astype(np.float32)
        sparse.save_npz(s3_dir / f"{cname}.npz", X_s3)

    if args.gcs_prefix:
        store = ArtifactStore(out_root, gcs_prefix=args.gcs_prefix)
        for sub in (s2_dir, s3_dir):
            for p in sub.iterdir():
                if p.is_file():
                    store.upload_file(p, f"{sub.name}/{p.name}")

    print(
        f"Exported Stage 2 ({len(manifest)} x {len(s2_gene_names)} genes, uint8) & "
        f"Stage 3 ({len(manifest)} x {len(s3_gene_names)} genes, float32).",
        flush=True,
    )


if __name__ == "__main__":
    main()
