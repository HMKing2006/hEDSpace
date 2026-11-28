"""Phase 2 (Stage 1): Fast PLINK2 + pgenlib ACAF dosage extraction across autosomes."""

from __future__ import annotations

import argparse
import os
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

from hedspace.cache import ArtifactStore
from hedspace.constants import DEFAULT_GCP_PROJECT
from hedspace.pgen_io import (
    DEFAULT_AUTOSOMES,
    build_psam_alignment,
    discover_chr_pgen_assets,
    gsutil_cp,
    ols_tstat_to_trend_abs_z,
    write_plink2_sample_and_pheno_files,
)

DEFAULT_ACAF_PGEN_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/acaf_threshold/pgen"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--manifest", required=True, help="Path to manifest_natural_prevalence.parquet")
    parser.add_argument("--splits", default=None, help="Path to cv_splits_v1.parquet for fold-internal screening")
    parser.add_argument("--pgen-gcs-prefix", default=DEFAULT_ACAF_PGEN_PREFIX)
    parser.add_argument("--chroms", nargs="+", default=list(DEFAULT_AUTOSOMES))
    parser.add_argument("--work-dir", default="/tmp/pgen_s1")
    parser.add_argument("--out-dir", default="data/stage1_acaf")
    parser.add_argument("--gcs-prefix", default=None, help="Optional gs://.../stage1_acaf upload destination")
    parser.add_argument("--ld-r2", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--bp-window-size", type=int, default=500_000)
    parser.add_argument("--pre-prune-per-chr-fold", type=int, default=3000)
    parser.add_argument("--max-variants-per-fold", type=int, default=2000)
    parser.add_argument("--ld-sample-size", type=int, default=5000)
    parser.add_argument("--min-call-rate", type=float, default=0.98)
    parser.add_argument("--min-hwe-p", type=float, default=1e-6)
    parser.add_argument("--min-maf", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 8))
    parser.add_argument("--plink2-bin", default="plink2")
    return parser.parse_args(argv)


def _check_pvar_unique_ids(pvar_path: Path) -> bool:
    """Fast scan of ``.pvar`` ID column to decide whether ``--set-all-var-ids`` is required."""
    seen: set[str] = set()
    id_col = 2
    with open(pvar_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw or raw.startswith("##"):
                continue
            if raw.startswith("#CHROM"):
                cols = raw.lstrip("#").strip().split("\t")
                if "ID" in cols:
                    id_col = cols.index("ID")
                continue
            parts = raw.split("\t", id_col + 2)
            vid = parts[id_col].strip()
            if vid == "." or vid in seen:
                return False
            seen.add(vid)
    return True


def _pvar_id_to_index_and_raw(pvar_path: Path, use_canonical_id: bool) -> tuple[dict[str, tuple[int, str, str, int, str, str]], bool]:
    """Map PLINK2 ID used in commands -> ``(pvar_idx, raw_id, chrom, pos, ref, alt)``."""
    out: dict[str, tuple[int, str, str, int, str, str]] = {}
    col_map: dict[str, int] | None = None
    idx = 0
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
                chrom, raw_id, _, pos_s, alt, ref = parts[:6]
            else:
                chrom = parts[col_map["CHROM"]]
                pos_s = parts[col_map["POS"]]
                raw_id = parts[col_map["ID"]]
                ref = parts[col_map["REF"]]
                alt = parts[col_map["ALT"]]
            pos = int(pos_s)
            chrom_norm = chrom if chrom.startswith("chr") else f"chr{chrom}"
            if use_canonical_id:
                key_id = f"{chrom_norm}:{pos}:{ref[:500]}:{alt[:500]}"
                key_id_bare = f"{chrom_norm[3:]}:{pos}:{ref[:500]}:{alt[:500]}"
            else:
                key_id = raw_id
                key_id_bare = raw_id
            rec = (idx, raw_id, chrom_norm, pos, ref, alt)
            out[key_id] = rec
            if key_id_bare != key_id:
                out[key_id_bare] = rec
            if f"{chrom}:{pos}:{ref[:500]}:{alt[:500]}" not in out and use_canonical_id:
                out[f"{chrom}:{pos}:{ref[:500]}:{alt[:500]}"] = rec
            idx += 1
    return out, (col_map is None)


def _read_top_glm_hits(
    glm_path: Path,
    top_k: int,
) -> list[tuple[str, float, float]]:
    """Return top ``top_k`` ``(variant_id, abs_z, a1_freq)`` sorted descending by ``abs_z``."""
    import pandas as pd

    df = pd.read_csv(
        glm_path,
        sep="\t",
        usecols=lambda c: c in {"ID", "A1_FREQ", "OBS_CT", "T_STAT", "ERRCODE"},
        low_memory=False,
    )
    if "ERRCODE" in df.columns:
        df = df[df["ERRCODE"].isna() | (df["ERRCODE"].astype(str) == ".")]
    df["T_STAT"] = pd.to_numeric(df["T_STAT"], errors="coerce")
    df["OBS_CT"] = pd.to_numeric(df["OBS_CT"], errors="coerce")
    df["A1_FREQ"] = pd.to_numeric(df["A1_FREQ"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["ID", "T_STAT", "OBS_CT"])
    if df.empty:
        return []
    df["abs_z"] = ols_tstat_to_trend_abs_z(df["T_STAT"].to_numpy(), df["OBS_CT"].to_numpy())
    df = df.sort_values("abs_z", ascending=False).head(top_k)
    return [
        (str(vid), float(z), float(af))
        for vid, z, af in zip(df["ID"], df["abs_z"], df["A1_FREQ"])
    ]


def _extract_pgen_uint8_csr(
    pgen_path: Path,
    sorted_psam_idx: np.ndarray,
    order_by_psam: np.ndarray,
    n_manifest: int,
    pvar_indices: list[int],
) -> sparse.csr_matrix:
    """Read ALT dosages (uint8, missing->0) from ``pgen_path`` in manifest row order."""
    import pgenlib

    n_vars = len(pvar_indices)
    if n_vars == 0:
        return sparse.csr_matrix((n_manifest, 0), dtype=np.uint8)

    with pgenlib.PgenReader(str(pgen_path).encode("utf-8"), sample_subset=sorted_psam_idx) as reader:
        buf_dtype = np.int8
        try:
            test_buf = np.empty(len(sorted_psam_idx), dtype=np.int8)
            reader.read(0, test_buf, allele_idx=1)
        except TypeError:
            buf_dtype = np.int32

        buf = np.empty(len(sorted_psam_idx), dtype=buf_dtype)
        row_chunks: list[np.ndarray] = []
        col_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []

        for col_j, v_idx in enumerate(pvar_indices):
            reader.read(int(v_idx), buf, allele_idx=1)
            nz = np.flatnonzero(buf > 0)
            if nz.size > 0:
                row_chunks.append(order_by_psam[nz].astype(np.int32))
                col_chunks.append(np.full(nz.size, col_j, dtype=np.int32))
                val_chunks.append(buf[nz].astype(np.uint8))

    if row_chunks:
        return sparse.csr_matrix(
            (np.concatenate(val_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
            shape=(n_manifest, n_vars),
            dtype=np.uint8,
        )
    return sparse.csr_matrix((n_manifest, n_vars), dtype=np.uint8)


def _process_one_chrom(
    chrom: str,
    uris: tuple[str, str, str],
    args: argparse.Namespace,
    manifest_df: Any,
    n_outer: int,
    work_dir: Path,
    chr_cache_dir: Path,
    sample_files: dict[str, Path],
) -> None:
    import pandas as pd

    r2_tags = [f"{r2:g}".replace(".", "p") for r2 in args.ld_r2]
    all_cached = all(
        (chr_cache_dir / f"{chrom}_r2_{tag}.npz").exists()
        and (chr_cache_dir / f"{chrom}_r2_{tag}.parquet").exists()
        for tag in r2_tags
    )
    if all_cached:
        print(f"[{chrom}] Using existing chromosome cache in {chr_cache_dir}", flush=True)
        return

    t0 = time.time()
    pgen_uri, pvar_uri, psam_uri = uris
    chr_work = work_dir / chrom
    chr_work.mkdir(parents=True, exist_ok=True)

    local_pgen = chr_work / Path(pgen_uri).name
    local_pvar = chr_work / Path(pvar_uri).name
    local_psam = chr_work / Path(psam_uri).name

    try:
        print(f"[{chrom}] Downloading {pgen_uri} ...", flush=True)
        gsutil_cp(pgen_uri, local_pgen, project=args.project)
        gsutil_cp(pvar_uri, local_pvar, project=args.project)
        gsutil_cp(psam_uri, local_psam, project=args.project)

        align = build_psam_alignment(local_psam, manifest_df["person_id"].astype(str).tolist())
        if "keep_manifest" not in sample_files or align.has_fid != sample_files.get("has_fid"):
            km, kld, kcase, fpheno = write_plink2_sample_and_pheno_files(
                align, manifest_df, work_dir, ld_sample_size=args.ld_sample_size
            )
            sample_files.update(
                {
                    "keep_manifest": km,
                    "keep_ctrl_ld": kld,
                    "keep_cases": kcase,
                    "fold_pheno": fpheno,
                    "has_fid": align.has_fid,
                }
            )

        ids_ok = _check_pvar_unique_ids(local_pvar)
        id_args = [] if ids_ok else ["--set-all-var-ids", "@:#:$r:$a", "--new-id-max-allele-len", "500", "truncate"]
        id_map, _ = _pvar_id_to_index_and_raw(local_pvar, use_canonical_id=not ids_ok)

        pfile_args = ["--pgen", str(local_pgen), "--pvar", str(local_pvar), "--psam", str(local_psam)]
        gwas_prefix = chr_work / f"{chrom}_gwas"
        max_geno = max(1e-6, 1.0 - float(args.min_call_rate))

        subprocess.run(
            [
                args.plink2_bin,
                *pfile_args,
                *id_args,
                "--keep",
                str(sample_files["keep_manifest"]),
                "--var-filter",
                "--max-alleles",
                "2",
                "--maf",
                str(args.min_maf),
                "--geno",
                str(max_geno),
                "--hwe",
                str(args.min_hwe_p),
                "--pheno",
                str(sample_files["fold_pheno"]),
                "--glm",
                "allow-no-covars",
                "omit-ref",
                "hide-covar",
                "cols=+a1freq",
                "--threads",
                str(args.threads),
                "--out",
                str(gwas_prefix),
            ],
            check=True,
        )

        fold_hits: dict[int, list[tuple[str, float, float]]] = {}
        pre_ids: set[str] = set()
        for f in range(n_outer):
            glm_file = chr_work / f"{chrom}_gwas.F{f}.glm.linear"
            hits = _read_top_glm_hits(glm_file, top_k=args.pre_prune_per_chr_fold)
            fold_hits[f] = hits
            for vid, _, _ in hits:
                pre_ids.add(vid)

        if not pre_ids:
            for tag in r2_tags:
                sparse.save_npz(
                    chr_cache_dir / f"{chrom}_r2_{tag}.npz",
                    sparse.csr_matrix((len(manifest_df), 0), dtype=np.uint8),
                )
                pd.DataFrame(
                    columns=["contig", "position", "ref", "alt", "rsid", "ctrl_af", "fold", "abs_z"]
                ).to_parquet(chr_cache_dir / f"{chrom}_r2_{tag}.parquet", index=False)
            return

        pre_id_file = chr_work / f"{chrom}_pre.id"
        pre_id_file.write_text("\n".join(sorted(pre_ids)) + "\n")

        # Differential case call-rate check
        case_miss_prefix = chr_work / f"{chrom}_case_miss"
        subprocess.run(
            [
                args.plink2_bin,
                *pfile_args,
                *id_args,
                "--keep",
                str(sample_files["keep_cases"]),
                "--extract",
                str(pre_id_file),
                "--missing",
                "variant-only",
                "--threads",
                str(args.threads),
                "--out",
                str(case_miss_prefix),
            ],
            check=True,
        )
        vmiss_df = pd.read_csv(f"{case_miss_prefix}.vmiss", sep=r"\s+")
        passed_case_ids = set(
            vmiss_df.loc[(1.0 - vmiss_df["F_MISS"].astype(float)) >= float(args.min_call_rate), "ID"].astype(str)
        )
        if not passed_case_ids:
            for tag in r2_tags:
                sparse.save_npz(
                    chr_cache_dir / f"{chrom}_r2_{tag}.npz",
                    sparse.csr_matrix((len(manifest_df), 0), dtype=np.uint8),
                )
                pd.DataFrame(
                    columns=["vid", "outer_fold", "abs_z", "contig", "position", "ref", "alt", "rsid", "ctrl_af", "local_col"]
                ).to_parquet(chr_cache_dir / f"{chrom}_r2_{tag}.parquet", index=False)
            return
        pass_id_file = chr_work / f"{chrom}_pre_pass.id"
        pass_id_file.write_text("\n".join(sorted(passed_case_ids)) + "\n")

        bp_kb = max(1, int(args.bp_window_size) // 1000)
        for r2, tag in zip(args.ld_r2, r2_tags):
            ld_prefix = chr_work / f"{chrom}_ld_{tag}"
            subprocess.run(
                [
                    args.plink2_bin,
                    *pfile_args,
                    *id_args,
                    "--keep",
                    str(sample_files["keep_ctrl_ld"]),
                    "--extract",
                    str(pass_id_file),
                    "--indep-pairwise",
                    f"{bp_kb}kb",
                    "1",
                    str(r2),
                    "--threads",
                    str(args.threads),
                    "--out",
                    str(ld_prefix),
                ],
                check=True,
            )
            prune_in = {
                line.strip()
                for line in (chr_work / f"{chrom}_ld_{tag}.prune.in").read_text().splitlines()
                if line.strip()
            }

            union_vids: list[str] = []
            seen_u: set[str] = set()
            cand_meta: list[dict[str, Any]] = []
            af_lookup: dict[str, float] = {}

            for f in range(n_outer):
                kept_f = [(vid, z, af) for vid, z, af in fold_hits[f] if vid in passed_case_ids and vid in prune_in]
                kept_f = kept_f[: args.max_variants_per_fold]
                for vid, z, af in kept_f:
                    if vid not in seen_u and vid in id_map:
                        seen_u.add(vid)
                        union_vids.append(vid)
                        af_lookup[vid] = af
                    if vid in id_map:
                        _, raw_id, cnorm, pos, ref, alt = id_map[vid]
                        cand_meta.append(
                            {
                                "vid": vid,
                                "outer_fold": f,
                                "abs_z": z,
                                "contig": cnorm,
                                "position": pos,
                                "ref": ref,
                                "alt": alt,
                                "rsid": raw_id,
                                "ctrl_af": af_lookup.get(vid, af),
                            }
                        )

            pvar_indices = [id_map[vid][0] for vid in union_vids]
            X_chr = _extract_pgen_uint8_csr(
                local_pgen,
                align.sorted_psam_idx,
                align.order_by_psam,
                len(manifest_df),
                pvar_indices,
            )
            sparse.save_npz(chr_cache_dir / f"{chrom}_r2_{tag}.npz", X_chr)
            vid_to_local_col = {vid: j for j, vid in enumerate(union_vids)}
            meta_df = pd.DataFrame(cand_meta)
            if not meta_df.empty:
                meta_df["local_col"] = [vid_to_local_col[v] for v in meta_df["vid"]]
            meta_df.to_parquet(chr_cache_dir / f"{chrom}_r2_{tag}.parquet", index=False)
            print(
                f"[{chrom} r2={r2}] Cached {X_chr.shape[1]} union variants in {time.time() - t0:.1f}s",
                flush=True,
            )
    finally:
        shutil.rmtree(chr_work, ignore_errors=True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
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

    out_dir = Path(args.out_dir)
    chr_cache_dir = out_dir / "chr_cache"
    work_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chr_cache_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    chr_uris = discover_chr_pgen_assets(args.pgen_gcs_prefix, args.project, args.chroms)
    sample_files: dict[str, Any] = {}
    for chrom, uris in chr_uris.items():
        _process_one_chrom(chrom, uris, args, manifest, n_outer, work_dir, chr_cache_dir, sample_files)

    samples_path = out_dir / "acaf_samples.parquet"
    manifest[["person_id", "label"]].to_parquet(samples_path, index=False)
    store = ArtifactStore(out_dir, gcs_prefix=args.gcs_prefix) if args.gcs_prefix else None
    if store:
        store.upload_file(samples_path, "acaf_samples.parquet")

    for r2 in args.ld_r2:
        tag = f"{r2:g}".replace(".", "p")
        per_chr_meta = []
        for chrom in chr_uris:
            p = chr_cache_dir / f"{chrom}_r2_{tag}.parquet"
            df = pd.read_parquet(p)
            if not df.empty:
                df["chrom"] = chrom
                per_chr_meta.append(df)
        if not per_chr_meta:
            raise RuntimeError(f"No Stage 1 variants survived QC across {list(chr_uris.keys())} for r2={r2}")
        all_meta = pd.concat(per_chr_meta, ignore_index=True)

        # Exact genome-wide top max_variants_per_fold per outer fold
        top_by_fold: dict[int, Any] = {}
        keep_pairs: set[tuple[str, int]] = set()
        for f in range(n_outer):
            fdf = all_meta[all_meta["outer_fold"] == f].sort_values("abs_z", ascending=False).head(args.max_variants_per_fold)
            top_by_fold[f] = fdf
            for c, lc in zip(fdf["chrom"], fdf["local_col"]):
                keep_pairs.add((str(c), int(lc)))

        # Build merged sparse CSR matrix & contiguous variant table
        csr_blocks: list[sparse.csr_matrix] = []
        var_records: list[dict[str, Any]] = []
        pair_to_global: dict[tuple[str, int], int] = {}
        global_col = 0

        for chrom in chr_uris:
            cols_kept = sorted(lc for c, lc in keep_pairs if c == chrom)
            if not cols_kept:
                continue
            X_c = sparse.load_npz(chr_cache_dir / f"{chrom}_r2_{tag}.npz").tocsr()
            csr_blocks.append(X_c[:, cols_kept])
            cdf = all_meta[all_meta["chrom"] == chrom].drop_duplicates(subset=["local_col"]).set_index("local_col")
            for lc in cols_kept:
                row_info = cdf.loc[lc]
                pair_to_global[(chrom, lc)] = global_col
                var_records.append(
                    {
                        "var_idx": global_col,
                        "contig": str(row_info["contig"]),
                        "position": int(row_info["position"]),
                        "ref": str(row_info["ref"]),
                        "alt": str(row_info["alt"]),
                        "rsid": str(row_info["rsid"]),
                        "ctrl_af": float(row_info["ctrl_af"]),
                    }
                )
                global_col += 1

        X_merged = sparse.hstack(csr_blocks, format="csr").astype(np.uint8)
        cand_records: list[dict[str, Any]] = []
        for f, fdf in top_by_fold.items():
            for rank_i, (_, r) in enumerate(fdf.iterrows()):
                cand_records.append(
                    {
                        "outer_fold": f,
                        "rank": rank_i,
                        "var_col_idx": pair_to_global[(str(r["chrom"]), int(r["local_col"]))],
                        "train_abs_z": float(r["abs_z"]),
                    }
                )

        npz_path = out_dir / f"acaf_dosages_r2_{tag}.npz"
        var_path = out_dir / f"acaf_variants_r2_{tag}.parquet"
        cand_path = out_dir / f"acaf_fold_candidates_r2_{tag}.parquet"
        sparse.save_npz(npz_path, X_merged)
        pd.DataFrame(var_records).to_parquet(var_path, index=False)
        pd.DataFrame(cand_records).to_parquet(cand_path, index=False)
        print(f"Merged Stage 1 ld_r2={r2}: shape={X_merged.shape} -> {npz_path}", flush=True)

        if store:
            store.upload_file(npz_path, npz_path.name)
            store.upload_file(var_path, var_path.name)
            store.upload_file(cand_path, cand_path.name)


if __name__ == "__main__":
    main()
