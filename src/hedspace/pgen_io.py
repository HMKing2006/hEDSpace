"""Shared PLINK 2 (.pgen/.pvar/.psam) discovery, alignment, and screening utilities."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_AUTOSOMES: tuple[str, ...] = tuple(f"chr{i}" for i in range(1, 23))


@dataclass(frozen=True)
class PsamAlignment:
    """Mapping between PLINK2 sorted sample-subset reads and manifest row order."""

    psam_ids: list[str]
    psam_fids: list[str] | None
    has_fid: bool
    sorted_psam_idx: np.ndarray
    order_by_psam: np.ndarray


def normalize_contig(contig: str) -> str:
    """Normalize chromosome name to UCSC ``chr*`` form."""
    c = str(contig).strip()
    return c if c.startswith("chr") else f"chr{c}"


def discover_chr_pgen_assets(
    pgen_gcs_prefix: str,
    project: str,
    chroms: list[str] | tuple[str, ...] = DEFAULT_AUTOSOMES,
) -> dict[str, tuple[str, str, str]]:
    """List GCS ``pgen/`` directory and map each chromosome to ``(pgen, pvar, psam)`` URIs."""
    prefix = pgen_gcs_prefix.rstrip("/")
    res = subprocess.run(
        ["gsutil", "-u", project, "ls", f"{prefix}/*"],
        capture_output=True,
        text=True,
        check=True,
    )
    uris = [u.strip() for u in res.stdout.splitlines() if u.strip() and not u.strip().endswith(":")]
    shared_psams = [u for u in uris if u.endswith(".psam")]

    out: dict[str, tuple[str, str, str]] = {}
    for chrom in chroms:
        cnorm = normalize_contig(chrom)
        cnum = cnorm[3:]
        pat = re.compile(rf"(^|[._/])(?:chr)?{re.escape(cnum)}\.pgen$", re.IGNORECASE)
        matches = [u for u in uris if pat.search(u)]
        if not matches:
            raise FileNotFoundError(f"No .pgen file found for {cnorm} under {prefix}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous .pgen matches for {cnorm}: {matches}")
        pgen_uri = matches[0]
        stem = pgen_uri[: -len(".pgen")]
        pvar_uri = f"{stem}.pvar" if f"{stem}.pvar" in uris else f"{stem}.bim"
        if f"{stem}.pvar" not in uris and f"{stem}.bim" not in uris:
            raise FileNotFoundError(f"Missing .pvar/.bim matching {pgen_uri}")
        if f"{stem}.psam" in uris:
            psam_uri = f"{stem}.psam"
        elif f"{stem}.fam" in uris:
            psam_uri = f"{stem}.fam"
        elif len(shared_psams) == 1:
            psam_uri = shared_psams[0]
        else:
            raise FileNotFoundError(f"Missing .psam matching {pgen_uri} (found {len(shared_psams)} psams)")
        out[cnorm] = (pgen_uri, pvar_uri, psam_uri)
    return out


def read_psam_ids(psam_path: str | Path) -> tuple[list[str], list[str] | None, bool]:
    """Parse PLINK2 ``.psam`` or PLINK1 ``.fam`` into ``(iids, fids_or_none, has_fid)``."""
    iids: list[str] = []
    fids: list[str] = []
    has_fid = False
    iid_col = 0
    fid_col: int | None = None

    with open(psam_path, "r", encoding="utf-8") as fh:
        header_parsed = False
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("##"):
                continue
            parts = line.split()
            if not header_parsed and line.startswith("#"):
                cols = [c.lstrip("#") for c in parts]
                if "IID" in cols:
                    iid_col = cols.index("IID")
                elif len(cols) >= 2 and "FID" in cols:
                    iid_col = 1
                if "FID" in cols:
                    fid_col = cols.index("FID")
                    has_fid = True
                header_parsed = True
                continue
            if not header_parsed:
                # Headerless .psam/.fam fallback
                header_parsed = True
                if len(parts) >= 2:
                    has_fid = True
                    fid_col = 0
                    iid_col = 1
            iids.append(parts[iid_col])
            if has_fid and fid_col is not None:
                fids.append(parts[fid_col])

    return iids, (fids if has_fid else None), has_fid


def build_psam_alignment(psam_path: str | Path, manifest_person_ids: list[str] | np.ndarray) -> PsamAlignment:
    """Build sorted ``.psam`` indices for ``PgenReader`` and inverse map back to ``manifest``."""
    psam_ids, psam_fids, has_fid = read_psam_ids(psam_path)
    psam_index = {sid: idx for idx, sid in enumerate(psam_ids)}

    manifest_psam_idx = np.empty(len(manifest_person_ids), dtype=np.uint32)
    missing: list[str] = []
    for i, pid in enumerate(manifest_person_ids):
        key = str(pid)
        idx = psam_index.get(key)
        if idx is None:
            missing.append(key)
        else:
            manifest_psam_idx[i] = idx
    if missing:
        raise KeyError(
            f"{len(missing)} manifest participant(s) missing from {psam_path} (first: {missing[0]!r})"
        )

    order_by_psam = np.argsort(manifest_psam_idx, kind="mergesort")
    sorted_psam_idx = np.ascontiguousarray(manifest_psam_idx[order_by_psam], dtype=np.uint32)
    return PsamAlignment(
        psam_ids=psam_ids,
        psam_fids=psam_fids,
        has_fid=has_fid,
        sorted_psam_idx=sorted_psam_idx,
        order_by_psam=order_by_psam,
    )


def format_sample_id_lines(align: PsamAlignment, manifest_indices: np.ndarray) -> list[str]:
    """Format sample IDs in exact ``#IID`` or ``#FID\\tIID`` schema expected by ``plink2``."""
    if align.has_fid and align.psam_fids is not None:
        psam_map = {sid: fid for fid, sid in zip(align.psam_fids, align.psam_ids)}
        raise ValueError("Call build_id_df helper when FID mapping is needed.")
    return []


def write_plink2_sample_and_pheno_files(
    align: PsamAlignment,
    manifest_df: Any,
    work_dir: Path,
    ld_sample_size: int = 5000,
    seed: int = 20261128,
) -> tuple[Path, Path, Path, Path]:
    """Write ``keep_manifest``, ``keep_ctrl_ld``, ``keep_cases``, and OLS ``fold_pheno`` files."""
    work_dir.mkdir(parents=True, exist_ok=True)
    pids = manifest_df["person_id"].astype(str).tolist()
    labels = manifest_df["label"].to_numpy(dtype=np.int64)
    has_folds = "outer_fold" in manifest_df.columns
    folds = manifest_df["outer_fold"].to_numpy(dtype=np.int64) if has_folds else np.zeros(len(pids), dtype=np.int64)
    n_outer = int(folds.max()) + 1 if has_folds else 1

    fid_lookup: dict[str, str] = {}
    if align.has_fid and align.psam_fids is not None:
        fid_lookup = {sid: fid for fid, sid in zip(align.psam_fids, align.psam_ids)}

    def _id_header() -> str:
        return "#FID\tIID" if align.has_fid else "#IID"

    def _id_prefix(pid: str) -> str:
        return f"{fid_lookup[pid]}\t{pid}" if align.has_fid else pid

    keep_manifest = work_dir / "keep_manifest.txt"
    keep_cases = work_dir / "keep_cases.txt"
    keep_ctrl_ld = work_dir / "keep_ctrl_ld.txt"
    fold_pheno = work_dir / "fold_pheno.txt"

    ctrl_ids = sorted([pid for pid, y in zip(pids, labels) if y == 0])
    rng = np.random.default_rng(seed)
    if len(ctrl_ids) > ld_sample_size:
        ld_ctrls = rng.choice(ctrl_ids, size=ld_sample_size, replace=False).tolist()
    else:
        ld_ctrls = ctrl_ids

    with open(keep_manifest, "w", encoding="utf-8") as fm, open(keep_cases, "w", encoding="utf-8") as fc:
        fm.write(_id_header() + "\n")
        fc.write(_id_header() + "\n")
        for pid, y in zip(pids, labels):
            line = _id_prefix(pid) + "\n"
            fm.write(line)
            if y == 1:
                fc.write(line)

    with open(keep_ctrl_ld, "w", encoding="utf-8") as fl:
        fl.write(_id_header() + "\n")
        for pid in ld_ctrls:
            fl.write(_id_prefix(pid) + "\n")

    fold_cols = [f"F{f}" for f in range(n_outer)]
    with open(fold_pheno, "w", encoding="utf-8") as fp:
        fp.write(_id_header() + "\t" + "\t".join(fold_cols) + "\n")
        for pid, y, f_test in zip(pids, labels, folds):
            vals = [
                ("NA" if (has_folds and f == f_test) else ("2.5" if y == 1 else "1.0"))
                for f in range(n_outer)
            ]
            fp.write(_id_prefix(pid) + "\t" + "\t".join(vals) + "\n")

    return keep_manifest, keep_ctrl_ld, keep_cases, fold_pheno


def parse_pvar_minimal(pvar_path: str | Path) -> tuple[list[dict[str, Any]], bool]:
    """Scan ``.pvar`` / ``.bim`` once and return ``(rows, ids_are_unique_non_missing)``."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    ids_unique_ok = True

    with open(pvar_path, "r", encoding="utf-8") as fh:
        col_map: dict[str, int] | None = None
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
                # .bim fallback: CHROM ID CM POS ALT REF
                chrom, vid, _, pos_s, alt, ref = parts[:6]
                flt = "PASS"
            else:
                chrom = parts[col_map["CHROM"]]
                pos_s = parts[col_map["POS"]]
                vid = parts[col_map["ID"]]
                ref = parts[col_map["REF"]]
                alt = parts[col_map["ALT"]]
                flt = parts[col_map["FILTER"]] if "FILTER" in col_map else "PASS"

            if vid == "." or vid in seen_ids:
                ids_unique_ok = False
            else:
                seen_ids.add(vid)

            rows.append(
                {
                    "var_idx_pvar": len(rows),
                    "contig": normalize_contig(chrom),
                    "position": int(pos_s),
                    "raw_id": vid,
                    "ref": ref,
                    "alt": alt,
                    "filter": flt,
                }
            )
    return rows, ids_unique_ok


def ols_tstat_to_trend_abs_z(t_stat: np.ndarray, obs_ct: np.ndarray) -> np.ndarray:
    """Convert two-group OLS ``|t|`` statistic back to exact Cochran-Armitage ``|z|``."""
    t_abs = np.abs(np.asarray(t_stat, dtype=np.float64))
    n = np.asarray(obs_ct, dtype=np.float64)
    denom = np.sqrt(np.maximum(t_abs * t_abs + np.maximum(n - 2.0, 1.0), 1e-12))
    r_abs = t_abs / denom
    return np.sqrt(np.maximum(n, 0.0)) * r_abs


def dense_vector_fold_abs_z(
    vec_sorted: np.ndarray,
    label_sorted: np.ndarray,
    outer_fold_sorted: np.ndarray,
    n_outer: int,
    fold_train_n: np.ndarray,
    fold_train_y_mean: np.ndarray,
    fold_train_ss_y: np.ndarray,
) -> np.ndarray:
    """Compute training-only Cochran-Armitage ``|z|`` across outer folds for 1 gene vector."""
    x = vec_sorted.astype(np.float64, copy=False)
    nz = np.flatnonzero(x)
    out = np.zeros(n_outer, dtype=np.float64)
    if nz.size == 0 or float(x[nz].sum()) == 0.0:
        return out

    x_nz = x[nz]
    f_nz = outer_fold_sorted[nz]
    y_nz = label_sorted[nz]

    tot_x = float(x_nz.sum())
    tot_x2 = float(np.dot(x_nz, x_nz))
    tot_xy = float(np.dot(x_nz, y_nz))

    test_x = np.bincount(f_nz, weights=x_nz, minlength=n_outer)
    test_x2 = np.bincount(f_nz, weights=x_nz * x_nz, minlength=n_outer)
    test_xy = np.bincount(f_nz, weights=x_nz * y_nz, minlength=n_outer)

    sum_x = tot_x - test_x
    sum_x2 = tot_x2 - test_x2
    sum_xy = tot_xy - test_xy

    ss_x = np.maximum(sum_x2 - (sum_x * sum_x) / fold_train_n, 0.0)
    cov_num = sum_xy - fold_train_y_mean * sum_x
    denom = np.sqrt(ss_x * fold_train_ss_y)
    valid = denom > 1e-12
    out[valid] = np.abs(np.sqrt(fold_train_n[valid]) * (cov_num[valid] / denom[valid]))
    return out


def gsutil_cp(src: str | Path, dst: str | Path, project: str | None = None) -> None:
    """Copy GCS file(s) locally using optional requester-pays billing project."""
    cmd = ["gsutil"]
    if project:
        cmd.extend(["-u", project])
    cmd.extend(["cp", str(src), str(dst)])
    subprocess.run(cmd, check=True)
