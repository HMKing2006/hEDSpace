"""Parascopy dark-genome Cloud Batch worker: paralog-aware agCN & psCN estimation on AoU CRAMs.

Pure-Python + NumPy helper functions at top (CTD_IMMUNE_PANEL, route_ancestry_model,
write_modify_ref_bed, parse_parascopy_res_samples) are importable locally with zero cloud deps.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# Curated 18-locus CTD, hypermobility, vascular, and immune segmental-duplication panel (~$4-$8 Tier 2)
CTD_IMMUNE_PANEL: tuple[str, ...] = (
    "TPSB2",      # TPSAB1 / TPSB2 alpha/beta-tryptase locus (HaT)
    "C4A",        # RCCX module C4A / C4B
    "RCCX_TNXB",  # Custom AoU-fitted CYP21A2 / TNXB / TNXA locus
    "ABCC6",      # Pseudoxanthoma elasticum / elastic-fiber calcification
    "ADAMTS7",    # Extracellular matrix metalloprotease
    "PIEZO2",     # Distal arthrogryposis / mechanosensitive proprioception channel
    "VWF",        # Von Willebrand factor (bleeding / bruising overlap)
    "NEB",        # Nebulin triplicated domain (nemaline myopathy / hypotonia)
    "ACTR3B",     # Actin-related protein (top Study B hit neighborhood)
    "FKBP6",      # Williams-Beuren / FK506-binding CTD locus
    "GTF2I",      # Williams-Beuren connective-tissue / elastin-adjacent LCR
    "NCF1",       # Williams-Beuren / chronic granulomatous LCR
    "CFH",        # Complement factor H / CFHR locus
    "CFHR4",      # Complement factor H-related repeat cluster
    "FCGR2A",     # Fc-gamma receptor 2A/2C LCR
    "FCGR3A",     # Fc-gamma receptor 3A/3B LCR
    "NOTCH2",     # NOTCH2 / NOTCH2NL paralog block
    "ROCK1",      # Rho-associated coiled-coil kinase 1 cytoskeletal locus
)

CONTINENTAL_POPS: tuple[str, ...] = ("EUR", "AFR", "AMR", "EAS", "SAS")


def route_ancestry_model(ancestry: str, available_pops: tuple[str, ...] = CONTINENTAL_POPS) -> str:
    """Map an AoU ancestry label to the matching 1KGP Parascopy continental model directory."""
    cand = str(ancestry or "").strip().upper()
    if cand in available_pops:
        return cand
    return "EUR"


def write_modify_ref_bed(
    out_path: Path,
    sample_name: str,
    sex_binary: int,
    alt_contigs: list[str] | None = None,
) -> Path:
    """Write a Parascopy --modify-ref BED adjusting chrX/chrY by sex and setting *_alt contigs to CN=0."""
    lines = ["#CHROM\tSTART\tEND\tSAMPLES\tCN\n"]
    if int(sex_binary) == 1:
        # XX female baseline: 2 copies chrX (default), 0 copies chrY
        lines.append(f"chrY\t0\tinf\t{sample_name}\t0\n")
    else:
        # XY male baseline: 1 copy chrX, 1 copy chrY
        lines.append(f"chrX\t0\tinf\t{sample_name}\t1\n")
        lines.append(f"chrY\t0\tinf\t{sample_name}\t1\n")
    for contig in alt_contigs or []:
        c = str(contig).strip()
        if c:
            lines.append(f"{c}\t0\tinf\t*\t0\n")
    out_path.write_text("".join(lines))
    return out_path


def _open_maybe_gzip(path: Path):
    with path.open("rb") as bf:
        magic = bf.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt")
    return path.open("rt")


def _parse_clean_int(tok: str) -> int | None:
    s = tok.strip()
    if not s or s in ("*", "?", ".") or s[0] in ("<", ">"):
        return None
    try:
        val = int(s)
    except ValueError:
        return None
    return val if val >= 0 else None


def _parse_float(tok: str) -> float | None:
    s = tok.strip()
    if not s or s in ("*", "?", "."):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def parse_parascopy_res_samples(bed_path: Path, min_qual: float = 20.0) -> dict[str, dict[str, Any]]:
    """Parse 13-column Parascopy res.samples.bed(.gz) into {locus: {agcn, pscn_main, pscn_paralog, qual_pass}}.

    When a locus contains multiple genomic sub-blocks, selects the block with the strongest QC
    passing status (psCN+agCN valid > agCN valid) and breaks ties by longest genomic span.
    """
    best_by_locus: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}

    with _open_maybe_gzip(bed_path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 11:
                continue
            _chrom, start_s, end_s, locus, _sample = parts[:5]
            ag_flt, ag_val_s, ag_qual_s = parts[5], parts[6], parts[7]
            ps_flt, ps_val_s, ps_qual_s = parts[8], parts[9], parts[10]
            hom_s = parts[12] if len(parts) > 12 else "*"

            try:
                span = max(1, int(end_s) - int(start_s))
            except ValueError:
                span = 1

            agcn = float("nan")
            ag_q = _parse_float(ag_qual_s)
            ag_int = _parse_clean_int(ag_val_s)
            if ag_flt.strip() == "PASS" and ag_int is not None and ag_q is not None and ag_q >= min_qual:
                agcn = float(ag_int)

            pscn_main = float("nan")
            pscn_paralog = float("nan")
            if ps_flt.strip() == "PASS":
                ps_vals = [v.strip() for v in ps_val_s.split(",") if v.strip()]
                ps_quals = [q.strip() for q in ps_qual_s.split(",") if q.strip()]

                def qual_at(idx: int) -> float | None:
                    if idx < len(ps_quals):
                        return _parse_float(ps_quals[idx])
                    if len(ps_quals) == 1:
                        return _parse_float(ps_quals[0])
                    return None

                if ps_vals:
                    m_int = _parse_clean_int(ps_vals[0])
                    m_q = qual_at(0)
                    if m_int is not None and m_q is not None and m_q >= min_qual:
                        pscn_main = float(m_int)
                        if len(ps_vals) == 1 and hom_s.strip() == "*":
                            pscn_paralog = 0.0
                        elif len(ps_vals) >= 2:
                            para_sum = 0
                            para_ok = True
                            for idx in range(1, len(ps_vals)):
                                p_int = _parse_clean_int(ps_vals[idx])
                                p_q = qual_at(idx)
                                if p_int is None or p_q is None or p_q < min_qual:
                                    para_ok = False
                                    break
                                para_sum += p_int
                            if para_ok:
                                pscn_paralog = float(para_sum)

            qual_pass = (1 if np.isfinite(agcn) else 0) | (2 if np.isfinite(pscn_main) else 0)
            score_key = ((2 if (qual_pass & 2) else 0) + (1 if (qual_pass & 1) else 0), span)
            prev = best_by_locus.get(locus)
            if prev is None or score_key > prev[0]:
                best_by_locus[locus] = (
                    score_key,
                    {
                        "agcn": agcn,
                        "pscn_main": pscn_main,
                        "pscn_paralog": pscn_paralog,
                        "qual_pass": qual_pass,
                    },
                )

    return {loc: rec for loc, (_, rec) in best_by_locus.items()}


class MetadataTokenManager:
    """Thread-safe GCE metadata OAuth token manager with proactive TTL refresh."""

    def __init__(self, refresh_sec: int = 900) -> None:
        self._lock = threading.Lock()
        self._refresh_sec = refresh_sec
        self._token = ""
        self._exp = 0.0

    def invalidate(self, bad_token: str) -> None:
        with self._lock:
            if self._token == bad_token:
                self._exp = 0.0

    def get(self) -> str:
        with self._lock:
            now = time.time()
            if not self._token or now >= self._exp:
                env_tok = os.environ.get("GCS_OAUTH_TOKEN", "").strip()
                if env_tok and not self._token:
                    self._token = env_tok
                    self._exp = now + self._refresh_sec
                else:
                    req = urllib.request.Request(
                        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                        headers={"Metadata-Flavor": "Google"},
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        payload = json.loads(resp.read().decode())
                        self._token = str(payload["access_token"])
                        ttl = int(payload.get("expires_in", 3600))
                        self._exp = now + min(self._refresh_sec, max(60, ttl - 300))
            return self._token


def _collect_model_files(
    loci: list[str],
    pop_dir: Path,
    custom_models_dir: Path | None,
) -> list[Path]:
    files: list[Path] = []
    for loc in loci:
        cand = pop_dir / f"{loc}.gz"
        if cand.exists():
            files.append(cand)
            continue
        if custom_models_dir is not None:
            c2 = custom_models_dir / f"{loc}.gz"
            if c2.exists():
                files.append(c2)
    return files


def _gcs_download_parallel(
    uri: str,
    dest: Path,
    user_project: str,
    tok_mgr: MetadataTokenManager,
    n_threads: int = 8,
    chunk_mb: int = 32,
) -> None:
    """Download gs://bucket/obj via MetadataTokenManager + parallel HTTP Range + os.pwrite."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Not a gs:// URI: {uri}")
    bucket, obj = uri[5:].split("/", 1)
    enc_obj = urllib.parse.quote(obj, safe="")
    meta_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc_obj}?userProject={user_project}"
    media_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc_obj}?alt=media&userProject={user_project}"

    token = tok_mgr.get()
    req = urllib.request.Request(meta_url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            size = int(json.loads(resp.read().decode())["size"])
    except Exception:
        tok_mgr.invalidate(token)
        token = tok_mgr.get()
        req = urllib.request.Request(meta_url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            size = int(json.loads(resp.read().decode())["size"])

    chunk_bytes = chunk_mb * 1024 * 1024
    if size <= chunk_bytes or n_threads <= 1:
        r2 = urllib.request.Request(media_url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(r2, timeout=300) as resp, dest.open("wb") as fh:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                fh.write(buf)
        return

    fd = os.open(str(dest), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, size)
        ranges = [(off, min(size - 1, off + chunk_bytes - 1)) for off in range(0, size, chunk_bytes)]

        def fetch_chunk(span: tuple[int, int]) -> None:
            lo, hi = span
            for attempt in range(3):
                tok = tok_mgr.get()
                try:
                    cr = urllib.request.Request(
                        media_url,
                        headers={"Authorization": f"Bearer {tok}", "Range": f"bytes={lo}-{hi}"},
                    )
                    with urllib.request.urlopen(cr, timeout=180) as resp:
                        data = resp.read()
                    pos = lo
                    view = memoryview(data)
                    while pos - lo < len(data):
                        n_wr = os.pwrite(fd, view[pos - lo :], pos)
                        pos += n_wr
                    return
                except Exception:
                    tok_mgr.invalidate(tok)
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(fetch_chunk, ranges))
    finally:
        os.close(fd)


def score_single_sample(
    pid: str,
    ancestry: str,
    sex_binary: int,
    cram_uri: str,
    crai_uri: str,
    loci: list[str],
    models_root: Path,
    custom_models_dir: Path | None,
    homology_table: Path,
    ref_fasta: Path,
    alt_contigs: list[str],
    user_project: str,
    threads: int,
    depth_bed: Path | None,
    sample_work: Path,
    tok_mgr: MetadataTokenManager,
    sample_idx: int = -1,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Run parascopy depth + cn-using for one AoU CRAM sample and return parsed locus calls."""
    pop = route_ancestry_model(ancestry)
    pop_dir = models_root / pop
    if not pop_dir.exists():
        pop_dir = models_root / "EUR"
    model_files = _collect_model_files(loci, pop_dir, custom_models_dir)
    if not model_files:
        return False, {}

    sample_work.mkdir(parents=True, exist_ok=True)
    cram_local = sample_work / "sample.cram"
    crai_local = sample_work / "sample.cram.crai"
    in_list = sample_work / "input.list"
    in_list.write_text(f"{cram_local} {pid}\n")

    depth_dir = sample_work / "depth"
    cn_dir = sample_work / "cn"
    if depth_dir.exists():
        shutil.rmtree(depth_dir, ignore_errors=True)
    if cn_dir.exists():
        shutil.rmtree(cn_dir, ignore_errors=True)

    try:
        t_dl0 = time.time()
        _gcs_download_parallel(crai_uri, crai_local, user_project, tok_mgr, n_threads=1)
        _gcs_download_parallel(cram_uri, cram_local, user_project, tok_mgr, n_threads=8, chunk_mb=32)
        dt_dl = time.time() - t_dl0

        dt_d = 0.0
        depth_ok = False
        for attempt in range(2):
            tok = tok_mgr.get()
            env = os.environ.copy()
            env["GCS_OAUTH_TOKEN"] = tok
            env["GCS_REQUESTER_PAYS_PROJECT"] = user_project

            depth_cmd = [
                "parascopy", "depth",
                "-I", str(in_list),
                "-f", str(ref_fasta),
                "-@", str(threads),
                "-o", str(depth_dir),
            ]
            if depth_bed is not None and depth_bed.exists():
                depth_cmd.extend(["-b", str(depth_bed)])
            else:
                depth_cmd.extend(["-g", "hg38-fast"])

            t_d0 = time.time()
            res_d = subprocess.run(depth_cmd, env=env, capture_output=True, text=True)
            dt_d = time.time() - t_d0
            if res_d.returncode == 0:
                depth_ok = True
                break
            tok_mgr.invalidate(tok)
            if attempt == 0:
                shutil.rmtree(depth_dir, ignore_errors=True)
                continue
            print(f"  [Warn] parascopy depth failed for sample idx={sample_idx} ({res_d.stderr[-200:].strip()})", flush=True)
            return False, {}

        if not depth_ok:
            return False, {}

        for attempt in range(2):
            tok = tok_mgr.get()
            env = os.environ.copy()
            env["GCS_OAUTH_TOKEN"] = tok
            env["GCS_REQUESTER_PAYS_PROJECT"] = user_project

            cn_cmd = [
                "parascopy", "cn-using",
                *[str(m) for m in model_files],
                "-I", str(in_list),
                "-t", str(homology_table),
                "-f", str(ref_fasta),
                "-d", str(depth_dir),
                "-@", str(threads),
                "--tabix", "none",
                "-o", str(cn_dir),
            ]
            t_cn0 = time.time()
            res_c = subprocess.run(cn_cmd, env=env, capture_output=True, text=True)
            dt_cn = time.time() - t_cn0
            print(
                f"  [Parascopy] sample idx={sample_idx} timings: dl={dt_dl:.1f}s depth={dt_d:.1f}s cn={dt_cn:.1f}s rc={res_c.returncode}",
                flush=True,
            )
            if res_c.returncode != 0:
                tok_mgr.invalidate(tok)
                if attempt == 0:
                    shutil.rmtree(cn_dir, ignore_errors=True)
                    continue
                err_tail = res_c.stderr[-2500:].replace(str(pid), "<SAMPLE>").strip()
                print(f"  [Warn] parascopy cn-using failed for sample idx={sample_idx}:\n{err_tail}", flush=True)
                return False, {}

            res_bed = cn_dir / "res.samples.bed.gz"
            if not res_bed.exists():
                res_bed_plain = cn_dir / "res.samples.bed"
                if res_bed_plain.exists():
                    res_bed = res_bed_plain
                else:
                    cn_entries = sorted(p.name for p in cn_dir.iterdir()) if cn_dir.exists() else []
                    err_tail = res_c.stderr[-2500:].replace(str(pid), "<SAMPLE>").strip()
                    print(
                        f"  [Warn] idx={sample_idx} missing merged res.samples.bed(.gz); cn_dir={cn_entries}; stderr_tail:\n{err_tail}",
                        flush=True,
                    )
                    loci_dir = cn_dir / "loci"
                    merged: dict[str, dict[str, Any]] = {}
                    if loci_dir.exists():
                        for lb in sorted(loci_dir.glob("*/res.samples.bed.gz")):
                            merged.update(parse_parascopy_res_samples(lb))
                        if not merged:
                            for lb in sorted(loci_dir.glob("*/res.samples.bed")):
                                merged.update(parse_parascopy_res_samples(lb))
                    if merged:
                        print(f"  [Parascopy] idx={sample_idx} recovered {len(merged)} loci from per-locus BEDs", flush=True)
                        return True, merged
                    return False, {}
            return True, parse_parascopy_res_samples(res_bed)

        return False, {}
    finally:
        cram_local.unlink(missing_ok=True)
        crai_local.unlink(missing_ok=True)


def cram_index_uri_fix(crai_uri: str) -> str:
    return str(crai_uri).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Sharded Parascopy CRAM worker (agCN & psCN).")
    parser.add_argument("--shard-tsv", required=True)
    parser.add_argument("--loci-file", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--custom-models-dir", default="")
    parser.add_argument("--homology-table", required=True)
    parser.add_argument("--ref-fasta", required=True)
    parser.add_argument("--alt-contigs-file", default="")
    parser.add_argument("--user-project", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--depth-bed", default="")
    parser.add_argument("--out-npz", required=True)
    args = parser.parse_args()

    t0 = time.time()
    loci = [ln.strip() for ln in Path(args.loci_file).read_text().splitlines() if ln.strip()]
    alt_contigs = (
        [ln.strip() for ln in Path(args.alt_contigs_file).read_text().splitlines() if ln.strip()]
        if args.alt_contigs_file and Path(args.alt_contigs_file).exists()
        else []
    )
    custom_dir = Path(args.custom_models_dir) if args.custom_models_dir and Path(args.custom_models_dir).exists() else None
    depth_bed = Path(args.depth_bed) if args.depth_bed and Path(args.depth_bed).exists() else None

    samples: list[tuple[str, str, int, str, str]] = []
    with Path(args.shard_tsv).open() as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 5:
                continue
            pid = p[idx["person_id"]]
            anc = p[idx["ancestry_pred"]] if "ancestry_pred" in idx else "EUR"
            sex_b = int(p[idx["sex_binary"]]) if "sex_binary" in idx else 1
            cram_uri = p[idx["cram_uri"]]
            crai_uri = p[idx["cram_index_uri"]]
            samples.append((pid, anc, sex_b, cram_uri, crai_uri))

    n_samp = len(samples)
    n_loci = len(loci)
    agcn = np.full((n_samp, n_loci), np.nan, dtype=np.float16)
    pscn_main = np.full((n_samp, n_loci), np.nan, dtype=np.float16)
    pscn_paralog = np.full((n_samp, n_loci), np.nan, dtype=np.float16)
    qual_pass = np.zeros((n_samp, n_loci), dtype=np.uint8)
    ok_flags = np.zeros(n_samp, dtype=np.uint8)
    pids = np.array([s[0] for s in samples], dtype=str)

    tok_mgr = MetadataTokenManager(refresh_sec=900)
    work_root = Path("/tmp/parascopy_worker_tmp")
    work_root.mkdir(parents=True, exist_ok=True)
    locus_to_j = {loc: j for j, loc in enumerate(loci)}

    for i, (pid, anc, sex_b, cram_u, crai_u) in enumerate(samples):
        s_dir = work_root / f"s_{i}"
        try:
            ok, parsed = score_single_sample(
                pid=pid,
                ancestry=anc,
                sex_binary=sex_b,
                cram_uri=cram_u,
                crai_uri=crai_u,
                loci=loci,
                models_root=Path(args.models_dir),
                custom_models_dir=custom_dir,
                homology_table=Path(args.homology_table),
                ref_fasta=Path(args.ref_fasta),
                alt_contigs=alt_contigs,
                user_project=args.user_project,
                threads=args.threads,
                depth_bed=depth_bed,
                sample_work=s_dir,
                tok_mgr=tok_mgr,
                sample_idx=i,
            )
            if ok:
                ok_flags[i] = 1
                for loc, rec in parsed.items():
                    j = locus_to_j.get(loc)
                    if j is None:
                        continue
                    agcn[i, j] = np.float16(rec["agcn"])
                    pscn_main[i, j] = np.float16(rec["pscn_main"])
                    pscn_paralog[i, j] = np.float16(rec["pscn_paralog"])
                    qual_pass[i, j] = np.uint8(rec["qual_pass"])
        finally:
            shutil.rmtree(s_dir, ignore_errors=True)

        if (i + 1) % 5 == 0 or (i + 1) == n_samp:
            el = time.time() - t0
            print(
                f"[ParascopyWorker] {i + 1}/{n_samp} processed (ok={int(ok_flags.sum())}, avg={el / (i + 1):.1f}s/CRAM)",
                flush=True,
            )

    np.savez_compressed(
        args.out_npz,
        person_ids=pids,
        ok=ok_flags,
        loci=np.array(loci, dtype=str),
        agcn=agcn,
        pscn_main=pscn_main,
        pscn_paralog=pscn_paralog,
        qual_pass=qual_pass,
    )
    print(f"[ParascopyWorker] Saved {args.out_npz} ({n_samp}x{n_loci}) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
