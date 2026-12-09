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


def build_homology_slice_bed(
    homology_table: Path,
    chrom: str,
    start: int,
    end: int,
    out_bed: Path,
    fai_path: Path | None = None,
    pad_bp: int = 10000,
) -> Path:
    """Build merged BED of primary locus +/- pad_bp plus all homologous region2 mates."""
    fai_lengths: dict[str, int] = {}
    if fai_path is not None and fai_path.exists():
        for ln in fai_path.read_text().splitlines():
            parts = ln.split("\t")
            if len(parts) >= 2 and parts[1].isdigit():
                fai_lengths[parts[0]] = int(parts[1])

    raw_intervals: list[tuple[str, int, int]] = [(chrom, max(0, int(start) - pad_bp), int(end) + pad_bp)]

    def _consume_row(tup: list[str]) -> None:
        if len(tup) < 3 or tup[0] != chrom:
            return
        s1, e1 = int(tup[1]), int(tup[2])
        if s1 < end + 2000 and e1 > start - 2000:
            raw_intervals.append((tup[0], max(0, s1 - pad_bp), e1 + pad_bp))
            if len(tup) >= 7 and tup[4] != "*":
                raw_intervals.append((tup[4], max(0, int(tup[5]) - pad_bp), int(tup[6]) + pad_bp))

    used_tabix = False
    if Path(f"{homology_table}.tbi").exists():
        try:
            import pysam  # optional locally; installed inside Cloud Batch container

            with pysam.TabixFile(str(homology_table)) as tb:
                for row in tb.fetch(chrom, max(0, int(start) - 2000), int(end) + 2000):
                    if row and not row.startswith("#"):
                        _consume_row(row.rstrip("\r\n").split("\t"))
            used_tabix = True
        except Exception:
            used_tabix = False

    if not used_tabix:
        with _open_maybe_gzip(homology_table) as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                _consume_row(line.rstrip("\r\n").split("\t"))

    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for c, s, e in raw_intervals:
        if c in fai_lengths:
            e = min(e, fai_lengths[c])
        if s < e:
            by_chrom.setdefault(c, []).append((s, e))

    merged_lines: list[str] = []
    for c in sorted(by_chrom):
        spans = sorted(by_chrom[c])
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged_lines.append(f"{c}\t{cur_s}\t{cur_e}\n")
                cur_s, cur_e = s, e
        merged_lines.append(f"{c}\t{cur_s}\t{cur_e}\n")

    out_bed.parent.mkdir(parents=True, exist_ok=True)
    out_bed.write_text("".join(merged_lines))
    return out_bed


def write_cohort_modify_ref_bed(
    out_path: Path,
    sample_sex_pairs: list[tuple[str, int]],
    alt_contigs: list[str] | None = None,
) -> Path:
    """Write a cohort-wide --modify-ref BED grouping female chrY=0, male chrX/Y=1, and *_alt=0."""
    females = [str(pid) for pid, sb in sample_sex_pairs if int(sb) == 1]
    males = [str(pid) for pid, sb in sample_sex_pairs if int(sb) != 1]
    lines = ["#CHROM\tSTART\tEND\tSAMPLES\tCN\n"]
    if females:
        lines.append(f"chrY\t0\tinf\t{','.join(females)}\t0\n")
    if males:
        m_csv = ",".join(males)
        lines.append(f"chrX\t0\tinf\t{m_csv}\t1\n")
        lines.append(f"chrY\t0\tinf\t{m_csv}\t1\n")
    for contig in alt_contigs or []:
        c = str(contig).strip()
        if c:
            lines.append(f"{c}\t0\tinf\t*\t0\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    n_threads: int = 12,
    chunk_mb: int = 16,
) -> None:
    """Download gs://bucket/obj via MetadataTokenManager + pooled HTTP Range + os.pwrite."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Not a gs:// URI: {uri}")
    bucket, obj = uri[5:].split("/", 1)
    enc_obj = urllib.parse.quote(obj, safe="")
    meta_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc_obj}?userProject={user_project}"
    media_url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc_obj}?alt=media&userProject={user_project}"

    session = None
    try:
        import requests  # type: ignore
        from requests.adapters import HTTPAdapter  # type: ignore

        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=max(4, n_threads), pool_maxsize=max(4, n_threads))
        session.mount("https://", adapter)
    except Exception:
        session = None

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
        with urllib.request.urlopen(r2, timeout=180) as resp, dest.open("wb") as fh:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                fh.write(buf)
        if session is not None:
            session.close()
        return

    fd = os.open(str(dest), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, size)
        ranges = [(off, min(size - 1, off + chunk_bytes - 1)) for off in range(0, size, chunk_bytes)]

        def fetch_chunk(span: tuple[int, int]) -> None:
            lo, hi = span
            for attempt in range(4):
                tok = tok_mgr.get()
                try:
                    headers = {"Authorization": f"Bearer {tok}", "Range": f"bytes={lo}-{hi}"}
                    if session is not None:
                        resp = session.get(media_url, headers=headers, timeout=(15, 45))
                        resp.raise_for_status()
                        data = resp.content
                    else:
                        cr = urllib.request.Request(media_url, headers=headers)
                        with urllib.request.urlopen(cr, timeout=45) as resp:
                            data = resp.read()
                    pos = lo
                    view = memoryview(data)
                    while pos - lo < len(data):
                        n_wr = os.pwrite(fd, view[pos - lo :], pos)
                        pos += n_wr
                    return
                except Exception:
                    tok_mgr.invalidate(tok)
                    if attempt == 3:
                        raise
                    time.sleep(1.5 * (attempt + 1))

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            list(ex.map(fetch_chunk, ranges))
    finally:
        os.close(fd)
        if session is not None:
            session.close()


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


def _parse_region_spec(region_spec: str) -> tuple[str, int, int, str]:
    if "::" not in region_spec or ":" not in region_spec:
        raise ValueError(f"Expected region spec chrom:start-end::name, got {region_spec!r}")
    coord, locus_name = region_spec.rsplit("::", 1)
    chrom, span = coord.split(":", 1)
    s_str, e_str = span.replace(",", "").split("-", 1)
    start, end = int(s_str), int(e_str)
    if start >= end:
        raise ValueError(f"Invalid interval {start}-{end} in {region_spec!r}")
    return chrom, start, end, locus_name


def _redact_pids(text: str, pids: list[str]) -> str:
    out = text
    for pid in pids:
        if pid:
            out = out.replace(pid, "<SAMPLE>")
    return out


def run_fit_custom_locus(
    fit_tsv: Path,
    region_spec: str,
    homology_table: Path,
    ref_fasta: Path,
    alt_contigs: list[str],
    user_project: str,
    threads: int,
    out_model_gz: Path,
    work_root: Path,
    min_controls: int = 50,
) -> int:
    """Fit a custom Parascopy locus HMM cleanly by sequential CRAM localization + homologous BAM slicing."""
    t0 = time.time()
    chrom, start, end, locus_name = _parse_region_spec(region_spec)
    work_root.mkdir(parents=True, exist_ok=True)
    tmp_cram = work_root / "tmp_cram"
    depths_root = work_root / "depths"
    bams_root = work_root / "bams"
    cn_dir = work_root / "cn"
    for d in (tmp_cram, depths_root, bams_root):
        d.mkdir(parents=True, exist_ok=True)
    if cn_dir.exists():
        shutil.rmtree(cn_dir, ignore_errors=True)

    fai_cand = Path(f"{ref_fasta}.fai")
    slice_bed = build_homology_slice_bed(
        homology_table=homology_table,
        chrom=chrom,
        start=start,
        end=end,
        out_bed=work_root / "slice.bed",
        fai_path=fai_cand if fai_cand.exists() else None,
        pad_bp=10000,
    )

    samples: list[tuple[str, int, str, str]] = []
    with fit_tsv.open() as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 4:
                continue
            pid = p[idx["person_id"]]
            sex_b = int(p[idx["sex_binary"]]) if "sex_binary" in idx else 1
            cram_u = p[idx["cram_uri"]]
            crai_u = p[idx["cram_index_uri"]]
            samples.append((pid, sex_b, cram_u, crai_u))

    n_total = len(samples)
    tok_mgr = MetadataTokenManager(refresh_sec=900)
    ok_records: list[tuple[Path, str, int, Path]] = []
    try_remote = True

    for i, (pid, sex_b, cram_u, crai_u) in enumerate(samples):
        cram_local = tmp_cram / "sample.cram"
        crai_local = tmp_cram / "sample.cram.crai"
        one_list = tmp_cram / "one.list"
        depth_i = depths_root / f"s_{i}"
        bam_i = bams_root / f"s_{i}.bam"
        bai_i = Path(f"{bam_i}.bai")
        dt_dl = 0.0
        dt_d = 0.0
        dt_v = 0.0
        sample_done = False
        try:
            if try_remote:
                cram_arg = cram_u if crai_u == f"{cram_u}.crai" else f"{cram_u}##idx##{crai_u}"
                one_list.write_text(f"{cram_arg} {pid}\n")
                env_r = os.environ.copy()
                env_r["GCS_OAUTH_TOKEN"] = tok_mgr.get()
                env_r["GCS_REQUESTER_PAYS_PROJECT"] = user_project
                t_d0 = time.time()
                if depth_i.exists():
                    shutil.rmtree(depth_i, ignore_errors=True)
                try:
                    res_dr = subprocess.run(
                        [
                            "parascopy", "depth",
                            "-I", str(one_list),
                            "-f", str(ref_fasta),
                            "-g", "hg38-fast",
                            "-@", str(threads),
                            "-o", str(depth_i),
                        ],
                        env=env_r,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    rc_dr = res_dr.returncode
                except subprocess.TimeoutExpired:
                    rc_dr = -1
                dt_d = time.time() - t_d0

                if rc_dr == 0:
                    t_v0 = time.time()
                    try:
                        res_vr = subprocess.run(
                            [
                                "samtools", "view",
                                "-@", str(threads),
                                "-b", "-M",
                                "-T", str(ref_fasta),
                                "-L", str(slice_bed),
                                "-o", str(bam_i),
                                cram_arg,
                            ],
                            env=env_r,
                            capture_output=True,
                            text=True,
                            timeout=180,
                        )
                        rc_vr = res_vr.returncode
                    except subprocess.TimeoutExpired:
                        rc_vr = -1
                    if rc_vr == 0:
                        res_ixr = subprocess.run(
                            ["samtools", "index", "-@", str(threads), str(bam_i)],
                            capture_output=True,
                            text=True,
                            timeout=60,
                        )
                        dt_v = time.time() - t_v0
                        if res_ixr.returncode == 0:
                            ok_records.append((bam_i, pid, sex_b, depth_i))
                            sample_done = True
                        else:
                            bam_i.unlink(missing_ok=True)
                            bai_i.unlink(missing_ok=True)
                            shutil.rmtree(depth_i, ignore_errors=True)
                    else:
                        bam_i.unlink(missing_ok=True)
                        shutil.rmtree(depth_i, ignore_errors=True)
                else:
                    shutil.rmtree(depth_i, ignore_errors=True)
                    if i == 0:
                        print("[FitCustom] Remote GCS streaming unavailable for parascopy depth; falling back to pooled local CRAM download", flush=True)
                        try_remote = False

            if not sample_done and not try_remote:
                t_dl0 = time.time()
                _gcs_download_parallel(crai_u, crai_local, user_project, tok_mgr, n_threads=1)
                _gcs_download_parallel(cram_u, cram_local, user_project, tok_mgr, n_threads=12, chunk_mb=16)
                dt_dl = time.time() - t_dl0
                one_list.write_text(f"{cram_local} {pid}\n")

                t_d0 = time.time()
                depth_ok = False
                for attempt in range(2):
                    if depth_i.exists():
                        shutil.rmtree(depth_i, ignore_errors=True)
                    res_d = subprocess.run(
                        [
                            "parascopy", "depth",
                            "-I", str(one_list),
                            "-f", str(ref_fasta),
                            "-g", "hg38-fast",
                            "-@", str(threads),
                            "-o", str(depth_i),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if res_d.returncode == 0:
                        depth_ok = True
                        break
                    if attempt == 1:
                        err_s = _redact_pids(res_d.stderr[-300:], [pid]).strip()
                        print(f"  [Warn] fit depth failed idx={i}: {err_s}", flush=True)
                dt_d = time.time() - t_d0

                if depth_ok:
                    t_v0 = time.time()
                    res_v = subprocess.run(
                        [
                            "samtools", "view",
                            "-@", str(threads),
                            "-b",
                            "-M",
                            "-T", str(ref_fasta),
                            "-L", str(slice_bed),
                            "-o", str(bam_i),
                            str(cram_local),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if res_v.returncode != 0:
                        bam_i.unlink(missing_ok=True)
                        print(f"  [Warn] samtools view failed idx={i}: {res_v.stderr[-300:].strip()}", flush=True)
                    else:
                        res_ix = subprocess.run(
                            ["samtools", "index", "-@", str(threads), str(bam_i)],
                            capture_output=True,
                            text=True,
                        )
                        dt_v = time.time() - t_v0
                        if res_ix.returncode != 0:
                            bam_i.unlink(missing_ok=True)
                            bai_i.unlink(missing_ok=True)
                            print(f"  [Warn] samtools index failed idx={i}: {res_ix.stderr[-300:].strip()}", flush=True)
                        else:
                            ok_records.append((bam_i, pid, sex_b, depth_i))
                            sample_done = True
        except Exception as exc:
            shutil.rmtree(depth_i, ignore_errors=True)
            bam_i.unlink(missing_ok=True)
            bai_i.unlink(missing_ok=True)
            print(f"  [Warn] sample idx={i} skipped ({type(exc).__name__})", flush=True)
        finally:
            cram_local.unlink(missing_ok=True)
            crai_local.unlink(missing_ok=True)
            one_list.unlink(missing_ok=True)

        if i == 0 or (i + 1) % 5 == 0 or (i + 1) == n_total:
            el = time.time() - t0
            print(
                f"[FitCustom] {i + 1}/{n_total} processed (ok={len(ok_records)}, "
                f"last: dl={dt_dl:.1f}s depth={dt_d:.1f}s slice={dt_v:.1f}s, avg={el / (i + 1):.1f}s/CRAM)",
                flush=True,
            )

    if len(ok_records) < min_controls:
        raise RuntimeError(f"Only {len(ok_records)} controls succeeded (need >= {min_controls}) for {locus_name}")

    in_list = work_root / "input.list"
    in_list.write_text("".join(f"{bam} {pid}\n" for bam, pid, _sb, _d in ok_records))
    mod_bed = write_cohort_modify_ref_bed(
        work_root / "modify_ref.bed",
        [(pid, sb) for _bam, pid, sb, _d in ok_records],
        alt_contigs=alt_contigs,
    )
    depth_args = [str(d) for _bam, _pid, _sb, d in ok_records]
    cn_cmd = [
        "parascopy", "cn",
        "-I", str(in_list),
        "-f", str(ref_fasta),
        "-t", str(homology_table),
        "-d", *depth_args,
        "--modify-ref", str(mod_bed),
        "--tabix", "none",
        "-r", region_spec,
        "-@", str(threads),
        "-o", str(cn_dir),
    ]
    res_c = subprocess.run(cn_cmd, capture_output=True, text=True)
    model_gz = cn_dir / "model" / f"{locus_name}.gz"
    if res_c.returncode != 0 or not model_gz.exists():
        all_pids = [pid for _bam, pid, _sb, _d in ok_records]
        err_tail = _redact_pids(res_c.stderr[-2500:], all_pids).strip()
        raise RuntimeError(f"parascopy cn failed (rc={res_c.returncode}, model_exists={model_gz.exists()}):\n{err_tail}")

    out_model_gz.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_gz, out_model_gz)
    print(f"[FitCustom] Saved {locus_name} model using {len(ok_records)} controls in {time.time() - t0:.1f}s", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sharded Parascopy CRAM worker (agCN/psCN & custom HMM fitting).")
    parser.add_argument("--shard-tsv", default="")
    parser.add_argument("--loci-file", default="")
    parser.add_argument("--models-dir", default="")
    parser.add_argument("--custom-models-dir", default="")
    parser.add_argument("--homology-table", required=True)
    parser.add_argument("--ref-fasta", required=True)
    parser.add_argument("--alt-contigs-file", default="")
    parser.add_argument("--user-project", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--depth-bed", default="")
    parser.add_argument("--out-npz", default="")
    parser.add_argument("--fit-tsv", default="")
    parser.add_argument("--fit-locus-region", default="")
    parser.add_argument("--out-model-gz", default="")
    parser.add_argument("--work-root", default="/mnt/data/fit_wd")
    parser.add_argument("--min-controls", type=int, default=50)
    args = parser.parse_args()

    t0 = time.time()
    alt_contigs = (
        [ln.strip() for ln in Path(args.alt_contigs_file).read_text().splitlines() if ln.strip()]
        if args.alt_contigs_file and Path(args.alt_contigs_file).exists()
        else []
    )
    if args.fit_tsv:
        if not args.fit_locus_region or not args.out_model_gz:
            parser.error("--fit-tsv requires --fit-locus-region and --out-model-gz")
        return run_fit_custom_locus(
            fit_tsv=Path(args.fit_tsv),
            region_spec=args.fit_locus_region,
            homology_table=Path(args.homology_table),
            ref_fasta=Path(args.ref_fasta),
            alt_contigs=alt_contigs,
            user_project=args.user_project,
            threads=args.threads,
            out_model_gz=Path(args.out_model_gz),
            work_root=Path(args.work_root),
            min_controls=args.min_controls,
        )

    if not args.shard_tsv or not args.loci_file or not args.models_dir or not args.out_npz:
        parser.error("Shard mode requires --shard-tsv, --loci-file, --models-dir, and --out-npz")

    loci = [ln.strip() for ln in Path(args.loci_file).read_text().splitlines() if ln.strip()]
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
