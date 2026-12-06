"""Phase 4 Cloud Batch worker: score all 45,342 Phase 3 SVs/CNVs on a shard of CRAMs via local-SSD pysam.

Runs inside mirror.gcr.io/library/python:3.11-slim with our offline cnvpytor_wheels.tar.gz
(providing pysam, numpy, requests). Uses GCE metadata OAuth token + GCS JSON API with userProject
to download 1 CRAM at a time to local SSD (1 GET per CRAM), scores all 45,342 SVs in C speed via
pysam, deletes the CRAM immediately, and writes a compressed float16 .npz matrix.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pysam
import requests


class MetadataTokenManager:
    """Fetches & refreshes GCP OAuth token from the GCE metadata server (no gcloud needed)."""

    def __init__(self, refresh_sec: int = 1500) -> None:
        self._lock = threading.Lock()
        self._refresh_sec = refresh_sec
        self._token = ""
        self._ts = 0.0

    def get(self) -> str:
        with self._lock:
            now = time.time()
            if not self._token or (now - self._ts) > self._refresh_sec:
                # Prefer env token if provided (e.g. local test), else GCE metadata server
                env_tok = os.environ.get("GCS_OAUTH_TOKEN", "").strip()
                if env_tok and not self._token:
                    self._token = env_tok
                    self._ts = now
                else:
                    r = requests.get(
                        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                        headers={"Metadata-Flavor": "Google"},
                        timeout=15,
                    )
                    r.raise_for_status()
                    self._token = r.json()["access_token"]
                    self._ts = now
            return self._token


def download_gcs_uri(uri: str, dest: Path, user_project: str, tok_mgr: MetadataTokenManager) -> None:
    """Stream gs://bucket/object to local file via GCS JSON API (works inside private-IP VPC)."""
    assert uri.startswith("gs://"), f"Not a gs:// URI: {uri}"
    rest = uri[5:]
    bucket, obj = rest.split("/", 1)
    enc_obj = urllib.parse.quote(obj, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc_obj}?alt=media&userProject={user_project}"
    for attempt in range(3):
        try:
            headers = {"Authorization": f"Bearer {tok_mgr.get()}"}
            with requests.get(url, headers=headers, stream=True, timeout=300) as resp:
                if resp.status_code == 401 and attempt < 2:
                    tok_mgr._ts = 0.0
                    continue
                resp.raise_for_status()
                with dest.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))


def load_sv_map(map_tsv: Path) -> list[tuple[int, str, int, int, str, int, int, int, int]]:
    """Load phase3_sv_signature_map.tsv into compact tuples."""
    svs: list[tuple[int, str, int, int, str, int, int, int, int]] = []
    with map_tsv.open() as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for row_i, line in enumerate(fh):
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 12:
                continue
            svs.append(
                (
                    row_i,
                    p[idx["chrom"]],
                    int(p[idx["start"]]),
                    int(p[idx["end"]]),
                    p[idx["feature"]],
                    int(p[idx["flank_l_start"]]),
                    int(p[idx["flank_l_end"]]),
                    int(p[idx["flank_r_start"]]),
                    int(p[idx["flank_r_end"]]),
                )
            )
    return svs


def score_local_cram(
    cram_path: Path,
    ref_fasta: str,
    svs: list[tuple[int, str, int, int, str, int, int, int, int]],
) -> np.ndarray:
    """Compute float16 feature vector of length len(svs) on a local CRAM in one open."""
    n = len(svs)
    out = np.full(n, np.nan, dtype=np.float32)

    with pysam.AlignmentFile(str(cram_path), "rc", reference_filename=ref_fasta) as bam:
        for row_i, chrom, start, end, feat, fl_s, fl_e, fr_s, fr_e in svs:
            if feat == "ratio":
                sv_len = max(1, end - start)
                fl_len = max(1, fl_e - fl_s)
                fr_len = max(1, fr_e - fr_s)
                c_sv = bam.count(chrom, max(0, start - 1), end)
                c_fl = bam.count(chrom, fl_s, fl_e)
                c_fr = bam.count(chrom, fr_s, fr_e)
                d_sv = c_sv / float(sv_len)
                d_flank = 0.5 * (c_fl / float(fl_len) + c_fr / float(fr_len))
                if d_flank > 0.005:  # > ~0.75x read depth
                    out[row_i] = d_sv / d_flank
            else:
                # Breakpoint soft-clip / discordant read fraction within +/- 25 bp of start (and end if > 60 bp apart)
                n_tot = 0
                n_sr = 0
                w_s = max(0, start - 25)
                w_e = start + 25
                for read in bam.fetch(chrom, w_s, w_e):
                    if read.flag & 3844:
                        continue
                    n_tot += 1
                    ct = read.cigartuples
                    if ct:
                        # Left soft-clip >= 8 bp near start
                        if ct[0][0] == 4 and ct[0][1] >= 8 and abs(read.reference_start - start) <= 25:
                            n_sr += 1
                            continue
                        # Right soft-clip >= 8 bp near start
                        if ct[-1][0] == 4 and ct[-1][1] >= 8 and read.reference_end is not None and abs(read.reference_end - start) <= 25:
                            n_sr += 1
                            continue
                    if (read.flag & 2) == 0:
                        n_sr += 1
                if end - start > 60:
                    w2_s = max(0, end - 25)
                    w2_e = end + 25
                    for read in bam.fetch(chrom, w2_s, w2_e):
                        if read.flag & 3844:
                            continue
                        n_tot += 1
                        ct = read.cigartuples
                        if ct:
                            if ct[0][0] == 4 and ct[0][1] >= 8 and abs(read.reference_start - end) <= 25:
                                n_sr += 1
                                continue
                            if ct[-1][0] == 4 and ct[-1][1] >= 8 and read.reference_end is not None and abs(read.reference_end - end) <= 25:
                                n_sr += 1
                                continue
                        if (read.flag & 2) == 0:
                            n_sr += 1
                out[row_i] = float(n_sr) / float(max(1, n_tot)) if n_tot > 0 else 0.0
    return out.astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description="Score all Phase 3 SVs on a shard of CRAMs.")
    parser.add_argument("--shard-tsv", required=True, help="TSV with columns: person_id, cram_uri, cram_index_uri")
    parser.add_argument("--sv-map-tsv", required=True)
    parser.add_argument("--ref-fasta", required=True)
    parser.add_argument("--user-project", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent CRAM download+score workers.")
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    svs = load_sv_map(Path(args.sv_map_tsv))
    samples: list[tuple[str, str, str]] = []
    with open(args.shard_tsv) as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) >= 3:
                samples.append((p[idx["person_id"]], p[idx["cram_uri"]], p[idx["cram_index_uri"]]))
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    print(f"[Worker] Loaded {len(svs):,} SVs and {len(samples)} CRAMs (workers={args.workers})", flush=True)
    tok_mgr = MetadataTokenManager()
    tmp_dir = Path("/tmp/p4_cram_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    n_samp = len(samples)
    mat = np.full((n_samp, len(svs)), np.nan, dtype=np.float16)
    ok_flags = np.zeros(n_samp, dtype=np.uint8)
    pids = np.array([s[0] for s in samples], dtype=object)

    def handle_one(i: int) -> tuple[int, bool, float]:
        pid, cram_uri, crai_uri = samples[i]
        ts = time.time()
        cram_loc = tmp_dir / f"s_{i}.cram"
        crai_loc = tmp_dir / f"s_{i}.cram.crai"
        try:
            download_gcs_uri(crai_uri, crai_loc, args.user_project, tok_mgr)
            download_gcs_uri(cram_uri, cram_loc, args.user_project, tok_mgr)
            vec = score_local_cram(cram_loc, args.ref_fasta, svs)
            mat[i] = vec
            ok_flags[i] = 1
            return i, True, time.time() - ts
        except Exception as exc:
            print(f"  [Warn] Sample idx={i} failed: {exc}", flush=True)
            return i, False, time.time() - ts
        finally:
            cram_loc.unlink(missing_ok=True)
            crai_loc.unlink(missing_ok=True)

    done = 0
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(handle_one, i) for i in range(n_samp)]
        for fut in concurrent.futures.as_completed(futs):
            _, ok, dt = fut.result()
            done += 1
            ok_n += int(ok)
            if done % 10 == 0 or done == n_samp:
                el = time.time() - t0
                rate = done / max(el, 0.1)
                print(f"  [Worker] {done}/{n_samp} done (ok={ok_n}, last={dt:.1f}s, avg={el/done:.1f}s/CRAM, {rate*60:.1f} CRAM/min)", flush=True)

    np.savez_compressed(args.out_npz, person_ids=pids.astype(str), ok=ok_flags, scores=mat)
    print(f"[Worker] Saved {args.out_npz} ({Path(args.out_npz).stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
