"""Phase 5 Cloud Batch worker: stream ONLY top ~10-25 winning SV windows remotely across all 462,609 clean controls.

Because Phase 5 targets only ~10-25 winning SVs (~30-60 tiny intervals), we stream directly from GCS
via indexed CRAM range requests (no full-CRAM downloads!) using GCE metadata OAuth tokens +
samtools view -M -L with required_fields=511 (sr) and required_fields=14 (ratio) across 16 concurrent threads.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


class MetadataTokenManager:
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
                        # Refresh proactively at least 5 minutes before metadata TTL expiry
                        self._exp = now + min(self._refresh_sec, max(60, ttl - 300))
            return self._token


def load_targets_and_beds(targets_tsv: Path, work_dir: Path) -> tuple[int, Path | None, Path | None, dict[str, Any], dict[str, Any], dict[int, tuple[int, int, int]]]:
    """Build tiny merged BEDs for the ~10-25 Phase 5 target SVs (sr and sampled ratio)."""
    sr_ivs: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    sr_lookup: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    rat_wins: dict[str, list[tuple[int, int, int, int]]] = collections.defaultdict(list)
    rat_lens: dict[int, list[int]] = {}

    def sample_iv(s: int, e: int, max_len: int = 10000, n_bins: int = 10, bin_sz: int = 1000) -> list[tuple[int, int]]:
        length = max(1, e - s)
        if length <= max_len:
            return [(s, e)]
        step = max(bin_sz, (length - bin_sz) // max(1, n_bins - 1))
        return [(s + k * step, min(e, s + k * step + bin_sz)) for k in range(n_bins) if min(e, s + k * step + bin_sz) > s + k * step]

    n_svs = 0
    with targets_tsv.open() as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for sv_idx, line in enumerate(fh):
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 10:
                continue
            n_svs = sv_idx + 1
            chrom = p[idx["chrom"]]
            s = int(p[idx["start"]])
            e = int(p[idx["end"]])
            feat = p[idx["feature"]]
            if feat == "ratio":
                fl_s, fl_e = int(p[idx["flank_l_start"]]), int(p[idx["flank_l_end"]])
                fr_s, fr_e = int(p[idx["flank_r_start"]]), int(p[idx["flank_r_end"]])
                lens = [0, 0, 0]
                for slot, (ws, we) in enumerate(((max(0, s - 1), e), (fl_s, fl_e), (fr_s, fr_e))):
                    for bs, be in sample_iv(ws, we):
                        rat_wins[chrom].append((bs, be, sv_idx, slot))
                        lens[slot] += be - bs
                rat_lens[sv_idx] = lens
            else:
                sr_ivs[chrom].append((max(0, s - 25), s + 25))
                sr_lookup[chrom].append((s, sv_idx))
                if e - s > 60:
                    sr_ivs[chrom].append((max(0, e - 25), e + 25))
                    sr_lookup[chrom].append((e, sv_idx))

    def write_merged(iv_by_c: dict[str, list[tuple[int, int]]], out_p: Path) -> Path | None:
        lines = []
        for c in sorted(iv_by_c.keys()):
            ivs = sorted(iv_by_c[c])
            merged = [ivs[0]]
            for s, e in ivs[1:]:
                ps, pe = merged[-1]
                if s <= pe:
                    merged[-1] = (ps, max(pe, e))
                else:
                    merged.append((s, e))
            for s, e in merged:
                lines.append(f"{c}\t{s}\t{e}\n")
        if not lines:
            return None
        out_p.write_text("".join(lines))
        return out_p

    sr_bed = write_merged(sr_ivs, work_dir / "p5_sr.bed")
    rat_raw = {c: [(bs, be) for bs, be, _, _ in items] for c, items in rat_wins.items()}
    rat_bed = write_merged(rat_raw, work_dir / "p5_ratio.bed")

    sr_bisect = {c: ([x[0] for x in sorted(v)], sorted(v)) for c, v in sr_lookup.items()}
    rat_bisect = {}
    for c, items in rat_wins.items():
        items.sort(key=lambda x: x[0])
        rat_bisect[c] = ([x[0] for x in items], [(x[1], x[2], x[3]) for x in items])
    rat_lens_t = {k: (v[0], v[1], v[2]) for k, v in rat_lens.items()}
    return n_svs, sr_bed, rat_bed, sr_bisect, rat_bisect, rat_lens_t


def score_remote_cram(
    cram_uri: str,
    crai_uri: str,
    n_svs: int,
    sr_bed: Path | None,
    rat_bed: Path | None,
    sr_bisect: dict[str, Any],
    rat_bisect: dict[str, Any],
    rat_lens: dict[int, tuple[int, int, int]],
    user_project: str,
    tok_mgr: MetadataTokenManager,
) -> tuple[bool, np.ndarray]:
    out = np.full(n_svs, np.nan, dtype=np.float32)
    env = os.environ.copy()
    env["GCS_OAUTH_TOKEN"] = tok_mgr.get()
    env["GCS_REQUESTER_PAYS_PROJECT"] = user_project

    cram_arg = cram_uri if crai_uri == f"{cram_uri}.crai" else f"{cram_uri}##idx##{crai_uri}"

    for attempt in range(2):
        try:
            if sr_bed is not None:
                res = subprocess.run(
                    ["samtools", "view", "-F", "3844", "-M", "-L", str(sr_bed), "--input-fmt-option", "required_fields=511", "--input-fmt-option", "no_ref=1", cram_arg],
                    env=env, capture_output=True, text=True, timeout=60,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"sr rc={res.returncode}")
                sr_hit: dict[int, int] = collections.defaultdict(int)
                sr_tot: dict[int, int] = collections.defaultdict(int)
                for line in res.stdout.splitlines():
                    p = line.split("\t", 7)
                    if len(p) < 6:
                        continue
                    entry = sr_bisect.get(p[2])
                    if entry is None:
                        continue
                    bp_keys, bp_items = entry
                    pos = int(p[3])
                    flag = int(p[1])
                    cigar = p[5]
                    is_disc = (flag & 2) == 0
                    end_pos = pos + 150
                    l_ok = r_ok = False
                    if "S" in cigar:
                        ops = CIGAR_RE.findall(cigar)
                        if ops:
                            l_ok = ops[0][1] == "S" and int(ops[0][0]) >= 8
                            r_ok = ops[-1][1] == "S" and int(ops[-1][0]) >= 8
                            end_pos = pos + sum(int(n) for n, op in ops if op in ("M", "D", "N", "=", "X"))
                    lo = bisect.bisect_left(bp_keys, pos - 25)
                    hi = bisect.bisect_right(bp_keys, end_pos + 25)
                    for j in range(lo, hi):
                        bp_pos, sv_idx = bp_items[j]
                        sr_tot[sv_idx] += 1
                        if is_disc or (l_ok and abs(pos - bp_pos) <= 25) or (r_ok and abs(end_pos - bp_pos) <= 25):
                            sr_hit[sv_idx] += 1
                for sv_idx, tot in sr_tot.items():
                    out[sv_idx] = float(sr_hit.get(sv_idx, 0)) / float(max(1, tot))

            if rat_bed is not None:
                res = subprocess.run(
                    ["samtools", "view", "-F", "3844", "-M", "-L", str(rat_bed), "--input-fmt-option", "required_fields=14", "--input-fmt-option", "no_ref=1", cram_arg],
                    env=env, capture_output=True, text=True, timeout=60,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"ratio rc={res.returncode}")
                rcnt: dict[tuple[int, int], int] = collections.defaultdict(int)
                for line in res.stdout.splitlines():
                    p = line.split("\t", 4)
                    if len(p) < 4:
                        continue
                    entry = rat_bisect.get(p[2])
                    if entry is None:
                        continue
                    starts, meta = entry
                    pos = int(p[3])
                    lo = bisect.bisect_left(starts, pos - 10005)
                    hi = bisect.bisect_right(starts, pos)
                    for j in range(lo, hi):
                        w_end, sv_idx, slot = meta[j]
                        if pos < w_end:
                            rcnt[(sv_idx, slot)] += 1
                for sv_idx, (l_sv, l_fl, l_fr) in rat_lens.items():
                    d_sv = rcnt.get((sv_idx, 0), 0) / float(max(1, l_sv))
                    d_flank = 0.5 * (rcnt.get((sv_idx, 1), 0) / float(max(1, l_fl)) + rcnt.get((sv_idx, 2), 0) / float(max(1, l_fr)))
                    if d_flank > 0.002:
                        out[sv_idx] = d_sv / d_flank
            return True, out.astype(np.float16)
        except Exception:
            if attempt == 0:
                tok_mgr.invalidate(env.get("GCS_OAUTH_TOKEN", ""))
                env["GCS_OAUTH_TOKEN"] = tok_mgr.get()
                time.sleep(0.5)
    return False, out.astype(np.float16)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 remote CRAM streaming worker for top winning SVs.")
    parser.add_argument("--shard-tsv", required=True)
    parser.add_argument("--targets-tsv", required=True)
    parser.add_argument("--user-project", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    work_dir = Path("/tmp/p5_remote_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    n_svs, sr_bed, rat_bed, sr_bisect, rat_bisect, rat_lens = load_targets_and_beds(Path(args.targets_tsv), work_dir)

    samples: list[tuple[str, str, str]] = []
    with open(args.shard_tsv) as fh:
        hdr = fh.readline().rstrip("\r\n").split("\t")
        idx = {c: i for i, c in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\r\n").split("\t")
            if len(p) >= 3:
                samples.append((p[idx["person_id"]], p[idx["cram_uri"]], p[idx["cram_index_uri"]]))

    n_samp = len(samples)
    print(f"[Phase5 Worker] Streaming {n_svs} target SVs across {n_samp:,} CRAMs ({args.workers} threads)...", flush=True)
    tok_mgr = MetadataTokenManager()
    mat = np.full((n_samp, n_svs), np.nan, dtype=np.float16)
    ok_flags = np.zeros(n_samp, dtype=np.uint8)
    pids = np.array([s[0] for s in samples], dtype=str)

    done = 0
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                score_remote_cram, s[1], s[2], n_svs, sr_bed, rat_bed, sr_bisect, rat_bisect, rat_lens, args.user_project, tok_mgr
            ): i
            for i, s in enumerate(samples)
        }
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            ok, vec = fut.result()
            if ok:
                mat[i] = vec
                ok_flags[i] = 1
                ok_n += 1
            done += 1
            if done % 500 == 0 or done == n_samp:
                el = time.time() - t0
                print(f"  [Phase5 Worker] {done:,}/{n_samp:,} done (ok={ok_n:,}, {done / max(el, 0.1):.1f} CRAM/s)", flush=True)

    np.savez_compressed(args.out_npz, person_ids=pids, ok=ok_flags, scores=mat)
    print(f"[Phase5 Worker] Saved {args.out_npz} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
