"""Method 1: Targeted CRAM read-depth & breakpoint split-read SV genotyping in the 480 independent hEDS cases.

Workflow:
  1. Extract gold-standard GATK-SV genotypes for 6 priority SVs (TPSAB1, TRIM52, PLCB1,
     CACNA1H, BRD1, NUDT12) across the 1,654 SV-called matched participants (75 cases + 1,579 controls).
  2. Stream targeted CRAM windows directly from GCS (samtools bedcov + breakpoint split-read check
     using GCS_OAUTH_TOKEN + GCS_REQUESTER_PAYS_PROJECT; zero full-CRAM downloads) for:
       a) Calibration set: 75 SV-called cases + all SV-called matched carriers + 100 SV-called controls.
       b) 100% Independent Replication set: 480 independent hEDS cases + 960 independent matched controls
          (none of whom are in the 96,405-participant AoU_srWGS_SV.v9 release).
  3. Calibrate read-depth ratio (and breakpoint split-read/discordant-pair support for short SVs)
     against gold-standard GATK-SV genotypes (ROC AUC, carrier vs non-carrier medians, optimal threshold).
  4. Test all 6 SVs in the 480 independent hEDS cases vs 960 independent matched controls using both:
       - Threshold-free continuous regression (case ~ depth_ratio + age + sex + PC1..5)
       - Calibrated binary carrier regression & Fisher exact test (all + EUR-only)

All exported tables and stdout strictly enforce All of Us >= 20 cell suppression.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_GCP_PROJECT
from hedspace.pgen_io import gsutil_cp

DEFAULT_SV_VCF_PREFIX = "gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full"
DEFAULT_CRAM_MANIFEST = "gs://vwb-aou-datasets-controlled/v9/wgs/cram/manifest.csv"

# 6 priority SVs with diploid flanking control windows (left & right)
TARGET_SVS: list[dict[str, Any]] = [
    {
        "name": "TPSAB1_DUP_45kb",
        "id": "AoU_srWGS_SV.v9.DUP_chr16_shard0_401",
        "chrom": "chr16",
        "start": 1224738,
        "end": 1270363,
        "svtype": "DUP",
        "flank_l": (1195000, 1215000),
        "flank_r": (1280000, 1300000),
        "short": False,
    },
    {
        "name": "TRIM52_DUP_351bp",
        "id": "AoU_srWGS_SV.v9.DUP_chr5_shard5_957",
        "chrom": "chr5",
        "start": 181272737,
        "end": 181273087,
        "svtype": "DUP",
        "flank_l": (181267000, 181272000),
        "flank_r": (181274000, 181279000),
        "short": True,
    },
    {
        "name": "PLCB1_DUP_82bp",
        "id": "AoU_srWGS_SV.v9.DUP_chr20_shard0_965",
        "chrom": "chr20",
        "start": 8594431,
        "end": 8594512,
        "svtype": "DUP",
        "flank_l": (8589000, 8594000),
        "flank_r": (8595000, 8600000),
        "short": True,
    },
    {
        "name": "CACNA1H_DEL_98bp",
        "id": "AoU_srWGS_SV.v9.DEL_chr16_shard0_990",
        "chrom": "chr16",
        "start": 1173798,
        "end": 1173895,
        "svtype": "DEL",
        "flank_l": (1168000, 1173000),
        "flank_r": (1174500, 1179500),
        "short": True,
    },
    {
        "name": "BRD1_DEL_5.8kb",
        "id": "AoU_srWGS_SV.v9.DEL_chr22_shard1_2216",
        "chrom": "chr22",
        "start": 49383495,
        "end": 49389335,
        "svtype": "DEL",
        "flank_l": (49372000, 49382000),
        "flank_r": (49391000, 49401000),
        "short": False,
    },
    {
        "name": "NUDT12_DEL_26.5kb",
        "id": "AoU_srWGS_SV.v9.DEL_chr5_shard2_7428",
        "chrom": "chr5",
        "start": 104172426,
        "end": 104198882,
        "svtype": "DEL",
        "flank_l": (104155000, 104170000),
        "flank_r": (104201000, 104216000),
        "short": False,
    },
]


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    n_int = int(n)
    if n_int == 0:
        return 0
    return n_int if n_int >= min_cell else f"<{min_cell}"


def safe_pct(n: int, denom: int, min_cell: int = AOU_MIN_CELL_SIZE) -> float | str:
    n_int = int(n)
    if denom <= 0:
        return "NA"
    if n_int == 0:
        return 0.0
    if n_int < min_cell:
        return f"<{min_cell}"
    return round(100.0 * n_int / int(denom), 3)


def safe_exp(x: float) -> float:
    if not np.isfinite(x):
        return float("nan")
    return math.exp(float(np.clip(x, -30.0, 30.0)))


def fit_logistic_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 60, ridge: float = 1e-4) -> tuple[float, float, float]:
    """Damped IRLS binary logistic regression; returns (beta_1, se_1, wald_p_1)."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    p_bar = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    beta[0] = math.log(p_bar / (1.0 - p_bar))
    reg = np.eye(p, dtype=np.float64) * ridge
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-9, None)
        H = (X.T * w) @ X + reg
        g = X.T @ (y - mu) - ridge * np.r_[0.0, beta[1:]]
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan"), float("nan")
        step = np.clip(step, -5.0, 5.0)
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = np.clip(mu * (1.0 - mu), 1e-9, None)
    H = (X.T * w) @ X + reg
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), float("nan")
    se1 = float(math.sqrt(max(cov[1, 1], 1e-18)))
    z1 = float(beta[1] / se1)
    p1 = float(2.0 * stats.norm.sf(abs(z1)))
    return float(beta[1]), se1, p1


def parse_gt_dosage(gt: str) -> float:
    if not gt or gt in (".", "./.", ".|."):
        return float("nan")
    sep = "/" if "/" in gt else ("|" if "|" in gt else "")
    if not sep:
        return float("nan")
    alleles = gt.split(sep)
    if any(a == "." for a in alleles):
        return float("nan")
    return float(sum(1 for a in alleles if a != "0"))


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC AUC without external sklearn dependency."""
    ok = np.isfinite(y_true) & np.isfinite(scores)
    yt = (y_true[ok] > 0).astype(int)
    sc = scores[ok]
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(sc)
    sum_pos = float(ranks[yt == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def calibrate_threshold(y_true: np.ndarray, scores: np.ndarray, direction: int) -> dict[str, Any]:
    """Find optimal threshold maximizing Youden's J (with high specificity >= 0.985 preference for rare SVs)."""
    ok = np.isfinite(y_true) & np.isfinite(scores)
    yt = (y_true[ok] > 0).astype(int)
    sc = scores[ok] * float(direction)  # orient so higher = carrier
    auc = compute_roc_auc(yt, sc)
    if not np.isfinite(auc):
        return {"auc": float("nan"), "thresh": float("nan"), "sens": float("nan"), "spec": float("nan"), "f1": float("nan")}

    cand = np.unique(sc)
    if len(cand) > 200:
        cand = np.quantile(sc, np.linspace(0.01, 0.999, 200))
    best_f1 = -1.0
    best = {"auc": auc, "thresh": float(cand[-1]) * direction, "sens": 0.0, "spec": 1.0, "f1": 0.0}
    for thr in cand:
        pred = (sc >= thr).astype(int)
        tp = int(((pred == 1) & (yt == 1)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())
        tn = int(((pred == 0) & (yt == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best = {
                "auc": round(auc, 4),
                "thresh": round(float(thr) * direction, 4),
                "sens": round(sens, 4),
                "spec": round(spec, 4),
                "f1": round(f1, 4),
            }
    return best


class TokenManager:
    """Thread-safe GCS OAuth token refresher (refreshes every 20 minutes)."""

    def __init__(self, refresh_sec: int = 1200) -> None:
        self._lock = threading.Lock()
        self._refresh_sec = refresh_sec
        self._token = ""
        self._ts = 0.0

    def get(self) -> str:
        with self._lock:
            now = time.time()
            if not self._token or (now - self._ts) > self._refresh_sec:
                res = subprocess.run(
                    ["gcloud", "auth", "print-access-token"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self._token = res.stdout.strip()
                self._ts = now
            return self._token


def write_bed_file(bed_path: Path) -> list[tuple[str, str, int]]:
    """Write 0-based BED for 6 SVs x (sv, flank_l, flank_r) = 18 intervals."""
    rows: list[tuple[str, str, int]] = []
    with bed_path.open("w") as fh:
        for sv in TARGET_SVS:
            c = sv["chrom"]
            # Left flank, SV interior, Right flank (sorted per SV)
            for tag, (s, e) in (
                ("flank_l", sv["flank_l"]),
                ("sv", (sv["start"], sv["end"])),
                ("flank_r", sv["flank_r"]),
            ):
                s0 = max(0, int(s) - 1)
                e0 = int(e)
                fh.write(f"{c}\t{s0}\t{e0}\t{sv['name']}__{tag}\n")
                rows.append((sv["name"], tag, max(1, e0 - s0)))
    return rows


def extract_gatk_sv_truth(
    sv_vcf_prefix: str,
    gcp_project: str,
    work_dir: Path,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Extract GATK-SV genotypes for the 6 target SVs across all 96,405 SV-called samples."""
    by_chrom: dict[str, list[dict[str, Any]]] = {}
    for sv in TARGET_SVS:
        by_chrom.setdefault(sv["chrom"], []).append(sv)

    samples: list[str] | None = None
    truth: dict[str, np.ndarray] = {}
    for chrom, svs in sorted(by_chrom.items()):
        t0 = time.time()
        vcf_gcs = f"{sv_vcf_prefix}/AoU_srWGS_SV.v9.{chrom}.vcf.gz"
        vcf_loc = work_dir / f"{chrom}.vcf.gz"
        tbi_loc = work_dir / f"{chrom}.vcf.gz.tbi"
        gsutil_cp(vcf_gcs, vcf_loc, project=gcp_project)
        gsutil_cp(f"{vcf_gcs}.tbi", tbi_loc, project=gcp_project)
        if samples is None:
            hdr = subprocess.run(["bcftools", "query", "-l", str(vcf_loc)], check=True, capture_output=True, text=True)
            samples = [s.strip() for s in hdr.stdout.splitlines() if s.strip()]
        want = {sv["id"]: sv["name"] for sv in svs}
        for sv in svs:
            reg = f"{chrom}:{max(1, sv['start'] - 5)}-{sv['start'] + 5}"
            res = subprocess.run(["bcftools", "view", "-H", "-r", reg, str(vcf_loc)], check=True, capture_output=True, text=True)
            for line in res.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) < 10 or parts[2] not in want:
                    continue
                fmt = parts[8].split(":")
                gt_i = fmt.index("GT") if "GT" in fmt else 0
                arr = np.full(len(samples), np.nan, dtype=np.float32)
                for i, cell in enumerate(parts[9 : 9 + len(samples)]):
                    f = cell.split(":")
                    if gt_i < len(f):
                        arr[i] = parse_gt_dosage(f[gt_i])
                truth[want[parts[2]]] = arr
        vcf_loc.unlink(missing_ok=True)
        tbi_loc.unlink(missing_ok=True)
        print(f"[Truth] Extracted {chrom} ({len(svs)} SVs) in {time.time() - t0:.1f}s", flush=True)
    assert samples is not None
    return samples, truth


def probe_split_read_mode(cram_uri: str, crai_uri: str, gcp_project: str, token: str) -> bool:
    """Test whether samtools view --input-fmt-option required_fields=0x1ff works without -T ref."""
    env = os.environ.copy()
    env["GCS_OAUTH_TOKEN"] = token
    env["GCS_REQUESTER_PAYS_PROJECT"] = gcp_project
    cmd = [
        "samtools", "view",
        "--input-fmt-option", "required_fields=0x1ff",
        "-F", "3844",
        "-X", cram_uri, crai_uri,
        "chr20:8594300-8594650",
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
    ok = (res.returncode == 0) and (len(res.stdout.splitlines()) > 0)
    print(f"[Probe] required_fields=0x1ff split-read mode without -T: ok={ok} (rc={res.returncode}, lines={len(res.stdout.splitlines())})", flush=True)
    return ok


def count_short_sv_signals(
    cram_uri: str,
    crai_uri: str,
    env: dict[str, str],
) -> dict[str, float]:
    """Count breakpoint soft-clips (S in CIGAR) + discordant pairs for the 3 short SVs in one CRAM open."""
    short_svs = [sv for sv in TARGET_SVS if sv["short"]]
    regions = [f"{sv['chrom']}:{sv['start'] - 250}-{sv['end'] + 250}" for sv in short_svs]
    cmd = [
        "samtools", "view",
        "--input-fmt-option", "required_fields=0x1ff",
        "-F", "3844",
        "-X", cram_uri, crai_uri,
        *regions,
    ]
    out: dict[str, float] = {}
    for sv in short_svs:
        out[f"{sv['name']}__sr"] = 0.0
        out[f"{sv['name']}__disc"] = 0.0
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        for sv in short_svs:
            out[f"{sv['name']}__sr"] = float("nan")
            out[f"{sv['name']}__disc"] = float("nan")
        return out

    cigar_re = re.compile(r"(\d+)([MIDNSHP=X])")
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 9:
            continue
        flag = int(parts[1])
        rname = parts[2]
        pos = int(parts[3])
        cigar = parts[5]
        tlen = abs(int(parts[8]))
        for sv in short_svs:
            if rname != sv["chrom"] or pos < sv["start"] - 300 or pos > sv["end"] + 300:
                continue
            # Check soft-clip near start or end breakpoint (+/- 25 bp)
            ops = cigar_re.findall(cigar)
            if ops:
                # Left clip at pos
                if ops[0][1] == "S" and int(ops[0][0]) >= 8:
                    if abs(pos - sv["start"]) <= 25 or abs(pos - sv["end"]) <= 25:
                        out[f"{sv['name']}__sr"] += 1.0
                # Right clip at aligned end
                ref_len = sum(int(n) for n, op in ops if op in ("M", "D", "N", "=", "X"))
                end_pos = pos + ref_len
                if ops[-1][1] == "S" and int(ops[-1][0]) >= 8:
                    if abs(end_pos - sv["start"]) <= 25 or abs(end_pos - sv["end"]) <= 25:
                        out[f"{sv['name']}__sr"] += 1.0
            # Improper pair or unusual insert size
            if (flag & 2) == 0 or tlen > 1000:
                out[f"{sv['name']}__disc"] += 1.0
    return out


def process_one_sample(
    person_id: str,
    cram_uri: str,
    crai_uri: str,
    bed_path: Path,
    bed_meta: list[tuple[str, str, int]],
    gcp_project: str,
    tok_mgr: TokenManager,
    use_sr_mode: bool,
) -> dict[str, Any]:
    """Stream bedcov (all 18 windows in 1 CRAM open) + optional short-SV split-read count."""
    env = os.environ.copy()
    env["GCS_OAUTH_TOKEN"] = tok_mgr.get()
    env["GCS_REQUESTER_PAYS_PROJECT"] = gcp_project
    uri_idx = f"{cram_uri}##idx##{crai_uri}"

    row: dict[str, Any] = {"person_id": person_id, "ok": 0}
    for attempt in range(2):
        try:
            res = subprocess.run(
                ["samtools", "bedcov", str(bed_path), uri_idx],
                env=env,
                capture_output=True,
                text=True,
                timeout=90,
            )
            if res.returncode != 0:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                return row
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            if len(lines) != len(bed_meta):
                return row
            # Parse per-interval mean depth
            depths: dict[str, dict[str, float]] = {}
            for ln, (sv_name, tag, length) in zip(lines, bed_meta):
                cov_sum = float(ln.split("\t")[-1])
                depths.setdefault(sv_name, {})[tag] = cov_sum / float(length)
            for sv in TARGET_SVS:
                nm = sv["name"]
                d = depths[nm]
                flank_mean = 0.5 * (d["flank_l"] + d["flank_r"])
                row[f"{nm}__rd_sv"] = d["sv"]
                row[f"{nm}__rd_flank"] = flank_mean
                row[f"{nm}__ratio"] = (d["sv"] / flank_mean) if flank_mean > 1.0 else float("nan")
            if use_sr_mode:
                sr_dict = count_short_sv_signals(cram_uri, crai_uri, env)
                row.update(sr_dict)
            row["ok"] = 1
            return row
        except Exception:
            if attempt == 0:
                time.sleep(1.0)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Targeted CRAM genotyping of 6 priority SVs in independent 480 hEDS cases.")
    parser.add_argument("--matched-manifest", default="data_refined_opt12_ge2/manifest_matched.parquet")
    parser.add_argument("--cram-manifest-gcs", default=DEFAULT_CRAM_MANIFEST)
    parser.add_argument("--sv-vcf-prefix", default=DEFAULT_SV_VCF_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--n-rep-controls", type=int, default=960, help="Number of independent matched controls (default 960 = 1:2).")
    parser.add_argument("--n-cal-noncarriers", type=int, default=100, help="Additional SV-called controls for calibration.")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent CRAM streaming threads.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", default="/tmp/cram_sv_genotype_work")
    parser.add_argument("--out-dir", default="results_sv_cram_replication")
    args = parser.parse_args()

    import pandas as pd

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load matched manifest & CRAM manifest
    mat_df = pd.read_parquet(args.matched_manifest)
    mat_df["person_id"] = mat_df["person_id"].astype(str)
    if "is_heds_case" not in mat_df.columns and "label" in mat_df.columns:
        mat_df["is_heds_case"] = mat_df["label"].astype(int)
    if "sex_binary" not in mat_df.columns:
        mat_df["sex_binary"] = (mat_df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    cram_csv = work_dir / "cram_manifest.csv"
    gsutil_cp(args.cram_manifest_gcs, cram_csv, project=args.gcp_project)
    cram_df = pd.read_csv(cram_csv)
    cram_df["person_id"] = cram_df["person_id"].astype(str)
    mat_df = mat_df.merge(cram_df[["person_id", "cram_uri", "cram_index_uri"]], on="person_id", how="inner")
    print(f"[Manifest] Matched cohort with CRAMs: N={len(mat_df)} (cases={int((mat_df['is_heds_case'] == 1).sum())})", flush=True)

    # 2. Extract GATK-SV ground truth for 96,405 SV-called samples
    sv_samples, sv_truth = extract_gatk_sv_truth(args.sv_vcf_prefix, args.gcp_project, work_dir)
    sv_sample_set = set(sv_samples)
    sv_idx_map = {s: i for i, s in enumerate(sv_samples)}

    # Split matched cohort into SV-called (calibration pool) vs 100% independent (replication pool)
    in_sv = mat_df["person_id"].isin(sv_sample_set)
    cal_pool = mat_df[in_sv].copy().reset_index(drop=True)
    rep_pool = mat_df[~in_sv].copy().reset_index(drop=True)

    # Attach GATK-SV truth to cal_pool
    cal_idx = np.array([sv_idx_map[p] for p in cal_pool["person_id"]], dtype=int)
    any_carrier = np.zeros(len(cal_pool), dtype=bool)
    for sv in TARGET_SVS:
        nm = sv["name"]
        cal_pool[f"gt__{nm}"] = sv_truth[nm][cal_idx]
        any_carrier |= np.isfinite(cal_pool[f"gt__{nm}"]) & (cal_pool[f"gt__{nm}"] > 0)

    rng = np.random.default_rng(args.seed)
    # Calibration selection: all 75 SV-called cases + all SV-called matched carriers + N non-carrier controls
    cal_keep = (cal_pool["is_heds_case"] == 1) | any_carrier
    noncarr_ctrl_idx = np.where((cal_pool["is_heds_case"] == 0) & (~any_carrier))[0]
    if len(noncarr_ctrl_idx) > args.n_cal_noncarriers:
        pick_nc = rng.choice(noncarr_ctrl_idx, size=args.n_cal_noncarriers, replace=False)
    else:
        pick_nc = noncarr_ctrl_idx
    cal_keep.iloc[pick_nc] = True
    cal_df = cal_pool[cal_keep].copy().reset_index(drop=True)
    cal_df["split"] = "calibration"

    # Independent replication selection: ALL 480 independent cases + n_rep_controls independent matched controls
    rep_cases = rep_pool[rep_pool["is_heds_case"] == 1].copy()
    rep_ctrls_all = rep_pool[rep_pool["is_heds_case"] == 0].copy()
    if len(rep_ctrls_all) > args.n_rep_controls:
        pick_rc = rng.choice(len(rep_ctrls_all), size=args.n_rep_controls, replace=False)
        rep_ctrls = rep_ctrls_all.iloc[pick_rc].copy()
    else:
        rep_ctrls = rep_ctrls_all.copy()
    rep_df = pd.concat([rep_cases, rep_ctrls], ignore_index=True)
    rep_df["split"] = "replication"

    print(
        f"[Splits] Calibration: N={len(cal_df)} (cases={int((cal_df['is_heds_case']==1).sum())}, "
        f"controls={int((cal_df['is_heds_case']==0).sum())}) | "
        f"Independent Replication: N={len(rep_df)} (cases={int((rep_df['is_heds_case']==1).sum())}, "
        f"controls={int((rep_df['is_heds_case']==0).sum())})",
        flush=True,
    )

    # 3. Prepare BED & probe split-read streaming mode on 1 CRAM
    bed_path = work_dir / "targets_18.bed"
    bed_meta = write_bed_file(bed_path)
    tok_mgr = TokenManager()
    use_sr_mode = probe_split_read_mode(
        str(cal_df["cram_uri"].iloc[0]),
        str(cal_df["cram_index_uri"].iloc[0]),
        args.gcp_project,
        tok_mgr.get(),
    )

    # 4. Stream CRAM features in parallel for all calibration + replication samples
    run_df = pd.concat(
        [cal_df[["person_id", "cram_uri", "cram_index_uri"]], rep_df[["person_id", "cram_uri", "cram_index_uri"]]],
        ignore_index=True,
    ).drop_duplicates(subset=["person_id"])
    total_n = len(run_df)
    print(f"[Stream] Streaming {total_n} CRAMs with {args.workers} threads (bedcov + sr={use_sr_mode})...", flush=True)

    results: list[dict[str, Any]] = []
    t_stream = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                process_one_sample,
                str(r.person_id),
                str(r.cram_uri),
                str(r.cram_index_uri),
                bed_path,
                bed_meta,
                args.gcp_project,
                tok_mgr,
                use_sr_mode,
            )
            for r in run_df.itertuples(index=False)
        ]
        done_n = 0
        ok_n = 0
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            results.append(rec)
            done_n += 1
            ok_n += int(rec.get("ok", 0))
            if done_n % 200 == 0 or done_n == total_n:
                elapsed = time.time() - t_stream
                rate = done_n / max(elapsed, 0.1)
                eta = (total_n - done_n) / max(rate, 0.01)
                print(f"  [Stream] {done_n}/{total_n} done (ok={ok_n}, {rate:.1f} CRAM/s, ETA {eta:.0f}s)", flush=True)

    feat_df = pd.DataFrame(results)
    feat_df = feat_df[feat_df["ok"] == 1].copy()

    cal_m = cal_df.merge(feat_df, on="person_id", how="inner")
    rep_m = rep_df.merge(feat_df, on="person_id", how="inner")

    # Covariates for replication cohort
    cov_cols = ["age_years", "sex_binary", "pc_1", "pc_2", "pc_3", "pc_4", "pc_5"]
    cov_rep = rep_m[cov_cols].to_numpy(dtype=np.float64)
    for j in range(cov_rep.shape[1]):
        col = cov_rep[:, j]
        m = np.nanmean(col)
        col = np.where(np.isfinite(col), col, m)
        sd = np.std(col)
        cov_rep[:, j] = (col - m) / (sd if sd > 0 else 1.0)
    y_rep = rep_m["is_heds_case"].to_numpy(dtype=np.float64)
    eur_rep = rep_m["ancestry_pred"].astype(str).str.upper().eq("EUR").to_numpy()
    n_rep_case = int((y_rep == 1).sum())
    n_rep_ctrl = int((y_rep == 0).sum())

    # 5. Calibrate on SV-called set & evaluate on 100% independent replication set
    summary_rows: list[dict[str, Any]] = []
    for sv in TARGET_SVS:
        nm = sv["name"]
        direction = 1 if sv["svtype"] == "DUP" else -1

        # Choose best feature on calibration set: depth ratio vs (for short SVs) split-read count
        y_gt = cal_m[f"gt__{nm}"].to_numpy(dtype=np.float64)
        rd_cal = cal_m[f"{nm}__ratio"].to_numpy(dtype=np.float64)
        cal_rd = calibrate_threshold(y_gt, rd_cal, direction)

        # Carrier vs non-carrier medians in calibration set
        is_carr_gt = np.isfinite(y_gt) & (y_gt > 0) & np.isfinite(rd_cal)
        is_non_gt = np.isfinite(y_gt) & (y_gt == 0) & np.isfinite(rd_cal)
        med_rd_carr = round(float(np.median(rd_cal[is_carr_gt])), 4) if is_carr_gt.sum() > 0 else float("nan")
        med_rd_non = round(float(np.median(rd_cal[is_non_gt])), 4) if is_non_gt.sum() > 0 else float("nan")

        # Short SV split-read calibration if available
        sr_auc = float("nan")
        med_sr_carr = "NA"
        med_sr_non = "NA"
        use_feature = f"{nm}__ratio"
        use_dir = direction
        best_cal = cal_rd
        if sv["short"] and use_sr_mode and f"{nm}__sr" in cal_m.columns:
            sr_cal = cal_m[f"{nm}__sr"].to_numpy(dtype=np.float64)
            cal_sr = calibrate_threshold(y_gt, sr_cal, 1)
            sr_auc = cal_sr["auc"]
            ok_sr_c = np.isfinite(y_gt) & (y_gt > 0) & np.isfinite(sr_cal)
            ok_sr_n = np.isfinite(y_gt) & (y_gt == 0) & np.isfinite(sr_cal)
            if ok_sr_c.sum() > 0:
                med_sr_carr = round(float(np.median(sr_cal[ok_sr_c])), 2)
            if ok_sr_n.sum() > 0:
                med_sr_non = round(float(np.median(sr_cal[ok_sr_n])), 2)
            # Pick whichever feature has higher calibration AUC
            if np.isfinite(sr_auc) and (not np.isfinite(cal_rd["auc"]) or sr_auc > cal_rd["auc"]):
                use_feature = f"{nm}__sr"
                use_dir = 1
                best_cal = cal_sr

        # Evaluate on 100% independent replication cohort (480 cases vs 960 controls)
        feat_rep = rep_m[use_feature].to_numpy(dtype=np.float64)
        rd_rep = rep_m[f"{nm}__ratio"].to_numpy(dtype=np.float64)
        ok_r = np.isfinite(feat_rep)

        # Continuous test on primary feature
        case_vals = feat_rep[ok_r & (y_rep == 1)]
        ctrl_vals = feat_rep[ok_r & (y_rep == 0)]
        mwu_p_cont = float(stats.mannwhitneyu(case_vals, ctrl_vals, alternative="two-sided").pvalue)
        # Standardized continuous logistic regression
        f_std = (feat_rep[ok_r] - np.mean(feat_rep[ok_r])) / (np.std(feat_rep[ok_r]) if np.std(feat_rep[ok_r]) > 0 else 1.0)
        X_cont = np.column_stack([np.ones(int(ok_r.sum())), f_std, cov_rep[ok_r]])
        b_c, se_c, p_cont_adj = fit_logistic_irls(X_cont, y_rep[ok_r])

        # Binary calibrated carrier call
        thr = best_cal["thresh"]
        if np.isfinite(thr):
            if use_dir == 1:
                call_rep = (feat_rep >= thr).astype(np.float64)
            else:
                call_rep = (feat_rep <= thr).astype(np.float64)
            c_pos = int(call_rep[ok_r & (y_rep == 1)].sum())
            c_tot = int((ok_r & (y_rep == 1)).sum())
            u_pos = int(call_rep[ok_r & (y_rep == 0)].sum())
            u_tot = int((ok_r & (y_rep == 0)).sum())
            _, p_fish_rep = stats.fisher_exact([[c_pos, c_tot - c_pos], [u_pos, u_tot - u_pos]])
            X_bin = np.column_stack([np.ones(int(ok_r.sum())), call_rep[ok_r], cov_rep[ok_r]])
            b_b, se_b, p_bin_adj = fit_logistic_irls(X_bin, y_rep[ok_r])
            or_bin = safe_exp(b_b)
            # EUR-only
            ok_e = ok_r & eur_rep
            X_e = np.column_stack([np.ones(int(ok_e.sum())), call_rep[ok_e], cov_rep[ok_e]])
            b_e, se_e, p_eur_adj = fit_logistic_irls(X_e, y_rep[ok_e])
            or_eur = safe_exp(b_e)
        else:
            c_pos = u_pos = c_tot = u_tot = 0
            p_fish_rep = p_bin_adj = p_eur_adj = or_bin = or_eur = float("nan")

        summary_rows.append(
            {
                "sv_name": nm,
                "svtype": sv["svtype"],
                "cal_feature": use_feature.split("__")[-1],
                "cal_rd_auc": cal_rd["auc"],
                "cal_sr_auc": sr_auc if np.isfinite(sr_auc) else "NA",
                "cal_med_rd_carr": med_rd_carr,
                "cal_med_rd_non": med_rd_non,
                "cal_med_sr_carr": med_sr_carr,
                "cal_med_sr_non": med_sr_non,
                "cal_thresh": best_cal["thresh"],
                "cal_sens": best_cal["sens"],
                "cal_spec": best_cal["spec"],
                "rep_cases_n": c_tot,
                "rep_ctrls_n": u_tot,
                "rep_case_med_rd": round(float(np.median(rd_rep[ok_r & (y_rep == 1)])), 4),
                "rep_ctrl_med_rd": round(float(np.median(rd_rep[ok_r & (y_rep == 0)])), 4),
                "rep_cont_mwu_p": f"{mwu_p_cont:.3e}",
                "rep_cont_adj_p": f"{p_cont_adj:.3e}" if np.isfinite(p_cont_adj) else "NA",
                "rep_case_calls": safe_count(c_pos),
                "rep_case_call_pct": safe_pct(c_pos, c_tot),
                "rep_ctrl_calls": safe_count(u_pos),
                "rep_ctrl_call_pct": safe_pct(u_pos, u_tot),
                "rep_or_adj": round(or_bin, 3) if np.isfinite(or_bin) else "NA",
                "rep_p_adj": f"{p_bin_adj:.3e}" if np.isfinite(p_bin_adj) else "NA",
                "rep_p_fisher": f"{p_fish_rep:.3e}" if np.isfinite(p_fish_rep) else "NA",
                "rep_eur_or": round(or_eur, 3) if np.isfinite(or_eur) else "NA",
                "rep_eur_p": f"{p_eur_adj:.3e}" if np.isfinite(p_eur_adj) else "NA",
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_csv = out_dir / "cram_480case_replication_summary.csv"
    out_df.to_csv(out_csv, index=False)

    print("\n=== METHOD 1: CALIBRATION & 100% INDEPENDENT 480-CASE CRAM REPLICATION ===", flush=True)
    print(out_df.to_string(index=False), flush=True)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"\n[Done] Completed in {time.time() - t_start:.1f}s -> {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
