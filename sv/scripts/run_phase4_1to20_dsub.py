"""Phase 4 launcher: shard 1:5 (or 1:20) matched CRAMs across preemptible n2-standard-8 Cloud Batch workers.

Uses Broad GATK-SV's pre-built GCR image (us.gcr.io/broad-dsde-methods/gatk-sv/sv-base:2024-10-25-v0.29-beta-5ea22a52)
which already includes samtools, gcloud storage cp, python3, and numpy (zero pip install / tarball needed).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import DEFAULT_GCP_PROJECT

DEFAULT_SV_MAP_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase3/phase3_sv_signature_map.tsv"
DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4"
DEFAULT_IMAGE = "us.gcr.io/broad-dsde-methods/gatk-sv/sv-pipeline:2024-10-25-v0.29-beta-5ea22a52"


def get_pet_service_account() -> str:
    res = subprocess.run(["gcloud", "config", "get-value", "account"], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def list_existing_gcs_basenames(gcs_dir: str, gcp_project: str) -> set[str]:
    res = subprocess.run(["gsutil", "-u", gcp_project, "ls", f"{gcs_dir.rstrip('/')}/"], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {Path(ln.strip()).name for ln in res.stdout.splitlines() if ln.strip()}


def stratified_control_subsample(cases_df, ctrls_df, match_ratio: int, seed: int = 42):
    """Subsample up to match_ratio controls per case, stratified by site_id when available."""
    import collections
    import random

    is_df = hasattr(cases_df, "columns") and hasattr(ctrls_df, "columns")
    if len(cases_df) == 0 or len(ctrls_df) == 0 or match_ratio <= 0:
        return ctrls_df.iloc[0:0].copy() if is_df else []

    if is_df:
        import pandas as pd

        if "site_id" not in cases_df.columns or "site_id" not in ctrls_df.columns:
            n_ctrl_want = min(len(ctrls_df), len(cases_df) * match_ratio)
            return ctrls_df.sample(n=n_ctrl_want, random_state=seed) if n_ctrl_want < len(ctrls_df) else ctrls_df.copy()

        site_case_counts = cases_df["site_id"].fillna("UNKNOWN").astype(str).value_counts().to_dict()
        ctrl_sites = ctrls_df["site_id"].fillna("UNKNOWN").astype(str)
        parts = []
        for site in sorted(site_case_counts):
            want = int(site_case_counts[site]) * int(match_ratio)
            grp = ctrls_df[ctrl_sites == site]
            if len(grp) == 0:
                continue
            parts.append(grp.sample(n=want, random_state=seed) if want < len(grp) else grp)
        return pd.concat(parts, ignore_index=True) if parts else ctrls_df.iloc[0:0].copy()

    rng = random.Random(seed)
    if not all("site_id" in r for r in cases_df) or not all("site_id" in r for r in ctrls_df):
        n_ctrl_want = min(len(ctrls_df), len(cases_df) * match_ratio)
        return rng.sample(list(ctrls_df), n_ctrl_want) if n_ctrl_want < len(ctrls_df) else list(ctrls_df)

    case_counts = collections.Counter(str(r.get("site_id") or "UNKNOWN") for r in cases_df)
    by_site: dict[str, list] = collections.defaultdict(list)
    for r in ctrls_df:
        by_site[str(r.get("site_id") or "UNKNOWN")].append(r)
    out = []
    for site in sorted(case_counts):
        want = int(case_counts[site]) * int(match_ratio)
        grp = by_site.get(site, [])
        if not grp:
            continue
        out.extend(rng.sample(grp, want) if want < len(grp) else grp)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch fast Phase 4 CRAM genotyping across Cloud Batch shards.")
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--worker-script", default="sv/scripts/phase4_cram_worker.py")
    parser.add_argument("--sv-map-gcs", default=DEFAULT_SV_MAP_GCS)
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--match-ratio", type=int, default=5, help="Controls per case for Stage 4.1 (default 5 -> 3,282 CRAMs; 20 -> 11,487 CRAMs).")
    parser.add_argument("--n-shards", type=int, default=100)
    parser.add_argument("--machine-type", default="n2-standard-8")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--disk-type", default="pd-ssd")
    parser.add_argument("--disk-size", type=int, default=500)
    parser.add_argument("--retries", type=int, default=0)
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    work_dir = Path("/tmp/phase4_dsub_work")
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    worker_gcs = f"{args.out_gcs_prefix}/code/phase4_cram_worker.py"
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.worker_script, worker_gcs], check=True)

    df = pd.read_parquet(args.matched_parquet)
    df["person_id"] = df["person_id"].astype(str)
    cases = df[df["is_heds_case"] == 1].copy()
    ctrls = stratified_control_subsample(cases, df[df["is_heds_case"] == 0].copy(), args.match_ratio, seed=42)
    run_df = pd.concat([cases, ctrls], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(
        f"[Phase 4] Stage 4.1 cohort (1:{args.match_ratio}): N={len(run_df)} "
        f"(cases={len(cases)}, controls={len(ctrls)}) across {args.n_shards} shards",
        flush=True,
    )

    existing = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/npz_1to{args.match_ratio}", args.gcp_project)
    splits = np.array_split(run_df[["person_id", "cram_uri", "cram_index_uri"]], args.n_shards)
    shard_specs = []
    for idx, part in enumerate(splits, start=1):
        tag = f"shard_{idx:03d}"
        out_name = f"{tag}.npz"
        if out_name in existing:
            continue
        sh_path = shards_dir / f"{tag}.tsv"
        part.to_csv(sh_path, sep="\t", index=False)
        shard_specs.append(
            (tag, f"{args.out_gcs_prefix}/shards_1to{args.match_ratio}/{tag}.tsv", f"{args.out_gcs_prefix}/npz_1to{args.match_ratio}/{out_name}")
        )
    if shard_specs:
        subprocess.run(
            ["gsutil", "-u", args.gcp_project, "-m", "cp", str(shards_dir) + "/shard_*.tsv", f"{args.out_gcs_prefix}/shards_1to{args.match_ratio}/"],
            check=True,
        )
    print(f"[Phase 4] Pending shards: {len(shard_specs)} / {args.n_shards} (already done: {args.n_shards - len(shard_specs)})", flush=True)
    if not shard_specs:
        return 0

    tasks_tsv = work_dir / "phase4_tasks.tsv"
    t_rows = [
        {
            "--env SHARD_TAG": tag,
            "--env USER_PROJECT": args.gcp_project,
            "--input SHARD_TSV": sh_gcs,
            "--input SV_MAP_TSV": args.sv_map_gcs,
            "--input WORKER_PY": worker_gcs,
            "--output OUT_NPZ": out_npz,
        }
        for tag, sh_gcs, out_npz in shard_specs
    ]
    pd.DataFrame(t_rows).to_csv(tasks_tsv, sep="\t", index=False)

    runner_sh = work_dir / "run_phase4_shard.sh"
    runner_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail
export PATH="/opt/samtools/bin:/opt/conda/envs/gatk-sv/bin:$PATH"
mkdir -p /mnt/data/p4_fast_work /mnt/data/tmp
rm -rf /tmp/p4_fast_work && ln -s /mnt/data/p4_fast_work /tmp/p4_fast_work
export TMPDIR=/mnt/data/tmp
echo "[Phase4] Start ${{SHARD_TAG}} at $(date -u) | samtools=$(which samtools)"
python3 "${{WORKER_PY}}" \
  --shard-tsv "${{SHARD_TSV}}" \
  --sv-map-tsv "${{SV_MAP_TSV}}" \
  --user-project "${{USER_PROJECT}}" \
  --threads {args.threads} \
  --out-npz "${{OUT_NPZ}}"
echo "[Phase4] Done ${{SHARD_TAG}} at $(date -u)"
"""
    )

    sa = get_pet_service_account()
    cmd = [
        "dsub",
        "--provider", "google-batch",
        "--project", args.gcp_project,
        "--user-project", args.gcp_project,
        "--location", args.region,
        "--regions", args.region,
        "--network", "global/networks/network",
        "--subnetwork", f"regions/{args.region}/subnetworks/subnetwork",
        "--use-private-address",
        "--service-account", sa,
        "--preemptible",
        "--retries", str(args.retries),
        "--machine-type", args.machine_type,
        "--disk-type", args.disk_type,
        "--disk-size", str(args.disk_size),
        "--boot-disk-size", "40",
        "--image", DEFAULT_IMAGE,
        "--logging", f"{args.out_gcs_prefix}/logs_1to{args.match_ratio}/",
        "--name", f"p4-fast-1to{args.match_ratio}",
        "--tasks", str(tasks_tsv),
        "--script", str(runner_sh),
    ]
    if args.retries > 0:
        cmd.append("--wait")
    print(f"[Phase 4] Submitting {len(shard_specs)} Cloud Batch shards...", flush=True)
    subprocess.run(cmd, check=True)
    print("[Phase 4] Submission complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
