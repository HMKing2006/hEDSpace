"""Phase 5 launcher: shard all ~462,609 clean controls + 547 pure cases across 50 preemptible Cloud Batch workers."""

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

DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase5"
DEFAULT_IMAGE = "us.gcr.io/broad-dsde-methods/gatk-sv/sv-pipeline:2024-10-25-v0.29-beta-5ea22a52"


def get_pet_service_account() -> str:
    res = subprocess.run(["gcloud", "config", "get-value", "account"], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def list_existing_gcs_basenames(gcs_dir: str, gcp_project: str) -> set[str]:
    res = subprocess.run(["gsutil", "-u", gcp_project, "ls", f"{gcs_dir.rstrip('/')}/"], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {Path(ln.strip()).name for ln in res.stdout.splitlines() if ln.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Phase 5 direct full 462,609-control CRAM extrapolation.")
    parser.add_argument("--nat-parquet", default="data_pure_heds_sv/manifest_pure_natural.parquet")
    parser.add_argument("--targets-tsv", default="data_pure_heds_sv/phase5_target_svs.tsv")
    parser.add_argument("--worker-script", default="sv/scripts/phase5_463k_worker.py")
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--n-shards", type=int, default=50)
    parser.add_argument("--machine-type", default="n2-standard-4")
    parser.add_argument("--workers-per-vm", type=int, default=16)
    parser.add_argument("--retries", type=int, default=0)
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    work_dir = Path("/tmp/phase5_dsub_work")
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    worker_gcs = f"{args.out_gcs_prefix}/code/phase5_463k_worker.py"
    targets_gcs = f"{args.out_gcs_prefix}/targets/phase5_target_svs.tsv"
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.worker_script, worker_gcs], check=True)
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.targets_tsv, targets_gcs], check=True)

    df = pd.read_parquet(args.nat_parquet, columns=["person_id", "is_heds_case", "cram_uri", "cram_index_uri"])
    df["person_id"] = df["person_id"].astype(str)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"[Phase 5] Loaded full natural-prevalence cohort: N={len(df):,} (cases={int((df['is_heds_case']==1).sum())})", flush=True)

    existing = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/npz_462k", args.gcp_project)
    splits = np.array_split(df[["person_id", "cram_uri", "cram_index_uri"]], args.n_shards)
    shard_specs = []
    for idx, part in enumerate(splits, start=1):
        tag = f"shard_{idx:03d}"
        out_name = f"{tag}.npz"
        if out_name in existing:
            continue
        sh_path = shards_dir / f"{tag}.tsv"
        part.to_csv(sh_path, sep="\t", index=False)
        shard_specs.append((tag, f"{args.out_gcs_prefix}/shards/{tag}.tsv", f"{args.out_gcs_prefix}/npz_462k/{out_name}"))

    if shard_specs:
        subprocess.run(
            ["gsutil", "-u", args.gcp_project, "-m", "cp", str(shards_dir) + "/shard_*.tsv", f"{args.out_gcs_prefix}/shards/"],
            check=True,
        )
    print(f"[Phase 5] Pending shards: {len(shard_specs)} / {args.n_shards} (already done: {args.n_shards - len(shard_specs)})", flush=True)
    if not shard_specs:
        return 0

    tasks_tsv = work_dir / "phase5_tasks.tsv"
    t_rows = [
        {
            "--env SHARD_TAG": tag,
            "--env USER_PROJECT": args.gcp_project,
            "--input SHARD_TSV": sh_gcs,
            "--input TARGETS_TSV": targets_gcs,
            "--input WORKER_PY": worker_gcs,
            "--output OUT_NPZ": out_npz,
        }
        for tag, sh_gcs, out_npz in shard_specs
    ]
    pd.DataFrame(t_rows).to_csv(tasks_tsv, sep="\t", index=False)

    runner_sh = work_dir / "run_phase5_shard.sh"
    runner_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail
export PATH="/opt/samtools/bin:/opt/conda/envs/gatk-sv/bin:$PATH"
echo "[Phase5] Start ${{SHARD_TAG}} at $(date -u)"
python3 "${{WORKER_PY}}" \
  --shard-tsv "${{SHARD_TSV}}" \
  --targets-tsv "${{TARGETS_TSV}}" \
  --user-project "${{USER_PROJECT}}" \
  --workers {args.workers_per_vm} \
  --out-npz "${{OUT_NPZ}}"
echo "[Phase5] Done ${{SHARD_TAG}} at $(date -u)"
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
        "--disk-size", "40",
        "--boot-disk-size", "40",
        "--image", DEFAULT_IMAGE,
        "--logging", f"{args.out_gcs_prefix}/logs/",
        "--name", "p5-extrap-462k",
        "--tasks", str(tasks_tsv),
        "--script", str(runner_sh),
    ]
    if args.retries > 0:
        cmd.append("--wait")
    print(f"[Phase 5] Submitting {len(shard_specs)} Cloud Batch shards...", flush=True)
    subprocess.run(cmd, check=True)
    print("[Phase 5] Submission complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
