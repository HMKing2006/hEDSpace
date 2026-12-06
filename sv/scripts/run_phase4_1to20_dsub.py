"""Phase 4 launcher: shard all 11,487 1:20 matched CRAMs (547 cases + 10,940 controls) across Cloud Batch workers."""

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

DEFAULT_REF_FASTA = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta"
DEFAULT_REF_FAI = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai"
DEFAULT_WHEELS_TAR = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/cnvpytor_wheels.tar.gz"
DEFAULT_SV_MAP_GCS = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase3/phase3_sv_signature_map.tsv"
DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase4"
DEFAULT_IMAGE = "mirror.gcr.io/library/python:3.11-slim"


def get_pet_service_account() -> str:
    res = subprocess.run(["gcloud", "config", "get-value", "account"], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def list_existing_gcs_basenames(gcs_dir: str, gcp_project: str) -> set[str]:
    res = subprocess.run(["gsutil", "-u", gcp_project, "ls", f"{gcs_dir.rstrip('/')}/"], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {Path(ln.strip()).name for ln in res.stdout.splitlines() if ln.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Phase 4 1:20 CRAM genotyping across Cloud Batch shards.")
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--worker-script", default="sv/scripts/phase4_cram_worker.py")
    parser.add_argument("--sv-map-gcs", default=DEFAULT_SV_MAP_GCS)
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--n-shards", type=int, default=100)
    parser.add_argument("--machine-type", default="n2-standard-4")
    parser.add_argument("--disk-size", type=int, default=120)
    parser.add_argument("--workers-per-vm", type=int, default=2)
    parser.add_argument("--pilot-only", action="store_true", help="Submit only shard 1 (first 2 samples) for a 2-min sanity test.")
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    work_dir = Path("/tmp/phase4_dsub_work")
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Upload worker script to GCS
    worker_gcs = f"{args.out_gcs_prefix}/code/phase4_cram_worker.py"
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.worker_script, worker_gcs], check=True)

    df = pd.read_parquet(args.matched_parquet)
    df["person_id"] = df["person_id"].astype(str)
    # Shuffle deterministically so cases and controls are evenly distributed across shards
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"[Phase 4] Loaded 1:20 matched cohort: N={len(df)} (cases={int((df['is_heds_case']==1).sum())})", flush=True)

    if args.pilot_only:
        sh_path = shards_dir / "shard_pilot.tsv"
        df.head(2)[["person_id", "cram_uri", "cram_index_uri"]].to_csv(sh_path, sep="\t", index=False)
        sh_gcs = f"{args.out_gcs_prefix}/shards/shard_pilot.tsv"
        subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(sh_path), sh_gcs], check=True)
        shard_specs = [("pilot", sh_gcs, f"{args.out_gcs_prefix}/npz/shard_pilot.npz")]
    else:
        existing = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/npz", args.gcp_project)
        splits = np.array_split(df[["person_id", "cram_uri", "cram_index_uri"]], args.n_shards)
        shard_specs = []
        for idx, part in enumerate(splits, start=1):
            tag = f"shard_{idx:03d}"
            out_name = f"{tag}.npz"
            if out_name in existing:
                continue
            sh_path = shards_dir / f"{tag}.tsv"
            part.to_csv(sh_path, sep="\t", index=False)
            shard_specs.append((tag, f"{args.out_gcs_prefix}/shards/{tag}.tsv", f"{args.out_gcs_prefix}/npz/{out_name}"))
        if shard_specs:
            subprocess.run(
                ["gsutil", "-u", args.gcp_project, "-m", "cp", str(shards_dir) + "/shard_*.tsv", f"{args.out_gcs_prefix}/shards/"],
                check=True,
            )
        print(f"[Phase 4] Pending shards: {len(shard_specs)} / {args.n_shards} (already done: {args.n_shards - len(shard_specs)})", flush=True)

    if not shard_specs:
        print("[Phase 4] All shards already completed!", flush=True)
        return 0

    tasks_tsv = work_dir / "phase4_tasks.tsv"
    t_rows = [
        {
            "--env SHARD_TAG": tag,
            "--env USER_PROJECT": args.gcp_project,
            "--input SHARD_TSV": sh_gcs,
            "--input SV_MAP_TSV": args.sv_map_gcs,
            "--input WORKER_PY": worker_gcs,
            "--input REF_FASTA": DEFAULT_REF_FASTA,
            "--input REF_FAI": DEFAULT_REF_FAI,
            "--input WHEELS_TAR": DEFAULT_WHEELS_TAR,
            "--output OUT_NPZ": out_npz,
        }
        for tag, sh_gcs, out_npz in shard_specs
    ]
    pd.DataFrame(t_rows).to_csv(tasks_tsv, sep="\t", index=False)

    runner_sh = work_dir / "run_phase4_shard.sh"
    runner_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail
echo "[Phase4] Start ${{SHARD_TAG}} at $(date -u)"
mkdir -p /tmp/wheels
tar -xzf "${{WHEELS_TAR}}" -C /tmp/wheels --strip-components=1 2>/dev/null || tar -xzf "${{WHEELS_TAR}}" -C /tmp/wheels
WHEEL_DIR=/tmp/wheels
[ -d /tmp/wheels/cnvpytor_wheels ] && WHEEL_DIR=/tmp/wheels/cnvpytor_wheels
pip install --no-cache-dir --no-index --find-links="${{WHEEL_DIR}}" -q pysam "numpy<2" requests
[ "${{REF_FAI}}" != "${{REF_FASTA}}.fai" ] && ln -sf "${{REF_FAI}}" "${{REF_FASTA}}.fai"
python3 "${{WORKER_PY}}" \
  --shard-tsv "${{SHARD_TSV}}" \
  --sv-map-tsv "${{SV_MAP_TSV}}" \
  --ref-fasta "${{REF_FASTA}}" \
  --user-project "${{USER_PROJECT}}" \
  --workers {args.workers_per_vm} \
  --out-npz "${{OUT_NPZ}}"
echo "[Phase4] Done ${{SHARD_TAG}} at $(date -u)"
"""
    )

    sa = get_pet_service_account()
    job_name = "p4-cram-pilot" if args.pilot_only else "p4-cram-1to20"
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
        "--machine-type", args.machine_type,
        "--disk-size", str(args.disk_size),
        "--boot-disk-size", "30",
        "--image", DEFAULT_IMAGE,
        "--logging", f"{args.out_gcs_prefix}/logs/",
        "--name", job_name,
        "--tasks", str(tasks_tsv),
        "--script", str(runner_sh),
    ]
    print(f"[Phase 4] Submitting {len(shard_specs)} Cloud Batch shard(s) ({job_name})...", flush=True)
    subprocess.run(cmd, check=True)
    print("[Phase 4] Submission complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
