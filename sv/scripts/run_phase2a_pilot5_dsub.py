"""Phase 2A: Launch the 5-sample Manta + CNVpytor pilot via dsub (google-batch, preemptible).

Uses the 5 pure hEDS cases from data_pure_heds_sv/phase2a_pilot5_cases.tsv (all of which overlap
AoU_srWGS_SV.v9 so we can measure exact concordance against GATK-SV as well as exact per-CRAM
wall-clock runtime and GCP Batch cost before launching Phase 2B).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import DEFAULT_GCP_PROJECT

DEFAULT_REF_FASTA = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta"
DEFAULT_REF_FAI = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai"
DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5"
DEFAULT_MANTA_IMAGE = "quay.io/biocontainers/manta:1.6.0--h9ee0642_2"
DEFAULT_CNVPYTOR_IMAGE = "python:3.11-slim"


def build_and_upload_call_regions_bed(fai_local: Path, gcs_dest_dir: str, gcp_project: str, work_dir: Path) -> tuple[str, str]:
    """Create bgzipped + tabix-indexed BED for primary chromosomes chr1..chr22 and chrX."""
    want = {f"chr{i}" for i in range(1, 23)} | {"chrX"}
    bed = work_dir / "primary_chr1_22_X.bed"
    rows: list[tuple[str, int]] = []
    for line in fai_local.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0] in want:
            rows.append((parts[0], int(parts[1])))
    with bed.open("w") as fh:
        for chrom, length in rows:
            fh.write(f"{chrom}\t0\t{length}\n")

    bed_gz = work_dir / "primary_chr1_22_X.bed.gz"
    subprocess.run(["bgzip", "-f", "-c", str(bed)], check=True, stdout=bed_gz.open("wb"))
    subprocess.run(["tabix", "-f", "-p", "bed", str(bed_gz)], check=True)

    bed_gz_gcs = f"{gcs_dest_dir}/ref/primary_chr1_22_X.bed.gz"
    bed_tbi_gcs = f"{gcs_dest_dir}/ref/primary_chr1_22_X.bed.gz.tbi"
    subprocess.run(["gsutil", "-u", gcp_project, "cp", str(bed_gz), bed_gz_gcs], check=True)
    subprocess.run(["gsutil", "-u", gcp_project, "cp", f"{bed_gz}.tbi", bed_tbi_gcs], check=True)
    print(f"[Ref] Uploaded primary chr1-22+chrX callRegions BED ({len(rows)} contigs) -> {bed_gz_gcs}", flush=True)
    return bed_gz_gcs, bed_tbi_gcs


def get_pet_service_account() -> str:
    res = subprocess.run(
        ["gcloud", "config", "get-value", "account"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def resolve_manta_image() -> str:
    """Query quay.io for a valid manta 1.6.0 biocontainer tag."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen("https://quay.io/api/v1/repository/biocontainers/manta/tag/?limit=20", timeout=15) as resp:
            data = json.loads(resp.read().decode())
        for t in data.get("tags", []):
            name = t.get("name", "")
            if name.startswith("1.6.0"):
                img = f"quay.io/biocontainers/manta:{name}"
                print(f"[Image] Resolved Manta image: {img}", flush=True)
                return img
    except Exception as exc:
        print(f"[Image] Warning querying quay.io ({exc}); using default {DEFAULT_MANTA_IMAGE}", flush=True)
    return DEFAULT_MANTA_IMAGE


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Phase 2A 5-sample Manta + CNVpytor pilot via dsub.")
    parser.add_argument("--pilot-tsv", default="data_pure_heds_sv/phase2a_pilot5_cases.tsv")
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--network", default="network")
    parser.add_argument("--subnetwork", default="subnetwork")
    parser.add_argument("--machine-type", default="n2-standard-4")
    parser.add_argument("--disk-size", type=int, default=100)
    parser.add_argument("--fai-local", default="/tmp/ref_hg38/Homo_sapiens_assembly38.fasta.fai")
    parser.add_argument("--run-cnvpytor", action="store_true", default=True)
    parser.add_argument("--wait", action="store_true", help="Wait for dsub jobs to finish.")
    args = parser.parse_args()

    import pandas as pd

    work_dir = Path("/tmp/phase2a_pilot5_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    fai_path = Path(args.fai_local)
    if not fai_path.exists():
        fai_path = work_dir / "Homo_sapiens_assembly38.fasta.fai"
        subprocess.run(["gsutil", "-u", args.gcp_project, "cp", DEFAULT_REF_FAI, str(fai_path)], check=True)

    bed_gz_gcs, bed_tbi_gcs = build_and_upload_call_regions_bed(fai_path, args.out_gcs_prefix, args.gcp_project, work_dir)
    sa = get_pet_service_account()
    manta_img = resolve_manta_image()
    print(f"[Config] Project={args.gcp_project}, Region={args.region}, SA={sa}", flush=True)

    pilot_df = pd.read_csv(args.pilot_tsv, sep="\t")
    pilot_df["person_id"] = pilot_df["person_id"].astype(str)
    print(f"[Pilot] Loaded {len(pilot_df)} pilot samples from {args.pilot_tsv}", flush=True)

    # 1. Build Manta dsub tasks TSV
    manta_tasks = work_dir / "manta_pilot5_tasks.tsv"
    m_rows = []
    for idx, r in pilot_df.iterrows():
        tag = f"pilot_{idx + 1}"
        m_rows.append(
            {
                "--env SAMPLE_TAG": tag,
                "--input CRAM": r["cram_uri"],
                "--input CRAI": r["cram_index_uri"],
                "--input REF_FASTA": DEFAULT_REF_FASTA,
                "--input REF_FAI": DEFAULT_REF_FAI,
                "--input CALL_BED": bed_gz_gcs,
                "--input CALL_TBI": bed_tbi_gcs,
                "--output OUT_VCF": f"{args.out_gcs_prefix}/manta/{tag}.diploidSV.vcf.gz",
                "--output OUT_TBI": f"{args.out_gcs_prefix}/manta/{tag}.diploidSV.vcf.gz.tbi",
                "--output OUT_TIMING": f"{args.out_gcs_prefix}/manta/{tag}.timing.txt",
            }
        )
    pd.DataFrame(m_rows).to_csv(manta_tasks, sep="\t", index=False)

    manta_script = work_dir / "run_manta_task.sh"
    manta_script.write_text(
        """#!/bin/bash
set -euo pipefail
T0=$(date +%s)
echo "[Manta] Start ${SAMPLE_TAG} at $(date -u)"
mkdir -p /tmp/manta_run
# Ensure CRAI sits next to CRAM with expected name
if [ "${CRAI}" != "${CRAM}.crai" ]; then
  ln -sf "${CRAI}" "${CRAM}.crai"
fi
if [ "${REF_FAI}" != "${REF_FASTA}.fai" ]; then
  ln -sf "${REF_FAI}" "${REF_FASTA}.fai"
fi
if [ "${CALL_TBI}" != "${CALL_BED}.tbi" ]; then
  ln -sf "${CALL_TBI}" "${CALL_BED}.tbi"
fi
configManta.py \
  --bam "${CRAM}" \
  --referenceFasta "${REF_FASTA}" \
  --callRegions "${CALL_BED}" \
  --runDir /tmp/manta_run
/tmp/manta_run/runWorkflow.py -m local -j 4
cp /tmp/manta_run/results/variants/diploidSV.vcf.gz "${OUT_VCF}"
cp /tmp/manta_run/results/variants/diploidSV.vcf.gz.tbi "${OUT_TBI}"
T1=$(date +%s)
ELAPSED=$((T1 - T0))
echo "sample_tag=${SAMPLE_TAG} elapsed_sec=${ELAPSED}" > "${OUT_TIMING}"
echo "[Manta] Done ${SAMPLE_TAG} in ${ELAPSED}s"
"""
    )

    dsub_cmd = [
        "dsub",
        "--provider", "google-batch",
        "--project", args.gcp_project,
        "--regions", args.region,
        "--network", args.network,
        "--subnetwork", args.subnetwork,
        "--use-private-address",
        "--service-account", sa,
        "--preemptible",
        "--machine-type", args.machine_type,
        "--disk-size", str(args.disk_size),
        "--boot-disk-size", "30",
        "--image", manta_img,
        "--logging", f"{args.out_gcs_prefix}/logs/manta/",
        "--name", "phase2a-manta-pilot5",
        "--tasks", str(manta_tasks),
        "--script", str(manta_script),
    ]
    if args.wait:
        dsub_cmd.append("--wait")
    print("[Manta] Launching dsub command:", " ".join(dsub_cmd), flush=True)
    res_m = subprocess.run(dsub_cmd, check=True, capture_output=True, text=True)
    print(res_m.stdout, flush=True)
    if res_m.stderr:
        print(res_m.stderr, flush=True)

    # 2. Build & launch CNVpytor dsub tasks TSV
    if args.run_cnvpytor:
        pytor_tasks = work_dir / "cnvpytor_pilot5_tasks.tsv"
        p_rows = []
        for idx, r in pilot_df.iterrows():
            tag = f"pilot_{idx + 1}"
            p_rows.append(
                {
                    "--env SAMPLE_TAG": tag,
                    "--input CRAM": r["cram_uri"],
                    "--input CRAI": r["cram_index_uri"],
                    "--input REF_FASTA": DEFAULT_REF_FASTA,
                    "--input REF_FAI": DEFAULT_REF_FAI,
                    "--output OUT_1KB": f"{args.out_gcs_prefix}/cnvpytor/{tag}.calls_1kb.tsv",
                    "--output OUT_10KB": f"{args.out_gcs_prefix}/cnvpytor/{tag}.calls_10kb.tsv",
                    "--output OUT_TIMING": f"{args.out_gcs_prefix}/cnvpytor/{tag}.timing.txt",
                }
            )
        pd.DataFrame(p_rows).to_csv(pytor_tasks, sep="\t", index=False)

        pytor_script = work_dir / "run_cnvpytor_task.sh"
        pytor_script.write_text(
            """#!/bin/bash
set -euo pipefail
T0=$(date +%s)
echo "[CNVpytor] Start ${SAMPLE_TAG} at $(date -u)"
pip install --no-cache-dir -q cnvpytor==1.3.2
if [ "${CRAI}" != "${CRAM}.crai" ]; then
  ln -sf "${CRAI}" "${CRAM}.crai"
fi
if [ "${REF_FAI}" != "${REF_FASTA}.fai" ]; then
  ln -sf "${REF_FAI}" "${REF_FASTA}.fai"
fi
CHROMS="chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 chr22 chrX"
cnvpytor -root /tmp/sample.pytor -rd "${CRAM}" -T "${REF_FASTA}" -chrom ${CHROMS} -j 4
cnvpytor -root /tmp/sample.pytor -his 1000 10000 -j 4
cnvpytor -root /tmp/sample.pytor -partition 1000 10000 -j 4
cnvpytor -root /tmp/sample.pytor -call 1000 > "${OUT_1KB}"
cnvpytor -root /tmp/sample.pytor -call 10000 > "${OUT_10KB}"
T1=$(date +%s)
ELAPSED=$((T1 - T0))
echo "sample_tag=${SAMPLE_TAG} elapsed_sec=${ELAPSED}" > "${OUT_TIMING}"
echo "[CNVpytor] Done ${SAMPLE_TAG} in ${ELAPSED}s"
"""
        )

        dsub_p_cmd = [
            "dsub",
            "--provider", "google-batch",
            "--project", args.gcp_project,
            "--regions", args.region,
            "--network", args.network,
            "--subnetwork", args.subnetwork,
            "--use-private-address",
            "--service-account", sa,
            "--preemptible",
            "--machine-type", args.machine_type,
            "--disk-size", str(args.disk_size),
            "--boot-disk-size", "30",
            "--image", DEFAULT_CNVPYTOR_IMAGE,
            "--logging", f"{args.out_gcs_prefix}/logs/cnvpytor/",
            "--name", "phase2a-cnvpytor-pilot5",
            "--tasks", str(pytor_tasks),
            "--script", str(pytor_script),
        ]
        if args.wait:
            dsub_p_cmd.append("--wait")
        print("[CNVpytor] Launching dsub command:", " ".join(dsub_p_cmd), flush=True)
        res_p = subprocess.run(dsub_p_cmd, check=True, capture_output=True, text=True)
        print(res_p.stdout, flush=True)
        if res_p.stderr:
            print(res_p.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
