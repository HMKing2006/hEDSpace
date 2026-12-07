"""Phase 2A: Launch the 5-sample Manta + CNVpytor + Dysgu pilot via dsub (google-batch, preemptible).

Uses the 5 pure hEDS cases from data_pure_heds_sv/phase2a_pilot5_cases.tsv (all of which overlap
AoU_srWGS_SV.v9 so we can measure exact concordance against GATK-SV as well as exact per-CRAM
wall-clock runtime and GCP Batch cost before launching Phase 2B).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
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
DEFAULT_MANTA_IMAGE = "us.gcr.io/broad-dsde-methods/gatk-sv/manta:2023-09-14-v0.28.3-beta-3f22f94d"
DEFAULT_CNVPYTOR_IMAGE = "mirror.gcr.io/library/python:3.11-slim"
DEFAULT_DYSGU_IMAGE = "mirror.gcr.io/library/python:3.11"
DEFAULT_CNVPYTOR_WHEELS_TAR = f"{DEFAULT_OUT_PREFIX}/ref/cnvpytor_wheels.tar.gz"
DEFAULT_DYSGU_WHEELS_TAR = f"{DEFAULT_OUT_PREFIX}/ref/dysgu_wheels.tar.gz"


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


def stage_dysgu_wheels_if_needed(gcs_dest_dir: str, gcp_project: str, work_dir: Path, custom_gcs: str = "") -> str:
    """Ensure offline Python 3.11 manylinux wheels for dysgu==1.10.0 exist in GCS for private-IP Batch workers."""
    target_gcs = custom_gcs or f"{gcs_dest_dir}/ref/dysgu_wheels.tar.gz"
    chk = subprocess.run(["gsutil", "-u", gcp_project, "ls", target_gcs], capture_output=True, text=True)
    if chk.returncode == 0:
        print(f"[Wheels] Found existing Dysgu wheel bundle -> {target_gcs}", flush=True)
        return target_gcs

    wl_dir = work_dir / "dysgu_wheels"
    wl_dir.mkdir(parents=True, exist_ok=True)
    print("[Wheels] Downloading offline cp311 manylinux wheels for dysgu==1.10.0...", flush=True)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "download",
            "--python-version", "3.11",
            "--only-binary=:all:",
            "--platform", "manylinux_2_28_x86_64",
            "--platform", "manylinux_2_27_x86_64",
            "--platform", "manylinux_2_17_x86_64",
            "--platform", "manylinux2014_x86_64",
            "--platform", "any",
            "--implementation", "cp",
            "--abi", "cp311",
            "-d", str(wl_dir),
            "dysgu==1.10.0",
        ],
        check=True,
    )
    tar_path = work_dir / "dysgu_wheels.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(wl_dir, arcname="dysgu_wheels")
    subprocess.run(["gsutil", "-u", gcp_project, "cp", str(tar_path), target_gcs], check=True)
    print(f"[Wheels] Uploaded Dysgu wheel bundle -> {target_gcs}", flush=True)
    return target_gcs


def resolve_manta_image() -> str:
    """Return Broad GATK-SV GCR Manta image compatible with private-IP AoU VPC."""
    return DEFAULT_MANTA_IMAGE


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Phase 2A 5-sample Manta + CNVpytor + Dysgu pilot via dsub.")
    parser.add_argument("--pilot-tsv", default="data_pure_heds_sv/phase2a_pilot5_cases.tsv")
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--network", default="network")
    parser.add_argument("--subnetwork", default="subnetwork")
    parser.add_argument("--machine-type", default="n2-standard-4")
    parser.add_argument("--disk-size", type=int, default=100)
    parser.add_argument("--dysgu-disk-size", type=int, default=80)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--fai-local", default="/tmp/ref_hg38/Homo_sapiens_assembly38.fasta.fai")
    parser.add_argument("--cnvpytor-wheels-tar", default=DEFAULT_CNVPYTOR_WHEELS_TAR)
    parser.add_argument("--dysgu-wheels-tar", default="")
    parser.add_argument("--skip-manta", action="store_true")
    parser.add_argument("--skip-cnvpytor", action="store_true")
    parser.add_argument("--skip-dysgu", action="store_true")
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
    network = args.network if "/" in args.network else f"global/networks/{args.network}"
    subnetwork = args.subnetwork if "/" in args.subnetwork else f"regions/{args.region}/subnetworks/{args.subnetwork}"
    print(f"[Config] Project={args.gcp_project}, Region={args.region}, SA={sa}", flush=True)

    pilot_df = pd.read_csv(args.pilot_tsv, sep="\t")
    pilot_df["person_id"] = pilot_df["person_id"].astype(str)
    print(f"[Pilot] Loaded {len(pilot_df)} pilot samples from {args.pilot_tsv}", flush=True)

    # 1. Build & launch Manta dsub tasks
    if not args.skip_manta:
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
export PATH="/usr/local/bin/manta/bin:$PATH"
T0=$(date +%s)
echo "[Manta] Start ${SAMPLE_TAG} at $(date -u)"
mkdir -p /tmp/manta_run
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
            "--user-project", args.gcp_project,
            "--location", args.region,
            "--regions", args.region,
            "--network", network,
            "--subnetwork", subnetwork,
            "--use-private-address",
            "--service-account", sa,
            "--preemptible",
            "--retries", str(args.retries),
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

    # 2. Build & launch CNVpytor dsub tasks
    if not args.skip_cnvpytor:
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
                    "--input WHEELS_TAR": args.cnvpytor_wheels_tar,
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
mkdir -p /tmp/wheels
tar -xzf "${WHEELS_TAR}" -C /tmp/wheels --strip-components=1 2>/dev/null || tar -xzf "${WHEELS_TAR}" -C /tmp/wheels
WHEEL_DIR=/tmp/wheels
[ -d /tmp/wheels/cnvpytor_wheels ] && WHEEL_DIR=/tmp/wheels/cnvpytor_wheels
pip install --no-cache-dir --no-index --find-links="${WHEEL_DIR}" -q cnvpytor==1.3.2 "numpy<2"
PYTOR_DATA=$(python3 -c "import cnvpytor, os; print(os.path.join(os.path.dirname(cnvpytor.__file__), 'data'))")
mkdir -p "${PYTOR_DATA}"
if [ -d "${WHEEL_DIR}/data" ]; then
  cp "${WHEEL_DIR}"/data/*.pytor "${PYTOR_DATA}/"
fi
[ "${CRAI}" != "${CRAM}.crai" ] && ln -sf "${CRAI}" "${CRAM}.crai"
[ "${REF_FAI}" != "${REF_FASTA}.fai" ] && ln -sf "${REF_FAI}" "${REF_FASTA}.fai"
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
            "--user-project", args.gcp_project,
            "--location", args.region,
            "--regions", args.region,
            "--network", network,
            "--subnetwork", subnetwork,
            "--use-private-address",
            "--service-account", sa,
            "--preemptible",
            "--retries", str(args.retries),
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

    # 3. Build & launch Dysgu 1.10.0 pilot5 dsub tasks (fast native CRAM caller replacing Wham)
    if not args.skip_dysgu:
        dysgu_wheels_gcs = stage_dysgu_wheels_if_needed(args.out_gcs_prefix, args.gcp_project, work_dir, args.dysgu_wheels_tar)
        dysgu_tasks = work_dir / "dysgu_pilot5_tasks.tsv"
        d_rows = []
        for idx, r in pilot_df.iterrows():
            tag = f"pilot_{idx + 1}"
            d_rows.append(
                {
                    "--env SAMPLE_TAG": tag,
                    "--input CRAM": r["cram_uri"],
                    "--input CRAI": r["cram_index_uri"],
                    "--input REF_FASTA": DEFAULT_REF_FASTA,
                    "--input REF_FAI": DEFAULT_REF_FAI,
                    "--input CALL_BED": bed_gz_gcs,
                    "--input WHEELS_TAR": dysgu_wheels_gcs,
                    "--output OUT_VCF": f"{args.out_gcs_prefix}/dysgu/{tag}.dysgu.vcf.gz",
                    "--output OUT_TIMING": f"{args.out_gcs_prefix}/dysgu/{tag}.timing.txt",
                }
            )
        pd.DataFrame(d_rows).to_csv(dysgu_tasks, sep="\t", index=False)

        dysgu_script = work_dir / "run_dysgu_task.sh"
        dysgu_script.write_text(
            """#!/bin/bash
set -euo pipefail
T0=$(date +%s)
echo "[Dysgu] Start ${SAMPLE_TAG} at $(date -u)"
mkdir -p /tmp/dysgu_wheels && rm -rf /mnt/data/dysgu_wd
tar -xzf "${WHEELS_TAR}" -C /tmp/dysgu_wheels
WHEEL_DIR=/tmp/dysgu_wheels
if [ -d /tmp/dysgu_wheels/dysgu_wheels ]; then
  WHEEL_DIR=/tmp/dysgu_wheels/dysgu_wheels
fi
pip install --no-cache-dir --no-index --find-links="${WHEEL_DIR}" -q dysgu==1.10.0
if [ "${CRAI}" != "${CRAM}.crai" ]; then
  ln -sf "${CRAI}" "${CRAM}.crai"
fi
if [ "${REF_FAI}" != "${REF_FASTA}.fai" ]; then
  ln -sf "${REF_FAI}" "${REF_FASTA}.fai"
fi
zcat "${CALL_BED}" > /tmp/primary_chr1_22_X.bed
dysgu run -x --mode pe --procs 4 --fragment-gt False --clean --search /tmp/primary_chr1_22_X.bed -o /tmp/dysgu.vcf "${REF_FASTA}" /mnt/data/dysgu_wd "${CRAM}"
gzip -c /tmp/dysgu.vcf > "${OUT_VCF}"
T1=$(date +%s)
ELAPSED=$((T1 - T0))
echo "sample_tag=${SAMPLE_TAG} elapsed_sec=${ELAPSED}" > "${OUT_TIMING}"
echo "[Dysgu] Done ${SAMPLE_TAG} in ${ELAPSED}s"
"""
        )

        dsub_d_cmd = [
            "dsub",
            "--provider", "google-batch",
            "--project", args.gcp_project,
            "--user-project", args.gcp_project,
            "--location", args.region,
            "--regions", args.region,
            "--network", network,
            "--subnetwork", subnetwork,
            "--use-private-address",
            "--service-account", sa,
            "--preemptible",
            "--retries", str(args.retries),
            "--machine-type", args.machine_type,
            "--disk-size", str(args.dysgu_disk_size),
            "--boot-disk-size", "30",
            "--image", DEFAULT_DYSGU_IMAGE,
            "--logging", f"{args.out_gcs_prefix}/logs/dysgu/",
            "--name", "phase2a-dysgu-pilot5",
            "--tasks", str(dysgu_tasks),
            "--script", str(dysgu_script),
        ]
        if args.wait:
            dsub_d_cmd.append("--wait")
        print("[Dysgu] Launching dsub command:", " ".join(dsub_d_cmd), flush=True)
        res_d = subprocess.run(dsub_d_cmd, check=True, capture_output=True, text=True)
        print(res_d.stdout, flush=True)
        if res_d.stderr:
            print(res_d.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
