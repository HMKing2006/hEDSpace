"""Phase 2B: Launch Manta 1.6.0 + CNVpytor 1.3.2 + Dysgu 1.10.0 across all uncalled pure hEDS cases via dsub.

Incorporates all Phase 2A pilot-verified AoU private-IP / requester-pays / offline-wheel fixes:
  - Broad GCR Manta 1.6.0 image (us.gcr.io/broad-dsde-methods/gatk-sv/manta:2023-09-14-v0.28.3-beta-3f22f94d)
  - Offline CNVpytor 1.3.2 + numpy<2 + 7 .pytor genome-resource bundle from GCS
  - Offline Dysgu 1.10.0 native-CRAM caller (~5-8x faster than Wham for 50 bp - 1 kb SVs)
  - n2-standard-8 / n2-standard-4 preemptible workers for fast runtime & low cost
  - Idempotent: checks existing GCS outputs and skips any already-completed tasks on re-launch.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hedspace.constants import DEFAULT_GCP_PROJECT
from run_phase2a_pilot5_dsub import build_and_upload_call_regions_bed, stage_dysgu_wheels_if_needed

DEFAULT_REF_FASTA = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta"
DEFAULT_REF_FAI = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai"
DEFAULT_CALL_BED = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/primary_chr1_22_X.bed.gz"
DEFAULT_CALL_TBI = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/primary_chr1_22_X.bed.gz.tbi"
DEFAULT_WHEELS_TAR = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/cnvpytor_wheels.tar.gz"
DEFAULT_DYSGU_WHEELS_TAR = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/dysgu_wheels.tar.gz"
DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2b"
DEFAULT_MANTA_IMAGE = "us.gcr.io/broad-dsde-methods/gatk-sv/manta:2023-09-14-v0.28.3-beta-3f22f94d"
DEFAULT_CNVPYTOR_IMAGE = "mirror.gcr.io/library/python:3.11-slim"
DEFAULT_DYSGU_IMAGE = "mirror.gcr.io/library/python:3.11"


def get_pet_service_account() -> str:
    res = subprocess.run(["gcloud", "config", "get-value", "account"], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def list_existing_gcs_basenames(gcs_dir: str, gcp_project: str) -> set[str]:
    res = subprocess.run(
        ["gsutil", "-u", gcp_project, "ls", f"{gcs_dir.rstrip('/')}/"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return set()
    return {Path(ln.strip()).name for ln in res.stdout.splitlines() if ln.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Phase 2B Manta + CNVpytor across all 474 uncalled pure hEDS cases.")
    parser.add_argument("--cases-tsv", default="data_pure_heds_sv/phase2b_uncalled_pure_cases.tsv")
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--machine-type", default="n2-standard-8")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--disk-size", type=int, default=100)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--skip-manta", action="store_true")
    parser.add_argument("--skip-cnvpytor", action="store_true")
    parser.add_argument("--skip-dysgu", action="store_true")
    parser.add_argument("--dysgu-machine-type", default="n2-standard-8")
    parser.add_argument("--dysgu-threads", type=int, default=8)
    parser.add_argument("--dysgu-disk-size", type=int, default=80)
    parser.add_argument("--call-bed", default="", help="Override primary chr1-22+X BED GCS URI (default derived from --out-gcs-prefix).")
    parser.add_argument("--call-tbi", default="", help="Override primary chr1-22+X BED .tbi GCS URI.")
    parser.add_argument("--cnvpytor-wheels-tar", default="", help="Override cnvpytor_wheels.tar.gz GCS URI.")
    parser.add_argument("--dysgu-wheels-tar", default="", help="Override dysgu_wheels.tar.gz GCS URI.")
    parser.add_argument("--chunk-size", type=int, default=250, help="Max tasks per dsub submission (avoids API limits).")
    args = parser.parse_args()

    import pandas as pd

    work_dir = Path("/tmp/phase2b_dsub_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    base_gcs = args.out_gcs_prefix.rstrip("/").rsplit("/", 1)[0]
    ref_prefix = f"{base_gcs}/phase2a_pilot5"
    call_bed = args.call_bed or f"{ref_prefix}/ref/primary_chr1_22_X.bed.gz"
    call_tbi = args.call_tbi or f"{ref_prefix}/ref/primary_chr1_22_X.bed.gz.tbi"
    cnvpytor_wheels_tar = args.cnvpytor_wheels_tar or f"{ref_prefix}/ref/cnvpytor_wheels.tar.gz"

    if (not args.skip_manta or not args.skip_dysgu) and not args.call_bed:
        chk_bed = subprocess.run(["gsutil", "-u", args.gcp_project, "ls", call_bed], capture_output=True, text=True)
        if chk_bed.returncode != 0:
            fai_local = work_dir / "Homo_sapiens_assembly38.fasta.fai"
            if not fai_local.exists():
                subprocess.run(["gsutil", "-u", args.gcp_project, "cp", DEFAULT_REF_FAI, str(fai_local)], check=True)
            call_bed, call_tbi = build_and_upload_call_regions_bed(fai_local, ref_prefix, args.gcp_project, work_dir)

    df = pd.read_csv(args.cases_tsv, sep="\t")
    df["person_id"] = df["person_id"].astype(str)
    # Deterministic anonymized task tags (case_001 .. case_474); mapping stays strictly in private data dir / GCS
    df["sample_tag"] = [f"case_{i + 1:03d}" for i in range(len(df))]
    map_local = Path("data_pure_heds_sv/phase2b_sample_tag_map.tsv")
    df[["sample_tag", "person_id", "site_id", "cram_uri", "cram_index_uri"]].to_csv(map_local, sep="\t", index=False)
    subprocess.run(
        ["gsutil", "-u", args.gcp_project, "cp", str(map_local), f"{args.out_gcs_prefix}/phase2b_sample_tag_map.tsv"],
        check=True,
    )
    print(f"[Phase 2B] Loaded {len(df)} uncalled pure hEDS cases; saved tag map to GCS.", flush=True)

    sa = get_pet_service_account()
    network = "global/networks/network"
    subnetwork = f"regions/{args.region}/subnetworks/subnetwork"

    # 1. Manta submission (idempotent: skip already-existing diploidSV.vcf.gz)
    if not args.skip_manta:
        existing_manta = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/manta", args.gcp_project)
        m_rows = []
        for r in df.itertuples(index=False):
            tag = r.sample_tag
            if f"{tag}.diploidSV.vcf.gz" in existing_manta:
                continue
            m_rows.append(
                {
                    "--env SAMPLE_TAG": tag,
                    "--input CRAM": r.cram_uri,
                    "--input CRAI": r.cram_index_uri,
                    "--input REF_FASTA": DEFAULT_REF_FASTA,
                    "--input REF_FAI": DEFAULT_REF_FAI,
                    "--input CALL_BED": call_bed,
                    "--input CALL_TBI": call_tbi,
                    "--output OUT_VCF": f"{args.out_gcs_prefix}/manta/{tag}.diploidSV.vcf.gz",
                    "--output OUT_TBI": f"{args.out_gcs_prefix}/manta/{tag}.diploidSV.vcf.gz.tbi",
                    "--output OUT_TIMING": f"{args.out_gcs_prefix}/manta/{tag}.timing.txt",
                }
            )
        print(f"[Manta] Pending tasks: {len(m_rows)} (already done: {len(df) - len(m_rows)})", flush=True)

        manta_script = work_dir / "run_manta_phase2b.sh"
        manta_script.write_text(
            f"""#!/bin/bash
set -euo pipefail
export PATH="/usr/local/bin/manta/bin:$PATH"
T0=$(date +%s)
echo "[Manta] Start ${{SAMPLE_TAG}} at $(date -u)"
mkdir -p /tmp/manta_run
[ "${{CRAI}}" != "${{CRAM}}.crai" ] && ln -sf "${{CRAI}}" "${{CRAM}}.crai"
[ "${{REF_FAI}}" != "${{REF_FASTA}}.fai" ] && ln -sf "${{REF_FAI}}" "${{REF_FASTA}}.fai"
[ "${{CALL_TBI}}" != "${{CALL_BED}}.tbi" ] && ln -sf "${{CALL_TBI}}" "${{CALL_BED}}.tbi"
configManta.py \
  --bam "${{CRAM}}" \
  --referenceFasta "${{REF_FASTA}}" \
  --callRegions "${{CALL_BED}}" \
  --runDir /tmp/manta_run
/tmp/manta_run/runWorkflow.py -m local -j {args.threads}
cp /tmp/manta_run/results/variants/diploidSV.vcf.gz "${{OUT_VCF}}"
cp /tmp/manta_run/results/variants/diploidSV.vcf.gz.tbi "${{OUT_TBI}}"
T1=$(date +%s)
echo "sample_tag=${{SAMPLE_TAG}} elapsed_sec=$((T1 - T0))" > "${{OUT_TIMING}}"
echo "[Manta] Done ${{SAMPLE_TAG}} in $((T1 - T0))s"
"""
        )

        for chunk_i in range(0, len(m_rows), args.chunk_size):
            sub_rows = m_rows[chunk_i : chunk_i + args.chunk_size]
            c_idx = chunk_i // args.chunk_size + 1
            tasks_tsv = work_dir / f"manta_tasks_part{c_idx}.tsv"
            pd.DataFrame(sub_rows).to_csv(tasks_tsv, sep="\t", index=False)
            cmd = [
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
                "--image", DEFAULT_MANTA_IMAGE,
                "--logging", f"{args.out_gcs_prefix}/logs/manta/",
                "--name", f"p2b-manta-p{c_idx}",
                "--tasks", str(tasks_tsv),
                "--script", str(manta_script),
            ]
            if args.retries > 0:
                cmd.append("--wait")
            print(f"[Manta] Submitting chunk {c_idx} ({len(sub_rows)} tasks)...", flush=True)
            subprocess.run(cmd, check=True)

    # 2. CNVpytor submission (idempotent: skip already-existing calls_1kb.tsv)
    if not args.skip_cnvpytor:
        existing_pytor = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/cnvpytor", args.gcp_project)
        p_rows = []
        for r in df.itertuples(index=False):
            tag = r.sample_tag
            if f"{tag}.calls_1kb.tsv" in existing_pytor:
                continue
            p_rows.append(
                {
                    "--env SAMPLE_TAG": tag,
                    "--input CRAM": r.cram_uri,
                    "--input CRAI": r.cram_index_uri,
                    "--input REF_FASTA": DEFAULT_REF_FASTA,
                    "--input REF_FAI": DEFAULT_REF_FAI,
                    "--input WHEELS_TAR": cnvpytor_wheels_tar,
                    "--output OUT_1KB": f"{args.out_gcs_prefix}/cnvpytor/{tag}.calls_1kb.tsv",
                    "--output OUT_10KB": f"{args.out_gcs_prefix}/cnvpytor/{tag}.calls_10kb.tsv",
                    "--output OUT_TIMING": f"{args.out_gcs_prefix}/cnvpytor/{tag}.timing.txt",
                }
            )
        print(f"[CNVpytor] Pending tasks: {len(p_rows)} (already done: {len(df) - len(p_rows)})", flush=True)

        pytor_script = work_dir / "run_cnvpytor_phase2b.sh"
        pytor_script.write_text(
            f"""#!/bin/bash
set -euo pipefail
T0=$(date +%s)
echo "[CNVpytor] Start ${{SAMPLE_TAG}} at $(date -u)"
mkdir -p /tmp/wheels
tar -xzf "${{WHEELS_TAR}}" -C /tmp/wheels --strip-components=1 2>/dev/null || tar -xzf "${{WHEELS_TAR}}" -C /tmp/wheels
WHEEL_DIR=/tmp/wheels
[ -d /tmp/wheels/cnvpytor_wheels ] && WHEEL_DIR=/tmp/wheels/cnvpytor_wheels
pip install --no-cache-dir --no-index --find-links="${{WHEEL_DIR}}" -q cnvpytor==1.3.2 "numpy<2"
PYTOR_DATA=$(python3 -c "import cnvpytor, os; print(os.path.join(os.path.dirname(cnvpytor.__file__), 'data'))")
mkdir -p "${{PYTOR_DATA}}"
if [ -d "${{WHEEL_DIR}}/data" ]; then
  cp "${{WHEEL_DIR}}"/data/*.pytor "${{PYTOR_DATA}}/"
fi
[ "${{CRAI}}" != "${{CRAM}}.crai" ] && ln -sf "${{CRAI}}" "${{CRAM}}.crai"
[ "${{REF_FAI}}" != "${{REF_FASTA}}.fai" ] && ln -sf "${{REF_FAI}}" "${{REF_FASTA}}.fai"
CHROMS="chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 chr22 chrX"
cnvpytor -root /tmp/sample.pytor -rd "${{CRAM}}" -T "${{REF_FASTA}}" -chrom ${{CHROMS}} -j {args.threads}
cnvpytor -root /tmp/sample.pytor -his 1000 10000 -j {args.threads}
cnvpytor -root /tmp/sample.pytor -partition 1000 10000 -j {args.threads}
cnvpytor -root /tmp/sample.pytor -call 1000 > "${{OUT_1KB}}"
cnvpytor -root /tmp/sample.pytor -call 10000 > "${{OUT_10KB}}"
T1=$(date +%s)
echo "sample_tag=${{SAMPLE_TAG}} elapsed_sec=$((T1 - T0))" > "${{OUT_TIMING}}"
echo "[CNVpytor] Done ${{SAMPLE_TAG}} in $((T1 - T0))s"
"""
        )

        for chunk_i in range(0, len(p_rows), args.chunk_size):
            sub_rows = p_rows[chunk_i : chunk_i + args.chunk_size]
            c_idx = chunk_i // args.chunk_size + 1
            tasks_tsv = work_dir / f"cnvpytor_tasks_part{c_idx}.tsv"
            pd.DataFrame(sub_rows).to_csv(tasks_tsv, sep="\t", index=False)
            cmd = [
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
                "--name", f"p2b-pytor-p{c_idx}",
                "--tasks", str(tasks_tsv),
                "--script", str(pytor_script),
            ]
            if args.retries > 0:
                cmd.append("--wait")
            print(f"[CNVpytor] Submitting chunk {c_idx} ({len(sub_rows)} tasks)...", flush=True)
            subprocess.run(cmd, check=True)

    # 3. Dysgu submission (idempotent: skip already-existing {tag}.dysgu.vcf.gz)
    if not args.skip_dysgu:
        dysgu_wheels_gcs = stage_dysgu_wheels_if_needed(
            ref_prefix, args.gcp_project, work_dir, custom_gcs=args.dysgu_wheels_tar
        )
        existing_dysgu = list_existing_gcs_basenames(f"{args.out_gcs_prefix}/dysgu", args.gcp_project)
        d_rows = []
        for r in df.itertuples(index=False):
            tag = r.sample_tag
            if f"{tag}.dysgu.vcf.gz" in existing_dysgu:
                continue
            d_rows.append(
                {
                    "--env SAMPLE_TAG": tag,
                    "--input CRAM": r.cram_uri,
                    "--input CRAI": r.cram_index_uri,
                    "--input REF_FASTA": DEFAULT_REF_FASTA,
                    "--input REF_FAI": DEFAULT_REF_FAI,
                    "--input CALL_BED": call_bed,
                    "--input WHEELS_TAR": dysgu_wheels_gcs,
                    "--output OUT_VCF": f"{args.out_gcs_prefix}/dysgu/{tag}.dysgu.vcf.gz",
                    "--output OUT_TIMING": f"{args.out_gcs_prefix}/dysgu/{tag}.timing.txt",
                }
            )
        print(f"[Dysgu] Pending tasks: {len(d_rows)} (already done: {len(df) - len(d_rows)})", flush=True)

        dysgu_script = work_dir / "run_dysgu_phase2b.sh"
        dysgu_script.write_text(
            f"""#!/bin/bash
set -euo pipefail
T0=$(date +%s)
echo "[Dysgu] Start ${{SAMPLE_TAG}} at $(date -u)"
mkdir -p /tmp/dysgu_wheels && rm -rf /mnt/data/dysgu_wd
tar -xzf "${{WHEELS_TAR}}" -C /tmp/dysgu_wheels
WHEEL_DIR=/tmp/dysgu_wheels
if [ -d /tmp/dysgu_wheels/dysgu_wheels ]; then
  WHEEL_DIR=/tmp/dysgu_wheels/dysgu_wheels
fi
pip install --no-cache-dir --no-index --find-links="${{WHEEL_DIR}}" -q dysgu==1.10.0
if [ "${{CRAI}}" != "${{CRAM}}.crai" ]; then
  ln -sf "${{CRAI}}" "${{CRAM}}.crai"
fi
if [ "${{REF_FAI}}" != "${{REF_FASTA}}.fai" ]; then
  ln -sf "${{REF_FAI}}" "${{REF_FASTA}}.fai"
fi
zcat "${{CALL_BED}}" > /tmp/primary_chr1_22_X.bed
dysgu run -x --mode pe --procs {args.dysgu_threads} --fragment-gt False --clean --search /tmp/primary_chr1_22_X.bed -o /tmp/dysgu.vcf "${{REF_FASTA}}" /mnt/data/dysgu_wd "${{CRAM}}"
gzip -c /tmp/dysgu.vcf > "${{OUT_VCF}}"
T1=$(date +%s)
echo "sample_tag=${{SAMPLE_TAG}} elapsed_sec=$((T1 - T0))" > "${{OUT_TIMING}}"
echo "[Dysgu] Done ${{SAMPLE_TAG}} in $((T1 - T0))s"
"""
        )

        for chunk_i in range(0, len(d_rows), args.chunk_size):
            sub_rows = d_rows[chunk_i : chunk_i + args.chunk_size]
            c_idx = chunk_i // args.chunk_size + 1
            tasks_tsv = work_dir / f"dysgu_tasks_part{c_idx}.tsv"
            pd.DataFrame(sub_rows).to_csv(tasks_tsv, sep="\t", index=False)
            cmd = [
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
                "--machine-type", args.dysgu_machine_type,
                "--disk-size", str(args.dysgu_disk_size),
                "--boot-disk-size", "30",
                "--image", DEFAULT_DYSGU_IMAGE,
                "--logging", f"{args.out_gcs_prefix}/logs/dysgu/",
                "--name", f"p2b-dysgu-p{c_idx}",
                "--tasks", str(tasks_tsv),
                "--script", str(dysgu_script),
            ]
            if args.retries > 0:
                cmd.append("--wait")
            print(f"[Dysgu] Submitting chunk {c_idx} ({len(sub_rows)} tasks)...", flush=True)
            subprocess.run(cmd, check=True)

    print("[Phase 2B] All submissions complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
