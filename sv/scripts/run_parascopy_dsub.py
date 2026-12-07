"""Turnkey Cloud Batch launcher and asset stager for Parascopy paralog-aware dark-genome calling.

Supports five modes (--mode):
  stage    : Download Zenodo 15019940 (GRCh38_v1.7 homology table + 1KGP models), build offline Python
             wheels for parascopy + pure/manylinux deps, extract *_alt contigs, upload to GCS.
  pilot    : 5-CRAM Cloud Batch pilot on phase2a_pilot5_cases.tsv (< $0.50) to verify VPC/ALT/speed.
  fit-rccx : Fit custom RCCX_TNXB (chr6:32038000-32046500) HMM model on 150 site-balanced AoU controls.
  tier2    : Sharded 1:5 discovery across 3,225 CRAMs (18-locus CTD/immune panel or all 168 loci).
  tier3    : Sharded 463,156-CRAM biobank verification on top Tier 2 winning dark-genome targets.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hedspace.constants import DEFAULT_GCP_PROJECT
from parascopy_worker import CTD_IMMUNE_PANEL

DEFAULT_OUT_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/parascopy"
DEFAULT_IMAGE = "us.gcr.io/broad-dsde-methods/gatk-sv/sv-pipeline:2024-10-25-v0.29-beta-5ea22a52"
DEFAULT_REF_FASTA = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta"
DEFAULT_REF_FAI = "gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta.fai"
ZENODO_HOMOLOGY_URL = "https://zenodo.org/api/records/15019940/files/GRCh38_v1.7.tar.gz/content"
ZENODO_MODELS_URL = "https://zenodo.org/api/records/15019940/files/models_GRCh38_1KGP_v1.7.tar.gz/content"
PARASCOPY_GIT_URL = "git+https://github.com/tprodanov/parascopy.git"


def get_pet_service_account() -> str:
    res = subprocess.run(["gcloud", "config", "get-value", "account"], check=True, capture_output=True, text=True)
    return res.stdout.strip()


def gcs_exists(gcs_uri: str, gcp_project: str) -> bool:
    res = subprocess.run(["gsutil", "-u", gcp_project, "ls", gcs_uri], capture_output=True, text=True)
    return res.returncode == 0


def list_existing_gcs_basenames(gcs_dir: str, gcp_project: str) -> set[str]:
    res = subprocess.run(["gsutil", "-u", gcp_project, "ls", f"{gcs_dir.rstrip('/')}/"], capture_output=True, text=True)
    if res.returncode != 0:
        return set()
    return {Path(ln.strip()).name for ln in res.stdout.splitlines() if ln.strip()}


def stage_assets(out_gcs_prefix: str, gcp_project: str, work_dir: Path) -> None:
    """Download Zenodo GRCh38 homology/models, build offline wheels, extract ALT contigs, stage in GCS."""
    ref_gcs = f"{out_gcs_prefix}/ref"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Homology table tarball (41 MB)
    hom_gcs = f"{ref_gcs}/GRCh38_v1.7.tar.gz"
    if not gcs_exists(hom_gcs, gcp_project):
        hom_loc = work_dir / "GRCh38_v1.7.tar.gz"
        print(f"[Stage] Downloading {ZENODO_HOMOLOGY_URL}...", flush=True)
        urllib.request.urlretrieve(ZENODO_HOMOLOGY_URL, hom_loc)
        subprocess.run(["gsutil", "-u", gcp_project, "cp", str(hom_loc), hom_gcs], check=True)
    else:
        print(f"[Stage] Found existing {hom_gcs}", flush=True)

    # 2. Precomputed 1KGP models tarball (10.6 MB, 167 loci x 5 populations)
    mod_loc = work_dir / "models_GRCh38_1KGP_v1.7.tar.gz"
    mod_gcs = f"{ref_gcs}/models_GRCh38_1KGP_v1.7.tar.gz"
    if not gcs_exists(mod_gcs, gcp_project) or not mod_loc.exists():
        print(f"[Stage] Downloading {ZENODO_MODELS_URL}...", flush=True)
        urllib.request.urlretrieve(ZENODO_MODELS_URL, mod_loc)
        if not gcs_exists(mod_gcs, gcp_project):
            subprocess.run(["gsutil", "-u", gcp_project, "cp", str(mod_loc), mod_gcs], check=True)
    else:
        print(f"[Stage] Found existing {mod_gcs}", flush=True)

    # Extract 167 EUR locus names and emit panel + all168 lists
    with tarfile.open(mod_loc, "r:gz") as tf:
        eur_loci = sorted(
            Path(n).name[:-3]
            for n in tf.getnames()
            if "/EUR/" in f"/{n}" and n.endswith(".gz")
        )
    all168 = sorted(set(eur_loci) | {"RCCX_TNXB"})
    panel_txt = work_dir / "ctd_immune_panel.txt"
    all_txt = work_dir / "all168_loci.txt"
    panel_txt.write_text("\n".join(CTD_IMMUNE_PANEL) + "\n")
    all_txt.write_text("\n".join(all168) + "\n")
    subprocess.run(["gsutil", "-u", gcp_project, "cp", str(panel_txt), f"{ref_gcs}/ctd_immune_panel.txt"], check=True)
    subprocess.run(["gsutil", "-u", gcp_project, "cp", str(all_txt), f"{ref_gcs}/all168_loci.txt"], check=True)

    # 3. Extract *_alt contigs from GRCh38 FAI for --modify-ref
    alt_gcs = f"{ref_gcs}/alt_contigs.txt"
    if not gcs_exists(alt_gcs, gcp_project):
        fai_loc = Path("/tmp/ref_hg38/Homo_sapiens_assembly38.fasta.fai")
        if not fai_loc.exists():
            fai_loc = work_dir / "Homo_sapiens_assembly38.fasta.fai"
            subprocess.run(["gsutil", "-u", gcp_project, "cp", DEFAULT_REF_FAI, str(fai_loc)], check=True)
        alts = [ln.split("\t")[0] for ln in fai_loc.read_text().splitlines() if "\t" in ln and "_alt" in ln.split("\t")[0]]
        alt_txt = work_dir / "alt_contigs.txt"
        alt_txt.write_text("\n".join(alts) + ("\n" if alts else ""))
        subprocess.run(["gsutil", "-u", gcp_project, "cp", str(alt_txt), alt_gcs], check=True)
        print(f"[Stage] Uploaded {len(alts)} *_alt contigs -> {alt_gcs}", flush=True)

    # 4. Offline wheel bundle (pure-Python parascopy wheel + deps for Python 3.8-3.11 manylinux)
    whl_gcs = f"{ref_gcs}/parascopy_wheels.tar.gz"
    if not gcs_exists(whl_gcs, gcp_project):
        wl_dir = work_dir / "parascopy_wheels"
        wl_dir.mkdir(parents=True, exist_ok=True)
        print("[Stage] Building parascopy wheel and downloading offline dependency wheels...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wl_dir), PARASCOPY_GIT_URL],
            check=True,
        )
        # Pure-python / ABI-agnostic wheels
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "--no-deps", "-d", str(wl_dir), "simpleeval", "intervaltree", "construct", "parasail", "sortedcontainers"],
            check=True,
        )
        # Ensure parasail manylinux x86_64 wheel is also included even when staged from non-manylinux host
        subprocess.run(
            [
                sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                "--platform", "manylinux_2_17_x86_64", "--platform", "manylinux2014_x86_64",
                "-d", str(wl_dir), "parasail",
            ],
            check=True,
        )
        # Download biopython manylinux_2_17_x86_64 for common container Python versions (3.8-3.11)
        for pyv, abi in (("3.8", "cp38"), ("3.9", "cp39"), ("3.10", "cp310"), ("3.11", "cp311")):
            subprocess.run(
                [
                    sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                    "--python-version", pyv, "--implementation", "cp", "--abi", abi,
                    "--platform", "manylinux_2_17_x86_64", "--platform", "manylinux2014_x86_64",
                    "-d", str(wl_dir), "biopython<=1.84",
                ],
                check=False,
            )
        whl_tar = work_dir / "parascopy_wheels.tar.gz"
        with tarfile.open(whl_tar, "w:gz") as tf:
            tf.add(wl_dir, arcname="parascopy_wheels")
        subprocess.run(["gsutil", "-u", gcp_project, "cp", str(whl_tar), whl_gcs], check=True)
        print(f"[Stage] Uploaded offline wheel bundle -> {whl_gcs}", flush=True)
    else:
        print(f"[Stage] Found existing {whl_gcs}", flush=True)


def _submit_dsub_worker_shards(
    job_name: str,
    shard_specs: list[tuple[str, str, str]],
    worker_gcs: str,
    loci_gcs: str,
    ref_gcs: str,
    log_gcs: str,
    custom_rccx_exists: bool,
    args: argparse.Namespace,
    work_dir: Path,
) -> None:
    import pandas as pd

    sa = get_pet_service_account()
    network = "global/networks/network"
    subnetwork = f"regions/{args.region}/subnetworks/subnetwork"

    tasks_tsv = work_dir / f"{job_name}_tasks.tsv"
    t_rows = []
    for tag, sh_gcs, out_npz in shard_specs:
        row = {
            "--env SHARD_TAG": tag,
            "--env USER_PROJECT": args.gcp_project,
            "--input SHARD_TSV": sh_gcs,
            "--input LOCI_TXT": loci_gcs,
            "--input WORKER_PY": worker_gcs,
            "--input WHEELS_TAR": f"{ref_gcs}/parascopy_wheels.tar.gz",
            "--input HOM_TAR": f"{ref_gcs}/GRCh38_v1.7.tar.gz",
            "--input MOD_TAR": f"{ref_gcs}/models_GRCh38_1KGP_v1.7.tar.gz",
            "--input ALT_TXT": f"{ref_gcs}/alt_contigs.txt",
            "--input REF_FASTA": DEFAULT_REF_FASTA,
            "--input REF_FAI": DEFAULT_REF_FAI,
            "--output OUT_NPZ": out_npz,
        }
        if custom_rccx_exists:
            row["--input RCCX_GZ"] = f"{ref_gcs}/custom_models/RCCX_TNXB.gz"
        t_rows.append(row)
    pd.DataFrame(t_rows).to_csv(tasks_tsv, sep="\t", index=False)

    runner_sh = work_dir / f"{job_name}_run.sh"
    runner_sh.write_text(
        f"""#!/bin/bash
set -euo pipefail
export PATH="/opt/samtools/bin:/opt/conda/envs/gatk-sv/bin:$PATH"
echo "[Parascopy] Start ${{SHARD_TAG}} at $(date -u)"
mkdir -p /mnt/data/parascopy_worker_tmp
ln -sfn /mnt/data/parascopy_worker_tmp /tmp/parascopy_worker_tmp
mkdir -p /tmp/pw /tmp/para_hom /tmp/para_models /tmp/para_custom
tar -xzf "${{WHEELS_TAR}}" -C /tmp/pw
pip install --no-cache-dir --no-index --find-links=/tmp/pw/parascopy_wheels -q parascopy --no-deps
pip install --no-cache-dir --no-index --find-links=/tmp/pw/parascopy_wheels -q simpleeval intervaltree construct parasail sortedcontainers biopython
python3 - <<'PY'
import pathlib, parascopy.detect_cn as m, parascopy.pool_reads as pr
p = pathlib.Path(m.__file__)
p.write_text(p.read_text().replace("os.mknod(os.path.join(extra_subdir, 'success'))", "open(os.path.join(extra_subdir, 'success'), 'w').close()"))
p2 = pathlib.Path(pr.__file__)
p2.write_text(p2.read_text().replace("if rec1.is_mapped and rec2.is_mapped:", "if (not rec1.is_unmapped) and (not rec2.is_unmapped):"))
PY
tar -xzf "${{HOM_TAR}}" -C /tmp/para_hom
tar -xzf "${{MOD_TAR}}" -C /tmp/para_models
HOM_BED=$(find /tmp/para_hom -name "*.bed.gz" | head -n 1)
MOD_EUR=$(find /tmp/para_models -type d -name "EUR" | head -n 1)
MOD_ROOT=$(dirname "${{MOD_EUR}}")
if [ -n "${{RCCX_GZ:-}}" ] && [ -f "${{RCCX_GZ}}" ]; then
  cp "${{RCCX_GZ}}" /tmp/para_custom/RCCX_TNXB.gz
fi
if [ "${{REF_FAI}}" != "${{REF_FASTA}}.fai" ]; then
  ln -sf "${{REF_FAI}}" "${{REF_FASTA}}.fai"
fi
python3 "${{WORKER_PY}}" \
  --shard-tsv "${{SHARD_TSV}}" \
  --loci-file "${{LOCI_TXT}}" \
  --models-dir "${{MOD_ROOT}}" \
  --custom-models-dir /tmp/para_custom \
  --homology-table "${{HOM_BED}}" \
  --ref-fasta "${{REF_FASTA}}" \
  --alt-contigs-file "${{ALT_TXT}}" \
  --user-project "${{USER_PROJECT}}" \
  --threads {args.threads} \
  --out-npz "${{OUT_NPZ}}"
echo "[Parascopy] Done ${{SHARD_TAG}} at $(date -u)"
"""
    )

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
        "--retries", "0",
        "--machine-type", args.machine_type,
        "--disk-size", str(args.disk_size),
        "--boot-disk-size", "30",
        "--image", DEFAULT_IMAGE,
        "--logging", log_gcs,
        "--name", job_name,
        "--tasks", str(tasks_tsv),
        "--script", str(runner_sh),
    ]
    print(f"[Parascopy] Launching {job_name} ({len(shard_specs)} shards)...", flush=True)
    subprocess.run(cmd, check=True)


def run_fit_rccx(out_gcs_prefix: str, gcp_project: str, args: argparse.Namespace, work_dir: Path) -> int:
    """Fit custom RCCX_TNXB model (chr6:32,038,000-32,046,500) on 150 site-balanced AoU controls."""
    import pandas as pd

    ref_gcs = f"{out_gcs_prefix}/ref"
    man = pd.read_parquet(args.matched_parquet)
    man["person_id"] = man["person_id"].astype(str)
    if "is_heds_case" not in man.columns and "label" in man.columns:
        man["is_heds_case"] = man["label"].astype(int)
    ctrls = man[man["is_heds_case"] == 0].copy()
    parts = [grp.sample(n=min(50, len(grp)), random_state=42) for _, grp in ctrls.groupby("site_id") if len(grp) > 0]
    fit_df = pd.concat(parts, ignore_index=True).head(150)
    if "sex_binary" not in fit_df.columns:
        fit_df["sex_binary"] = (fit_df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)

    fit_tsv = work_dir / "rccx_fit150.tsv"
    fit_df[["person_id", "sex_binary", "cram_uri", "cram_index_uri"]].to_csv(fit_tsv, sep="\t", index=False)
    fit_tsv_gcs = f"{ref_gcs}/custom_models/rccx_fit150.tsv"
    subprocess.run(["gsutil", "-u", gcp_project, "cp", str(fit_tsv), fit_tsv_gcs], check=True)

    sa = get_pet_service_account()
    tasks_tsv = work_dir / "fit_rccx_tasks.tsv"
    pd.DataFrame(
        [
            {
                "--env USER_PROJECT": gcp_project,
                "--input FIT_TSV": fit_tsv_gcs,
                "--input WHEELS_TAR": f"{ref_gcs}/parascopy_wheels.tar.gz",
                "--input HOM_TAR": f"{ref_gcs}/GRCh38_v1.7.tar.gz",
                "--input ALT_TXT": f"{ref_gcs}/alt_contigs.txt",
                "--input REF_FASTA": DEFAULT_REF_FASTA,
                "--input REF_FAI": DEFAULT_REF_FAI,
                "--output OUT_MODEL_GZ": f"{ref_gcs}/custom_models/RCCX_TNXB.gz",
            }
        ]
    ).to_csv(tasks_tsv, sep="\t", index=False)

    fit_sh = work_dir / "fit_rccx_run.sh"
    fit_sh.write_text(
        r"""#!/bin/bash
set -euo pipefail
export PATH="/opt/samtools/bin:/opt/conda/envs/gatk-sv/bin:$PATH"
mkdir -p /tmp/pw /tmp/para_hom /tmp/fit_wd
tar -xzf "${WHEELS_TAR}" -C /tmp/pw
pip install --no-cache-dir --no-index --find-links=/tmp/pw/parascopy_wheels -q parascopy --no-deps
pip install --no-cache-dir --no-index --find-links=/tmp/pw/parascopy_wheels -q simpleeval intervaltree construct parasail sortedcontainers biopython
python3 - <<'PY'
import pathlib, parascopy.detect_cn as m, parascopy.pool_reads as pr
p = pathlib.Path(m.__file__)
p.write_text(p.read_text().replace("os.mknod(os.path.join(extra_subdir, 'success'))", "open(os.path.join(extra_subdir, 'success'), 'w').close()"))
p2 = pathlib.Path(pr.__file__)
p2.write_text(p2.read_text().replace("if rec1.is_mapped and rec2.is_mapped:", "if (not rec1.is_unmapped) and (not rec2.is_unmapped):"))
PY
tar -xzf "${HOM_TAR}" -C /tmp/para_hom
HOM_BED=$(find /tmp/para_hom -name "*.bed.gz" | head -n 1)
if [ "${REF_FAI}" != "${REF_FASTA}.fai" ]; then
  ln -sf "${REF_FAI}" "${REF_FASTA}.fai"
fi

python3 - <<'PY'
import json, os, urllib.request
req = urllib.request.Request("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token", headers={"Metadata-Flavor": "Google"})
tok = json.loads(urllib.request.urlopen(req, timeout=15).read().decode())["access_token"]
open("/tmp/fit_wd/tok.txt", "w").write(tok)
alts = [ln.strip() for ln in open(os.environ["ALT_TXT"]) if ln.strip()]
mod = ["#CHROM\tSTART\tEND\tSAMPLES\tCN\n"] + [f"{c}\t0\tinf\t*\t0\n" for c in alts]
in_lines = []
with open(os.environ["FIT_TSV"]) as fh:
    fh.readline()
    for ln in fh:
        pid, sex_b, cu, ci = ln.rstrip("\r\n").split("\t")
        arg = cu if ci == f"{cu}.crai" else f"{cu}##idx##{ci}"
        in_lines.append(f"{arg} {pid}\n")
        if int(sex_b) == 1:
            mod.append(f"chrY\t0\tinf\t{pid}\t0\n")
        else:
            mod.append(f"chrX\t0\tinf\t{pid}\t1\nchrY\t0\tinf\t{pid}\t1\n")
open("/tmp/fit_wd/input.list", "w").writelines(in_lines)
open("/tmp/fit_wd/modify_ref.bed", "w").writelines(mod)
PY

export GCS_OAUTH_TOKEN="$(cat /tmp/fit_wd/tok.txt)"
export GCS_REQUESTER_PAYS_PROJECT="${USER_PROJECT}"
parascopy depth -I /tmp/fit_wd/input.list -f "${REF_FASTA}" -g hg38 -@ 8 -o /tmp/fit_wd/depth
parascopy cn -I /tmp/fit_wd/input.list -f "${REF_FASTA}" -t "${HOM_BED}" -d /tmp/fit_wd/depth \
  --modify-ref /tmp/fit_wd/modify_ref.bed -r chr6:32038000-32046500::RCCX_TNXB -@ 8 -o /tmp/fit_wd/cn
cp /tmp/fit_wd/cn/model/RCCX_TNXB.gz "${OUT_MODEL_GZ}"
echo "[FitRCCX] Saved RCCX_TNXB.gz"
"""
    )

    cmd = [
        "dsub", "--provider", "google-batch",
        "--project", gcp_project, "--user-project", gcp_project,
        "--location", args.region, "--regions", args.region,
        "--network", "global/networks/network",
        "--subnetwork", f"regions/{args.region}/subnetworks/subnetwork",
        "--use-private-address", "--service-account", sa,
        "--preemptible", "--retries", "0",
        "--machine-type", "n2-standard-8", "--disk-size", "100", "--boot-disk-size", "30",
        "--image", DEFAULT_IMAGE, "--logging", f"{out_gcs_prefix}/logs/fit_rccx/",
        "--name", "p-para-fit-rccx", "--tasks", str(tasks_tsv), "--script", str(fit_sh),
    ]
    print(f"[FitRCCX] Launching p-para-fit-rccx across {len(fit_df)} baseline controls...", flush=True)
    subprocess.run(cmd, check=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Parascopy dark-genome pipeline launcher.")
    parser.add_argument("--mode", required=True, choices=["stage", "pilot", "fit-rccx", "tier2", "tier3"])
    parser.add_argument("--loci-mode", default="panel", choices=["panel", "all168"])
    parser.add_argument("--pilot-tsv", default="data_pure_heds_sv/phase2a_pilot5_cases.tsv")
    parser.add_argument("--matched-parquet", default="data_pure_heds_sv/manifest_pure_1to20.parquet")
    parser.add_argument("--nat-parquet", default="data_pure_heds_sv/manifest_pure_natural.parquet")
    parser.add_argument("--targets-txt", default="data_pure_heds_sv/parascopy_tier3_targets.txt")
    parser.add_argument("--worker-script", default="sv/scripts/parascopy_worker.py")
    parser.add_argument("--out-gcs-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--gcp-project", default=os.environ.get("GOOGLE_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--region", default="us-east4")
    parser.add_argument("--match-ratio", type=int, default=5)
    parser.add_argument("--n-shards", type=int, default=50)
    parser.add_argument("--machine-type", default="n2-standard-4")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--disk-size", type=int, default=100)
    args = parser.parse_args()

    work_dir = Path(f"/tmp/parascopy_{args.mode}_work")
    shards_dir = work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ref_gcs = f"{args.out_gcs_prefix}/ref"

    if args.mode == "stage":
        stage_assets(args.out_gcs_prefix, args.gcp_project, work_dir)
        return 0

    import numpy as np
    import pandas as pd

    if args.mode == "fit-rccx":
        return run_fit_rccx(args.out_gcs_prefix, args.gcp_project, args, work_dir)

    worker_gcs = f"{args.out_gcs_prefix}/code/parascopy_worker.py"
    subprocess.run(["gsutil", "-u", args.gcp_project, "cp", args.worker_script, worker_gcs], check=True)
    custom_rccx_exists = gcs_exists(f"{ref_gcs}/custom_models/RCCX_TNXB.gz", args.gcp_project)
    loci_gcs = f"{ref_gcs}/ctd_immune_panel.txt" if args.loci_mode == "panel" else f"{ref_gcs}/all168_loci.txt"

    if args.mode == "pilot":
        df = pd.read_csv(args.pilot_tsv, sep="\t")
        df["person_id"] = df["person_id"].astype(str)
        if "ancestry_pred" not in df.columns:
            df["ancestry_pred"] = "EUR"
        if "sex_binary" not in df.columns:
            df["sex_binary"] = (df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int) if "sex_at_birth" in df.columns else 1
        pilot_specs = []
        for idx, part in enumerate(np.array_split(df[["person_id", "ancestry_pred", "sex_binary", "cram_uri", "cram_index_uri"]], len(df)), start=1):
            tag = f"pilot_{idx}"
            sh_path = shards_dir / f"{tag}.tsv"
            part.to_csv(sh_path, sep="\t", index=False)
            pilot_specs.append((tag, f"{args.out_gcs_prefix}/pilot/{tag}.tsv", f"{args.out_gcs_prefix}/pilot/{tag}.npz"))
        subprocess.run(["gsutil", "-u", args.gcp_project, "-m", "cp", str(shards_dir) + "/pilot_*.tsv", f"{args.out_gcs_prefix}/pilot/"], check=True)
        _submit_dsub_worker_shards(
            job_name="p-para-pilot",
            shard_specs=pilot_specs,
            worker_gcs=worker_gcs, loci_gcs=loci_gcs, ref_gcs=ref_gcs,
            log_gcs=f"{args.out_gcs_prefix}/logs/pilot/", custom_rccx_exists=custom_rccx_exists,
            args=args, work_dir=work_dir,
        )
        return 0

    if args.mode == "tier2":
        df = pd.read_parquet(args.matched_parquet)
        df["person_id"] = df["person_id"].astype(str)
        if "is_heds_case" not in df.columns and "label" in df.columns:
            df["is_heds_case"] = df["label"].astype(int)
        if "sex_binary" not in df.columns:
            df["sex_binary"] = (df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)
        cases = df[df["is_heds_case"] == 1].copy()
        ctrls = df[df["is_heds_case"] == 0].copy()
        n_ctrl_want = min(len(ctrls), len(cases) * args.match_ratio)
        if n_ctrl_want < len(ctrls):
            ctrls = ctrls.sample(n=n_ctrl_want, random_state=42)
        run_df = pd.concat([cases, ctrls], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
        npz_prefix = f"{args.out_gcs_prefix}/tier2_npz"
        sh_prefix = f"{args.out_gcs_prefix}/tier2_shards"
        job_name = "p-para-tier2"
    else:
        run_df = pd.read_parquet(args.nat_parquet, columns=["person_id", "ancestry_pred", "sex_at_birth", "cram_uri", "cram_index_uri"])
        run_df["person_id"] = run_df["person_id"].astype(str)
        run_df["sex_binary"] = (run_df["sex_at_birth"].astype(str).str.upper().str.startswith("F")).astype(int)
        run_df = run_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        targets_path = Path(args.targets_txt)
        if not targets_path.exists():
            raise FileNotFoundError(f"Tier 3 target loci file not found: {targets_path}")
        loci_gcs = f"{ref_gcs}/tier3_targets.txt"
        subprocess.run(["gsutil", "-u", args.gcp_project, "cp", str(targets_path), loci_gcs], check=True)
        npz_prefix = f"{args.out_gcs_prefix}/tier3_npz"
        sh_prefix = f"{args.out_gcs_prefix}/tier3_shards"
        job_name = "p-para-tier3"

    existing = list_existing_gcs_basenames(npz_prefix, args.gcp_project)
    splits = np.array_split(run_df[["person_id", "ancestry_pred", "sex_binary", "cram_uri", "cram_index_uri"]], args.n_shards)
    shard_specs = []
    for idx, part in enumerate(splits, start=1):
        tag = f"shard_{idx:03d}"
        out_name = f"{tag}.npz"
        if out_name in existing:
            continue
        sh_path = shards_dir / f"{tag}.tsv"
        part.to_csv(sh_path, sep="\t", index=False)
        shard_specs.append((tag, f"{sh_prefix}/{tag}.tsv", f"{npz_prefix}/{out_name}"))

    if not shard_specs:
        print(f"[Parascopy] All {args.n_shards} shards already exist in {npz_prefix}.", flush=True)
        return 0
    subprocess.run(["gsutil", "-u", args.gcp_project, "-m", "cp", str(shards_dir) + "/shard_*.tsv", f"{sh_prefix}/"], check=True)
    _submit_dsub_worker_shards(
        job_name=job_name, shard_specs=shard_specs, worker_gcs=worker_gcs,
        loci_gcs=loci_gcs, ref_gcs=ref_gcs, log_gcs=f"{args.out_gcs_prefix}/logs/{args.mode}/",
        custom_rccx_exists=custom_rccx_exists, args=args, work_dir=work_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
