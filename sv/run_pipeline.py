"""Single-command orchestrator for the hEDSpace unbiased SV/CNV discovery pipeline.

Encapsulates all environment setup, PATH configuration, Cloud Batch submission, status checking,
and downstream analysis behind clean subcommands so any researcher can reproduce this study—or
port it to another disease—without manually composing long terminal commands.

Examples:
    # Phase 1: Build pure cohort & 1:20 batch-balanced match
    python sv/run_pipeline.py --phase 1

    # Phase 2A: 5-sample Manta + CNVpytor pilot (< $1)
    python sv/run_pipeline.py --phase 2a

    # Phase 2B: Case-only Manta + CNVpytor across all uncalled pure cases
    python sv/run_pipeline.py --phase 2b

    # Phase 3: Merge case VCFs into unbiased n >= 3 WGS SV/CNV signature map
    python sv/run_pipeline.py --phase 3

    # Phase 4: Submit 1:5 (or 1:20) CRAM genotyping shards, then analyze
    python sv/run_pipeline.py --phase 4-submit --match-ratio 5
    python sv/run_pipeline.py --phase 4-analyze

    # Phase 5: Extrapolate top Phase 4 hits across all ~462k clean controls, then analyze
    python sv/run_pipeline.py --phase 5-submit
    python sv/run_pipeline.py --phase 5-analyze

    # Live status of Cloud Batch jobs & GCS outputs
    python sv/run_pipeline.py --status
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

SV_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = SV_DIR / "scripts"
REPO_ROOT = SV_DIR.parent

DEFAULT_GCS_PREFIX = "gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv"
DEFAULT_PROJECT = os.environ.get("GOOGLE_PROJECT", "wb-spotless-pecan-6923")
DEFAULT_REGION = "us-east4"


def build_env() -> dict[str, str]:
    """Ensure conda/dsub and samtools/bcftools/plink2 are on PATH automatically."""
    env = os.environ.copy()
    extra_paths = [
        "/opt/conda/envs/jupyter/bin",
        "/opt/workbench-tools/dsub/bin",
        "/opt/workbench-tools/samtools/bin",
        "/opt/workbench-tools/binaries/bin",
    ]
    existing = env.get("PATH", "")
    env["PATH"] = ":".join([p for p in extra_paths if Path(p).exists()] + [existing])
    return env


def pick_python(prefer_dsub: bool = False) -> str:
    """Select the appropriate Python interpreter (.venv for analysis, jupyter conda env for dsub)."""
    if prefer_dsub and Path("/opt/conda/envs/jupyter/bin/python").exists():
        return "/opt/conda/envs/jupyter/bin/python"
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def run_step(cmd: list[str], env: dict[str, str], log_file: Path | None = None) -> int:
    print(f"[Pipeline] Running: {' '.join(cmd)}", flush=True)
    if log_file is None:
        return subprocess.run(cmd, env=env, cwd=str(REPO_ROOT)).returncode
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        return proc.wait()


def print_status(gcp_project: str, region: str, gcs_prefix: str, env: dict[str, str], tag_sfx: str = "") -> int:
    print("=== Cloud Batch Job Summary ===", flush=True)
    for prefix, label in (
        ("p2b-", "Phase 2B (All)"),
        ("p2b-dysgu", "Phase 2B (Dysgu)"),
        ("p4-fast", "Phase 4 (1:5/1:20 CRAM)"),
        ("p5-extrap", "Phase 5 (462k CRAM)"),
        ("p-para-", "Parascopy Dark-Genome"),
    ):
        res = subprocess.run(
            ["gcloud", "batch", "jobs", "list", f"--location={region}", f"--filter=name:{prefix}", "--format=value(status.state)"],
            env=env,
            capture_output=True,
            text=True,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        counts: dict[str, int] = {}
        for st in lines:
            counts[st] = counts.get(st, 0) + 1
        print(f"  {label}: {counts if counts else 'none'}", flush=True)

    print("\n=== GCS Artifact Counts ===", flush=True)
    checks = [
        ("Phase 2B Manta VCFs", f"{gcs_prefix}/phase2b/manta/*.diploidSV.vcf.gz"),
        ("Phase 2B CNVpytor 1kb", f"{gcs_prefix}/phase2b/cnvpytor/*.calls_1kb.tsv"),
        ("Phase 2B Dysgu VCFs", f"{gcs_prefix}/phase2b/dysgu/*.dysgu.vcf.gz"),
        (f"Phase 3{tag_sfx} SV Map", f"{gcs_prefix}/phase3{tag_sfx}/phase3_sv_signature_map.tsv"),
        (f"Phase 4{tag_sfx} (1:5) Shards", f"{gcs_prefix}/phase4{tag_sfx}/npz_1to5/shard_*.npz"),
        (f"Phase 5{tag_sfx} (462k) Shards", f"{gcs_prefix}/phase5{tag_sfx}/npz_462k/shard_*.npz"),
        ("Parascopy Tier 2 Shards", f"{gcs_prefix}/parascopy/tier2_npz/shard_*.npz"),
        ("Parascopy Tier 3 Shards", f"{gcs_prefix}/parascopy/tier3_npz/shard_*.npz"),
    ]
    for label, pattern in checks:
        res = subprocess.run(["gsutil", "-u", gcp_project, "ls", pattern], env=env, capture_output=True, text=True)
        n = len([ln for ln in res.stdout.splitlines() if ln.strip()]) if res.returncode == 0 else 0
        print(f"  {label}: {n}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Turnkey orchestrator for the unbiased SV/CNV discovery pipeline.")
    parser.add_argument(
        "--phase",
        choices=[
            "1", "2a", "2b", "3", "4-submit", "4-analyze", "5-submit", "5-analyze",
            "parascopy-stage", "parascopy-pilot", "parascopy-fit-rccx",
            "parascopy-tier2-submit", "parascopy-tier2-analyze",
            "parascopy-tier3-submit", "parascopy-tier3-analyze",
        ],
        help="Pipeline phase to execute.",
    )
    parser.add_argument("--status", action="store_true", help="Print live Cloud Batch & GCS progress across all phases.")
    parser.add_argument("--gcs-prefix", default=DEFAULT_GCS_PREFIX, help="Base GCS prefix for all pipeline artifacts.")
    parser.add_argument("--gcp-project", default=DEFAULT_PROJECT, help="GCP billing / requester-pays project.")
    parser.add_argument("--region", default=DEFAULT_REGION, help="GCP Cloud Batch region (default: us-east4).")
    parser.add_argument("--data-dir", default="data_pure_heds_sv", help="Local workspace directory for intermediate manifests.")
    parser.add_argument("--nat-manifest", default="data_refined_opt12_ge2/manifest_natural_prevalence.parquet")
    parser.add_argument("--match-ratio", type=int, default=5, help="Control:case ratio for Phase 4 / Parascopy Tier 2 (default: 5).")
    parser.add_argument("--n-shards", type=int, default=None, help="Cloud Batch shards (default: 200 for Parascopy Tier 2, 50 for Phase 5, 100 otherwise).")
    parser.add_argument("--run-tag", default="v2", help="Artifact prefix tag isolating Phase 3-5 outputs (default: v2; '' for legacy).")
    parser.add_argument("--retries", type=int, default=0, help="Client-side dsub retries per task (0=async fire-and-forget, default; >0 auto-enables --wait).")
    parser.add_argument("--dysgu-machine-type", default="n2-standard-8", help="Machine type for Phase 2B Dysgu tasks (default: n2-standard-8).")
    parser.add_argument("--dysgu-threads", type=int, default=8, help="Threads for Phase 2B Dysgu tasks (default: 8).")
    parser.add_argument("--n-phase5-targets", type=int, default=40, help="Top deduplicated Phase 4 loci forwarded to Phase 5 (default: 40).")
    parser.add_argument("--discovery-cases-tsv", default="data_pure_heds_sv/phase2b_uncalled_pure_cases.tsv", help="Phase 2B discovery cases TSV for held-out Phase 5 validation.")
    parser.add_argument("--min-cases", type=int, default=3, help="Minimum recurrent case count in Phase 3 (default: 3).")
    parser.add_argument("--skip-manta", action="store_true", help="Skip Manta submission in Phase 2A/2B.")
    parser.add_argument("--skip-cnvpytor", action="store_true", help="Skip CNVpytor submission in Phase 2A/2B.")
    parser.add_argument("--skip-dysgu", action="store_true", help="Skip Dysgu submission in Phase 2A/2B.")
    parser.add_argument("--gatk-sv-union-tsv", default="", help="Optional AoU_srWGS_SV.v9 union TSV for Phase 3.")
    parser.add_argument("--vntr-catalog-tsv", default="sv/resources/vntrs_grch38_expanded.tsv", help="Expanded coding/regulatory VNTR GRCh38 catalog TSV for Phase 3.")
    parser.add_argument("--loci-mode", default="panel", choices=["panel", "all168"], help="Parascopy locus set: 18-gene panel or all 168 loci.")
    args = parser.parse_args()

    n_shards = (
        args.n_shards
        if args.n_shards is not None
        else (200 if args.phase == "parascopy-tier2-submit" else (50 if args.phase == "5-submit" else 100))
    )
    tag_sfx = f"_{args.run_tag}" if args.run_tag else ""
    phase3_gcs = f"{args.gcs_prefix}/phase3{tag_sfx}"
    phase4_gcs = f"{args.gcs_prefix}/phase4{tag_sfx}"
    phase5_gcs = f"{args.gcs_prefix}/phase5{tag_sfx}"

    env = build_env()
    logs_dir = REPO_ROOT / "logs"

    if args.status:
        return print_status(args.gcp_project, args.region, args.gcs_prefix, env, tag_sfx=tag_sfx)

    if not args.phase:
        parser.print_help()
        return 1

    py_ana = pick_python(prefer_dsub=False)
    py_dsub = pick_python(prefer_dsub=True)

    if args.phase == "1":
        cmd = [
            py_ana, str(SCRIPTS_DIR / "build_pure_heds_cohort.py"),
            "--nat-manifest", args.nat_manifest,
            "--gcp-project", args.gcp_project,
            "--data-out-dir", args.data_dir,
            "--summary-out-csv", "sv/results/phase1_cohort_summary.csv",
        ]
        rc = run_step(cmd, env, logs_dir / "pipeline_phase1.log")
        if rc == 0:
            subprocess.run(["gsutil", "-u", args.gcp_project, "-m", "cp", "-r", args.data_dir, f"{args.gcs_prefix}/phase1/"], env=env, check=True)
            subprocess.run(["gsutil", "-u", args.gcp_project, "cp", "sv/results/phase1_cohort_summary.csv", f"{args.gcs_prefix}/phase1/"], env=env, check=True)
        return rc

    if args.phase == "2a":
        cmd = [
            py_dsub, str(SCRIPTS_DIR / "run_phase2a_pilot5_dsub.py"),
            "--pilot-tsv", f"{args.data_dir}/phase2a_pilot5_cases.tsv",
            "--out-gcs-prefix", f"{args.gcs_prefix}/phase2a_pilot5",
            "--gcp-project", args.gcp_project,
            "--region", args.region,
        ]
        if args.skip_manta:
            cmd.append("--skip-manta")
        if args.skip_cnvpytor:
            cmd.append("--skip-cnvpytor")
        if args.skip_dysgu:
            cmd.append("--skip-dysgu")
        return run_step(cmd, env, logs_dir / "pipeline_phase2a.log")

    if args.phase == "2b":
        cmd = [
            py_dsub, str(SCRIPTS_DIR / "run_phase2b_474cases_dsub.py"),
            "--cases-tsv", f"{args.data_dir}/phase2b_uncalled_pure_cases.tsv",
            "--out-gcs-prefix", f"{args.gcs_prefix}/phase2b",
            "--gcp-project", args.gcp_project,
            "--region", args.region,
            "--machine-type", "n2-standard-8",
            "--threads", "8",
            "--dysgu-machine-type", args.dysgu_machine_type,
            "--dysgu-threads", str(args.dysgu_threads),
            "--retries", str(args.retries),
            "--chunk-size", "250",
        ]
        if args.skip_manta:
            cmd.append("--skip-manta")
        if args.skip_cnvpytor:
            cmd.append("--skip-cnvpytor")
        if args.skip_dysgu:
            cmd.append("--skip-dysgu")
        return run_step(cmd, env, logs_dir / "pipeline_phase2b.log")

    if args.phase == "3":
        cmd = [
            py_ana, str(SCRIPTS_DIR / "build_phase3_sv_map.py"),
            "--phase2b-gcs", f"{args.gcs_prefix}/phase2b",
            "--gcp-project", args.gcp_project,
            "--min-cases", str(args.min_cases),
            "--vntr-catalog-tsv", args.vntr_catalog_tsv,
            "--data-out-dir", args.data_dir,
            "--summary-out-csv", "sv/results/phase3_sv_map_summary.csv",
            "--out-gcs", phase3_gcs,
        ]
        if args.gatk_sv_union_tsv:
            cmd.extend(["--gatk-sv-union-tsv", args.gatk_sv_union_tsv])
        return run_step(cmd, env, logs_dir / "pipeline_phase3.log")

    if args.phase == "4-submit":
        cmd = [
            py_dsub, str(SCRIPTS_DIR / "run_phase4_1to20_dsub.py"),
            "--matched-parquet", f"{args.data_dir}/manifest_pure_1to20.parquet",
            "--sv-map-gcs", f"{phase3_gcs}/phase3_sv_signature_map.tsv",
            "--out-gcs-prefix", phase4_gcs,
            "--gcp-project", args.gcp_project,
            "--region", args.region,
            "--match-ratio", str(args.match_ratio),
            "--n-shards", str(n_shards),
            "--machine-type", "n2-standard-8",
            "--threads", "8",
            "--retries", str(args.retries),
        ]
        return run_step(cmd, env, logs_dir / "pipeline_phase4_submit.log")

    if args.phase == "4-analyze":
        cmd = [
            py_ana, str(SCRIPTS_DIR / "analyze_phase4_discovery.py"),
            "--npz-gcs", f"{phase4_gcs}/npz_1to{args.match_ratio}",
            "--out-gcs", phase4_gcs,
            "--matched-parquet", f"{args.data_dir}/manifest_pure_1to20.parquet",
            "--sv-map-tsv", f"{args.data_dir}/phase3_sv_signature_map.tsv",
            "--gcp-project", args.gcp_project,
            "--n-phase5-targets", str(args.n_phase5_targets),
            "--out-csv", f"sv/results/phase4_top_1to{args.match_ratio}_hits.csv",
            "--vntr-out-csv", "sv/results/phase4_coding_vntr_hits.csv",
            "--phase5-targets-tsv", f"{args.data_dir}/phase5_target_svs.tsv",
        ]
        return run_step(cmd, env, logs_dir / "pipeline_phase4_analyze.log")

    if args.phase == "5-submit":
        cmd = [
            py_dsub, str(SCRIPTS_DIR / "run_phase5_463k_dsub.py"),
            "--nat-parquet", f"{args.data_dir}/manifest_pure_natural.parquet",
            "--targets-tsv", f"{args.data_dir}/phase5_target_svs.tsv",
            "--out-gcs-prefix", phase5_gcs,
            "--gcp-project", args.gcp_project,
            "--region", args.region,
            "--n-shards", str(n_shards),
            "--retries", str(args.retries),
        ]
        return run_step(cmd, env, logs_dir / "pipeline_phase5_submit.log")

    if args.phase == "5-analyze":
        cmd = [
            py_ana, str(SCRIPTS_DIR / "analyze_phase5_463k.py"),
            "--npz-gcs", f"{phase5_gcs}/npz_462k",
            "--out-gcs", phase5_gcs,
            "--nat-parquet", f"{args.data_dir}/manifest_pure_natural.parquet",
            "--targets-tsv", f"{args.data_dir}/phase5_target_svs.tsv",
            "--discovery-cases-tsv", args.discovery_cases_tsv,
            "--gcp-project", args.gcp_project,
            "--out-csv", "sv/results/phase5_full463k_verified_hits.csv",
            "--clinical-csv", "sv/results/phase5_clinical_validation.csv",
        ]
        return run_step(cmd, env, logs_dir / "pipeline_phase5_analyze.log")

    para_gcs = f"{args.gcs_prefix}/parascopy"
    if args.phase in ("parascopy-stage", "parascopy-pilot", "parascopy-fit-rccx", "parascopy-tier2-submit", "parascopy-tier3-submit"):
        mode_map = {
            "parascopy-stage": "stage",
            "parascopy-pilot": "pilot",
            "parascopy-fit-rccx": "fit-rccx",
            "parascopy-tier2-submit": "tier2",
            "parascopy-tier3-submit": "tier3",
        }
        mode = mode_map[args.phase]
        py_exec = py_ana if mode == "stage" else py_dsub
        cmd = [
            py_exec, str(SCRIPTS_DIR / "run_parascopy_dsub.py"),
            "--mode", mode,
            "--loci-mode", args.loci_mode,
            "--pilot-tsv", f"{args.data_dir}/phase2a_pilot5_cases.tsv",
            "--matched-parquet", f"{args.data_dir}/manifest_pure_1to20.parquet",
            "--nat-parquet", f"{args.data_dir}/manifest_pure_natural.parquet",
            "--targets-txt", f"{args.data_dir}/parascopy_tier3_targets.txt",
            "--out-gcs-prefix", para_gcs,
            "--gcp-project", args.gcp_project,
            "--region", args.region,
            "--match-ratio", str(args.match_ratio),
            "--n-shards", str(n_shards),
            "--retries", str(args.retries),
        ]
        return run_step(cmd, env, logs_dir / f"pipeline_{args.phase}.log")

    if args.phase in ("parascopy-tier2-analyze", "parascopy-tier3-analyze"):
        tier = "2" if args.phase == "parascopy-tier2-analyze" else "3"
        cmd = [
            py_ana, str(SCRIPTS_DIR / "analyze_parascopy_cn.py"),
            "--tier", tier,
            "--gcs-prefix", para_gcs,
            "--matched-parquet", f"{args.data_dir}/manifest_pure_1to20.parquet",
            "--nat-parquet", f"{args.data_dir}/manifest_pure_natural.parquet",
            "--gcp-project", args.gcp_project,
            "--targets-out", f"{args.data_dir}/parascopy_tier3_targets.txt",
        ]
        return run_step(cmd, env, logs_dir / f"pipeline_{args.phase}.log")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
