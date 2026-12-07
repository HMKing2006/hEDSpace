# hEDSpace Structural Variant (SV) & Copy Number Variant (CNV) Discovery Pipeline

A **disease-portable, 100% unbiased, cost-efficient** workflow for discovering and verifying genome-wide structural variants (`DEL`, `DUP`, `INS`, `INV`, `BND` $\ge 50\text{ bp}$) and copy number variants ($\ge 1\text{ kb}$) across autosomes and `chrX` in *All of Us* Controlled Tier v9 (CDRv9) short-read WGS (`srWGS`).

> **Why this pipeline exists:** In *All of Us* CDRv9, pre-called GATK-SV genotypes (`AoU_srWGS_SV.v9`) cover only ~21% of WGS participants (`96,405` individuals), leaving ~80% of cases for rare/understudied diseases uncalled. Calling SVs de novo across thousands of control CRAMs costs thousands of dollars. This pipeline solves both problems by running **case-only de novo calling (`Manta` + `CNVpytor` + `Dysgu`)**, collapsing all recurrent (`n >= 3`) SVs (+ optional `AoU_srWGS_SV.v9` union) into a **portable WGS signature map**, genotyping cases and matched controls **identically** with fast parallel `samtools -M -L` sweeps + adaptive / sex-stratified `chrX` calling, and extrapolating top hits directly across **all ~462,000 clean controls**.

---

## Architecture Overview

| Phase | Purpose | Compute & Cost (hEDS Benchmark) | Primary Script |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Build pure case/control cohort (excluding Mendelian mimics & cryptic relatives) + batch-balanced **1:20 matching** (`site_id`, ancestry, sex, age, `PC1–5`). | 4-vCPU VM, ~1 min (< \$0.10) | `sv/scripts/build_pure_heds_cohort.py` |
| **Phase 2A** | **5-sample pilot** of `Manta 1.6.0` + `CNVpytor 1.3.2` + `Dysgu 1.10.0` on GCP Cloud Batch (`--preemptible`) to verify containers, private-IP VPC, and exact per-CRAM cost. | Preemptible workers, ~1–1.5 hr (< \$1) | `sv/scripts/run_phase2a_pilot5_dsub.py` |
| **Phase 2B** | **Case-only de novo SV/CNV calling** (`Manta` + `CNVpytor` + native-CRAM `Dysgu`, `chr1–22 + chrX`) on all uncalled pure cases (`N = 474` in hEDS). Outputs permanently archived in GCS. | `n2-standard-8` / `n2-standard-4` Spot Batch (`Manta+CNVpytor` ~\$70–\$85; `Dysgu` add-on ~\$8–\$15) | `sv/scripts/run_phase2b_474cases_dsub.py` |
| **Phase 3** | Merge all case `Manta` + `CNVpytor` + `Dysgu` calls (+ optional `AoU_srWGS_SV.v9` union) & **734 coding VNTRs** (`sv/resources/coding_vntrs_grch38_734.tsv`: `ACAN`, `MUC1`, `LPA`, `ELN`, `COL6A3`, etc.), keep all **`n >= 3` recurrent SVs**, emit dual `sr`+`ratio` features for `200–999 bp` `DEL`/`DUP`s sharing `locus_id`. | 4-vCPU VM, ~2–3 min (< \$0.10) | `sv/scripts/build_phase3_sv_map.py` |
| **Phase 4** | **Apples-to-apples CRAM genotyping** of all `n >= 3` SVs & coding VNTRs across all cases + matched controls (`1:5` or `1:20`) via parallel `samtools view -M -L`, adaptive baseline `ratio` thresholds, sex-stratified `chrX` calling, and continuous VNTR dosage regression (`phase4_coding_vntr_hits.csv`). | 100 preemptible `n2-standard-8` shards, ~1.7 hr (~\$11–\$18) | `sv/scripts/run_phase4_1to20_dsub.py` + `analyze_phase4_discovery.py` |
| **Phase 5** | **Full-cohort (`~462,609` clean controls) direct CRAM extrapolation** of top unique-locus Phase 4 hits + full `genomics_metrics.tsv` `M3` batch adjustment + sex-stratified `chrX`. | 50–100 preemptible 4-vCPU shards, ~1–3 hr (~\$10–\$16) | `sv/scripts/run_phase5_463k_dsub.py` + `analyze_phase5_463k.py` |
| **Phase 6** | AoU $\ge 20$ compliance check, GCS archiving, export of aggregate CSVs to `sv/results/`, VM shutdown, and PDF report compilation. | Local (< \$0.01) | `sv/report/sv_cnv_hedspace_report.tex` |

---

## Prerequisites (*All of Us* Verily Workbench / CDRv9)

1. **Workspace Environment:** Standard AoU Jupyter Compute Engine VM (`us-east4`, with `dsub`, `gcloud`, `samtools >= 1.15`, `bcftools`, `plink2`, and `bedtools` pre-installed).
2. **CDRv9 Controlled Tier Assets (auto-referenced by default):**
   - CRAM manifest: `gs://vwb-aou-datasets-controlled/v9/wgs/cram/manifest.csv`
   - Sequencing QC/batch metadata: `gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/qc/genomics_metrics.tsv`
   - Cryptic relatedness: `gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/aux/relatedness/samples_relatedness.tsv`
   - Pre-called GATK-SV catalog (cross-check): `gs://vwb-aou-datasets-controlled/v9/wgs/short_read/structural_variants/vcf/full/AoU_srWGS_SV.v9.chr*.vcf.gz`
   - GRCh38 reference FASTA: `gs://gcp-public-data--broad-references/hg38/v0/Homo_sapiens_assembly38.fasta`
3. **Python Environment:**
   ```bash
   git clone https://github.com/HMKing2006/hEDSpace.git && cd hEDSpace
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```
   *(All Cloud Batch containers use public GCR images compatible with AoU's `--use-private-address` VPC: Broad's `gatk-sv/manta`, `gatk-sv/sv-pipeline`, and `mirror.gcr.io/library/python:3.11-slim` with an offline GCS wheel/resource bundle for `CNVpytor`.)*

---

## Step-by-Step Reproduction (Single-Command Orchestrator)

Every phase is encapsulated in [`sv/run_pipeline.py`](run_pipeline.py)—no manual `dsub`, `gcloud`, or `PATH` incantations required:

```bash
# 1. Build pure hEDS cohort (excluding Marfan, cEDS, vEDS, OI, Stickler, Q90-Q99, relatives) + 1:20 match
python3 sv/run_pipeline.py --phase 1

# 2A. Run 5-sample Manta + CNVpytor pilot (< $1) to verify environment & timing
python3 sv/run_pipeline.py --phase 2a

# 2B. Launch case-only Manta + CNVpytor across all uncalled pure cases (idempotent: skips completed outputs)
python3 sv/run_pipeline.py --phase 2b

# Check live Cloud Batch & GCS progress at any time (and keep your Jupyter VM Stopped between checks!)
python3 sv/run_pipeline.py --status

# 3. Merge all case VCFs + CNVpytor tables into the unbiased n >= 3 WGS SV/CNV signature map
python3 sv/run_pipeline.py --phase 3

# 4. Submit fast parallel CRAM genotyping shards (1:5 default, or --match-ratio 20), then run association
python3 sv/run_pipeline.py --phase 4-submit --match-ratio 5 --n-shards 100
python3 sv/run_pipeline.py --phase 4-analyze --match-ratio 5

# 5. Extrapolate top Phase 4 hits directly across all ~462,609 clean controls + M3 batch & EHR validation
python3 sv/run_pipeline.py --phase 5-submit --n-shards 50
python3 sv/run_pipeline.py --phase 5-analyze
```

> **Cost-saving tip:** All Cloud Batch phases (`2a`, `2b`, `4-submit`, `5-submit`, and `parascopy-*`) run asynchronously on GCP Cloud Batch. Stop your interactive Jupyter VM immediately after submitting and only start it for ~2 minutes when checking `--status` or running `--phase 3` / `4-analyze` / `5-analyze`.

### Optional Dark-Genome Layer: Paralog-Aware `Parascopy` (`TPSAB1/TPSB2`, `RCCX/TNXB`, `C4A`, +165 Segdup Loci)

Standard short-read callers (`Manta`, `CNVpytor`, `Dysgu`, `Wham`) fail inside high-identity segmental duplications (`MAPQ = 0`). The optional `Parascopy` layer (`sv/scripts/parascopy_worker.py`, `run_parascopy_dsub.py`, `analyze_parascopy_cn.py`) resolves aggregate (`agCN`) and paralog-specific (`psCN`) copy numbers across `18` curated CTD/immune loci (`--loci-mode panel`, ~\$4–\$8) or all `168` dark-genome loci (`--loci-mode all168`):

```bash
python3 sv/run_pipeline.py --phase parascopy-stage                      # Stage Zenodo GRCh38_v1.7 + 1KGP models + offline wheels
python3 sv/run_pipeline.py --phase parascopy-pilot                      # 5-CRAM pilot (< $0.50)
python3 sv/run_pipeline.py --phase parascopy-fit-rccx                   # Fit custom RCCX_TNXB (TNXB/TNXA) model on 150 controls (< $1.50)
python3 sv/run_pipeline.py --phase parascopy-tier2-submit --loci-mode panel
python3 sv/run_pipeline.py --phase parascopy-tier2-analyze              # Exports sv/results/parascopy_tier2_1to5_hits.csv
python3 sv/run_pipeline.py --phase parascopy-tier3-submit               # Optional 463k verification on top Tier 2 hits
python3 sv/run_pipeline.py --phase parascopy-tier3-analyze              # Exports sv/results/parascopy_tier3_463k_verified.csv
```

---

## Porting This Method to Another Disease

This pipeline is completely disease-agnostic. To run an unbiased SV/CNV discovery study for **any other disease** (e.g., POTS, ME/CFS, SLE, Fibromyalgia, Marfanoid syndromes) in *All of Us*:

1. **Prepare a natural-prevalence cohort manifest** (`manifest_natural_prevalence.parquet`) with columns `person_id`, `is_heds_case` (or `label`: `1 = case`, `0 = clean control`), `age_years`, `sex_at_birth`, `ancestry_pred`, and `pc_1..pc_5` (using `scripts/build_cohort_manifest.py` with your target disease ICD-10 codes and control exclusions).
2. **Update Mendelian/mimic exclusion codes** in `sv/scripts/build_pure_heds_cohort.py` (`query_mendelian_exclusion_ids`) if your target disease has known monogenic mimics to remove from both cases and controls.
3. **Run the entire pipeline pointing to a new GCS prefix & local data directory:**
   ```bash
   python3 sv/run_pipeline.py --phase 1 \
     --nat-manifest data_my_disease/manifest_natural_prevalence.parquet \
     --data-dir data_my_disease_sv \
     --gcs-prefix gs://<your-bucket>/artifacts_my_disease_sv
   ```
   Then run `--phase 2a`, `2b`, `3`, `4-submit`, `4-analyze`, `5-submit`, and `5-analyze` with the same `--data-dir` and `--gcs-prefix` flags.

---

## Repository Structure & Outputs

```text
sv/
├── README.md                              # This guide
├── PLAN.md                                # Experimental architecture & cost/runtime plan
├── DECISION_LOG.md                        # Chronological log of all methodological decisions
├── run_pipeline.py                        # Single-command orchestrator (Phases 1-5 + --status)
├── scripts/
│   ├── build_pure_heds_cohort.py          # Phase 1: Pure cohort exclusions + 1:20 batch-balanced match
│   ├── run_phase2a_pilot5_dsub.py         # Phase 2A: 5-sample Manta + CNVpytor pilot
│   ├── run_phase2b_474cases_dsub.py       # Phase 2B: Case-only Manta + CNVpytor Cloud Batch launcher
│   ├── build_phase3_sv_map.py             # Phase 3: Merge case VCFs -> portable n>=3 SV signature map
│   ├── phase4_cram_worker.py              # Phase 4 worker: parallel samtools -M -L (req511 / req14)
│   ├── run_phase4_1to20_dsub.py           # Phase 4 launcher: 100-shard CRAM genotyping
│   ├── analyze_phase4_discovery.py        # Phase 4 analysis: 45k-SV GWAS + Phase 5 target selection
│   ├── scan_sv_cnv_matched.py             # Prior study: AoU_srWGS_SV.v9 1:20 matched scan (75 cases)
│   ├── validate_sv_cnv_hits.py            # Prior study: 81k GATK-SV QC + EHR/tryptase validation
│   ├── genotype_sv_from_crams.py          # Prior study: Independent 480-case CRAM replication
│   └── audit_trim52_batch.py              # Prior study: TRIM52 genomics_metrics.tsv M0-M3 batch audit
├── results/                               # AoU-compliant (>= 20 masked) aggregate CSVs
│   ├── phase1_cohort_summary.csv
│   ├── phase2a_pilot5_benchmark.csv
│   ├── phase3_sv_map_summary.csv
│   ├── phase4_top_1to5_hits.csv           # Generated after Phase 4 completes
│   └── phase5_full463k_verified_hits.csv  # Generated after Phase 5 completes
└── report/
    ├── sv_cnv_hedspace_report.pdf         # Full synthesis report
    ├── sv_cnv_hedspace_report.tex
    └── figures/
```

---

## All of Us Data Governance & Compliance
- **Zero participant-level data in Git:** All individual VCFs, CRAM manifests, and `.npz` genotype matrices remain strictly inside the controlled AoU workspace GCS bucket.
- **$\ge 20$ Cell Suppression:** Every CSV exported to `sv/results/` and every summary printed to stdout enforces `safe_count()` masking any non-zero participant count `< 20` as `<20`.
- **Reproducibility:** Full genome-wide Phase 4 summary statistics (`phase4_all_45k_sumstats.tsv.gz`) are archived in GCS so optional downstream analyses (e.g., `MAGMA`/GSEA unbiased pathway enrichment) can be run later in minutes without re-streaming any CRAMs.
