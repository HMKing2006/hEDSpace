# hEDSpace SV & CNV Project Decision Log

This log records all key experimental, statistical, and architectural decisions for the **hEDSpace Structural Variant (SV) & Copy Number Variant (CNV)** investigation in *All of Us* Controlled Tier v9 (CDRv9). All counts and outputs strictly comply with the *All of Us* Data and Statistics Dissemination Policy ($\ge 20$ cell suppression, zero participant IDs, zero standalone `559`).

---

## 2026-12-02 — Initial Unbiased Autosomal SV/mCNV Scan (`AoU_srWGS_SV.v9`, 1:20 Matched)
- **Context:** After null predictive lift from SNV/indel models and null rare SNV enrichment across 44 canonical Mendelian EDS/CTD genes (`OR = 1.098, p = 0.539`), we initiated an unbiased genome-wide SV & multiallelic CNV scan using CDRv9 `AoU_srWGS_SV.v9` (`96,405` participants; `75` hEDS cases + `1,579` 1:20 matched clean controls).
- **Decisions & Fixes (`sv/scripts/scan_sv_cnv_matched.py`):**
  1. Reduced PC covariates from `PC1–10` to `PC1–5` (`--vif 100`) to resolve `plink2 --glm` `VIF_TOO_HIGH` (`pc_8` VIF `62.21`) and `<10x predictor count` warnings with `75` cases.
  2. Included `FILTER=MULTIALLELIC` alongside `PASS,.` in `bcftools view` because GATK-SV tags multiallelic `SVTYPE=CNV` (`FORMAT/CN`) sites as `MULTIALLELIC`.
  3. Added single-pass 4-thread `bcftools view` sample subsetting down to `1,654` samples before metadata/`plink2`/mCNV scanning (`chr22` pilot cut from 18 min to 9.2 min).
- **Outcome (`chr1–chr22`, 9.56 hrs):** Tested **`40,675` biallelic SVs** ($\lambda_{\text{GC}} = 0.6904$, 1 Bonferroni, 2 FDR $< 0.05$: `TRIM52` 351 bp DUP & `PLCB1` 82 bp DUP; 12 suggestive; plus `TPSAB1/TPSB2/TPSD1` 45.6 kb `copy_gain` DUP in top 200) and **`563` multiallelic CNVs** (null genome-wide, $\lambda_{\text{GC}} = 1.0203$, 0 FDR $< 0.05$). Archived in `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_refined_opt12_ge2/sv_cnv_matched/`.

---

## 2026-12-03 — Step 1 Technical QC (Full `81,249` SV Cohort) & Step 2 Clinical/Tryptase Validation
- **Decision (`sv/scripts/validate_sv_cnv_hits.py`):** Audited the top 25 biallelic hits + `TPSAB1` across all **`81,249` natural-prevalence SV participants** (`75` cases vs. `81,174` clean controls) for GATK-SV evidence channels, control HWE, differential missingness, GQ, cryptic relatedness (`samples_relatedness.tsv`), `chr16p13.3` LD, five EHR comorbidity domains, and clinical serum tryptase.
- **Key Outcomes:**
  - **14/25 nominal hits filtered** as severe control HWE violations ($p < 10^{-4}$ to $10^{-71}$, e.g. `ZNF469`, `OR11H12`, `NXPE4`, `GRIK2`) or 1:20 control sampling flukes (`ZFP42`, `BMPER`, `ETNK1`).
  - **`TPSAB1/TPSB2/TPSD1` (45.6 kb DUP)** passed every technical QC check (`depth+manta`, 4 evidence channels, HWE `p = 0.156`, 0% missing, 0 related case carriers), strengthened in 81k (`OR = 8.78, p = 3.33e-5`), was independent of `CACNA1H` (`r^2 = 0.0000`), and orthogonally validated across 500 carriers via **MCAS/anaphylaxis (`OR = 2.50, p_adj = 4.56e-3`)** and **elevated serum tryptase (`p = 9.59e-3`)**.
  - **`TRIM52` (351 bp DUP)** and **`PLCB1` (82 bp DUP)** survived 81k (`OR = 8.21, p = 1.89e-11` and `OR = 12.00, p = 1.79e-7`, 0 related case carriers), but `TRIM52` carried `HIGH_SR_BACKGROUND = 1` and showed null clinical/tryptase enrichment across 1,415 carriers.

---

## 2026-12-03 — Method 1: 100% Independent 480-Case Targeted CRAM Genotyping
- **Context:** Only `75 / 555` hEDS cases overlapped `AoU_srWGS_SV.v9`, whereas **100% (`555 / 555`)** have indexed `srWGS` CRAMs (`v9/wgs/cram/manifest.csv`).
- **Decision (`sv/scripts/genotype_sv_from_crams.py`):** Built a parallel GCS CRAM streamer (`samtools bedcov` + `samtools view --input-fmt-option required_fields=511` with `GCS_OAUTH_TOKEN` + `GCS_REQUESTER_PAYS_PROJECT` + GRCh38 FASTA), calibrated on `254` SV-called samples (`AUC = 0.973–1.000` across all 6 SVs), and tested **all `480` independent hEDS cases vs. `960` independent matched controls**.
- **Key Outcomes:**
  - **`CACNA1H` (`OR = 1.08, p = 0.88`) and `BRD1` (`OR = 0.84, p = 0.62`) ruled out** as discovery winner's-curse false positives.
  - **`TPSAB1` recovered true general-population H$\alpha$T prevalence (`4.17%` controls vs. `5.21%` independent hEDS cases, `OR = 1.25, p = 0.39`)**, demonstrating that GATK-SV (`0.31%` AF) severely under-calls segmental duplications and that `TPSAB1` has a modest unselected effect concentrated in the MCAS/tryptase-elevated subgroup.
  - **`PLCB1` (`OR = 2.39, p = 0.153`) and `NUDT12` (`OR = 2.32, p = 0.133`)** calibrated at `AUC = 1.000` and remained directionally consistent (~2.3–2.4×) but rare/underpowered at `N = 960` controls.
  - **`TRIM52`** replicated in Draw 1 at `7.29%` vs. `3.96%` (`OR = 1.90, p = 0.0080`), triggering an immediate AoU sequencing-metadata batch audit.

---

## 2026-12-04 — `TRIM52` AoU Sequencing-Metadata & Multi-Center Batch Audit
- **Decision (`sv/scripts/audit_trim52_batch.py`):** Adjusted `TRIM52` in both the 81k discovery cohort and the 480-case independent CRAM cohort (fresh 960-control Draw 2) for `genomics_metrics.tsv` (`site_id`: `bi`/`bcm`/`uw`, 7 numeric WGS QC metrics, collection year, sample source — up to 41 covariates).
- **Outcome:** `TRIM52` **survived all metadata adjustments** (`OR = 8.21 → 8.50, p = 1.47e-11` in discovery across all 3 genome centers; `OR = 1.38 → 1.47, p = 0.099` in Draw 2 CRAMs). However, control-draw sensitivity between Draw 1 (`OR = 1.90`) and Draw 2 (`OR = 1.38`) showed its true independent effect is modest (`OR ~ 1.4–1.6`) and requires a larger control pool. Compiled full synthesis report in `sv/report/sv_cnv_hedspace_report.pdf`.

---

## 2026-12-05 — New Experiment Architecture: Full-Cohort Pure-hEDS Case-First De Novo SV/CNV Discovery (`sv/PLAN.md`)
- **Goal:** Discover **brand-new SVs & CNVs** genome-wide (autosomes + `chrX`) across the **full pure hEDS cohort** (`~555` cases, excluding Marfan and other known Mendelian CTD/chromosomal disorders from **both** cases and controls), with **zero candidate-gene pre-filtering** (100% unbiased statistical selection).
- **Key Architectural Decisions:**
  1. **Exclude `n = 1` singletons and `n = 2` doubletons (test all `n >= 3` recurrent SVs/CNVs):** Eliminates singleton ascertainment bias while enabling **case-only de novo calling (`Manta` + `CNVpytor` on ONLY the `~480` uncalled pure hEDS CRAMs)**—cutting compute by ~70% (~\$50–\$100 instead of ~\$250+) without full-CRAM calling on controls.
  2. **Phase 3 Portable WGS Signature Map:** Merge all `~555` case VCFs into a consensus `n >= 3` SV/CNV map with flanking diploid windows and coverage-normalized depth/split-read calling rules (reusable on any GRCh38 WGS).
  3. **Phase 4 Apples-to-Apples 1:20 `plink2 --glm firth-fallback`:** Apply the exact same Phase 3 CRAM genotyper to **both** the `~555` pure cases and `1:20` (`~11,000`) batch-balanced matched controls to prevent caller-mismatch bias (learned from `TPSAB1`) and rescue missed case carriers.
  4. **Phase 5 Direct Full `~463,000`-Control CRAM Extrapolation:** Rather than relying on SNP proxies (which miss untagged/novel SVs) or partial control subsets, directly stream the Phase 3 CRAM map across **all `~463,000` clean controls** for the top ~10–25 Phase 4 hits (~\$5–\$16 across 50 preemptible workers based on our measured `1.4–6.7 CRAM/s` AoU speeds) and regenerate exact full-cohort `OR` and `P` with `M3` batch adjustment.
  5. **Defer Unbiased Pathway Discovery:** Removed pathway discovery from the main run to keep it focused; Phase 4 saves the **full genome-wide summary-statistics table** of all tested `n >= 3` SVs/CNVs to GCS so `MAGMA`/GSEA pathway discovery can be run anytime later in ~5 minutes without re-streaming CRAMs.
  6. **Repository Organization:** Consolidated all SV scripts (`sv/scripts/`), PDF report & figures (`sv/report/`), plan (`sv/PLAN.md`), and this decision log (`sv/DECISION_LOG.md`) into a dedicated `sv/` directory.

---

## 2026-12-05 — Phase 1 Complete, Phase 2A 5-Sample Pilot Benchmarked, & Phase 2B Launched (`474` Pure hEDS Cases)
- **Phase 1 Catch & Fix (`sv/scripts/build_pure_heds_cohort.py`):** Initial pass excluded `Q79.60` ("EDS, unspecified"), inadvertently dropping ~300 historical pre-2018 hEDS patients who also carry `>= 2` `Q79.62` codes. Narrowed case exclusions strictly to true non-hEDS Mendelian/chromosomal disorders (`Q87.4%` Marfan, `Q79.61` cEDS, `Q79.63` vEDS, `Q78.0%` OI, `Q78.8/Q78.9` Stickler/chondro, `Q90–Q99`), yielding **`547` pure hEDS cases** (`73` in `AoU_srWGS_SV.v9`, **`474` uncalled** for Phase 2B; `0` cryptic relatives), **`10,940` batch-balanced 1:20 controls** (`0` fallback strata across `bcm`/`bi`/`uw`), and **`462,609` pure clean controls** for Phase 5 (`sv/results/phase1_cohort_summary.csv`).
- **Phase 2A 5-Sample Pilot Findings (`sv/results/phase2a_pilot5_benchmark.csv`):**
  1. Verified GCP Cloud Batch (`dsub --provider google-batch --location us-east4 --user-project wb-spotless-pecan-6923 --use-private-address --preemptible`) with Broad's GCR `Manta 1.6.0` image (`us.gcr.io/broad-dsde-methods/gatk-sv/manta:2023-09-14-v0.28.3-beta-3f22f94d`).
  2. Caught and resolved private-IP VPC PyPI/resource isolation for `CNVpytor 1.3.2` by staging all Python 3.11 wheels (`numpy<2`) AND all 7 `cnvpytor/data/*.pytor` GC/mask HDF5 resource files into `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2a_pilot5/ref/cnvpytor_wheels.tar.gz` (`192 MiB`).
  3. Empirical 4-vCPU preemptible benchmarks: **`Manta`** = `98.0 min` compute (`~8,095` `PASS` SVs/genome, `~280` on `chrX`); **`CNVpytor`** = `34.7 min` compute (`~2,314` `1 kb` CNVs, `~394` `10 kb` CNVs, `~141` on `chrX`).
- **Phase 2B Launch Decision (`sv/scripts/run_phase2b_474cases_dsub.py`):** Upgrading Phase 2B workers to **`n2-standard-8` (`8` vCPUs, `-j 8`, `--preemptible --retries 2`)** across all **`474` uncalled pure hEDS cases** (halving per-task runtime to reduce spot preemption risk at roughly identical ~\$70–\$85 cost), saving all individual VCFs and CNVpytor tables permanently in `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/phase2b/{manta,cnvpytor}/`.

---

## 2026-12-06 — Phase 2B Complete (`471/474` Manta + `473/474` CNVpytor) & Phase 3 Unbiased `n >= 3` SV Map Built (`45,342` SVs/CNVs)
- **Phase 2B Outcome:** `944 / 948` tasks succeeded cleanly (`471 / 474` `Manta` VCFs = `3,813,137` `PASS` calls; `473 / 474` `CNVpytor` `1 kb` tables = `180,265` high-confidence calls; only 1 spot preemption out of 948 workers).
- **Phase 3 Outcome (`sv/scripts/build_phase3_sv_map.py`, 114.8s; `sv/results/phase3_sv_map_summary.csv`):**
  - Built an unbiased **`45,342`-site `n >= 3` SV/CNV catalog** across `chr1–22 + chrX` (**`1,844` on `chrX`**): `22,249` `DEL`, `4,258` `DUP`, `12,449` `INS`, `6,386` `BND` (`42,227` `Manta`-only, `2,244` `CNVpytor`-only, `871` both).
  - Partitioned into **`7,076` large CNVs (`>= 1 kb` `DEL`/`DUP`, read-depth `ratio` feature)** and **`38,266` short SVs/`INS`/`BND` (breakpoint `sr` feature)**.
- **Phase 4 Engineering Decision (`sv/scripts/phase4_cram_worker.py` + `sv/scripts/run_phase4_1to20_dsub.py`):**
  - Switched from random per-SV `pysam` seeks to parallel `samtools view -M -L` (`required_fields=511` for `sr`, `required_fields=14` + 10×1 kb sampled windows for `ratio`) inside Broad's `gatk-sv/sv-pipeline` image with pure-Python 8-thread HTTP Range + `os.pwrite` CRAM downloads and `ProcessPoolExecutor` (~`53–60s` scoring/CRAM, zero GIL contention).

---

## 2026-12-06 — Phase 4 Complete (`35,959` SVs Tested) & Phase 5 Launched (`463,156` CRAMs)
- **Phase 4 Outcome (`96 / 100` shards = `3,150` participants: `526` pure cases vs. `2,624` batch-balanced 1:5 controls; `sv/results/phase4_top_1to5_hits.csv`):**
  - Screened **`35,959` SVs/CNVs** across `chr1–22 + chrX` with well-calibrated genome-wide inflation (**$\lambda_{\text{GC}} = 1.0728$**; `0` Bonferroni `< 1.39e-6`, `0` FDR `< 0.05`, **`1` FDR `< 0.10`**, `8` suggestive `< 1e-4`).
  - Top Phase 4 hit: **`HEDS_SV_20464_chr2_DEL`** (`chr2:52,977,642–52,977,717`, `75 bp` Manta `DEL`, `OR_adj = 4.91, P = 1.85e-6, FDR q = 0.066`, `EUR OR = 4.65, EUR P = 5.98e-6`). Other suggestive loci included `HEDS_SV_42804_chr9_DUP` (`29 kb` `CNVpytor` `DUP`, `OR = 0.65, P = 1.29e-5`), `HEDS_SV_11729_chr14_DEL` (`65 bp DEL`, `OR = 2.20, P = 3.10e-5, EUR P = 7.52e-6`), and `chrX` `HEDS_SV_44402_chrX_DEL` (`6.1 kb DEL`, `OR = 0.70, P = 2.93e-4`).
  - Selected the top **`20` clean candidates** (`miss < 5%`, `|diff_miss| < 3%`) into `data_pure_heds_sv/phase5_target_svs.tsv` and updated `sv/scripts/analyze_phase4_discovery.py` to mask `n_cases_disc < 20` as `<20` directly at export time.
- **Phase 5 Bug Catch, Fix & Launch (`sv/scripts/phase5_463k_worker.py`, `p5-extrap---jupyter--261206-183207-27`):**
  - Initial Phase 5 launch failed silently (`ok=0`) because `samtools 1.15.1` inside `gatk-sv/sv-pipeline` rejects `-X cram crai` together with `-L` without positional region args (`Incorrect number of arguments for -X option`). Canceled immediately, dropped `-X` (using `cram_uri` directly or `##idx##`) and added `--input-fmt-option no_ref=1`, verified `3/3` CRAMs (`60/60` finite scores in `6.8s`), and launched all **`100 / 100` Cloud Batch shards** across all **`463,156` CRAMs** (`547` cases + `462,609` pure clean controls; `n2-standard-4` SPOT, `16` threads/VM).

---

## 2026-12-06 — Phase 5 Complete (`N = 355,372` CRAMs) & Phase 6 Final Export
- **Phase 5 Execution (`99 / 100` shards complete, `1` spot preemption `shard_021`, `0` running Batch jobs):**
  - Scored **`355,372` participants** (`398` pure cases vs. **`354,974` pure clean controls**) after a brief ~15-minute `MetadataTokenManager` OAuth token-expiry window mid-run (permanently fixed in `sv/scripts/phase5_463k_worker.py` commit `67a174c` using `expires_in` TTL + retry invalidation).
- **Top Verified Signals Surviving `M3` `genomics_metrics.tsv` Adjustment + `EUR` + All 3 AoU Genome Centers (`sv/results/phase5_full463k_verified_hits.csv`):**
  1. **`CTNND2` (`HEDS_SV_33241_chr5_DUP` / `HEDS_SV_33464_chr5_INS`, `58 bp` intronic `chr5:10,984,536`):** Surpassed genome-wide Bonferroni (`< 1.39e-6`) with **`OR_M3 = 9.713, p = 7.98e-9`** (`OR_M0 = 9.95, p = 5.04e-9`; `EUR OR = 8.03, p = 2.91e-7`; `p_Fisher = 2.41e-5`; control freq `0.206%` / `732` controls), consistent across all 3 AoU Genome Centers (`or_bcm = 8.80`, `or_bi = 7.88`, `or_uw = 13.62`).
  2. **`chr2p16.3` intergenic (`HEDS_SV_20464_chr2_DEL`, `75 bp` `chr2:52,977,642`):** **`OR_M3 = 3.19, p = 3.99e-6`** (`EUR OR = 3.51, p = 1.41e-6`), consistent across all 3 centers (`4.56 / 2.38 / 5.80`).
  3. **`SEC23A` (`42 kb`, `HEDS_SV_11729_chr14_DEL`, `65 bp` `chr14:38,989,033`):** `37` (`9.30%`) cases vs. `12,678` (`3.57%`) controls, **`OR_M3 = 2.164, p = 8.81e-6`** (`EUR OR = 2.22, p = 8.62e-6`, `p_Fisher = 1.80e-7`), consistent across all 3 centers (`2.92 / 2.99 / 1.26`).
  4. **`CATSPERB` (`0 kb`, `HEDS_SV_12052_chr14_DEL`, `66 bp` `chr14:91,668,271`):** **`OR_M3 = 3.222, p = 2.02e-5`** (`EUR OR = 3.52, p = 5.03e-6`), consistent across all 3 centers (`4.02 / 4.08 / 2.50`).
- **Explicit Technical Caveats:**
  - All top 4 replicated signals are short (`58–75 bp`) `sr`-scored SVs; read-level pileup/IGV audit + external biobank replication remain essential before clinical interpretation.
  - `HEDS_SV_44402_chrX_DEL` exhibited an unadjusted vs. sex-adjusted sign flip (`OR_M3 = 0.74` vs. unadjusted `2.23 / 1.90 / 2.91` across sites) due to `XX`/`XY` `chrX` ploidy imbalance between female-predominant hEDS cases and controls, indicating that future `chrX` CNV scans should use sex-stratified (`XX`-only and `XY`-only) calling.
- **Cleanup & Final Exports:** Verified `AoU_Jupyter_ComputeEngine_20261111` **`Stopped`** (`\$0.04/hr`), `0` running Cloud Batch jobs, `0` Dataproc clusters, exported all AoU-compliant CSVs to `sv/results/`, and updated `sv/report/sv_cnv_hedspace_report.pdf`.

---

## 2026-12-06 — Study A→B Cross-Check & V2 Pipeline Upgrade (`Dysgu 1.10.0` + Adaptive/Sex-Stratified Calling)
- **Cross-Check Findings (`sv/scripts/cross_check_studyA_in_studyB.py`, `sv/results/studyA_in_studyB_crosscheck.csv`):**
  - Cross-checked all 6 QC-validated Study A hits inside Study B's `45,342`-SV catalog and `N = 3,216` Phase 4 CRAM matrix (`538` pure cases [`467` unseen outside `AoU_srWGS_SV.v9`] vs. `2,678` 1:5 controls):
    - **`NUDT12` (26.5 kb DEL):** Only Study A hit cleanly recaptured (`99.2%` overlap, `HEDS_SV_32716_chr5_DEL`, rank `#1,398/35,959`), replicating at `OR = 2.12 (p = 0.0395)`, `EUR OR = 2.39 (p = 0.0249)`, unseen `OR = 1.53 (p = 0.323)`.
    - **`TPSAB1` (45.6 kb DUP):** `CNVpytor` truncated it to a noisy `14 kb` internal repeat core (`med_score = 1.123`, `OR = 1.01` at `>= 1.28`, `OR = 1.18` unseen at `>= 1.20`), missing the calibrated `~1.184` full-locus H$\alpha$T signal (`OR = 1.25` in Study A Stage 3).
    - **`TRIM52` (351 bp DUP) & `PLCB1` (82 bp DUP):** Absent from `Manta + CNVpytor` (`< 1 kb` `DUP` blind spot; `PLCB1` was `Wham`-only in GATK-SV).
    - **`CACNA1H` & `BRD1`:** Confirmed ruled out.
- **V2 Architectural Upgrades Implemented (`sv/scripts/` & `sv/run_pipeline.py`):**
  1. **Added Fast Native-CRAM Caller `Dysgu 1.10.0` (instead of `Wham`):** Integrated `dysgu==1.10.0` into `run_phase2a_pilot5_dsub.py`, `run_phase2b_474cases_dsub.py`, and `build_phase3_sv_map.py` (with offline `cp311` manylinux wheel bundling for AoU private-IP VPCs, `PROB >= 0.35`, `TRA -> BND`) to close the `50–1,000 bp` `DUP`/`DEL` blind spot at `~5–8×` lower cost than `Wham`.
  2. **Optional `AoU_srWGS_SV.v9` Union + `200–999 bp` Dual-Feature (`sr` + `ratio`) Mapping:** `build_phase3_sv_map.py` now supports `--gatk-sv-union-tsv` and emits both `sr` and `ratio` rows sharing a `locus_id` for `200–999 bp` `DEL`/`DUP`s (deduped by `locus_id` in Phase 5 target selection).
  3. **Adaptive Ratio & Sex-Stratified `chrX` Genotyping (`analyze_phase4_discovery.py` & `analyze_phase5_463k.py`):** Replaced fixed `0.72`/`1.28` `ratio` thresholds with `compute_adaptive_ratio_threshold()` (filtering collapsed `med < 0.40` / `> 2.50` regions and calibrating around control `median`/`MAD`), added sex-stratified `XX`/`XY` `chrX` calling (`thresh_f`/`thresh_m`), and added threshold-free `p_cont` across all SVs.
  4. **Paralog-Aware Dark-Genome Module (`Parascopy` — `parascopy_worker.py`, `run_parascopy_dsub.py`, `analyze_parascopy_cn.py`):** Added an optional 3-script `Parascopy` layer (`agCN` + `psCN`) using Zenodo `15019940` (`GRCh38_v1.7` + 5 continental 1KGP models across 167 loci including `TPSB2/TPSAB1` and `C4A`) plus a custom AoU-fitted `RCCX_TNXB` (`chr6:32,038,000–32,046,500`) model, defaulting to a cheap 18-locus `CTD_IMMUNE_PANEL` (`--loci-mode panel` or `all168`), wired cleanly into `sv/run_pipeline.py`.
  5. **734 Coding-VNTR Length Dosage Catalog (`sv/resources/coding_vntrs_grch38_734.tsv`):** Folded the 734-locus GRCh38 protein-coding VNTR catalog (Mukamel et al., *Science* 2021 / `vntrwrap`, including `ACAN`, `MUC1`, `LPA`, `TENT5A`, `ELN`, `COL6A3`, `FLG`, `HRNR`) directly into Phase 3 (`svtype = "VNTR"`, `feature = "ratio"`), scored via continuous covariate-adjusted z-score IRLS in Phase 4 (`sv/results/phase4_coding_vntr_hits.csv`) and Phase 5 (`M0`/`M3`) at ~\$0–\$2 incremental cost.




