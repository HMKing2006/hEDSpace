# Unbiased Pure-hEDS Case-First De Novo SV/CNV Discovery Plan (`n >= 3` Recurrent SVs/CNVs)

## Goal
Discover **brand-new and recurrent SVs & CNVs** (`n >= 3` cases; excluding `n = 1` singletons and `n = 2` doubletons for statistical power and zero ascertainment bias) genome-wide across the **entire pure hEDS cohort** in *All of Us* CDRv9 (excluding Marfan syndrome and other known Mendelian connective-tissue/chromosomal disorders from both cases and controls). **Zero candidate-gene pre-filtering**: every recurrent SV/CNV (autosomes + `chrX`) is mapped from the case CRAMs, genotyped identically in **1:20 matched controls** via `plink2 --glm firth-fallback`, ranked purely by statistical significance, and then extrapolated directly across **all `~463,000` clean controls** using the exact same CRAM signature map. *(Unbiased pathway discovery is deferred as an optional downstream step once associated variants are in hand.)*

---

## Architecture: Case-Only De Novo Calling → Breakpoint Map → 1:20 `plink2` → Full 463k CRAM Extrapolation

1. **Phase 1 (Pure hEDS Cohort & 1:20 Batch-Balanced Matching — ~5 min):**
   - Build the pure hEDS cohort (`>= 2` ICD-10 `Q79.62` codes primary; excluding Marfan `Q87.4%`, Loeys-Dietz `Q87.89`, OI `Q78.0%`, Stickler, non-hEDS EDS subtypes `Q79.60/61/63/69`, chromosomal anomalies `Q90–Q99`, canonical Mendelian CTD SNV carriers, and cryptic relatives from **both cases and controls**).
   - Match each pure hEDS case 1:20 (`N ≈ 11,000+`) on **age, sex at birth, genetic ancestry (`ancestry_pred` + PC1–PC5), and AoU sequencing center (`site_id`: `bi`/`bcm`/`uw`)**.
2. **Phase 2 (Case-Only De Novo SV & CNV Calling — `~480` Uncalled Pure hEDS CRAMs + 5-Sample Pilot):**
   - **Phase 2A (5-sample pilot, < \$1):** Run **`Manta`** (`DEL`, `DUP`, `INS`, `INV`, `BND` $\ge 50$ bp) + **`CNVpytor`** (read-depth CNVs $\ge 1$ kb, autosomes + `chrX`) on 5 samples from the `75`-case `AoU_srWGS_SV.v9` overlap to confirm exact runtime, cost, and concordance.
   - **Phase 2B (Full case batch):** Run `Manta` + `CNVpytor` on **ONLY the `~480` uncalled pure hEDS CRAMs** (plus ~25 calibration cases) via 50–100 parallel preemptible GCP batch workers (`dsub`). Zero full-CRAM calling on controls.
3. **Phase 3 (Build the Unbiased `n >= 3` WGS SV/CNV Signature Map):**
   - Merge all `~555` pure hEDS case SV/CNV calls (`Truvari` / `Jasmine`: same SVTYPE, ±500 bp breakpoints, $\ge 50\%$ reciprocal overlap) and drop `n = 1` and `n = 2` sites.
   - Cross-reference against `AoU_srWGS_SV.v9` (`NOVEL` vs. `KNOWN`), attach left/right flanking diploid reference windows, and calibrate each SV's fast CRAM signature rule (normalized read-depth ratio for $\ge 1$ kb `DEL`/`DUP`; coverage-normalized breakpoint split-reads / `Paragraph` for $50\text{ bp}$–$1\text{ kb}$ SVs) directly on the `~555` cases (`AUC` + optimal threshold).
   - Output a portable BED + signature TSV usable on any GRCh38 WGS.
4. **Phase 4 (1:20 Matched Discovery via `plink2 --glm firth-fallback`):**
   - Stream **only the mapped `n >= 3` SV windows** (kilobytes per person via indexed `samtools bedcov` + breakpoint split-reads / `Paragraph`) across **both the `~555` pure hEDS cases and the full 1:20 (`~11,000`) matched clean controls** *(optionally tiered 1:5 → 1:20 for sites with $p < 0.05$ to cut streaming time)* so cases and controls are measured with the exact same caller.
   - Run **`plink2 --glm firth-fallback`** on the 1:20 matched cohort adjusting for `age + sex + PC1–5 + site_id` (plus EUR-only sensitivity), saving the **full genome-wide summary-statistics table** of all tested `n >= 3` SVs/CNVs to GCS (so optional pathway discovery can be run later in minutes without re-streaming CRAMs).
5. **Phase 5 (Direct Full `~463,000`-Control CRAM Extrapolation & Verification — Top Hits Only):**
   - For every top hit from Phase 4 (`FDR < 0.10` or top ~10–25 hits), apply the **exact same Phase 3 CRAM signature map** directly across **all `~463,000` clean controls** (sharded across ~50 preemptible 4-vCPU workers: ~1–3.5 hrs, ~\$5–\$16 total including GCS Class B ops).
   - Regenerate exact full-cohort (`~555` pure cases vs. `~463,000` clean controls) `OR` and `P` via `plink2 --glm firth-fallback` + full **`genomics_metrics.tsv` `M3` batch adjustment** (`site_id`: `bi`/`bcm`/`uw` + 7 WGS QC metrics + collection year/batch), verify control HWE ($p > 10^{-4}$), cross-check against `81,174` pre-called `AoU_srWGS_SV.v9` controls (where present), and run orthogonal EHR/biomarker checks (MCAS/anaphylaxis, autonomic/POTS, GI dysmotility, MSK/hypermobility, serum tryptase).
6. **Phase 6 (AoU Compliance, Archiving, Repo CSV Export & Final PDF Report):**
   - Strictly enforce AoU $\ge 20$ cell suppression, zero participant IDs, and zero standalone `559`.
   - Archive all full aggregate tables to `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts_pure_heds_unbiased_sv/`.
   - Export AoU-compliant aggregate summary **CSVs** directly into `sv/results/` in the repository (e.g., `phase1_cohort_summary.csv`, `phase4_top_1to20_hits.csv`, `phase5_full463k_verified_hits.csv`, `phase5_clinical_validation.csv`) and commit/push to `origin/main`.
   - Confirm `0` running VMs, `0` batch jobs, and `0` Dataproc clusters, and compile an updated PDF report in `sv/report/`.

---

## Cost & Runtime Summary
| Phase | Scope | Compute Strategy | Est. Runtime | Est. Cost |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Pure hEDS cohort + 1:20 batch-balanced match | Single 4-vCPU VM | ~5 min | < \$0.10 |
| **Phase 2A** | **5-sample pilot** (`Manta` + `CNVpytor`) | 5 preemptible workers | ~45 min | < \$1.00 |
| **Phase 2B** | Full case-only `Manta` + `CNVpytor` (`~480` pure cases, autosomes + `chrX`) | 50–100 preemptible workers (`dsub`) | ~2–4 hrs | ~\$50–\$100 |
| **Phase 3** | Merge `~555` case VCFs + build `n >= 3` SV/CNV signature map | Single 16-vCPU VM | ~20 min | < \$0.50 |
| **Phase 4** | Targeted CRAM genotyping + `plink2 --glm firth-fallback` on full 1:20 (`~11,000` controls) | Single 16-vCPU VM (32 streaming threads) | ~1.5–2 hrs | ~\$2–\$4 |
| **Phase 5** | Direct CRAM map extrapolation of top ~10–25 hits across **all `~463,000` clean controls** + `M3` batch QC | 50 preemptible 4-vCPU workers | ~1–3.5 hrs | ~\$5–\$16 |
| **Phase 6** | AoU compliance check, GCS archiving, VM cleanup & PDF report | Local + VM check | ~15 min | \$0.00 |
| **Total** | **100% unbiased genome-wide `n >= 3` SV/CNV discovery + full 463k CRAM verification** | **Case-only batch + indexed CRAM streaming** | **~6–11 hrs** | **~\$65–\$120** |
