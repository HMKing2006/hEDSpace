# hEDSpace

Genomic and clinical machine-learning investigation of **hypermobile Ehlers-Danlos syndrome (hEDS)** in the *All of Us* (AoU) Controlled Tier v9 (`cdrv9`) Researcher Workbench.

## Project Overview

Hypermobile Ehlers-Danlos syndrome is the most common subtype of Ehlers-Danlos syndrome yet remains the only major subtype without an established monogenic molecular etiology. **hEDSpace** aims to:

1. Build a rigorously phenotyped hEDS cohort in *All of Us* that excludes known monogenic connective-tissue disorders while explicitly auditing non-monogenic hypermobility conditions (such as Hypermobility Spectrum Disorder).
2. Evaluate whether genomic variation—across common variants, general gene-level coding variation, and rare deleterious coding burdens—provides predictive lift for hEDS beyond demographic, genetic-ancestry, and healthcare-utilization covariates at natural cohort prevalence.
3. Produce a reproducible, generalizable analytical pipeline inside Verily Workbench.

## Methodology at a Glance

- **Phenotyping & Prevalence-Aware Cohorts:** Strict hEDS case definition (excluding non-hEDS monogenic EDS subtypes and Mendelian connective-tissue disorders such as Marfan, Loeys-Dietz, and Osteogenesis Imperfecta, while tracking non-monogenic HSD/hypermobility codes for sensitivity analyses). Controls are drawn programmatically from all eligible, unrelated, QC-passing short-read WGS participants at natural AoU prevalence (~0.2%), paired with an ancestry/sex/age-matched sensitivity cohort.
- **Staged Feature Progression:** Features are benchmarked sequentially on identical outer cross-validation splits to isolate incremental predictive value ($\Delta\text{PR-AUC}$, $\Delta\text{ROC-AUC}$):
  - **Stage 0 (Clean Confounder Baseline, No EHR):** Age, sex at birth, and genetic ancestry PCs (`PC1`–`PC16`)—excluding EHR utilization to prevent reverse causality when testing incremental DNA signal
  - **Stage 0.5 (Demographics + PCs + EHR):** Stage 0 confounders plus EHR utilization (visit count, condition count, observation span) as a clinical-context benchmark
  - **Stage 1:** Raw common-variant dosage vector (ACAF callset, LD-pruned and screened strictly inside training folds)
  - **Stage 2:** Gene-level coding/genic feature matrix (Exome callset + CDRv9 variant annotations)
  - **Stage 3:** Rare-variant gene burden matrix (predicted loss-of-function and damaging missense tiers)
- **Nested CV Grid Search & Validation:** Stratified 5-fold outer CV (with inner CV optimizing PR-AUC across representation parameters and model hyperparameters) comparing **Logistic Regression**, **Random Forest**, **XGBoost**, and **regularized PyTorch Neural Networks**, backed by probability calibration, label-permutation tests, ancestry-stratified evaluations, and biological/monogenic-leakage audits.

## Repository Structure

```text
hEDSpace/
├── README.md          # Project overview and governance summary
├── PLAN.md            # Experimental design, grid-search specs, and cloud runbook
├── DECISION_LOG.md    # Living Methods draft and study decision trail
├── requirements.txt   # Core Python dependencies for Workbench environments
└── scripts/           # Pipeline scripts (Phase 1–3 cohort, extraction, and modeling)
```

## Data Governance & Compliance

This repository contains **code, study documentation, and AoU-compliant manuscript summaries only**. All participant-level data, cohort manifests (`data/`), genomic matrices, credentials, raw `outputs/`, and **serialized model weights** remain strictly inside the perimeter-restricted Verily Workbench workspace / GCS bucket. Only aggregate outer-fold tables and binned/CI figures exported into `results/` via `scripts/export_paper_results.py` are committed for the paper, and all repository files adhere to the *All of Us* Data and Statistics Dissemination Policy (no participant IDs, individual-level records, cell counts `< 20`, or back-calculable subgroup residuals).

## Documentation & Next Steps

- See [PLAN.md](PLAN.md) for the complete experimental roadmap, representation & hyperparameter grids, and the fact-checked Verily Workbench execution runbook.
- See [DECISION_LOG.md](DECISION_LOG.md) for all granular cohort definitions, OMOP/SNOMED concept selections, attrition counts, and modeling decisions.
