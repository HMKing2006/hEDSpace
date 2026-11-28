# hEDSpace Living Methods & Decision Log

A manuscript-ordered **living Methods draft and scientific decision trail** for the **hEDS Investigation** in the *All of Us* (AoU) Researcher Workbench. Each section pairs publication-ready **Current Method** prose with a collapsible **Decision Trail & Lab Notes** record preserving the underlying reasoning, ruled-out alternatives, exact concept/parameter specs, and open refinements.

> [!CAUTION]
> **AoU Data & Statistics Dissemination Policy Guardrail:**
> This file is tracked in Git outside Verily Workbench. **Never** record participant IDs, individual-level genotypes/clinical records, any participant cell count `< 20`, or complementary counts that allow back-calculation of a `< 20` cell by subtraction. Raw subgroups `< 20` are collapsed into `>= 20` composite bins or suppressed.

**Study Provenance:** Verily Workbench workspace `heds-investigation` (billing project `wb-spotless-pecan-6923`, region `us-east4`) · *All of Us* Controlled Tier Dataset v9 (`cdrv9`, underlay `aouC2024Q3R8` / `aouC2025Q4R6`, BigQuery `wb-silky-artichoke-2408.C2025Q4R6`) · `variant_annotation_table_CDRv9` · `v9-genomics-folder` · Data Explorer cohort `hEDS Positive` (`b5afb3ac-558a-4a11-94b6-c2ddbdb5f3cf`, last modified `2026-11-28T09:00:28Z`). See also [README.md](README.md) and [PLAN.md](PLAN.md).

---

## 1. Study Population & Phenotyping

**Current Method:** Cases were ascertained from the *All of Us* Controlled Tier v9 (`cdrv9`) EHR domain using the standard OMOP condition concept `Hypermobile Ehlers-Danlos syndrome` (OMOP `4148925`; SNOMED CT `30652003`), yielding $N = 700$ participants prior to exclusions. To prevent models from learning known Mendelian collagen or extracellular-matrix loci rather than idiopathic hEDS biology, participants with co-occurring diagnoses for 14 monogenic Ehlers-Danlos or hereditary connective-tissue disorders (including classical, vascular, arthrochalasia, dermatosparaxis, classical-like, brittle cornea, Marfan, Loeys-Dietz, osteogenesis imperfecta, Stickler, pseudoxanthoma elasticum, and cutis laxa concepts) were excluded ($42$ excluded; $N = 658$). Hypermobility disorders without known monogenic causes—such as Hypermobility Spectrum Disorder (HSD), familial articular hypermobility syndrome, and benign/generalized joint hypermobility—were retained and flagged during phenotype auditing for downstream sensitivity analyses. Restricting to participants with available short-read whole-genome sequencing (`has_whole_genome_variant = true`) yielded $N = 559$ genomic-eligible cases ($99$ excluded) prior to sample-QC and kinship pruning. Among these $N = 559$ cases, $530$ reported female sex at birth and $29$ reported male, skip, prefer-not-to-answer, or none-of-these (combined to satisfy AoU `< 20` suppression); age distribution was $340$ (18–45 years), $178$ (45–65 years), and $41$ (>=65 years or unknown, combined).

<details>
<summary>Decision Trail &amp; Lab Notes — OMOP/SNOMED codes, attrition table, and Phase 1 SQL refinements (2026-11-28)</summary>

- **2026-11-28 — Strict hEDS inclusion (`positive` group):** Selected OMOP `4148925` (`Hypermobile Ehlers-Danlos syndrome`, SNOMED `30652003`, `tanagra-conditions`) and intentionally omitted generic/unspecified `Ehlers-Danlos syndrome` (OMOP `79145`, SNOMED `398114001`) so unsubtyped classical/vascular EDS cases do not contaminate the case set.
- **2026-11-28 — Critical exclusion pitfall avoided:** Did **not** add umbrella `Ehlers-Danlos syndrome` (`79145`) to the exclusion group because `4148925` is an OMOP descendant and excluding the parent wipes out all $700$ cases. Instead added 14 specific standard SNOMED concepts (`exclude_monogenic_ctd`, OR-ed):
  - *Non-hEDS EDS subtypes:* `Ehlers-Danlos syndrome classic type` (`37395762` / SNOMED `715318006`, subsumes classic type 2 `37168898`), `Vascular Ehlers-Danlos syndrome` (`4062070` / SNOMED `17025000`), `Ehlers-Danlos and osteogenesis imperfecta syndrome` (`37116658` / SNOMED `733457006`), `Arthrochalasia Ehlers-Danlos syndrome` (`4205583` / SNOMED `55711009`), `Classical-like Ehlers-Danlos syndrome type 1` (`36674514` / SNOMED `778022009`), `Brittle cornea syndrome` (`36714021` / SNOMED `719096006`), `Dermatosparaxis Ehlers-Danlos syndrome` (`37164984` / SNOMED `1237225007`).
  - *Other monogenic CTDs:* `Marfan's syndrome` (`258540` / SNOMED `19346006`, subsumes cardiovascular Marfan `42535191`), `Loeys-Dietz syndrome` (`40486979` / SNOMED `446263001`), `Osteogenesis imperfecta` (`78257` / SNOMED `78314001`), `Stickler syndrome` (`4302891` / SNOMED `78675000`), `Stickler syndrome type 1` (`605240` / SNOMED `1010668008`), `Pseudoxanthoma elasticum` (`4090976` / SNOMED `252246005`), `Cutis laxa` (`4242416` / SNOMED `58588007`).
- **2026-11-28 — Non-monogenic hypermobility policy:** Rejected a blanket exclusion of all hypermobility codes. Kept `Familial articular hypermobility syndrome` (`4324953`), HSD, and benign/generalized joint hypermobility unexcluded because their etiology is likewise unknown and they may share genetic architecture with hEDS.
- **2026-11-28 — Pre-kinship attrition (`hEDS Positive`):**

| Step | Filter Applied | Remaining ($N$) | Excluded ($N$) |
|---|---|---:|---:|
| 1. `positive` | OMOP `4148925` (`Hypermobile Ehlers-Danlos syndrome`) | 700 | — |
| 2. `exclude_monogenic_ctd` | 14 monogenic EDS/CTD concepts | 658 | 42 |
| 3. `has_short_read_wgs` | `Short Read WGS` (`has_whole_genome_variant = true`) | 559 | 99 |

- **2026-11-28 — AoU suppression note:** Individual per-concept exclusion counts (mostly `< 20`) are omitted, and small demographic residuals in `N = 559` are collapsed into `>= 20` bins (`29` and `41`) to prevent back-calculation of `< 20` categories.
- **Open Phase 1 BigQuery SQL refinements:**
  1. `Kyphoscoliotic Ehlers-Danlos syndrome` had no matching standard concept in Data Explorer Conditions search—audit ICD-10-CM `Q79.63` and unmapped source codes in `scripts/build_cohort_manifest.py`.
  2. `Cutis laxa` (`4242416`) rolls up acquired `Cutis laxa senilis` and eyelid cutis laxa in OMOP—refine Phase 1 SQL to distinguish congenital/hereditary cutis laxa from acquired eyelid dermatochalasis.
  3. Cross-check ICD-10-CM `Q79.62` source mappings against OMOP `4148925` and review EHR encounter history.

</details>

---

## 2. Control Selection, Relatedness & Disease Prevalence

**Current Method:** Controls are constructed programmatically in BigQuery (`scripts/build_cohort_manifest.py`) rather than in the Data Explorer UI, using all eligible, unrelated, QC-passing CDRv9 short-read WGS participants with EHR records and no EDS or monogenic connective-tissue disorder diagnoses (`manifest_natural_prevalence.parquet`). Retaining the full eligible control pool preserves *All of Us* natural cohort prevalence (~1:400 to 1:550, or ~0.18%–0.25%), consistent with recent ~1:500 clinical hEDS/HSD prevalence estimates. Sample-level release QC flags and kinship pruning are applied via `v9-genomics-folder` auxiliary tables, preferentially retaining cases over related controls and ensuring no related individuals span train/test splits. To guard against confounding from strong female and European-ancestry skew among diagnosed cases, a secondary sensitivity manifest (`manifest_matched.parquet`) matches controls to cases on genetic ancestry principal components (`PC1`–`PC16`), sex at birth, and age at the maximum feasible ratio. Where projection of positive predictive value (PPV) or F1 to the classical ~1:3,000 prevalence estimate is desired, post-hoc Bayes prior recalibration is applied to calibrated probabilities.

<details>
<summary>Decision Trail &amp; Lab Notes — Natural prevalence vs. 1:5 / 1:3,000 and UI vs. BigQuery (2026-11-28)</summary>

- **2026-11-28 — Rejected 1:5 random controls:** Initial idea of 700 cases vs. 3,500 random controls (`1:5`) would artificially inflate precision/F1 relative to real-world disease prevalence and let classifiers exploit unadjusted ancestry/sex differences in AoU.
- **2026-11-28 — Prevalence math (why ~0.2% natural prevalence instead of 1:3,000):** Classical 1:3,000 prevalence with ~559–700 cases would require ~1.7M–2.1M controls (exceeding total AoU enrollment). Using all eligible unrelated CDRv9 srWGS controls (~1:400–1:550) matches natural AoU prevalence and ~1:500 modern hEDS/HSD estimates without artificial downsampling (replacing an earlier fixed 500:1 pilot sampling cap).
- **2026-11-28 — Rejected building controls in Data Explorer UI:** Data Explorer cannot perform AoU kinship pruning, release QC-flag filtering, `PC1`–`PC16` joins, EHR utilization metrics, or PC/sex/age matching, and exporting ~300k–500k participants via UI snapshots is unnecessary when SQL generates reproducible manifests inside Workbench.
- **Open Phase 1 decision:** Once BigQuery counts are audited, finalize whether non-monogenic HSD-flagged participants are (a) excluded from the clean control pool only (keeping primary cases strict-hEDS), and (b) also tested as a combined `hEDS + HSD` positive cohort in a sensitivity run.

</details>

---

## 3. Genomic Callsets & Quality Control

**Current Method:** Genomic features are extracted in Hail/Spark from the CDRv9 **ACAF MatrixTable** (common variants, Stage 1) and **Exome MatrixTable** joined with `variant_annotation_table_CDRv9` (coding/gene matrices, Stages 2–3), avoiding computationally prohibitive whole-cohort densification of the full short-read WGS VDS. Variant and genotype QC filters retain autosomal `PASS` (`len(filters) == 0`) biallelic SNPs and indels, enforce genotype GQ/DP/AB quality filters, require differential missingness control ($\text{call\_rate} \ge 0.98$ evaluated separately in cases and controls), and filter out sites violating Hardy-Weinberg equilibrium in controls. Sex chromosomes (X and Y) are excluded from primary genomic feature matrices to prevent models from exploiting the marked female diagnostic skew (`530 / 559`) via sex-chromosome dosage. Gene-level matrices are exported inside Workbench as `scipy.sparse.csr_matrix` (`.npz`) files alongside feature metadata (`.parquet`).

<details>
<summary>Decision Trail &amp; Lab Notes — Callset choices, sex-chromosome exclusion, and Spark provisioning (2026-11-28)</summary>

- **2026-11-28 — ACAF + Exome MTs over full VDS:** Densifying the raw WGS VDS across ~300k+ controls is prohibitively expensive in Spark; CDRv9 ACAF and Exome MTs cleanly separate common-variant polygenic testing (Stage 1) from coding rare/genic variation (Stages 2–3) and align directly with `variant_annotation_table_CDRv9` (VEP, gnomAD/AoU AF, REVEL, AlphaMissense, CADD).
- **2026-11-28 — Autosomes only initially:** With 530/559 female cases, including chrX/chrY upfront creates severe sex-proxy leakage. Sex is instead modeled explicitly and controlled via Stage 0 covariates and `manifest_matched.parquet`.
- **2026-11-28 — Smoke-test &amp; cloud app note:** Fact-check of Verily Workbench `Apps` tab confirmed only Standard VM `AoU_Jupyter_ComputeEngine_20261111` (`n1-highmem-4`) currently exists—a separate Hail/Spark Dataproc app must be provisioned for Phase 2 (`scripts/extract_*.py`), starting with a `chr22` smoke test before full autosome runs.

</details>

---

## 4. Feature Representations & Staged Progression

**Current Method:** Predictive modeling follows a sequential four-stage ablation ladder evaluated on identical outer cross-validation splits (with genomic Stages 1–3 evaluated both standalone and combined with Stage 0 covariates to quantify incremental genetic lift):
1. **Stage 0 (Covariates Baseline):** Genetic ancestry principal components (`PC1`–`PC16`), sex at birth, age, and EHR utilization (encounter count and observation span).
2. **Stage 1 (Raw Variant Dosage Vector):** LD-pruned common biallelic variants from CDRv9 ACAF (`0/1/2` additive or `0/1` dominant encoding), screened strictly inside training folds.
3. **Stage 2 (Gene-Level Feature Matrix):** Per-gene aggregated coding/genic alternate allele dosages, variant counts, or binary carrier indicators across all allele frequencies from CDRv9 Exome + `variant_annotation_table_CDRv9` (~19,000 protein-coding genes).
4. **Stage 3 (Rare-Variant Burden Matrix):** Per-gene rare-variant collapsing/burden features ($\text{AF} < 0.01, 0.001, 0.0001$) partitioned by predicted loss-of-function (pLoF) and damaging missense pathogenicity tiers (REVEL, AlphaMissense, CADD).

<details>
<summary>Decision Trail &amp; Lab Notes — Staged ordering rationale &amp; representation grids (2026-11-28)</summary>

- **2026-11-28 — Why Stage 0 -> 1 -> 2 -> 3:** Benchmarking Stage 0 first establishes the exact demographic/ancestry/utilization ceiling. Testing raw common variants (Stage 1) -> unfiltered gene-level rollups (Stage 2) -> rare deleterious gene burdens (Stage 3) directly tests whether signal resides in common polygenic variation, general gene-level load (where common benign alleles may dilute signal), or rare coding burdens (where different patients carry distinct rare variants in the same gene).
- **2026-11-28 — Representation parameter grids swept in nested CV:**
  - *Stage 0:* `n_pcs` $\in [5, 10, 16]$; `include_ehr_utilization` $\in [\text{False}, \text{True}]$.
  - *Stage 1:* `ld_r2` $\in [0.1, 0.2]$; `screening_method` $\in [\text{"train\_fold\_gwas\_p"}, \text{"l1\_screen"}]$; `n_variants` $\in [100, 500, 2000, 5000, 10000]$; `encoding` $\in [\text{"additive\_012"}, \text{"dominant\_01"}]$.
  - *Stage 2:* `consequence_scope` $\in [\text{"all\_coding"}, \text{"nonsynonymous\_plus\_lof"}]$; `aggregation` $\in [\text{"dosage\_sum"}, \text{"variant\_count"}, \text{"binary\_carrier"}]$; `top_k_genes` $\in [500, 2000, 5000, \text{"all"}]$ (fold-internal); `transform` $\in [\text{"raw"}, \text{"log1p"}]$.
  - *Stage 3:* `max_af` $\in [0.01, 0.001, 0.0001]$; `functional_mask` $\in [\text{"plof\_only"}, \text{"plof\_plus\_damaging\_missense"}, \text{"separate\_plof\_and\_missense\_cols"}]$; `missense_threshold` $\in [\text{"REVEL>=0.5"}, \text{"REVEL>=0.7"}, \text{"AlphaMissense\_pathogenic"}]$ (with `CADD>=20` fallback); `weighting` $\in [\text{"unweighted\_count"}, \text{"inverse\_af\_weighted"}, \text{"pathogenicity\_weighted"}]$; `top_k_genes` $\in [500, 2000, \text{"all"}]$ (fold-internal).
- **Post-Stage 3 extensions (optional):** Pathway/gene-set rollups (ECM, collagen biosynthesis, elastic fibers, TGF-$\beta$, glycosaminoglycan synthesis, mast cell / autonomic pathways), pathway-constrained NN first layer, and hybrid combination of top Stage 0/1/3 blocks.
- **Open Phase 1 detail:** Finalize exact BigQuery EHR-utilization covariate definitions (encounter count, observation span in years, age at first/last record).

</details>

---

## 5. Model Development, Nested Grid Search & Imbalance Handling

**Current Method:** Models are evaluated via **5-fold stratified outer cross-validation** (stratified jointly on case/control status and genetic ancestry group) on untouched natural-prevalence test folds. Inside each outer training fold, inner stratified CV performs a joint grid search over representation parameters and model hyperparameters, selecting the winning configuration by **inner-CV PR-AUC (Average Precision)** and logging every evaluated combination to `outputs/grid_search_results.parquet`. Four model families are benchmarked identically at every stage (0–3):
1. **Penalized Logistic Regression** (`l2`, `l1`, `elasticnet`; sparse CSR native).
2. **Random Forest** (using fold-internal `top_k` subsets / depth caps on high-dimensional ~300k-sample stages).
3. **XGBoost** (`tree_method="hist"`, native sparse CSR, early stopping on inner validation PR-AUC).
4. **Regularized PyTorch MLP** (`LayerNorm`, dropout, weight decay, AdamW, early stopping, and large/positive-aware mini-batch sampling under ~0.2% prevalence).

All feature selection, scaling, imputation, screening, class weighting (`class_weight`, `scale_pos_weight`, `pos_weight`), post-hoc calibration (Platt/isotonic on inner validation folds), and threshold tuning execute strictly inside training folds via `sklearn.pipeline.Pipeline`; validation and test folds are never resampled.

<details>
<summary>Decision Trail &amp; Lab Notes — Model hyperparameter grids, leakage prevention &amp; compute caching (2026-11-28)</summary>

- **2026-11-28 — Why ElasticNet/L2 Logistic Regression was added:** In $p \gg n$ genomics ($N_{\text{case}} \approx 559$), penalized linear models frequently match or outperform tree ensembles and neural networks and provide a clean baseline for polygenic/burden additivity.
- **2026-11-28 — Why test folds are never resampled:** SMOTE or undersampling validation/test folds distorts real-prevalence PR-AUC and calibration. Imbalance (~0.2%) is handled solely inside training folds via loss weighting and large/positive-aware MLP mini-batches (`batch_size` $\in [512, 2048]$).
- **2026-11-28 — Exact model hyperparameter grids:**
  - *Logistic Regression:* `penalty` $\in [\text{"l2"}, \text{"l1"}, \text{"elasticnet"}]$, `C` $\in [10^{-4}..10.0]$, `l1_ratio` $\in [0.2, 0.5, 0.8]$, `class_weight` $\in [\text{None}, \text{"balanced"}]$.
  - *Random Forest:* `n_estimators` $\in [200, 500]$, `max_depth` $\in [6, 12, 20, \text{None}]$, `min_samples_leaf` $\in [5, 20, 50]$, `max_features` $\in [\text{"sqrt"}, 0.05, 0.2]$, `class_weight` $\in [\text{None}, \text{"balanced"}, \text{"balanced\_subsample"}]$.
  - *XGBoost:* `max_depth` $\in [3, 5, 7]$, `learning_rate` $\in [0.01, 0.05, 0.1]$, `min_child_weight` $\in [5, 20, 50]$, `subsample` $\in [0.7, 0.9]$, `colsample_bytree` $\in [0.3, 0.6, 1.0]$, `(reg_lambda, reg_alpha)` $\in [(1,0), (10,1), (50,5)]$, `scale_pos_weight` $\in [1.0, \sqrt{\text{neg}/\text{pos}}, \text{neg}/\text{pos}]$.
  - *PyTorch MLP:* `hidden_dims` $\in [(64,), (128, 64), (256, 128, 64)]$, `dropout` $\in [0.2, 0.4, 0.6]$, `weight_decay` $\in [10^{-4}, 10^{-3}, 10^{-2}]$, `learning_rate` $\in [10^{-4}, 3\times 10^{-4}, 10^{-3}]$, `pos_weight` $\in [1.0, \sqrt{\text{neg}/\text{pos}}, \text{neg}/\text{pos}]$, `batch_size` $\in [512, 2048]$.
- **2026-11-28 — Compute practicality:** Pre-cache fold-internal GWAS rankings (Stage 1) and pre-aggregate consequence/AF sparse CSR matrices (Stages 2–3) in Hail so Phase 3 grids sweep via array slicing and coarse-to-fine sub-grids without re-running Hail.

</details>

---

## 6. Evaluation, Calibration & Sanity Checks

**Current Method:** Outer-fold performance on natural-prevalence test folds is summarized as mean and 95% confidence intervals for **PR-AUC** (primary metric under ~0.2% prevalence), **ROC-AUC**, **$\Delta\text{PR-AUC}$ and $\Delta\text{ROC-AUC}$ over Stage 0**, inner-CV-thresholded **Precision, Recall, and F1**, **Precision@Top-$k$** (top 0.5%, 1%, 5% risk), and **calibration** (Brier score, Expected Calibration Error, reliability curves). Before accepting any positive genetic lift, models must pass three sanity checks: (1) a **label-permutation test** confirming test ROC-AUC collapses to ~0.50 and PR-AUC to ~prevalence, (2) **ancestry-stratified** (e.g., largest ancestry group) and **matched-cohort (`manifest_matched.parquet`)** evaluations confirming performance is not driven by population stratification or sex imbalance, and (3) **interpretability & monogenic-leakage audits** (logistic weights, XGBoost SHAP values, permutation importances) verifying known monogenic CTD genes (`COL5A1`, `COL5A2`, `COL3A1`, `TNXB`, `FBN1`) are not driving predictions via residual miscoding.

<details>
<summary>Decision Trail &amp; Lab Notes — Metric selection &amp; sensitivity visualization (2026-11-28)</summary>

- **2026-11-28 — Why PR-AUC + ΔAUC over Stage 0:** Under ~0.2% natural prevalence, accuracy is ~99.8% trivially and ROC-AUC can look optimistic despite poor PPV, while single-threshold F1 depends on an arbitrary cutoff. Reporting PR-AUC alongside incremental $\Delta$ over Stage 0 directly measures whether genomics adds clinical signal beyond ancestry, sex, age, and EHR utilization.
- **2026-11-28 — Grid sensitivity plots:** `notebooks/02_model_comparison_and_interpretation.ipynb` will plot inner/outer PR-AUC across representation parameters (`n_variants`, `ld_r2`, `max_af`, `functional_mask`, `top_k_genes`) and model families from `outputs/grid_search_results.parquet`.

</details>

---

## 7. Data Governance & Reproducibility

**Current Method:** Source code and study documentation are developed locally and version-controlled on GitHub (`https://github.com/HMKing2006/hEDSpace`), then pulled and executed inside the perimeter-restricted Verily Workbench `heds-investigation` workspace. To avoid retraining across VM restarts or deletions, outer/inner splits are frozen once (`cv_splits_v1.parquet`) and every `(stage, feature_mode, representation_params, model_family, model_hparams, outer_fold)` run is saved deterministically under `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/runs/<run_id>/` (with local `outputs/` as VM cache) and skipped automatically on re-runs (`--skip-existing`). Participant-level manifests (`data/`), raw out-of-fold predictions (`oof_predictions.parquet`), unreviewed `outputs/`, credentials, and **serialized model weights** (`model.joblib` / `model.pt`) remain strictly inside Workbench / GCS, and no service-account keys are created or downloaded. Only aggregate, manuscript-ready tables (`results/tables/*.csv`) and binned/CI figures (`results/figures/*.png`/`.svg`) exported via `scripts/export_paper_results.py`—which enforces automated checks for *All of Us* `< 20` cell and back-calculation suppression—are committed to `results/` in Git.

<details>
<summary>Decision Trail &amp; Lab Notes — Artifact caching &amp; safe paper-results export (2026-11-28)</summary>

- **2026-11-28 — GCS bucket persistence &amp; resumable run hashing:** Because stopped Workbench VMs incur `$26.40/month` continuous disk charges and autostop after 1 hour, storing `config.json`, `metrics.json`, `oof_predictions.parquet`, `model.joblib`/`model.pt`, and `feature_importance.parquet` in `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/runs/<run_id>/` (indexed by `grid_search_registry.parquet`) lets us delete idle VMs safely and recompute thresholds, calibration, or Bayes prior projections without retraining.
- **2026-11-28 — Keeping serialized model weights off GitHub:** Saved models (`model.joblib` / `model.pt`) can encode training-sample memorization or participant-level attributes, so they remain strictly inside Workbench/GCS (`outputs/`) alongside participant OOF predictions.
- **2026-11-28 — `outputs/` vs. `results/` export gate:** `scripts/export_paper_results.py` bridges Workbench `outputs/` to Git-tracked `results/` by emitting only aggregate outer-fold summaries (`~112` cases per test fold), binned calibration curves (`>= 20` per bin), and gene rankings without `< 20` carrier counts, aborting automatically if any participant ID or `< 20` / back-calculable cell is present.

</details>

---

## Chronological Changelog

- **2026-11-28:** Initialized `hEDS Investigation` study design (`PLAN.md`), updated `hEDS Positive` in Verily Data Explorer (`700` -> `658` post-monogenic exclusions -> `559` with Short-Read WGS), established natural-prevalence control strategy, Stage 0–3 progression, and nested CV grid-search protocol, fact-checked Workbench environment details, established Scheme 3 living Methods log (`DECISION_LOG.md`), removed legacy starter scripts (`3a099e2`), and added GCS artifact caching + the AoU-compliant `results/` paper-export gate.

---

## Update Convention

- **When a decision changes:** Update the relevant section's **Current Method** paragraph in place so it always reflects the active protocol, then append a dated (`YYYY-MM-DD`) bullet inside that section's `<details>` **Decision Trail & Lab Notes** block explaining what changed and why.
- **When running new experiments:** Add a dated observation bullet to the relevant section's `<details>` block and append a 1-line summary to the **Chronological Changelog**.
- **Before committing:** Verify zero participant IDs, zero `< 20` counts, and zero back-calculable complementary counts appear anywhere in the diff.
