# hEDSpace Experimental & Implementation Plan

## 1. Overview & Project Context

This plan outlines the end-to-end genomic classification pipeline for hypermobile Ehlers-Danlos syndrome (hEDS) in the **All of Us (AoU)** Researcher Workbench (`hEDS Investigation`).

- **Workflow & Environment:** Develop and review code locally in `hEDSpace`, push to GitHub (`https://github.com/HMKing2006/hEDSpace`), and pull/execute inside Verily Workbench cloud apps. See [README.md](README.md) for the project overview and [DECISION_LOG.md](DECISION_LOG.md) for the study audit trail.
- **Workbench Resources:**
  - Workspace: `https://workbench.verily.com/workspaces/heds-investigation` (ID: `heds-investigation`, region: `us-east4`)
  - Billing project: `wb-spotless-pecan-6923`
  - Controlled Tier CDR: `wb-silky-artichoke-2408.C2025Q4R6` (CDRv9)
  - Variant annotations: `variant_annotation_table_CDRv9`
  - Genomics auxiliary & callset folders: `v9-genomics-folder`, `vwb-aou-datasets-controlled-v9`
- **Data Governance:** All participant-level manifests, extracted matrices (`data/`), raw run outputs (`outputs/`), and serialized model weights stay strictly inside Verily Workbench / workspace GCS. Git ignore rules (`.gitignore`) are not an export control; never commit credentials, participant IDs, genotypes, model weights, or unreviewed small-cell outputs to Git, and never create or download service-account keys.

### Cloud Environment & Execution Runbook *(Fact-Checked 2026-11-28)*
- **Git-First Workflow:** Edit and review code locally, push to GitHub, then pull and execute inside Verily Workbench (`git pull --ff-only`). This is a Git workflow, not a live remote connection.
- **Current Cloud App & Compute/Cost Caveats:**
  - Existing app: `AoU_Jupyter_ComputeEngine_20261111` (`AoU Jupyter`, instance `heds-analysis`, Standard VM `n1-highmem-4`: 4 CPUs, 26 GB RAM, 500 GB disk, `us-east4-b`, **1-hour idle autostop**).
  - **Cost warning:** Compute is `~$0.30/hr` while running, and **persistent disk charges continue while stopped** (`$26.40/month`, `~$0.04/hr`). If leaving the workspace idle long-term, push code to GitHub, persist artifacts to the workspace GCS bucket (`gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/`), and **delete** the cloud app rather than leaving it stopped.
  - **Hail/Spark caveat:** No Hail/Spark Dataproc app is currently provisioned in the Workbench `Apps` tab (only the Standard VM `AoU Jupyter` app exists). Phase 2 genomic extraction (`scripts/extract_*.py`) requires provisioning a separate Spark/Hail app.
- **Workbench CLI & First-Run Setup (inside the cloud app terminal):**
  - Locate the cloned `hEDSpace` directory (do not assume a fixed path before checking; if absent, run `wb workspace set --id=heds-investigation` and `wb git clone --all`).
  - Workspace buckets automount on startup; remount if needed with `wb resource mount`.
  - Do not assume the legacy `WORKSPACE_CDR` environment variable is set; list resources with `wb resource list` and resolve IDs with `wb resource resolve --id RESOURCE_ID` to obtain the exact `project.dataset` (`wb-silky-artichoke-2408.C2025Q4R6`).
  - Set up the isolated virtual environment and notebook kernel inside `hEDSpace` (avoids dependency conflicts with Verily's bundled tools):
    ```bash
    cd hEDSpace
    git pull --ff-only
    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m ipykernel install --user --name hedspace --display-name 'Python (hEDSpace)'
    wb resource list
    ```
  - Use the **Python (hEDSpace)** kernel in notebooks, or run `source .venv/bin/activate` from inside the `hEDSpace` directory in new terminal sessions.
- **Metadata-Only Access Verification:**
  - Built directly into Phase 1 (`--check-env`) using the cloud app's existing credentials without querying participant rows or downloading data:
    ```bash
    .venv/bin/python scripts/build_cohort_manifest.py --check-env \
      --project wb-spotless-pecan-6923 \
      --dataset wb-silky-artichoke-2408.C2025Q4R6
    ```
  - If access fails, confirm the All of Us Controlled Tier `cdrv9` data collection is attached and your access is current.

---

## 2. Prevalence & Control Sampling Strategy

- **Natural-Prevalence Primary Cohort (~0.18%–0.25%, ~1:400–1:550):**
  - Classical hEDS prevalence is often cited as ~1:3,000–1:5,000 (~0.02%–0.03%), whereas newer EHR/clinical estimates (and combined hEDS/HSD) are ~1:500 (~0.2%).
  - With ~700 cases, a 1:3,000 ratio would require ~2.1M controls (exceeding total AoU enrollment). Instead, using **all eligible unrelated QC-passing CDRv9 WGS controls** yields roughly a **1:400 to 1:550** ratio (~0.2% prevalence), matching AoU's natural cohort prevalence without artificial 1:5 downsampling.
- **Confounder-Matched Sensitivity Cohort:**
  - Because EHR-diagnosed hEDS skews heavily toward female sex and European ancestry, a model trained on unadjusted controls can achieve misleadingly high metrics merely by predicting ancestry or sex.
  - Alongside the natural-prevalence dataset (`data/manifest_natural_prevalence.parquet`), we will construct a sensitivity manifest (`data/manifest_matched.parquet`) matching cases to controls on **genetic ancestry PCs, sex at birth, and age** at the maximum feasible ratio.
- **Prevalence Recalibration:**
  - If we wish to project Positive Predictive Value (PPV) and F1 to the classical 1:3,000 population prior, we can apply post-hoc Bayes prior recalibration on top of calibrated natural-prevalence probabilities without altering the test data.

---

## 3. Feature Representation Options & Staged Progression

With $n \approx 700$ positive cases against millions of genomic sites ($p \gg n$), choosing the right genome representation is the most consequential modeling decision. We will evaluate feature representations in a **strictly staged progression** on the **exact same outer CV splits**—benchmarking each genomic stage both standalone and `+ Stage 0 covariates` so $\Delta\text{PR-AUC}$ and $\Delta\text{ROC-AUC}$ over Stage 0 are directly comparable:

### Stage 0: Covariates Baseline *(Start Here)*
- **Representation:** Genetic ancestry PCs (`PC1`–`PC16`) + sex at birth + age + EHR utilization (encounter count / observation span).
- **Purpose:** Quantifies how much signal comes from demographics, ancestry, and healthcare utilization alone, establishing the baseline every genomic representation must beat.

### Stage 1: Raw Variant Dosage Vector (Common Variants via ACAF)
- **Representation:** One column per biallelic SNP/indel coded as alternate allele dosage (`0`, `1`, `2`), drawn from the CDRv9 **ACAF** callset.
- **Dimensionality Control:** Variant QC + LD pruning/clumping, followed by **strictly fold-internal screening** (e.g., training-fold GWAS $p$-value threshold or L1 selection) down to ~500–10,000 variants.
- **Biology Captured:** Common polygenic risk and non-coding regulatory loci.
- **Pros:** Hypothesis-free across the genome; captures common regulatory variation.
- **Cons:** Misses rare coding mutations; severe $p \gg n$ overfitting risk; highly correlated with genetic ancestry.

### Stage 2: Gene-Level Feature Matrix (All / General Coding & Genic Variants)
- **Representation:** Per-gene aggregated features across coding/genic variants without rare-only filtering, derived from the CDRv9 **Exome** MatrixTable + `variant_annotation_table_CDRv9` (per-gene alternate allele dosage / variant count summaries and functional-consequence rollups such as missense, synonymous, and LoF counts across ~19,000 protein-coding genes, stored as a **sparse CSR matrix**).
- **Biology Captured:** Gene-level aggregate variant load across both common and low-frequency/rare coding variation before restricting exclusively to rare deleterious variants.
- **Pros:** Compresses millions of sites to ~19k genes; directly comparable to Stage 1 raw dosages and Stage 3 rare-only burdens; fits cleanly in RAM as sparse CSR.
- **Cons:** Common benign variants within a gene can dilute rare pathogenic signal (which Stage 3 isolates).

### Stage 3: Rare-Variant Burden Matrix (Exome MT + `variant_annotation_table_CDRv9`)
- **Representation:** One or more columns per gene restricted strictly to **rare** variants (e.g., $\text{AF} < 0.01$ and $\text{AF} < 0.001$ in gnomAD/AoU), split by functional tier using `variant_annotation_table_CDRv9`:
  - **pLoF burden:** count of predicted loss-of-function variants (stop-gained, frameshift, canonical splice).
  - **Damaging missense burden:** count or pathogenicity-weighted sum of rare missense variants passing REVEL / AlphaMissense / CADD thresholds.
- **Dimensionality:** ~19,000 protein-coding genes × functional/AF tiers, stored as a **sparse matrix (`scipy.sparse.csr_matrix`)**.
- **Biology Captured:** Rare, higher-penetrance coding mutations where different patients carry *different* rare variants in the *same* gene (signal that single-variant vectors cannot aggregate and unfiltered gene sums can dilute).
- **Pros:** Directly addresses $p \gg n$; isolates pathogenic signal; interpretable at the gene level; works across penalized linear models, tree ensembles, and neural networks.
- **Cons:** Blind to non-coding and common polygenic effects; depends on variant-effect annotation quality.

### Optional Combined / Pathway Extensions *(Post-Stage 3)*
- **Pathway / Gene-Set Rollups & Biologically Structured NN:** Collapse Stage 2/3 gene matrices into curated biological pathways (e.g., Reactome/GO extracellular matrix organization, collagen biosynthesis, elastic fibers, TGF-$\beta$, glycosaminoglycan synthesis, mast cell / autonomic pathways) or constrain a neural network's first hidden layer to connect genes only to their annotated pathways (~100–2,000 features).
- **Hybrid Combination:** Once Stages 0–3 are benchmarked independently (and `+ Stage 0`), evaluate combining the strongest complementary blocks (e.g., Stage 0 covariates + fold-screened Stage 1 ACAF dosages + Stage 3 rare-variant burdens).

---

## 4. Implementation Roadmap

### Phase 1: Phenotype Audit & Prevalence-Matched Cohort Manifest
- **Target script:** `scripts/build_cohort_manifest.py` (includes `--check-env` for metadata-only BigQuery verification alongside full phenotype audit & manifest export).
- **Tasks (BigQuery against `wb-silky-artichoke-2408.C2025Q4R6`):**
  1. **Audit & Filter Phenotypes (Updated Criteria):**
     - **Exclude hereditary connective tissue disorders with known genetic causes** from **both** the case cohort and the control pool:
       - Non-hEDS Ehlers-Danlos subtypes: e.g., classical EDS (`COL5A1`/`COL5A2`), vascular EDS (`COL3A1`), kyphoscoliotic, arthrochalasia, dermatosparaxis, classical-like (`TNXB`), and other monogenic EDS subtypes (`Q79.61`, `Q79.63`, etc.).
       - Other monogenic connective tissue disorders: Marfan syndrome (`FBN1`), Loeys-Dietz syndrome (`TGFBR1`/`TGFBR2`/`SMAD3`/`TGFB2`/`TGFB3`), Osteogenesis Imperfecta (`COL1A1`/`COL1A2`), Stickler syndrome, cutis laxa, pseudoxanthoma elasticum.
       - Carefully audit generic/unspecified EDS codes (`Q79.60`, `Q79.69`, older SNOMED/ICD-9 EDS codes) so monogenic EDS subtypes are not silently mixed into hEDS cases or unflagged controls.
     - **Allow connective tissue / hypermobility disorders without known genetic causes in the audit:**
       - Retain and explicitly flag phenotypes such as **Hypermobility Spectrum Disorder (HSD)**, **benign joint hypermobility syndrome**, and **generalized joint hypermobility** during the phenotype audit rather than applying a blanket exclusion.
       - Inspect case/control overlaps and counts for these non-monogenic hypermobility codes so we can cleanly run both a **strict hEDS primary analysis** and an **hEDS + HSD sensitivity analysis** (while tracking whether HSD-flagged participants are excluded from clean controls or modeled/evaluated separately).
  2. **Join CDRv9 Genomics Auxiliary Tables (`v9-genomics-folder`):**
     - Require QC-passing short-read WGS and EHR availability.
     - Drop release-flagged sample QC failures.
     - Prune related individuals using the AoU kinship/relatedness table (preferentially retaining cases over controls in related case–control pairs, and guaranteeing no relatives span train/test splits).
     - Attach **genetic ancestry predictions + PC1–PC16**, sex at birth, age, and EHR record span / encounter counts.
  3. **Export Cloud-Only Manifests (`data/`):**
     - `data/manifest_natural_prevalence.parquet`: all eligible unrelated cases + all eligible unrelated controls (~1:400–1:550).
     - `data/manifest_matched.parquet`: cases + ancestry/sex/age-matched controls at the maximum feasible matching ratio.
     - Print aggregate cohort summary counts (respecting AoU minimum cell-size suppression rules).

### Phase 2: Scalable Feature Extraction in Hail / Spark
- **Target scripts (in execution order):**
  1. `scripts/extract_acaf_dosages.py` (**Stage 1:** QC'd, LD-pruned ACAF variant dosage matrix / fold-internal screening prep).
  2. `scripts/extract_gene_features.py` (**Stage 2:** per-gene aggregated coding/genic dosage & functional-consequence count matrix from Exome MT + `variant_annotation_table_CDRv9`).
  3. `scripts/extract_rare_burdens.py` (**Stage 3:** rare-variant gene burden matrix across multiple AF cutoffs, functional masks, missense thresholds, and weightings).
- **Compute Rule:** Never densify the full WGS VDS across ~300k samples. Use the CDRv9 **ACAF MatrixTable** (Stage 1) and **Exome MatrixTable** (Stages 2–3) inside a Hail/Spark cloud app, preserving all annotations/pre-aggregations needed so Phase 3 can sweep representation parameters without re-running Hail from scratch.
- **Tasks:**
  1. Run a single-region smoke test (`INTERVAL = "chr22:20000000-20100000"` or full `chr22`) to validate sample-ID mapping, table schemas, and Spark sizing.
  2. Apply variant & genotype QC across extraction scripts: autosomes only initially (excluding X/Y to prevent sex leakage), `PASS` filter (`len(filters) == 0`), biallelic SNPs/indels, genotype GQ/DP/AB filters, differential missingness filter ($\text{call\_rate} \ge 0.98$ separately in cases and controls), and Hardy-Weinberg equilibrium filtering in controls.
  3. **Stage 1 (`scripts/extract_acaf_dosages.py`):** Export QC-passing ACAF variants at candidate LD thresholds (`ld_r2` $\in \{0.1, 0.2\}$) into Workbench `data/`, and precompute/cache fold-internal ranking statistics per CV fold so sweeping `n_variants` (`100` to `10000`) slices a cached ranked matrix rather than re-running GWAS for every grid point.
  4. **Stage 2 (`scripts/extract_gene_features.py`):** Join Exome variants with `variant_annotation_table_CDRv9` and export consequence-stratified **sparse CSR** gene matrices (`all_coding` vs. `nonsynonymous_plus_lof`) across all allele frequencies (`data/exome_gene_features_*.npz` + `data/gene_features_meta.parquet`) so `aggregation` (`dosage_sum`, `variant_count`, `binary_carrier`) and `transform` (`raw`, `log1p`) can be swept downstream.
  5. **Stage 3 (`scripts/extract_rare_burdens.py`):** Pre-aggregate Exome + `variant_annotation_table_CDRv9` **sparse CSR** burden matrices (`data/exome_rare_burdens_*.npz` + `data/rare_burdens_meta.parquet`) across AF cutoffs (`max_af` $\in \{0.01, 0.001, 0.0001\}$), functional masks (`plof_only`, `plof_plus_damaging_missense`, `separate_plof_and_missense_cols`), missense pathogenicity thresholds (`REVEL>=0.5`, `REVEL>=0.7`, `AlphaMissense_pathogenic` / `CADD>=20`), and weightings (`unweighted_count`, `inverse_af_weighted`, `pathogenicity_weighted`).
  6. *(Optional post-Stage 3)* Compute pathway-level burden aggregations from the Stage 2/3 gene matrices.

### Phase 3: Leak-Free Validation, Resumable Caching & Nested Grid Search
- **Target modules & scripts:** `src/hedspace/splits.py`, `src/hedspace/grids.py` (or `configs/grids.yaml`), `src/hedspace/models.py`, `scripts/train_evaluate.py`; update [requirements.txt](requirements.txt) with `scipy`, `xgboost`, `lightgbm`, and `torch`.
  - Expose `--stage`, `--model`, `--skip-existing`, and `--smoke-test` CLI flags on `scripts/train_evaluate.py` so each `(stage, model)` grid search runs modularly, skips completed configurations automatically, and resumes cleanly if interrupted.
- **Artifact Persistence & Resumable Caching (No Retraining):**
  - **Durable GCS storage:** Persist all run artifacts to the workspace bucket `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/` (with local `outputs/` as the VM cache) so trained models and predictions survive 1-hour autostop or deleting the `$26.40/mo` VM disk.
  - **Frozen splits:** Generate and freeze outer 5-fold and inner-fold indices once in `artifacts/manifests/cv_splits_v1.parquet` so all stages and models compare identically.
  - **Config-hashed run folders (`artifacts/runs/<run_id>/`):** Deterministic hash of `(stage, feature_mode, representation_params, model_family, model_hparams, outer_fold)` storing:
    - `config.json` and `metrics.json`
    - `oof_predictions.parquet` *(Workbench/GCS only)* — enables instant recomputation of thresholds, calibration, Bayes prior recalibration (e.g., 1:3,000), and plots without retraining
    - `model.joblib` / `model.pt` *(Workbench/GCS only)* — serialized trained model + fitted preprocessing pipeline
    - `feature_importance.parquet` — coefficients, SHAP summaries, or permutation importances
  - **Master registry:** Append/update run summaries in `artifacts/grid_search_registry.parquet` (`outputs/grid_search_results.parquet` locally in VM).
- **Nested CV Grid-Search Protocol & Leakage Prevention:**
  - **Outer CV:** 5-fold stratified outer CV (stratified jointly on case/control label and genetic ancestry group) evaluated on untouched natural-prevalence test folds.
  - **Inner CV:** 3-fold (or 5-fold) stratified CV strictly inside each outer training fold, selecting the winning `(representation_params, model_hparams)` pair by **inner-CV PR-AUC (Average Precision)** while logging full inner-CV metrics for every tested combination so parameter sensitivity can be compared directly.
  - All feature selection, scaling, imputation, variant/gene screening, class weighting, calibration, and operating-threshold optimization run **strictly inside training folds** via `sklearn.pipeline.Pipeline`.
- **Handling Real-Prevalence Class Imbalance (~0.2%):**
  - **Never resample or alter validation/test folds**—all metrics must be measured on untouched natural-prevalence folds.
  - Inside training folds only, address imbalance via loss weighting (`class_weight="balanced"`, `scale_pos_weight`, `BCEWithLogitsLoss(pos_weight=...)`) and compare against unweighted training + post-hoc calibration (Platt scaling or isotonic regression fitted on inner validation folds).
- **Representation Parameter Grids (by Stage):**
  - **Stage 0 (Covariates):** `n_pcs` $\in [5, 10, 16]$; `include_ehr_utilization` $\in [\text{False}, \text{True}]$.
  - **Stage 1 (Raw ACAF Dosages):** `ld_r2` $\in [0.1, 0.2]$; `screening_method` $\in [\text{"train\_fold\_gwas\_p"}, \text{"l1\_screen"}]$; `n_variants` $\in [100, 500, 2000, 5000, 10000]$; `encoding` $\in [\text{"additive\_012"}, \text{"dominant\_01"}]$.
  - **Stage 2 (Gene-Level Features):** `consequence_scope` $\in [\text{"all\_coding"}, \text{"nonsynonymous\_plus\_lof"}]$; `aggregation` $\in [\text{"dosage\_sum"}, \text{"variant\_count"}, \text{"binary\_carrier"}]$; `top_k_genes` $\in [500, 2000, 5000, \text{"all"}]$ (fold-internal); `transform` $\in [\text{"raw"}, \text{"log1p"}]$.
  - **Stage 3 (Rare-Variant Burdens):** `max_af` $\in [0.01, 0.001, 0.0001]$; `functional_mask` $\in [\text{"plof\_only"}, \text{"plof\_plus\_damaging\_missense"}, \text{"separate\_plof\_and\_missense\_cols"}]$; `missense_threshold` $\in [\text{"REVEL>=0.5"}, \text{"REVEL>=0.7"}, \text{"AlphaMissense\_pathogenic"}]$ (with `CADD>=20` fallback); `weighting` $\in [\text{"unweighted\_count"}, \text{"inverse\_af\_weighted"}, \text{"pathogenicity\_weighted"}]$; `top_k_genes` $\in [500, 2000, \text{"all"}]$ (fold-internal).
- **Model Hyperparameter Grids (Run at Every Stage 0–3, standalone and `+ Stage 0`):**
  1. **Logistic Regression:** `penalty` $\in [\text{"l2"}, \text{"l1"}, \text{"elasticnet"}]$; `C` $\in [10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1.0, 10.0]$; `l1_ratio` $\in [0.2, 0.5, 0.8]$ (for elasticnet); `class_weight` $\in [\text{None}, \text{"balanced"}]$ (native sparse CSR).
  2. **Random Forest:** `n_estimators` $\in [200, 500]$; `max_depth` $\in [6, 12, 20, \text{None}]$; `min_samples_leaf` $\in [5, 20, 50]$; `max_features` $\in [\text{"sqrt"}, 0.05, 0.2]$; `class_weight` $\in [\text{None}, \text{"balanced"}, \text{"balanced\_subsample"}]$ (uses fold-internal `top_k` subsets / depth caps on ~300k-sample high-dimensional stages to keep runtime bounded).
  3. **XGBoost (`tree_method="hist"`, native sparse CSR):** `max_depth` $\in [3, 5, 7]$; `learning_rate` $\in [0.01, 0.05, 0.1]$ (with early stopping up to 1,000 trees on inner validation PR-AUC); `min_child_weight` $\in [5, 20, 50]$; `subsample` $\in [0.7, 0.9]$; `colsample_bytree` $\in [0.3, 0.6, 1.0]$; `(reg_lambda, reg_alpha)` $\in [(1.0, 0.0), (10.0, 1.0), (50.0, 5.0)]$; `scale_pos_weight` $\in [1.0, \sqrt{\text{neg}/\text{pos}}, \text{neg}/\text{pos}]$.
  4. **Neural Network (PyTorch MLP):** `hidden_dims` $\in [(64,), (128, 64), (256, 128, 64)]$; `dropout` $\in [0.2, 0.4, 0.6]$; `weight_decay` $\in [10^{-4}, 10^{-3}, 10^{-2}]$; `learning_rate` $\in [10^{-4}, 3\times 10^{-4}, 10^{-3}]$ (AdamW + `LayerNorm` + early stopping on inner validation PR-AUC); `pos_weight` $\in [1.0, \sqrt{\text{neg}/\text{pos}}, \text{neg}/\text{pos}]$; `batch_size` $\in [512, 2048]$ with positive-aware/large-batch sampling so every mini-batch contains positives under ~0.2% prevalence (plus optional pathway-structured first hidden layer post-Stage 3).
- **Compute Budget & Practicality:** Execute grids using a **two-stage coarse-to-fine sweep** (or bounded Cartesian sub-grids paired with cached fold-internal variant/gene rankings and pre-aggregated sparse CSR matrices) so every `(stage, model)` grid stays well within AoU Workbench compute and memory limits.

### Phase 4: Evaluation, Calibration, Sanity Checks & Paper Results Export
- **Target script & notebook:** `scripts/export_paper_results.py`, `notebooks/02_model_comparison_and_interpretation.ipynb`.
- **Primary Metrics (mean and 95% CIs across outer real-prevalence test folds):**
  - **PR-AUC (Average Precision)** — primary ranking metric under ~0.2% prevalence (random baseline $\approx 0.002$).
  - **ROC-AUC**
  - **$\Delta\text{PR-AUC}$ and $\Delta\text{ROC-AUC}$ over Stage 0 (ancestry PCs + sex + age + EHR utilization)** — tests true genetic lift beyond demographics at each stage (Stage 1 → Stage 2 → Stage 3).
  - **Precision, Recall, F1, and Precision@Top-$k$** (e.g., top 0.5%, 1%, 5% predicted risk) with decision thresholds selected strictly on inner validation folds.
  - **Calibration:** Brier score, Expected Calibration Error (ECE), and reliability curves at natural prevalence.
- **Grid-Search & Representation Sensitivity Analysis:**
  - Read `outputs/grid_search_results.parquet` (or GCS `grid_search_registry.parquet`) to plot inner/outer PR-AUC sensitivity across representation choices (`n_variants` and `ld_r2` in Stage 1; `consequence_scope`, `aggregation`, and `top_k_genes` in Stage 2; `max_af`, `functional_mask`, `missense_threshold`, and `weighting` in Stage 3) alongside model hyperparameter families across all four classifiers.
- **Mandatory Sanity Checks:**
  1. **Label-permutation test:** Permute training labels and confirm test ROC-AUC collapses to ~0.50 and PR-AUC to ~prevalence (verifies zero pipeline leakage).
  2. **Ancestry-stratified & matched-cohort evaluation:** Report metrics within the largest ancestry group (e.g., EUR-only) and on `manifest_matched.parquet` to verify performance is not driven by population stratification or sex imbalance.
  3. **Known-biology & monogenic-leakage audit:** Inspect top Logistic Regression weights, XGBoost SHAP values, and permutation importances to verify biological plausibility and confirm classic monogenic connective-tissue genes (`COL5A1`, `COL5A2`, `COL3A1`, `TNXB`, `FBN1`, etc.) are not driving predictions due to miscoded cases.
- **Safe Paper-Results Export (`outputs/` vs. `results/` Boundary):**
  - **Strict separation:** `outputs/` (gitignored, stays in Workbench/GCS) holds raw OOF participant predictions, feature matrices, and **serialized model weights** (`model.joblib` / `model.pt` — kept off GitHub due to participant memorization/AoU rules). `results/` (Git-tracked) holds **only** aggregate, publication-ready deliverables generated by `scripts/export_paper_results.py`:
    - `results/tables/*.csv`: outer-fold mean ± 95% CI metric comparisons (`~112` cases/test fold), permutation & matched-cohort summaries, AoU-compliant attrition tables (`>= 20`), and ranked gene importances (without carrier counts `< 20`).
    - `results/figures/*.png` / `.svg`: mean ± CI PR/ROC curves, grid-search sensitivity plots, and **binned** calibration curves (`>= 20` samples per bin; no individual participant scatter points).
    - `results/MANIFEST.md`: run IDs, timestamp, and summary of exported files.
  - **Automated AoU compliance gate:** `scripts/export_paper_results.py` automatically scans every generated table/figure payload and aborts the export if any participant ID column, serialized model file, `< 20` cell count, or back-calculable residual is detected.

---

## 5. Open Decisions Before Coding
- **Confirmed Build Order:** Phase 1 (`scripts/build_cohort_manifest.py`) + **Stage 0** (covariates baseline) first, followed sequentially by **Stage 1** (raw ACAF variant dosage vector), **Stage 2** (gene-level feature matrix), and **Stage 3** (rare-variant burden matrix).
1. **HSD handling in primary vs. sensitivity runs:** Confirm after Phase 1 counts whether HSD-flagged participants without a known genetic cause are (a) excluded from controls only while keeping primary cases strict-hEDS, and (b) also tested as a combined `hEDS + HSD` positive cohort in a sensitivity run.
2. **Existing `hEDS Positive` cohort inspection:** Decide whether to inspect the current Data Explorer `hEDS Positive` concept set in Verily Workbench before writing Phase 1 SQL queries.
