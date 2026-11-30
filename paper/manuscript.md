# Disentangling Clinical Confounding and Polygenic or Rare-Variant Signal in Hypermobile Ehlers–Danlos Syndrome Across 485,104 *All of Us* Genomes

**Hunter King¹\***  
¹[Department and Institution Placeholder]  
\*To whom correspondence should be addressed. Email: `[corresponding.author@institution.edu]`

---

## Abstract

**Motivation:** Hypermobile Ehlers–Danlos syndrome (hEDS) lacks a confirmed molecular diagnosis, and clinic-based biobank cohorts are strongly shaped by healthcare utilization, female diagnostic skew, and ancestry differences that can confound machine-learning predictors. We conducted a staged evaluation of common, coding, and rare-variant genomic risk in *All of Us* Controlled Tier v9 while isolating confounding from reverse-causal EHR utilization.

**Results:** Across 485,104 unrelated participants (555 hEDS cases, 484,549 controls; 0.114% prevalence), adding EHR utilization to baseline age, sex, and ancestry principal components (PCs) raised 5-fold precision–recall AUC (PR-AUC) from 0.0073 (Stage 0, no EHR; ROC-AUC 0.8672) to 0.0475 (Stage 0.5, with EHR; ROC-AUC 0.9435). In 1:20 age-, sex-, and ancestry-matched controls, Stage 0 discrimination collapsed to chance (ROC-AUC 0.5030). Adding common variants (Stage 1), exome gene rollups (Stage 2), or rare deleterious burdens (Stage 3) yielded no statistically significant lift over Stage 0 (`compact` Stage 3 MLP PR-AUC 0.0074 vs. 0.0066; ΔPR-AUC = +0.0008, matched ROC-AUC 0.4941), although parsimonious 10–100 feature sets consistently reduced overfitting noise relative to 500–2,000 features. Zero monogenic connective-tissue genes drove predictions, and all label-permutation checks collapsed to chance.

**Availability and implementation:** Source code, cohort queries, and aggregated policy-compliant results are implemented in Python and available at https://github.com/HMKing2006/hEDSpace.

**Contact:** `[corresponding.author@institution.edu]`

**Supplementary information:** Summary figures (`results/figures/pr_roc_curves.png`, `results/figures/calibration_curves.png`) and aggregated CSV tables are provided in [../results/MANIFEST.md](../results/MANIFEST.md).

---

## 1. Introduction

Hypermobile Ehlers–Danlos syndrome (hEDS) is the most common connective-tissue disorder within the Ehlers–Danlos spectrum, yet unlike Mendelian subtypes driven by structural collagen or extracellular-matrix enzymes, its genetic architecture remains unresolved (Malfait et al., 2017). Population biobanks combining electronic health records (EHR) with short-read whole-genome sequencing (srWGS), such as the *All of Us* Research Program (All of Us Research Program Investigators, 2019; All of Us Research Program Genomics Investigators, 2024), enable systematic screening across common polygenic variation, gene-level coding burdens, and rare loss-of-function alleles.

Evaluating predictive genomics in rare biobank phenotypes (~0.1% EHR prevalence) presents three methodological hazards. First, clinical encounter counts and total recorded conditions frequently reflect post-diagnostic healthcare utilization (reverse causality) rather than pre-morbid biological risk. Second, diagnosed hEDS cohorts exhibit marked female and European-ancestry enrichment, allowing unadjusted classifiers to achieve high overall ROC-AUC purely through demographic or population-structure proxies while failing under realistic clinical precision–recall trade-offs (Saito and Rehmsmeier, 2015). Third, folding hundreds or thousands of candidate genetic features into cross-validation without strict outer-test isolation risks winner's curse overfitting.

Here, we report an end-to-end, nested cross-validated benchmark across 485,104 *All of Us* Controlled Tier Dataset v9 (CDRv9) participants comparing four model families across a five-tier modeling ladder: a reverse-causality-free demographic/PC baseline (Stage 0), an EHR-augmented clinical baseline (Stage 0.5), LD-pruned common variants (Stage 1), all-frequency coding gene rollups (Stage 2), and rare deleterious exome gene burdens (Stage 3).

---

## 2. Materials and methods

### 2.1 Cohort construction and phenotype refinement
Participants were ascertained from *All of Us* CDRv9 EHR and srWGS data under Workbench workspace policies. Cases were identified using the specific standard OMOP condition concept *Hypermobile Ehlers-Danlos syndrome* (OMOP `4148925`; SNOMED CT `30652003`; $N = 700$ prior to exclusions), intentionally omitting generic unspecified Ehlers–Danlos codes (ICD-10-CM `Q79.60`/`Q79.69`). To avoid residual Mendelian contamination, we excluded 42 participants with co-occurring diagnoses across 14 monogenic EDS or hereditary connective-tissue disorders (classical, vascular, arthrochalasia, dermatosparaxis, classical-like, brittle cornea, Marfan, Loeys–Dietz, osteogenesis imperfecta, Stickler, pseudoxanthoma elasticum, and hereditary cutis laxa, plus ICD-10-CM `Q79.61` and `Q79.63`), leaving $N = 658$ candidate cases.

Requiring EHR records, srWGS ancestry principal components (`ancestry_preds.tsv`), passing sample release QC (`flagged_samples.tsv`), and case-preferential kinship pruning (`samples_relatedness.tsv`, priority-queue pruning ensuring no relatives span train/test folds) removed 103 participants and produced a final analytic cohort of **$N_{\text{case}} = 555$** cases (ancestry distribution collapsed for small-cell compliance: 485 EUR, 45 AMR, and 25 Other/Unknown combined) and **$N_{\text{control}} = 484{,}549$** eligible controls without EDS, monogenic CTD, or hypermobility spectrum disorder diagnoses ($N_{\text{total}} = 485{,}104$; natural prevalence 0.1144%).

To separate true genetic signal from age, sex, and ancestry skew, we additionally constructed a 1:20 matched evaluation manifest ($N_{\text{case}} = 555$, $N_{\text{control}} = 11{,}100$, $N_{\text{total}} = 11{,}655$) pairing cases with controls exact on predicted genetic ancestry (`ancestry_pred`) and sex at birth and nearest on standardized Euclidean distance across `PC1`–`PC10` and `age_years`.

### 2.2 Genomic extraction and staged feature representation
Autosomal genomic matrices were extracted directly from CDRv9 PLINK 2 shards (Chang et al., 2015) for ACAF common variants (Stage 1; 1.48 TiB) and Exome sequencing (Stages 2–3; 130.71 GiB) paired with a deduplicated canonical/MANE coding transcript table derived from `v9_vat_bigquery` (18,938,878 annotated coding/splice/LoF/SpliceAI/REVEL variant rows) (Ioannidis et al., 2016; Jaganathan et al., 2019). Sex chromosomes X and Y were excluded across all genomic stages to prevent models from re-learning the >90% female diagnostic skew. Five representation stages were defined on frozen CV splits (`cv_splits_v1.parquet`):

- **Stage 0 (`demographics_pcs_no_ehr`):** Baseline age (`age_years`), sex at birth (`sex_at_birth`), and ancestry PCs (`PC1`–`PC16`, sweeping 5, 10, or 16 PCs), strictly omitting EHR utilization.
- **Stage 0.5 (`demographics_pcs_plus_ehr`):** Stage 0 covariates plus log-scaled EHR utilization covariates (`n_visits`, `n_conditions`, `ehr_span_years`).
- **Stage 1 (Common ACAF variants):** Autosomal biallelic variants screened by training-fold GWAS Cochran–Armitage trend $z$-scores inside each outer training split (top 15,000 per fold), LD-pruned on a deterministic 5,000-control panel at $r^2 \in \{0.1, 0.2\}$ (yielding 5,506 and 5,524 union candidate variants across folds), and encoded as additive (`0/1/2`) or dominant (`0/1`) genotypes.
- **Stage 2 (Exome coding gene rollups):** Fold-masked (`outer_fold != f`) union of top 4,016 autosomal genes aggregated across `all_coding` or `nonsynonymous_plus_lof` scopes via `dosage_sum` or `binary_carrier` encodings (`raw` or `log1p`).
- **Stage 3 (Rare deleterious gene burdens):** All 18,307 autosomal coding genes across rare-variant frequency cutoffs ($\text{max\_af} \in \{0.01, 0.001, 0.0001\}$), functional masks (`plof_only` vs. `plof_plus_damaging_missense` with REVEL $\ge 0.7$ or SpliceAI $\ge 0.5$), and unweighted or inverse-AF-weighted burdens.

For Stages 1–3, genomic blocks were evaluated in three modes: `plus_stage0_no_ehr` (primary test of incremental genomic value above Stage 0), `plus_stage0.5_with_ehr` (incremental value above clinical utilization), and `standalone` (genomics alone).

### 2.3 Nested cross-validation, grid search, and model families
All models were evaluated on identical 5-fold stratified outer CV splits (stratified on case status and genetic ancestry; `min_fold_n_pos = 111`, `min_fold_n_total = 97,020`). Within each outer training fold, factorized inner validation selected winning representation parameters and hyperparameters by inner-validation PR-AUC across 315 cached outer-stage model runs (1,374 unique grid configurations).

To test whether smaller genomic feature sets reduce overfitting noise under $N_{\text{case}} = 555$, we ran both a `coarse` representation grid (`n_variants` $\in \{100, 500, 2000\}$ in Stage 1; `top_k_genes` $\in \{500, 2000\}$ in Stages 2–3) and an ultra-sparse `compact` grid (`top_k` $\in \{10, 25, 50, 100\}$) under `plus_stage0_no_ehr`. Four model families were benchmarked consistently: (i) penalized Logistic Regression (`L2`, `L1`, and `ElasticNet`), (ii) Random Forest (`n_estimators=100`, `min_samples_leaf=20`), (iii) sparse `hist` XGBoost (`xgb.train` with `max_bin=64` and `eval_metric="aucpr"`) (Chen and Guestrin, 2016), and (iv) regularized PyTorch MLPs (`LayerNorm`, dropout `0.3`, AdamW, early stopping). All scaling, imputation, screening, class weighting, and post-hoc calibration executed strictly inside training folds.

### 2.4 Evaluation, sanity checks, and AoU governance
The primary metric was outer-fold mean PR-AUC with 95% confidence intervals across folds (Saito and Rehmsmeier, 2015), reported alongside ROC-AUC, Brier score, Expected Calibration Error (ECE), incremental $\Delta$PR-AUC and $\Delta$ROC-AUC versus Stage 0 and Stage 0.5, `EUR`-stratified metrics ($N_{\text{case}} = 485$), and 1:20 matched-cohort evaluation (`manifest_matched.parquet`). Every stage underwent label-permutation testing (`logistic_regression`), and all 1,515 exported top-feature rankings (`top_features_summary.csv`) were audited against monogenic connective-tissue genes (`COL5A1`, `COL5A2`, `COL3A1`, `TNXB`, `FBN1`, `COL1A1`, `COL1A2`, `PLOD1`, `FBN2`, `TGFBR*`, `SMAD*`). Automated AoU export checks enforced cell counts $\ge 20$, suppressed participant identifiers, and excluded model weights from exported artifacts.

**Table 1.** Cohort counts, feature dimensions, and experimental scope across CDRv9 modeling stages.

| Dataset / Stage | $N_{\text{total}}$ | Cases ($N$) | Feature Dimensionality / Grid |
| :--- | ---: | ---: | :--- |
| Natural prevalence | 485,104 | 555 | 5-fold CV ($\ge 111$ cases/fold) |
| 1:20 Matched test | 11,655 | 555 | Ancestry + sex + PC/age matched |
| EUR stratum | — | 485 | Largest genetic ancestry |
| Stage 0 (`no_ehr`) | 485,104 | 555 | Age, sex, `PC1`–`PC16` (`5, 10, 16`) |
| Stage 0.5 (`with_ehr`) | 485,104 | 555 | Stage 0 + 3 EHR metrics |
| Stage 1 (ACAF) | 485,104 | 555 | `coarse` 100–2,000; `compact` 10–100 |
| Stage 2 (Exome) | 485,104 | 555 | `coarse` 500–2,000; `compact` 10–100 |
| Stage 3 (Rare) | 485,104 | 555 | `coarse` 500–2,000; `compact` 10–100 |

---

## 3. Results

### 3.1 EHR utilization and demographic skew explain baseline discrimination
Table 2 contrasts the clean demographic/ancestry baseline (Stage 0) with the clinical utilization baseline (Stage 0.5). Without EHR covariates, Stage 0 `logistic_regression` achieved PR-AUC 0.0073 (95% CI 0.0061–0.0085; ROC-AUC 0.8672), closely followed by MLP (0.0066), Random Forest (0.0058), and XGBoost (0.0056). Adding three EHR utilization metrics in Stage 0.5 increased PR-AUC more than six-fold to 0.0475 (`coarse` `logistic_regression`, ROC-AUC 0.9435; `smoke` MLP 0.0504, ROC-AUC 0.9371), accounting for over 85% of the total clinical discrimination signal ($\Delta\text{PR-AUC} = +0.0402$ vs. Stage 0). Top Stage 0.5 feature weights were dominated by `n_conditions`, `age_years`, `sex_Male`, `n_visits`, and `pc_1`.

Crucially, when Stage 0 predictions were evaluated on the 1:20 matched cohort (chance PR-AUC 0.0476, ROC-AUC 0.5000), Stage 0 `logistic_regression` collapsed from ROC-AUC 0.8672 overall to 0.5030 (matched PR-AUC 0.0534), whereas Stage 0.5 `logistic_regression` retained 0.8190 ROC-AUC (matched PR-AUC 0.2316). Thus, Stage 0 separation reflects demographic and ancestry differences between diagnosed hEDS cases and biobank controls rather than within-stratum disease risk.

**Table 2.** Five-fold outer cross-validation performance of Stage 0 (no EHR) and Stage 0.5 (with EHR) baselines on natural-prevalence ($N = 485{,}104$), EUR, and 1:20 matched ($N = 11{,}655$) cohorts.

| Stage | Model (`coarse`) | PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier | ECE | EUR PR / ROC | Matched PR / ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 (`no_ehr`) | Logistic Reg. | 0.0073 [0.0061, 0.0085] | 0.8672 [0.8552, 0.8791] | 0.001147 | 0.000078 | 0.0080 / 0.8396 | 0.0534 / 0.5030 |
| Stage 0 (`no_ehr`) | MLP | 0.0066 [0.0053, 0.0079] | 0.8635 [0.8517, 0.8753] | 0.001139 | 0.000043 | 0.0071 / 0.8345 | 0.0497 / 0.4935 |
| Stage 0 (`no_ehr`) | Random Forest | 0.0058 [0.0052, 0.0063] | 0.8538 [0.8410, 0.8667] | 0.001139 | 0.000055 | 0.0062 / 0.8205 | 0.0456 / 0.4741 |
| Stage 0 (`no_ehr`) | XGBoost | 0.0056 [0.0050, 0.0063] | 0.8411 [0.8261, 0.8562] | 0.001141 | 0.000020 | 0.0062 / 0.8110 | 0.0475 / 0.4891 |
| Stage 0.5 (`with_ehr`) | Logistic Reg. | 0.0475 [0.0356, 0.0595] | 0.9435 [0.9394, 0.9475] | 0.001116 | 0.000065 | 0.0516 / 0.9299 | 0.2316 / 0.8190 |
| Stage 0.5 (`with_ehr`) | MLP | 0.0469 [0.0386, 0.0553] | 0.9399 [0.9282, 0.9517] | 0.001119 | 0.000036 | 0.0501 / 0.9273 | 0.2386 / 0.8214 |
| Stage 0.5 (`with_ehr`) | XGBoost | 0.0442 [0.0282, 0.0602] | 0.9322 [0.9225, 0.9420] | 0.001121 | 0.000075 | 0.0490 / 0.9153 | 0.2160 / 0.8096 |
| Stage 0.5 (`with_ehr`) | Random Forest | 0.0426 [0.0342, 0.0510] | 0.9173 [0.8990, 0.9357] | 0.001121 | 0.000032 | 0.0466 / 0.9043 | 0.2257 / 0.7993 |

### 3.2 Stages 1–3 genomic evaluation and parsimonious `compact` grids
Adding Stage 1 common variants, Stage 2 exome rollups, or Stage 3 rare deleterious burdens to Stage 0 (`plus_stage0_no_ehr`) did not yield significant improvements over Stage 0 alone (Table 3). Under `coarse` grids (100–2,000 genetic features), genomic noise slightly degraded Stage 0 performance across all models ($\Delta$PR-AUC $-0.0000$ to $-0.0047$), most severely in Stage 1 linear and MLP models (Logistic Regression PR-AUC 0.0026 vs. 0.0073 in Stage 0; MLP 0.0031 vs. 0.0066). Similarly, concatenating noisy genomic blocks onto Stage 0.5 (`plus_stage0.5_with_ehr`) lowered EHR-driven PR-AUC from 0.0475 to 0.0092–0.0390 across linear/MLP models and 0.0233–0.0343 for tree ensembles.

In contrast, constraining genomic representations to 10–100 features (`compact` preset) reduced overfitting variance across every stage and non-tree model family:
- **Stage 1 (`plus_stage0_no_ehr`):** Logistic Regression recovered from PR-AUC 0.0026 (`coarse`) to 0.0071 (`compact`; $\Delta\text{PR} = -0.0002$ vs. Stage 0), MLP from 0.0031 to 0.0060, Random Forest from 0.0041 to 0.0057, and XGBoost from 0.0050 to 0.0054.
- **Stage 2 (`plus_stage0_no_ehr`):** MLP improved from 0.0050 (`coarse`) to 0.0066 (`compact`; $\Delta\text{PR} = -0.0000$) and Logistic Regression from 0.0046 to 0.0064.
- **Stage 3 (`plus_stage0_no_ehr`):** The `compact` MLP reached the highest overall no-EHR point estimate (PR-AUC 0.0074 [0.0046, 0.0102]; $\Delta\text{PR} = +0.0008$ vs. Stage 0 MLP), though with overlapping confidence intervals and matched ROC-AUC 0.4941.

**Table 3.** Stages 1–3 outer-test PR-AUC and ROC-AUC across `coarse`, `compact`, `plus_stage0.5_with_ehr`, and `standalone` evaluations. Incremental $\Delta\text{PR}$ is computed against the matching model family in Stage 0 (`no_ehr`).

| Stage & Mode | Preset | Model | PR-AUC (95% CI) | ROC-AUC | $\Delta$PR vs. S0 | Matched PR / ROC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| S1 `plus_stage0_no_ehr` | `coarse` | XGBoost | 0.0050 [0.0046, 0.0054] | 0.8223 | $-0.0007$ | 0.0504 / 0.4946 |
| S1 `plus_stage0_no_ehr` | `coarse` | Logistic Reg. | 0.0026 [0.0023, 0.0028] | 0.6941 | $-0.0047$ | 0.0474 / 0.4774 |
| S1 `plus_stage0_no_ehr` | `compact` | Logistic Reg. | 0.0071 [0.0051, 0.0091] | 0.8564 | $-0.0002$ | 0.0548 / 0.5100 |
| S1 `plus_stage0_no_ehr` | `compact` | MLP | 0.0060 [0.0054, 0.0067] | 0.8482 | $-0.0006$ | 0.0515 / 0.4992 |
| S1 `plus_stage0.5_with_ehr` | `coarse` | Random Forest | 0.0343 [0.0258, 0.0427] | 0.8992 | $+0.0285$ | 0.1949 / 0.7639 |
| S1 `standalone` | `coarse` | XGBoost | 0.0018 [0.0014, 0.0021] | 0.6114 | $-0.0039$ | 0.0539 / 0.5156 |
| S2 `plus_stage0_no_ehr` | `coarse` | XGBoost | 0.0055 [0.0047, 0.0063] | 0.8374 | $-0.0001$ | 0.0488 / 0.4906 |
| S2 `plus_stage0_no_ehr` | `coarse` | Logistic Reg. | 0.0046 [0.0033, 0.0058] | 0.7679 | $-0.0027$ | 0.0561 / 0.5031 |
| S2 `plus_stage0_no_ehr` | `compact` | MLP | 0.0066 [0.0059, 0.0072] | 0.8585 | $-0.0000$ | 0.0513 / 0.5004 |
| S2 `plus_stage0_no_ehr` | `compact` | Logistic Reg. | 0.0064 [0.0055, 0.0072] | 0.8487 | $-0.0009$ | 0.0543 / 0.5035 |
| S2 `plus_stage0.5_with_ehr` | `coarse` | XGBoost | 0.0246 [0.0174, 0.0317] | 0.8952 | $+0.0189$ | 0.1863 / 0.7588 |
| S2 `standalone` | `coarse` | Logistic Reg. | 0.0018 [0.0016, 0.0021] | 0.6258 | $-0.0054$ | 0.0566 / 0.5025 |
| S3 `plus_stage0_no_ehr` | `coarse` | Logistic Reg. | 0.0062 [0.0053, 0.0072] | 0.8624 | $-0.0010$ | 0.0525 / 0.5022 |
| S3 `plus_stage0_no_ehr` | `coarse` | MLP | 0.0061 [0.0048, 0.0074] | 0.8471 | $-0.0005$ | 0.0507 / 0.4938 |
| S3 `plus_stage0_no_ehr` | `compact` | MLP | 0.0074 [0.0046, 0.0102] | 0.8597 | $+0.0008$ | 0.0548 / 0.4941 |
| S3 `plus_stage0_no_ehr` | `compact` | Logistic Reg. | 0.0066 [0.0057, 0.0075] | 0.8660 | $-0.0007$ | 0.0525 / 0.4986 |
| S3 `plus_stage0.5_with_ehr` | `coarse` | Logistic Reg. | 0.0390 [0.0273, 0.0506] | 0.9416 | $+0.0317$ | 0.2247 / 0.8136 |
| S3 `standalone` | `coarse` | XGBoost | 0.0013 [0.0012, 0.0014] | 0.5087 | $-0.0044$ | 0.0518 / 0.5055 |

![Stage 1 sensitivity to variant count](../results/figures/stage1_n_variants_sensitivity.png)
*Figure 1. Stage 1 inner-CV PR-AUC across fold-screened ACAF variant counts (`10`–`2,000`). High inner-CV PR-AUC (`0.596`–`0.618` at `n_variants=2,000`) reflects inner winner's curse that collapses on held-out outer folds.*

![Stage 2 sensitivity to gene count](../results/figures/stage2_top_k_genes_sensitivity.png)
*Figure 2. Stage 2 inner-CV PR-AUC sensitivity across `top_k_genes` (`10`–`2,000`).*

![Stage 3 sensitivity to max AF cutoff](../results/figures/stage3_max_af_sensitivity.png)
*Figure 3. Stage 3 inner-CV PR-AUC sensitivity across rare-variant allele frequency thresholds ($\text{max\_af} \in \{10^{-4}, 10^{-3}, 10^{-2}\}$).*

### 3.3 Sensitivity cohorts, permutation checks, and leakage audits
Table 4 summarizes diagnostic sensitivity checks across stages. In `standalone` evaluations (genomics only), Stage 1 XGBoost (ROC-AUC 0.6114) and Stage 2 Logistic Regression (ROC-AUC 0.6258) achieved modest above-chance global discrimination, but both collapsed to null within `EUR` alone (ROC-AUC 0.5159 and 0.5032) and 1:20 matched controls (0.5156 and 0.5025), demonstrating that unadjusted marginal genomic screening captures ancestry stratification rather than disease etiology. Stage 3 rare burdens in `standalone` mode yielded null ROC-AUC both globally (0.4947–0.5087) and inside `EUR` (0.4916–0.5051).

Every label-permutation run across Stages 0, 0.5, and 1–3 collapsed cleanly to chance prevalence (PR-AUC 0.0010–0.0012; ROC-AUC 0.4504–0.5148). Auditing all 1,515 top-ranked features in `top_features_summary.csv` yielded zero hits among monogenic connective-tissue loci (`COL5A1`, `COL5A2`, `COL3A1`, `TNXB`, `FBN1`, `COL1A1`, `COL1A2`, `PLOD1`, `FBN2`, `TGFBR*`, `SMAD*`), confirming no Mendelian miscoding leakage. Inspection of `grid_search_summary.csv` (Figure 1) confirmed that Stage 1 `coarse` (`n_variants=2,000`) reached inner-CV PR-AUC 0.6177 (`plus_stage0.5_with_ehr` MLP), 0.5963 (`plus_stage0_no_ehr` MLP), and 0.0886 (`standalone` Logistic Regression) because `acaf_fold_candidates` ranked SNPs once on `outer_train` (`in_tr + in_val`), whereas untouched outer test folds dropped to 0.0026–0.0092. Overall outer-fold ROC/PR curves and binned calibration plots ($n \ge 20$) are shown in [pr_roc_curves.png](../results/figures/pr_roc_curves.png) and [calibration_curves.png](../results/figures/calibration_curves.png).

**Table 4.** Sensitivity and permutation sanity checks (`coarse` unless noted).

| Check / Model | Subset | Global PR / ROC | EUR ROC | Matched ROC |
| :--- | :--- | :---: | :---: | :---: |
| S0 LR (perm) | `no_ehr` | 0.0011 / 0.4504 | 0.4453 | 0.4905 |
| S0.5 LR (perm, `smoke`) | `with_ehr` | 0.0012 / 0.4886 | 0.4979 | 0.5589 |
| S1 XGB (`standalone`) | ACAF | 0.0018 / 0.6114 | 0.5159 | 0.5156 |
| S1 LR (perm) | `plus_S0` | 0.0012 / 0.4933 | 0.4800 | 0.4840 |
| S2 LR (`standalone`) | Exome | 0.0018 / 0.6258 | 0.5032 | 0.5025 |
| S2 LR (perm) | `plus_S0` | 0.0011 / 0.4978 | 0.4983 | 0.5025 |
| S3 XGB (`standalone`) | Rare | 0.0013 / 0.5087 | 0.5051 | 0.5055 |
| S3 LR (perm) | `plus_S0` | 0.0011 / 0.4735 | 0.4884 | 0.5121 |

---

## 4. Discussion

By decomposing prediction into reverse-causality-free covariates (Stage 0), clinical utilization (Stage 0.5), and three tiers of genomic variation across 485,104 *All of Us* participants, this study demonstrates how strongly EHR healthcare utilization and demographic/ancestry skew can masquerade as predictive performance in rare-disease machine learning. When EHR utilization is removed and controls are matched 1:20 on ancestry, sex, and age, Stage 0 ROC-AUC drops from 0.8672 to 0.5030, and neither common ACAF variants, coding gene rollups, nor single-gene rare deleterious burdens add reproducible signal at $N_{\text{case}} = 555$.

Methodologically, three findings inform future biobank genomics pipelines. First, parsimonious feature caps (`compact`, 10–100 features) consistently protected linear and neural models from high-dimensional variance compared with 500–2,000-feature blocks. Second, when strong covariates coexist with sparse noisy genetic blocks (`plus_stage0.5_with_ehr`), tree ensembles (`random_forest`, `xgboost`) resisted covariate dilution better than penalized linear or neural models. Third, even fold-internal outer-train GWAS ranking causes severe inner-CV optimism (PR-AUC $\approx 0.60$) when inner validation splits overlap the screened outer training pool, underscoring the necessity of completely untouched outer test folds and matched sensitivity cohorts.

Several limitations guide next-generation modeling. First, with 555 cases, genome-wide single-variant or pairwise gene interaction searches ($>10^8$ pairs) lack power for modest polygenic or oligogenic effect sizes. Second, our clean control pool excluded diagnosed hypermobility disorders, yet undiagnosed cases or phenotypically heterogeneous hEDS subgroups may attenuate effect estimates. Future work targeting high-risk gene combinations should compress exome burdens into biologically curated connective-tissue and matrisome pathways (~50–200 features), use covariate-adjusted screening or Stage 0 log-odds offsets inside 1:20 matched or `EUR`-restricted cohorts, and apply interpretable interaction architectures such as Explainable Boosting Machines, hierarchical pairwise interaction regression, or stability-selected shallow rule ensembles.

---

## Acknowledgements & Statements
- **Acknowledgements:** We gratefully acknowledge *All of Us* participants for their contributions, without whom this research would not have been possible. We also thank the National Institutes of Health's *All of Us* Research Program for making available the participant data examined in this study.
- **Funding:** [Funding statement placeholder.]
- **Conflict of interest:** None declared.
- **Data availability:** Individual-level data from the *All of Us* Research Program Controlled Tier Dataset v9 are accessible to authorized researchers through the *All of Us* Researcher Workbench (`https://workbench.researchallofus.org`). Pipeline code and policy-compliant aggregate summary tables and figures are available at `https://github.com/HMKing2006/hEDSpace`.

---

## References
1. All of Us Research Program Investigators (2019). The "All of Us" Research Program. *N. Engl. J. Med.*, 381(7), 668–676. doi:10.1056/NEJMsr1809937.
2. All of Us Research Program Genomics Investigators (2024). Genomic data in the All of Us Research Program. *Nature*, 627(8003), 340–346. doi:10.1038/s41586-023-06957-x.
3. Chang, C.C. et al. (2015). Second-generation PLINK: rising to the challenge of larger and richer datasets. *GigaScience*, 4, 7. doi:10.1186/s13742-015-0047-8.
4. Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 785–794. doi:10.1145/2939672.2939785.
5. Ioannidis, N.M. et al. (2016). REVEL: An Ensemble Method for Predicting the Pathogenicity of Rare Missense Variants. *Am. J. Hum. Genet.*, 99(4), 877–885. doi:10.1016/j.ajhg.2016.08.016.
6. Jaganathan, K. et al. (2019). Predicting Splicing from Primary Sequence with Deep Learning. *Cell*, 176(3), 535–548.e24. doi:10.1016/j.cell.2018.12.015.
7. Malfait, F. et al. (2017). The 2017 international classification of the Ehlers–Danlos syndromes. *Am. J. Med. Genet. C Semin. Med. Genet.*, 175(1), 8–26. doi:10.1002/ajmg.c.31552.
8. Saito, T. and Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432. doi:10.1371/journal.pone.0118432.
