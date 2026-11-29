# hEDSpace Living Methods & Decision Log

A manuscript-ordered **living Methods draft and scientific decision trail** for the **hEDS Investigation** in the *All of Us* (AoU) Researcher Workbench. Each section pairs publication-ready **Current Method** prose with a collapsible **Decision Trail & Lab Notes** record preserving the underlying reasoning, ruled-out alternatives, exact concept/parameter specs, and open refinements.

> [!CAUTION]
> **AoU Data & Statistics Dissemination Policy Guardrail:**
> This file is tracked in Git outside Verily Workbench. **Never** record participant IDs, individual-level genotypes/clinical records, any participant cell count `< 20`, or complementary counts that allow back-calculation of a `< 20` cell by subtraction. Raw subgroups `< 20` are collapsed into `>= 20` composite bins or suppressed.

**Study Provenance:** Verily Workbench workspace `heds-investigation` (billing project `wb-spotless-pecan-6923`, region `us-east4`) · *All of Us* Controlled Tier Dataset v9 (`cdrv9`, underlay `aouC2024Q3R8` / `aouC2025Q4R6`, BigQuery `wb-silky-artichoke-2408.C2025Q4R6`) · `variant_annotation_table_CDRv9` · `v9-genomics-folder` · Data Explorer cohort `hEDS Positive` (`b5afb3ac-558a-4a11-94b6-c2ddbdb5f3cf`, last modified `2026-11-28T09:00:28Z`). See also [README.md](README.md) and [PLAN.md](PLAN.md).

---

## 1. Study Population & Phenotyping

**Current Method:** Cases were ascertained from the *All of Us* Controlled Tier v9 (`cdrv9`) EHR domain using the standard OMOP condition concept `Hypermobile Ehlers-Danlos syndrome` (OMOP `4148925`; SNOMED CT `30652003`), yielding $N = 700$ participants prior to exclusions. To prevent models from learning known Mendelian collagen or extracellular-matrix loci rather than idiopathic hEDS biology, participants with co-occurring diagnoses for 14 monogenic Ehlers-Danlos or hereditary connective-tissue disorders (including classical, vascular, arthrochalasia, dermatosparaxis, classical-like, brittle cornea, Marfan, Loeys-Dietz, osteogenesis imperfecta, Stickler, pseudoxanthoma elasticum, and hereditary cutis laxa concepts, plus ICD-10-CM `Q79.61` and `Q79.63` source codes) were excluded ($42$ excluded; $N = 658$). Hypermobility disorders without known monogenic causes—such as Hypermobility Spectrum Disorder (HSD), `Hypermobility syndrome` (`76790`), `Generalized benign joint hypermobility` (`4347405`), `Localized benign joint hypermobility` (`4345678`), and `Familial articular hypermobility syndrome` (`4324953`)—were retained and flagged during phenotype auditing for downstream sensitivity analyses. Requiring EHR availability, short-read whole-genome sequencing (`ancestry_preds.tsv`), release sample-QC passing status (`flagged_samples.tsv`), and kinship pruning (`samples_relatedness.tsv`, retaining cases preferentially) yielded a final analytic cohort of **$N = 555$** cases ($103$ excluded combined across genomic/QC/kinship steps). Among these $N = 555$ cases, genetic ancestry distribution (collapsed `< 20`) was **485 EUR**, **45 AMR**, and **25 Other / Unknown (combined)**, with a >90% female sex-at-birth skew and predominantly young-to-middle adult age distribution (18–45 years).

<details>
<summary>Decision Trail &amp; Lab Notes — OMOP/SNOMED codes, concept audit, and attrition table (2026-11-28)</summary>

- **2026-11-28 — Strict hEDS inclusion (`positive` group):** Selected OMOP `4148925` (`Hypermobile Ehlers-Danlos syndrome`, SNOMED `30652003`, `tanagra-conditions`) and intentionally omitted generic/unspecified `Ehlers-Danlos syndrome` (OMOP `79145`, SNOMED `398114001`, ICD-10-CM `Q79.60`/`Q79.69`) so unsubtyped classical/vascular EDS cases do not contaminate the case set.
- **2026-11-28 — Critical exclusion pitfall avoided:** Did **not** add umbrella `Ehlers-Danlos syndrome` (`79145`) to the exclusion group because `4148925` is an OMOP descendant and excluding the parent wipes out all $700$ cases. Instead excluded 14 specific standard SNOMED concepts (`exclude_monogenic_ctd`):
  - *Non-hEDS EDS subtypes:* `Ehlers-Danlos syndrome classic type` (`37395762` / SNOMED `715318006`, subsumes classic type 2 `37168898`), `Vascular Ehlers-Danlos syndrome` (`4062070` / SNOMED `17025000`), `Ehlers-Danlos and osteogenesis imperfecta syndrome` (`37116658` / SNOMED `733457006`), `Arthrochalasia Ehlers-Danlos syndrome` (`4205583` / SNOMED `55711009`), `Classical-like Ehlers-Danlos syndrome type 1` (`36674514` / SNOMED `778022009`), `Brittle cornea syndrome` (`36714021` / SNOMED `719096006`), `Dermatosparaxis Ehlers-Danlos syndrome` (`37164984` / SNOMED `1237225007`).
  - *Other monogenic CTDs:* `Marfan's syndrome` (`258540` / SNOMED `19346006`, subsumes cardiovascular Marfan `42535191`), `Loeys-Dietz syndrome` (`40486979` / SNOMED `446263001`), `Osteogenesis imperfecta` (`78257` / SNOMED `78314001`), `Stickler syndrome` (`4302891` / SNOMED `78675000`), `Stickler syndrome type 1` (`605240` / SNOMED `1010668008`), `Pseudoxanthoma elasticum` (`4090976` / SNOMED `252246005`), `Cutis laxa` (`4242416` / SNOMED `58588007`).
- **2026-11-28 — Vocabulary audit (`--audit-concepts`) &amp; SQL refinements (`9d9b13c`):**
  - Confirmed ICD-10-CM codes in CDRv9: `Q79.6` (`35211142`), `Q79.60` (`1553837`, unspecified), `Q79.61` (`1553838`, Classical), `Q79.62` (`1553839`, Hypermobile), `Q79.63` (`1553840`, Vascular—added with `Q79.61` to `MONOGENIC_EDS_ICD10_PREFIXES` source-concept exclusions), `Q79.69` (`1553841`, Other).
  - Confirmed `Cutis laxa` (`4242416`) includes hereditary concepts (`4114853` Inherited cutis laxa, `4009171` autosomal dominant, `4110115`/`4110116` recessive types I/II, `4111471` neonatal marfanoid) alongside acquired/senile/eyelid concepts (`4026031` acquired type, `4202842`/`35208572` cutis laxa senilis, `36717016`/`36712694` eyelid cutis laxa); updated `build_cohort_sql` to filter out `acquired|senilis|senile|eyelid|blepharochalasis|dermatochalasis`.
  - Confirmed and added standard non-monogenic hypermobility concepts to `HSD_STANDARD_CONCEPT_IDS`: `4324953` (`Familial articular hypermobility syndrome`), `76790` (`Hypermobility syndrome`, SNOMED `85551004`), `4347405` (`Generalized benign joint hypermobility`), `4345678` (`Localized benign joint hypermobility`), alongside ICD-10-CM `M35.7` (`35208838`) and ICD-9-CM `728.5` (`44822224`) via `HSD_NAME_REGEX`.
- **2026-11-28 — Final Analytic Case Attrition (`scripts/build_cohort_manifest.py`):**

| Step | Filter Applied | Remaining ($N$) | Excluded ($N$) |
|---|---|---:|---:|
| 1. Base inclusion (`positive`) | OMOP `4148925` (`Hypermobile Ehlers-Danlos syndrome`) | 700 | — |
| 2. Monogenic CTD exclusions | 14 monogenic EDS/CTD concepts + `Q79.61`/`Q79.63` | 658 | 42 |
| 3. Genomic, EHR, QC &amp; kinship | srWGS + EHR + non-flagged QC + `heapq` kinship pruning | 555 | 103 |

- **2026-11-28 — AoU suppression note:** Intermediate pre-kinship srWGS counts are omitted so no `< 20` sample-QC/kinship difference can be back-calculated from `N = 555`. Individual per-concept counts `< 20` are suppressed, and small case ancestry groups are collapsed into `Other / Unknown (combined) = 25` (`EUR = 485`, `AMR = 45`).

</details>

---

## 2. Control Selection, Relatedness & Disease Prevalence

**Current Method:** Controls are constructed programmatically in BigQuery (`scripts/build_cohort_manifest.py`) rather than in the Data Explorer UI, using all eligible, unrelated, QC-passing CDRv9 short-read WGS participants with EHR records and no EDS, monogenic connective-tissue disorder, or HSD diagnoses (`manifest_natural_prevalence.parquet`). Retaining the full eligible control pool yielded **$N_{\text{case}} = 555$** cases and **$N_{\text{control}} = 484{,}549$** controls (**$N_{\text{total}} = 485{,}104$**; ~0.114% natural AoU prevalence, ~1:873 ratio). Sample-level release QC flags (`aux/qc/flagged_samples.tsv`, $1{,}012$ flagged rows) and kinship pruning (`aux/relatedness/samples_relatedness.tsv`, $55{,}907$ pairs) are applied via `v9-genomics-folder` auxiliary tables using $O((V+E)\log V)$ `heapq` pruning that preferentially retains cases over related controls and guarantees no relatives span train/test splits. To guard against confounding from female and European-ancestry skew among diagnosed cases, a secondary sensitivity manifest (`manifest_matched.parquet`) matches controls 1:20 to cases on exact genetic ancestry (`ancestry_pred`) and sex at birth plus nearest standardized Euclidean distance on `PC1`–`PC10` and `age_years` (**$N_{\text{case}} = 555$**, **$N_{\text{control}} = 11{,}100$**, **$N_{\text{total}} = 11{,}655$**). Where projection of positive predictive value (PPV) or F1 to the classical ~1:3,000 prevalence estimate is desired, post-hoc Bayes prior recalibration is applied to calibrated probabilities.

<details>
<summary>Decision Trail &amp; Lab Notes — Natural prevalence, verified CDRv9 auxiliary paths &amp; heapq pruning (2026-11-28)</summary>

- **2026-11-28 — Verified CDRv9 auxiliary GCS paths (`gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/`):**
  - Ancestry &amp; PCs (`535,662` rows): `aux/ancestry/ancestry_preds.tsv` (`research_id`, `ancestry_pred`, `pca_features`)
  - Pairwise relatedness (`55,907` pairs, `kin` range `0.10001`–`0.60917`): `aux/relatedness/samples_relatedness.tsv` (`i.s`, `j.s`, `kin`)
  - Release sample QC flags (`1,012` rows): `aux/qc/flagged_samples.tsv` (`s`, `qc_metrics_filters`)
- **2026-11-28 — Rejected 1:5 random controls:** Initial idea of 700 cases vs. 3,500 random controls (`1:5`) would artificially inflate precision/F1 relative to real-world disease prevalence and let classifiers exploit unadjusted ancestry/sex differences in AoU.
- **2026-11-28 — Prevalence math (why ~0.114% natural prevalence instead of 1:3,000):** Classical 1:3,000 prevalence with $555$ cases would require ~1.67M controls (exceeding total AoU enrollment). Using all eligible unrelated CDRv9 srWGS controls ($484{,}549$; ~1:873) matches natural AoU EHR prevalence without artificial downsampling (replacing an earlier fixed 500:1 pilot sampling cap).
- **2026-11-28 — Rejected building controls in Data Explorer UI:** Data Explorer cannot perform AoU kinship pruning, release QC-flag filtering, `PC1`–`PC16` joins, EHR utilization metrics, or PC/sex/age matching, and exporting ~485k participants via UI snapshots is unnecessary when SQL generates reproducible manifests inside Workbench (`~35s` build runtime after replacing the initial $O(V^2 \log V)$ pruning loop with `heapq` in `9d9b13c`).
- **Open Phase 1 follow-up:** Currently HSD-flagged controls are excluded from clean controls (`--exclude-hsd-from-controls=True`); audit HSD counts separately inside Workbench to decide whether to run a combined `hEDS + HSD` sensitivity cohort.

</details>

---

## 3. Genomic Callsets & Quality Control

**Current Method:** Genomic features are extracted in Hail/Spark from the CDRv9 **ACAF MatrixTable** (`gs://vwb-aou-datasets-controlled/v9/wgs/short_read/snpindel/acaf_threshold/splitMT/hail.mt/`, Stage 1 common variants) and **Exome MatrixTable** joined with `variant_annotation_table_CDRv9` (Stages 2–3 coding/gene matrices), avoiding computationally prohibitive whole-cohort densification of the full short-read WGS VDS. Variant and genotype QC filters retain autosomal `PASS` (`len(filters) == 0`) biallelic SNPs and indels, enforce genotype GQ/DP/AB quality filters, require differential missingness control ($\text{call\_rate} \ge 0.98$ evaluated separately in cases and controls), and filter out sites violating Hardy-Weinberg equilibrium in controls. Sex chromosomes (X and Y) are excluded from primary genomic feature matrices to prevent models from exploiting the marked (>90%) female diagnostic skew via sex-chromosome dosage. Gene-level matrices are exported inside Workbench as `scipy.sparse.csr_matrix` (`.npz`) files alongside feature metadata (`.parquet`).

<details>
<summary>Decision Trail &amp; Lab Notes — Callset choices, sex-chromosome exclusion, and Spark provisioning (2026-11-28)</summary>

- **2026-11-28 — ACAF + Exome MTs over full VDS:** Densifying the raw WGS VDS across ~485k samples is prohibitively expensive in Spark; CDRv9 ACAF (`acaf_threshold/splitMT/hail.mt/`) and Exome MTs cleanly separate common-variant polygenic testing (Stage 1) from coding rare/genic variation (Stages 2–3) and align directly with `variant_annotation_table_CDRv9` (VEP, gnomAD/AoU AF, REVEL, AlphaMissense, CADD).
- **2026-11-28 — Autosomes only initially:** With >90% female cases, including chrX/chrY upfront creates severe sex-proxy leakage. Sex is instead modeled explicitly and controlled via Stage 0 covariates and `manifest_matched.parquet`.
- **2026-11-28 — Stage 1 clumping-first Hail GWAS screening (`--pre-prune-per-fold 15000`, `hl.ld_prune` on `5,000` controls, `max_variants_per_fold = 2000`, `uint8`):** Across $N = 485{,}104$ natural-prevalence samples, running `hl.ld_prune` across all ~20M ACAF variants is unnecessarily expensive, and keeping ~200k LD-pruned variants in VM RAM exceeds 26 GB. Instead, `scripts/extract_acaf_dosages.py` computes training-only Cochran–Armitage trend $|z|$-scores inside Hail (`outer_fold != f`) first, takes the union of the top $\le 15{,}000$ variants per fold, runs `hl.ld_prune` on a deterministic `5,000`-control subset of those candidates, keeps the top $\le 2{,}000$ LD-pruned variants per fold, and streams entries via GCS Parquet into a `uint8` CSR matrix + `acaf_fold_candidates_r2_*.parquet` masks, preserving 100% natural prevalence and zero test-fold leakage while fitting comfortably in VM RAM.
- **2026-11-28 — Split Stage 2/3 Exome extractor & verified `v9_vat_bigquery` schema adaptation:** `scripts/extract_exome_matrices.py` exports a canonical/MANE-deduplicated Parquet snapshot from `wb-silky-artichoke-2408.variant_annotation_table_CDRv9.v9_vat_bigquery` (`QUALIFY ROW_NUMBER()` prioritizing `mane_select_name`, `is_canonical_transcript`, `LoF = 'HC'`, and `revel`; flattening `ARRAY<STRING> consequence`, taking max of `gnomad_{all,max}_af` / `gvs_{all,max}_af`, and computing `splice_ai_max` since AlphaMissense/CADD are absent in CDRv9 VAT), then joins CDRv9 `exome/splitMT/hail.mt/` via Spark `group_rows_by(gene)`. To keep common-coding CSR exports compact without losing rare signals, Stage 2 selects the union of top $\le 2{,}000$ genes per outer fold (`s2_all_coding_dosage_sum` / `s2_nonsyn_dosage_sum`) in Hail and exports `uint8` CSR + `stage2_fold_candidates.parquet` masks (`top_k_genes` $\in [500, 2000]$ in `coarse`), while Stage 3 exports `s3_any_rare > 0` across all ~19k genes as `float32` CSR matrices.
- **2026-11-28 — Pivot from Hail `splitMT` to CDRv9 `pgen/` (`plink2` + `pgenlib`) + compact coding VAT (`vat_coding_parquet`):** Benchmarking CDRv9 `acaf_threshold/splitMT/hail.mt` (161,835 partitions, 139M rows) and `exome/splitMT/hail.mt` (126,050 partitions, 51.4M rows) on a 4-worker (`16`-vCPU) Hail/Dataproc cluster established that even after removing `persist()`, `GQ`, and HWE/call_stats and pre-filtering on precomputed row metadata (`variant_qc`/`info.AF`), decoding GCS `rows/parts/` ran at ~30–70s per 16-partition wave (~84–196 hours per dataset, far exceeding the `$50` overnight budget; `n2-standard-2` driver also required `spark.driver.memory=1200m` to avoid `earlyoom`). Because CDRv9 provides per-chromosome PLINK 2 `pgen/` shards (`acaf_threshold/pgen/` = 1.48 TiB; `exome/pgen/` = 130.71 GiB), we pivoted to chromosome-by-chromosome extraction on an `n2-highmem-16` GCE VM via `scripts/extract_acaf_pgen.py` (PLINK 2 `--glm` vectorized `{1.0, 2.5}` OLS across all 5 outer folds simultaneously + 5,000-control LD pruning + `pgenlib` `uint8` CSR) and `scripts/extract_exome_pgen.py` (BigQuery coding/splice/HC-LoF/SpliceAI VAT snapshot -> parallel 16-worker `pgenlib` accumulation into identical Stage 2 `uint8` and Stage 3 `float32` CSR schemas).

</details>

---

## 4. Feature Representations & Staged Progression

**Current Method:** Predictive modeling follows a sequential ablation ladder evaluated on identical outer cross-validation splits (with genomic Stages 1–3 evaluated standalone, combined with clean no-EHR **Stage 0** confounders to measure true DNA lift without reverse causality, and combined with **Stage 0.5** covariates including EHR utilization):
1. **Stage 0 (Clean Confounder Baseline, No EHR):** Age (`age_years`), sex at birth (`sex_at_birth`), and genetic ancestry principal components (`PC1`–`PC16`). Strictly excludes EHR encounter/condition utilization to avoid reverse causality.
2. **Stage 0.5 (Demographics + PCs + EHR Utilization):** Stage 0 covariates plus EHR encounter count, distinct condition count, and observation span (`n_visits`, `n_conditions`, `ehr_span_years`).
3. **Stage 1 (Raw Variant Dosage Vector):** LD-pruned common biallelic variants from CDRv9 ACAF (`0/1/2` additive or `0/1` dominant encoding), screened strictly inside training folds.
4. **Stage 2 (Gene-Level Feature Matrix):** Per-gene aggregated coding alternate allele dosages or binary carrier indicators across all allele frequencies from CDRv9 Exome + `variant_annotation_table_CDRv9` (fold-screened `uint8` CSR).
5. **Stage 3 (Rare-Variant Burden Matrix):** Per-gene rare-variant collapsing/burden features ($\text{AF} < 0.01, 0.001, 0.0001$) partitioned by predicted loss-of-function (pLoF) and damaging missense pathogenicity tiers (REVEL / SpliceAI).

<details>
<summary>Decision Trail &amp; Lab Notes — Staged ordering rationale &amp; representation grids (2026-11-28)</summary>

- **2026-11-28 — Why Stage 0 -> 1 -> 2 -> 3:** Benchmarking Stage 0 first establishes the exact demographic/ancestry/utilization ceiling. Testing raw common variants (Stage 1) -> unfiltered gene-level rollups (Stage 2) -> rare deleterious gene burdens (Stage 3) directly tests whether signal resides in common polygenic variation, general gene-level load (where common benign alleles may dilute signal), or rare coding burdens (where different patients carry distinct rare variants in the same gene).
- **2026-11-29 — Separating Stage 0 (No EHR) from Stage 0.5 (With EHR):** Because `n_conditions` and `n_visits` can reflect post-symptom diagnostic workup (reverse causality) and dominated the initial covariate baseline (`ROC-AUC ~0.94`, `PR-AUC ~0.048`), we split the baseline into **Stage 0** (`age_years`, `sex_at_birth`, `pc_1`–`pc_16` only; `--stage 0 --feature-mode no_ehr`) vs. **Stage 0.5** (`+ n_visits, n_conditions, ehr_span_years`; the prior Stage 0 runs automatically canonicalized as `stage="0.5"` in `export_paper_results.py`). Genomic Stages 1–3 are accordingly evaluated under both `plus_stage0_no_ehr` (primary DNA lift test $\Delta$ vs. Stage 0) and `plus_stage0.5_with_ehr` ($\Delta$ vs. Stage 0.5), plus `standalone`.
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

- **2026-11-28 — Why ElasticNet/L2 Logistic Regression was added:** In $p \gg n$ genomics ($N_{\text{case}} = 555$), penalized linear models frequently match or outperform tree ensembles and neural networks and provide a clean baseline for polygenic/burden additivity.
- **2026-11-28 — Why test folds are never resampled:** SMOTE or undersampling validation/test folds distorts real-prevalence PR-AUC and calibration. Imbalance (~0.114%) is handled solely inside training folds via loss weighting and large/positive-aware MLP mini-batches (`batch_size` $\in [512, 2048]$).
- **2026-11-28 — Narrowed PyTorch MLP `coarse` grid (4 configs):** Because 1 MLP smoke config took ~9 min on the 4-CPU VM (`N = 485,104`), the `coarse` MLP grid was narrowed to 4 fast configs (`hidden_dims` $\in [(64,), (128, 64)]$, `dropout=0.3`, `weight_decay=1e-3`, `learning_rate=1e-3`, `pos_weight_mode` $\in [\text{"sqrt"}, \text{"balanced"}]$, `batch_size=2048`, `max_epochs=20`); the `full` grid remains available to expand later if MLP proves promising.
- **2026-11-28 — Exact model hyperparameter grids (`coarse` streamlined, `full` preserved):**
  - *Logistic Regression (`coarse` 7 configs):* `l2` (`solver="lbfgs"`, `C` $\in [0.01, 0.1, 1.0]$ balanced + `0.1` unweighted), `l1` (`SGDClassifier(loss="log_loss", penalty="l1")`, `C` $\in [0.01, 0.1]$ balanced), `elasticnet` (`SGDClassifier(loss="log_loss", penalty="elasticnet")`, `C=0.1, l1_ratio=0.5` balanced) — replacing single-threaded `saga`/`liblinear` which took ~93s/fit on `N = 485,104`.
  - *Random Forest (`coarse` 6 configs):* `n_estimators=100`, `max_depth` $\in [6, 12, 20]$, `min_samples_leaf=20`, `max_features="sqrt"`, `class_weight` $\in [\text{None}, \text{"balanced\_subsample"}]$.
  - *XGBoost (`coarse` 8 configs):* `max_depth` $\in [3, 5]$, `learning_rate=0.05`, `min_child_weight=10`, `colsample_bytree=0.5`, `reg_lambda` $\in [1.0, 10.0]$, `scale_pos_weight_mode` $\in [\text{"none"}, \text{"sqrt"}]$, `n_estimators=400` (early stopping 30).
  - *PyTorch MLP (`coarse` 4 configs; `full` expands to 324):* see narrowed `coarse` grid above (`steps_per_epoch` capped at 80 shuffled batches/epoch + `patience=4` for fast CPU turnaround on 485k rows).
- **2026-11-28 — Factorized inner search & 1-split inner validation (`coarse`):** Inside each outer training fold, `--search-mode factorized` sweeps representation configs first and then tunes model hyperparameters on the winning representation (`|rep| + |hp| - 1` inner fits), evaluated on a single stratified inner validation split (`--inner-folds 1`, `N_inner_val ~ 129k` / ~148 cases) while keeping the full 5-fold outer CV untouched—cutting `coarse` runtime from ~10–14 hours to ~15–25 minutes per stage.
- **2026-11-28 — Compute practicality &amp; Stage 0 VM runtime benchmark:** Pre-cache fold-internal GWAS rankings (Stage 1) and pre-aggregate consequence/AF sparse CSR matrices (Stages 2–3) in Hail so Phase 3 grids sweep via array slicing without re-running Hail. On `n1-highmem-4` (4 CPUs, $N = 485{,}104$), the Stage 0 `--grid-preset smoke` run finished in `13m9s` total (~1 min LR, ~1.5 min RF, ~1.5 min XGBoost, ~9 min CPU PyTorch MLP), indicating LR/RF/XGBoost `--grid-preset coarse` runs smoothly on CPU while large MLP sweeps benefit from narrower grids or GPU compute.
- **2026-11-28 — High-dimensional `XGBoost` + `coarse` Stage 1–3 runtime optimization:** During Stage 1 `plus_stage0` training on `n2-highmem-16`, `logistic_regression` (5 folds, ~15 min) and `random_forest` (5 folds, ~16 min) completed cleanly, whereas `stage1_xgboost` fold 0 exceeded `63.5+ min` under `n_estimators=400`, `learning_rate=0.05`, `colsample_bytree=0.5`, `max_bin=256`, `early_stopping=30`, and `24` inner fits/fold (`38` in Stage 3). We therefore added `max_bin=64` (lossless on `{0, 1, 2}` genotypes and discrete gene counts) and `early_stopping=15` in `models.py`, streamlined `xgboost` `coarse` to 4 focused configs (`max_depth` $\in [3, 5]$, `learning_rate=0.1`, `colsample_bytree=0.2`, `reg_lambda=5.0`, `scale_pos_weight_mode` $\in [\text{"none"}, \text{"sqrt"}]$, `n_estimators=150`), and removed redundant `coarse` representation variants across Stages 1–3 (7 Stage 1 configs, 8 Stage 2 configs, and 16 Stage 3 configs capped at `top_k_genes` $\le 2000$), preserving all already-cached Stage 0 and Stage 1 LR/RF runs under `--skip-existing`.
- **2026-11-28 — XGBoost `2.1.4` sparse `QuantileDMatrix` `eval_set` pathology resolved (100x–300x speedup):** Profiling Stage 1 (`258k × 527–2027` sparse CSR) proved `XGBClassifier.fit(..., eval_set=...)` stalled (`>14–49+ min/fit`) because `eval_set` on sparse CSR forces slow per-round `QuantileDMatrix` evaluation, whereas explicit `xgb.DMatrix` + `xgb.train(..., tree_method="hist", eval_metric="aucpr")` fits the identical objective and metric in `2.7s–13.8s/fit`. Replaced `XGBClassifier` with `xgb.DMatrix` + `xgb.train` + picklable `_XGBBoosterWrapper` in `src/hedspace/models.py`.

</details>

---

## 6. Evaluation, Calibration & Sanity Checks

**Current Method:** Outer-fold performance on natural-prevalence test folds is summarized as mean and 95% confidence intervals for **PR-AUC** (primary metric under ~0.2% prevalence), **ROC-AUC**, **$\Delta\text{PR-AUC}$ and $\Delta\text{ROC-AUC}$ over Stage 0**, inner-CV-thresholded **Precision, Recall, and F1**, **Precision@Top-$k$** (top 0.5%, 1%, 5% risk), and **calibration** (Brier score, Expected Calibration Error, reliability curves). Before accepting any positive genetic lift, models must pass three sanity checks: (1) a **label-permutation test** confirming test ROC-AUC collapses to ~0.50 and PR-AUC to ~prevalence, (2) **ancestry-stratified** (e.g., largest ancestry group) and **matched-cohort (`manifest_matched.parquet`)** evaluations confirming performance is not driven by population stratification or sex imbalance, and (3) **interpretability & monogenic-leakage audits** (logistic weights, XGBoost SHAP values, permutation importances) verifying known monogenic CTD genes (`COL5A1`, `COL5A2`, `COL3A1`, `TNXB`, `FBN1`) are not driving predictions via residual miscoding.

<details>
<summary>Decision Trail &amp; Lab Notes — Metric selection &amp; sensitivity visualization (2026-11-28)</summary>

- **2026-11-28 — Why PR-AUC + ΔAUC over Stage 0:** Under ~0.114% natural prevalence, accuracy is ~99.89% trivially and ROC-AUC can look optimistic despite poor PPV, while single-threshold F1 depends on an arbitrary cutoff. Reporting PR-AUC alongside incremental $\Delta$ over Stage 0 directly measures whether genomics adds clinical signal beyond ancestry, sex, age, and EHR utilization.
- **2026-11-28 — Stage 0 real-data smoke baseline (`N = 485,104`, random PR-AUC $\approx 0.00114$):** Covariates alone (`PC1`–`PC10`, sex, age, EHR utilization) already achieved strong separation across 5 outer folds—`logistic_regression` PR-AUC `0.0454 [0.0326, 0.0582]` (ROC-AUC `0.9438`), `random_forest` PR-AUC `0.0200 [0.0171, 0.0229]` (ROC-AUC `0.9237`), `xgboost` PR-AUC `0.0453 [0.0316, 0.0591]` (ROC-AUC `0.9411`), and `mlp` PR-AUC `0.0504 [0.0442, 0.0566]` (ROC-AUC `0.9371`)—confirming the necessity of Stage 0 baselines and matched-cohort sensitivity evaluation.
- **2026-11-28 — Stage 0 real-data `coarse` baseline & label-permutation sanity check (`N = 485,104`, random PR-AUC $\approx 0.00114$):** Across 5 outer folds using factorized search (`--search-mode factorized --inner-folds 1`, `37m17s` total on `n1-highmem-4`), covariates alone achieved `logistic_regression` PR-AUC `0.0475 [0.0356, 0.0595]` (ROC-AUC `0.9435`), `mlp` PR-AUC `0.0469 [0.0386, 0.0553]` (ROC-AUC `0.9399`), `xgboost` PR-AUC `0.0442 [0.0282, 0.0602]` (ROC-AUC `0.9322`), and `random_forest` PR-AUC `0.0426 [0.0342, 0.0510]` (ROC-AUC `0.9173`), with EHR utilization (`n_conditions`), `sex_Male`, `pc_1`, and `age_years` driving predictions. A Stage 0 `logistic_regression` label-permutation sanity check (`1m00s`) collapsed cleanly to PR-AUC `0.0012 [0.0008, 0.0017]` and ROC-AUC `0.4886`. `scripts/export_paper_results.py` was updated to group by `grid_preset` so `smoke` and `coarse` runs remain cleanly separated (`n_outer_folds = 5`).
- **2026-11-28 — Grid sensitivity plots:** `notebooks/02_model_comparison_and_interpretation.ipynb` and `scripts/export_paper_results.py` plot inner/outer PR-AUC across representation parameters (`n_variants`, `ld_r2`, `max_af`, `functional_mask`, `top_k_genes`) and model families from `outputs/grid_search_results.parquet`.

</details>

---

## 7. Data Governance & Reproducibility

**Current Method:** Source code and study documentation are developed locally and version-controlled on GitHub (`https://github.com/HMKing2006/hEDSpace`), then pulled and executed inside the perimeter-restricted Verily Workbench `heds-investigation` workspace. To avoid retraining across VM restarts or deletions, outer/inner splits are frozen once (`cv_splits_v1.parquet`) and every `(stage, feature_mode, representation_params, model_family, model_hparams, outer_fold)` run is saved deterministically under `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/runs/<run_id>/` (with local `outputs/` as VM cache) and skipped automatically on re-runs (`--skip-existing`). Participant-level manifests (`data/`), raw out-of-fold predictions (`oof_predictions.parquet`), unreviewed `outputs/`, credentials, and **serialized model weights** (`model.joblib` / `model.pt`) remain strictly inside Workbench / GCS, and no service-account keys are created or downloaded. Only aggregate, manuscript-ready tables (`results/tables/*.csv`) and binned/CI figures (`results/figures/*.png`/`.svg`) exported via `scripts/export_paper_results.py`—which enforces automated checks for *All of Us* `< 20` cell and back-calculation suppression—are committed to `results/` in Git.

<details>
<summary>Decision Trail &amp; Lab Notes — Artifact caching &amp; safe paper-results export (2026-11-28)</summary>

- **2026-11-28 — GCS bucket persistence &amp; resumable run hashing:** Because stopped Workbench VMs incur `$26.40/month` continuous disk charges and autostop after 1 hour, storing `config.json`, `metrics.json`, `oof_predictions.parquet`, `model.joblib`/`model.pt`, and `feature_importance.parquet` in `gs://heds-patient-data-wb-spotless-pecan-6923/artifacts/runs/<run_id>/` (indexed by `grid_search_registry.parquet`) lets us delete idle VMs safely and recompute thresholds, calibration, or Bayes prior projections without retraining.
- **2026-11-28 — Keeping serialized model weights off GitHub:** Saved models (`model.joblib` / `model.pt`) can encode training-sample memorization or participant-level attributes, so they remain strictly inside Workbench/GCS (`outputs/`) alongside participant OOF predictions.
- **2026-11-28 — `outputs/` vs. `results/` export gate:** `scripts/export_paper_results.py` bridges Workbench `outputs/` to Git-tracked `results/` by emitting only aggregate outer-fold summaries (`~111` cases per test fold), binned calibration curves (`>= 20` per bin), and gene rankings without `< 20` carrier counts, aborting automatically if any participant ID or `< 20` / back-calculable cell is present.

</details>

---

## Chronological Changelog

- **2026-11-28 (Design & Governance):** Initialized `hEDS Investigation` study design (`PLAN.md`), updated `hEDS Positive` in Verily Data Explorer (`700` -> `658` post-monogenic exclusions), established natural-prevalence control strategy, Stage 0–3 progression, nested CV grid-search protocol, Scheme 3 living Methods log (`DECISION_LOG.md`), GCS artifact caching, and the AoU-compliant `results/` paper-export gate.
- **2026-11-28 (Phase 1 & Stage 0 Smoke Execution, `744213e` / `9d9b13c`):** Implemented Phase 1 cohort builder, Stage 0/1 pipeline, and `export_paper_results.py`; verified `10/10` unit+smoke tests inside Workbench `.venv`; resolved CDRv9 auxiliary/ACAF GCS URIs; built natural-prevalence (`N = 555` cases / `484,549` controls) and 1:20 matched (`11,100` controls) manifests + frozen `cv_splits_v1.parquet`; and completed the 4-model Stage 0 real-data smoke baseline (`PR-AUC` `0.0200`–`0.0504`, `ROC-AUC` `0.9237`–`0.9438`) persisted to GCS.
- **2026-11-28 (Stage 0 `coarse` + Permutation Check & Stage 1–3 Extractor Optimization):** Completed Stage 0 `coarse` grid search (`PR-AUC` `0.0426`–`0.0475`, `ROC-AUC` `0.9173`–`0.9435`) and label-permutation check (`PR-AUC 0.0012`, `ROC-AUC 0.4886`); exported canonical VAT Parquet from `v9_vat_bigquery`; separated `grid_preset` in `export_paper_results.py`; and upgraded `extract_acaf_dosages.py` (clumping-first Hail screening) and `extract_exome_matrices.py` (split Stage 2 fold-masked `uint8` / Stage 3 `s3_any_rare > 0` `float32`).
- **2026-11-28 (Hail Diagnostic & Pivot to PLINK2 `pgen/` Architecture):** Benchmarked CDRv9 Hail `splitMT` throughput (`~84–196h` extrapolated at 16 vCPUs) vs. CDRv9 `pgen/` (`1.48 TiB` ACAF, `130.71 GiB` Exome), implemented `src/hedspace/pgen_io.py`, `scripts/extract_acaf_pgen.py`, and `scripts/extract_exome_pgen.py` for fast per-chromosome `plink2` + `pgenlib` extraction on `n2-highmem-16`, and deleted the temporary Dataproc cluster.

---

## Update Convention

- **When a decision changes:** Update the relevant section's **Current Method** paragraph in place so it always reflects the active protocol, then append a dated (`YYYY-MM-DD`) bullet inside that section's `<details>` **Decision Trail & Lab Notes** block explaining what changed and why.
- **When running new experiments:** Add a dated observation bullet to the relevant section's `<details>` block and append a 1-line summary to the **Chronological Changelog**.
- **Before committing:** Verify zero participant IDs, zero `< 20` counts, and zero back-calculable complementary counts appear anywhere in the diff.
