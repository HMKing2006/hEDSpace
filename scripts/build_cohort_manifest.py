"""Phase 1: Metadata check, concept audit, and prevalence-aware cohort manifest builder."""

from __future__ import annotations

import argparse
import heapq
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.compliance import check_dataframe_aou_compliance, collapse_small_counts
from hedspace.constants import (
    AOU_MIN_CELL_SIZE,
    CUTIS_LAXA_PARENT_CONCEPT_ID,
    DEFAULT_CDR_DATASET,
    DEFAULT_GCP_PROJECT,
    GENERIC_EDS_CONCEPT_IDS,
    HEDS_STANDARD_CONCEPT_IDS,
    HSD_NAME_REGEX,
    HSD_STANDARD_CONCEPT_IDS,
    MONOGENIC_CTD_EXCLUSION_CONCEPTS,
    MONOGENIC_EDS_ICD10_PREFIXES,
    OPTION1_CONTROL_EXCLUSION_RULES,
    OPTION2_COMORBIDITY_DOMAINS,
)
from hedspace.splits import create_or_load_splits


def dataset_id_type(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9-]*\.[A-Za-z0-9_]+", value):
        raise argparse.ArgumentTypeError("Expected BigQuery dataset in project.dataset format.")
    return value


def check_environment_metadata(project: str, dataset: str) -> dict[str, str]:
    """Verify BigQuery CDR table availability without querying participant rows."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    ds = client.get_dataset(dataset)
    tables = {t.table_id for t in client.list_tables(ds)}
    required = (
        "person",
        "condition_occurrence",
        "concept",
        "concept_ancestor",
        "visit_occurrence",
        "observation",
        "observation_period",
    )
    status = {name: ("available" if name in tables else "missing") for name in required}
    for name, state in status.items():
        print(f"{name}: {state}")
    print("Metadata access verified. No participant records queried.")
    return status


def build_concept_audit_sql(cdr: str) -> str:
    """Build vocabulary-only BigQuery SQL for hEDS, monogenic CTD, and HSD concepts."""
    all_ids = sorted(
        set(HEDS_STANDARD_CONCEPT_IDS)
        | set(GENERIC_EDS_CONCEPT_IDS)
        | set(MONOGENIC_CTD_EXCLUSION_CONCEPTS.keys())
        | set(HSD_STANDARD_CONCEPT_IDS)
    )
    ids_csv = ", ".join(str(i) for i in all_ids)
    return f"""
SELECT concept_id, concept_name, vocabulary_id, concept_code,
       standard_concept, invalid_reason
FROM `{cdr}.concept`
WHERE concept_id IN ({ids_csv})
   OR (vocabulary_id = 'ICD10CM' AND concept_code LIKE 'Q79.6%')
   OR REGEXP_CONTAINS(LOWER(concept_name), r'ehlers|hypermobil|cutis laxa|marfan|loeys-dietz|stickler')
ORDER BY vocabulary_id, concept_code, concept_id
""".strip()


def build_cohort_sql(
    cdr: str,
    exclude_acquired_cutis_laxa: bool = True,
    include_kyphoscoliotic_icd10: bool = True,
) -> str:
    """Build BigQuery SQL extracting EHR-eligible participants, phenotype flags, and covariates."""
    heds_csv = ", ".join(str(i) for i in HEDS_STANDARD_CONCEPT_IDS)
    generic_csv = ", ".join(str(i) for i in GENERIC_EDS_CONCEPT_IDS)
    hsd_csv = ", ".join(str(i) for i in HSD_STANDARD_CONCEPT_IDS)

    non_cutis_monogenic = sorted(
        cid for cid in MONOGENIC_CTD_EXCLUSION_CONCEPTS if cid != CUTIS_LAXA_PARENT_CONCEPT_ID
    )
    non_cutis_csv = ", ".join(str(i) for i in non_cutis_monogenic)

    cutis_filter = (
        "AND NOT REGEXP_CONTAINS(LOWER(c.concept_name), r'acquired|senilis|senile|eyelid|blepharochalasis|dermatochalasis')"
        if exclude_acquired_cutis_laxa
        else ""
    )

    icd10_likes = " OR ".join(
        f"c.concept_code LIKE '{prefix}%'" for prefix in MONOGENIC_EDS_ICD10_PREFIXES
    )
    source_monogenic_cte = (
        f"""
    UNION DISTINCT
    SELECT DISTINCT co.person_id
    FROM `{cdr}.condition_occurrence` co
    JOIN `{cdr}.concept` c ON co.condition_source_concept_id = c.concept_id
    WHERE c.vocabulary_id = 'ICD10CM' AND ({icd10_likes})
        """
        if include_kyphoscoliotic_icd10
        else ""
    )

    all_ctrl_rules: dict[str, dict[str, Any]] = {
        **OPTION1_CONTROL_EXCLUSION_RULES,
        **OPTION2_COMORBIDITY_DOMAINS,
    }
    std_rule_unions = "\n    UNION ALL\n    ".join(
        f"SELECT concept_id, '{rname}' AS rule_name FROM `{cdr}.concept` "
        f"WHERE standard_concept = 'S' AND domain_id = 'Condition' "
        f"AND REGEXP_CONTAINS(LOWER(concept_name), r'{spec['name_regex']}')"
        for rname, spec in all_ctrl_rules.items()
    )
    src_rule_unions = "\n    UNION ALL\n    ".join(
        f"SELECT concept_id, '{rname}' AS rule_name FROM `{cdr}.concept` "
        f"WHERE vocabulary_id = 'ICD10CM' AND ("
        + " OR ".join(f"concept_code LIKE '{pfx}%'" for pfx in spec["icd10_prefixes"])
        + ")"
        for rname, spec in all_ctrl_rules.items()
    )
    rule_max_exprs = ",\n        ".join(
        f"MAX(CASE WHEN rule_name = '{rname}' THEN 1 ELSE 0 END) AS has_{rname}"
        for rname in all_ctrl_rules
    )
    rule_select_exprs = ",\n    ".join(
        f"COALESCE(crf.has_{rname}, 0) AS has_{rname}"
        for rname in all_ctrl_rules
    )
    opt2_sum_expr = " + ".join(
        f"COALESCE(crf.has_{rname}, 0)" for rname in OPTION2_COMORBIDITY_DOMAINS
    )

    return f"""
WITH heds_concepts AS (
    SELECT DISTINCT descendant_concept_id AS concept_id
    FROM `{cdr}.concept_ancestor`
    WHERE ancestor_concept_id IN ({heds_csv})
),
monogenic_concepts AS (
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM `{cdr}.concept_ancestor` ca
    WHERE ca.ancestor_concept_id IN ({non_cutis_csv})
    UNION DISTINCT
    SELECT DISTINCT ca.descendant_concept_id AS concept_id
    FROM `{cdr}.concept_ancestor` ca
    JOIN `{cdr}.concept` c ON ca.descendant_concept_id = c.concept_id
    WHERE ca.ancestor_concept_id = {CUTIS_LAXA_PARENT_CONCEPT_ID}
      {cutis_filter}
),
generic_eds_concepts AS (
    SELECT DISTINCT concept_id
    FROM `{cdr}.concept`
    WHERE concept_id IN ({generic_csv})
       OR (vocabulary_id = 'ICD10CM' AND concept_code IN ('Q79.60', 'Q79.69'))
),
hsd_concepts AS (
    SELECT DISTINCT concept_id
    FROM `{cdr}.concept`
    WHERE concept_id IN ({hsd_csv})
       OR REGEXP_CONTAINS(LOWER(concept_name), r'{HSD_NAME_REGEX}')
),
ctrl_rule_std_concepts AS (
    {std_rule_unions}
),
ctrl_rule_src_concepts AS (
    {src_rule_unions}
),
ctrl_rule_hits AS (
    SELECT DISTINCT co.person_id, sc.rule_name
    FROM `{cdr}.condition_occurrence` co
    JOIN ctrl_rule_std_concepts sc ON co.condition_concept_id = sc.concept_id
    UNION DISTINCT
    SELECT DISTINCT co.person_id, rc.rule_name
    FROM `{cdr}.condition_occurrence` co
    JOIN ctrl_rule_src_concepts rc ON co.condition_source_concept_id = rc.concept_id
),
ctrl_rule_flags AS (
    SELECT
        person_id,
        {rule_max_exprs}
    FROM ctrl_rule_hits
    GROUP BY person_id
),
monogenic_persons AS (
    SELECT DISTINCT co.person_id
    FROM `{cdr}.condition_occurrence` co
    JOIN monogenic_concepts mc ON co.condition_concept_id = mc.concept_id
    {source_monogenic_cte}
),
cond_flags AS (
    SELECT
        co.person_id,
        MAX(CASE WHEN hc.concept_id IS NOT NULL THEN 1 ELSE 0 END) AS has_heds,
        MAX(CASE WHEN gc.concept_id IS NOT NULL THEN 1 ELSE 0 END) AS has_generic_eds,
        MAX(CASE WHEN hsdc.concept_id IS NOT NULL THEN 1 ELSE 0 END) AS has_hsd,
        COUNT(DISTINCT co.condition_concept_id) AS n_conditions
    FROM `{cdr}.condition_occurrence` co
    LEFT JOIN heds_concepts hc ON co.condition_concept_id = hc.concept_id
    LEFT JOIN generic_eds_concepts gc ON co.condition_concept_id = gc.concept_id
    LEFT JOIN hsd_concepts hsdc ON co.condition_concept_id = hsdc.concept_id
    GROUP BY co.person_id
),
visit_stats AS (
    SELECT
        person_id,
        COUNT(DISTINCT visit_occurrence_id) AS n_visits
    FROM `{cdr}.visit_occurrence`
    GROUP BY person_id
),
obs_span AS (
    SELECT
        person_id,
        DATE_DIFF(MAX(observation_period_end_date), MIN(observation_period_start_date), DAY) / 365.25 AS ehr_span_years
    FROM `{cdr}.observation_period`
    GROUP BY person_id
)
SELECT
    CAST(p.person_id AS STRING) AS person_id,
    DATE_DIFF(CURRENT_DATE(), DATE(p.year_of_birth, COALESCE(p.month_of_birth, 7), COALESCE(p.day_of_birth, 1)), YEAR) AS age_years,
    COALESCE(sex_c.concept_name, 'Unknown') AS sex_at_birth,
    COALESCE(cf.has_heds, 0) AS has_heds,
    CASE WHEN mp.person_id IS NOT NULL THEN 1 ELSE 0 END AS has_monogenic_ctd,
    COALESCE(cf.has_generic_eds, 0) AS has_generic_eds,
    COALESCE(cf.has_hsd, 0) AS has_hsd,
    {rule_select_exprs},
    ({opt2_sum_expr}) AS opt2_domain_count,
    COALESCE(vs.n_visits, 0) AS n_visits,
    COALESCE(cf.n_conditions, 0) AS n_conditions,
    COALESCE(os.ehr_span_years, 0.0) AS ehr_span_years
FROM `{cdr}.person` p
LEFT JOIN `{cdr}.concept` sex_c ON p.sex_at_birth_concept_id = sex_c.concept_id
LEFT JOIN cond_flags cf ON p.person_id = cf.person_id
LEFT JOIN ctrl_rule_flags crf ON p.person_id = crf.person_id
LEFT JOIN monogenic_persons mp ON p.person_id = mp.person_id
LEFT JOIN visit_stats vs ON p.person_id = vs.person_id
LEFT JOIN obs_span os ON p.person_id = os.person_id
WHERE COALESCE(vs.n_visits, 0) > 0 OR COALESCE(cf.n_conditions, 0) > 0
""".strip()


def apply_control_exclusions(
    df: Any,
    *,
    exclude_hsd: bool = True,
    exclude_opt1_mimics: bool = True,
    exclude_opt1_mvp: bool = True,
    opt2_min_domains: int = 3,
) -> tuple[Any, Any]:
    """Return boolean masks ``(is_case, is_ctrl)`` applying Option 1 + Option 2 strictly to controls."""
    is_case = (df["has_heds"] == 1) & (df["has_monogenic_ctd"] == 0)
    is_ctrl = (
        (df["has_heds"] == 0)
        & (df["has_monogenic_ctd"] == 0)
        & (df["has_generic_eds"] == 0)
    )
    if exclude_hsd:
        is_ctrl = is_ctrl & (df["has_hsd"] == 0)
    if exclude_opt1_mimics:
        for col in ("has_opt1_unspec_ctd", "has_opt1_joint_instability"):
            if col in df.columns:
                is_ctrl = is_ctrl & (df[col] == 0)
    if exclude_opt1_mvp and "has_opt1_mvp" in df.columns:
        is_ctrl = is_ctrl & (df["has_opt1_mvp"] == 0)
    if opt2_min_domains > 0:
        if "opt2_domain_count" in df.columns:
            dom_cnt = df["opt2_domain_count"]
        else:
            dom_cols = [f"has_{k}" for k in OPTION2_COMORBIDITY_DOMAINS if f"has_{k}" in df.columns]
            dom_cnt = sum((df[c] > 0).astype(int) for c in dom_cols) if dom_cols else 0
        is_ctrl = is_ctrl & (dom_cnt < int(opt2_min_domains))
    return is_case, is_ctrl


def summarize_control_exclusion_audit(
    df: Any,
    *,
    exclude_hsd: bool = True,
    min_cell_size: int = AOU_MIN_CELL_SIZE,
) -> list[dict[str, Any]]:
    """Compute AoU-compliant aggregate counts of baseline controls removed by Option 1 + 2 rules."""
    _, base_ctrl_mask = apply_control_exclusions(
        df,
        exclude_hsd=exclude_hsd,
        exclude_opt1_mimics=False,
        exclude_opt1_mvp=False,
        opt2_min_domains=0,
    )
    ctrl_df = df[base_ctrl_mask]
    n_base = int(len(ctrl_df))

    def _safe_count(n: int) -> int | str:
        return n if n >= min_cell_size else f"<{min_cell_size}"

    def _row(rule: str, mask: Any) -> dict[str, Any]:
        n_rem = int(np.asarray(mask, dtype=bool).sum())
        n_keep = n_base - n_rem
        pct = round(100.0 * n_rem / n_base, 3) if n_base > 0 and n_rem >= min_cell_size else None
        return {
            "rule": rule,
            "n_removed": _safe_count(n_rem),
            "pct_removed": pct if pct is not None else f"<{min_cell_size}",
            "n_remaining": _safe_count(n_keep),
        }

    opt1_unspec = ctrl_df["has_opt1_unspec_ctd"] == 1
    opt1_instab = ctrl_df["has_opt1_joint_instability"] == 1
    opt1_mvp = ctrl_df["has_opt1_mvp"] == 1
    opt1_no_mvp = opt1_unspec | opt1_instab
    opt1_with_mvp = opt1_no_mvp | opt1_mvp

    dom_cnt = ctrl_df["opt2_domain_count"]
    opt2_ge2 = dom_cnt >= 2
    opt2_ge3 = dom_cnt >= 3
    opt2_eq4 = dom_cnt >= 4

    rows = [
        {"rule": "baseline_controls", "n_removed": 0, "pct_removed": 0.0, "n_remaining": _safe_count(n_base)},
        _row("opt1_unspec_ctd (M35.8/9, Q79.8/9)", opt1_unspec),
        _row("opt1_joint_instability (M24.4, M25.3)", opt1_instab),
        _row("opt1_mvp (I34.1)", opt1_mvp),
        _row("opt1_any_without_mvp", opt1_no_mvp),
        _row("opt1_any_with_mvp", opt1_with_mvp),
        _row("opt2_domain_msk_pain", ctrl_df["has_opt2_msk_pain"] == 1),
        _row("opt2_domain_autonomic", ctrl_df["has_opt2_autonomic"] == 1),
        _row("opt2_domain_mast_allergic", ctrl_df["has_opt2_mast_allergic"] == 1),
        _row("opt2_domain_gi_pelvic", ctrl_df["has_opt2_gi_pelvic"] == 1),
        _row("opt2_cluster_ge_2_domains", opt2_ge2),
        _row("opt2_cluster_ge_3_domains", opt2_ge3),
        _row("opt2_cluster_4_domains", opt2_eq4),
        _row("combined_opt1_no_mvp_plus_opt2_ge3", opt1_no_mvp | opt2_ge3),
        _row("combined_opt1_with_mvp_plus_opt2_ge3", opt1_with_mvp | opt2_ge3),
        _row("combined_opt1_no_mvp_plus_opt2_ge2", opt1_no_mvp | opt2_ge2),
        _row("combined_opt1_with_mvp_plus_opt2_ge2", opt1_with_mvp | opt2_ge2),
    ]
    return rows


def prune_related_samples(
    sample_ids: list[str],
    is_case: dict[str, bool],
    related_pairs: list[tuple[str, str]],
) -> set[str]:
    """Prune related individuals in O((V + E) log V), preferring to retain cases over controls."""
    eligible = set(sample_ids)
    adj: dict[str, set[str]] = {}
    for a, b in related_pairs:
        if a in eligible and b in eligible and a != b:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

    removed: set[str] = set()
    # First resolve all case-control pairs by dropping the control
    for u, nbrs in adj.items():
        if u in removed or not is_case.get(u, False):
            continue
        for v in nbrs:
            if v not in removed and not is_case.get(v, False):
                removed.add(v)

    # Next greedily drop highest-degree remaining individuals via lazy-deletion min-heap
    deg: dict[str, int] = {}
    heap: list[tuple[int, int, str]] = []
    for u, nbrs in adj.items():
        if u in removed:
            continue
        d = sum(1 for v in nbrs if v not in removed)
        if d > 0:
            deg[u] = d
            # Remove controls (0) before cases (1), then highest degree (-d)
            heapq.heappush(heap, (0 if not is_case.get(u, False) else 1, -d, u))

    while heap:
        _prio, neg_d, u = heapq.heappop(heap)
        if u in removed or deg.get(u, 0) != -neg_d or -neg_d <= 0:
            continue
        removed.add(u)
        deg[u] = 0
        for v in adj[u]:
            if v not in removed and deg.get(v, 0) > 0:
                deg[v] -= 1
                if deg[v] > 0:
                    heapq.heappush(heap, (0 if not is_case.get(v, False) else 1, -deg[v], v))

    return eligible - removed


def build_matched_cohort(
    manifest_df: Any,
    max_controls_per_case: int = 20,
    seed: int = 20261128,
) -> Any:
    """Match cases to controls on exact ancestry + sex and nearest PC1-10 + age distance."""
    import pandas as pd

    cases = manifest_df[manifest_df["label"] == 1].copy()
    controls = manifest_df[manifest_df["label"] == 0].copy()

    match_cols = ["age_years"] + [f"pc_{i}" for i in range(1, 11) if f"pc_{i}" in manifest_df.columns]
    means = manifest_df[match_cols].mean()
    stds = manifest_df[match_cols].std().replace(0.0, 1.0).fillna(1.0)

    selected_ctrl_indices: list[Any] = []
    used_ctrl_indices: set[Any] = set()

    rng = np.random.default_rng(seed)
    case_groups = cases.groupby(["ancestry_pred", "sex_at_birth"], dropna=False)
    for (anc, sex), grp_cases in case_groups:
        pool = controls[
            (controls["ancestry_pred"] == anc)
            & (controls["sex_at_birth"] == sex)
            & (~controls.index.isin(used_ctrl_indices))
        ]
        if pool.empty:
            continue

        c_mat = ((grp_cases[match_cols].fillna(means) - means) / stds).to_numpy(dtype=np.float64)
        p_mat = ((pool[match_cols].fillna(means) - means) / stds).to_numpy(dtype=np.float64)
        pool_idx = pool.index.to_numpy()

        # Randomize case order so early cases don't systematically bias nearest matches
        order = rng.permutation(len(grp_cases))
        taken_local: set[int] = set()
        for ci in order:
            dists = np.linalg.norm(p_mat - c_mat[ci], axis=1)
            nearest = np.argsort(dists, kind="mergesort")
            added = 0
            for pi in nearest:
                if pi in taken_local:
                    continue
                taken_local.add(int(pi))
                idx_val = pool_idx[pi]
                used_ctrl_indices.add(idx_val)
                selected_ctrl_indices.append(idx_val)
                added += 1
                if added >= max_controls_per_case:
                    break

    matched = pd.concat([cases, controls.loc[selected_ctrl_indices]], ignore_index=True)
    return matched


def _read_tabular_fast(path: str, dtype: Any = None) -> Any:
    import pandas as pd

    if path.lower().endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        return pd.read_csv(path, sep="\t", dtype=dtype)
    return pd.read_csv(path, sep=None, engine="python", dtype=dtype)


def _load_ancestry_table(path: str) -> Any:
    df = _read_tabular_fast(path)
    id_col = "research_id" if "research_id" in df.columns else ("person_id" if "person_id" in df.columns else "sample_id")
    df = df.rename(columns={id_col: "person_id"})
    df["person_id"] = df["person_id"].astype(str)

    # Normalize PC column names to pc_1..pc_16 whether stored as PCA_1.. or pca_features list
    if "pca_features" in df.columns and "pc_1" not in df.columns:
        import ast

        pcs = df["pca_features"].map(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        pc_mat = np.vstack(pcs.to_numpy())
        for i in range(min(16, pc_mat.shape[1])):
            df[f"pc_{i + 1}"] = pc_mat[:, i]
    else:
        for i in range(1, 17):
            for cand in (f"pc_{i}", f"PC{i}", f"PCA_{i}", f"pc{i}"):
                if cand in df.columns and f"pc_{i}" not in df.columns:
                    df[f"pc_{i}"] = df[cand]

    if "ancestry_pred" not in df.columns:
        for cand in ("ancestry_pred_other", "ancestry"):
            if cand in df.columns:
                df["ancestry_pred"] = df[cand]
                break
    return df


def _load_id_set(path: str) -> set[str]:
    df = _read_tabular_fast(path, dtype=str)
    for col in ("research_id", "person_id", "sample_id", "s"):
        if col in df.columns:
            return set(df[col].dropna().astype(str))
    return set(df.iloc[:, 0].dropna().astype(str))


def _load_related_pairs(path: str) -> list[tuple[str, str]]:
    df = _read_tabular_fast(path, dtype=str)
    cols = list(df.columns)
    c1 = next((c for c in ("i.s", "i", "id1", "research_id_1", "sample_1") if c in cols), cols[0])
    c2 = next((c for c in ("j.s", "j", "id2", "research_id_2", "sample_2") if c in cols), cols[1])
    return list(zip(df[c1].astype(str), df[c2].astype(str)))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--dataset", type=dataset_id_type, default=os.getenv("WORKSPACE_CDR", DEFAULT_CDR_DATASET))
    parser.add_argument("--check-env", action="store_true", help="Metadata-only BigQuery table check.")
    parser.add_argument("--audit-concepts", action="store_true", help="Vocabulary-only concept check.")
    parser.add_argument(
        "--audit-control-exclusions",
        action="store_true",
        help="Print AoU-compliant aggregate counts of baseline controls removed by Option 1 + 2 rules.",
    )
    parser.add_argument("--ancestry-tsv", help="Path/GCS URI to CDRv9 ancestry_preds.tsv")
    parser.add_argument("--wgs-samples-tsv", help="Path/GCS URI to srWGS sample list TSV")
    parser.add_argument("--flagged-samples-tsv", help="Path/GCS URI to QC-flagged sample list TSV")
    parser.add_argument("--relatedness-tsv", help="Path/GCS URI to pairwise kinship TSV")
    parser.add_argument("--out-dir", default="data", help="Cloud-only output directory for manifests")
    parser.add_argument("--exclude-hsd-from-controls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--exclude-opt1-mimics",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude controls with unspecified CTDs or recurrent joint dislocation/instability (Option 1).",
    )
    parser.add_argument(
        "--exclude-opt1-mvp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude controls with mitral valve prolapse I34.1 (Option 1 structural flag).",
    )
    parser.add_argument(
        "--opt2-min-domains",
        type=int,
        default=3,
        help="Exclude controls matching >= this many Option 2 hEDS comorbidity domains (0 disables).",
    )
    parser.add_argument(
        "--reuse-splits",
        help="Optional path to an existing cv_splits parquet to subset/preserve fold assignments.",
    )
    parser.add_argument("--max-matched-ratio", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.check_env:
        check_environment_metadata(args.project, args.dataset)
        return

    from google.cloud import bigquery

    client = bigquery.Client(project=args.project)
    if args.audit_concepts:
        df = client.query(
            build_concept_audit_sql(args.dataset),
            job_config=bigquery.QueryJobConfig(maximum_bytes_billed=2_000_000_000),
        ).to_dataframe()
        print(df.to_string(index=False))
        return

    if not args.ancestry_tsv and not args.audit_control_exclusions:
        raise SystemExit("--ancestry-tsv is required when building manifests.")

    print("Querying BigQuery EHR cohort...", flush=True)
    ehr_df = client.query(build_cohort_sql(args.dataset)).to_dataframe()
    ehr_df["person_id"] = ehr_df["person_id"].astype(str)

    if args.ancestry_tsv:
        print("Loading ancestry/PC table...", flush=True)
        anc_df = _load_ancestry_table(args.ancestry_tsv)
        merged = ehr_df.merge(anc_df, on="person_id", how="inner")
    else:
        merged = ehr_df

    if args.wgs_samples_tsv:
        wgs_ids = _load_id_set(args.wgs_samples_tsv)
        merged = merged[merged["person_id"].isin(wgs_ids)].copy()

    if args.flagged_samples_tsv:
        flagged = _load_id_set(args.flagged_samples_tsv)
        merged = merged[~merged["person_id"].isin(flagged)].copy()

    if args.audit_control_exclusions:
        audit_df = merged.copy()
        if args.relatedness_tsv:
            print("Applying baseline kinship pruning before control-exclusion audit...", flush=True)
            base_case, base_ctrl = apply_control_exclusions(
                audit_df,
                exclude_hsd=args.exclude_hsd_from_controls,
                exclude_opt1_mimics=False,
                exclude_opt1_mvp=False,
                opt2_min_domains=0,
            )
            audit_df = audit_df[base_case | base_ctrl].copy()
            audit_df["label"] = np.where(base_case.loc[audit_df.index], 1, 0)
            pairs = _load_related_pairs(args.relatedness_tsv)
            case_map = dict(zip(audit_df["person_id"], audit_df["label"] == 1))
            kept = prune_related_samples(audit_df["person_id"].tolist(), case_map, pairs)
            audit_df = audit_df[audit_df["person_id"].isin(kept)].copy()

        import pandas as pd

        audit_rows = summarize_control_exclusion_audit(
            audit_df, exclude_hsd=args.exclude_hsd_from_controls
        )
        print("\n=== Option 1 + Option 2 Control Exclusion Audit (AoU-compliant >= 20) ===")
        print(pd.DataFrame(audit_rows).to_string(index=False))
        return

    # Define strict hEDS cases vs. eligible controls (Option 1 + Option 2 applied strictly to controls)
    is_case_series, is_ctrl_series = apply_control_exclusions(
        merged,
        exclude_hsd=args.exclude_hsd_from_controls,
        exclude_opt1_mimics=args.exclude_opt1_mimics,
        exclude_opt1_mvp=args.exclude_opt1_mvp,
        opt2_min_domains=args.opt2_min_domains,
    )

    eligible = merged[is_case_series | is_ctrl_series].copy()
    eligible["label"] = np.where((eligible["has_heds"] == 1) & (eligible["has_monogenic_ctd"] == 0), 1, 0)

    prev_splits = None
    if args.reuse_splits:
        import pandas as pd

        prev_splits = pd.read_parquet(args.reuse_splits)
        prev_splits["person_id"] = prev_splits["person_id"].astype(str)
        allowed_ids = set(prev_splits["person_id"])
        before_n = len(eligible)
        eligible = eligible[eligible["person_id"].isin(allowed_ids)].copy()
        print(
            f"--reuse-splits restricted eligible cohort to {len(eligible)}/{before_n} "
            f"baseline-pruned participants (preserving exact outer folds & cached matrix alignment).",
            flush=True,
        )
    elif args.relatedness_tsv:
        print("Pruning related individuals...", flush=True)
        pairs = _load_related_pairs(args.relatedness_tsv)
        case_map = dict(zip(eligible["person_id"], eligible["label"] == 1))
        kept = prune_related_samples(eligible["person_id"].tolist(), case_map, pairs)
        eligible = eligible[eligible["person_id"].isin(kept)].copy()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nat_path = out_dir / "manifest_natural_prevalence.parquet"
    eligible.to_parquet(nat_path, index=False)

    print("Building matched sensitivity cohort and CV splits...", flush=True)
    matched = build_matched_cohort(eligible, max_controls_per_case=args.max_matched_ratio, seed=args.seed)
    matched_path = out_dir / "manifest_matched.parquet"
    matched.to_parquet(matched_path, index=False)

    splits_path = out_dir / "cv_splits_v1.parquet"
    if prev_splits is not None:
        subset_splits = prev_splits[prev_splits["person_id"].isin(set(eligible["person_id"]))].copy()
        if len(subset_splits) != len(eligible):
            raise ValueError(
                f"--reuse-splits covered {len(subset_splits)}/{len(eligible)} eligible participants."
            )
        subset_splits.to_parquet(splits_path, index=False)
    else:
        create_or_load_splits(eligible, splits_path, n_outer=5, n_inner=3, seed=args.seed)

    # Print strictly AoU-compliant aggregate summary
    n_cases = int((eligible["label"] == 1).sum())
    n_ctrls = int((eligible["label"] == 0).sum())
    summary_rows = [
        {"cohort": "natural_prevalence", "n_cases": n_cases, "n_controls": n_ctrls, "n_total": len(eligible)},
        {
            "cohort": "matched_sensitivity",
            "n_cases": int((matched["label"] == 1).sum()),
            "n_controls": int((matched["label"] == 0).sum()),
            "n_total": len(matched),
        },
    ]
    check_dataframe_aou_compliance(summary_rows, count_cols=["n_cases", "n_controls", "n_total"])
    print("Cohort build complete (AoU-compliant aggregate counts):")
    for row in summary_rows:
        print(row)

    case_anc_counts = eligible[eligible["label"] == 1]["ancestry_pred"].fillna("Unknown").value_counts().to_dict()
    print("Case ancestry distribution (collapsed <20):", collapse_small_counts(case_anc_counts))


if __name__ == "__main__":
    main()
