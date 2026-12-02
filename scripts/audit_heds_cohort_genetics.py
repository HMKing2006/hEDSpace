"""Audit documented hEDS cases for co-occurring genetic diagnoses, CTD gene-panel SNVs, and CDRv9 SV assets.

All printed counts enforce All of Us >= 20 cell suppression (cells < 20 masked as '<20').
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse, stats

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.constants import AOU_MIN_CELL_SIZE, DEFAULT_CDR_DATASET, DEFAULT_GCP_PROJECT
from hedspace.screening import load_stage3_rare_burdens

# Curated Mendelian connective-tissue, EDS, myopathy, and candidate panels for SNV carrier audit
GENETIC_PANELS: dict[str, tuple[str, ...]] = {
    "dominant_eds_aortopathy": (
        "COL5A1", "COL5A2", "COL3A1", "COL1A1", "COL1A2",
        "FBN1", "FBN2", "TGFBR1", "TGFBR2", "SMAD2", "SMAD3",
        "TGFB2", "TGFB3", "ACTA2", "MYH11", "LOX", "FLNA",
    ),
    "recessive_eds_gag_processing": (
        "TNXB", "PLOD1", "FKBP14", "AEBP1", "SLC39A13",
        "B4GALT7", "B3GALT6", "CHST14", "DSE", "ADAMTS2",
        "ZNF469", "PRDM5", "C1R", "C1S", "COL12A1",
    ),
    "skeletal_myopathy_ctd_mimics": (
        "COL2A1", "COL11A1", "COL11A2", "COL6A1", "COL6A2", "COL6A3",
        "RYR1", "FBLN5", "EFEMP2", "ELN", "ABCC6", "SLC2A10", "NOTCH1",
    ),
    "kallikrein_mast_candidates": (
        "KLK1", "KLK2", "KLK3", "KLK4", "KLK5", "KLK6", "KLK7", "KLK8",
        "KLK9", "KLK10", "KLK11", "KLK12", "KLK13", "KLK14", "KLK15",
        "KIT", "TPSAB1", "TPSB2", "MIA3", "LZTS1",
    ),
}

# Broad ICD-10 chapters for co-occurring genetic/congenital/autoimmune/neuromuscular diagnoses
EHR_GENETIC_CHAPTERS: dict[str, tuple[str, ...]] = {
    "congenital_malformations_Q": ("Q",),
    "chromosomal_abnormalities_Q90_Q99": ("Q90", "Q91", "Q92", "Q93", "Q95", "Q96", "Q97", "Q98", "Q99"),
    "metabolic_genetic_E70_E88": (
        "E70", "E71", "E72", "E73", "E74", "E75", "E76", "E77", "E78",
        "E79", "E80", "E83", "E84", "E85", "E88",
    ),
    "immune_mast_D80_D89": ("D80", "D81", "D82", "D83", "D84", "D86", "D89"),
    "hereditary_neuro_myopathy_G10_G71": ("G10", "G11", "G12", "G60", "G71", "G72"),
    "systemic_autoimmune_ctd_M30_M36": ("M30", "M31", "M32", "M33", "M34", "M35", "M36"),
}


def safe_count(n: int, min_cell: int = AOU_MIN_CELL_SIZE) -> int | str:
    return int(n) if int(n) >= min_cell else f"<{min_cell}"


def safe_pct(n: int, denom: int, min_cell: int = AOU_MIN_CELL_SIZE) -> float | str:
    if denom <= 0 or int(n) < min_cell:
        return f"<{min_cell}"
    return round(100.0 * int(n) / int(denom), 2)


def audit_panel_carriers(
    X_csr: sparse.csr_matrix,
    feature_names: list[str],
    labels: np.ndarray,
    panels: dict[str, tuple[str, ...]] = GENETIC_PANELS,
    min_cell: int = AOU_MIN_CELL_SIZE,
) -> list[dict[str, Any]]:
    """Compute AoU-compliant panel-level rare-variant carrier enrichment (cases vs controls)."""
    # Map gene symbol -> column index (feature names are '<GENE>_plof' or '<GENE>_plof_or_...')
    gene_to_col: dict[str, int] = {}
    for idx, fname in enumerate(feature_names):
        gene = fname.split("_", 1)[0]
        gene_to_col[gene] = idx

    y = np.asarray(labels, dtype=int)
    case_mask = y == 1
    ctrl_mask = y == 0
    n_case = int(case_mask.sum())
    n_ctrl = int(ctrl_mask.sum())

    rows: list[dict[str, Any]] = []
    all_panel_cols: list[int] = []

    for pname, genes in panels.items():
        cols = [gene_to_col[g] for g in genes if g in gene_to_col]
        if pname in ("dominant_eds_aortopathy", "recessive_eds_gag_processing", "skeletal_myopathy_ctd_mimics"):
            all_panel_cols.extend(cols)
        if not cols:
            continue
        sub = X_csr[:, cols]
        carrier = np.asarray(sub.sum(axis=1)).ravel() > 0
        c_pos = int(carrier[case_mask].sum())
        u_pos = int(carrier[ctrl_mask].sum())
        # Two-sided Fisher exact test
        _, pval = stats.fisher_exact([[c_pos, n_case - c_pos], [u_pos, n_ctrl - u_pos]])
        # Haldane-Anscombe OR if zero
        a, b, c, d = c_pos, n_case - c_pos, u_pos, n_ctrl - u_pos
        or_val = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)) if min(a, b, c, d) == 0 else (a * d) / (b * c)
        rows.append(
            {
                "panel": pname,
                "n_genes_found": len(cols),
                "case_carriers": safe_count(c_pos, min_cell),
                "case_pct": safe_pct(c_pos, n_case, min_cell),
                "ctrl_carriers": safe_count(u_pos, min_cell),
                "ctrl_pct": safe_pct(u_pos, n_ctrl, min_cell),
                "odds_ratio": round(float(or_val), 3) if c_pos >= min_cell else f"<{min_cell}",
                "p_value": round(float(pval), 4),
            }
        )

    # Combined Mendelian CTD/EDS/Mimic union panel (for higher counts >= 20)
    uniq_cols = sorted(set(all_panel_cols))
    if uniq_cols:
        sub = X_csr[:, uniq_cols]
        n_genes_hit = np.asarray((sub > 0).sum(axis=1)).ravel()
        for label_tag, thresh in (("combined_ctd_eds_mimic_ge1", 1), ("combined_ctd_eds_mimic_ge2", 2)):
            carrier = n_genes_hit >= thresh
            c_pos = int(carrier[case_mask].sum())
            u_pos = int(carrier[ctrl_mask].sum())
            _, pval = stats.fisher_exact([[c_pos, n_case - c_pos], [u_pos, n_ctrl - u_pos]])
            a, b, c, d = c_pos, n_case - c_pos, u_pos, n_ctrl - u_pos
            or_val = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)) if min(a, b, c, d) == 0 else (a * d) / (b * c)
            rows.append(
                {
                    "panel": label_tag,
                    "n_genes_found": len(uniq_cols),
                    "case_carriers": safe_count(c_pos, min_cell),
                    "case_pct": safe_pct(c_pos, n_case, min_cell),
                    "ctrl_carriers": safe_count(u_pos, min_cell),
                    "ctrl_pct": safe_pct(u_pos, n_ctrl, min_cell),
                    "odds_ratio": round(float(or_val), 3) if c_pos >= min_cell else f"<{min_cell}",
                    "p_value": round(float(pval), 4),
                }
            )
    return rows


def build_case_genetic_dx_sql(cdr: str, case_person_ids: list[str]) -> str:
    """Build BigQuery SQL counting broad genetic/congenital/autoimmune ICD-10 chapters among cases."""
    ids_csv = ", ".join(str(int(pid)) for pid in case_person_ids)
    unions = []
    for chap, prefixes in EHR_GENETIC_CHAPTERS.items():
        likes = " OR ".join(f"c.concept_code LIKE '{p}%'" for p in prefixes)
        unions.append(
            f"SELECT '{chap}' AS chapter, COUNT(DISTINCT co.person_id) AS n_cases "
            f"FROM `{cdr}.condition_occurrence` co "
            f"JOIN `{cdr}.concept` c ON co.condition_source_concept_id = c.concept_id "
            f"WHERE co.person_id IN ({ids_csv}) AND c.vocabulary_id = 'ICD10CM' AND ({likes})"
        )
    return "\nUNION ALL\n".join(unions)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data_refined_opt12_ge2/manifest_natural_prevalence.parquet")
    parser.add_argument("--matched-manifest", default="data_refined_opt12_ge2/manifest_matched.parquet")
    parser.add_argument("--stage3-dir", default="data/exome_matrices/stage3")
    parser.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_GCP_PROJECT))
    parser.add_argument("--dataset", default=os.getenv("WORKSPACE_CDR", DEFAULT_CDR_DATASET))
    parser.add_argument("--skip-bq", action="store_true", help="Skip BigQuery chapter check.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import pandas as pd

    args = parse_args(argv)
    nat = pd.read_parquet(args.manifest)
    nat["person_id"] = nat["person_id"].astype(str)
    cases = nat[nat["label"] == 1]
    n_cases = len(cases)
    print(f"Loaded manifest: N_total={len(nat)}, N_cases={n_cases}, N_controls={int((nat['label'] == 0).sum())}")

    # 1. Manifest comorbidity / structural profile among cases
    flag_cols = [
        c for c in (
            "has_hsd", "has_opt1_unspec_ctd", "has_opt1_joint_instability", "has_opt1_mvp",
            "has_opt2_msk_pain", "has_opt2_autonomic", "has_opt2_mast_allergic", "has_opt2_gi_pelvic",
        )
        if c in cases.columns
    ]
    if flag_cols:
        prof_rows = []
        for c in flag_cols:
            cnt = int((cases[c] > 0).sum())
            prof_rows.append({"flag": c, "case_n": safe_count(cnt), "case_pct": safe_pct(cnt, n_cases)})
        if "opt2_domain_count" in cases.columns:
            for k in (1, 2, 3, 4):
                cnt = int((cases["opt2_domain_count"] >= k).sum())
                prof_rows.append({"flag": f"opt2_domains_ge_{k}", "case_n": safe_count(cnt), "case_pct": safe_pct(cnt, n_cases)})
        print("\n=== 1. hEDS Case Clinical / Comorbidity Profile (AoU-compliant >= 20) ===")
        print(pd.DataFrame(prof_rows).to_string(index=False))

    # 2. BigQuery broad genetic/congenital/autoimmune ICD-10 chapters among cases
    if not args.skip_bq:
        from google.cloud import bigquery

        client = bigquery.Client(project=args.project)
        sql = build_case_genetic_dx_sql(args.dataset, cases["person_id"].tolist())
        ch_df = client.query(sql).to_dataframe()
        ch_rows = [
            {
                "chapter": str(r.chapter),
                "case_n": safe_count(int(r.n_cases)),
                "case_pct": safe_pct(int(r.n_cases), n_cases),
            }
            for r in ch_df.itertuples()
        ]
        print("\n=== 2. Co-Occurring Broad Genetic / Congenital / Autoimmune ICD-10 Chapters in hEDS Cases ===")
        print(pd.DataFrame(ch_rows).to_string(index=False))

    # 3. Cached Stage 3 Mendelian CTD/EDS/Mimic SNV carrier audit (natural + 1:20 matched)
    matched = pd.read_parquet(args.matched_manifest) if Path(args.matched_manifest).exists() else None
    if matched is not None:
        matched["person_id"] = matched["person_id"].astype(str)

    for af, mask in ((0.001, "plof_only"), (0.001, "plof_plus_damaging_missense"), (0.0001, "plof_plus_damaging_missense")):
        X_nat, fnames = load_stage3_rare_burdens(
            args.stage3_dir,
            max_af=af,
            functional_mask=mask,
            missense_threshold="revel_0p7",
            weighting="unweighted_count",
            person_ids=nat["person_id"].tolist(),
        )
        rows_nat = audit_panel_carriers(X_nat, fnames, nat["label"].to_numpy())
        print(f"\n=== 3A. Natural-Prevalence Panel SNV Audit (AF<{af:g}, {mask}) ===")
        print(pd.DataFrame(rows_nat).to_string(index=False))

        if matched is not None:
            X_mat, _ = load_stage3_rare_burdens(
                args.stage3_dir,
                max_af=af,
                functional_mask=mask,
                missense_threshold="revel_0p7",
                weighting="unweighted_count",
                person_ids=matched["person_id"].tolist(),
            )
            rows_mat = audit_panel_carriers(X_mat, fnames, matched["label"].to_numpy())
            print(f"\n=== 3B. 1:20 Matched Panel SNV Audit (AF<{af:g}, {mask}) ===")
            print(pd.DataFrame(rows_mat).to_string(index=False))


if __name__ == "__main__":
    main()
