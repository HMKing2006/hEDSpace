"""Core unit tests (runs locally with Python 3.9 + numpy + scipy)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_cohort_manifest as bcm
import extract_exome_matrices as eem
import extract_exome_pgen as eep
from hedspace.cache import ArtifactStore, make_run_id
from hedspace.pgen_io import (
    build_psam_alignment,
    dense_vector_fold_abs_z,
    ols_tstat_to_trend_abs_z,
    parse_pvar_minimal,
)
from hedspace.compliance import (
    AoUComplianceError,
    check_dataframe_aou_compliance,
    collapse_small_counts,
)
from hedspace.constants import (
    GENERIC_EDS_CONCEPT_IDS,
    HEDS_STANDARD_CONCEPT_IDS,
    MONOGENIC_CTD_EXCLUSION_CONCEPTS,
)
from hedspace.grids import get_model_grid, get_representation_grid
from hedspace.metrics import (
    bayes_prior_recalibration,
    compute_binary_metrics,
    expected_calibration_error,
    select_optimal_threshold,
    summarize_outer_folds,
)
from hedspace.screening import apply_dosage_encoding, apply_sparse_transform, sparse_trend_zscores
from hedspace.splits import build_stratification_labels


class TestConstantsAndCompliance(unittest.TestCase):
    def test_phenotype_concepts(self) -> None:
        self.assertEqual(HEDS_STANDARD_CONCEPT_IDS, (4148925,))
        self.assertEqual(len(MONOGENIC_CTD_EXCLUSION_CONCEPTS), 14)
        for gid in GENERIC_EDS_CONCEPT_IDS:
            self.assertNotIn(gid, MONOGENIC_CTD_EXCLUSION_CONCEPTS)

    def test_aou_compliance_rejects_ids_small_cells_and_backcalc(self) -> None:
        with self.assertRaises(AoUComplianceError):
            check_dataframe_aou_compliance([{"person_id": "123", "n_cases": 50}])

        with self.assertRaises(AoUComplianceError):
            check_dataframe_aou_compliance([{"group": "a", "n_cases": 19}])

        # 559 - (530 + 25) = 4 < 20 -> back-calculable!
        with self.assertRaises(AoUComplianceError):
            check_dataframe_aou_compliance(
                [{"n_total": 559, "n_female": 530, "n_male": 25}],
                count_cols=["n_total", "n_female", "n_male"],
                total_pairs=[("n_total", ["n_female", "n_male"])],
            )

        # Collapsed 530 + 29 = 559 passes cleanly
        check_dataframe_aou_compliance(
            [{"n_total": 559, "n_female": 530, "n_other": 29}],
            count_cols=["n_total", "n_female", "n_other"],
            total_pairs=[("n_total", ["n_female", "n_other"])],
        )

    def test_collapse_small_counts(self) -> None:
        collapsed = collapse_small_counts({"Female": 530, "Male": 25, "Skip": 2, "PrefNot": 2})
        self.assertEqual(sum(collapsed.values()), 559)
        self.assertTrue(all(v >= 20 for v in collapsed.values()))
        self.assertEqual(collapsed["Female"], 530)


class TestCacheMetricsAndSplits(unittest.TestCase):
    def test_make_run_id_and_artifact_store(self) -> None:
        c1 = {"stage": 0, "model": "xgboost", "outer_fold": 1, "hparams": {"b": 2, "a": 1}}
        c2 = {"outer_fold": 1, "hparams": {"a": 1, "b": 2}, "model": "xgboost", "stage": 0}
        self.assertEqual(make_run_id(c1), make_run_id(c2))

        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(tmp)
            rid = make_run_id(c1)
            self.assertFalse(store.run_exists(rid))
            store.save_json(rid, "config.json", c1)
            store.save_json(rid, "metrics.json", {"pr_auc": 0.42})
            self.assertTrue(store.run_exists(rid))
            self.assertEqual(store.load_json(rid, "metrics.json")["pr_auc"], 0.42)

    def test_bayes_recalibration_and_metrics(self) -> None:
        # Prior equal to source returns identical probabilities
        p = np.array([0.01, 0.2, 0.8])
        np.testing.assert_allclose(bayes_prior_recalibration(p, 0.002, 0.002), p)
        # Lowering target prior lowers probabilities monotonically
        recal = bayes_prior_recalibration(p, 0.1, 0.002)
        self.assertTrue(np.all(recal < p))

        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        scores = np.array([0.9, 0.7, 0.8, 0.3, 0.2, 0.1, 0.05, 0.04, 0.03, 0.02])
        thr = select_optimal_threshold(y, scores, metric="f1")
        m = compute_binary_metrics(y, scores, threshold=thr)
        self.assertGreater(m["pr_auc"], 0.7)
        self.assertGreater(m["roc_auc"], 0.85)
        ece, bins = expected_calibration_error(y, scores, n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertGreaterEqual(len(bins), 1)

        summ = summarize_outer_folds([{"pr_auc": 0.4, "n_pos": 50}, {"pr_auc": 0.6, "n_pos": 50}])
        self.assertAlmostEqual(summ["pr_auc"]["mean"], 0.5)
        self.assertLess(summ["pr_auc"]["ci95_low"], 0.5)

    def test_stratification_merges_rare_ancestry(self) -> None:
        y = np.array([1] * 6 + [0] * 10)
        anc = ["EUR"] * 5 + ["EAS"] * 1 + ["EUR"] * 8 + ["SAS"] * 2
        labels = build_stratification_labels(y, anc, n_splits=5)
        # Rare 1_EAS merges to 1_OTHER, then since <5 falls back to "1"
        self.assertEqual(labels[5], "1")


class TestScreeningGridsAndCohortSql(unittest.TestCase):
    def test_sparse_trend_zscores_matches_dense(self) -> None:
        rng = np.random.default_rng(42)
        X_dense = rng.choice([0.0, 1.0, 2.0], size=(200, 15), p=[0.7, 0.25, 0.05])
        X_dense[:, 3] = 0.0  # zero-variance column
        y = rng.choice([0, 1], size=200, p=[0.85, 0.15])
        X_csr = sparse.csr_matrix(X_dense)

        z_sparse = sparse_trend_zscores(X_csr, y)
        self.assertEqual(z_sparse[3], 0.0)

        n = float(len(y))
        for j in range(X_dense.shape[1]):
            if j == 3:
                continue
            r = np.corrcoef(X_dense[:, j], y)[0, 1]
            z_dense = np.sqrt(n) * r
            self.assertAlmostEqual(z_sparse[j], z_dense, places=9)

        dom = apply_dosage_encoding(X_csr, encoding="dominant_01")
        self.assertTrue(np.all(dom.data == 1.0))

        tx = apply_sparse_transform(X_csr, transform="log1p")
        np.testing.assert_allclose(tx.toarray(), np.log1p(X_dense), rtol=1e-6, atol=1e-6)

    def test_grids_non_empty(self) -> None:
        for stage in (0, 0.5, 1, 2, 3):
            for preset in ("smoke", "coarse", "compact", "full"):
                self.assertGreater(len(get_representation_grid(stage, preset)), 0)
        for preset in ("smoke", "coarse", "compact", "full"):
            self.assertTrue(all(not r["include_ehr_utilization"] for r in get_representation_grid(0, preset)))
            self.assertTrue(all(r["include_ehr_utilization"] for r in get_representation_grid(0.5, preset)))
        for model in ("logistic_regression", "random_forest", "xgboost", "mlp"):
            for preset in ("smoke", "coarse", "compact", "full"):
                self.assertGreater(len(get_model_grid(model, preset)), 0)
        # Verify narrowed MLP coarse grid has 4 fast configs
        self.assertEqual(len(get_model_grid("mlp", "coarse")), 4)

    def test_cohort_sql_and_kinship_pruning(self) -> None:
        sql = bcm.build_cohort_sql("wb-silky-artichoke-2408.C2025Q4R6")
        self.assertIn("4148925", sql)
        self.assertIn("4242416", sql)
        self.assertIn("acquired|senilis|senile|eyelid", sql)
        self.assertIn("Q79.63", sql)
        self.assertIn("4324953", sql)
        # Ensure 79145 appears in generic_eds_concepts, not inside monogenic_concepts
        monogenic_block = sql.split("monogenic_concepts AS (")[1].split("generic_eds_concepts AS (")[0]
        self.assertNotIn("79145", monogenic_block)

        # Ensure Option 1 + Option 2 control-exclusion flags and ICD-10 prefixes are present
        for token in (
            "has_opt1_unspec_ctd",
            "has_opt1_joint_instability",
            "has_opt1_mvp",
            "has_opt2_msk_pain",
            "has_opt2_autonomic",
            "has_opt2_mast_allergic",
            "has_opt2_gi_pelvic",
            "opt2_domain_count",
            "M35.9",
            "M24.4",
            "I34.1",
            "G90.A",
            "K31.84",
        ):
            self.assertIn(token, sql)

        # Verify apply_control_exclusions never drops hEDS cases and filters controls accurately
        import pandas as pd

        toy = pd.DataFrame(
            [
                # hEDS case with MVP + 3 comorbidity domains -> MUST remain a case
                {
                    "has_heds": 1, "has_monogenic_ctd": 0, "has_generic_eds": 0, "has_hsd": 0,
                    "has_opt1_unspec_ctd": 0, "has_opt1_joint_instability": 1, "has_opt1_mvp": 1,
                    "has_opt2_msk_pain": 1, "has_opt2_autonomic": 1, "has_opt2_mast_allergic": 1,
                    "has_opt2_gi_pelvic": 0, "opt2_domain_count": 3,
                },
                # Clean control -> kept
                {
                    "has_heds": 0, "has_monogenic_ctd": 0, "has_generic_eds": 0, "has_hsd": 0,
                    "has_opt1_unspec_ctd": 0, "has_opt1_joint_instability": 0, "has_opt1_mvp": 0,
                    "has_opt2_msk_pain": 1, "has_opt2_autonomic": 0, "has_opt2_mast_allergic": 0,
                    "has_opt2_gi_pelvic": 0, "opt2_domain_count": 1,
                },
                # Control with Option 1 joint instability -> excluded
                {
                    "has_heds": 0, "has_monogenic_ctd": 0, "has_generic_eds": 0, "has_hsd": 0,
                    "has_opt1_unspec_ctd": 0, "has_opt1_joint_instability": 1, "has_opt1_mvp": 0,
                    "has_opt2_msk_pain": 1, "has_opt2_autonomic": 0, "has_opt2_mast_allergic": 0,
                    "has_opt2_gi_pelvic": 0, "opt2_domain_count": 1,
                },
                # Control with 3 Option 2 comorbidity domains -> excluded at opt2_min_domains=3
                {
                    "has_heds": 0, "has_monogenic_ctd": 0, "has_generic_eds": 0, "has_hsd": 0,
                    "has_opt1_unspec_ctd": 0, "has_opt1_joint_instability": 0, "has_opt1_mvp": 0,
                    "has_opt2_msk_pain": 1, "has_opt2_autonomic": 1, "has_opt2_mast_allergic": 1,
                    "has_opt2_gi_pelvic": 0, "opt2_domain_count": 3,
                },
            ]
        )
        is_case, is_ctrl = bcm.apply_control_exclusions(
            toy, exclude_hsd=True, exclude_opt1_mimics=True, exclude_opt1_mvp=True, opt2_min_domains=3
        )
        self.assertEqual(list(is_case), [True, False, False, False])
        self.assertEqual(list(is_ctrl), [False, True, False, False])

        # Audit suppresses < 20 counts cleanly
        audit_rows = bcm.summarize_control_exclusion_audit(toy, min_cell_size=20)
        by_rule = {r["rule"]: r for r in audit_rows}
        self.assertEqual(by_rule["opt1_joint_instability (M24.4, M25.3)"]["n_removed"], "<20")
        self.assertEqual(by_rule["opt2_cluster_ge_3_domains"]["n_removed"], "<20")

        kept = bcm.prune_related_samples(
            sample_ids=["case1", "ctrl1", "ctrl2", "ctrl3"],
            is_case={"case1": True, "ctrl1": False, "ctrl2": False, "ctrl3": False},
            related_pairs=[("case1", "ctrl1"), ("ctrl2", "ctrl3")],
        )
        self.assertIn("case1", kept)
        self.assertNotIn("ctrl1", kept)
        self.assertEqual(len(kept & {"ctrl2", "ctrl3"}), 1)

        # Scale/correctness check: 10,000 nodes and 8,000 random pairs must finish fast with 0 remaining pairs
        rng = np.random.default_rng(7)
        big_ids = [f"S{i}" for i in range(10_000)]
        big_cases = {sid: (i < 50) for i, sid in enumerate(big_ids)}
        a_idx = rng.integers(0, 10_000, size=8_000)
        b_idx = rng.integers(0, 10_000, size=8_000)
        big_pairs = [(big_ids[a], big_ids[b]) for a, b in zip(a_idx, b_idx) if a != b]
        kept_big = bcm.prune_related_samples(big_ids, big_cases, big_pairs)
        for a, b in big_pairs:
            self.assertFalse(a in kept_big and b in kept_big)

    def test_vat_export_sql_schema(self) -> None:
        sql = eem.build_vat_export_sql(
            "wb-silky-artichoke-2408.variant_annotation_table_CDRv9.v9_vat_bigquery",
            "gs://bucket/vat_*.parquet",
        )
        for token in (
            "ARRAY_TO_STRING(consequence",
            "gnomad_max_af",
            "gvs_max_af",
            "splice_ai_acceptor_gain_score",
            "is_canonical_transcript",
            "mane_select_name",
            "QUALIFY ROW_NUMBER()",
        ):
            self.assertIn(token, sql)

    def test_coding_vat_sql_and_pgen_helpers(self) -> None:
        sql = eep.build_coding_vat_export_sql(
            "wb-silky-artichoke-2408.variant_annotation_table_CDRv9.v9_vat_bigquery",
            "gs://bucket/vat_coding_*.parquet",
        )
        for token in ("missense_variant", "synonymous_variant", "lof_hc = 1", "splice_ai_max >= 0.2"):
            self.assertIn(token, sql)

        # Quantitative {1.0, 2.5} OLS |t| rank & converted |z| must match sparse_trend_zscores
        rng = np.random.default_rng(123)
        X = rng.choice([0.0, 1.0, 2.0], size=(300, 10), p=[0.7, 0.25, 0.05])
        y = rng.choice([0, 1], size=300, p=[0.85, 0.15])
        y_q = np.where(y == 1, 2.5, 1.0)
        z_sparse = np.abs(sparse_trend_zscores(sparse.csr_matrix(X), y))
        t_stats = []
        n = float(len(y))
        for j in range(X.shape[1]):
            r = np.corrcoef(X[:, j], y_q)[0, 1]
            t_stats.append(np.sqrt(n - 2.0) * r / np.sqrt(max(1.0 - r * r, 1e-12)))
        z_conv = ols_tstat_to_trend_abs_z(np.array(t_stats), np.full(10, n))
        np.testing.assert_allclose(z_conv, z_sparse, rtol=1e-8, atol=1e-8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            psam = tmp_dir / "test.psam"
            psam.write_text("#IID\tSEX\nS2\t2\nS0\t1\nS1\t2\n")
            align = build_psam_alignment(psam, ["S1", "S2", "S0"])
            # PgenReader returns sorted psam indices [0 (S2), 1 (S0), 2 (S1)]
            # Reordered by order_by_psam -> manifest order ["S1", "S2", "S0"]
            fake_read = np.array([20, 10, 30])
            reordered = np.empty_like(fake_read)
            reordered[align.order_by_psam] = fake_read
            np.testing.assert_array_equal(reordered, np.array([30, 20, 10]))

            pvar = tmp_dir / "test.pvar"
            pvar.write_text("##header\n#CHROM\tPOS\tID\tREF\tALT\tFILTER\n1\t100\t.\tA\tG\tPASS\n")
            rows, unique_ok = parse_pvar_minimal(pvar)
            self.assertFalse(unique_ok)
            self.assertEqual(rows[0]["contig"], "chr1")

        # Dense per-fold trend |z| matches sparse_trend_zscores on training subset
        folds = np.arange(300) % 5
        tr = folds != 2
        fold_n = np.array([(folds != f).sum() for f in range(5)], dtype=np.float64)
        fold_ym = np.array([y[folds != f].mean() for f in range(5)], dtype=np.float64)
        fold_ssy = fold_n * fold_ym * (1.0 - fold_ym)
        z_dense_fold = dense_vector_fold_abs_z(X[:, 0], y, folds, 5, fold_n, fold_ym, fold_ssy)
        z_ref = abs(sparse_trend_zscores(sparse.csr_matrix(X[tr, 0:1]), y[tr])[0])
        self.assertAlmostEqual(z_dense_fold[2], z_ref, places=8)


if __name__ == "__main__":
    unittest.main()
