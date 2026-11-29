"""End-to-end synthetic smoke test for Stages 0–3, fold masking, caching, and paper export."""

from __future__ import annotations

import importlib.util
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

HAS_ML_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("pandas", "pyarrow", "sklearn", "xgboost", "torch", "matplotlib")
)


@unittest.skipUnless(HAS_ML_DEPS, "Requires pandas, pyarrow, sklearn, xgboost, torch, matplotlib")
class TestPipelineSmoke(unittest.TestCase):
    def test_stages0_to_3_cache_and_export(self) -> None:
        import pandas as pd

        import export_paper_results as epr
        import train_evaluate as te

        rng = np.random.default_rng(20261128)
        n_cases = 110
        n_ctrls = 440
        n_total = n_cases + n_ctrls
        y = np.array([1] * n_cases + [0] * n_ctrls, dtype=np.int64)
        anc = rng.choice(["EUR", "AFR", "AMR"], size=n_total, p=[0.7, 0.2, 0.1])
        sex = rng.choice(["Female", "Male"], size=n_total, p=[0.9, 0.1])

        data: dict[str, object] = {
            "person_id": [f"P{i:05d}" for i in range(n_total)],
            "label": y,
            "ancestry_pred": anc,
            "sex_at_birth": sex,
            "age_years": rng.normal(40, 12, size=n_total) - 3.0 * y,
            "n_visits": rng.poisson(12, size=n_total) + 4 * y,
            "n_conditions": rng.poisson(20, size=n_total) + 6 * y,
            "ehr_span_years": rng.uniform(1.0, 10.0, size=n_total),
        }
        for i in range(1, 17):
            data[f"pc_{i}"] = rng.normal(0.0, 1.0, size=n_total) + (0.25 * y if i == 1 else 0.0)
        manifest = pd.DataFrame(data)

        # Stage 1 synthetic ACAF dosages (120 variants, first 3 carry modest signal)
        n_vars = 120
        X_dense = rng.choice([0.0, 1.0, 2.0], size=(n_total, n_vars), p=[0.75, 0.22, 0.03]).astype(np.float32)
        for col in range(3):
            flip = rng.random(n_cases) < 0.35
            X_dense[:n_cases, col] = np.where(flip, 1.0, X_dense[:n_cases, col])
        X_csr = sparse.csr_matrix(X_dense)

        # Stage 2 & 3 synthetic gene matrices (60 genes)
        n_genes = 60
        genes = [f"GENE{g:03d}" for g in range(n_genes)]
        X_g_all = sparse.csr_matrix(rng.poisson(0.4, size=(n_total, n_genes)).astype(np.float32))
        X_g_nonsyn = sparse.csr_matrix(rng.binomial(1, 0.15, size=(n_total, n_genes)).astype(np.float32))
        X_plof = sparse.csr_matrix(rng.binomial(1, 0.03, size=(n_total, n_genes)).astype(np.float32))
        X_mis = sparse.csr_matrix(rng.binomial(1, 0.06, size=(n_total, n_genes)).astype(np.float32))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            acaf_dir = data_dir / "stage1_acaf"
            s2_dir = data_dir / "exome_matrices" / "stage2"
            s3_dir = data_dir / "exome_matrices" / "stage3"
            out_dir = root / "outputs"
            res_dir = root / "results"
            for d in (acaf_dir, s2_dir, s3_dir):
                d.mkdir(parents=True, exist_ok=True)

            manifest_path = data_dir / "manifest_natural_prevalence.parquet"
            splits_path = data_dir / "cv_splits_v1.parquet"
            manifest.to_parquet(manifest_path, index=False)

            sparse.save_npz(acaf_dir / "acaf_dosages_r2_0p1.npz", X_csr)
            manifest[["person_id", "label"]].to_parquet(acaf_dir / "acaf_samples.parquet", index=False)
            pd.DataFrame(
                {
                    "var_idx": np.arange(n_vars),
                    "contig": ["chr22"] * n_vars,
                    "position": np.arange(1000, 1000 + n_vars * 100, 100),
                    "ref": ["A"] * n_vars,
                    "alt": ["G"] * n_vars,
                    "rsid": [f"rs{1000 + j}" for j in range(n_vars)],
                    "ctrl_af": np.full(n_vars, 0.15),
                }
            ).to_parquet(acaf_dir / "acaf_variants_r2_0p1.parquet", index=False)

            # Outer-fold candidate masks (simulating Hail fold-internal screening)
            cand_rows = [
                {"outer_fold": f, "rank": r, "var_col_idx": r, "train_abs_z": float(n_vars - r)}
                for f in range(5)
                for r in range(110)
            ]
            pd.DataFrame(cand_rows).to_parquet(acaf_dir / "acaf_fold_candidates_r2_0p1.parquet", index=False)

            # Stage 2 & 3 synthetic files
            pd.DataFrame({"gene": genes}).to_parquet(s2_dir / "stage2_genes.parquet", index=False)
            pd.DataFrame({"gene": genes}).to_parquet(s3_dir / "stage3_genes.parquet", index=False)
            manifest[["person_id", "label"]].to_parquet(s2_dir / "stage2_samples.parquet", index=False)
            manifest[["person_id", "label"]].to_parquet(s3_dir / "stage3_samples.parquet", index=False)
            s2_cand_rows = [
                {"outer_fold": f, "scope": scope, "rank": r, "gene_col_idx": r, "train_abs_z": float(n_genes - r)}
                for f in range(5)
                for scope in ("all_coding", "nonsynonymous_plus_lof")
                for r in range(min(50, n_genes))
            ]
            pd.DataFrame(s2_cand_rows).to_parquet(s2_dir / "stage2_fold_candidates.parquet", index=False)
            sparse.save_npz(s2_dir / "stage2_all_coding_dosage_sum.npz", X_g_all)
            sparse.save_npz(s2_dir / "stage2_nonsynonymous_plus_lof_binary_carrier.npz", X_g_nonsyn)
            sparse.save_npz(s3_dir / "stage3_plof_af_0p01_unweighted_count.npz", X_plof)
            sparse.save_npz(s3_dir / "stage3_missense_revel_0p7_af_0p01_unweighted_count.npz", X_mis)

            models = ["logistic_regression", "random_forest", "xgboost", "mlp"]
            s0 = te.run_training_pipeline(
                stage=0,
                feature_mode="no_ehr",
                model_names=models,
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s0.keys()), set(models))

            s0_5 = te.run_training_pipeline(
                stage=0.5,
                feature_mode="with_ehr",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertIn("logistic_regression", s0_5)

            s0_cached = te.run_training_pipeline(
                stage=0,
                feature_mode="no_ehr",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertAlmostEqual(
                s0["logistic_regression"]["pr_auc"]["mean"],
                s0_cached["logistic_regression"]["pr_auc"]["mean"],
            )

            # Verify Stage 0 no_ehr excludes EHR utilization features
            s0_imp_files = list(out_dir.glob("runs/stage0_logistic_regression_fold0_*/feature_importance.parquet"))
            self.assertTrue(len(s0_imp_files) >= 1)
            s0_feats = set(pd.read_parquet(s0_imp_files[0])["feature"].astype(str))
            self.assertTrue(s0_feats.isdisjoint({"n_visits", "n_conditions", "ehr_span_years"}))

            s1_no_ehr = te.run_training_pipeline(
                stage=1,
                feature_mode="plus_stage0_no_ehr",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=acaf_dir,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertIn("logistic_regression", s1_no_ehr)

            s1 = te.run_training_pipeline(
                stage=1,
                feature_mode="plus_stage0",
                model_names=models,
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=acaf_dir,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s1.keys()), set(models))

            s2 = te.run_training_pipeline(
                stage=2,
                feature_mode="plus_stage0",
                model_names=["logistic_regression", "xgboost"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                stage2_dir=s2_dir,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s2.keys()), {"logistic_regression", "xgboost"})

            s3 = te.run_training_pipeline(
                stage=3,
                feature_mode="plus_stage0",
                model_names=["logistic_regression", "xgboost"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                stage3_dir=s3_dir,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s3.keys()), {"logistic_regression", "xgboost"})

            s1_perm = te.run_training_pipeline(
                stage=1,
                feature_mode="plus_stage0",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=acaf_dir,
                out_dir=out_dir,
                skip_existing=True,
                permutation_check=True,
            )
            self.assertLess(s1_perm["logistic_regression"]["roc_auc"]["mean"], 0.65)

            exported = epr.export_paper_results(outputs_dir=out_dir, results_dir=res_dir, min_cell_size=20)
            self.assertIn("stage_model_comparison", exported)
            self.assertTrue(exported["stage_model_comparison"].exists())
            comp_df = pd.read_csv(exported["stage_model_comparison"], dtype={"stage": str})
            self.assertIn("grid_preset", comp_df.columns)
            self.assertIn("delta_pr_auc_vs_stage0_5", comp_df.columns)
            self.assertIn("0", set(comp_df["stage"].astype(str)))
            self.assertIn("0.5", set(comp_df["stage"].astype(str)))
            self.assertTrue((comp_df["n_outer_folds"] == 5).all())
            self.assertTrue(exported["pr_roc_curves"].exists())
            self.assertIn("stage1_n_variants_sensitivity", exported)


if __name__ == "__main__":
    unittest.main()
