"""End-to-end synthetic smoke test for Stage 0, Stage 1, caching, and paper export."""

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
    def test_stage0_stage1_cache_and_export(self) -> None:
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

        # Synthetic ACAF dosages (120 variants, first 3 carry modest signal)
        n_vars = 120
        X_dense = rng.choice([0.0, 1.0, 2.0], size=(n_total, n_vars), p=[0.75, 0.22, 0.03]).astype(np.float32)
        for col in range(3):
            flip = rng.random(n_cases) < 0.35
            X_dense[:n_cases, col] = np.where(flip, 1.0, X_dense[:n_cases, col])
        X_csr = sparse.csr_matrix(X_dense)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            acaf_dir = data_dir / "stage1_acaf"
            out_dir = root / "outputs"
            res_dir = root / "results"
            acaf_dir.mkdir(parents=True, exist_ok=True)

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

            models = ["logistic_regression", "random_forest", "xgboost", "mlp"]
            s0 = te.run_training_pipeline(
                stage=0,
                feature_mode="standalone",
                model_names=models,
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=None,
                matched_manifest_path=None,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s0.keys()), set(models))

            # Second call with skip_existing=True should hit cache cleanly
            s0_cached = te.run_training_pipeline(
                stage=0,
                feature_mode="standalone",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=None,
                matched_manifest_path=None,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertAlmostEqual(
                s0["logistic_regression"]["pr_auc"]["mean"],
                s0_cached["logistic_regression"]["pr_auc"]["mean"],
            )

            s1 = te.run_training_pipeline(
                stage=1,
                feature_mode="plus_stage0",
                model_names=models,
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=acaf_dir,
                matched_manifest_path=None,
                out_dir=out_dir,
                skip_existing=True,
            )
            self.assertEqual(set(s1.keys()), set(models))

            # Permutation sanity check on Stage 1 LR
            s1_perm = te.run_training_pipeline(
                stage=1,
                feature_mode="plus_stage0",
                model_names=["logistic_regression"],
                grid_preset="smoke",
                manifest_path=manifest_path,
                splits_path=splits_path,
                acaf_dir=acaf_dir,
                matched_manifest_path=None,
                out_dir=out_dir,
                skip_existing=True,
                permutation_check=True,
            )
            self.assertLess(s1_perm["logistic_regression"]["roc_auc"]["mean"], 0.65)

            exported = epr.export_paper_results(outputs_dir=out_dir, results_dir=res_dir, min_cell_size=20)
            self.assertIn("stage_model_comparison", exported)
            self.assertTrue(exported["stage_model_comparison"].exists())
            self.assertTrue(exported["pr_roc_curves"].exists())


if __name__ == "__main__":
    unittest.main()
