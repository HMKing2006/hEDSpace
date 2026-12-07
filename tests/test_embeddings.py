"""Unit and synthetic end-to-end tests for t-SNE and UMAP variant embeddings."""
 
from __future__ import annotations
 
import faulthandler
import sys
import tempfile
import unittest
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy import sparse
 
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
 
from hedspace.compliance import AoUComplianceError
from hedspace.embeddings import (
    _binary_silhouette_from_D,
    build_covariate_design,
    combine_modalities,
    compute_tsne_and_umap,
    energy_distance_2d,
    evaluate_embedding_separation,
    plot_aou_compliant_density_grid,
    plot_confounder_diagnostics,
    plot_workbench_scatter_grid,
    preprocess_sparse_modality,
    preprocess_sv_matrix,
    residualize_matrix,
)
import plot_variant_embeddings as pve
 
# If anything crashes at the C level, print the Python stack instead of a bare "Segmentation fault".
faulthandler.enable()
 
 
def build_synthetic_cli_inputs(root: Path) -> list[str]:
    """Write a small synthetic cohort (Stage 1, Stage 3, SV shards) under root and return CLI argv."""
    rng = np.random.default_rng(20261206)
    n_cases, n_ctrls = 60, 180
    n_total = n_cases + n_ctrls
    y = np.array([1] * n_cases + [0] * n_ctrls, dtype=np.int64)
    pids = [f"P{i:04d}" for i in range(n_total)]
 
    manifest = pd.DataFrame(
        {
            "person_id": pids,
            "label": y,
            "age_years": rng.normal(42.0, 10.0, size=n_total),
            "sex_at_birth": rng.choice(["Female", "Male"], size=n_total, p=[0.85, 0.15]),
            "ancestry_pred": rng.choice(["EUR", "AFR", "AMR"], size=n_total, p=[0.7, 0.2, 0.1]),
            "site_id": rng.choice(["bi", "bcm", "uw"], size=n_total),
            "pc_1": rng.normal(0.0, 1.0, size=n_total),
            "pc_2": rng.normal(0.0, 1.0, size=n_total),
            "pc_3": rng.normal(0.0, 1.0, size=n_total),
        }
    )
    man_path = root / "manifest.csv"
    manifest.to_csv(man_path, index=False)
 
    # Balanced 2-fold splits (fold 0 has 30 cases and 90 controls)
    outer_fold = np.zeros(n_total, dtype=np.int64)
    outer_fold[n_cases // 2 : n_cases] = 1
    outer_fold[n_cases + n_ctrls // 2 :] = 1
    splits_path = root / "cv_splits_v1.csv"
    pd.DataFrame({"person_id": pids, "outer_fold": outer_fold}).to_csv(splits_path, index=False)
 
    # Stage 1 ACAF synthetic
    acaf_dir = root / "stage1_acaf"
    acaf_dir.mkdir()
    X_s1 = sparse.csr_matrix(rng.binomial(2, 0.2, size=(n_total, 25)).astype(np.uint8))
    sparse.save_npz(acaf_dir / "acaf_dosages_r2_0p1.npz", X_s1)
    pd.DataFrame({"person_id": pids, "label": y}).to_csv(acaf_dir / "acaf_samples.csv", index=False)
    cand_rows = [
        {"outer_fold": 0, "rank": j, "var_col_idx": j, "train_abs_z": 1.0 / (j + 1)}
        for j in range(15)
    ]
    pd.DataFrame(cand_rows).to_csv(acaf_dir / "acaf_fold_candidates_r2_0p1.csv", index=False)
 
    # Stage 3 Rare coding synthetic
    s3_dir = root / "stage3"
    s3_dir.mkdir()
    X_plof = sparse.csr_matrix(rng.binomial(1, 0.08, size=(n_total, 20)).astype(np.float32))
    X_mis = sparse.csr_matrix(rng.binomial(1, 0.12, size=(n_total, 20)).astype(np.float32))
    sparse.save_npz(s3_dir / "stage3_plof_af_0p01_unweighted_count.npz", X_plof)
    sparse.save_npz(s3_dir / "stage3_missense_revel_0p5_af_0p01_unweighted_count.npz", X_mis)
    pd.DataFrame({"person_id": pids, "label": y}).to_csv(s3_dir / "stage3_samples.csv", index=False)
 
    # Phase 3 SV map + Phase 4 shard npz
    sv_map = pd.DataFrame(
        {
            "sv_id": [f"HEDS_SV_{j}" for j in range(12)],
            "chrom": [f"chr{(j % 10) + 1}" for j in range(12)],
            "feature": ["sr"] * 8 + ["ratio"] * 4,
            "svtype": ["DEL"] * 6 + ["DUP"] * 6,
        }
    )
    sv_map_path = root / "phase3_sv_signature_map.tsv"
    sv_map.to_csv(sv_map_path, sep="\t", index=False)
 
    sv_scores = np.zeros((n_total, 12), dtype=np.float32)
    for j in range(8):
        carriers = rng.random(n_total) < 0.20
        sv_scores[:, j] = np.where(carriers, 0.35, 0.01)
    for j in range(8, 12):
        carriers = rng.random(n_total) < 0.20
        sv_scores[:, j] = np.where(carriers, 1.50, 1.00)
    sv_npz_dir = root / "sv_npz"
    sv_npz_dir.mkdir()
    np.savez(
        sv_npz_dir / "shard_000.npz",
        person_ids=np.array(pids),
        scores=sv_scores,
        ok=np.ones(n_total, dtype=bool),
    )
 
    out_dir = root / "outputs_emb"
    res_dir = root / "results_emb"
    argv = [
        "--sv-manifest", str(man_path),
        "--snp-manifest", str(man_path),
        "--splits", str(splits_path),
        "--acaf-dir", str(acaf_dir),
        "--stage2-dir", str(root / "missing_stage2"),
        "--stage3-dir", str(s3_dir),
        "--sv-map-tsv", str(sv_map_path),
        "--sv-npz-dir", str(sv_npz_dir),
        "--no-download-sv",
        "--n-pcs-per-modality", "6",
        "--perplexity", "15",
        "--umap-n-neighbors", "12",
        "--n-permutations", "19",
        "--out-dir", str(out_dir),
        "--results-dir", str(res_dir),
    ]
    return argv
 
 
def _reference_energy_distance(
    coords: np.ndarray, y: np.ndarray, n_permutations: int, seed: int, max_samples: int = 4000
) -> tuple[float, float]:
    """Original (slow) per-permutation np.ix_ implementation, kept as a correctness oracle."""
    from scipy.spatial.distance import cdist
 
    pts = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    if pts.shape[0] > max_samples:
        case_idx = np.where(labels == 1)[0]
        ctrl_idx = np.where(labels == 0)[0]
        keep_ctrl = max(1, max_samples - len(case_idx))
        if len(ctrl_idx) > keep_ctrl:
            ctrl_idx = rng.choice(ctrl_idx, size=keep_ctrl, replace=False)
        sel = np.sort(np.concatenate([case_idx, ctrl_idx]))
        pts, labels = pts[sel], labels[sel]
    D = cdist(pts, pts)
 
    def _calc(m1: np.ndarray) -> float:
        m0 = ~m1
        c1, c0 = float(m1.sum()), float(m0.sum())
        d_xy = float(np.mean(D[np.ix_(m1, m0)]))
        d_xx = float(np.sum(D[np.ix_(m1, m1)]) / (c1 * (c1 - 1.0)))
        d_yy = float(np.sum(D[np.ix_(m0, m0)]) / (c0 * (c0 - 1.0)))
        return max(0.0, 2.0 * d_xy - d_xx - d_yy)
 
    obs = _calc(labels == 1)
    ge = sum(_calc(rng.permutation(labels) == 1) >= obs - 1e-12 for _ in range(n_permutations))
    return obs, (1 + ge) / (n_permutations + 1)
 
 
class TestEmbeddings(unittest.TestCase):
    def test_vectorized_energy_distance_matches_reference_loop(self) -> None:
        rng = np.random.default_rng(5)
        for n, d, max_samples in ((150, 2, 4000), (220, 6, 4000), (300, 2, 180)):
            y = (rng.random(n) < 0.2).astype(np.int64)
            X = rng.normal(size=(n, d))
            X[y == 1] += 0.2
            ed_new, p_new = energy_distance_2d(X, y, n_permutations=137, seed=9, max_samples=max_samples)
            ed_ref, p_ref = _reference_energy_distance(X, y, n_permutations=137, seed=9, max_samples=max_samples)
            self.assertAlmostEqual(ed_new, ed_ref, places=10)
            self.assertEqual(p_new, p_ref)
 
    def test_binary_silhouette_matches_sklearn(self) -> None:
        from scipy.spatial.distance import cdist
        from sklearn.metrics import silhouette_score
 
        rng = np.random.default_rng(6)
        X = rng.normal(size=(250, 3))
        y = (rng.random(250) < 0.15).astype(np.int64)
        X[y == 1] += 0.5
        self.assertAlmostEqual(_binary_silhouette_from_D(cdist(X, X), y), float(silhouette_score(X, y)), places=10)
 
 
    def test_residualize_matrix_removes_confounder_correlation(self) -> None:
        rng = np.random.default_rng(42)
        n = 200
        man = pd.DataFrame(
            {
                "person_id": [f"P{i}" for i in range(n)],
                "age_years": rng.normal(45.0, 10.0, size=n),
                "sex_at_birth": rng.choice(["Female", "Male"], size=n),
                "pc_1": rng.normal(0.0, 1.0, size=n),
                "pc_2": rng.normal(0.0, 1.0, size=n),
                "site_id": rng.choice(["bi", "bcm", "uw"], size=n),
            }
        )
        C = build_covariate_design(man, max_pcs=2)
        X = np.column_stack(
            [
                2.5 * C[:, 1] - 1.5 * C[:, 3] + rng.normal(0.0, 0.2, size=n),
                1.2 * C[:, 2] + 3.0 * C[:, 4] + rng.normal(0.0, 0.2, size=n),
            ]
        )
        resid = residualize_matrix(X, C)
        self.assertEqual(resid.shape, X.shape)
        self.assertTrue(np.allclose(resid.mean(axis=0), 0.0, atol=1e-8))
        for j in range(1, C.shape[1]):
            corr0 = abs(float(np.corrcoef(resid[:, 0], C[:, j])[0, 1]))
            corr1 = abs(float(np.corrcoef(resid[:, 1], C[:, j])[0, 1]))
            self.assertLess(corr0, 1e-4)
            self.assertLess(corr1, 1e-4)
 
    def test_preprocess_sparse_modality_filters_and_normalizes(self) -> None:
        rng = np.random.default_rng(7)
        n_samples = 80
        dense = rng.binomial(2, 0.25, size=(n_samples, 20)).astype(np.float32)
        # Make first 3 columns ultra-sparse (nnz < 5) and column 4 constant
        dense[:, :3] = 0.0
        dense[0, 0] = 1.0
        dense[:, 3] = 1.0
        X_csr = sparse.csr_matrix(dense)
 
        Z, st = preprocess_sparse_modality(X_csr, n_components=8, min_nonzero=5, seed=123)
        self.assertEqual(st["n_raw_features"], 20)
        self.assertEqual(st["n_kept_features"], 16)
        self.assertEqual(Z.shape, (n_samples, 8))
        mean_sq_norm = float(np.mean(np.sum(Z * Z, axis=1)))
        self.assertAlmostEqual(mean_sq_norm, 1.0, places=5)
 
    def test_preprocess_sv_matrix_filters_chrx_missingness_and_rare_ascertainment(self) -> None:
        rng = np.random.default_rng(11)
        n_cases, n_ctrls = 30, 90
        n_total = n_cases + n_ctrls
        ctrl_mask = np.array([False] * n_cases + [True] * n_ctrls)
        sex_binary = rng.integers(0, 2, size=n_total)
 
        # Columns:
        # 0: chrX DEL (should be dropped when include_chrx=False)
        # 1: high missingness in cases (dropped)
        # 2: rare case-only ascertainment (0% in controls -> dropped in polymorphic_binary)
        # 3-7: valid polymorphic autosomal SVs (~20% carrier rate in controls)
        scores = np.zeros((n_total, 8), dtype=np.float64)
        scores[:, 0] = rng.normal(1.0, 0.05, size=n_total)
        scores[:, 1] = rng.uniform(0.0, 0.3, size=n_total)
        scores[:10, 1] = np.nan  # 33% missing in cases
        scores[:5, 2] = 0.5  # case-only rare sr
        for j in range(3, 8):
            carriers = rng.random(n_total) < 0.25
            scores[:, j] = np.where(carriers, rng.uniform(0.25, 0.55, size=n_total), rng.uniform(0.0, 0.02, size=n_total))
 
        sv_df = pd.DataFrame(
            {
                "sv_id": [f"SV_{i}" for i in range(8)],
                "chrom": ["chrX", "chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7"],
                "feature": ["ratio", "sr", "sr", "sr", "sr", "sr", "sr", "sr"],
                "svtype": ["DEL", "DEL", "INS", "DEL", "DUP", "INS", "DEL", "BND"],
            }
        )
 
        Z_poly, st_poly = preprocess_sv_matrix(
            scores,
            sv_df,
            ctrl_mask=ctrl_mask,
            sex_binary=sex_binary,
            mode="polymorphic_binary",
            min_ctrl_freq=0.05,
            include_chrx=False,
            n_components=4,
            seed=99,
        )
        self.assertEqual(st_poly["n_kept_features"], 5)
        self.assertEqual(Z_poly.shape, (n_total, 4))
        self.assertAlmostEqual(float(np.mean(np.sum(Z_poly * Z_poly, axis=1))), 1.0, places=5)
 
    def test_compute_tsne_and_umap_shapes_and_determinism(self) -> None:
        rng = np.random.default_rng(101)
        X = rng.normal(0.0, 1.0, size=(60, 10))
        res1 = compute_tsne_and_umap(X, seed=20261128, perplexity=15.0, umap_n_neighbors=12)
        res2 = compute_tsne_and_umap(X, seed=20261128, perplexity=15.0, umap_n_neighbors=12)
        self.assertEqual(res1["tsne"].shape, (60, 2))
        self.assertEqual(res1["umap"].shape, (60, 2))
        self.assertTrue(np.allclose(res1["tsne"], res2["tsne"], atol=1e-6))
        self.assertTrue(np.allclose(res1["umap"], res2["umap"], atol=1e-5))
 
    def test_evaluate_embedding_separation_distinguishes_signal_from_null(self) -> None:
        rng = np.random.default_rng(2026)
        y = np.array([1] * 40 + [0] * 120, dtype=np.int64)
 
        # Planted separated clusters
        X_sig = np.vstack(
            [
                rng.normal(loc=[3.0, 3.0], scale=0.6, size=(40, 2)),
                rng.normal(loc=[-3.0, -3.0], scale=0.6, size=(120, 2)),
            ]
        )
        m_sig = evaluate_embedding_separation(X_sig, y, seed=1, n_permutations=99)
        self.assertGreater(m_sig["knn15_cv_roc_auc"], 0.90)
        self.assertGreater(m_sig["silhouette_case_ctrl"], 0.30)
        self.assertLess(m_sig["energy_perm_p"], 0.05)
 
        # Pure null overlap
        X_null = rng.normal(loc=[0.0, 0.0], scale=1.0, size=(160, 2))
        m_null = evaluate_embedding_separation(X_null, y, seed=1, n_permutations=99)
        self.assertLess(m_null["knn15_cv_roc_auc"], 0.70)
        self.assertLess(m_null["silhouette_case_ctrl"], 0.15)
        self.assertGreater(m_null["energy_perm_p"], 0.05)
 
    def test_plotting_and_aou_compliance(self) -> None:
        rng = np.random.default_rng(77)
        y_ok = np.array([1] * 25 + [0] * 75, dtype=np.int64)
        coords = rng.normal(0.0, 1.0, size=(100, 2))
        metrics = evaluate_embedding_separation(coords, y_ok, seed=1, n_permutations=29)
        panels = [
            {"modality": "Test Modality", "method": "tsne", "coords": coords, "y": y_ok, "metrics": metrics},
            {"modality": "Test Modality", "method": "umap", "coords": coords, "y": y_ok, "metrics": metrics},
        ]
        man_df = pd.DataFrame(
            {
                "ancestry_pred": rng.choice(["EUR", "AFR"], size=100),
                "site_id": rng.choice(["bi", "bcm", "uw"], size=100),
                "label": y_ok,
            }
        )
 
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_scat = plot_workbench_scatter_grid(panels, tdir / "scatter.png")
            p_diag = plot_confounder_diagnostics({"tsne": coords, "umap": coords}, man_df, tdir / "diag.png")
            p_aou = plot_aou_compliant_density_grid(panels, tdir / "density.png", min_cell_size=20)
            for p in (p_scat, p_diag, p_aou):
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 1000)
 
            # Enforce AoU < 20 block on exportable density grid
            y_small = np.array([1] * 10 + [0] * 90, dtype=np.int64)
            bad_panels = [
                {"modality": "Small", "method": "tsne", "coords": coords, "y": y_small, "metrics": metrics},
            ]
            with self.assertRaises(AoUComplianceError):
                plot_aou_compliant_density_grid(bad_panels, tdir / "bad_density.png", min_cell_size=20)
 
    def test_cli_end_to_end_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            argv = build_synthetic_cli_inputs(Path(tmp))
            res = pve.run_embedding_pipeline(pve.parse_args(argv))
            metrics_df = res["metrics_df"]
 
            self.assertIn("SNPs/Indels — Rare Coding (Stage 3, Unbiased)", set(metrics_df["modality"]))
            self.assertIn("SNPs/Indels — Common ACAF (Stage 1, Fold 0 Held-Out)", set(metrics_df["modality"]))
            self.assertIn("SVs/CNVs — Polymorphic Autosomal (Phase 4 CRAM)", set(metrics_df["modality"]))
            self.assertIn("Combined — Rare SNPs/Indels + SVs (Unbiased)", set(metrics_df["modality"]))
            self.assertIn("Combined — Common+Rare SNPs/Indels + SVs (Fold 0 Held-Out)", set(metrics_df["modality"]))
 
            for key in (
                "scatter_unadjusted",
                "scatter_covariate_residualized",
                "confounder_diagnostics",
                "aou_density_figure",
                "separation_table",
            ):
                self.assertIn(key, res["paths"])
                self.assertTrue(res["paths"][key].exists())
                self.assertGreater(res["paths"][key].stat().st_size, 200)
 
    def test_umap_import_does_not_load_tensorflow(self) -> None:
        from hedspace.embeddings import _import_umap
 
        tf_loaded_before = "tensorflow" in sys.modules
        _import_umap()
        if not tf_loaded_before:
            self.assertNotIn("tensorflow", sys.modules)
 
    def test_parallel_failure_falls_back_to_serial(self) -> None:
        from unittest import mock
 
        from hedspace import embeddings as emb
 
        rng = np.random.default_rng(3)
        y = np.array([1] * 25 + [0] * 75, dtype=np.int64)
        task = {
            "task_id": 0, "Z": rng.normal(size=(100, 4)), "cov_mat": np.ones((100, 1)), "y": y,
            "adjustment": "unadjusted", "method": "latent_pca", "seed": 1, "n_permutations": 9,
            "perplexity": 15.0, "umap_n_neighbors": 12, "umap_min_dist": 0.2,
        }
        tasks = [task, {**task, "task_id": 1}]
        with mock.patch("joblib.Parallel", side_effect=RuntimeError("simulated worker crash")):
            out = emb.run_panel_tasks(tasks, n_jobs=2)
        self.assertEqual(set(out), {0, 1})
        self.assertTrue(np.isfinite(out[0]["metrics"]["knn15_cv_roc_auc"]))
 
    def test_cli_parallel_matches_serial(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            argv = build_synthetic_cli_inputs(Path(tmp)) + ["--methods", "umap"]
            serial = pve.run_embedding_pipeline(pve.parse_args(argv + ["--n-jobs", "1"]))["metrics_df"]
            parallel = pve.run_embedding_pipeline(pve.parse_args(argv + ["--n-jobs", "2"]))["metrics_df"]
            self.assertEqual(list(serial.columns), list(parallel.columns))
            pd.testing.assert_frame_equal(serial, parallel, check_exact=False, rtol=1e-6, atol=1e-6)
 
 
if __name__ == "__main__":
    unittest.main()
 