"""Embedding, confounder residualization, separation metrics, and AoU-compliant plotting for t-SNE and UMAP."""
 
from __future__ import annotations
 
from collections.abc import Sequence
from pathlib import Path
from typing import Any
 
import numpy as np
from scipy import sparse, stats
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
 
from hedspace.compliance import AoUComplianceError
from hedspace.constants import AOU_MIN_CELL_SIZE
 
AUTOSOME_CHROMS: frozenset[str] = frozenset(
    {f"chr{i}" for i in range(1, 23)} | {str(i) for i in range(1, 23)}
)
CHRX_CHROMS: frozenset[str] = frozenset({"chrX", "X", "chrx", "x"})
 
 
def derive_sex_binary(manifest_df: Any) -> np.ndarray:
    """Derive 0/1 sex_binary (1 for Female, 0 otherwise) from manifest_df."""
    if "sex_binary" in manifest_df.columns:
        vals = np.asarray(manifest_df["sex_binary"], dtype=np.float64)
        return np.where(np.isfinite(vals), vals, 0.0).astype(np.int64)
    if "sex_at_birth" in manifest_df.columns:
        s = manifest_df["sex_at_birth"].astype(str).str.strip().str.upper()
        return s.str.startswith("F").to_numpy(dtype=np.int64)
    return np.zeros(len(manifest_df), dtype=np.int64)
 
 
def build_covariate_design(manifest_df: Any, max_pcs: int = 16) -> np.ndarray:
    """Build standardized confounder design matrix [intercept, age, sex, PC1..k, site_id dummies]."""
    import pandas as pd
 
    n = len(manifest_df)
    if n == 0:
        return np.zeros((0, 1), dtype=np.float64)
 
    cols: list[np.ndarray] = []
 
    if "age_years" in manifest_df.columns:
        cols.append(manifest_df["age_years"].to_numpy(dtype=np.float64))
 
    sex_bin = derive_sex_binary(manifest_df).astype(np.float64)
    if "sex_binary" in manifest_df.columns or "sex_at_birth" in manifest_df.columns:
        cols.append(sex_bin)
 
    for i in range(1, int(max_pcs) + 1):
        pc_col = f"pc_{i}"
        if pc_col in manifest_df.columns:
            cols.append(manifest_df[pc_col].to_numpy(dtype=np.float64))
 
    if "site_id" in manifest_df.columns:
        site_series = manifest_df["site_id"].fillna("UNKNOWN").astype(str)
        dummies = pd.get_dummies(site_series, drop_first=True, dtype=np.float64)
        for c in dummies.columns:
            cols.append(dummies[c].to_numpy(dtype=np.float64))
 
    standardized: list[np.ndarray] = []
    for col in cols:
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        mean_val = float(np.mean(col[fin]))
        filled = np.where(fin, col, mean_val)
        sd = float(np.std(filled))
        if sd <= 1e-12:
            continue
        standardized.append((filled - mean_val) / sd)
 
    intercept = np.ones((n, 1), dtype=np.float64)
    if not standardized:
        return intercept
    return np.column_stack([intercept, *standardized])
 
 
def residualize_matrix(X: np.ndarray, covariates: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    """Project out linear covariate effects via damped normal equations (intercept unpenalized)."""
    X64 = np.asarray(X, dtype=np.float64)
    C = np.asarray(covariates, dtype=np.float64)
    if X64.shape[0] != C.shape[0]:
        raise ValueError(f"Row mismatch between X ({X64.shape[0]}) and covariates ({C.shape[0]}).")
    if X64.shape[0] == 0 or X64.shape[1] == 0:
        return X64.copy()
 
    p = C.shape[1]
    reg = np.eye(p, dtype=np.float64) * float(ridge)
    reg[0, 0] = 0.0  # Do not penalize intercept
    gram = C.T @ C + reg
    rhs = C.T @ X64
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(C, X64, rcond=None)
    resid = X64 - C @ beta
    resid -= np.mean(resid, axis=0, keepdims=True)
    return resid
 
 
def normalize_modality_block(Z: np.ndarray) -> np.ndarray:
    """Center columns and scale so mean squared Euclidean norm per sample equals 1."""
    arr = np.asarray(Z, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return arr.copy()
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    mean_sq_norm = float(np.mean(np.sum(centered * centered, axis=1)))
    scale = float(np.sqrt(mean_sq_norm))
    if scale > 1e-12:
        centered = centered / scale
    return centered
 
 
def preprocess_sparse_modality(
    X_csr: sparse.csr_matrix,
    n_components: int = 30,
    min_nonzero: int = 5,
    seed: int = 20261128,
) -> tuple[np.ndarray, dict[str, int]]:
    """Filter sparse SNP/Indel/gene matrix, scale without centering, reduce via SVD, and normalize."""
    if not sparse.isspmatrix_csr(X_csr):
        X_csr = X_csr.tocsr()
    n_samples, n_raw_cols = X_csr.shape
    if n_samples < 3 or n_raw_cols == 0:
        raise ValueError(f"Insufficient shape for sparse modality preprocessing: {X_csr.shape}")
 
    X32 = X_csr.astype(np.float32, copy=False)
    nnz_per_col = np.asarray((X32 != 0).sum(axis=0)).ravel()
    keep_mask = nnz_per_col >= min(int(min_nonzero), max(1, n_samples // 10))
 
    # Also drop constant columns using float64 variance to avoid float32 precision drift
    if np.any(keep_mask):
        X_sub = X32[:, keep_mask]
        X_sub64 = X_sub.astype(np.float64, copy=False)
        col_mean = np.asarray(X_sub64.mean(axis=0)).ravel()
        col_mean_sq = np.asarray(X_sub64.multiply(X_sub64).mean(axis=0)).ravel()
        col_var = np.maximum(col_mean_sq - col_mean * col_mean, 0.0)
        var_mask = col_var > 1e-12
        X_sub = X_sub[:, var_mask]
    else:
        X_sub = X32[:, :0]
 
    n_kept = X_sub.shape[1]
    if n_kept == 0:
        raise ValueError("No informative columns survived sparse filtering.")
 
    if n_kept == 1:
        Z = X_sub.toarray().astype(np.float64)
        eff_k = 1
    else:
        scaler = StandardScaler(with_mean=False)
        X_scaled = scaler.fit_transform(X_sub)
        eff_k = min(int(n_components), n_samples - 1, n_kept - 1)
        eff_k = max(1, eff_k)
        svd = TruncatedSVD(n_components=eff_k, random_state=int(seed))
        Z = svd.fit_transform(X_scaled)
 
    Z_norm = normalize_modality_block(Z)
    stats_dict = {
        "n_samples": int(n_samples),
        "n_raw_features": int(n_raw_cols),
        "n_kept_features": int(n_kept),
        "n_components": int(eff_k),
    }
    return Z_norm, stats_dict
 
 
def _adaptive_ratio_threshold(
    ctrl_vals: np.ndarray,
    svtype: str,
    min_med: float = 0.40,
    max_med: float = 2.50,
) -> float:
    vals = np.asarray(ctrl_vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if not np.isfinite(med) or med < min_med or med > max_med:
        return float("nan")
    sigma = max(1.4826 * mad, 0.03)
    if str(svtype).upper() == "DEL":
        return float(max(med - 0.28, min(med - 0.16, med - 3.5 * sigma)))
    return float(min(med + 0.28, max(med + 0.14, med + 3.5 * sigma)))
 
 
def call_sv_genotypes_adaptive(
    col: np.ndarray,
    chrom: str,
    feature: str,
    svtype: str,
    ctrl_mask: np.ndarray,
    sex_binary: np.ndarray,
) -> np.ndarray:
    """Call binary carrier genotypes (0/1/NaN) using adaptive autosomal or sex-stratified chrX rules."""
    arr = np.asarray(col, dtype=np.float64)
    fin = np.isfinite(arr)
    call = np.full(arr.shape, np.nan, dtype=np.float64)
    svt = str(svtype).upper()
    is_del = svt == "DEL"
 
    if str(feature) == "ratio":
        if str(chrom) in CHRX_CHROMS:
            f_mask = sex_binary == 1
            m_mask = sex_binary == 0
            f_ctrl = arr[ctrl_mask & fin & f_mask]
            m_ctrl = arr[ctrl_mask & fin & m_mask]
            all_ctrl = arr[ctrl_mask & fin]
            thr_f = _adaptive_ratio_threshold(f_ctrl, svt) if len(f_ctrl) >= 20 else _adaptive_ratio_threshold(all_ctrl, svt)
            thr_m = _adaptive_ratio_threshold(m_ctrl, svt) if len(m_ctrl) >= 20 else _adaptive_ratio_threshold(all_ctrl, svt)
            if np.isfinite(thr_f):
                sel_f = fin & f_mask
                call[sel_f] = (arr[sel_f] <= thr_f).astype(np.float64) if is_del else (arr[sel_f] >= thr_f).astype(np.float64)
            if np.isfinite(thr_m):
                sel_m = fin & m_mask
                call[sel_m] = (arr[sel_m] <= thr_m).astype(np.float64) if is_del else (arr[sel_m] >= thr_m).astype(np.float64)
            return call
 
        ctrl_vals = arr[ctrl_mask & fin]
        thr = _adaptive_ratio_threshold(ctrl_vals, svt) if len(ctrl_vals) >= 5 else float("nan")
        if np.isfinite(thr):
            call[fin] = (arr[fin] <= thr).astype(np.float64) if is_del else (arr[fin] >= thr).astype(np.float64)
        return call
 
    # Split-read / discordant-pair breakpoint fraction (sr)
    ctrl_vals = arr[ctrl_mask & fin]
    if len(ctrl_vals) == 0:
        return call
    med = float(np.median(ctrl_vals))
    mad = float(np.median(np.abs(ctrl_vals - med)))
    thr_sr = float(max(0.12, med + 4.0 * max(mad, 0.015)))
    call[fin] = (arr[fin] >= thr_sr).astype(np.float64)
    return call
 
 
def preprocess_sv_matrix(
    scores_mat: np.ndarray,
    sv_df: Any,
    ctrl_mask: np.ndarray,
    sex_binary: np.ndarray,
    mode: str = "polymorphic_binary",
    min_ctrl_freq: float = 0.02,
    max_miss: float = 0.15,
    max_diff_miss: float = 0.05,
    include_chrx: bool = False,
    n_components: int = 30,
    seed: int = 20261128,
) -> tuple[np.ndarray, dict[str, int]]:
    """QC-filter, genotype/standardize, PCA-reduce, and normalize the Phase 4 CRAM SV matrix."""
    if mode not in ("polymorphic_binary", "polymorphic_continuous", "all_qc_binary"):
        raise ValueError(f"Unsupported SV preprocessing mode: {mode!r}")
 
    mat = np.asarray(scores_mat, dtype=np.float64)
    n_samples, n_raw_svs = mat.shape
    if len(sv_df) != n_raw_svs:
        raise ValueError(f"SV metadata rows ({len(sv_df)}) != score matrix cols ({n_raw_svs}).")
 
    ctrl_m = np.asarray(ctrl_mask, dtype=bool)
    case_m = ~ctrl_m
    sex_b = np.asarray(sex_binary, dtype=np.int64)
 
    chroms = sv_df["chrom"].astype(str).to_numpy()
    features = sv_df["feature"].astype(str).to_numpy() if "feature" in sv_df.columns else np.full(n_raw_svs, "sr")
    svtypes = sv_df["svtype"].astype(str).to_numpy() if "svtype" in sv_df.columns else np.full(n_raw_svs, "DEL")
 
    allowed_chroms = AUTOSOME_CHROMS | CHRX_CHROMS if include_chrx else AUTOSOME_CHROMS
 
    kept_cols: list[np.ndarray] = []
    for j in range(n_raw_svs):
        chrom = chroms[j]
        if chrom not in allowed_chroms:
            continue
        svt = svtypes[j].upper()
        if mode in ("polymorphic_binary", "all_qc_binary") and svt == "VNTR":
            continue
 
        col = mat[:, j]
        fin = np.isfinite(col)
        n_ctrl_fin = int((ctrl_m & fin).sum())
        if n_ctrl_fin < 5:
            continue
 
        miss_ctrl = 1.0 - float(fin[ctrl_m].mean()) if np.any(ctrl_m) else 0.0
        miss_case = 1.0 - float(fin[case_m].mean()) if np.any(case_m) else 0.0
        if miss_ctrl > max_miss or miss_case > max_miss or abs(miss_case - miss_ctrl) > max_diff_miss:
            continue
 
        if svt == "VNTR":
            # VNTRs are continuous dosage only; require finite variance
            vals = col[fin]
            if float(np.std(vals)) <= 1e-12:
                continue
            ctrl_mean = float(np.mean(col[ctrl_m & fin]))
            filled = np.where(fin, col, ctrl_mean)
            sd = float(np.std(filled))
            if sd <= 1e-12:
                continue
            std_col = np.clip((filled - float(np.mean(filled))) / sd, -5.0, 5.0)
            kept_cols.append(std_col)
            continue
 
        called = call_sv_genotypes_adaptive(col, chrom, features[j], svt, ctrl_m, sex_b)
        call_fin = np.isfinite(called)
        if int((ctrl_m & call_fin).sum()) < 5:
            continue
 
        ctrl_rate = float(np.mean(called[ctrl_m & call_fin]))
        if mode in ("polymorphic_binary", "polymorphic_continuous"):
            if ctrl_rate < float(min_ctrl_freq) or ctrl_rate > (1.0 - float(min_ctrl_freq)):
                continue
        else:
            if float(np.nansum(called)) < 5.0:
                continue
 
        if mode == "polymorphic_continuous":
            ctrl_mean = float(np.mean(col[ctrl_m & fin]))
            filled = np.where(fin, col, ctrl_mean)
            sd = float(np.std(filled))
            if sd <= 1e-12:
                continue
            std_col = np.clip((filled - float(np.mean(filled))) / sd, -5.0, 5.0)
            kept_cols.append(std_col)
        else:
            ctrl_mean = float(np.mean(called[ctrl_m & call_fin]))
            filled = np.where(call_fin, called, ctrl_mean)
            sd = float(np.std(filled))
            if sd <= 1e-12:
                continue
            kept_cols.append((filled - float(np.mean(filled))) / sd)
 
    if not kept_cols:
        raise ValueError(
            f"No SVs survived QC and filtering (mode={mode}, min_ctrl_freq={min_ctrl_freq}, include_chrx={include_chrx})."
        )
 
    X_sv = np.column_stack(kept_cols)
    n_kept = X_sv.shape[1]
    if n_kept == 1:
        Z = X_sv
        eff_k = 1
    else:
        eff_k = min(int(n_components), n_samples - 1, n_kept)
        eff_k = max(1, eff_k)
        if n_kept > 5000 and n_samples < n_kept:
            svd = TruncatedSVD(n_components=eff_k, random_state=int(seed))
            Z = svd.fit_transform(X_sv)
        else:
            pca = PCA(n_components=eff_k, random_state=int(seed))
            Z = pca.fit_transform(X_sv)
 
    Z_norm = normalize_modality_block(Z)
    stats_dict = {
        "n_samples": int(n_samples),
        "n_raw_features": int(n_raw_svs),
        "n_kept_features": int(n_kept),
        "n_components": int(eff_k),
    }
    return Z_norm, stats_dict
 
 
def combine_modalities(
    blocks: Sequence[np.ndarray],
    covariates: np.ndarray | None = None,
    residualize: bool = False,
) -> np.ndarray:
    """Equal-norm concatenate modality blocks and optionally residualize covariates."""
    if not blocks:
        raise ValueError("combine_modalities requires at least one feature block.")
    normed = [normalize_modality_block(b) for b in blocks]
    X_comb = normed[0] if len(normed) == 1 else np.hstack(normed)
    if residualize and covariates is not None:
        X_comb = residualize_matrix(X_comb, covariates)
        X_comb = normalize_modality_block(X_comb)
    return X_comb
 
 
_TF_MODULES = ("tensorflow", "keras", "tf_keras")
 
 
def _import_umap() -> Any:
    """Import umap-learn without letting it pull in TensorFlow.
 
    ``import umap`` tries to import ParametricUMAP, which imports TensorFlow when it is installed (as on
    the AoU Workbench image). TensorFlow brings its own OpenMP/oneDNN runtime, which can crash
    (segfault) alongside scikit-learn's OpenMP t-SNE and numba. We do not use ParametricUMAP, so we
    hide TensorFlow for the duration of the import; umap then falls back to its no-TF stub.
    """
    import sys
 
    if "umap" in sys.modules:
        return sys.modules["umap"]
    hidden: dict[str, Any] = {}
    if "tensorflow" not in sys.modules:
        for name in _TF_MODULES:
            if name not in sys.modules:
                hidden[name] = None
                sys.modules[name] = None  # type: ignore[assignment]  # makes `import name` raise ImportError
    try:
        import warnings
 
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import umap
    except ImportError as exc:
        raise ImportError(
            "umap-learn is required for UMAP embeddings. Install via `pip install umap-learn`."
        ) from exc
    finally:
        for name in hidden:
            if sys.modules.get(name, "missing") is None:
                del sys.modules[name]
    return umap
 
 
def compute_tsne_and_umap(
    X: np.ndarray,
    seed: int = 20261128,
    perplexity: float = 30.0,
    umap_n_neighbors: int = 30,
    umap_min_dist: float = 0.2,
    methods: Sequence[str] = ("tsne", "umap"),
    n_jobs: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute 2D t-SNE and/or UMAP embeddings on an already preprocessed feature matrix.
 
    ``n_jobs`` is forwarded to t-SNE's neighbor search. UMAP stays single-threaded because a fixed
    ``random_state`` forces umap-learn to run serially (that is what keeps it reproducible); speed comes
    from running many panels at once instead (see ``run_panel_tasks``).
    """
    from sklearn.manifold import TSNE
 
    X64 = np.asarray(X, dtype=np.float64)
    n_samples = X64.shape[0]
    if n_samples < 6:
        raise ValueError(f"Need at least 6 samples for 2D embeddings, got {n_samples}.")
 
    out: dict[str, np.ndarray] = {}
    for m in methods:
        m_low = str(m).lower()
        if m_low == "tsne":
            eff_perp = float(min(float(perplexity), max(5.0, (n_samples - 1) / 3.0)))
            eff_perp = min(eff_perp, float(n_samples - 2))
            init_mode = "pca" if X64.shape[1] >= 2 else "random"
            tsne = TSNE(
                n_components=2,
                perplexity=eff_perp,
                init=init_mode,
                learning_rate="auto",
                random_state=int(seed),
                n_jobs=n_jobs,
            )
            out["tsne"] = tsne.fit_transform(X64)
        elif m_low == "umap":
            umap = _import_umap()
            eff_nn = int(min(int(umap_n_neighbors), max(5, n_samples - 2)))
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=eff_nn,
                min_dist=float(umap_min_dist),
                metric="euclidean",
                n_jobs=1,
                random_state=int(seed),
            )
            out["umap"] = reducer.fit_transform(X64)
        else:
            raise ValueError(f"Unsupported embedding method: {m!r}")
    return out
 
 
def _energy_from_D(
    D: np.ndarray,
    labels: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
    batch_size: int = 64,
) -> tuple[float, float]:
    """Energy distance + permutation p-value from a precomputed distance matrix.
 
    Uses quadratic forms instead of fancy-indexing D for every permutation: for an indicator m,
    sum(D[m, m]) = m' D m, sum(D[m, ~m]) = m' r - m' D m (r = row sums), and
    sum(D[~m, ~m]) = total - 2 m' r + m' D m. Permutations are evaluated in batches with one
    matrix product each, which is BLAS-backed. The permutation stream is drawn exactly as before
    (one ``rng.permutation(labels)`` per permutation), so p-values match the original loop.
    """
    n = labels.shape[0]
    row_sums = D.sum(axis=1)
    total = float(row_sums.sum())
 
    def _ed_batch(M: np.ndarray) -> np.ndarray:
        # M: (n, B) float indicator matrix for the "case" group
        c1 = M.sum(axis=0)
        c0 = n - c1
        DM = D @ M
        s11 = np.einsum("ij,ij->j", M, DM)
        mr = M.T @ row_sums
        s10 = mr - s11
        s00 = total - 2.0 * mr + s11
        d_xy = s10 / (c1 * c0)
        d_xx = s11 / (c1 * (c1 - 1.0))
        d_yy = s00 / (c0 * (c0 - 1.0))
        return np.maximum(0.0, 2.0 * d_xy - d_xx - d_yy)
 
    obs = float(_ed_batch((labels == 1).astype(np.float64)[:, None])[0])
    if n_permutations <= 0:
        return obs, float("nan")
 
    ge_count = 0
    n_perm = int(n_permutations)
    bs = max(1, int(batch_size))
    for start in range(0, n_perm, bs):
        b = min(bs, n_perm - start)
        M = np.empty((n, b), dtype=np.float64)
        for k in range(b):
            M[:, k] = rng.permutation(labels) == 1
        ge_count += int(np.sum(_ed_batch(M) >= obs - 1e-12))
    p_val = float((1 + ge_count) / (n_perm + 1))
    return obs, p_val
 
 
def _subsample_for_energy(
    pts: np.ndarray, labels: np.ndarray, max_samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if pts.shape[0] <= max_samples:
        return pts, labels
    case_idx = np.where(labels == 1)[0]
    ctrl_idx = np.where(labels == 0)[0]
    keep_ctrl = max(1, max_samples - len(case_idx))
    if len(ctrl_idx) > keep_ctrl:
        ctrl_idx = rng.choice(ctrl_idx, size=keep_ctrl, replace=False)
    sel = np.sort(np.concatenate([case_idx, ctrl_idx]))
    return pts[sel], labels[sel]
 
 
def energy_distance_2d(
    coords: np.ndarray,
    y: np.ndarray,
    n_permutations: int = 200,
    seed: int = 20261128,
    max_samples: int = 4000,
) -> tuple[float, float]:
    """Compute Székely-Rizzo 2-sample energy distance and permutation p-value."""
    from scipy.spatial.distance import cdist
 
    pts = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if pts.shape[0] != labels.shape[0]:
        raise ValueError("Coordinate and label lengths must match.")
 
    rng = np.random.default_rng(int(seed))
    pts, labels = _subsample_for_energy(pts, labels, max_samples, rng)
 
    n1 = int((labels == 1).sum())
    n0 = int((labels == 0).sum())
    if n1 < 2 or n0 < 2:
        return 0.0, 1.0
 
    D = cdist(pts, pts, metric="euclidean")
    return _energy_from_D(D, labels, n_permutations, rng)
 
 
def _binary_silhouette_from_D(D: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette for two clusters from a full distance matrix (same result as sklearn)."""
    m1 = (labels == 1).astype(np.float64)
    n1 = float(m1.sum())
    n0 = float(labels.shape[0]) - n1
    d_to_1 = D @ m1
    d_to_0 = D.sum(axis=1) - d_to_1
    is1 = labels == 1
    same_n = np.where(is1, n1, n0)
    other_n = np.where(is1, n0, n1)
    a = np.where(is1, d_to_1, d_to_0) / np.maximum(same_n - 1.0, 1.0)
    b = np.where(is1, d_to_0, d_to_1) / other_n
    denom = np.maximum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (b - a) / denom
    s = np.where(same_n > 1, s, 0.0)
    return float(np.mean(np.nan_to_num(s)))
 
 
def evaluate_embedding_separation(
    coords: np.ndarray,
    y: np.ndarray,
    seed: int = 20261128,
    n_permutations: int = 200,
    max_samples: int = 4000,
) -> dict[str, float]:
    """Quantify case/control separability in 2D or latent coordinates.
 
    When n <= ``max_samples`` the pairwise distance matrix is computed once and reused for both the
    silhouette score and the energy-distance permutation test.
    """
    from scipy.spatial.distance import cdist
 
    pts = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    n1 = int((labels == 1).sum())
    n0 = int((labels == 0).sum())
    if n1 < 2 or n0 < 2:
        return {
            "silhouette_case_ctrl": float("nan"),
            "knn15_cv_roc_auc": float("nan"),
            "knn15_cv_pr_auc": float("nan"),
            "linear_cv_roc_auc": float("nan"),
            "linear_cv_pr_auc": float("nan"),
            "energy_distance": float("nan"),
            "energy_perm_p": float("nan"),
        }
 
    D_full: np.ndarray | None = None
    if pts.shape[0] <= max_samples:
        D_full = cdist(pts, pts, metric="euclidean")
        sil = _binary_silhouette_from_D(D_full, labels)
    else:
        sil = float(silhouette_score(pts, labels, metric="euclidean"))
 
    n_splits = min(5, n1, n0)
    oof_knn = np.zeros(len(labels), dtype=np.float64)
    oof_lin = np.zeros(len(labels), dtype=np.float64)
 
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    for tr_idx, te_idx in skf.split(pts, labels):
        y_tr = labels[tr_idx]
        k_nn = min(15, max(3, len(tr_idx) - 1))
        knn = KNeighborsClassifier(n_neighbors=k_nn)
        knn.fit(pts[tr_idx], y_tr)
        oof_knn[te_idx] = knn.predict_proba(pts[te_idx])[:, 1]
 
        lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=int(seed))
        lr.fit(pts[tr_idx], y_tr)
        oof_lin[te_idx] = lr.predict_proba(pts[te_idx])[:, 1]
 
    if D_full is not None:
        # Same RNG stream as energy_distance_2d (no subsampling happens when n <= max_samples).
        ed, ed_p = _energy_from_D(D_full, labels, n_permutations, np.random.default_rng(int(seed)))
        del D_full
    else:
        ed, ed_p = energy_distance_2d(
            pts, labels, n_permutations=n_permutations, seed=seed, max_samples=max_samples
        )
 
    return {
        "silhouette_case_ctrl": sil,
        "knn15_cv_roc_auc": float(roc_auc_score(labels, oof_knn)),
        "knn15_cv_pr_auc": float(average_precision_score(labels, oof_knn)),
        "linear_cv_roc_auc": float(roc_auc_score(labels, oof_lin)),
        "linear_cv_pr_auc": float(average_precision_score(labels, oof_lin)),
        "energy_distance": float(ed),
        "energy_perm_p": float(ed_p),
    }
 
 
# --------------------------------------------------------------------------------------------------
# Parallel panel execution
# --------------------------------------------------------------------------------------------------
 
 
def resolve_n_jobs(n_jobs: int | None) -> int:
    """Translate joblib-style n_jobs (-1 = all CPUs, -2 = all but one, None = 1) to a positive int."""
    import os
 
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpu = os.cpu_count() or 1
    if n_jobs is None or int(n_jobs) == 0:
        return 1
    n = int(n_jobs)
    if n < 0:
        n = max(1, n_cpu + 1 + n)
    return max(1, min(n, n_cpu))
 
 
def _run_one_panel_task(task: dict[str, Any], inner_threads: int) -> dict[str, Any]:
    """Run one (modality, adjustment, method) unit. ``method`` == 'latent_pca' scores the latent space."""
    from threadpoolctl import threadpool_limits
 
    with threadpool_limits(limits=int(inner_threads)):
        Z = task["Z"]
        X_in = Z if task["adjustment"] == "unadjusted" else residualize_matrix(Z, task["cov_mat"])
        y = task["y"]
        out: dict[str, Any] = {"task_id": task["task_id"], "n_latent_dims": int(X_in.shape[1])}
        if task["method"] == "latent_pca":
            out["coords"] = None
            out["metrics"] = evaluate_embedding_separation(
                X_in, y, seed=task["seed"], n_permutations=task["n_permutations"]
            )
            return out
        coords = compute_tsne_and_umap(
            X_in,
            seed=task["seed"],
            perplexity=task["perplexity"],
            umap_n_neighbors=task["umap_n_neighbors"],
            umap_min_dist=task["umap_min_dist"],
            methods=(task["method"],),
            n_jobs=int(inner_threads),
        )[task["method"]]
        out["coords"] = coords
        out["metrics"] = evaluate_embedding_separation(
            coords, y, seed=task["seed"], n_permutations=task["n_permutations"]
        )
        return out
 
 
_TASK_COST_ORDER = {"tsne": 0, "umap": 1, "latent_pca": 2}
 
 
_WORKER_ENV_DEFAULTS = {
    # Quiet TensorFlow if something else imports it, and disable its oneDNN thread pool.
    "TF_CPP_MIN_LOG_LEVEL": "3",
    "TF_ENABLE_ONEDNN_OPTS": "0",
    # numba (used by UMAP) on its built-in workqueue layer: no OpenMP/TBB runtime to clash with.
    "NUMBA_THREADING_LAYER": "workqueue",
}
 
 
def _shutdown_loky() -> None:
    try:
        from joblib.externals.loky import get_reusable_executor
 
        get_reusable_executor().shutdown(wait=True, kill_workers=True)
    except Exception:  # pragma: no cover - best effort cleanup
        pass
 
 
def run_panel_tasks(
    tasks: Sequence[dict[str, Any]], n_jobs: int | None = -1, verbose: int = 0
) -> dict[Any, dict[str, Any]]:
    """Run panel tasks across CPU cores with joblib/loky and return results keyed by ``task_id``.
 
    Each task dict needs: task_id, Z, cov_mat, y, adjustment, method, seed, n_permutations,
    perplexity, umap_n_neighbors, umap_min_dist. Results do not depend on ``n_jobs``: every task
    uses its own fixed seed. Slowest tasks (t-SNE) are dispatched first for better packing.
 
    Safety: worker processes get BLAS/OpenMP/numba thread caps of ``CPUs // workers`` (so nothing
    oversubscribes), TensorFlow is kept out of the workers, and if the process pool fails for any
    reason (e.g. a worker crashes) the remaining work is rerun serially in this process instead.
    Set the environment variable HEDSPACE_SERIAL=1 to force serial mode.
    """
    import os
 
    tasks = list(tasks)
    if not tasks:
        return {}
    total = resolve_n_jobs(n_jobs)
    if os.environ.get("HEDSPACE_SERIAL", "").strip() not in ("", "0"):
        total = 1
    n_workers = max(1, min(total, len(tasks)))
    inner = max(1, total // n_workers)
    ordered = sorted(tasks, key=lambda t: _TASK_COST_ORDER.get(str(t["method"]), 3))
 
    results: list[dict[str, Any]] | None = None
    if n_workers > 1:
        from joblib import Parallel, delayed, parallel_config
 
        env_backup = {k: os.environ.get(k) for k in (*_WORKER_ENV_DEFAULTS, "NUMBA_NUM_THREADS")}
        try:
            # Workers inherit this environment when they are spawned.
            for k, v in _WORKER_ENV_DEFAULTS.items():
                os.environ.setdefault(k, v)
            os.environ["NUMBA_NUM_THREADS"] = str(inner)
            with parallel_config(backend="loky", inner_max_num_threads=inner):
                results = Parallel(n_jobs=n_workers, verbose=verbose)(
                    delayed(_run_one_panel_task)(t, inner) for t in ordered
                )
        except Exception as exc:  # TerminatedWorkerError, BrokenProcessPool, pickling errors, ...
            print(
                f"[Warn] Parallel run failed ({type(exc).__name__}: {exc}). Falling back to serial mode; "
                "results are identical, just slower.",
                flush=True,
            )
            results = None
        finally:
            for k, v in env_backup.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            _shutdown_loky()
 
    if results is None:
        results = [_run_one_panel_task(t, max(1, total)) for t in ordered]
    return {r["task_id"]: r for r in results}
 
 
def _kde_grid_for_class(
    pts: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
) -> np.ndarray | None:
    if len(pts) < 3:
        return None
    if float(np.std(pts[:, 0])) <= 1e-9 or float(np.std(pts[:, 1])) <= 1e-9:
        return None
    try:
        kde = stats.gaussian_kde(pts.T)
        positions = np.vstack([grid_x.ravel(), grid_y.ravel()])
        return kde(positions).reshape(grid_x.shape)
    except (np.linalg.LinAlgError, ValueError):
        return None
 
 
def _compute_bounds(coords: np.ndarray, pad_frac: float = 0.08) -> tuple[float, float, float, float]:
    x_min, x_max = float(np.min(coords[:, 0])), float(np.max(coords[:, 0]))
    y_min, y_max = float(np.min(coords[:, 1])), float(np.max(coords[:, 1]))
    dx = max(x_max - x_min, 1e-3) * pad_frac
    dy = max(y_max - y_min, 1e-3) * pad_frac
    return x_min - dx, x_max + dx, y_min - dy, y_max + dy
 
 
def plot_workbench_scatter_grid(
    panel_records: Sequence[dict[str, Any]],
    out_path: str | Path,
    title: str = "hEDS vs. Control Variant Embeddings (Workbench Scatter)",
) -> Path:
    """Plot Workbench-internal individual participant scatter grid (rows=modalities, cols=methods)."""
    import matplotlib
 
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    if not panel_records:
        raise ValueError("panel_records must not be empty.")
 
    modalities: list[str] = []
    methods: list[str] = []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in panel_records:
        mod = str(rec["modality"])
        mth = str(rec["method"]).lower()
        if mod not in modalities:
            modalities.append(mod)
        if mth not in methods:
            methods.append(mth)
        lookup[(mod, mth)] = rec
 
    nrows, ncols = len(modalities), len(methods)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows), squeeze=False)
 
    for r_i, mod in enumerate(modalities):
        for c_i, mth in enumerate(methods):
            ax = axes[r_i, c_i]
            rec = lookup.get((mod, mth))
            if rec is None:
                ax.set_visible(False)
                continue
 
            coords = np.asarray(rec["coords"], dtype=np.float64)
            y = np.asarray(rec["y"], dtype=np.int64)
            metrics = rec["metrics"]
 
            ctrl_pts = coords[y == 0]
            case_pts = coords[y == 1]
 
            ax.scatter(
                ctrl_pts[:, 0],
                ctrl_pts[:, 1],
                c="#7f8c8d",
                alpha=0.28,
                s=10,
                linewidths=0,
                label=f"Controls (n={len(ctrl_pts)})",
                zorder=1,
            )
            ax.scatter(
                case_pts[:, 0],
                case_pts[:, 1],
                c="#d62728",
                alpha=0.78,
                s=16,
                linewidths=0,
                label=f"hEDS Cases (n={len(case_pts)})",
                zorder=2,
            )
 
            x0, x1, y0, y1 = _compute_bounds(coords)
            gx, gy = np.mgrid[x0:x1:90j, y0:y1:90j]
            z_case = _kde_grid_for_class(case_pts, gx, gy)
            if z_case is not None and float(np.max(z_case)) > 0:
                peak = float(np.max(z_case))
                levels = [peak * f for f in (0.30, 0.55, 0.80)]
                ax.contour(gx, gy, z_case, levels=levels, colors="#8b0000", linewidths=1.1, alpha=0.85, zorder=3)
 
            m_label = "t-SNE" if mth == "tsne" else "UMAP"
            ax.set_title(f"{mod} — {m_label}", fontsize=10.5, fontweight="bold")
            ax.set_xlabel(f"{m_label} 1", fontsize=9)
            ax.set_ylabel(f"{m_label} 2", fontsize=9)
            ax.grid(alpha=0.2, linestyle=":")
 
            ann = (
                f"kNN AUC: {metrics['knn15_cv_roc_auc']:.3f}\n"
                f"Lin AUC: {metrics['linear_cv_roc_auc']:.3f}\n"
                f"Sil: {metrics['silhouette_case_ctrl']:.3f}\n"
                f"Energy p: {metrics['energy_perm_p']:.3g}"
            )
            ax.text(
                0.03,
                0.97,
                ann,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.2,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
            )
            if r_i == 0 and c_i == 0:
                ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
 
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
 
 
def plot_confounder_diagnostics(
    coords_by_method: dict[str, np.ndarray],
    manifest_df: Any,
    out_path: str | Path,
    title: str = "Confounder Diagnostics (Ancestry & Sequencing Center)",
) -> Path:
    """Plot Workbench-internal embedding colored by ancestry_pred and site_id."""
    import matplotlib
 
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    methods = [m for m in ("tsne", "umap") if m in coords_by_method]
    if not methods:
        methods = list(coords_by_method.keys())
 
    cov_cols: list[tuple[str, str]] = []
    if "ancestry_pred" in manifest_df.columns:
        cov_cols.append(("ancestry_pred", "Genetic Ancestry"))
    if "site_id" in manifest_df.columns:
        cov_cols.append(("site_id", "Sequencing Center (site_id)"))
    if not cov_cols:
        cov_cols.append(("label", "Case/Control"))
 
    fig, axes = plt.subplots(len(cov_cols), len(methods), figsize=(5.8 * len(methods), 4.6 * len(cov_cols)), squeeze=False)
    palette = plt.get_cmap("tab10")
 
    for r_i, (col, col_title) in enumerate(cov_cols):
        cats_raw = manifest_df[col].fillna("UNKNOWN").astype(str).to_numpy()
        uniq = sorted(set(cats_raw.tolist()))
        for c_i, mth in enumerate(methods):
            ax = axes[r_i, c_i]
            pts = np.asarray(coords_by_method[mth], dtype=np.float64)
            for k, cat in enumerate(uniq[:10]):
                mask = cats_raw == cat
                ax.scatter(
                    pts[mask, 0],
                    pts[mask, 1],
                    color=palette(k % 10),
                    alpha=0.45,
                    s=10,
                    linewidths=0,
                    label=f"{cat} (n={int(mask.sum())})",
                )
            m_label = "t-SNE" if mth == "tsne" else "UMAP"
            ax.set_title(f"{col_title} — {m_label}", fontsize=10.5, fontweight="bold")
            ax.set_xlabel(f"{m_label} 1", fontsize=9)
            ax.set_ylabel(f"{m_label} 2", fontsize=9)
            ax.grid(alpha=0.2, linestyle=":")
            ax.legend(loc="best", fontsize=7.5, framealpha=0.88, markerscale=1.4)
 
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
 
 
def plot_aou_compliant_density_grid(
    panel_records: Sequence[dict[str, Any]],
    out_path: str | Path,
    min_cell_size: int = AOU_MIN_CELL_SIZE,
    title: str = "hEDS vs. Control Variant Embeddings (AoU-Compliant Density Contours)",
) -> Path:
    """Plot export-safe 2D KDE contour density figure with zero individual participant scatter points."""
    import matplotlib
 
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
 
    if not panel_records:
        raise ValueError("panel_records must not be empty.")
 
    modalities: list[str] = []
    methods: list[str] = []
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in panel_records:
        y = np.asarray(rec["y"], dtype=np.int64)
        n_cases = int((y == 1).sum())
        n_ctrls = int((y == 0).sum())
        if n_cases < min_cell_size or n_ctrls < min_cell_size:
            raise AoUComplianceError(
                f"AoU density plot requires >= {min_cell_size} cases and controls per panel; "
                f"got n_cases={n_cases}, n_controls={n_ctrls} for {rec.get('modality')}/{rec.get('method')}."
            )
        mod = str(rec["modality"])
        mth = str(rec["method"]).lower()
        if mod not in modalities:
            modalities.append(mod)
        if mth not in methods:
            methods.append(mth)
        lookup[(mod, mth)] = rec
 
    nrows, ncols = len(modalities), len(methods)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.8 * nrows), squeeze=False)
 
    for r_i, mod in enumerate(modalities):
        for c_i, mth in enumerate(methods):
            ax = axes[r_i, c_i]
            rec = lookup.get((mod, mth))
            if rec is None:
                ax.set_visible(False)
                continue
 
            coords = np.asarray(rec["coords"], dtype=np.float64)
            y = np.asarray(rec["y"], dtype=np.int64)
            metrics = rec["metrics"]
 
            ctrl_pts = coords[y == 0]
            case_pts = coords[y == 1]
 
            x0, x1, y0, y1 = _compute_bounds(coords, pad_frac=0.10)
            gx, gy = np.mgrid[x0:x1:120j, y0:y1:120j]
 
            z_ctrl = _kde_grid_for_class(ctrl_pts, gx, gy)
            if z_ctrl is not None and float(np.max(z_ctrl)) > 0:
                c_levels = np.linspace(float(np.max(z_ctrl)) * 0.08, float(np.max(z_ctrl)), 7)
                ax.contourf(gx, gy, z_ctrl, levels=c_levels, cmap="Blues", alpha=0.65)
 
            z_case = _kde_grid_for_class(case_pts, gx, gy)
            if z_case is not None and float(np.max(z_case)) > 0:
                peak = float(np.max(z_case))
                k_levels = [peak * f for f in (0.20, 0.40, 0.60, 0.80)]
                ax.contour(gx, gy, z_case, levels=k_levels, colors="#c0392b", linewidths=1.7)
 
            m_label = "t-SNE" if mth == "tsne" else "UMAP"
            ax.set_title(f"{mod} — {m_label}", fontsize=10.5, fontweight="bold")
            ax.set_xlabel(f"{m_label} 1", fontsize=9)
            ax.set_ylabel(f"{m_label} 2", fontsize=9)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.grid(alpha=0.2, linestyle=":")
 
            ann = (
                f"Cases={len(case_pts)}, Ctrls={len(ctrl_pts)}\n"
                f"kNN AUC: {metrics['knn15_cv_roc_auc']:.3f}\n"
                f"Sil: {metrics['silhouette_case_ctrl']:.3f} | p={metrics['energy_perm_p']:.3g}"
            )
            ax.text(
                0.03,
                0.97,
                ann,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.2,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.90, "edgecolor": "#cccccc"},
            )
            if r_i == 0 and c_i == 0:
                handles = [
                    Patch(facecolor="#4292c6", alpha=0.6, label="Control Density (KDE)"),
                    Line2D([0], [0], color="#c0392b", lw=1.8, label="hEDS Case Contours (KDE)"),
                ]
                ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
 
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out
 