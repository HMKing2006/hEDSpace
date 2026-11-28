"""Stage 0 covariate preprocessing and Stages 1–3 sparse genomic feature loading/screening."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


def sparse_trend_zscores(X_csr: sparse.csr_matrix, y: np.ndarray | list[int]) -> np.ndarray:
    """Compute vectorized Cochran-Armitage trend z-scores directly on a sparse CSR matrix.

    Runs in O(nnz) time without densifying ``X_csr``. Zero-variance columns receive z = 0.0.
    """
    if not sparse.isspmatrix_csr(X_csr):
        X_csr = X_csr.tocsr()
    y_arr = np.asarray(y, dtype=np.float64)
    n = float(X_csr.shape[0])
    if n == 0 or y_arr.size != X_csr.shape[0]:
        raise ValueError("Sample count mismatch between X_csr and y.")

    y_mean = float(y_arr.mean())
    ss_y = n * y_mean * (1.0 - y_mean)
    if ss_y <= 1e-12:
        return np.zeros(X_csr.shape[1], dtype=np.float64)

    X64 = X_csr.astype(np.float64, copy=False)
    sum_x = np.asarray(X64.sum(axis=0)).ravel()
    sum_x2 = np.asarray(X64.multiply(X64).sum(axis=0)).ravel()
    sum_xy = np.asarray(X64.T.dot(y_arr)).ravel()

    cov_num = sum_xy - y_mean * sum_x
    ss_x = np.maximum(sum_x2 - (sum_x * sum_x) / n, 0.0)
    denom = np.sqrt(ss_x * ss_y)

    z = np.zeros(X_csr.shape[1], dtype=np.float64)
    valid = denom > 1e-12
    z[valid] = float(np.sqrt(n)) * (cov_num[valid] / denom[valid])
    return z


def apply_dosage_encoding(
    X_csr: sparse.csr_matrix,
    encoding: str = "additive_012",
) -> sparse.csr_matrix:
    """Convert raw dosage matrix to additive (0/1/2) or dominant (0/1) float32 sparse CSR."""
    if not sparse.isspmatrix_csr(X_csr):
        X_csr = X_csr.tocsr()
    if encoding == "additive_012":
        return X_csr.astype(np.float32, copy=False)
    if encoding == "dominant_01":
        out = (X_csr > 0).astype(np.float32)
        out.eliminate_zeros()
        return out
    raise ValueError(f"Unsupported Stage 1 dosage encoding: {encoding!r}")


def apply_sparse_transform(X_csr: sparse.csr_matrix, transform: str = "raw") -> sparse.csr_matrix:
    """Apply ``raw`` or ``log1p`` transform strictly to nonzero entries of a sparse CSR matrix."""
    if not sparse.isspmatrix_csr(X_csr):
        X_csr = X_csr.tocsr()
    out = X_csr.astype(np.float32, copy=True)
    if transform == "raw":
        return out
    if transform == "log1p":
        out.data = np.log1p(np.maximum(out.data, 0.0)).astype(np.float32)
        return out
    raise ValueError(f"Unsupported sparse transform: {transform!r}")


def rank_variants_train_fold(
    X_train_csr: sparse.csr_matrix,
    y_train: np.ndarray,
    method: str = "train_fold_gwas_p",
    seed: int = 20261128,
) -> np.ndarray:
    """Rank feature column indices strictly inside a training fold (most informative first)."""
    if method == "train_fold_gwas_p":
        z = sparse_trend_zscores(X_train_csr, y_train)
        return np.argsort(-np.abs(z), kind="mergesort")

    if method == "l1_screen":
        import warnings
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler(with_mean=False)
        X_scaled = scaler.fit_transform(X_train_csr.astype(np.float32, copy=False))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            clf = LogisticRegression(
                penalty="l1",
                solver="saga",
                C=0.1,
                class_weight="balanced",
                max_iter=200,
                tol=1e-3,
                random_state=seed,
            )
            clf.fit(X_scaled, y_train)
        weights = np.abs(clf.coef_.ravel())
        tie_break = np.abs(sparse_trend_zscores(X_train_csr, y_train))
        return np.lexsort((-tie_break, -weights))

    raise ValueError(f"Unsupported Stage 1 screening method: {method!r}")


def rank_features_train_fold(
    X_train_csr: sparse.csr_matrix,
    y_train: np.ndarray,
    method: str = "train_fold_gwas_p",
    seed: int = 20261128,
) -> np.ndarray:
    """Alias for fold-internal ranking across Stages 1–3 sparse matrices."""
    return rank_variants_train_fold(X_train_csr, y_train, method=method, seed=seed)


class Stage0Preprocessor:
    """Leak-free preprocessor for Stage 0 demographic, ancestry PC, and EHR covariates."""

    def __init__(self, n_pcs: int = 16, include_ehr_utilization: bool = True) -> None:
        self.n_pcs = int(n_pcs)
        self.include_ehr_utilization = bool(include_ehr_utilization)
        self.numeric_cols: list[str] = []
        self.log1p_cols: set[str] = {"n_visits", "n_conditions"}
        self.feature_names_: list[str] = []
        self._imputer = None
        self._scaler = None
        self._ohe = None

    def _resolve_numeric_cols(self, df: Any) -> list[str]:
        cols = ["age_years"] + [f"pc_{i}" for i in range(1, self.n_pcs + 1)]
        if self.include_ehr_utilization:
            for ehr_col in ("n_visits", "n_conditions", "ehr_span_years"):
                if ehr_col in df.columns:
                    cols.append(ehr_col)
        return [c for c in cols if c in df.columns]

    def _extract_numeric(self, df: Any) -> np.ndarray:
        arr = df[self.numeric_cols].to_numpy(dtype=np.float64, copy=True)
        for idx, col in enumerate(self.numeric_cols):
            if col in self.log1p_cols:
                col_vals = arr[:, idx]
                valid = ~np.isnan(col_vals)
                col_vals[valid] = np.log1p(np.maximum(col_vals[valid], 0.0))
        return arr

    def fit(self, df: Any) -> "Stage0Preprocessor":
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        self.numeric_cols = self._resolve_numeric_cols(df)
        num = self._extract_numeric(df)
        self._imputer = SimpleImputer(strategy="median")
        self._scaler = StandardScaler()
        num_imp = self._imputer.fit_transform(num)
        self._scaler.fit(num_imp)

        sex_vals = df[["sex_at_birth"]].fillna("Unknown").astype(str)
        try:
            self._ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            self._ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        self._ohe.fit(sex_vals)
        sex_names = [f"sex_{cat}" for cat in self._ohe.categories_[0]]
        self.feature_names_ = list(self.numeric_cols) + sex_names
        return self

    def transform(self, df: Any) -> np.ndarray:
        assert self._imputer is not None and self._scaler is not None and self._ohe is not None
        num = self._extract_numeric(df)
        num_scaled = self._scaler.transform(self._imputer.transform(num))
        sex_vals = df[["sex_at_birth"]].fillna("Unknown").astype(str)
        sex_ohe = self._ohe.transform(sex_vals)
        return np.hstack([num_scaled, sex_ohe]).astype(np.float32)

    def fit_transform(self, df: Any) -> np.ndarray:
        return self.fit(df).transform(df)


def _align_csr_to_person_ids(
    X_raw: sparse.csr_matrix,
    samples_df: Any,
    person_ids: list[str] | np.ndarray,
    source_name: str,
) -> sparse.csr_matrix:
    id_col = "person_id" if "person_id" in samples_df.columns else "sample_id"
    sample_index = {str(pid): idx for idx, pid in enumerate(samples_df[id_col].astype(str))}
    row_order: list[int] = []
    missing: list[str] = []
    for pid in person_ids:
        key = str(pid)
        if key not in sample_index:
            missing.append(key)
        else:
            row_order.append(sample_index[key])
    if missing:
        raise KeyError(
            f"{len(missing)} manifest participant(s) missing from {source_name} "
            f"(first missing: {missing[0]!r})."
        )
    return X_raw[row_order]


def load_stage1_dosages(
    acaf_dir: str | Path,
    ld_r2: float,
    person_ids: list[str] | np.ndarray,
) -> tuple[sparse.csr_matrix, Any, dict[int, np.ndarray] | None]:
    """Load Stage 1 sparse ACAF dosages, variant table, and optional per-outer-fold candidate masks."""
    import pandas as pd

    base = Path(acaf_dir)
    r2_tag = f"{ld_r2:g}".replace(".", "p")
    npz_path = base / f"acaf_dosages_r2_{r2_tag}.npz"
    var_path = base / f"acaf_variants_r2_{r2_tag}.parquet"
    samp_path = base / "acaf_samples.parquet"
    cand_path = base / f"acaf_fold_candidates_r2_{r2_tag}.parquet"

    X_raw = sparse.load_npz(npz_path).tocsr()
    variants_df = pd.read_parquet(var_path)
    samples_df = pd.read_parquet(samp_path)
    X_aligned = _align_csr_to_person_ids(X_raw, samples_df, person_ids, str(samp_path))

    fold_candidates: dict[int, np.ndarray] | None = None
    if cand_path.exists():
        cand_df = pd.read_parquet(cand_path)
        fold_candidates = {}
        for fold_val, grp in cand_df.groupby("outer_fold"):
            ordered = grp.sort_values("rank")["var_col_idx"].to_numpy(dtype=np.int64)
            fold_candidates[int(fold_val)] = ordered

    return X_aligned, variants_df, fold_candidates


def load_stage2_gene_matrix(
    stage2_dir: str | Path,
    consequence_scope: str,
    aggregation: str,
    transform: str,
    person_ids: list[str] | np.ndarray,
) -> tuple[sparse.csr_matrix, list[str], dict[int, np.ndarray] | None]:
    """Load pre-aggregated Stage 2 gene-level sparse matrix, align rows, and load fold masks."""
    import pandas as pd

    base = Path(stage2_dir)
    npz_path = base / f"stage2_{consequence_scope}_{aggregation}.npz"
    genes_path = base / "stage2_genes.parquet"
    samp_path = base / "stage2_samples.parquet"
    cand_path = base / "stage2_fold_candidates.parquet"

    X_raw = sparse.load_npz(npz_path).tocsr()
    genes_df = pd.read_parquet(genes_path)
    samples_df = pd.read_parquet(samp_path)
    X_aligned = _align_csr_to_person_ids(X_raw, samples_df, person_ids, str(samp_path))
    X_tx = apply_sparse_transform(X_aligned, transform=transform)
    gene_names = [f"{g}_{consequence_scope}_{aggregation}" for g in genes_df["gene"].astype(str)]

    fold_candidates: dict[int, np.ndarray] | None = None
    if cand_path.exists():
        cand_df = pd.read_parquet(cand_path)
        if "scope" in cand_df.columns:
            scoped = cand_df[cand_df["scope"].astype(str) == str(consequence_scope)]
            if not scoped.empty:
                cand_df = scoped
        fold_candidates = {}
        for fold_val, grp in cand_df.groupby("outer_fold"):
            ordered = grp.sort_values("rank")["gene_col_idx"].to_numpy(dtype=np.int64)
            fold_candidates[int(fold_val)] = ordered

    return X_tx, gene_names, fold_candidates


def _af_tag(max_af: float) -> str:
    return f"{max_af:g}".replace(".", "p")


def load_stage3_rare_burdens(
    stage3_dir: str | Path,
    max_af: float,
    functional_mask: str,
    missense_threshold: str,
    weighting: str,
    person_ids: list[str] | np.ndarray,
) -> tuple[sparse.csr_matrix, list[str]]:
    """Load pre-aggregated Stage 3 rare-variant gene burden matrix and combine functional masks."""
    import pandas as pd

    base = Path(stage3_dir)
    af_s = _af_tag(float(max_af))
    genes_df = pd.read_parquet(base / "stage3_genes.parquet")
    samples_df = pd.read_parquet(base / "stage3_samples.parquet")
    genes = genes_df["gene"].astype(str).tolist()

    plof_path = base / f"stage3_plof_af_{af_s}_{weighting}.npz"
    X_plof = _align_csr_to_person_ids(
        sparse.load_npz(plof_path).tocsr(), samples_df, person_ids, str(base / "stage3_samples.parquet")
    ).astype(np.float32, copy=False)

    if functional_mask == "plof_only":
        return X_plof, [f"{g}_plof" for g in genes]

    mis_path = base / f"stage3_missense_{missense_threshold}_af_{af_s}_{weighting}.npz"
    X_mis = _align_csr_to_person_ids(
        sparse.load_npz(mis_path).tocsr(), samples_df, person_ids, str(base / "stage3_samples.parquet")
    ).astype(np.float32, copy=False)

    if functional_mask == "plof_plus_damaging_missense":
        return (X_plof + X_mis).tocsr(), [f"{g}_plof_or_{missense_threshold}" for g in genes]
    if functional_mask == "separate_plof_and_missense_cols":
        X_comb = sparse.hstack([X_plof, X_mis], format="csr")
        names = [f"{g}_plof" for g in genes] + [f"{g}_{missense_threshold}" for g in genes]
        return X_comb, names

    raise ValueError(f"Unsupported Stage 3 functional_mask: {functional_mask!r}")
