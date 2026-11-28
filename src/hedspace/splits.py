"""Stratified outer/inner cross-validation splitting with persisted assignments."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from hedspace.constants import AOU_MIN_CELL_SIZE


def build_stratification_labels(
    y: np.ndarray | list[int],
    ancestry: list[str] | np.ndarray | None,
    n_splits: int = 5,
) -> np.ndarray:
    """Combine binary label and ancestry group, merging strata smaller than ``n_splits``."""
    y_arr = np.asarray(y, dtype=np.int64)
    if ancestry is None:
        return y_arr.astype(str)

    anc_arr = [str(a) if a is not None and str(a) != "nan" else "UNKNOWN" for a in ancestry]
    raw = [f"{int(label)}_{anc}" for label, anc in zip(y_arr, anc_arr)]
    counts = Counter(raw)

    merged = [
        lbl if counts[lbl] >= n_splits else f"{int(label)}_OTHER"
        for lbl, label in zip(raw, y_arr)
    ]
    merged_counts = Counter(merged)
    final = [
        lbl if merged_counts[lbl] >= n_splits else str(int(label))
        for lbl, label in zip(merged, y_arr)
    ]
    return np.asarray(final, dtype=object)


def create_or_load_splits(
    manifest_df: Any,
    splits_path: str | Path,
    n_outer: int = 5,
    n_inner: int = 3,
    seed: int = 20261128,
    id_col: str = "person_id",
    label_col: str = "label",
    ancestry_col: str = "ancestry_pred",
) -> Any:
    """Create deterministic frozen outer/inner splits or load and validate existing splits."""
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    path = Path(splits_path)
    if not manifest_df[id_col].is_unique:
        raise ValueError(f"Manifest '{id_col}' column must be unique.")

    if path.exists():
        splits = pd.read_parquet(path)
        if not splits[id_col].is_unique:
            raise ValueError(f"Saved splits '{id_col}' column is not unique.")
        expected_ids = set(manifest_df[id_col].astype(str))
        loaded_ids = set(splits[id_col].astype(str))
        if expected_ids != loaded_ids:
            raise ValueError(
                "Existing splits do not match manifest IDs "
                f"(manifest={len(expected_ids)}, splits={len(loaded_ids)})."
            )
        return splits

    y = manifest_df[label_col].to_numpy(dtype=np.int64)
    anc = manifest_df[ancestry_col].tolist() if ancestry_col in manifest_df.columns else None
    outer_strata = build_stratification_labels(y, anc, n_splits=n_outer)

    outer_skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    outer_fold = np.full(len(manifest_df), -1, dtype=np.int32)
    for fold_idx, (_, test_idx) in enumerate(outer_skf.split(np.zeros(len(y)), outer_strata)):
        outer_fold[test_idx] = fold_idx

    total_pos = int(y.sum())
    if total_pos >= AOU_MIN_CELL_SIZE * n_outer:
        for fold_idx in range(n_outer):
            fold_pos = int(y[outer_fold == fold_idx].sum())
            if fold_pos < AOU_MIN_CELL_SIZE:
                raise ValueError(
                    f"Outer fold {fold_idx} has only {fold_pos} cases (< {AOU_MIN_CELL_SIZE})."
                )

    splits = pd.DataFrame(
        {
            id_col: manifest_df[id_col].astype(str).to_numpy(),
            "outer_fold": outer_fold,
        }
    )

    for fold_idx in range(n_outer):
        train_mask = outer_fold != fold_idx
        train_pos = np.where(train_mask)[0]
        y_tr = y[train_pos]
        anc_tr = [anc[i] for i in train_pos] if anc is not None else None
        inner_strata = build_stratification_labels(y_tr, anc_tr, n_splits=n_inner)
        inner_skf = StratifiedKFold(
            n_splits=n_inner, shuffle=True, random_state=seed + 100 + fold_idx
        )
        inner_col = np.full(len(manifest_df), -1, dtype=np.int32)
        for in_idx, (_, val_rel_idx) in enumerate(inner_skf.split(np.zeros(len(y_tr)), inner_strata)):
            inner_col[train_pos[val_rel_idx]] = in_idx
        splits[f"inner_fold_in_outer_{fold_idx}"] = inner_col

    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(path, index=False)
    return splits
