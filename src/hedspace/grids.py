"""Representation and model hyperparameter grids for Stage 0 and Stage 1."""

from __future__ import annotations

import itertools
from typing import Any


def _cartesian(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not space:
        return [{}]
    keys = list(space.keys())
    vals = [space[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def get_representation_grid(stage: int, preset: str = "coarse") -> list[dict[str, Any]]:
    """Return list of representation parameter dicts for Stage 0 or Stage 1."""
    if stage == 0:
        if preset == "smoke":
            return [{"n_pcs": 10, "include_ehr_utilization": True}]
        if preset == "coarse":
            return _cartesian(
                {"n_pcs": [5, 16], "include_ehr_utilization": [False, True]}
            )
        if preset == "full":
            return _cartesian(
                {"n_pcs": [5, 10, 16], "include_ehr_utilization": [False, True]}
            )
        raise ValueError(f"Unknown grid preset: {preset!r}")

    if stage == 1:
        if preset == "smoke":
            return [
                {
                    "ld_r2": 0.1,
                    "screening_method": "train_fold_gwas_p",
                    "n_variants": 100,
                    "encoding": "additive_012",
                },
                {
                    "ld_r2": 0.1,
                    "screening_method": "train_fold_gwas_p",
                    "n_variants": 500,
                    "encoding": "additive_012",
                },
            ]
        if preset == "coarse":
            return _cartesian(
                {
                    "ld_r2": [0.1, 0.2],
                    "screening_method": ["train_fold_gwas_p"],
                    "n_variants": [100, 500, 2000, 5000],
                    "encoding": ["additive_012", "dominant_01"],
                }
            )
        if preset == "full":
            return _cartesian(
                {
                    "ld_r2": [0.1, 0.2],
                    "screening_method": ["train_fold_gwas_p", "l1_screen"],
                    "n_variants": [100, 500, 2000, 5000, 10000],
                    "encoding": ["additive_012", "dominant_01"],
                }
            )
        raise ValueError(f"Unknown grid preset: {preset!r}")

    raise ValueError(f"Stage {stage} grid is not yet implemented (supported: 0, 1).")


def get_model_grid(model_name: str, preset: str = "coarse") -> list[dict[str, Any]]:
    """Return list of model hyperparameter dicts for a classifier family."""
    if model_name == "logistic_regression":
        if preset == "smoke":
            return [{"penalty": "l2", "C": 0.1, "l1_ratio": None, "class_weight": "balanced"}]
        if preset == "coarse":
            grid = _cartesian(
                {
                    "penalty": ["l2", "l1"],
                    "C": [1e-3, 1e-2, 1e-1, 1.0],
                    "l1_ratio": [None],
                    "class_weight": [None, "balanced"],
                }
            )
            grid.extend(
                _cartesian(
                    {
                        "penalty": ["elasticnet"],
                        "C": [1e-2, 1e-1, 1.0],
                        "l1_ratio": [0.5],
                        "class_weight": ["balanced"],
                    }
                )
            )
            return grid
        if preset == "full":
            grid = _cartesian(
                {
                    "penalty": ["l2", "l1"],
                    "C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                    "l1_ratio": [None],
                    "class_weight": [None, "balanced"],
                }
            )
            grid.extend(
                _cartesian(
                    {
                        "penalty": ["elasticnet"],
                        "C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
                        "l1_ratio": [0.2, 0.5, 0.8],
                        "class_weight": [None, "balanced"],
                    }
                )
            )
            return grid

    if model_name == "random_forest":
        if preset == "smoke":
            return [
                {
                    "n_estimators": 20,
                    "max_depth": 6,
                    "min_samples_leaf": 5,
                    "max_features": "sqrt",
                    "class_weight": "balanced",
                }
            ]
        if preset == "coarse":
            return _cartesian(
                {
                    "n_estimators": [200],
                    "max_depth": [6, 12, None],
                    "min_samples_leaf": [5, 20],
                    "max_features": ["sqrt", 0.2],
                    "class_weight": [None, "balanced_subsample"],
                }
            )
        if preset == "full":
            return _cartesian(
                {
                    "n_estimators": [200, 500],
                    "max_depth": [6, 12, 20, None],
                    "min_samples_leaf": [5, 20, 50],
                    "max_features": ["sqrt", 0.05, 0.2],
                    "class_weight": [None, "balanced", "balanced_subsample"],
                }
            )

    if model_name == "xgboost":
        if preset == "smoke":
            return [
                {
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "min_child_weight": 5,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 1.0,
                    "reg_alpha": 0.0,
                    "scale_pos_weight_mode": "sqrt",
                    "n_estimators": 50,
                }
            ]
        if preset == "coarse":
            reg_pairs = [(1.0, 0.0), (10.0, 1.0)]
            base = _cartesian(
                {
                    "max_depth": [3, 5],
                    "learning_rate": [0.05, 0.1],
                    "min_child_weight": [5, 20],
                    "subsample": [0.8],
                    "colsample_bytree": [0.3, 0.6],
                    "scale_pos_weight_mode": ["none", "sqrt", "balanced"],
                    "n_estimators": [1000],
                }
            )
            out: list[dict[str, Any]] = []
            for row in base:
                for lam, alp in reg_pairs:
                    item = dict(row)
                    item["reg_lambda"] = lam
                    item["reg_alpha"] = alp
                    out.append(item)
            return out
        if preset == "full":
            reg_pairs = [(1.0, 0.0), (10.0, 1.0), (50.0, 5.0)]
            base = _cartesian(
                {
                    "max_depth": [3, 5, 7],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "min_child_weight": [5, 20, 50],
                    "subsample": [0.7, 0.9],
                    "colsample_bytree": [0.3, 0.6, 1.0],
                    "scale_pos_weight_mode": ["none", "sqrt", "balanced"],
                    "n_estimators": [1000],
                }
            )
            out = []
            for row in base:
                for lam, alp in reg_pairs:
                    item = dict(row)
                    item["reg_lambda"] = lam
                    item["reg_alpha"] = alp
                    out.append(item)
            return out

    if model_name == "mlp":
        if preset == "smoke":
            return [
                {
                    "hidden_dims": (32,),
                    "dropout": 0.2,
                    "weight_decay": 1e-3,
                    "learning_rate": 1e-3,
                    "pos_weight_mode": "sqrt",
                    "batch_size": 128,
                    "max_epochs": 10,
                }
            ]
        if preset == "coarse":
            return _cartesian(
                {
                    "hidden_dims": [(64,), (128, 64)],
                    "dropout": [0.3, 0.5],
                    "weight_decay": [1e-4, 1e-3],
                    "learning_rate": [3e-4, 1e-3],
                    "pos_weight_mode": ["none", "sqrt", "balanced"],
                    "batch_size": [1024],
                    "max_epochs": [40],
                }
            )
        if preset == "full":
            return _cartesian(
                {
                    "hidden_dims": [(64,), (128, 64), (256, 128, 64)],
                    "dropout": [0.2, 0.4, 0.6],
                    "weight_decay": [1e-4, 1e-3, 1e-2],
                    "learning_rate": [1e-4, 3e-4, 1e-3],
                    "pos_weight_mode": ["none", "sqrt", "balanced"],
                    "batch_size": [512, 2048],
                    "max_epochs": [60],
                }
            )

    raise ValueError(f"Unknown model_name={model_name!r} or preset={preset!r}")
