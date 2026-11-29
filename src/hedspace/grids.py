"""Representation and model hyperparameter grids across Stages 0–3."""

from __future__ import annotations

import itertools
from typing import Any


def _cartesian(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not space:
        return [{}]
    keys = list(space.keys())
    vals = [space[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def _dedup_stage3_configs(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse redundant missense_threshold variants when functional_mask == 'plof_only'."""
    seen: set[tuple[Any, ...]] = set()
    out: list[dict[str, Any]] = []
    for cfg in configs:
        norm = dict(cfg)
        if norm.get("functional_mask") == "plof_only":
            norm["missense_threshold"] = "none"
        key = tuple(sorted(norm.items()))
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def get_representation_grid(stage: int | float | str, preset: str = "coarse") -> list[dict[str, Any]]:
    """Return list of representation parameter dicts for Stage 0, 0.5, 1, 2, or 3."""
    s_val = float(stage)
    if abs(s_val - 0.0) < 1e-6:
        if preset == "smoke":
            return [{"n_pcs": 10, "include_ehr_utilization": False}]
        if preset in ("coarse", "compact"):
            return _cartesian(
                {"n_pcs": [5, 16], "include_ehr_utilization": [False]}
            )
        if preset == "full":
            return _cartesian(
                {"n_pcs": [5, 10, 16], "include_ehr_utilization": [False]}
            )
        raise ValueError(f"Unknown grid preset: {preset!r}")

    if abs(s_val - 0.5) < 1e-6:
        if preset == "smoke":
            return [{"n_pcs": 10, "include_ehr_utilization": True}]
        if preset in ("coarse", "compact"):
            return _cartesian(
                {"n_pcs": [5, 16], "include_ehr_utilization": [True]}
            )
        if preset == "full":
            return _cartesian(
                {"n_pcs": [5, 10, 16], "include_ehr_utilization": [True]}
            )
        raise ValueError(f"Unknown grid preset: {preset!r}")

    stage = int(round(s_val))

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
            s1_grid = _cartesian(
                {
                    "ld_r2": [0.1, 0.2],
                    "screening_method": ["train_fold_gwas_p"],
                    "n_variants": [100, 500, 2000],
                    "encoding": ["additive_012"],
                }
            )
            s1_grid.append(
                {
                    "ld_r2": 0.1,
                    "screening_method": "train_fold_gwas_p",
                    "n_variants": 500,
                    "encoding": "dominant_01",
                }
            )
            return s1_grid
        if preset == "compact":
            return _cartesian(
                {
                    "ld_r2": [0.1, 0.2],
                    "screening_method": ["train_fold_gwas_p"],
                    "n_variants": [10, 25, 50, 100],
                    "encoding": ["additive_012"],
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

    if stage == 2:
        if preset == "smoke":
            return [
                {
                    "consequence_scope": "all_coding",
                    "aggregation": "dosage_sum",
                    "top_k_genes": 500,
                    "transform": "log1p",
                },
                {
                    "consequence_scope": "nonsynonymous_plus_lof",
                    "aggregation": "binary_carrier",
                    "top_k_genes": 500,
                    "transform": "raw",
                },
            ]
        if preset == "coarse":
            return _cartesian(
                {
                    "consequence_scope": ["all_coding", "nonsynonymous_plus_lof"],
                    "aggregation": ["dosage_sum", "binary_carrier"],
                    "top_k_genes": [500, 2000],
                    "transform": ["log1p"],
                }
            )
        if preset == "compact":
            return _cartesian(
                {
                    "consequence_scope": ["all_coding", "nonsynonymous_plus_lof"],
                    "aggregation": ["dosage_sum", "binary_carrier"],
                    "top_k_genes": [10, 25, 50, 100],
                    "transform": ["log1p"],
                }
            )
        if preset == "full":
            return _cartesian(
                {
                    "consequence_scope": ["all_coding", "nonsynonymous_plus_lof"],
                    "aggregation": ["dosage_sum", "variant_count", "binary_carrier"],
                    "top_k_genes": [500, 2000, 5000, "all"],
                    "transform": ["raw", "log1p"],
                }
            )
        raise ValueError(f"Unknown grid preset: {preset!r}")

    if stage == 3:
        if preset == "smoke":
            return [
                {
                    "max_af": 0.01,
                    "functional_mask": "plof_only",
                    "missense_threshold": "none",
                    "weighting": "unweighted_count",
                    "top_k_genes": "all",
                },
                {
                    "max_af": 0.01,
                    "functional_mask": "plof_plus_damaging_missense",
                    "missense_threshold": "revel_0p7",
                    "weighting": "unweighted_count",
                    "top_k_genes": 500,
                },
            ]
        if preset == "coarse":
            raw = _cartesian(
                {
                    "max_af": [0.01, 0.001, 0.0001],
                    "functional_mask": [
                        "plof_only",
                        "plof_plus_damaging_missense",
                    ],
                    "missense_threshold": ["revel_0p7"],
                    "weighting": ["unweighted_count", "inverse_af_weighted"],
                    "top_k_genes": [500],
                }
            )
            raw.extend(
                _cartesian(
                    {
                        "max_af": [0.01, 0.001],
                        "functional_mask": [
                            "plof_only",
                            "plof_plus_damaging_missense",
                        ],
                        "missense_threshold": ["revel_0p7"],
                        "weighting": ["inverse_af_weighted"],
                        "top_k_genes": [2000],
                    }
                )
            )
            return _dedup_stage3_configs(raw)
        if preset == "compact":
            return _dedup_stage3_configs(
                _cartesian(
                    {
                        "max_af": [0.01, 0.001, 0.0001],
                        "functional_mask": [
                            "plof_only",
                            "plof_plus_damaging_missense",
                        ],
                        "missense_threshold": ["revel_0p7"],
                        "weighting": ["inverse_af_weighted"],
                        "top_k_genes": [10, 25, 50, 100],
                    }
                )
            )
        if preset == "full":
            raw = _cartesian(
                {
                    "max_af": [0.01, 0.001, 0.0001],
                    "functional_mask": [
                        "plof_only",
                        "plof_plus_damaging_missense",
                        "separate_plof_and_missense_cols",
                    ],
                    "missense_threshold": ["revel_0p5", "revel_0p7", "revel_0p5_or_spliceai"],
                    "weighting": ["unweighted_count", "inverse_af_weighted", "pathogenicity_weighted"],
                    "top_k_genes": [500, 2000, "all"],
                }
            )
            return _dedup_stage3_configs(raw)
        raise ValueError(f"Unknown grid preset: {preset!r}")

    raise ValueError(f"Unsupported stage={stage!r} (expected 0, 1, 2, or 3).")


def get_model_grid(model_name: str, preset: str = "coarse") -> list[dict[str, Any]]:
    """Return list of model hyperparameter dicts for a classifier family."""
    if preset == "compact":
        preset = "coarse"
    if model_name == "logistic_regression":
        if preset == "smoke":
            return [{"penalty": "l2", "C": 0.1, "l1_ratio": None, "class_weight": "balanced"}]
        if preset == "coarse":
            return [
                {"penalty": "l2", "C": 0.01, "l1_ratio": None, "class_weight": "balanced"},
                {"penalty": "l2", "C": 0.1, "l1_ratio": None, "class_weight": "balanced"},
                {"penalty": "l2", "C": 1.0, "l1_ratio": None, "class_weight": "balanced"},
                {"penalty": "l2", "C": 0.1, "l1_ratio": None, "class_weight": None},
                {"penalty": "l1", "C": 0.01, "l1_ratio": None, "class_weight": "balanced"},
                {"penalty": "l1", "C": 0.1, "l1_ratio": None, "class_weight": "balanced"},
                {"penalty": "elasticnet", "C": 0.1, "l1_ratio": 0.5, "class_weight": "balanced"},
            ]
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
                    "n_estimators": [100],
                    "max_depth": [6, 12, 20],
                    "min_samples_leaf": [20],
                    "max_features": ["sqrt"],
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
            return _cartesian(
                {
                    "max_depth": [3, 5],
                    "learning_rate": [0.1],
                    "min_child_weight": [10],
                    "subsample": [0.8],
                    "colsample_bytree": [0.2],
                    "reg_lambda": [5.0],
                    "reg_alpha": [0.0],
                    "scale_pos_weight_mode": ["none", "sqrt"],
                    "n_estimators": [150],
                }
            )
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
            # Narrowed fast MLP grid (4 configs); expand to 'full' later if promising
            return _cartesian(
                {
                    "hidden_dims": [(64,), (128, 64)],
                    "dropout": [0.3],
                    "weight_decay": [1e-3],
                    "learning_rate": [1e-3],
                    "pos_weight_mode": ["sqrt", "balanced"],
                    "batch_size": [2048],
                    "max_epochs": [20],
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
