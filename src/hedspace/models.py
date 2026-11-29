"""Unified training, prediction, calibration, and importance extraction across 4 model families."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from hedspace.metrics import _average_precision_numpy


def _resolve_pos_weight(y_train: np.ndarray, mode: str) -> float:
    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int(len(y_train) - n_pos))
    ratio = n_neg / n_pos
    if mode == "none":
        return 1.0
    if mode == "sqrt":
        return float(math.sqrt(ratio))
    if mode == "balanced":
        return float(ratio)
    raise ValueError(f"Unsupported pos_weight mode: {mode!r}")


def _to_sparse_or_dense(X: np.ndarray | sparse.spmatrix) -> np.ndarray | sparse.csr_matrix:
    if sparse.issparse(X):
        return X.tocsr().astype(np.float32, copy=False)
    return np.asarray(X, dtype=np.float32)


class _XGBBoosterWrapper:
    """Picklable scikit-learn-like wrapper around ``xgboost.Booster`` using fast ``xgb.DMatrix``."""

    def __init__(self, booster: Any, best_iteration: int | None, nthread: int) -> None:
        self.booster = booster
        self.best_iteration = best_iteration
        self.nthread = int(nthread)

    def predict_proba(self, X: np.ndarray | sparse.spmatrix) -> np.ndarray:
        import xgboost as xgb

        dmat = xgb.DMatrix(_to_sparse_or_dense(X), nthread=self.nthread)
        if self.best_iteration is not None:
            p = self.booster.predict(dmat, iteration_range=(0, int(self.best_iteration) + 1))
        else:
            p = self.booster.predict(dmat)
        p = np.asarray(p, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


def _train_mlp(
    X_tr: np.ndarray | sparse.spmatrix,
    y_tr: np.ndarray,
    X_val: np.ndarray | sparse.spmatrix | None,
    y_val: np.ndarray | None,
    hparams: dict[str, Any],
    seed: int,
) -> tuple[Any, np.ndarray]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    in_dim = X_tr.shape[1]
    hidden_dims = tuple(hparams.get("hidden_dims", (128, 64)))
    dropout = float(hparams.get("dropout", 0.3))
    weight_decay = float(hparams.get("weight_decay", 1e-3))
    lr = float(hparams.get("learning_rate", 3e-4))
    batch_size = int(hparams.get("batch_size", 1024))
    max_epochs = int(hparams.get("max_epochs", 40))
    pos_weight_val = _resolve_pos_weight(y_tr, str(hparams.get("pos_weight_mode", "sqrt")))

    class TabularMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            prev = in_dim
            for h in hidden_dims:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.LayerNorm(h))
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout))
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    )

    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    n_samples = X_tr.shape[0]
    steps_per_epoch = min(max(1, math.ceil(n_samples / batch_size)), 80)

    best_score = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience = 4
    stale = 0

    for _epoch in range(max_epochs):
        model.train()
        # Positive-aware mini-batching guarantees each batch sees positives under ~0.2% prevalence
        perm_neg = np_rng.permutation(neg_idx)[: steps_per_epoch * batch_size]
        neg_chunks = np.array_split(perm_neg, steps_per_epoch)
        n_pos_per_batch = max(1, min(len(pos_idx), max(4, batch_size // 64)))

        for chunk in neg_chunks:
            if len(chunk) == 0:
                continue
            pos_sample = np_rng.choice(pos_idx, size=n_pos_per_batch, replace=len(pos_idx) < n_pos_per_batch)
            batch_idx = np.concatenate([chunk, pos_sample])
            np_rng.shuffle(batch_idx)
            xb_raw = X_tr[batch_idx]
            xb_np = xb_raw.toarray() if sparse.issparse(xb_raw) else xb_raw
            xb = torch.from_numpy(np.asarray(xb_np, dtype=np.float32)).to(device)
            yb = torch.from_numpy(y_tr[batch_idx].astype(np.float32)).to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        if X_val is not None and y_val is not None and len(y_val) > 0:
            val_probs = predict_mlp(model, X_val, batch_size=2048, device=device)
            score = _average_precision_numpy(y_val, val_probs)
            if score > best_score + 1e-6:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

    if X_val is not None and y_val is not None:
        model.load_state_dict(best_state)
    model.eval()

    first_linear = next(m for m in model.net if isinstance(m, nn.Linear))
    importance = np.abs(first_linear.weight.detach().cpu().numpy()).mean(axis=0)
    return {"pytorch_model": model, "in_dim": in_dim, "hidden_dims": hidden_dims, "dropout": dropout}, importance


def predict_mlp(
    model_obj: Any,
    X: np.ndarray | sparse.spmatrix,
    batch_size: int = 2048,
    device: Any = None,
) -> np.ndarray:
    import torch

    model = model_obj["pytorch_model"] if isinstance(model_obj, dict) else model_obj
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    probs: list[np.ndarray] = []
    n = X.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            xb_raw = X[start:end]
            xb_np = xb_raw.toarray() if sparse.issparse(xb_raw) else xb_raw
            xb = torch.from_numpy(np.asarray(xb_np, dtype=np.float32)).to(device)
            p = torch.sigmoid(model(xb)).detach().cpu().numpy()
            probs.append(p)
    return np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)


def fit_and_predict(
    model_name: str,
    hparams: dict[str, Any],
    X_train: np.ndarray | sparse.spmatrix,
    y_train: np.ndarray,
    X_eval: np.ndarray | sparse.spmatrix,
    X_val: np.ndarray | sparse.spmatrix | None = None,
    y_val: np.ndarray | None = None,
    seed: int = 20261128,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Fit a classifier on ``X_train`` and return ``(model_obj, eval_probs, feature_importances)``."""
    X_tr = _to_sparse_or_dense(X_train)
    X_ev = _to_sparse_or_dense(X_eval)
    X_va = _to_sparse_or_dense(X_val) if X_val is not None else None
    y_tr = np.asarray(y_train, dtype=np.int64)

    if model_name == "logistic_regression":
        import warnings
        from sklearn.linear_model import LogisticRegression, SGDClassifier

        penalty = str(hparams.get("penalty", "l2"))
        C = float(hparams.get("C", 1.0))
        class_weight = hparams.get("class_weight")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", UserWarning)
            if penalty == "l2":
                clf = LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=300,
                    tol=1e-3,
                    random_state=seed,
                )
            elif penalty in ("l1", "elasticnet"):
                alpha = 1.0 / max(1.0, C * max(1, X_tr.shape[0]))
                sgd_kwargs: dict[str, Any] = {
                    "loss": "log_loss",
                    "penalty": penalty,
                    "alpha": alpha,
                    "class_weight": class_weight,
                    "max_iter": 30,
                    "tol": 1e-3,
                    "random_state": seed,
                }
                if penalty == "elasticnet":
                    sgd_kwargs["l1_ratio"] = float(hparams.get("l1_ratio", 0.5))
                clf = SGDClassifier(**sgd_kwargs)
            else:
                raise ValueError(f"Unsupported logistic_regression penalty: {penalty!r}")
            clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_ev)[:, 1]
        imp = np.abs(clf.coef_.ravel())
        return clf, probs, imp

    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        clf = RandomForestClassifier(
            n_estimators=int(hparams.get("n_estimators", 200)),
            max_depth=hparams.get("max_depth"),
            min_samples_leaf=int(hparams.get("min_samples_leaf", 5)),
            max_features=hparams.get("max_features", "sqrt"),
            class_weight=hparams.get("class_weight"),
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_ev)[:, 1]
        imp = np.asarray(clf.feature_importances_, dtype=np.float64)
        return clf, probs, imp

    if model_name == "xgboost":
        import xgboost as xgb

        spw = _resolve_pos_weight(y_tr, str(hparams.get("scale_pos_weight_mode", "sqrt")))
        nthread = max(1, min(16, os.cpu_count() or 8))
        n_estimators = int(hparams.get("n_estimators", 500))
        dtrain = xgb.DMatrix(X_tr, label=y_tr, nthread=nthread)
        evals: list[tuple[Any, str]] = []
        if X_va is not None and y_val is not None:
            dval = xgb.DMatrix(X_va, label=np.asarray(y_val, dtype=np.int64), nthread=nthread)
            evals.append((dval, "val"))

        params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "max_bin": 64,
            "max_depth": int(hparams.get("max_depth", 4)),
            "eta": float(hparams.get("learning_rate", 0.05)),
            "min_child_weight": float(hparams.get("min_child_weight", 10)),
            "subsample": float(hparams.get("subsample", 0.8)),
            "colsample_bytree": float(hparams.get("colsample_bytree", 0.6)),
            "lambda": float(hparams.get("reg_lambda", 1.0)),
            "alpha": float(hparams.get("reg_alpha", 0.0)),
            "scale_pos_weight": spw,
            "nthread": nthread,
            "seed": int(seed),
        }
        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=n_estimators,
            evals=evals,
            early_stopping_rounds=(15 if evals else None),
            verbose_eval=False,
        )
        best_iter = getattr(booster, "best_iteration", None) if evals else None
        wrapper = _XGBBoosterWrapper(booster, best_iter, nthread=nthread)
        probs = wrapper.predict_proba(X_ev)[:, 1]

        imp = np.zeros(X_tr.shape[1], dtype=np.float64)
        for feat_k, score_v in booster.get_score(importance_type="gain").items():
            if feat_k.startswith("f") and feat_k[1:].isdigit():
                f_idx = int(feat_k[1:])
                if 0 <= f_idx < imp.shape[0]:
                    imp[f_idx] = float(score_v)
        total_imp = float(imp.sum())
        if total_imp > 0.0:
            imp /= total_imp
        return wrapper, probs, imp

    if model_name == "mlp":
        model_obj, imp = _train_mlp(X_tr, y_tr, X_va, y_val, hparams, seed)
        probs = predict_mlp(model_obj, X_ev)
        return model_obj, probs, imp

    raise ValueError(f"Unsupported model_name: {model_name!r}")


def fit_calibrator(method: str, val_probs: np.ndarray, y_val: np.ndarray) -> Any:
    """Fit post-hoc probability calibrator strictly on inner validation predictions."""
    if method == "none":
        return None
    p = np.clip(np.asarray(val_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_val, dtype=np.int64)
    if method == "platt":
        from sklearn.linear_model import LogisticRegression

        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(logits, y)
        return ("platt", lr)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p, y)
        return ("isotonic", iso)
    raise ValueError(f"Unsupported calibration method: {method!r}")


def apply_calibrator(calibrator: Any, probs: np.ndarray) -> np.ndarray:
    """Apply fitted calibrator to raw model probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if calibrator is None:
        return p
    kind, obj = calibrator
    if kind == "platt":
        logits = np.log(p / (1.0 - p)).reshape(-1, 1)
        return obj.predict_proba(logits)[:, 1]
    if kind == "isotonic":
        return np.asarray(obj.predict(p), dtype=np.float64)
    raise ValueError(f"Unknown calibrator kind: {kind!r}")


def save_model_artifact(model_name: str, model_obj: Any, run_dir: Path) -> Path:
    """Serialize trained model locally (Workbench/GCS only; never committed to Git)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if model_name == "mlp":
        import torch

        out = run_dir / "model.pt"
        torch.save(
            {
                "state_dict": model_obj["pytorch_model"].state_dict(),
                "in_dim": model_obj["in_dim"],
                "hidden_dims": model_obj["hidden_dims"],
                "dropout": model_obj["dropout"],
            },
            out,
        )
        return out

    import joblib

    out = run_dir / "model.joblib"
    joblib.dump(model_obj, out, compress=3)
    return out
