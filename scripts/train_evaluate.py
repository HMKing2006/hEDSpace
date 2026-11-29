"""Phase 3: Leak-free nested CV grid search and evaluation for Stages 0–3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.cache import ArtifactStore, make_run_id
from hedspace.grids import get_model_grid, get_representation_grid
from hedspace.metrics import compute_binary_metrics, select_optimal_threshold, summarize_outer_folds
from hedspace.models import apply_calibrator, fit_and_predict, fit_calibrator, save_model_artifact
from hedspace.screening import (
    Stage0Preprocessor,
    apply_dosage_encoding,
    load_stage1_dosages,
    load_stage2_gene_matrix,
    load_stage3_rare_burdens,
    rank_features_train_fold,
    rank_variants_train_fold,
)
from hedspace.splits import create_or_load_splits

ALL_MODELS = ("logistic_regression", "random_forest", "xgboost", "mlp")


def _build_features_for_split(
    stage: int | float,
    feature_mode: str,
    rep_params: dict[str, Any],
    manifest_df: Any,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    y_train: np.ndarray,
    outer_fold: int,
    acaf_cache: dict[float, tuple[sparse.csr_matrix, Any, dict[int, np.ndarray] | None]],
    stage2_cache: dict[tuple[str, str, str], tuple[sparse.csr_matrix, list[str], dict[int, np.ndarray] | None]],
    stage3_cache: dict[tuple[float, str, str, str], tuple[sparse.csr_matrix, list[str]]],
    rank_cache: dict[tuple[Any, ...], np.ndarray],
    rank_cache_key_prefix: tuple[Any, ...],
    seed: int,
) -> tuple[np.ndarray | sparse.csr_matrix, np.ndarray | sparse.csr_matrix, list[str]]:
    """Build strictly fold-fitted design matrices (X_train, X_eval, feature_names)."""
    X_s0_tr = None
    X_s0_ev = None
    s0_names: list[str] = []

    if stage in (0, 0.5) or feature_mode in ("plus_stage0", "plus_stage0_no_ehr", "plus_stage0_5"):
        if stage == 0 or feature_mode in ("no_ehr", "plus_stage0_no_ehr"):
            include_ehr = False
        elif stage == 0.5 or feature_mode == "plus_stage0_5":
            include_ehr = True
        else:
            include_ehr = bool(rep_params.get("include_ehr_utilization", True))
        prep = Stage0Preprocessor(
            n_pcs=int(rep_params.get("n_pcs", 16)),
            include_ehr_utilization=include_ehr,
        )
        X_s0_tr = prep.fit_transform(manifest_df.iloc[train_idx])
        X_s0_ev = prep.transform(manifest_df.iloc[eval_idx])
        s0_names = list(prep.feature_names_)

    if stage in (0, 0.5):
        assert X_s0_tr is not None and X_s0_ev is not None
        return X_s0_tr, X_s0_ev, s0_names

    if stage == 1:
        ld_r2 = float(rep_params["ld_r2"])
        encoding = str(rep_params["encoding"])
        method = str(rep_params["screening_method"])
        n_variants = int(rep_params["n_variants"])

        X_full_csr, variants_df, fold_cands = acaf_cache[ld_r2]
        cand_cols = fold_cands[outer_fold] if (fold_cands is not None and outer_fold in fold_cands) else None

        X_sub_tr = X_full_csr[train_idx][:, cand_cols] if cand_cols is not None else X_full_csr[train_idx]
        X_sub_ev = X_full_csr[eval_idx][:, cand_cols] if cand_cols is not None else X_full_csr[eval_idx]

        X_enc_tr = apply_dosage_encoding(X_sub_tr, encoding=encoding)
        X_enc_ev = apply_dosage_encoding(X_sub_ev, encoding=encoding)

        r_key = rank_cache_key_prefix + ("s1", ld_r2, encoding, method)
        if r_key not in rank_cache:
            rank_cache[r_key] = rank_variants_train_fold(X_enc_tr, y_train, method=method, seed=seed)
        ranked_local = rank_cache[r_key]
        k = min(n_variants, len(ranked_local))
        sel_local = ranked_local[:k]

        X_gen_tr = X_enc_tr[:, sel_local]
        X_gen_ev = X_enc_ev[:, sel_local]
        orig_cols = cand_cols[sel_local] if cand_cols is not None else sel_local

        if "rsid" in variants_df.columns:
            gen_names = [
                str(r) if r and str(r) != "nan" else f"{c}:{p}"
                for r, c, p in zip(
                    variants_df.iloc[orig_cols]["rsid"],
                    variants_df.iloc[orig_cols]["contig"],
                    variants_df.iloc[orig_cols]["position"],
                )
            ]
        else:
            gen_names = [f"var_{idx}" for idx in orig_cols]

    elif stage == 2:
        key2 = (
            str(rep_params["consequence_scope"]),
            str(rep_params["aggregation"]),
            str(rep_params["transform"]),
        )
        X_full, all_names, fold_cands = stage2_cache[key2]
        cand_cols = fold_cands[outer_fold] if (fold_cands is not None and outer_fold in fold_cands) else None
        X_tr_raw = X_full[train_idx][:, cand_cols] if cand_cols is not None else X_full[train_idx]
        X_ev_raw = X_full[eval_idx][:, cand_cols] if cand_cols is not None else X_full[eval_idx]
        cand_names = [all_names[i] for i in cand_cols] if cand_cols is not None else list(all_names)
        top_k = rep_params["top_k_genes"]
        if top_k == "all" or int(top_k) >= X_tr_raw.shape[1]:
            X_gen_tr, X_gen_ev, gen_names = X_tr_raw, X_ev_raw, cand_names
        else:
            r_key = rank_cache_key_prefix + ("s2", *key2)
            if r_key not in rank_cache:
                rank_cache[r_key] = rank_features_train_fold(X_tr_raw, y_train, method="train_fold_gwas_p", seed=seed)
            sel = rank_cache[r_key][: int(top_k)]
            X_gen_tr = X_tr_raw[:, sel]
            X_gen_ev = X_ev_raw[:, sel]
            gen_names = [cand_names[i] for i in sel]

    elif stage == 3:
        key3 = (
            float(rep_params["max_af"]),
            str(rep_params["functional_mask"]),
            str(rep_params["missense_threshold"]),
            str(rep_params["weighting"]),
        )
        X_full, all_names = stage3_cache[key3]
        X_tr_raw = X_full[train_idx]
        X_ev_raw = X_full[eval_idx]
        top_k = rep_params["top_k_genes"]
        if top_k == "all" or int(top_k) >= X_tr_raw.shape[1]:
            X_gen_tr, X_gen_ev, gen_names = X_tr_raw, X_ev_raw, list(all_names)
        else:
            r_key = rank_cache_key_prefix + ("s3", *key3)
            if r_key not in rank_cache:
                rank_cache[r_key] = rank_features_train_fold(X_tr_raw, y_train, method="train_fold_gwas_p", seed=seed)
            sel = rank_cache[r_key][: int(top_k)]
            X_gen_tr = X_tr_raw[:, sel]
            X_gen_ev = X_ev_raw[:, sel]
            gen_names = [all_names[i] for i in sel]
    else:
        raise ValueError(f"Unsupported stage={stage!r}")

    if feature_mode in ("plus_stage0", "plus_stage0_no_ehr", "plus_stage0_5"):
        assert X_s0_tr is not None and X_s0_ev is not None
        X_tr = sparse.hstack([sparse.csr_matrix(X_s0_tr), X_gen_tr], format="csr")
        X_ev = sparse.hstack([sparse.csr_matrix(X_s0_ev), X_gen_ev], format="csr")
        return X_tr, X_ev, s0_names + gen_names

    return X_gen_tr, X_gen_ev, gen_names


def _stratified_val_split(y: np.ndarray, val_frac: float = 0.15, seed: int = 20261128) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    sub_tr, sub_val = next(splitter.split(np.zeros(len(y)), y))
    return sub_tr, sub_val


def run_training_pipeline(
    stage: int | float,
    feature_mode: str,
    model_names: list[str],
    grid_preset: str,
    manifest_path: str | Path,
    splits_path: str | Path,
    acaf_dir: str | Path | None = None,
    stage2_dir: str | Path | None = None,
    stage3_dir: str | Path | None = None,
    matched_manifest_path: str | Path | None = None,
    out_dir: str | Path = "outputs",
    gcs_prefix: str | None = None,
    calibrate_method: str = "platt",
    skip_existing: bool = True,
    permutation_check: bool = False,
    search_mode: str = "auto",
    inner_folds: int | None = None,
    seed: int = 20261128,
) -> dict[str, Any]:
    """Execute nested CV grid search across outer folds and persist resumable artifacts."""
    import pandas as pd

    eff_search_mode = ("factorized" if grid_preset in ("coarse", "compact") else "cartesian") if search_mode == "auto" else search_mode
    eff_inner_folds = (1 if grid_preset in ("coarse", "compact") else 3) if inner_folds is None else int(inner_folds)
    if eff_search_mode not in ("factorized", "cartesian"):
        raise ValueError(f"Unsupported search_mode: {eff_search_mode!r}")
    if eff_inner_folds < 1:
        raise ValueError(f"inner_folds must be >= 1, got {eff_inner_folds}")

    manifest_df = pd.read_parquet(manifest_path)
    manifest_df["person_id"] = manifest_df["person_id"].astype(str)
    splits_df = create_or_load_splits(manifest_df, splits_path, seed=seed)

    splits_aligned = manifest_df[["person_id"]].merge(splits_df, on="person_id", how="left")
    y_all = manifest_df["label"].to_numpy(dtype=np.int64)
    person_ids = manifest_df["person_id"].to_numpy()

    matched_ids: set[str] | None = None
    if matched_manifest_path and Path(matched_manifest_path).exists():
        m_df = pd.read_parquet(matched_manifest_path, columns=["person_id"])
        matched_ids = set(m_df["person_id"].astype(str))

    rep_grid = get_representation_grid(stage, preset=grid_preset)
    acaf_cache: dict[float, tuple[sparse.csr_matrix, Any, dict[int, np.ndarray] | None]] = {}
    stage2_cache: dict[tuple[str, str, str], tuple[sparse.csr_matrix, list[str], dict[int, np.ndarray] | None]] = {}
    stage3_cache: dict[tuple[float, str, str, str], tuple[sparse.csr_matrix, list[str]]] = {}

    if stage == 1:
        if not acaf_dir:
            raise ValueError("--acaf-dir is required for Stage 1.")
        for r2 in sorted({float(r["ld_r2"]) for r in rep_grid}):
            acaf_cache[r2] = load_stage1_dosages(acaf_dir, r2, person_ids)
    elif stage == 2:
        if not stage2_dir:
            raise ValueError("--stage2-dir is required for Stage 2.")
        for r in rep_grid:
            key2 = (str(r["consequence_scope"]), str(r["aggregation"]), str(r["transform"]))
            if key2 not in stage2_cache:
                stage2_cache[key2] = load_stage2_gene_matrix(stage2_dir, *key2, person_ids)
    elif stage == 3:
        if not stage3_dir:
            raise ValueError("--stage3-dir is required for Stage 3.")
        for r in rep_grid:
            key3 = (
                float(r["max_af"]),
                str(r["functional_mask"]),
                str(r["missense_threshold"]),
                str(r["weighting"]),
            )
            if key3 not in stage3_cache:
                stage3_cache[key3] = load_stage3_rare_burdens(stage3_dir, *key3, person_ids)

    store = ArtifactStore(out_dir, gcs_prefix=gcs_prefix)
    grid_rows: list[dict[str, Any]] = []
    registry_path = Path(out_dir) / "grid_search_results.parquet"
    if registry_path.exists():
        existing_grid_df = pd.read_parquet(registry_path)
        grid_rows.extend(existing_grid_df.to_dict(orient="records"))

    n_outer = int(splits_aligned["outer_fold"].max()) + 1
    rank_cache: dict[tuple[Any, ...], np.ndarray] = {}
    all_summaries: dict[str, Any] = {}

    for model_name in model_names:
        model_grid = get_model_grid(model_name, preset=grid_preset)
        outer_metrics_list: list[dict[str, Any]] = []

        for outer_fold in range(n_outer):
            outer_test_mask = (splits_aligned["outer_fold"] == outer_fold).to_numpy()
            outer_train_mask = ~outer_test_mask
            outer_train_idx = np.where(outer_train_mask)[0]
            outer_test_idx = np.where(outer_test_mask)[0]

            run_identity = {
                "stage": stage,
                "feature_mode": feature_mode,
                "model": model_name,
                "outer_fold": outer_fold,
                "grid_preset": grid_preset,
                "search_mode": eff_search_mode,
                "inner_folds": eff_inner_folds,
                "calibrate": calibrate_method,
                "permutation_check": permutation_check,
                "seed": seed,
            }
            run_id = make_run_id(run_identity)

            if skip_existing and store.run_exists(run_id):
                cached_m = store.load_json(run_id, "metrics.json")
                outer_metrics_list.append(cached_m)
                print(
                    f"[SKIP] {run_id} already cached (PR-AUC={cached_m.get('pr_auc', float('nan')):.4f})",
                    flush=True,
                )
                continue

            inner_col = splits_aligned[f"inner_fold_in_outer_{outer_fold}"].to_numpy()
            avail_inner = int(inner_col[outer_train_idx].max()) + 1
            n_in_use = min(eff_inner_folds, avail_inner)

            y_outer_train_full = y_all[outer_train_idx].copy()
            if permutation_check:
                rng = np.random.default_rng(seed + outer_fold)
                y_outer_train_full = rng.permutation(y_outer_train_full)

            def _eval_inner_pair(rep_p: dict[str, Any], hp_p: dict[str, Any]) -> float:
                inner_scores: list[float] = []
                for in_fold in range(n_in_use):
                    in_val_mask_rel = inner_col[outer_train_idx] == in_fold
                    in_tr_idx = outer_train_idx[~in_val_mask_rel]
                    in_val_idx = outer_train_idx[in_val_mask_rel]
                    y_in_tr = y_outer_train_full[~in_val_mask_rel]
                    y_in_val = y_outer_train_full[in_val_mask_rel]

                    X_in_tr, X_in_val, _ = _build_features_for_split(
                        stage=stage,
                        feature_mode=feature_mode,
                        rep_params=rep_p,
                        manifest_df=manifest_df,
                        train_idx=in_tr_idx,
                        eval_idx=in_val_idx,
                        y_train=y_in_tr,
                        outer_fold=outer_fold,
                        acaf_cache=acaf_cache,
                        stage2_cache=stage2_cache,
                        stage3_cache=stage3_cache,
                        rank_cache=rank_cache,
                        rank_cache_key_prefix=("inner", outer_fold, in_fold, permutation_check),
                        seed=seed,
                    )
                    _, val_probs, _ = fit_and_predict(
                        model_name=model_name,
                        hparams=hp_p,
                        X_train=X_in_tr,
                        y_train=y_in_tr,
                        X_eval=X_in_val,
                        X_val=X_in_val,
                        y_val=y_in_val,
                        seed=seed + outer_fold,
                    )
                    m_in = compute_binary_metrics(y_in_val, val_probs)
                    inner_scores.append(m_in["pr_auc"])

                mean_inner_pr = float(np.mean(inner_scores))
                grid_rows.append(
                    {
                        "run_id": run_id,
                        "stage": stage,
                        "feature_mode": feature_mode,
                        "model": model_name,
                        "outer_fold": outer_fold,
                        "grid_preset": grid_preset,
                        "search_mode": eff_search_mode,
                        "inner_folds": n_in_use,
                        "permutation_check": permutation_check,
                        "inner_pr_auc_mean": mean_inner_pr,
                        "inner_pr_auc_std": float(np.std(inner_scores)),
                        **{f"rep_{k}": str(v) for k, v in rep_p.items()},
                        **{f"hp_{k}": str(v) for k, v in hp_p.items()},
                    }
                )
                return mean_inner_pr

            best_score = -1.0
            best_rep: dict[str, Any] = rep_grid[0]
            best_hp: dict[str, Any] = model_grid[0]

            if eff_search_mode == "cartesian":
                for rep_params in rep_grid:
                    for hparams in model_grid:
                        sc = _eval_inner_pair(rep_params, hparams)
                        if sc > best_score:
                            best_score = sc
                            best_rep = rep_params
                            best_hp = hparams
            else:
                # Factorized search: Pass 1 selects best representation, Pass 2 tunes model hparams
                base_hp = model_grid[0]
                for rep_params in rep_grid:
                    sc = _eval_inner_pair(rep_params, base_hp)
                    if sc > best_score:
                        best_score = sc
                        best_rep = rep_params
                for hparams in model_grid:
                    sc = _eval_inner_pair(best_rep, hparams)
                    if sc > best_score:
                        best_score = sc
                        best_hp = hparams

            sub_tr_rel, sub_cal_rel = _stratified_val_split(y_outer_train_full, val_frac=0.15, seed=seed + outer_fold)
            fit_idx = outer_train_idx[sub_tr_rel]
            cal_idx = outer_train_idx[sub_cal_rel]
            y_fit = y_outer_train_full[sub_tr_rel]
            y_cal = y_outer_train_full[sub_cal_rel]

            X_fit, X_cal, feat_names = _build_features_for_split(
                stage=stage,
                feature_mode=feature_mode,
                rep_params=best_rep,
                manifest_df=manifest_df,
                train_idx=fit_idx,
                eval_idx=cal_idx,
                y_train=y_fit,
                outer_fold=outer_fold,
                acaf_cache=acaf_cache,
                stage2_cache=stage2_cache,
                stage3_cache=stage3_cache,
                rank_cache=rank_cache,
                rank_cache_key_prefix=("outer_fit", outer_fold, permutation_check),
                seed=seed,
            )
            _, X_test, _ = _build_features_for_split(
                stage=stage,
                feature_mode=feature_mode,
                rep_params=best_rep,
                manifest_df=manifest_df,
                train_idx=fit_idx,
                eval_idx=outer_test_idx,
                y_train=y_fit,
                outer_fold=outer_fold,
                acaf_cache=acaf_cache,
                stage2_cache=stage2_cache,
                stage3_cache=stage3_cache,
                rank_cache=rank_cache,
                rank_cache_key_prefix=("outer_fit", outer_fold, permutation_check),
                seed=seed,
            )

            model_obj, raw_cal_probs, feat_imp = fit_and_predict(
                model_name=model_name,
                hparams=best_hp,
                X_train=X_fit,
                y_train=y_fit,
                X_eval=X_cal,
                X_val=X_cal,
                y_val=y_cal,
                seed=seed + outer_fold,
            )
            if model_name == "mlp":
                from hedspace.models import predict_mlp

                raw_test_probs = predict_mlp(model_obj, X_test)
            else:
                raw_test_probs = model_obj.predict_proba(X_test)[:, 1]

            calibrator = fit_calibrator(calibrate_method, raw_cal_probs, y_cal)
            cal_probs = apply_calibrator(calibrator, raw_cal_probs)
            test_probs = apply_calibrator(calibrator, raw_test_probs)
            threshold = select_optimal_threshold(y_cal, cal_probs, metric="f1")

            y_test = y_all[outer_test_idx]
            fold_m = compute_binary_metrics(y_test, test_probs, threshold=threshold)
            fold_m["outer_fold"] = outer_fold
            fold_m["best_inner_pr_auc"] = best_score

            if "ancestry_pred" in manifest_df.columns:
                test_anc = manifest_df.iloc[outer_test_idx]["ancestry_pred"].astype(str).to_numpy()
                largest_anc = manifest_df["ancestry_pred"].astype(str).value_counts().idxmax()
                anc_mask = test_anc == largest_anc
                if int(y_test[anc_mask].sum()) > 0:
                    anc_m = compute_binary_metrics(y_test[anc_mask], test_probs[anc_mask], threshold=threshold)
                    fold_m["largest_ancestry"] = str(largest_anc)
                    fold_m["largest_ancestry_pr_auc"] = anc_m["pr_auc"]
                    fold_m["largest_ancestry_roc_auc"] = anc_m["roc_auc"]

            if matched_ids is not None:
                m_mask = np.array([pid in matched_ids for pid in person_ids[outer_test_idx]], dtype=bool)
                if int(y_test[m_mask].sum()) > 0 and int((1 - y_test[m_mask]).sum()) > 0:
                    mm = compute_binary_metrics(y_test[m_mask], test_probs[m_mask], threshold=threshold)
                    fold_m["matched_pr_auc"] = mm["pr_auc"]
                    fold_m["matched_roc_auc"] = mm["roc_auc"]

            full_cfg = {**run_identity, "best_rep_params": best_rep, "best_model_hparams": best_hp}
            store.save_json(run_id, "config.json", full_cfg)
            store.save_json(run_id, "metrics.json", fold_m)

            oof_df = pd.DataFrame(
                {
                    "person_id": person_ids[outer_test_idx],
                    "outer_fold": outer_fold,
                    "label": y_test,
                    "raw_prob": raw_test_probs,
                    "cal_prob": test_probs,
                }
            )
            store.save_parquet(run_id, "oof_predictions.parquet", oof_df)

            imp_df = pd.DataFrame(
                {"feature": feat_names, "importance": np.asarray(feat_imp, dtype=np.float64)}
            ).sort_values("importance", ascending=False)
            store.save_parquet(run_id, "feature_importance.parquet", imp_df)

            model_path = save_model_artifact(model_name, model_obj, store.run_dir(run_id))
            store.upload_file(model_path, f"runs/{run_id}/{model_path.name}")

            outer_metrics_list.append(fold_m)
            print(
                f"[DONE] {run_id}: PR-AUC={fold_m['pr_auc']:.4f}, "
                f"ROC-AUC={fold_m['roc_auc']:.4f}, F1={fold_m['f1']:.4f}",
                flush=True,
            )

        all_summaries[model_name] = summarize_outer_folds(outer_metrics_list)

    if grid_rows:
        grid_df = pd.DataFrame(grid_rows)
        store.save_root_parquet("grid_search_results.parquet", grid_df)

    return all_summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["0", "0.5", "1", "2", "3"])
    parser.add_argument(
        "--feature-mode",
        default="plus_stage0",
        choices=["standalone", "no_ehr", "plus_stage0", "plus_stage0_no_ehr", "plus_stage0_5"],
    )
    parser.add_argument("--model", default="all", choices=[*ALL_MODELS, "all"])
    parser.add_argument("--grid-preset", default="coarse", choices=["smoke", "coarse", "compact", "full"])
    parser.add_argument("--manifest", default="data/manifest_natural_prevalence.parquet")
    parser.add_argument("--splits", default="data/cv_splits_v1.parquet")
    parser.add_argument("--acaf-dir", default="data/stage1_acaf")
    parser.add_argument("--stage2-dir", default="data/exome_matrices/stage2")
    parser.add_argument("--stage3-dir", default="data/exome_matrices/stage3")
    parser.add_argument("--matched-manifest", default="data/manifest_matched.parquet")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--gcs-prefix", default=None)
    parser.add_argument("--calibrate", default="platt", choices=["none", "platt", "isotonic"])
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--permutation-check", action="store_true")
    parser.add_argument("--search-mode", default="auto", choices=["auto", "factorized", "cartesian"])
    parser.add_argument("--inner-folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    stage_val: int | float = 0.5 if str(args.stage) == "0.5" else int(args.stage)
    models = list(ALL_MODELS) if args.model == "all" else [args.model]
    if stage_val == 0:
        mode = "no_ehr"
    elif stage_val == 0.5:
        mode = "with_ehr"
    else:
        mode = args.feature_mode
    summaries = run_training_pipeline(
        stage=stage_val,
        feature_mode=mode,
        model_names=models,
        grid_preset=args.grid_preset,
        manifest_path=args.manifest,
        splits_path=args.splits,
        acaf_dir=args.acaf_dir,
        stage2_dir=args.stage2_dir,
        stage3_dir=args.stage3_dir,
        matched_manifest_path=args.matched_manifest,
        out_dir=args.out_dir,
        gcs_prefix=args.gcs_prefix,
        calibrate_method=args.calibrate,
        skip_existing=args.skip_existing,
        permutation_check=args.permutation_check,
        search_mode=args.search_mode,
        inner_folds=args.inner_folds,
        seed=args.seed,
    )
    for model_name, summ in summaries.items():
        pr = summ.get("pr_auc", {})
        roc = summ.get("roc_auc", {})
        print(
            f"Summary stage={args.stage} ({mode}) {model_name}: "
            f"PR-AUC={pr.get('mean', float('nan')):.4f} [{pr.get('ci95_low', float('nan')):.4f}, {pr.get('ci95_high', float('nan')):.4f}] | "
            f"ROC-AUC={roc.get('mean', float('nan')):.4f}"
        )


if __name__ == "__main__":
    main()
