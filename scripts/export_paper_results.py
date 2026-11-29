"""Phase 4: Export AoU-compliant aggregate tables and figures from outputs/ to results/."""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hedspace.compliance import check_dataframe_aou_compliance
from hedspace.metrics import expected_calibration_error, summarize_outer_folds


def _canonical_stage_and_mode(
    raw_stage: Any,
    feature_mode: Any,
    inc_ehr: Any = None,
) -> tuple[str, str]:
    """Map cached Stage 0/0.5/1/2/3 runs into unified Stage 0 (no-EHR) vs 0.5 (with-EHR) labels."""
    s_val = float(raw_stage)
    fmode = str(feature_mode or "")
    ehr_flag = str(inc_ehr).strip().lower() if inc_ehr is not None else ""
    if abs(s_val - 0.0) < 1e-6:
        if fmode == "no_ehr" or inc_ehr is False or ehr_flag == "false":
            return "0", "demographics_pcs_no_ehr"
        return "0.5", "demographics_pcs_plus_ehr"
    if abs(s_val - 0.5) < 1e-6:
        return "0.5", "demographics_pcs_plus_ehr"
    stage_s = str(int(round(s_val)))
    if fmode == "plus_stage0_no_ehr":
        return stage_s, "plus_stage0_no_ehr"
    if fmode in ("plus_stage0", "plus_stage0_5"):
        return stage_s, "plus_stage0.5_with_ehr"
    return stage_s, fmode


def export_paper_results(
    outputs_dir: str | Path = "outputs",
    results_dir: str | Path = "results",
    min_cell_size: int = 20,
    top_n_features: int = 30,
) -> dict[str, Path]:
    """Aggregate Workbench ``outputs/`` into AoU-compliant Git-tracked ``results/`` deliverables."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import precision_recall_curve, roc_curve

    out_root = Path(outputs_dir)
    res_root = Path(results_dir)
    tables_dir = res_root / "tables"
    figs_dir = res_root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    runs_dir = out_root / "runs"
    if not runs_dir.exists():
        raise FileNotFoundError(f"No runs directory found at {runs_dir}")

    grouped_metrics: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    grouped_oofs: dict[tuple[Any, ...], list[pd.DataFrame]] = {}
    grouped_imps: dict[tuple[Any, ...], list[pd.DataFrame]] = {}
    run_ids: list[str] = []

    for rdir in sorted(runs_dir.iterdir()):
        if not rdir.is_dir():
            continue
        cfg_p = rdir / "config.json"
        met_p = rdir / "metrics.json"
        if not (cfg_p.exists() and met_p.exists()):
            continue
        cfg = json.loads(cfg_p.read_text())
        met = json.loads(met_p.read_text())
        run_ids.append(rdir.name)
        best_rep = cfg.get("best_rep_params") or {}
        canon_stage, canon_mode = _canonical_stage_and_mode(
            cfg.get("stage", 0),
            cfg.get("feature_mode"),
            best_rep.get("include_ehr_utilization"),
        )
        key = (
            canon_stage,
            canon_mode,
            str(cfg.get("model")),
            str(cfg.get("grid_preset", "unknown")),
            bool(cfg.get("permutation_check", False)),
        )
        grouped_metrics.setdefault(key, []).append(met)
        oof_p = rdir / "oof_predictions.parquet"
        if oof_p.exists():
            grouped_oofs.setdefault(key, []).append(pd.read_parquet(oof_p))
        imp_p = rdir / "feature_importance.parquet"
        if imp_p.exists():
            grouped_imps.setdefault(key, []).append(pd.read_parquet(imp_p))

    if not grouped_metrics:
        raise ValueError(f"No completed run artifacts found under {runs_dir}")

    # 1. Stage x Model comparison table
    comp_rows: list[dict[str, Any]] = []
    stage0_baselines: dict[tuple[str, str], tuple[float, float]] = {}
    stage0_5_baselines: dict[tuple[str, str], tuple[float, float]] = {}

    metric_cols = (
        "pr_auc",
        "roc_auc",
        "brier",
        "ece",
        "f1",
        "precision",
        "recall",
        "largest_ancestry_pr_auc",
        "largest_ancestry_roc_auc",
        "matched_pr_auc",
        "matched_roc_auc",
    )

    sorted_items = sorted(
        grouped_metrics.items(),
        key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2], kv[0][3], kv[0][4]),
    )
    for key, m_list in sorted_items:
        stage, fmode, model_name, grid_preset, perm = key
        summ = summarize_outer_folds(m_list)
        min_fold_pos = min(int(m["n_pos"]) for m in m_list)
        min_fold_n = min(int(m["n_samples"]) for m in m_list)
        row: dict[str, Any] = {
            "stage": stage,
            "feature_mode": fmode,
            "model": model_name,
            "grid_preset": grid_preset,
            "permutation_check": perm,
            "n_outer_folds": len(m_list),
            "min_fold_n_pos": min_fold_pos,
            "min_fold_n_total": min_fold_n,
        }
        for metric_name in metric_cols:
            if metric_name in summ:
                row[f"{metric_name}_mean"] = summ[metric_name]["mean"]
                row[f"{metric_name}_ci95_low"] = summ[metric_name]["ci95_low"]
                row[f"{metric_name}_ci95_high"] = summ[metric_name]["ci95_high"]
        if stage == "0" and not perm:
            stage0_baselines[(str(model_name), str(grid_preset))] = (
                row.get("pr_auc_mean", float("nan")),
                row.get("roc_auc_mean", float("nan")),
            )
        elif stage == "0.5" and not perm:
            stage0_5_baselines[(str(model_name), str(grid_preset))] = (
                row.get("pr_auc_mean", float("nan")),
                row.get("roc_auc_mean", float("nan")),
            )
        comp_rows.append(row)

    def _baseline_val(table: dict[tuple[str, str], tuple[float, float]], row: Any, idx: int) -> float:
        if row["permutation_check"]:
            return float("nan")
        key_exact = (str(row["model"]), str(row["grid_preset"]))
        key_coarse = (str(row["model"]), "coarse")
        if key_exact in table:
            return table[key_exact][idx]
        if key_coarse in table:
            return table[key_coarse][idx]
        return float("nan")

    comp_df = pd.DataFrame(comp_rows)
    comp_df["delta_pr_auc_vs_stage0"] = [_baseline_val(stage0_baselines, r, 0) for _, r in comp_df.iterrows()]
    comp_df["delta_roc_auc_vs_stage0"] = [_baseline_val(stage0_baselines, r, 1) for _, r in comp_df.iterrows()]
    comp_df["delta_pr_auc_vs_stage0_5"] = [_baseline_val(stage0_5_baselines, r, 0) for _, r in comp_df.iterrows()]
    comp_df["delta_roc_auc_vs_stage0_5"] = [_baseline_val(stage0_5_baselines, r, 1) for _, r in comp_df.iterrows()]
    for col, src_fn in (
        ("delta_pr_auc_vs_stage0", lambda r: r["pr_auc_mean"]),
        ("delta_roc_auc_vs_stage0", lambda r: r["roc_auc_mean"]),
        ("delta_pr_auc_vs_stage0_5", lambda r: r["pr_auc_mean"]),
        ("delta_roc_auc_vs_stage0_5", lambda r: r["roc_auc_mean"]),
    ):
        comp_df[col] = [src_fn(r) - b if not np.isnan(b) else float("nan") for (_, r), b in zip(comp_df.iterrows(), comp_df[col])]

    check_dataframe_aou_compliance(
        comp_df,
        count_cols=["min_fold_n_pos", "min_fold_n_total"],
        min_cell_size=min_cell_size,
    )
    comp_csv = tables_dir / "stage_model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    exported: dict[str, Path] = {"stage_model_comparison": comp_csv}

    # 2. Grid-search summary table + per-stage representation sensitivity plots
    grid_parquet = out_root / "grid_search_results.parquet"
    if grid_parquet.exists():
        grid_df = pd.read_parquet(grid_parquet).copy()
        ehr_col = grid_df["rep_include_ehr_utilization"] if "rep_include_ehr_utilization" in grid_df.columns else [None] * len(grid_df)
        canon_pairs = [
            _canonical_stage_and_mode(st, fm, ehr)
            for st, fm, ehr in zip(grid_df["stage"], grid_df["feature_mode"], ehr_col)
        ]
        grid_df["stage"] = [p[0] for p in canon_pairs]
        grid_df["feature_mode"] = [p[1] for p in canon_pairs]
        group_cols = [
            c
            for c in grid_df.columns
            if c in {"stage", "feature_mode", "model", "grid_preset", "permutation_check"}
            or c.startswith("rep_")
            or c.startswith("hp_")
        ]
        gs_summary = (
            grid_df.groupby(group_cols, dropna=False)
            .agg(
                inner_pr_auc_mean=("inner_pr_auc_mean", "mean"),
                inner_pr_auc_std=("inner_pr_auc_mean", "std"),
                n_outer_folds_eval=("outer_fold", "nunique"),
            )
            .reset_index()
            .sort_values("inner_pr_auc_mean", ascending=False)
        )
        check_dataframe_aou_compliance(gs_summary, count_cols=[], min_cell_size=min_cell_size)
        gs_csv = tables_dir / "grid_search_summary.csv"
        gs_summary.to_csv(gs_csv, index=False)
        exported["grid_search_summary"] = gs_csv

        for stage_id, rep_col, fname, xlabel, title, log_x in (
            (1, "rep_n_variants", "stage1_n_variants_sensitivity.png", "Fold-Screened Variants (Stage 1)", "Stage 1 Sensitivity to Variant Count", True),
            (2, "rep_top_k_genes", "stage2_top_k_genes_sensitivity.png", "Top-K Genes (Stage 2)", "Stage 2 Sensitivity to Gene Count", False),
            (3, "rep_max_af", "stage3_max_af_sensitivity.png", "Max Allele Frequency Cutoff (Stage 3)", "Stage 3 Sensitivity to Rare-Variant AF Cutoff", True),
        ):
            if rep_col not in gs_summary.columns:
                continue
            sub = gs_summary[(gs_summary["stage"].astype(str) == str(stage_id)) & (~gs_summary["permutation_check"])].copy()
            if "grid_preset" in sub.columns and sub["grid_preset"].isin(["coarse", "compact"]).any():
                sub = sub[sub["grid_preset"].isin(["coarse", "compact"])]
            if sub.empty:
                continue
            sub["_x"] = sub[rep_col].astype(str)
            fig, ax = plt.subplots(figsize=(7, 4))
            for mname, grp in sub.groupby("model"):
                if log_x:
                    grp = grp.assign(_xnum=pd.to_numeric(grp["_x"], errors="coerce")).dropna(subset=["_xnum"])
                    if grp.empty:
                        continue
                    agg = grp.groupby("_xnum")["inner_pr_auc_mean"].max().sort_index()
                    ax.plot(agg.index, agg.values, marker="o", label=str(mname))
                else:
                    agg = grp.groupby("_x")["inner_pr_auc_mean"].max()
                    ordered_idx = sorted(agg.index, key=lambda s: (0, int(float(s))) if str(s).replace(".", "", 1).isdigit() else (1, str(s)))
                    agg = agg.reindex(ordered_idx)
                    ax.plot(range(len(agg)), agg.values, marker="o", label=str(mname))
                    ax.set_xticks(range(len(agg)))
                    ax.set_xticklabels(agg.index)
            if log_x:
                ax.set_xscale("log")
            ax.set(xlabel=xlabel, ylabel="Best Inner-CV PR-AUC", title=title)
            ax.legend()
            fig.tight_layout()
            out_fig = figs_dir / fname
            fig.savefig(out_fig, dpi=200)
            plt.close(fig)
            exported[fname.replace(".png", "")] = out_fig

    # 3. Top feature importance summary (aggregate importance only — no carrier counts)
    imp_rows: list[pd.DataFrame] = []
    for key, dfs in sorted(
        grouped_imps.items(),
        key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2], kv[0][3], kv[0][4]),
    ):
        stage, fmode, model_name, grid_preset, perm = key
        if perm:
            continue
        comb = pd.concat(dfs, ignore_index=True)
        agg = (
            comb.groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .head(top_n_features)
        )
        agg.insert(0, "grid_preset", str(grid_preset))
        agg.insert(0, "model", str(model_name))
        agg.insert(0, "feature_mode", str(fmode))
        agg.insert(0, "stage", stage)
        imp_rows.append(agg)

    if imp_rows:
        imp_summary = pd.concat(imp_rows, ignore_index=True)
        check_dataframe_aou_compliance(imp_summary, count_cols=[], min_cell_size=min_cell_size)
        imp_csv = tables_dir / "top_features_summary.csv"
        imp_summary.to_csv(imp_csv, index=False)
        exported["top_features_summary"] = imp_csv

    # 4. Mean interpolated PR & ROC curves + binned (>=20/bin) calibration curves
    non_perm_oofs = {k: v for k, v in grouped_oofs.items() if not k[4]}
    if any(k[3] == "coarse" for k in non_perm_oofs):
        non_perm_oofs = {k: v for k, v in non_perm_oofs.items() if k[3] == "coarse"}
    if non_perm_oofs:
        fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(11, 4.5))
        recall_grid = np.linspace(0.0, 1.0, 101)
        fpr_grid = np.linspace(0.0, 1.0, 101)

        cal_fig, cal_ax = plt.subplots(figsize=(5.5, 5))
        cal_ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")

        for (stage, fmode, model_name, grid_preset, _), fold_dfs in sorted(
            non_perm_oofs.items(),
            key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2], kv[0][3], kv[0][4]),
        ):
            label_str = f"S{stage} ({fmode}, {grid_preset}) {model_name}"
            pr_interp_list: list[np.ndarray] = []
            tpr_interp_list: list[np.ndarray] = []
            all_y: list[np.ndarray] = []
            all_p: list[np.ndarray] = []

            for fdf in fold_dfs:
                y_f = fdf["label"].to_numpy(dtype=np.int64)
                p_f = fdf["cal_prob"].to_numpy(dtype=np.float64)
                all_y.append(y_f)
                all_p.append(p_f)
                if y_f.sum() == 0 or (len(y_f) - y_f.sum()) == 0:
                    continue
                prec, rec, _ = precision_recall_curve(y_f, p_f)
                pr_interp_list.append(np.interp(recall_grid, rec[::-1], prec[::-1]))
                fpr, tpr, _ = roc_curve(y_f, p_f)
                tpr_interp_list.append(np.interp(fpr_grid, fpr, tpr))

            if pr_interp_list:
                pr_mat = np.vstack(pr_interp_list)
                pr_mean = pr_mat.mean(axis=0)
                pr_sd = pr_mat.std(axis=0)
                ax_pr.plot(recall_grid, pr_mean, label=label_str)
                ax_pr.fill_between(recall_grid, np.clip(pr_mean - pr_sd, 0, 1), np.clip(pr_mean + pr_sd, 0, 1), alpha=0.15)

                tpr_mat = np.vstack(tpr_interp_list)
                tpr_mean = tpr_mat.mean(axis=0)
                tpr_sd = tpr_mat.std(axis=0)
                ax_roc.plot(fpr_grid, tpr_mean, label=label_str)
                ax_roc.fill_between(fpr_grid, np.clip(tpr_mean - tpr_sd, 0, 1), np.clip(tpr_mean + tpr_sd, 0, 1), alpha=0.15)

            y_cat = np.concatenate(all_y)
            p_cat = np.concatenate(all_p)
            _, bins = expected_calibration_error(y_cat, p_cat, n_bins=10)
            valid_bins = [b for b in bins if b["count"] >= min_cell_size]
            if valid_bins:
                cal_ax.plot(
                    [b["mean_pred"] for b in valid_bins],
                    [b["emp_rate"] for b in valid_bins],
                    marker="o",
                    label=label_str,
                )

        ax_pr.set(xlabel="Recall", ylabel="Precision", title="Outer-Fold Mean PR Curve (±1 SD)")
        ax_pr.legend(fontsize=7)
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax_roc.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Outer-Fold Mean ROC Curve (±1 SD)")
        ax_roc.legend(fontsize=7)
        fig.tight_layout()
        pr_roc_fig = figs_dir / "pr_roc_curves.png"
        fig.savefig(pr_roc_fig, dpi=200)
        plt.close(fig)
        exported["pr_roc_curves"] = pr_roc_fig

        cal_ax.set(xlabel="Mean Predicted Probability", ylabel="Observed Event Rate", title="Binned Calibration (bins n>=20)")
        cal_ax.legend(fontsize=7)
        cal_fig.tight_layout()
        cal_path = figs_dir / "calibration_curves.png"
        cal_fig.savefig(cal_path, dpi=200)
        plt.close(cal_fig)
        exported["calibration_curves"] = cal_path

    # 5. Manifest summary
    manifest_md = res_root / "MANIFEST.md"
    lines = [
        "# Exported Paper Results (AoU-Compliant Aggregates)",
        "",
        f"- **Exported (UTC):** {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}",
        f"- **Minimum Cell Size Enforced:** `>= {min_cell_size}`",
        f"- **Source Runs Included:** {len(run_ids)}",
        "",
        "## Files",
    ]
    for name, path in exported.items():
        lines.append(f"- `{name}`: `{path.relative_to(res_root)}`")
    manifest_md.write_text("\n".join(lines) + "\n")
    exported["manifest"] = manifest_md
    return exported


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--min-cell-size", type=int, default=20)
    parser.add_argument("--top-n-features", type=int, default=30)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    exported = export_paper_results(
        outputs_dir=args.outputs_dir,
        results_dir=args.results_dir,
        min_cell_size=args.min_cell_size,
        top_n_features=args.top_n_features,
    )
    print(f"Exported {len(exported)} AoU-compliant result artifact(s) to {args.results_dir}/")


if __name__ == "__main__":
    main()
