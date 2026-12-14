"""Generate publication-grade Bioinformatics figures for the hEDSpace paper."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def make_fig1() -> None:
    df = pd.read_csv(REPO / "results/tables/stage_model_comparison.csv")
    emb = pd.read_csv(REPO / "results/tables/variant_embedding_separation.csv")

    def row(stage, mode, model, preset="coarse", perm=False):
        m = df[
            (pd.to_numeric(df["stage"], errors="coerce") == float(stage))
            & (df["feature_mode"] == mode)
            & (df["model"] == model)
            & (df["grid_preset"] == preset)
            & (df["permutation_check"] == perm)
        ]
        if len(m) == 0:
            raise KeyError((stage, mode, model, preset, perm))
        return m.iloc[0]

    # Panel A entries (ordered top-to-bottom visually, so reversed for barh/errorbar)
    entries_a = [
        ("Stage 0.5 (with EHR) · LR", row("0.5", "demographics_pcs_plus_ehr", "logistic_regression", "coarse"), "#D55E00"),
        ("Stage 0.5 (with EHR) · MLP", row("0.5", "demographics_pcs_plus_ehr", "mlp", "coarse"), "#E69F00"),
        ("Stage 0 (no EHR) · LR", row("0", "demographics_pcs_no_ehr", "logistic_regression", "coarse"), "#1B4F72"),
        ("Stage 0 (no EHR) · MLP", row("0", "demographics_pcs_no_ehr", "mlp", "coarse"), "#2E86C1"),
        ("Stage 1 + S0 (coarse) · LR", row("1", "plus_stage0_no_ehr", "logistic_regression", "coarse"), "#7F8C8D"),
        ("Stage 1 + S0 (compact) · LR", row("1", "plus_stage0_no_ehr", "logistic_regression", "compact"), "#117864"),
        ("Stage 2 + S0 (coarse) · MLP", row("2", "plus_stage0_no_ehr", "mlp", "coarse"), "#7F8C8D"),
        ("Stage 2 + S0 (compact) · MLP", row("2", "plus_stage0_no_ehr", "mlp", "compact"), "#117864"),
        ("Stage 3 + S0 (coarse) · MLP", row("3", "plus_stage0_no_ehr", "mlp", "coarse"), "#7F8C8D"),
        ("Stage 3 + S0 (compact) · MLP", row("3", "plus_stage0_no_ehr", "mlp", "compact"), "#117864"),
        ("Stage 0 Label Perm. · LR", row("0", "demographics_pcs_no_ehr", "logistic_regression", "coarse", perm=True), "#999999"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.08, 1.15]})

    y_pos = np.arange(len(entries_a))[::-1]
    for idx, (label, r, col) in enumerate(entries_a):
        y = y_pos[idx]
        mean = float(r["pr_auc_mean"])
        lo = max(0.0005, float(r["pr_auc_ci95_low"]))
        hi = float(r["pr_auc_ci95_high"])
        ax1.errorbar(
            mean, y, xerr=[[mean - lo], [hi - mean]],
            fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5.5, zorder=3
        )
        ax1.text(hi * 1.07, y, f"{mean:.4f}", va="center", ha="left", fontsize=7.2, color="#222222")

    ax1.axvline(555 / 485104, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
    ax1.text(555 / 485104 * 1.06, 0.25, "Chance (0.00114)", fontsize=7.0, color="#555555", va="bottom")
    ax1.set_xscale("log")
    ax1.set_xlim(0.0006, 0.14)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries_a])
    ax1.set_xlabel("5-Fold Outer PR-AUC (Log Scale, 95% CI)")
    ax1.set_title("A. Pre-SV Staged Benchmark (N = 485,104)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Annotate EHR confounding gap in open space below Stage 0.5 MLP
    ax1.annotate(
        ">6× lift from\nEHR utilization",
        xy=(0.0475, y_pos[0] - 0.15), xytext=(0.047, y_pos[3] - 0.25),
        arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.1),
        fontsize=7.3, fontweight="bold", color="#B03A2E", ha="center"
    )

    # Panel B: Global vs 1:20 Matched ROC-AUC + Unsupervised Embedding Geometry
    entries_b = [
        ("Stage 0.5 (with EHR) · LR", row("0.5", "demographics_pcs_plus_ehr", "logistic_regression", "coarse")),
        ("Stage 0 (no EHR) · LR", row("0", "demographics_pcs_no_ehr", "logistic_regression", "coarse")),
        ("Stage 1 + S0 (compact) · LR", row("1", "plus_stage0_no_ehr", "logistic_regression", "compact")),
        ("Stage 2 + S0 (compact) · MLP", row("2", "plus_stage0_no_ehr", "mlp", "compact")),
        ("Stage 3 + S0 (compact) · MLP", row("3", "plus_stage0_no_ehr", "mlp", "compact")),
        ("Stage 1 (standalone) · XGB", row("1", "standalone", "xgboost", "coarse")),
        ("Stage 2 (standalone) · LR", row("2", "standalone", "logistic_regression", "coarse")),
        ("Stage 3 (standalone) · XGB", row("3", "standalone", "xgboost", "coarse")),
    ]

    # Embedding residualized rows
    emb_specs = [
        ("Embed: Rare SNVs (Residualized)", "SNPs/Indels — Rare Coding (Stage 3, Unbiased)"),
        ("Embed: Polymorphic SVs (Resid.)", "SVs/CNVs — Polymorphic Autosomal (Phase 4 CRAM)"),
        ("Embed: Rare SNVs + SVs (Resid.)", "Combined — Rare SNPs/Indels + SVs (Unbiased)"),
    ]

    total_b = len(entries_b) + len(emb_specs)
    yb = np.arange(total_b)[::-1]
    labels_b = [e[0] for e in entries_b] + [e[0] for e in emb_specs]

    for i, (_, r) in enumerate(entries_b):
        y = yb[i]
        g_roc = float(r["roc_auc_mean"])
        m_roc = float(r["matched_roc_auc_mean"])
        ax2.plot([m_roc, g_roc], [y, y], color="#BDC3C7", lw=1.6, zorder=1)
        ax2.scatter([g_roc], [y], color="#1B4F72", s=44, zorder=3, marker="o")
        ax2.scatter([m_roc], [y], color="#D55E00", s=46, zorder=4, marker="s")
        ax2.text(max(g_roc, m_roc) + 0.016, y, f"{g_roc:.3f}", va="center", ha="left", fontsize=7.0, color="#1B4F72")
        if abs(g_roc - m_roc) > 0.05:
            ax2.text(m_roc - 0.012, y, f"{m_roc:.3f}", va="center", ha="right", fontsize=7.0, color="#B03A2E")

    for k, (_, mod_name) in enumerate(emb_specs):
        y = yb[len(entries_b) + k]
        sub = emb[(emb["modality"] == mod_name) & (emb["adjustment"] == "covariate_residualized") & (emb["method"] == "latent_pca")]
        knn_auc = float(sub["knn15_cv_roc_auc"].iloc[0])
        lin_auc = float(sub["linear_cv_roc_auc"].iloc[0])
        ax2.scatter([knn_auc], [y], color="#117864", s=44, marker="D", zorder=4)
        ax2.scatter([lin_auc], [y], color="#7D3C98", s=44, marker="^", zorder=4)
        ax2.text(max(knn_auc, lin_auc) + 0.014, y, f"{knn_auc:.3f} / {lin_auc:.3f}", va="center", ha="left", fontsize=7.0, color="#333333")

    ax2.axhline(len(emb_specs) - 0.5, color="#CCCCCC", linestyle="-", linewidth=0.8)
    ax2.axvline(0.50, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    ax2.set_xlim(0.42, 1.03)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b)
    ax2.set_xlabel("ROC-AUC (Chance = 0.50)")
    ax2.set_title("B. Matched Collapse & Latent Embedding Separability")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1B4F72", markersize=6.5, label="Global ROC-AUC"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#D55E00", markersize=6.5, label="1:20 Matched ROC-AUC"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#117864", markersize=6.0, label="30–60D PCA 15-NN AUC"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#7D3C98", markersize=6.5, label="30–60D PCA Linear AUC"),
    ]
    ax2.legend(handles=leg_handles, loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_ml_benchmark_embeddings.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    df = pd.read_csv(REPO / "sv/results/phase5_full463k_verified_hits.csv")
    df["p_m3"] = pd.to_numeric(df["p_m3_462k"], errors="coerce")
    df["or_m3"] = pd.to_numeric(df["or_m3_462k"], errors="coerce")
    df["ho_or"] = pd.to_numeric(df["heldout_or_m3"], errors="coerce")
    df["ho_p"] = pd.to_numeric(df["heldout_p_m3"], errors="coerce")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.12]})

    # Clip extreme low held-out ORs (Firth/IRLS near-zero for 0-carrier held-out) to 0.10 floor for visual clarity
    FLOOR_Y = 0.10
    df["ho_or_plot"] = df["ho_or"].clip(lower=FLOOR_Y)

    # Categorize points
    cats = []
    for _, r in df.iterrows():
        if r["ho_p"] < 0.05 and ((r["or_m3"] > 1 and r["ho_or"] > 1) or (r["or_m3"] < 1 and r["ho_or"] < 1)):
            cats.append("replicated")
        elif r["p_m3"] < 5e-4 and ((r["or_m3"] > 1 and r["ho_or"] > 1) or (r["or_m3"] < 1 and r["ho_or"] < 1)):
            cats.append("directional")
        else:
            cats.append("attenuated")
    df["cat"] = cats

    style = {
        "replicated": dict(color="#117864", marker="D", s=58, zorder=5, label="430k M3 + Held-out 70-case (p < 0.05)"),
        "directional": dict(color="#2471A3", marker="o", s=46, zorder=4, label="Strong M3 + concordant held-out"),
        "attenuated": dict(color="#C0392B", marker="^", s=44, zorder=3, alpha=0.82, label="Unreplicated / ascertainment-attenuated"),
    }
    for cat_key, st in style.items():
        sub = df[df["cat"] == cat_key]
        ax1.scatter(sub["or_m3"], sub["ho_or_plot"], **st, edgecolors="white", linewidth=0.5)

    ax1.axhline(1.0, color="#666666", linestyle="--", lw=0.9)
    ax1.axvline(1.0, color="#666666", linestyle="--", lw=0.9)
    ax1.plot([0.35, 11.0], [0.35, 11.0], color="#888888", linestyle=":", lw=1.0)
    ax1.axhline(FLOOR_Y, color="#AAAAAA", linestyle="-.", lw=0.8)
    ax1.text(0.42, FLOOR_Y * 1.08, "Held-out OR ≤ 0.10 (0 carriers)", fontsize=6.8, color="#666666")

    # Label key loci carefully avoiding overlaps
    annots = {
        "HEDS_SV_32833_chr18_DUP_ratio": ("MEX3C prox.\n(440 bp DUP)", (12, 8)),
        "HEDS_SV_39749_chr2_DEL": ("OR6B3 prox.\n(71 bp DEL)", (-26, 12)),
        "HEDS_SV_36385_chr19_INS": ("CEP89\n(136 bp INS)", (-55, 20)),
        "HEDS_SV_80763_chrX_DEL_ratio": ("STS chrX\n(252 bp DEL)", (-68, 16)),
        "HEDS_SV_75339_chr8_INS": ("LZTS1 prox.\n(315 bp INS)", (-12, -26)),
        "HEDS_SV_75276_chr8_INS": ("SGCZ\n(339 bp INS)", (10, -4)),
        "HEDS_SV_65811_chr6_INS": ("ZNF391 prox.\n(68 bp INS)", (8, -22)),
        "HEDS_SV_63118_chr6_DEL": ("HLA-F-AS1\n(56 bp DEL)", (10, -4)),
        "HEDS_SV_66421_chr6_INS": ("COL19A1\n(292 bp INS)", (6, 14)),
        "HEDS_SV_33442_chr18_INS": ("ATP8B1\n(64 bp INS)", (-48, 14)),
    }
    for sv_id, (txt, offset) in annots.items():
        m = df[df["sv_id"] == sv_id]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        ax1.annotate(
            txt,
            xy=(r["or_m3"], r["ho_or_plot"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.8,
            color="#1A1A1A",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.38, 11.5)
    ax1.set_ylim(0.075, 16.0)
    ax1.set_xlabel("Full 430,470-CRAM M3-Adjusted Odds Ratio (Log Scale)")
    ax1.set_ylabel("Independent Held-Out 70-Case M3 OR (Log Scale)")
    ax1.set_title("A. Study B v2: Full 430k vs. Held-Out 70-Case Replication")
    ax1.grid(True, which="major", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel B: Multi-center unadjusted OR consistency across top replicated & directional v2 loci
    top_ids = [
        ("HEDS_SV_32833_chr18_DUP_ratio", "MEX3C prox. (440 bp DUP)*"),
        ("HEDS_SV_75276_chr8_INS", "SGCZ (339 bp INS)"),
        ("HEDS_SV_39749_chr2_DEL", "OR6B3 prox. (71 bp DEL)*"),
        ("HEDS_SV_65811_chr6_INS", "ZNF391 prox. (68 bp INS)"),
        ("HEDS_SV_38148_chr2_DEL", "chr2p16.3 (74 bp DEL)"),
        ("HEDS_SV_36385_chr19_INS", "CEP89 (136 bp INS)*"),
        ("HEDS_SV_80763_chrX_DEL_ratio", "STS chrX (252 bp DEL)*"),
        ("HEDS_SV_20343_chr14_DEL", "SEC23A prox. (65 bp DEL)"),
        ("HEDS_SV_75339_chr8_INS", "LZTS1 prox. (315 bp INS)*"),
    ]
    sel = []
    for sv_id, lbl in top_ids:
        m = df[df["sv_id"] == sv_id]
        if len(m):
            sel.append((lbl, m.iloc[0]))

    y_b = np.arange(len(sel))[::-1]
    bar_h = 0.25
    colors_c = {"or_bcm": ("#2874A6", "Baylor (bcm)"), "or_bi": ("#1E8449", "Broad (bi)"), "or_uw": ("#D35400", "U. Washington (uw)")}

    for i, (lbl, r) in enumerate(sel):
        y = y_b[i]
        ax2.barh(y + bar_h, float(r["or_bcm"]), height=bar_h, color=colors_c["or_bcm"][0], alpha=0.88)
        ax2.barh(y, float(r["or_bi"]), height=bar_h, color=colors_c["or_bi"][0], alpha=0.88)
        ax2.barh(y - bar_h, float(r["or_uw"]), height=bar_h, color=colors_c["or_uw"][0], alpha=0.88)
        max_or = max(float(r["or_bcm"]), float(r["or_bi"]), float(r["or_uw"]))
        pm3 = float(r["p_m3_462k"])
        ax2.text(max_or * 1.07, y, f"p={pm3:.1e}", va="center", ha="left", fontsize=6.9, color="#222222")

    ax2.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlim(0.22, 22.0)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[0] for x in sel])
    ax2.set_xlabel("Within-Center Unadjusted Odds Ratio (Log Scale)")
    ax2.set_title("B. Multi-Center Concordance Across AoU Genome Centers")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.text(0.24, -0.78, "* Held-out 70-case M3 replication p < 0.05", fontsize=6.9, color="#117864", style="italic")

    handles_b = [Patch(facecolor=c, alpha=0.88, label=lbl) for _, (c, lbl) in colors_c.items()]
    ax2.legend(handles=handles_b, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig4_studyB_430k_verification.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5() -> None:
    para = pd.read_csv(REPO / "sv/results/parascopy_tier2_1to5_hits.csv")
    vntr = pd.read_csv(REPO / "sv/results/phase4_coding_vntr_top15_hits.csv")
    p5 = pd.read_csv(REPO / "sv/results/phase5_full463k_verified_hits.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Panel A: Parascopy Tier 2 polymorphic loci (exclude monomorphic 0/0 rows: ADAMTS7, FKBP6, ACTR3B)
    para_poly = para[para["p_gain"] < 0.999].copy().head(13)
    # Use log10(or_gain) or or_agcn_dosage? Use or_gain for gain test since top hits are C4A, RCCX_TNXB, FCGR2A/3A, CFH
    # Note PIEZO2 has 0 gain cases so or_gain=0.017; replace or_gain with or_agcn_dosage when gain_case_calls == '0'
    ors_a = []
    pvals_a = []
    lbls_a = []
    for _, r in para_poly.iterrows():
        if str(r["gain_case_calls"]) == "0":
            ors_a.append(float(r["or_agcn_dosage"]))
            pvals_a.append(float(r["p_agcn_dosage"]))
            lbls_a.append(f"{r['locus']} (agCN)")
        else:
            ors_a.append(float(r["or_gain"]))
            pvals_a.append(float(r["p_gain"]))
            lbls_a.append(f"{r['locus']} (gain)")

    ya = np.arange(len(lbls_a))[::-1]
    for i, (lbl, or_v, pv) in enumerate(zip(lbls_a, ors_a, pvals_a)):
        y = ya[i]
        col = "#117864" if pv < 0.05 and or_v > 1 else ("#2471A3" if pv < 0.05 else "#7F8C8D")
        ax1.plot([1.0, or_v], [y, y], color=col, lw=1.8, zorder=2)
        ax1.scatter([or_v], [y], color=col, s=46, zorder=4)
        offset_x = or_v * 1.09 if or_v >= 1.0 else or_v * 0.91
        ha_align = "left" if or_v >= 1.0 else "right"
        ax1.text(offset_x, y, f"OR={or_v:.2f} (p={pv:.3f})", va="center", ha=ha_align, fontsize=6.9, color="#222222")

    ax1.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlim(0.28, 8.8)
    ax1.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0, 7.0])
    ax1.set_xticklabels(["0.3", "0.5", "1", "2", "4", "7"])
    ax1.minorticks_off()
    ax1.set_yticks(ya)
    ax1.set_yticklabels(lbls_a)
    ax1.set_xlabel("Covariate-Adjusted Odds Ratio (Log Scale)")
    ax1.set_title("A. Parascopy Dark-Genome Panel (547 Cases vs. 2,735 Ctrls)")
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.text(
        2.6, ya[12] - 0.15,
        "All FDR q >= 0.092\n(nominal p < 0.05\nhighlighted in color)",
        fontsize=6.9, color="#444444", style="italic", va="bottom",
        bbox=dict(facecolor="#F8F9F9", edgecolor="#CCCCCC", boxstyle="round,pad=0.32")
    )

    # Panel B: Top 10 VNTRs from 4,144-locus screen
    top_vntr = vntr.head(10).copy()
    p5_map = {}
    for _, r in p5[p5["svtype"] == "VNTR"].iterrows():
        p5_map[r["sv_id"]] = (float(r["or_m3_462k"]), float(r["p_m3_462k"]))

    yb = np.arange(len(top_vntr))[::-1]
    lbls_b = []
    for i, (_, r) in enumerate(top_vntr.iterrows()):
        y = yb[i]
        sv_id = str(r["sv_id"])
        parts = sv_id.split("_")
        gene = parts[2] if len(parts) >= 3 else sv_id
        cat = str(r["callers"]).replace("vntr_", "")
        lbls_b.append(f"{gene} ({cat})")
        neglogp = -np.log10(float(r["p_adj"]))
        or_v = float(r["or_adj"])
        col = "#D55E00" if or_v > 1.0 else "#2471A3"
        ax2.barh(y, neglogp, height=0.58, color=col, alpha=0.88, zorder=3)
        extra = ""
        if sv_id in p5_map:
            o5, p5v = p5_map[sv_id]
            extra = f" | 430k p={p5v:.1e}"
        ax2.text(
            neglogp + 0.08, y, f"OR={or_v:.2f}{extra}",
            va="center", ha="left", fontsize=6.8, color="#222222",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8)
        )

    ax2.axvline(-np.log10(0.05 / 4144), color="#B03A2E", linestyle="--", lw=1.0, label="VNTR Bonferroni (1.2e-5)")
    ax2.set_xlim(0, 6.9)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(lbls_b)
    ax2.set_xlabel(r"$-\log_{10}(P_{\mathrm{adj}})$ in 1:5 Matched Cohort")
    ax2.set_title("B. Expanded 4,144-Locus VNTR Dosage Screen (Top 10)")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    handles_v = [
        Patch(facecolor="#D55E00", alpha=0.88, label="Longer repeat risk (OR > 1)"),
        Patch(facecolor="#2471A3", alpha=0.88, label="Shorter repeat / protective (OR < 1)"),
        Line2D([0], [0], color="#B03A2E", linestyle="--", lw=1.0, label="VNTR Bonferroni (p = 1.2e-5)"),
    ]
    ax2.legend(handles=handles_v, loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig5_parascopy_vntr_darkgenome.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig4()
    make_fig5()
    print("Generated fig1, fig4, fig5 successfully.")
