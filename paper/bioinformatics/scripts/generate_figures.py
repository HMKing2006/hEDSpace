"""Generate the figures for the hEDSpace Bioinformatics manuscript.

Figures 1, 4 and 5 are drawn from aggregate result tables in the repository.
Figure 2 is drawn from the aggregate values reported in Table 2 of the
manuscript (exported from the All of Us Researcher Workbench; no cell < 20).
Figure 3 has no local source data: the Workbench-generated image in
figures/original_v1/ is reused with its title band removed (the caption
carries that information).

The previous version of this script is kept as generate_figures_v1.py.
"""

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
ORIG_DIR = OUT_DIR / "original_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

CENTERS = [
    ("or_bcm", "#2874A6", "Baylor College of Medicine"),
    ("or_bi", "#1E8449", "Broad Institute"),
    ("or_uw", "#D35400", "University of Washington"),
]


def sci(p: float) -> str:
    """Format a p-value as mathtext, e.g. 3.6 x 10^-7."""
    if p >= 0.001:
        return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return rf"{m}$\times$10$^{{{int(e)}}}$"


# ---------------------------------------------------------------------------
# Figure 1: Part I prediction models and embeddings
# ---------------------------------------------------------------------------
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

    s0 = "demographics_pcs_no_ehr"
    plus = "plus_stage0_no_ehr"
    entries_a = [
        ("Stage 0, LR", row("0", s0, "logistic_regression"), "#1B4F72"),
        ("Stage 0, MLP", row("0", s0, "mlp"), "#2E86C1"),
        ("Stage 0, RF", row("0", s0, "random_forest"), "#5DADE2"),
        ("Stage 0, XGB", row("0", s0, "xgboost"), "#85C1E9"),
        ("Stage 1 + S0, coarse, LR", row("1", plus, "logistic_regression", "coarse"), "#7F8C8D"),
        ("Stage 1 + S0, compact, LR", row("1", plus, "logistic_regression", "compact"), "#117864"),
        ("Stage 2 + S0, coarse, MLP", row("2", plus, "mlp", "coarse"), "#7F8C8D"),
        ("Stage 2 + S0, compact, MLP", row("2", plus, "mlp", "compact"), "#117864"),
        ("Stage 3 + S0, coarse, MLP", row("3", plus, "mlp", "coarse"), "#7F8C8D"),
        ("Stage 3 + S0, compact, MLP", row("3", plus, "mlp", "compact"), "#117864"),
        ("Stage 0, permuted labels, LR", row("0", s0, "logistic_regression", "coarse", perm=True), "#999999"),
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
            fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5.5, zorder=3,
        )
        ax1.text(hi * 1.07, y, f"{mean:.4f}", va="center", ha="left", fontsize=7.2, color="#222222")

    prev = 555 / 485104
    ax1.axvline(prev, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
    ax1.text(prev * 1.05, 0.35, f"Prevalence ({prev:.5f})", fontsize=7.0, color="#555555", va="bottom")
    ax1.set_xscale("log")
    ax1.set_xlim(0.0006, 0.022)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([e[0] for e in entries_a])
    ax1.set_xlabel("Outer five-fold PR-AUC (log scale, 95% CI)")
    ax1.set_title("A   PR-AUC at natural prevalence (N = 485,104)")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    entries_b = [
        ("Stage 0, LR", row("0", s0, "logistic_regression")),
        ("Stage 0, MLP", row("0", s0, "mlp")),
        ("Stage 1 + S0, compact, LR", row("1", plus, "logistic_regression", "compact")),
        ("Stage 2 + S0, compact, MLP", row("2", plus, "mlp", "compact")),
        ("Stage 3 + S0, compact, MLP", row("3", plus, "mlp", "compact")),
        ("Stage 1 alone, XGB", row("1", "standalone", "xgboost")),
        ("Stage 2 alone, LR", row("2", "standalone", "logistic_regression")),
        ("Stage 3 alone, XGB", row("3", "standalone", "xgboost")),
    ]
    emb_specs = [
        ("Embedding: rare SNVs", "SNPs/Indels — Rare Coding (Stage 3, Unbiased)"),
        ("Embedding: SVs", "SVs/CNVs — Polymorphic Autosomal (Phase 4 CRAM)"),
        ("Embedding: rare SNVs + SVs", "Combined — Rare SNPs/Indels + SVs (Unbiased)"),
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
        if abs(g_roc - m_roc) > 0.05:
            ax2.text(g_roc + 0.016, y, f"{g_roc:.3f}", va="center", ha="left", fontsize=7.0, color="#1B4F72")
            ax2.text(m_roc - 0.022, y, f"{m_roc:.3f}", va="center", ha="right", fontsize=7.0, color="#B03A2E")
        else:
            ax2.text(max(g_roc, m_roc) + 0.016, y, f"{g_roc:.3f} / {m_roc:.3f}",
                     va="center", ha="left", fontsize=7.0, color="#333333")

    for k, (_, mod_name) in enumerate(emb_specs):
        y = yb[len(entries_b) + k]
        sub = emb[(emb["modality"] == mod_name)
                  & (emb["adjustment"] == "covariate_residualized")
                  & (emb["method"] == "latent_pca")]
        knn_auc = float(sub["knn15_cv_roc_auc"].iloc[0])
        lin_auc = float(sub["linear_cv_roc_auc"].iloc[0])
        ax2.scatter([knn_auc], [y], color="#117864", s=44, marker="D", zorder=4)
        ax2.scatter([lin_auc], [y], color="#7D3C98", s=44, marker="^", zorder=4)
        ax2.text(max(knn_auc, lin_auc) + 0.014, y, f"{knn_auc:.3f} / {lin_auc:.3f}",
                 va="center", ha="left", fontsize=7.0, color="#333333")

    ax2.axhline(len(emb_specs) - 0.5, color="#CCCCCC", linestyle="-", linewidth=0.8)
    ax2.axvline(0.50, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
    ax2.set_xlim(0.40, 0.96)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b)
    ax2.set_xlabel("ROC-AUC (chance = 0.50)")
    ax2.set_title("B   Natural prevalence vs. matched controls; embeddings")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1B4F72", markersize=6.5, label="Natural prevalence"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#D55E00", markersize=6.5, label="1:20 matched controls"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#117864", markersize=6.0, label="Embedding, 15-NN"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#7D3C98", markersize=6.5, label="Embedding, linear"),
    ]
    ax2.legend(handles=leg_handles, loc="lower right", frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_ml_benchmark_embeddings.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Part IIa calibration and replication (values from Table 2)
# ---------------------------------------------------------------------------
FIG2_ROWS = [
    # label, calibration AUC, discovery OR (81k), replication OR, replication p
    ("TPSAB1 (45.6 kb DUP)", 0.973, 8.78, 1.25, 0.390),
    ("TRIM52 (351 bp DUP)", 0.981, 8.21, 1.90, 0.008),
    ("PLCB1 (82 bp DUP)", 1.000, 12.00, 2.39, 0.153),
    ("NUDT12 (26.5 kb DEL)", 1.000, 6.48, 2.32, 0.133),
    ("CACNA1H (98 bp DEL)", 1.000, 9.97, 1.08, 0.880),
    ("BRD1 (5.8 kb DEL)", 0.973, 7.37, 0.84, 0.622),
]


def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 6.4), gridspec_kw={"height_ratios": [1, 1.25]})
    labels = [r[0] for r in FIG2_ROWS]
    y = np.arange(len(FIG2_ROWS))[::-1]

    # Panel A: calibration AUC as a dot plot (no truncated bars)
    for yi, (_, auc, *_rest) in zip(y, FIG2_ROWS):
        ax1.plot([0.96, auc], [yi, yi], color="#BDC3C7", lw=1.4, zorder=1)
        ax1.scatter([auc], [yi], color="#1B4F72", s=40, zorder=3)
        ax1.text(auc - 0.0015, yi + 0.28, f"{auc:.3f}", ha="right", va="bottom", fontsize=7.0)
    ax1.set_xlim(0.96, 1.003)
    ax1.set_ylim(-0.6, len(FIG2_ROWS) - 0.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlabel("ROC-AUC against GATK-SV genotypes (N = 254)")
    ax1.set_title("A   CRAM genotyper calibration")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel B: discovery vs replication OR
    for yi, (lbl, _auc, or_d, or_r, p_r) in zip(y, FIG2_ROWS):
        ax2.plot([or_r, or_d], [yi, yi], color="#BDC3C7", lw=1.4, zorder=1)
        ax2.scatter([or_d], [yi], facecolor="white", edgecolor="#555555", s=46, lw=1.4, zorder=3)
        ax2.scatter([or_r], [yi], color="#D55E00", marker="s", s=44, zorder=4)
        note = "$^{a}$" if lbl.startswith("TRIM52") else ""
        ax2.text(or_r, yi - 0.36, f"OR {or_r:.2f}, p = {p_r:.3f}{note}",
                 ha="center", va="top", fontsize=6.8, color="#333333")
    ax2.axvline(1.0, color="#444444", linestyle="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 20)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax2.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax2.minorticks_off()
    ax2.set_ylim(-1.0, len(FIG2_ROWS) - 0.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.set_xlabel("Odds ratio (log scale)")
    ax2.set_title("B   Discovery and replication odds ratios")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#555555",
               markersize=6.5, label="Discovery (75 cases, 81,174 controls)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#D55E00", markersize=6.5,
               label="Replication (480 cases, 960 controls)"),
    ]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=1,
               frameon=False, fontsize=7.0)
    ax2.text(0.0, -0.38, "$^{a}$First control draw; in a second draw the M3 OR was 1.47 (p = 0.099).",
             transform=ax2.transAxes, fontsize=6.8, color="#444444", va="top")

    fig.tight_layout(h_pad=1.6)
    fig.savefig(OUT_DIR / "fig2_studyA_cram_replication.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: reuse the Workbench image, removing its title band
# ---------------------------------------------------------------------------
FIG3_TITLE_ROWS = 115  # rows 0-114 hold the two-line title in the original image


def make_fig3() -> None:
    from PIL import Image
    src = ORIG_DIR / "fig3_tpsab1_clinical_validation.png"
    im = Image.open(src)
    im.crop((0, FIG3_TITLE_ROWS, im.width, im.height)).save(OUT_DIR / "fig3_tpsab1_clinical_validation.png")


# ---------------------------------------------------------------------------
# Figure 4: Part IIb full-cohort genotyping and held-out replication
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    df = pd.read_csv(REPO / "sv/results/phase5_full463k_verified_hits.csv")
    df["p_m3"] = pd.to_numeric(df["p_m3_462k"], errors="coerce")
    df["or_m3"] = pd.to_numeric(df["or_m3_462k"], errors="coerce")
    df["ho_or"] = pd.to_numeric(df["heldout_or_m3"], errors="coerce")
    df["ho_p"] = pd.to_numeric(df["heldout_p_m3"], errors="coerce")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.05, 1.12]})

    FLOOR_Y = 0.10
    df["ho_or_plot"] = df["ho_or"].clip(lower=FLOOR_Y)

    def same_dir(r):
        return (r["or_m3"] > 1 and r["ho_or"] > 1) or (r["or_m3"] < 1 and r["ho_or"] < 1)

    cats = []
    for _, r in df.iterrows():
        if r["ho_p"] < 0.05 and same_dir(r):
            cats.append("nominal")
        elif r["p_m3"] < 5e-4 and same_dir(r):
            cats.append("directional")
        else:
            cats.append("other")
    df["cat"] = cats

    style = {
        "nominal": dict(color="#117864", marker="D", s=58, zorder=5,
                        label="Held-out p < 0.05 (uncorrected)"),
        "directional": dict(color="#2471A3", marker="o", s=46, zorder=4,
                            label="Full-cohort p < 5$\\times$10$^{-4}$, same direction held out"),
        "other": dict(color="#C0392B", marker="^", s=44, zorder=3, alpha=0.82,
                      label="Other loci"),
    }
    for cat_key, st in style.items():
        sub = df[df["cat"] == cat_key]
        ax1.scatter(sub["or_m3"], sub["ho_or_plot"], **st, edgecolors="white", linewidth=0.5)

    ax1.axhline(1.0, color="#666666", linestyle="--", lw=0.9)
    ax1.axvline(1.0, color="#666666", linestyle="--", lw=0.9)
    ax1.plot([0.35, 11.0], [0.35, 11.0], color="#888888", linestyle=":", lw=1.0)
    ax1.axhline(FLOOR_Y, color="#AAAAAA", linestyle="-.", lw=0.8)
    ax1.text(0.42, FLOOR_Y * 1.08, "Held-out OR < 0.10 plotted at 0.10", fontsize=6.8, color="#666666")

    annots = {
        "HEDS_SV_32833_chr18_DUP_ratio": ("MEX3C prox.\n(440 bp DUP)", (12, 8)),
        "HEDS_SV_39749_chr2_DEL": ("OR6B3 prox.\n(71 bp DEL)", (-26, 12)),
        "HEDS_SV_36385_chr19_INS": ("CEP89\n(136 bp INS)", (-55, 20)),
        "HEDS_SV_80763_chrX_DEL_ratio": ("STS\n(252 bp DEL)", (-62, 16)),
        "HEDS_SV_66008_chr6_INS": ("HLA-DQA2 prox.\n(368 bp INS)", (-92, -2)),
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
            txt, xy=(r["or_m3"], r["ho_or_plot"]), xytext=offset, textcoords="offset points",
            fontsize=6.8, color="#1A1A1A", arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.38, 11.5)
    ax1.set_ylim(0.075, 16.0)
    ax1.set_xlabel("Full-cohort OR, model M3 (523 cases; log scale)")
    ax1.set_ylabel("Held-out OR, model M3 (70 cases; log scale)")
    ax1.set_title("A   Full-cohort vs. held-out odds ratios")
    ax1.grid(True, which="major", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.0)

    top_ids = [
        ("HEDS_SV_32833_chr18_DUP_ratio", "MEX3C prox. (440 bp DUP)*"),
        ("HEDS_SV_75276_chr8_INS", "SGCZ (339 bp INS)"),
        ("HEDS_SV_39749_chr2_DEL", "OR6B3 prox. (71 bp DEL)*"),
        ("HEDS_SV_65811_chr6_INS", "ZNF391 prox. (68 bp INS)"),
        ("HEDS_SV_38148_chr2_DEL", "2p16.3 intergenic (74 bp DEL)"),
        ("HEDS_SV_36385_chr19_INS", "CEP89 (136 bp INS)*"),
        ("HEDS_SV_80763_chrX_DEL_ratio", "STS, chrX (252 bp DEL)*"),
        ("HEDS_SV_20343_chr14_DEL", "SEC23A prox. (65 bp DEL)"),
        ("HEDS_SV_75339_chr8_INS", "LZTS1 prox. (315 bp INS)*"),
    ]
    sel = [(lbl, df[df["sv_id"] == sv_id].iloc[0]) for sv_id, lbl in top_ids if (df["sv_id"] == sv_id).any()]

    y_b = np.arange(len(sel))[::-1]
    bar_h = 0.25
    for i, (lbl, r) in enumerate(sel):
        y = y_b[i]
        for j, (col_key, colr, _) in enumerate(CENTERS):
            ax2.barh(y + bar_h * (1 - j), float(r[col_key]), height=bar_h, color=colr, alpha=0.88)
        max_or = max(float(r[c[0]]) for c in CENTERS)
        ax2.text(max_or * 1.07, y, f"M3 p = {sci(float(r['p_m3_462k']))}", va="center", ha="left",
                 fontsize=6.9, color="#222222")

    ax2.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlim(0.22, 30.0)
    ax2.set_yticks(y_b)
    ax2.set_yticklabels([x[0] for x in sel])
    ax2.set_xlabel("Unadjusted odds ratio within sequencing center (log scale)")
    ax2.set_title("B   Odds ratios by sequencing center")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.text(0.0, -0.13, "* Held-out p < 0.05 (uncorrected for 40 loci)", transform=ax2.transAxes,
             fontsize=6.9, color="#117864", style="italic", va="top")
    handles_b = [Patch(facecolor=c, alpha=0.88, label=lbl) for _, c, lbl in CENTERS]
    ax2.legend(handles=handles_b, loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig4_studyB_430k_verification.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Parascopy and VNTR screens
# ---------------------------------------------------------------------------
VNTR_CLASS = {
    "Promoter_poly": "promoter",
    "coding": "coding",
    "Coding_poly": "coding",
    "eVNTR": "eVNTR",
    "eVNTR_Promoter": "eVNTR, promoter",
    "UTR_poly": "UTR",
}


def make_fig5() -> None:
    para = pd.read_csv(REPO / "sv/results/parascopy_tier2_1to5_hits.csv")
    vntr = pd.read_csv(REPO / "sv/results/phase4_coding_vntr_top15_hits.csv")
    p5 = pd.read_csv(REPO / "sv/results/phase5_full463k_verified_hits.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.0, 1.1]})

    # Panel A: polymorphic Parascopy loci (monomorphic rows excluded)
    para_poly = para[para["p_gain"] < 0.999].copy().head(13)
    ors_a, pvals_a, lbls_a = [], [], []
    for _, r in para_poly.iterrows():
        locus = str(r["locus"]).replace("RCCX_TNXB", "RCCX/TNXB")
        if str(r["gain_case_calls"]) == "0":  # no gains in cases: use aggregate dosage
            ors_a.append(float(r["or_agcn_dosage"]))
            pvals_a.append(float(r["p_agcn_dosage"]))
            lbls_a.append(f"{locus} (agCN)")
        else:
            ors_a.append(float(r["or_gain"]))
            pvals_a.append(float(r["p_gain"]))
            lbls_a.append(f"{locus} (gain)")

    ya = np.arange(len(lbls_a))[::-1]
    for i, (or_v, pv) in enumerate(zip(ors_a, pvals_a)):
        y = ya[i]
        col = "#117864" if pv < 0.05 and or_v > 1 else ("#2471A3" if pv < 0.05 else "#7F8C8D")
        ax1.plot([1.0, or_v], [y, y], color=col, lw=1.8, zorder=2)
        ax1.scatter([or_v], [y], color=col, s=46, zorder=4)
        right = or_v >= 1.0
        ax1.text(or_v * (1.09 if right else 0.91), y, f"{or_v:.2f} (p = {pv:.3f})",
                 va="center", ha="left" if right else "right", fontsize=6.9, color="#222222")

    ax1.axvline(1.0, color="#222222", linestyle="--", lw=1.0)
    ax1.set_xscale("log")
    ax1.set_xlim(0.28, 8.8)
    ax1.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0, 7.0])
    ax1.set_xticklabels(["0.3", "0.5", "1", "2", "4", "7"])
    ax1.minorticks_off()
    ax1.set_yticks(ya)
    ax1.set_yticklabels(lbls_a)
    ax1.set_xlabel("Covariate-adjusted odds ratio (log scale)")
    ax1.set_title("A   Parascopy copy number (547 cases, 2,735 controls)")
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.text(
        2.4, ya[-1] - 0.15,
        "All FDR q $\\geq$ 0.092\nColored: nominal p < 0.05",
        fontsize=6.9, color="#444444", va="bottom",
        bbox=dict(facecolor="#F8F9F9", edgecolor="#CCCCCC", boxstyle="round,pad=0.32"),
    )

    # Panel B: top 10 VNTRs from the 4,144-locus screen
    top_vntr = vntr.head(10).copy()
    p5_map = {r["sv_id"]: float(r["p_m3_462k"]) for _, r in p5[p5["svtype"] == "VNTR"].iterrows()}

    yb = np.arange(len(top_vntr))[::-1]
    lbls_b = []
    for i, (_, r) in enumerate(top_vntr.iterrows()):
        y = yb[i]
        sv_id = str(r["sv_id"])
        parts = sv_id.split("_")
        gene = parts[2] if len(parts) >= 3 else sv_id
        cls = str(r["callers"]).replace("vntr_", "")
        lbls_b.append(f"{gene} ({VNTR_CLASS.get(cls, cls)})")
        neglogp = -np.log10(float(r["p_adj"]))
        or_v = float(r["or_adj"])
        col = "#D55E00" if or_v > 1.0 else "#2471A3"
        ax2.barh(y, neglogp, height=0.58, color=col, alpha=0.88, zorder=3)
        txt = f"OR {or_v:.2f}"
        if sv_id in p5_map:
            txt += f"; full-cohort p = {sci(p5_map[sv_id])}"
        ax2.text(neglogp + 0.08, y, txt, va="center", ha="left", fontsize=6.8, color="#222222",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.8), zorder=5)

    bonf = -np.log10(0.05 / 4144)
    ax2.axvline(bonf, color="#B03A2E", linestyle="--", lw=1.0)
    ax2.set_xlim(0, 7.6)
    ax2.set_yticks(yb)
    ax2.set_yticklabels(lbls_b)
    ax2.set_xlabel(r"$-\log_{10}$(adjusted p), matched screen")
    ax2.set_title("B   Ten strongest of 4,144 VNTRs")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    handles_v = [
        Patch(facecolor="#D55E00", alpha=0.88, label="OR > 1"),
        Patch(facecolor="#2471A3", alpha=0.88, label="OR < 1"),
        Line2D([0], [0], color="#B03A2E", linestyle="--", lw=1.0,
               label="Bonferroni (p = 1.2$\\times$10$^{-5}$)"),
    ]
    ax2.legend(handles=handles_v, loc="lower right", frameon=True, framealpha=0.95, fontsize=6.9)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig5_parascopy_vntr_darkgenome.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated figures 1-5.")
