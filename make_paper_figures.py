"""
make_paper_figures.py - builds Figures 2-5 of the manuscript (panel (a) Kaggle, (b) BRFSS)
from the outputs of run_audit.py.

  python make_paper_figures.py --kaggle results/kaggle --brfss results/brfss --out results/paper_figures
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

MODELS = ["LogReg", "RF", "XGB", "DNN", "Lookup"]
LABEL = {"LogReg": "LR", "RF": "RF", "XGB": "XGB", "DNN": "DNN", "Lookup": "Lookup"}
MARK = {"Lookup": dict(marker="o", mfc="white", mec="#000000", color="#000000"),
        "RF": dict(marker="s", color="#E69F00"), "XGB": dict(marker="^", color="#009E73"),
        "DNN": dict(marker="D", color="#0072B2")}
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})


def side_by_side(a, b, out, labels=("(a)", "(b)")):
    """Place the two per-dataset figures next to each other; each keeps its own title
    (the dataset name) and gets a panel letter in its top-left corner."""
    A, B = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = max(A.height, B.height)
    A = A.resize((int(A.width * h / A.height), h))
    B = B.resize((int(B.width * h / B.height), h))
    canvas = Image.new("RGB", (A.width + B.width, h), "white")
    canvas.paste(A, (0, 0)); canvas.paste(B, (A.width, 0))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(0.055 * h))
    except OSError:
        font = ImageFont.load_default()
    for x0, lab in [(0, labels[0]), (A.width, labels[1])]:
        d.text((x0 + int(0.02 * h), int(0.02 * h)), lab, fill="black", font=font)
    canvas.save(out, dpi=(300, 300))


def fig_auc(k, b, out):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), dpi=300, sharey=True)
    for ax, (d, name) in zip(axes, [(k, "(a) Kaggle"), (b, "(b) BRFSS 2024")]):
        r = pd.read_csv(f"{d}/table_random_split.csv", index_col=0).loc[MODELS, "auc_mean"]
        h = pd.read_csv(f"{d}/table_heldout.csv", index_col=0).loc[MODELS, "pooled_auc_mean"]
        x = np.arange(len(MODELS))
        ax.bar(x - 0.19, r, 0.36, color="#9AA5B1", label="Random 80:20 split")
        ax.bar(x + 0.19, h, 0.36, color="#0072B2", label="Combinations held out")
        ax.set_xticks(x, [LABEL[m] for m in MODELS], fontsize=6)
        ax.set_title(name, fontsize=7)
        ax.set_ylim(0.4, 1.0)
    axes[0].set_ylabel("AUC (mean of 10 seeds)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_importance(k, b, out):
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 4.6), dpi=300, sharex=False)
    for row, (d, name) in enumerate([(k, "(a) Kaggle"), (b, "(b) BRFSS 2024")]):
        cond = pd.read_csv(f"{d}/importance_conditional.csv", index_col=0)
        order = cond["Lookup_mean"].sort_values(ascending=True).index      # top feature at the top
        xmax = 0
        for col, meth in enumerate(["interventional", "conditional"]):
            t = pd.read_csv(f"{d}/importance_{meth}.csv", index_col=0).loc[order]
            ax = axes[row, col]
            y = np.arange(len(order))
            for m, off in zip(["Lookup", "RF", "XGB", "DNN"], [0.18, 0.06, -0.06, -0.18]):
                ax.plot(t[f"{m}_mean"], y + off, ls="none", ms=3, label=m if m != "Lookup" else "Lookup rule",
                        **MARK[m])
            ax.set_yticks(y, [s.replace(" (>= 100 cigarettes)", "").replace(">=", "≥") for s in order]
                          if col == 0 else [""] * len(order), fontsize=5.5)
            ax.grid(axis="x", color="#e5e5e5", lw=0.5)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(meth.capitalize() + " Shapley", fontsize=7)
            if col == 0:
                ax.text(-0.02, 1.02, name, transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=7, fontweight="bold")
            xmax = max(xmax, t[[f"{m}_mean" for m in ["Lookup", "RF", "XGB", "DNN"]]].values.max())
        for col in range(2):
            axes[row, col].set_xlim(0, xmax * 1.08)
    for ax in axes[1]:
        ax.set_xlabel("Share of importance (%)", fontsize=6)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", default="results/kaggle")
    ap.add_argument("--brfss", default="results/brfss")
    ap.add_argument("--out", default="results/paper_figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    side_by_side(f"{a.kaggle}/fig_roc.png", f"{a.brfss}/fig_roc.png", f"{a.out}/figure2_roc.png")
    side_by_side(f"{a.kaggle}/fig_cm.png", f"{a.brfss}/fig_cm.png", f"{a.out}/figure3_confusion.png")
    fig_auc(a.kaggle, a.brfss, f"{a.out}/figure4_random_vs_heldout.png")
    fig_importance(a.kaggle, a.brfss, f"{a.out}/figure5_importance.png")
    print("Figures written to", a.out)


if __name__ == "__main__":
    main()
