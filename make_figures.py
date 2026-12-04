"""Figures for the revised manuscript (300 dpi, colour-blind-safe, grey-scale readable)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

import audit_core as ac

LABEL = {"LogReg": "Logistic regression", "RF": "Random Forest", "XGB": "XGBoost",
         "DNN": "DNN", "Lookup": "Lookup rule"}
STYLE = {"LogReg": dict(color="#000000", ls="-", lw=2.2),
         "RF": dict(color="#E69F00", ls="--", lw=1.8),
         "XGB": dict(color="#009E73", ls="-.", lw=1.8),
         "DNN": dict(color="#0072B2", ls=":", lw=2.2),
         "Lookup": dict(color="#D55E00", ls=(0, (3, 1, 1, 1)), lw=1.6)}
COL = {k: v["color"] for k, v in STYLE.items()}
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})


def dataset_figures(out, ds, preds_random, te, preds_heldout, summary, labels):
    y_te = ds.y[te]
    # ROC on random split
    fig, ax = plt.subplots(figsize=(3.4, 3.2), dpi=300)
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    for m in ac.MODEL_ORDER:
        f, t, _ = roc_curve(y_te, preds_random[m])
        ax.plot(f, t, label=f"{LABEL[m]} ({roc_auc_score(y_te, preds_random[m]):.3f})", **STYLE[m])
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title=ds.name)
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_roc.png"); plt.close(fig)

    # confusion matrix, logistic regression
    cm = confusion_matrix(y_te, (preds_random["LogReg"] >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(2.6, 2.4), dpi=300)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
           xlabel="Predicted", ylabel="Observed", title=f"{ds.name}: logistic regression")
    fig.tight_layout(); fig.savefig(f"{out}/fig_cm.png"); plt.close(fig)

    # random vs held-out AUC
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    x = np.arange(len(ac.MODEL_ORDER))
    r = [roc_auc_score(y_te, preds_random[m]) for m in ac.MODEL_ORDER]
    h = [roc_auc_score(ds.y, preds_heldout[m]) for m in ac.MODEL_ORDER]
    ax.bar(x - 0.18, r, 0.34, label="Random split", color="#999999")
    ax.bar(x + 0.18, h, 0.34, label="Combinations held out", color="#0072B2")
    ax.set_xticks(x, [LABEL[m].replace(" ", "\n", 1) for m in ac.MODEL_ORDER], fontsize=6.5)
    ax.set(ylim=(0.4, 1.0), ylabel="AUC", title=ds.name)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(f"{out}/fig_random_vs_heldout.png"); plt.close(fig)

    # importance, interventional vs conditional
    feats = [labels.get(f, f) for f in ds.features]
    order = np.argsort(-summary["conditional"]["shares"]["Lookup"])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=300, sharey=True)
    for ax, meth in zip(axes, ["interventional", "conditional"]):
        sh = summary[meth]["shares"]
        yy = np.arange(ds.k)
        for i, m in enumerate(["Lookup", "RF", "XGB", "DNN"]):
            ax.barh(yy + (i - 1.5) * 0.2, sh[m][order], 0.2, color=COL[m], label=LABEL[m])
        ax.set_yticks(yy, [feats[o] for o in order], fontsize=7)
        ax.set(xlabel="Share of total importance (%)", title=f"{meth.capitalize()} Shapley")
    axes[0].invert_yaxis()   # shared y-axis: invert once only
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.99, ds.name, fontsize=8, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f"{out}/fig_importance.png"); plt.close(fig)
