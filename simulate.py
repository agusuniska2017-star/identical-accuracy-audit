"""
simulate.py - simulation study requested by the reviewer (comment 2); G4 thresholds
re-calibrated against attribution error relative to the ground truth (second review round).

Question: do the audit quantities used by the gates (coverage, share of rows in
deterministic combinations, between-model attribution disagreement) track real
problems - models that disagree on unseen combinations and explanations that
depart from the true risk function - across a CONTINUUM of data regimes, and
not only in the two extreme real datasets?

Design (full factorial, fixed k = 9 binary features, N rows per dataset):
  * observed combinations U in {8, 16, 32, 64, 128, 256, 512}
    (U distinct codes drawn uniformly; row counts ~ Dirichlet(1) * N, >= 1 row each)
  * label mechanism
      additive  : logit p(x) = s * (beta . x - c),   beta_j ~ N(0, 1)
      arbitrary : logit p(x) = s * z(x),             z(x) ~ N(0, 1) i.i.d. per combination
  * signal strength s in {0.5, 1.5, 5, inf}; inf = deterministic labels (p in {0, 1})
  * R replicates per cell
The same five models, the same held-out splitter rule (leave-one-combination-out
when U <= 20, otherwise GroupKFold) and the same exact Shapley code as the main
analysis are used. Because the true risk p(x) is known, the attribution of the
true function (conditional and interventional) is also computed as ground truth.

Usage:
  python simulate.py --out results/simulation --reps 3 --n 6000 --workers 2
  python simulate.py --out results/simulation --summarise-only
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import audit_core as ac

U_GRID = [8, 16, 32, 64, 128, 256, 512]
S_GRID = [0.5, 1.5, 5.0, np.inf]
MECH = ["additive", "arbitrary"]
K = 9
EPS = 0.20            # tolerance for attribution error relative to the truth (0.10, 0.30 as sensitivity)
EPS_SENS = [0.10, 0.20, 0.30]


def make_data(U, mech, s, rep, n):
    rng = np.random.default_rng(10_000 * rep + 100 * U_GRID.index(U) + 10 * S_GRID.index(s) + MECH.index(mech))
    allc = np.arange(2 ** K)
    Xg = ac.grid(K)
    if mech == "additive":
        beta = rng.normal(0, 1, K)
        lin = Xg @ beta
        lin = lin - np.median(lin)
    else:
        lin = rng.normal(0, 1, 2 ** K)
    if np.isinf(s):
        p_true = (lin > 0).astype(float)
    else:
        p_true = 1 / (1 + np.exp(-s * lin))
    codes = rng.choice(allc, size=U, replace=False)
    w = rng.dirichlet(np.ones(U))
    cnt = 1 + rng.multinomial(n - U, w)
    row_codes = np.repeat(codes, cnt)
    y = (rng.random(len(row_codes)) < p_true[row_codes]).astype(int)
    if y.min() == y.max():                      # guarantee both classes
        y[rng.integers(len(y))] ^= 1
    X = Xg[row_codes]
    return X, y, p_true


def one_run(args):
    try:
        return _one_run(args)
    except Exception as e:  # keep the study running; failures are reported
        U, mech, s, rep, n, n_folds = args
        return {"U_target": U, "mechanism": mech, "signal": s, "rep": rep, "error": repr(e)[:200]}


def _one_run(args):
    U, mech, s, rep, n, n_folds = args
    ac.N_JOBS = 1
    t0 = time.time()
    X, y, p_true = make_data(U, mech, s, rep, n)
    ds = ac.Dataset("sim", X, y, [f"x{j}" for j in range(K)],
                    pd.DataFrame({"feature": [f"x{j}" for j in range(K)], "coded_0": 0, "coded_1": 1}))
    out = {"U_target": U, "mechanism": mech, "signal": s, "rep": rep}
    try:
        aud, _, _ = ac.audit(ds)
    except ValueError:            # stratified split impossible (one class too rare)
        return {**out, "error": "split"}
    out.update({k: aud[k] for k in ["observed_combinations", "coverage_pct", "rows_in_deterministic_pct",
                                    "mean_label_entropy_bits", "bayes_accuracy_ceiling_pct",
                                    "prevalence_pct", "insample_auc_ceiling"]})
    # random split + Shapley on the training part
    tr, te, preds, grids = ac.random_split_predictions(ds, seed_model=42)
    ra = {m: ac.roc_auc_score(y[te], p) if len(np.unique(y[te])) == 2 else np.nan for m, p in preds.items()}
    for m in ac.MODEL_ORDER:
        out[f"random_auc_{m}"] = ra[m]
    out["random_auc_spread"] = np.nanmax(list(ra.values())) - np.nanmin(list(ra.values()))
    # held-out combinations
    label, hp = ac.heldout_predictions(ds, seed=42, n_folds=n_folds)
    ha = {m: ac.roc_auc_score(y, p) for m, p in hp.items()}
    for m in ac.MODEL_ORDER:
        out[f"heldout_auc_{m}"] = ha[m]
    out["heldout_auc_spread"] = max(ha.values()) - min(ha.values())
    out["heldout_best_complex_minus_logreg"] = max(ha[m] for m in ac.COMPLEX) - ha["LogReg"]
    out["random_minus_heldout_mean_auc"] = np.nanmean(list(ra.values())) - np.mean(list(ha.values()))
    # true-risk AUC on held-out rows (what a perfect model would achieve)
    out["heldout_auc_true_risk"] = ac.roc_auc_score(y, p_true[ds.codes])
    # Shapley, both estimators, plus ground truth
    ctr = ds.codes[tr]
    sh = {"interventional": {}, "conditional": {}}
    for meth in sh:
        for m in ac.MODEL_ORDER:
            r = ac.shapley_importance(grids[m], ctr, y[tr], K, meth)
            sh[meth][m] = r["share"]
            if meth == "interventional" and m == "RF":
                out["off_support_mass"] = r["off_support_mass"]
        sh[meth]["TRUE"] = ac.shapley_importance(p_true, ctr, y[tr], K, meth)["share"]
    for meth in sh:
        pair = [ac.rtvd(sh[meth][a], sh[meth][b]) for a, b in itertools.combinations(ac.COMPLEX, 2)]
        rho = [ac.spearman_exact(sh[meth][a], sh[meth][b])[0] for a, b in itertools.combinations(ac.COMPLEX, 2)]
        out[f"max_rtvd_between_models_{meth}"] = max(pair)
        out[f"min_spearman_between_models_{meth}"] = min(rho)
        out[f"mean_rtvd_to_truth_{meth}"] = np.mean([ac.rtvd(sh[meth][m], sh[meth]["TRUE"]) for m in ac.COMPLEX])
    out["max_estimator_gap"] = max(ac.rtvd(sh["interventional"][m], sh["conditional"][m]) for m in ac.COMPLEX)
    out["seconds"] = time.time() - t0
    return out


def run(a):
    os.makedirs(a.out, exist_ok=True)
    f = f"{a.out}/simulation_runs.csv"
    done = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()
    have = set() if done.empty else set(zip(done.U_target, done.mechanism, done.signal.astype(float), done.rep))
    jobs = [(U, m, s, r, a.n, a.folds) for r in range(a.reps) for m in MECH for s in S_GRID for U in U_GRID
            if (U, m, float(s), r) not in have]
    print(f"{len(jobs)} runs to do ({len(have)} cached)", flush=True)
    rows = [] if done.empty else done.to_dict("records")
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(one_run, jobs), 1):
            rows.append(res)
            if i % 4 == 0 or i == len(jobs):
                pd.DataFrame(rows).to_csv(f, index=False)
                print(f"  {i}/{len(jobs)}  last: U={res['U_target']} {res['mechanism']} s={res['signal']} "
                      f"({res.get('seconds', 0):.0f} s)", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def youden(score, label, higher_is_risk=True):
    """Threshold on `score` that best separates label==1; returns thr, sens, spec, auc."""
    from sklearn.metrics import roc_auc_score
    s = np.asarray(score, float) * (1 if higher_is_risk else -1)
    lab = np.asarray(label, int)
    if lab.min() == lab.max():
        return dict(threshold=np.nan, sensitivity=np.nan, specificity=np.nan, auc=np.nan)
    best = (-1, None)
    for t in np.unique(s):
        pred = s >= t
        se = (pred & (lab == 1)).sum() / (lab == 1).sum()
        sp = (~pred & (lab == 0)).sum() / (lab == 0).sum()
        if se + sp - 1 > best[0]:
            best = (se + sp - 1, (t, se, sp))
    t, se, sp = best[1]
    return dict(threshold=t * (1 if higher_is_risk else -1), sensitivity=se, specificity=sp,
                auc=roc_auc_score(lab, s))


def at_threshold(score, label, thr, higher_is_risk=True):
    s, lab = np.asarray(score, float), np.asarray(label, int)
    pred = s >= thr if higher_is_risk else s <= thr
    se = (pred & (lab == 1)).sum() / max((lab == 1).sum(), 1)
    sp = (~pred & (lab == 0)).sum() / max((lab == 0).sum(), 1)
    return dict(threshold=thr, sensitivity=se, specificity=sp)


def summarise(df, out):
    df = df[df.get("error").isna()] if "error" in df else df
    df = df.copy()
    df["signal_label"] = df.signal.map(lambda s: "deterministic" if np.isinf(s) else f"s={s:g}")
    # Problem definitions (fixed a priori, documented in the paper)
    df["problem_generalisation"] = (df.heldout_auc_spread >= 0.05).astype(int)
    # Explanation problems are judged against the ground truth (true risk function):
    # attribution error = mean relative TVD of RF, XGBoost and DNN to the truth, same estimator.
    df["problem_explanation_conditional"] = (df.mean_rtvd_to_truth_conditional > EPS).astype(int)
    df["problem_explanation_interventional"] = (df.mean_rtvd_to_truth_interventional > EPS).astype(int)
    df["problem_explanation"] = df.problem_explanation_interventional
    df["any_problem"] = ((df.problem_generalisation + df.problem_explanation) > 0).astype(int)
    df.to_csv(f"{out}/simulation_runs_labelled.csv", index=False)

    cell = df.groupby(["mechanism", "signal_label", "U_target"]).agg(
        coverage_pct=("coverage_pct", "mean"),
        det_rows_pct=("rows_in_deterministic_pct", "mean"),
        random_auc_spread=("random_auc_spread", "mean"),
        heldout_auc_spread=("heldout_auc_spread", "mean"),
        best_complex_minus_logreg=("heldout_best_complex_minus_logreg", "mean"),
        rtvd_int=("max_rtvd_between_models_interventional", "mean"),
        rtvd_cond=("max_rtvd_between_models_conditional", "mean"),
        estimator_gap=("max_estimator_gap", "mean"),
        off_support=("off_support_mass", "mean"),
        rtvd_truth_int=("mean_rtvd_to_truth_interventional", "mean"),
        rtvd_truth_cond=("mean_rtvd_to_truth_conditional", "mean"),
        n=("rep", "size")).reset_index()
    cell.to_csv(f"{out}/simulation_cells.csv", index=False)

    # Calibration of gate quantities
    rows = []
    tests = [("coverage_pct", False, "problem_generalisation", 10.0),
             ("rows_in_deterministic_pct", True, "problem_generalisation", 50.0),
             ("max_rtvd_between_models_conditional", True, "problem_explanation_conditional", 0.10),
             ("max_rtvd_between_models_interventional", True, "problem_explanation_interventional", None),
             ("off_support_mass", True, "problem_explanation_interventional", 0.30),
             ("max_estimator_gap", True, "problem_explanation_interventional", None),
             ("coverage_pct", False, "problem_explanation_interventional", 10.0)]
    rng = np.random.default_rng(2026)
    for score, hi, target, paper_thr in tests:
        y = youden(df[score], df[target], hi)
        r = {"quantity": score, "problem": target, "epsilon": EPS, "prevalence_of_problem": df[target].mean(),
             "auc": y["auc"], "youden_threshold": y["threshold"],
             "youden_sensitivity": y["sensitivity"], "youden_specificity": y["specificity"]}
        # 2,000-resample bootstrap of AUC and Youden threshold
        s_, l_ = df[score].values, df[target].values
        ba, bt = [], []
        for _ in range(2000):
            i = rng.integers(len(s_), size=len(s_))
            if l_[i].min() == l_[i].max():
                continue
            yy = youden(s_[i], l_[i], hi)
            ba.append(yy["auc"]); bt.append(yy["threshold"])
        r.update({"auc_ci_low": np.percentile(ba, 2.5), "auc_ci_high": np.percentile(ba, 97.5),
                  "thr_ci_low": np.percentile(bt, 2.5), "thr_ci_high": np.percentile(bt, 97.5)})
        # leave-one-replicate-out: threshold fitted on two replicates, assessed on the third
        pred = np.zeros(len(df), bool); thrs = []
        for rep in sorted(df.rep.unique()):
            tr = (df.rep != rep).values
            t_ = youden(s_[tr], l_[tr], hi)["threshold"]; thrs.append(t_)
            pred[~tr] = (s_[~tr] >= t_) if hi else (s_[~tr] <= t_)
        r.update({"loro_thresholds": ";".join(f"{v:.3f}" for v in thrs),
                  "loro_sensitivity": (pred & (l_ == 1)).sum() / max((l_ == 1).sum(), 1),
                  "loro_specificity": (~pred & (l_ == 0)).sum() / max((l_ == 0).sum(), 1)})
        if paper_thr is not None:
            p = at_threshold(df[score], df[target], paper_thr, hi)
            r.update({"paper_threshold": paper_thr, "paper_sensitivity": p["sensitivity"],
                      "paper_specificity": p["specificity"]})
        rows.append(r)
    cal = pd.DataFrame(rows)
    cal.to_csv(f"{out}/simulation_calibration.csv", index=False)

    # Sensitivity of the G4 thresholds to the tolerance epsilon
    sens = []
    for eps in EPS_SENS:
        for score, truth in [("max_rtvd_between_models_conditional", "mean_rtvd_to_truth_conditional"),
                             ("max_rtvd_between_models_interventional", "mean_rtvd_to_truth_interventional"),
                             ("off_support_mass", "mean_rtvd_to_truth_interventional")]:
            y = youden(df[score], (df[truth] > eps).astype(int), True)
            sens.append({"epsilon": eps, "quantity": score, "truth": truth, **y})
    pd.DataFrame(sens).to_csv(f"{out}/simulation_epsilon_sensitivity.csv", index=False)

    # Correlations between gate quantities and ground-truth explanation error
    cor = df[["coverage_pct", "rows_in_deterministic_pct", "off_support_mass", "max_estimator_gap",
              "max_rtvd_between_models_interventional", "max_rtvd_between_models_conditional",
              "heldout_auc_spread", "mean_rtvd_to_truth_interventional",
              "mean_rtvd_to_truth_conditional"]].corr(method="spearman")
    cor.to_csv(f"{out}/simulation_spearman.csv")
    bins = pd.cut(df.coverage_pct, [0, 5, 10, 25, 50, 100.01],
                  labels=["<=5%", "5-10%", "10-25%", "25-50%", ">50%"])
    bt = df.groupby(bins, observed=True).agg(
        datasets=("rep", "size"),
        heldout_auc_spread_median=("heldout_auc_spread", "median"),
        share_unstable_generalisation=("problem_generalisation", "mean"),
        off_support_mass_median=("off_support_mass", "median"),
        rtvd_between_interventional_median=("max_rtvd_between_models_interventional", "median"),
        rtvd_between_conditional_median=("max_rtvd_between_models_conditional", "median"),
        estimator_gap_median=("max_estimator_gap", "median"),
        rtvd_to_truth_interventional_median=("mean_rtvd_to_truth_interventional", "median"),
        rtvd_to_truth_conditional_median=("mean_rtvd_to_truth_conditional", "median"),
        share_error_conditional=("problem_explanation_conditional", "mean"),
        share_error_interventional=("problem_explanation_interventional", "mean"),
        share_fail_G4a=("max_rtvd_between_models_conditional", lambda v: (v > 0.15).mean()),
        share_fail_G4b=("max_rtvd_between_models_interventional", lambda v: (v > 0.30).mean()))
    bt.to_csv(f"{out}/simulation_by_coverage.csv")
    print(bt.round(3).to_string())
    print(cell.round(3).to_string(index=False))
    print("\nCalibration\n", cal.round(3).to_string(index=False))
    figures(df, cell, out)
    return cell, cal


def figures(df, cell, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    cols = {"s=0.5": "#56B4E9", "s=1.5": "#009E73", "s=5": "#E69F00", "deterministic": "#D55E00"}
    mk = {"additive": "o", "arbitrary": "^"}
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 4.75), dpi=300, sharex=True)
    panels = [("heldout_auc_spread", "(a) Held-out AUC\nspread"),
              ("max_rtvd_between_models_interventional", "(b) Between-model\nrTVD, interventional"),
              ("max_rtvd_between_models_conditional", "(c) Between-model\nrTVD, conditional")]
    for ax, (col, lab) in zip(axes, panels):
        for (mech, sl), d in df.groupby(["mechanism", "signal_label"]):
            g = d.groupby("U_target")[[col, "coverage_pct"]].mean()
            ax.plot(g.coverage_pct, g[col], marker=mk[mech], ms=3, lw=0.9, color=cols[sl],
                    ls="-" if mech == "additive" else "--", label=f"{mech}, {sl}")
        ax.set_xscale("log")
        ax.axvline(10, color="#777777", lw=0.7, ls=":")
        ax.axvline(25, color="#777777", lw=0.7, ls="--")
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
        ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 25, 50, 100]))
        ax.xaxis.set_major_formatter(FixedFormatter(["2", "5", "10", "25", "50", "100"]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(ylabel=lab)
    axes[-1].set_xlabel("Coverage $U/\\min(2^k, N)$ (%), log scale")
    axes[1].axhline(0.10, color="#777777", lw=0.7, ls=":")   # original threshold
    axes[1].axhline(0.30, color="#777777", lw=0.7, ls="--")  # revised G4b
    axes[2].axhline(0.10, color="#777777", lw=0.7, ls=":")   # original G4a
    axes[2].axhline(0.15, color="#777777", lw=0.7, ls="--")  # revised G4a
    axes[0].axhline(0.05, color="#777777", lw=0.7, ls=":")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(f"{out}/fig_simulation.png", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/simulation")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    if a.summarise_only:
        df = pd.read_csv(f"{a.out}/simulation_runs.csv")
    else:
        df = run(a)
    summarise(df, a.out)
    json.dump(vars(a), open(f"{a.out}/simulation_settings.json", "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
