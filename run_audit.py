"""
run_audit.py - runs the complete five-part protocol on ONE dataset and writes
every table and figure used in the revised manuscript.

Example (Google Colab):
  python run_audit.py --config configs/kaggle.json --out results/kaggle
  python run_audit.py --config configs/brfss.json  --out results/brfss

Long steps (held-out evaluation for each seed) are cached in <out>/cache, so a
disconnected Colab session can be resumed by running the same command again.

Outputs in <out>/:
  coding.csv                      0/1 coding of every feature (report in Sec. 2.1)
  table_audit.csv                 Table 2
  marginal_rates.csv              marginal P(Yes | feature) (Kaggle label pattern)
  combinations.csv                every observed combination with n and P(Yes)
  table_random_split.csv          Table 3 (+ mean/SD over seeds)
  table_random_split_ci.csv       paired bootstrap CI of AUC difference vs LogReg
  table_heldout.csv               Table 4 (pooled acc, pooled AUC, macro acc, worst acc; mean/SD over seeds)
  table_heldout_ci.csv            Table 5 (cluster bootstrap CI)
  importance_interventional.csv   Table 6/7 (mean and SD over repetitions)
  importance_conditional.csv      new table (on-support Shapley)
  agreement_interventional.csv    Table 8
  agreement_conditional.csv       new
  estimator_gap.csv               rTVD(interventional, conditional) per model
  gates.json                      automatic evaluation of G1-G4
  run_info.json                   versions, timings, settings
  fig_*.png                       figures (300 dpi)
"""
import argparse
import json
import os
import platform
import sys

import numpy as np
import pandas as pd

import audit_core as ac


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON with csv, target, positive, features, ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=10, help="model seeds 42..42+seeds-1")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--dnn", choices=["mlp", "keras"], default="mlp",
                    help="DNN implementation, used in EVERY analysis")
    ap.add_argument("--folds", type=int, default=10, help="GroupKFold folds when U > 20")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)
    clock = ac.timer()
    timings = {}

    ds = ac.load_dataset(cfg["csv"], cfg["target"], cfg["positive"], cfg["features"],
                         cfg.get("name", "data"), cfg.get("one_values"))
    labels = cfg.get("labels", {f: f for f in ds.features})
    ds.coding.to_csv(f"{a.out}/coding.csv", index=False)
    log(f"[{ds.name}] N={len(ds.y)} k={ds.k} prevalence={ds.y.mean():.4f}")
    log(ds.coding.to_string(index=False))
    seeds = [42 + i for i in range(a.seeds)]

    # ---------------------------------------------------------------- 1 audit
    t = ac.timer()
    aud, marg, combos = ac.audit(ds)
    pd.Series(aud).to_csv(f"{a.out}/table_audit.csv", header=["value"])
    marg.to_csv(f"{a.out}/marginal_rates.csv", index=False)
    cb = combos.copy()
    bits = ((cb.code.values[:, None] >> np.arange(ds.k)) & 1)
    for j, f in enumerate(ds.features):
        cb[f] = bits[:, j]
    cb.sort_values("n", ascending=False).to_csv(f"{a.out}/combinations.csv", index=False)
    timings["audit_s"] = t()
    log("\n== Audit ==\n" + pd.Series(aud).to_string())
    log("\n== Marginal rates ==\n" + marg.round(4).to_string(index=False))

    # --------------------------------------------------------- 2 random split
    t = ac.timer()
    rows, per_seed = [], []
    grids42 = None
    for s in seeds:
        tr, te, preds, grids = ac.random_split_predictions(ds, seed_model=s, dnn=a.dnn)
        if s == 42:
            preds42, grids42, tr42, te42 = preds, grids, tr, te
        for m, p in preds.items():
            per_seed.append({"seed": s, "model": m, **ac.binary_metrics(ds.y[te], p)})
    ps = pd.DataFrame(per_seed)
    rs = ps.groupby("model").agg(["mean", "std"]).drop(columns="seed")
    rs.columns = [f"{c}_{s}" for c, s in rs.columns]
    rs = rs.loc[ac.MODEL_ORDER]
    rs.to_csv(f"{a.out}/table_random_split.csv")
    ci = ac.paired_bootstrap(ds.y[te42], preds42, B=a.boot)
    pd.DataFrame(ci, index=["ci_low", "ci_high"]).T.to_csv(f"{a.out}/table_random_split_ci.csv")
    pd.DataFrame({"y": ds.y[te42], **preds42}).to_csv(f"{a.out}/cache/random_split_preds_seed42.csv",
                                                      index=False)
    timings["random_split_s"] = t()
    log("\n== Random split (mean over seeds) ==\n" + rs.round(4).to_string())
    log("paired bootstrap CI (AUC - LogReg):", {k: tuple(round(x, 4) for x in v) for k, v in ci.items()})

    # ---------------------------------------------------- 3 held-out combos
    t = ac.timer()
    g = ds.codes
    ho_rows, first = [], None
    for s in seeds:
        f = f"{a.out}/cache/heldout_seed{s}_{a.dnn}.npz"
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            label, preds = str(z["label"]), {m: z[m] for m in ac.MODEL_ORDER}
        else:
            ts = ac.timer()
            label, preds = ac.heldout_predictions(ds, seed=s, dnn=a.dnn, n_folds=a.folds)
            np.savez(f, label=label, **preds)
            log(f"  held-out seed {s}: {ts():.0f} s")
        if s == 42:
            first = preds
        for m, p in preds.items():
            ho_rows.append({"seed": s, "model": m, **ac.heldout_metrics(ds.y, p, g)})
    ho = pd.DataFrame(ho_rows)
    hs = ho.groupby("model").agg(["mean", "std"]).drop(columns="seed")
    hs.columns = [f"{c}_{s}" for c, s in hs.columns]
    hs = hs.loc[ac.MODEL_ORDER]
    hs.insert(0, "splitter", label)
    hs.to_csv(f"{a.out}/table_heldout.csv")
    ho.to_csv(f"{a.out}/heldout_per_seed.csv", index=False)
    ci_auc, ci_diff, kept = ac.cluster_bootstrap(ds.y, first, g, B=a.boot)
    tab5 = pd.DataFrame({"auc_seed42": {m: ac.roc_auc_score(ds.y, first[m]) for m in ac.MODEL_ORDER},
                         "auc_ci_low": {m: ci_auc[m][0] for m in ac.MODEL_ORDER},
                         "auc_ci_high": {m: ci_auc[m][1] for m in ac.MODEL_ORDER},
                         "diff_vs_LogReg_ci_low": {m: ci_diff.get(m, (np.nan,))[0] for m in ac.MODEL_ORDER},
                         "diff_vs_LogReg_ci_high": {m: ci_diff.get(m, (np.nan, np.nan))[1] for m in ac.MODEL_ORDER}})
    tab5["valid_resamples"] = kept
    tab5.to_csv(f"{a.out}/table_heldout_ci.csv")
    pc = ds.y.mean()
    timings["heldout_s"] = t()
    log(f"\n== Held-out ({label}) mean over {len(seeds)} seeds ==\n" + hs.round(4).to_string())
    log("\n== Cluster bootstrap ==\n" + tab5.round(4).to_string())

    # ------------------------------------------------------- 4-5 Shapley
    t = ac.timer()
    support_codes = ds.codes[tr42]
    res = {"interventional": {}, "conditional": {}}
    rng = np.random.default_rng(0)
    for s in seeds:
        perm = rng.permutation(ds.k)          # shuffle column order each repetition
        inv = np.argsort(perm)
        Xp = ds.X[:, perm]
        codes_p = ac.encode(Xp)
        for m, model in ac.make_models(s, a.dnn).items():
            F = ac.fit_grid(model, Xp[tr42], ds.y[tr42], ds.k)
            for meth in res:
                r = ac.shapley_importance(F, codes_p[tr42], ds.y[tr42], ds.k, meth)
                res[meth].setdefault(m, []).append({"share": r["share"][inv], "direction": r["direction"][inv],
                                                    "osm": r["off_support_mass"]})
        log(f"  Shapley repetition seed {s} done")
    timings["shapley_s"] = t()

    summary = {}
    for meth, d in res.items():
        tab, shares, dirs = {}, {}, {}
        for m in ac.MODEL_ORDER:
            S = np.array([r["share"] for r in d[m]])
            D = np.array([r["direction"] for r in d[m]])
            shares[m], dirs[m] = S.mean(0), np.nanmean(D, 0)
            tab[f"{m}_mean"] = S.mean(0)
            tab[f"{m}_sd"] = S.std(0, ddof=1) if len(S) > 1 else np.zeros(ds.k)
            tab[f"{m}_direction"] = dirs[m]
        tab = pd.DataFrame(tab, index=[labels.get(f, f) for f in ds.features])
        tab = tab.sort_values("Lookup_mean", ascending=False)
        tab.to_csv(f"{a.out}/importance_{meth}.csv")
        agr = ac.agreement_table(shares, dirs)
        agr.to_csv(f"{a.out}/agreement_{meth}.csv", index=False)
        summary[meth] = {"shares": shares, "dirs": dirs, "agree": agr,
                         "max_sd": max(tab[[c for c in tab if c.endswith('_sd')]].max()),
                         "osm": np.mean([r["osm"] for r in d["RF"]]) if meth == "interventional" else 0.0}
        log(f"\n== Importance ({meth}) ==\n" + tab.round(2).to_string())
        log(f"== Agreement ({meth}) ==\n" + agr.round(3).to_string(index=False))

    gap = {m: ac.rtvd(summary["interventional"]["shares"][m], summary["conditional"]["shares"][m])
           for m in ac.MODEL_ORDER}
    pd.Series(gap, name="rTVD_interventional_vs_conditional").to_csv(f"{a.out}/estimator_gap.csv")
    log("\n== Estimator gap rTVD(interventional, conditional) ==\n", {k: round(v, 3) for k, v in gap.items()})
    log(f"Off-support mass of interventional evaluations: {summary['interventional']['osm']:.3f}")

    # ------------------------------------------------------------- gates
    ho_auc = hs["pooled_auc_mean"].to_dict()
    gates = ac.evaluate_gates(aud, ho_auc, summary["conditional"]["agree"],
                              summary["interventional"]["agree"],
                              summary["interventional"]["osm"], cfg.get("provenance_documented", False))
    gates["off_support_mass"] = summary["interventional"]["osm"]
    gates["max_between_model_rtvd_interventional"] = float(
        summary["interventional"]["agree"].query("~pair.str.contains('Lookup')").relative_tvd.max())
    gates["max_between_model_rtvd_conditional"] = float(
        summary["conditional"]["agree"].query("~pair.str.contains('Lookup')").relative_tvd.max())
    gates["max_estimator_gap_rtvd_complex_models"] = max(gap[m] for m in ac.COMPLEX)
    json.dump(gates, open(f"{a.out}/gates.json", "w"), indent=2)
    log("\n== Gates ==\n" + json.dumps(gates, indent=2))

    # ------------------------------------------------------------- info
    import sklearn, xgboost
    info = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "dnn": a.dnn, "seeds": seeds, "bootstrap_resamples": a.boot, "heldout_splitter": label,
            "timings_s": timings, "total_s": clock()}
    if a.dnn == "keras":
        import keras
        info["keras"] = keras.__version__
    json.dump(info, open(f"{a.out}/run_info.json", "w"), indent=2)

    if not a.no_figures:
        import make_figures
        make_figures.dataset_figures(a.out, ds, preds42, te42, first, summary, labels)
    log(f"\nDone in {clock():.0f} s. Results in {a.out}/")


if __name__ == "__main__":
    sys.exit(main())
