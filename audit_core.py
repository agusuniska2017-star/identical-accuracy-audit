"""
audit_core.py - shared library for the JACOST revision
"Identical Accuracy Is Not Evidence: Auditing Data Structure and Explanation
Consistency in Lung-Disease Risk Models".

Everything that the manuscript reports is computed from the functions in this
file, so that ONE definition of every model (including the single DNN) is used
in every analysis (random split, held-out combinations, uncertainty, Shapley).

Key design choices
------------------
* Features are binary. Each feature combination is encoded as an integer
  code = sum_j x_j * 2**j, so a model can be evaluated once on the full grid
  of 2**k points and every later step (held-out scoring, Shapley values) is a
  table lookup. This makes exact Shapley values with the FULL background
  cheap (no subsampling of explained points or background is needed).
* Two exact Shapley value functions are implemented:
    - interventional (marginal): v_x(S) = E_b[ f(x_S, b_notS) ]
    - conditional (observational, on-support, empirical):
          v_x(S) = E[ f(C) | C_S = x_S ],  C ~ empirical training combinations
  The conditional version only ever evaluates a model on combinations that
  occur in the training data.
* "Off-support mass" = Shapley-weighted share of interventional evaluations
  that fall on combinations never observed in training.
"""
from __future__ import annotations

import itertools
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

REF = "LogReg"
N_JOBS = -1  # set to 1 when running several processes in parallel
MODEL_ORDER = ["LogReg", "RF", "XGB", "DNN", "Lookup"]
COMPLEX = ["RF", "XGB", "DNN"]


# --------------------------------------------------------------------------
# Data handling
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    name: str
    X: np.ndarray            # (N, k) 0/1 float
    y: np.ndarray            # (N,) 0/1 int
    features: list
    coding: pd.DataFrame     # feature, value_0, value_1

    @property
    def k(self):
        return self.X.shape[1]

    @property
    def codes(self):
        return encode(self.X)


def encode(X: np.ndarray) -> np.ndarray:
    """Integer code of each binary row: sum_j x_j 2**j."""
    w = (1 << np.arange(X.shape[1])).astype(np.int64)
    return (X.astype(np.int64) * w).sum(axis=1)


def grid(k: int) -> np.ndarray:
    """All 2**k binary points, row i has code i."""
    c = np.arange(2 ** k, dtype=np.int64)
    return ((c[:, None] >> np.arange(k)) & 1).astype(float)


def load_dataset(csv, target, positive, features, name="data", one_values=None):
    """Read a CSV and code each feature 0/1.

    one_values: optional dict {feature: value that is coded 1}. If omitted for a
    feature, codes follow order of first appearance (pd.factorize), which is what
    the original scripts did; the mapping is returned so it can be reported.
    """
    df = pd.read_csv(csv)
    miss = [c for c in features + [target] if c not in df.columns]
    if miss:
        raise SystemExit(f"Columns not found: {miss}. Available: {list(df.columns)}")
    y = (df[target].astype(str).str.strip() == str(positive)).astype(int).values
    if y.sum() == 0:
        raise SystemExit(f"No row has {target} == {positive!r}. Values: {df[target].unique()[:10]}")
    cols, rows = [], []
    one_values = one_values or {}
    for f in features:
        s = df[f].astype(str).str.strip()
        vals = list(pd.unique(s))
        if len(vals) != 2:
            raise SystemExit(f"Feature {f!r} must be binary, found {len(vals)} values: {vals[:10]}"
                             " (an ID/row-number column was probably passed as a feature)")
        if f in one_values:
            one = str(one_values[f])
            if one not in vals:
                raise SystemExit(f"Value {one!r} not found in {f!r}; values are {vals}")
            zero = [v for v in vals if v != one][0]
        else:
            zero, one = vals[0], vals[1]
        cols.append((s == one).astype(float).values)
        rows.append({"feature": f, "coded_0": zero, "coded_1": one})
    X = np.column_stack(cols)
    return Dataset(name, X, y, list(features), pd.DataFrame(rows))


# --------------------------------------------------------------------------
# Models - ONE definition, used everywhere
# --------------------------------------------------------------------------
class Lookup(BaseEstimator, ClassifierMixin):
    """Predicts the training P(Yes) of the row's combination.

    Unseen combination: UNWEIGHTED mean of P(Yes) over all training combinations
    at the minimum Hamming distance (ties are averaged; each tied combination
    counts once, regardless of its number of rows).
    """

    def fit(self, X, y):
        c = encode(X)
        keys, inv = np.unique(c, return_inverse=True)
        self.k_ = X.shape[1]
        self.keys_ = keys
        self.p_ = np.bincount(inv, weights=y) / np.bincount(inv)
        self.classes_ = np.array([0, 1])
        self.key_bits_ = ((keys[:, None] >> np.arange(self.k_)) & 1)
        return self

    def _p_codes(self, codes):
        u, inv = np.unique(codes, return_inverse=True)
        out = np.empty(len(u))
        lut = dict(zip(self.keys_.tolist(), self.p_.tolist()))
        for i, c in enumerate(u.tolist()):
            if c in lut:
                out[i] = lut[c]
            else:
                bits = (c >> np.arange(self.k_)) & 1
                d = (self.key_bits_ != bits).sum(axis=1)
                out[i] = self.p_[d == d.min()].mean()
        return out[inv]

    def predict_proba(self, X):
        p = self._p_codes(encode(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class KerasDNN(BaseEstimator, ClassifierMixin):
    """Optional Keras version of the DNN (64-32-16 ReLU, dropout 0.2, Adam 1e-3,
    batch 64, <=100 epochs, early stopping patience 10 on a 20% validation split).
    Only used when --dnn keras is given; then it is used in EVERY analysis."""

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, X, y):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import keras
        keras.utils.set_random_seed(self.seed)
        m = keras.Sequential([
            keras.Input(shape=(X.shape[1],)),
            keras.layers.Dense(64, activation="relu"), keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation="relu"), keras.layers.Dropout(0.2),
            keras.layers.Dense(16, activation="relu"), keras.layers.Dropout(0.2),
            keras.layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
        es = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
        m.fit(X, y, epochs=100, batch_size=64, validation_split=0.2, callbacks=[es], verbose=0)
        self.model_ = m
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.model_.predict(X, verbose=0, batch_size=4096).ravel()
        return np.column_stack([1 - p, p])


def make_models(seed=42, dnn="mlp"):
    """The five models used in ALL analyses of the revised manuscript."""
    if dnn == "keras":
        dnn_model = KerasDNN(seed=seed)
    else:
        # scikit-learn MLP with the same architecture and optimiser settings as
        # the Keras network, minus dropout (L2 alpha=1e-4 instead).
        dnn_model = MLPClassifier(hidden_layer_sizes=(64, 32, 16), activation="relu",
                                  solver="adam", learning_rate_init=1e-3, batch_size=64,
                                  max_iter=100, early_stopping=True, validation_fraction=0.2,
                                  n_iter_no_change=10, alpha=1e-4, random_state=seed)
    m = {
        "LogReg": LogisticRegression(max_iter=1000),
        "RF": RandomForestClassifier(n_estimators=300, max_depth=12, random_state=seed, n_jobs=N_JOBS),
        "XGB": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                             random_state=seed, n_jobs=N_JOBS, verbosity=0),
        "DNN": dnn_model,
        "Lookup": Lookup(),
    }
    return m


def fit_grid(model, X, y, k):
    """Fit and return predicted P(Yes) on every one of the 2**k grid points.
    If the training fold contains a single class (possible when a deterministic
    combination is held out), every model predicts that class's rate."""
    if len(np.unique(y)) < 2:
        return np.full(2 ** k, float(np.mean(y)))
    model.fit(X, y)
    return model.predict_proba(grid(k))[:, 1]


# --------------------------------------------------------------------------
# 1. Feature-combination audit
# --------------------------------------------------------------------------
def entropy_bits(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return np.where((p <= 1e-12) | (p >= 1 - 1e-12), 0.0, h)


def combo_table(codes, y):
    keys, inv = np.unique(codes, return_inverse=True)
    n = np.bincount(inv)
    pos = np.bincount(inv, weights=y)
    return pd.DataFrame({"code": keys, "n": n, "pos": pos, "p": pos / n})


def audit(ds: Dataset, test_size=0.2, seed=42):
    c, y, N, k = ds.codes, ds.y, len(ds.y), ds.k
    t = combo_table(c, y)
    det = (t.p == 0) | (t.p == 1)
    U = len(t)
    bayes = float((t.n * np.maximum(t.p, 1 - t.p)).sum() / N)
    p_row = t.set_index("code").p.loc[c].values
    tr, te = train_test_split(np.arange(N), test_size=test_size, stratify=y, random_state=seed)
    seen = np.isin(c[te], np.unique(c[tr])).mean()
    out = {
        "rows": N, "k": k, "possible_combinations": 2 ** k, "observed_combinations": U,
        "coverage_pct": 100 * U / min(2 ** k, N),
        "deterministic_combinations": int(det.sum()),
        "rows_in_deterministic_pct": 100 * t.n[det].sum() / N,
        "mean_label_entropy_bits": float((t.n * entropy_bits(t.p.values)).sum() / N),
        "prevalence_pct": 100 * y.mean(),
        "bayes_accuracy_ceiling_pct": 100 * bayes,
        "majority_class_accuracy_pct": 100 * max(y.mean(), 1 - y.mean()),
        "insample_auc_ceiling": roc_auc_score(y, p_row),
        "test_combinations_seen_in_training_pct": 100 * seen,
    }
    marg = []
    for j, f in enumerate(ds.features):
        x = ds.X[:, j]
        r1, r0 = y[x == 1].mean(), y[x == 0].mean()
        marg.append({"feature": f, "coded_0": ds.coding.coded_0[j], "coded_1": ds.coding.coded_1[j],
                     "P(Yes|0)": r0, "P(Yes|1)": r1, "difference_1_minus_0": r1 - r0,
                     "share_coded_1": x.mean()})
    return out, pd.DataFrame(marg), t


# --------------------------------------------------------------------------
# 2-3. Random split and held-out combinations
# --------------------------------------------------------------------------
def binary_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    two = len(np.unique(y)) == 2
    return {"accuracy": accuracy_score(y, yhat),
            "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0),
            "f1": f1_score(y, yhat, zero_division=0),
            "auc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan,
            "brier": brier_score_loss(y, p)}


def random_split_predictions(ds, seed_model=42, seed_split=42, dnn="mlp", test_size=0.2):
    idx = np.arange(len(ds.y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=ds.y, random_state=seed_split)
    preds, grids = {}, {}
    for name, m in make_models(seed_model, dnn).items():
        F = fit_grid(m, ds.X[tr], ds.y[tr], ds.k)
        grids[name] = F
        preds[name] = F[ds.codes[te]]
    return tr, te, preds, grids


def heldout_splitter(U, n_folds=10):
    return ("leave-one-combination-out", LeaveOneGroupOut()) if U <= 20 else \
           (f"GroupKFold({n_folds})", GroupKFold(n_splits=n_folds))


def heldout_predictions(ds, seed=42, dnn="mlp", n_folds=10):
    g = ds.codes
    U = len(np.unique(g))
    label, sp = heldout_splitter(U, n_folds)
    preds = {k: np.zeros(len(ds.y)) for k in MODEL_ORDER}
    for tr, te in sp.split(ds.X, ds.y, g):
        for name, m in make_models(seed, dnn).items():
            F = fit_grid(m, ds.X[tr], ds.y[tr], ds.k)
            preds[name][te] = F[g[te]]
    return label, preds


def heldout_metrics(y, p, g):
    yhat = (p >= 0.5).astype(int)
    df = pd.DataFrame({"g": g, "ok": (yhat == y).astype(float)})
    macro = df.groupby("g").ok.mean().mean()
    worst = df.groupby("g").ok.mean().min()
    return {"pooled_accuracy": (yhat == y).mean(), "pooled_auc": roc_auc_score(y, p),
            "macro_accuracy_over_combinations": macro, "worst_combination_accuracy": worst}


# --------------------------------------------------------------------------
# 4. Uncertainty
# --------------------------------------------------------------------------
def cluster_bootstrap(y, preds, g, B=2000, seed=42):
    """Resample whole combinations with replacement; CI of AUC and of AUC - LogReg."""
    rng = np.random.default_rng(seed)
    groups = np.unique(g)
    idx_by = {k: np.where(g == k)[0] for k in groups}
    res = {k: [] for k in preds}
    diff = {k: [] for k in preds if k != REF}
    kept = 0
    for _ in range(B):
        pick = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([idx_by[k] for k in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        kept += 1
        a = {k: roc_auc_score(yy, p[idx]) for k, p in preds.items()}
        for k in preds:
            res[k].append(a[k])
            if k != REF:
                diff[k].append(a[k] - a[REF])
    ci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return {k: ci(v) for k, v in res.items()}, {k: ci(v) for k, v in diff.items()}, kept


def paired_bootstrap(y, preds, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    diff = {k: [] for k in preds if k != REF}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 2:
            continue
        base = roc_auc_score(y[i], preds[REF][i])
        for k in diff:
            diff[k].append(roc_auc_score(y[i], preds[k][i]) - base)
    return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in diff.items()}


# --------------------------------------------------------------------------
# 5. Exact Shapley values (interventional and conditional)
# --------------------------------------------------------------------------
def _popcount(a):
    a = np.asarray(a, dtype=np.int64)
    return np.array([bin(int(v)).count("1") for v in a])


def shapley_from_values(v, k):
    """v: (2**k, U) value of each coalition mask for each explained point.
    Returns phi: (U, k)."""
    masks = np.arange(2 ** k)
    size = _popcount(masks)
    w = np.array([math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
                  if s < k else 0.0 for s in size])
    phi = np.zeros((v.shape[1], k))
    for j in range(k):
        bit = 1 << j
        m = masks[(masks & bit) == 0]
        phi[:, j] = (w[m][:, None] * (v[m | bit] - v[m])).sum(axis=0)
    return phi


def values_interventional(F, x_codes, b_codes, b_w, k, support=None):
    """v[m, x] = sum_b w_b F[(x & m) | (b & ~m)]. Also returns off-support mass
    per mask (weighted share of hybrid points not in `support`)."""
    full = (1 << k) - 1
    b_w = b_w / b_w.sum()
    v = np.empty((2 ** k, len(x_codes)))
    off = np.zeros((2 ** k, len(x_codes)))
    xc = x_codes[:, None]
    bc = b_codes[None, :]
    for m in range(2 ** k):
        h = (xc & m) | (bc & (full ^ m))
        v[m] = F[h] @ b_w
        if support is not None:
            off[m] = (~support[h]).astype(float) @ b_w
    return v, off


def values_conditional(F, x_codes, d_codes, d_w, k):
    """v[m, x] = E[F(C) | C & m == x & m], C ~ empirical (d_codes, d_w)."""
    v = np.empty((2 ** k, len(x_codes)))
    for m in range(2 ** k):
        key_d = d_codes & m
        s = pd.DataFrame({"key": key_d, "fw": F[d_codes] * d_w, "w": d_w}).groupby("key").sum()
        mean = (s.fw / s.w)
        v[m] = mean.reindex(x_codes & m).values
    if np.isnan(v).any():
        raise RuntimeError("conditional value undefined: an explained point is outside the data")
    return v


def shapley_importance(F, codes_train, y_train, k, method="interventional"):
    """Exact Shapley values for every observed training combination, explained
    against the full frequency-weighted training distribution."""
    t = combo_table(codes_train, y_train)
    x = t.code.values.astype(np.int64)
    w = t.n.values.astype(float)
    support = np.zeros(2 ** k, dtype=bool)
    support[x] = True
    osm = np.nan
    if method == "interventional":
        v, off = values_interventional(F, x, x, w, k, support)
        size = _popcount(np.arange(2 ** k))
        # Shapley-weighted average over coalitions: each size equally weighted
        cw = np.array([1.0 / ((k + 1) * math.comb(k, s)) for s in size])
        osm = float(((cw[:, None] * off).sum(axis=0) * w).sum() / w.sum())
    elif method == "conditional":
        v = values_conditional(F, x, x, w, k)
    else:
        raise ValueError(method)
    phi = shapley_from_values(v, k)
    # efficiency check: sum_j phi_j(x) = v(full) - v(empty)
    eff = np.abs(phi.sum(axis=1) - (v[-1] - v[0])).max()
    assert eff < 1e-8, f"Shapley efficiency violated ({eff})"
    imp = (np.abs(phi) * w[:, None]).sum(axis=0) / w.sum()
    share = 100 * imp / imp.sum() if imp.sum() > 0 else np.full(k, 100 / k)
    xbits = ((x[:, None] >> np.arange(k)) & 1).astype(float)
    direction = np.array([weighted_corr(xbits[:, j], phi[:, j], w) for j in range(k)])
    return {"share": share, "direction": direction, "phi": phi, "codes": x, "weights": w,
            "off_support_mass": osm}


def weighted_corr(a, b, w):
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    va, vb = (w * (a - ma) ** 2).sum(), (w * (b - mb) ** 2).sum()
    if va <= 0 or vb <= 0:
        return np.nan
    return float((w * (a - ma) * (b - mb)).sum() / np.sqrt(va * vb))


# --------------------------------------------------------------------------
# 6. Agreement
# --------------------------------------------------------------------------
def tvd(a, b):
    return 0.5 * np.abs(np.asarray(a) - np.asarray(b)).sum()


def rtvd(a, b):
    k = len(a)
    u = np.full(k, 100.0 / k)
    den = 0.5 * (tvd(a, u) + tvd(b, u))
    return tvd(a, b) / den if den > 0 else np.nan


_PERM_CACHE = {}


def spearman_exact(a, b):
    """Spearman rho with exact permutation p-value (all k! permutations)."""
    ra = pd.Series(a).rank().values
    rb = pd.Series(b).rank().values
    rho = np.corrcoef(ra, rb)[0, 1]
    k = len(a)
    if k > 10:
        from scipy.stats import spearmanr
        return rho, spearmanr(a, b).pvalue
    key = k
    if key not in _PERM_CACHE:
        _PERM_CACHE[key] = np.array(list(itertools.permutations(range(k))), dtype=np.int8)
    P = _PERM_CACHE[key]
    rbp = rb[P]
    ra_c = ra - ra.mean()
    rbp_c = rbp - rbp.mean(axis=1, keepdims=True)
    num = (rbp_c * ra_c).sum(axis=1)
    den = np.sqrt((ra_c ** 2).sum() * (rbp_c ** 2).sum(axis=1))
    rhos = num / den
    p = float((np.abs(rhos) >= abs(rho) - 1e-12).mean())
    return float(rho), p


def agreement_table(shares: dict, directions: dict, ref="Lookup", models=COMPLEX, min_share=2.0):
    """Pairwise agreement. Direction signs are compared only on 'material'
    features (share >= min_share % in both models), because the sign of a
    feature with near-zero attribution is not meaningful."""
    rows = []
    pairs = [(m, ref) for m in models] + list(itertools.combinations(models, 2))
    for a, b in pairs:
        rho, p = spearman_exact(shares[a], shares[b])
        da, db = np.sign(directions[a]), np.sign(directions[b])
        mat = (np.asarray(shares[a]) >= min_share) & (np.asarray(shares[b]) >= min_share)
        rows.append({"pair": f"{a}-{b}", "spearman_rho": rho, "exact_p": p,
                     "tvd_points": tvd(shares[a], shares[b]), "relative_tvd": rtvd(shares[a], shares[b]),
                     "direction_sign_agreement": float(np.mean(da[mat] == db[mat])) if mat.any() else np.nan,
                     "n_material_features": int(mat.sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. Gates (provisional, thresholds are parameters)
# --------------------------------------------------------------------------
DEFAULT_GATES = {
    "G2_min_coverage_pct": 25.0,   # revised after the simulation (Youden-optimal)
    "G2_max_deterministic_rows_pct": 50.0,
    "G3_min_auc_gain": 0.01,
    "G4_max_relative_tvd": 0.15,        # G4a; calibrated against conditional attribution error
    "G4_min_spearman": 0.90,
    "G4b_max_relative_tvd_interventional": 0.30,  # calibrated against interventional attribution error
}


def evaluate_gates(aud, heldout_auc, agree_cond, agree_int, off_support_mass, provenance_documented,
                   thr=DEFAULT_GATES):
    """G4a and G4b are calibrated in the simulation against attribution error relative to the
    true risk function (mean relative TVD to the truth > 0.20). G4a gates between-model agreement
    under the conditional estimator, G4b under the interventional estimator. The off-support mass
    is reported (not gated) as the diagnosis of whether a G4b failure stems from extrapolation;
    the estimator gap is reported, not gated (on BRFSS it is ~0.24 even for the lookup rule)."""
    g = {}
    g["G1_provenance"] = "Met" if provenance_documented else "Not met"
    ok2 = aud["coverage_pct"] >= thr["G2_min_coverage_pct"] and \
        aud["rows_in_deterministic_pct"] <= thr["G2_max_deterministic_rows_pct"]
    g["G2_structure"] = "Pass" if ok2 else "Flagged"
    best = max(heldout_auc[m] for m in COMPLEX)
    base = max(heldout_auc[REF], heldout_auc["Lookup"])
    g["G3_simple_baseline"] = "Complex model passes" if best - base >= thr["G3_min_auc_gain"] \
        else "No complex model passes"
    between = agree_cond[agree_cond.pair.str.count("Lookup") == 0]
    ok4 = (between.relative_tvd.max() <= thr["G4_max_relative_tvd"]) and \
          (between.spearman_rho.min() >= thr["G4_min_spearman"]) and \
          (between.direction_sign_agreement.min() == 1.0)
    between_int = agree_int[agree_int.pair.str.count("Lookup") == 0]
    ok4b = between_int.relative_tvd.max() <= thr["G4b_max_relative_tvd_interventional"]
    g["G4a_explanation_consistency_on_support"] = "Pass" if ok4 else "Fail"
    g["G4b_interventional_consistency"] = "Pass" if ok4b else "Fail"
    g["G4b_off_support_mass_reported"] = off_support_mass
    return g


def timer():
    t0 = time.time()
    return lambda: time.time() - t0
