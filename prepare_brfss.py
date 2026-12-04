"""
prepare_brfss.py - builds the BRFSS 2024 comparator file (Table 1 of the paper).

  python prepare_brfss.py --out data/brfss_2024_100k.csv
  python prepare_brfss.py --parquet BRFSS_2024.parquet --out data/brfss_2024_100k.csv

Source: CDC BRFSS 2024 annual file (https://www.cdc.gov/brfss/annual_data/annual_data.htm),
read here from the Parquet mirror hesscl/quackrfss on Hugging Face for convenience.
Variable construction follows Table 1 exactly; any record with a missing,
"don't know" or "refused" code on any of the nine variables is dropped
(complete cases), then 100,000 rows are drawn at random (seed 42).
Output columns hold "Ya"/"Tidak" so that --positive Ya works for the target.
"""
import argparse
import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/hesscl/quackrfss/resolve/main/data/BRFSS_2024.parquet"

# name: (source columns, function mapping the raw frame -> 1/0/NaN)
def yes_no(col, yes=(1,), no=(2,)):
    return lambda d: np.where(d[col].isin(yes), 1.0, np.where(d[col].isin(no), 0.0, np.nan))


SPEC = {
    "COPD":       (["CHCCOPD3"], yes_no("CHCCOPD3")),
    "Usia65plus": (["_AGE65YR"], yes_no("_AGE65YR", yes=(2,), no=(1,))),
    "Wanita":     (["SEXVAR"],   yes_no("SEXVAR", yes=(2,), no=(1,))),
    "Merokok100": (["SMOKE100"], yes_no("SMOKE100")),
    "Bekerja":    (["EMPLOY1"],  yes_no("EMPLOY1", yes=(1, 2), no=(3, 4, 5, 6, 7, 8))),
    "Menikah":    (["MARITAL"],  yes_no("MARITAL", yes=(1, 6), no=(2, 3, 4, 5))),
    "Olahraga":   (["EXERANY2"], yes_no("EXERANY2")),
    "Asuransi":   (["_HLTHPL2"], yes_no("_HLTHPL2")),
}
COMORB = {"DIABETE4": ((1,), (2, 3, 4)), "CVDCRHD4": ((1,), (2,)),
          "CVDSTRK3": ((1,), (2,)), "CHCKDNY2": ((1,), (2,))}


def build(raw):
    out, report = pd.DataFrame(index=raw.index), []
    for name, (cols, fn) in SPEC.items():
        out[name] = fn(raw)
        v = out[name]
        report.append((name, "+".join(cols), v.notna().mean(), v.mean()))
    parts = [yes_no(c, yes=y, no=n)(raw) for c, (y, n) in COMORB.items()]
    P = np.column_stack(parts)
    valid = ~np.isnan(P).any(axis=1)
    out["Penyerta"] = np.where(valid, (np.nan_to_num(P) == 1).any(axis=1).astype(float), np.nan)
    report.append(("Penyerta", "+".join(COMORB), out["Penyerta"].notna().mean(), out["Penyerta"].mean()))
    return out, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=URL, help="local path or URL of BRFSS_2024.parquet")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/brfss_2024_100k.csv")
    a = ap.parse_args()

    cols = sorted({c for v in SPEC.values() for c in v[0]} | set(COMORB))
    print(f"Reading {a.parquet} ...")
    raw = pd.read_parquet(a.parquet, columns=cols)
    print(f"Records: {len(raw):,}")
    d, rep = build(raw)
    for name, src, valid, pos in rep:
        print(f"{name:11s} <- {src:36s} valid={100*valid:5.1f}%  yes={100*pos:5.1f}%")
    cc = d.dropna()
    print(f"\nComplete cases: {len(cc):,} ({100*len(cc)/len(d):.1f}%), COPD prevalence {100*cc.COPD.mean():.2f}%")
    s = cc.sample(n=min(a.n, len(cc)), random_state=a.seed)
    print(f"Random sample: {len(s):,} rows (seed {a.seed}), COPD prevalence {100*s.COPD.mean():.2f}%")
    s = s.astype(int).replace({1: "Ya", 0: "Tidak"})
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    s.to_csv(a.out, index=False)
    feats = [c for c in s.columns if c != "COPD"]
    print(f"Saved {a.out}; unique feature combinations: {len(s[feats].drop_duplicates())} of {2**len(feats)}")


if __name__ == "__main__":
    main()
