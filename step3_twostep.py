"""Step 3 - two-step multilevel analysis: one education slope per economy, then a
random-effects meta-regression of the slopes on the economy's internet share.

    python step3_twostep.py
Writes results/economy_slopes.csv, results/twostep.md, results/figure2_slopes.png
"""
import numpy as np
import pandas as pd

import nr_logit as nr
from common import DATA_DIR, RESULTS_DIR, ensure_dirs, rescale_weights

CONTROLS = ["female", "age", "age2", "inc_q2", "inc_q3", "inc_q4", "inc_q5", "employed", "rural"]
MIN_N, MIN_EVENTS = 300, 25


def internet_share(d):
    w = rescale_weights(d[d["internet_use"].notna()])
    sub = d[d["internet_use"].notna()].assign(w=w)
    return sub.groupby("economy").apply(lambda g: np.average(g["internet_use"], weights=g["w"]), include_groups=False)


def slopes(d, outcome):
    out = []
    if outcome == "pin_change":
        d = d[d["protection"].eq(1)]
    for econ, g in d.groupby("economy"):
        g = g[g[outcome].notna() & g["educ"].notna() & g[CONTROLS].notna().all(axis=1)]
        ev = g[outcome].sum()
        if len(g) < MIN_N or ev < MIN_EVENTS or (len(g) - ev) < MIN_EVENTS or g["educ"].nunique() < 3:
            continue
        g = g.assign(w=rescale_weights(g))
        Z = np.column_stack([np.ones(len(g)), g[["educ_score"] + CONTROLS].to_numpy(float)])
        res = nr.fit(Z, g[outcome].to_numpy(float), g["w"].to_numpy(float))
        b, se = res["theta"][1], np.sqrt(res["V"][1, 1])
        if not res["converged"] or not np.isfinite(se) or abs(b) > 8:
            continue
        out.append({"economy": econ, "region": g["region"].iloc[0], "n": len(g), "events": int(ev),
                    "slope": b, "se": se, "rate": float(np.average(g[outcome], weights=g["w"]))})
    return pd.DataFrame(out)


def main():
    ensure_dirs()
    p = DATA_DIR / "analysis.pkl"
    d = pd.read_pickle(p if p.exists() else DATA_DIR / "analysis.pkl.gz")
    share = internet_share(d)
    md = ["## Table 5. Two-step multilevel analysis: education slope by economy internet use", "",
          "| Outcome | Economies | Mean slope (RE) | Internet share, +10 pp | τ² | I² |", "| --- | --- | --- | --- | --- | --- |"]
    allslopes = []
    for outcome, label in (("protection", "Phone is locked"), ("pin_change", "Can change PIN without help"),
                           ("exposure", "Targeted by a scam")):
        s = slopes(d, outcome)
        if len(s) < 10:
            md.append(f"| {label} | {len(s)} | too few economies | | | |")
            continue
        s["internet_share"] = s["economy"].map(share)
        s = s.dropna(subset=["internet_share"])
        s["outcome"] = outcome
        allslopes.append(s)
        mean_only = nr.dl_meta_regression(s["slope"], s["se"], np.ones((len(s), 1)))
        X = np.column_stack([np.ones(len(s)), (s["internet_share"] - s["internet_share"].mean()) * 10])
        mr = nr.dl_meta_regression(s["slope"], s["se"], X)
        z = mr["coef"][1] / mr["se"][1]
        from scipy.stats import norm
        p = 2 * norm.sf(abs(z))
        md.append(f"| {label} | {len(s)} | {mean_only['coef'][0]:.3f} ({mean_only['se'][0]:.3f}) | "
                  f"{mr['coef'][1]:.3f} ({mr['se'][1]:.3f}), p = {p:.3f} | {mr['tau2']:.3f} | {100 * mr['I2']:.0f}% |")
    md += ["", "Stage 1: weighted logit within each economy (education score 0 = primary or less, 1 = secondary, 2 = tertiary; same controls as Table 3; "
           f"economies with at least {MIN_N} respondents and {MIN_EVENTS} cases in each outcome category). Stage 2: random-effects meta-regression, "
           "DerSimonian-Laird τ². Slopes are log-odds per education level; internet share centred at its mean and scaled to 10 percentage points.", ""]
    if allslopes:
        sl = pd.concat(allslopes)
        sl.to_csv(RESULTS_DIR / "economy_slopes.csv", index=False)
        figure2(sl[sl.outcome == "protection"])
    (RESULTS_DIR / "twostep.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def figure2(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(100 * s["internet_share"], s["slope"], yerr=1.96 * s["se"], fmt="o", color="#1f5fa8",
                ecolor="#c9d3df", ms=4, capsize=0)
    X = np.column_stack([np.ones(len(s)), s["internet_share"]])
    mr = nr.dl_meta_regression(s["slope"], s["se"], X)
    xs = np.linspace(s["internet_share"].min(), s["internet_share"].max(), 50)
    ax.plot(100 * xs, mr["coef"][0] + mr["coef"][1] * xs, color="#222", lw=1.5)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("Adults who used the internet in the past three months (%)")
    ax.set_ylabel("Education slope, phone lock (log-odds)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure2_slopes.png", dpi=200)


if __name__ == "__main__":
    main()
