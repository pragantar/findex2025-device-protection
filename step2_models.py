"""Step 2 - pooled survey-weighted logits with economy fixed effects (Models 1 and 2),
average marginal effects, a statsmodels cross-check, descriptives and robustness checks.

    python step2_models.py
Writes results/tables.md, results/ames.csv, results/model_output.txt, results/figure1_ames.png
"""
import numpy as np
import pandas as pd

import nr_logit as nr
from common import DATA_DIR, RESULTS_DIR, ensure_dirs, rescale_weights

CONTROLS = ["female", "age", "age2", "inc_q2", "inc_q3", "inc_q4", "inc_q5", "employed", "rural"]
MEDIATORS = ["internet_use", "account", "smartphone"]
OUTCOMES = {"protection": "Phone is locked", "pin_change": "Can change PIN without help (if locked)",
            "exposure": "Targeted by a scam", "victim": "Sent money (if targeted)"}


def sample(d, outcome):
    m = d[outcome].notna() & d["educ"].notna() & d[CONTROLS + MEDIATORS].notna().all(axis=1) & d["wgt"].notna()
    if outcome == "victim":
        m &= d["exposure"].eq(1)
    if outcome == "pin_change":
        m &= d["protection"].eq(1)
    s = d[m].copy()
    # economies with no variation in the outcome add nothing once fixed effects are included
    var = s.groupby("economy")[outcome].transform(lambda x: x.nunique() > 1)
    dropped = sorted(s.loc[~var, "economy"].unique())
    return s[var].copy(), dropped


def design(s, extra, controls=None):
    cols = ["secondary", "tertiary"] + (CONTROLS if controls is None else controls) + extra
    fe = pd.get_dummies(s["economy"], drop_first=True, dtype=float)
    Z = np.column_stack([np.ones(len(s)), s[cols].to_numpy(float), fe.to_numpy(float)])
    names = ["const"] + cols + [f"fe:{c}" for c in fe.columns]
    return Z, names


def run(s, outcome, extra, weights="mean1", lpm=False, controls=None):
    s = s.copy()
    s["w"] = rescale_weights(s, weights).to_numpy()
    Z, names = design(s, extra, controls)
    y, w, cl = s[outcome].to_numpy(float), s["w"].to_numpy(float), s["economy"].to_numpy()
    if lpm:
        b, V = nr.wls(Z, y, w, cl)
        out = {}
        for name in ("secondary", "tertiary"):
            j = names.index(name)
            out[name] = (float(b[j]), float(np.sqrt(V[j, j])))
        return out, None
    res = nr.fit(Z, y, w, clusters=cl)
    j_sec, j_ter = names.index("secondary"), names.index("tertiary")
    out = {"secondary": nr.ame(Z, w, res["theta"], res["V"], j_sec, [j_ter]),
           "tertiary": nr.ame(Z, w, res["theta"], res["V"], j_ter, [j_sec])}
    res["names"], res["Z"], res["y"], res["w"] = names, Z, y, w
    return out, res


def stars(est, se):
    z = abs(est / se) if se > 0 else 0
    return "***" if z > 3.291 else "**" if z > 2.576 else "*" if z > 1.96 else ""


def pp(est, se):
    return f"{100 * est:.1f}{stars(est, se)} ({100 * se:.1f})"


def statsmodels_check(res, s, log):
    try:
        import statsmodels.api as sm
    except ImportError:
        log.append("statsmodels not installed - cross-check skipped")
        return None
    glm = sm.GLM(res["y"], res["Z"], family=sm.families.Binomial(), var_weights=res["w"]).fit()
    diff = float(np.max(np.abs(glm.params - res["theta"])))
    log.append(f"Cross-check with statsmodels GLM: largest coefficient difference = {diff:.2e}")
    return diff


def weighted_mean(x, w):
    m = x.notna()
    return float(np.average(x[m], weights=w[m])) if m.any() else np.nan


def main():
    ensure_dirs()
    p = DATA_DIR / "analysis.pkl"
    d = pd.read_pickle(p if p.exists() else DATA_DIR / "analysis.pkl.gz")
    log, rows, md = [], [], []

    # ---------- Table 2: weighted descriptives by education ----------
    md += ["## Table 2. Weighted outcome rates by education (%)", "",
           "| Outcome | Primary or less | Secondary | Tertiary | All | N | Economies |", "| --- | --- | --- | --- | --- | --- | --- |"]
    samples = {}
    for out, label in OUTCOMES.items():
        s, dropped = sample(d, out)
        samples[out] = (s, dropped)
        w = rescale_weights(s)
        cells = [f"{100 * weighted_mean(s.loc[s.educ == e, out], w[s.educ == e]):.1f}" for e in (1, 2, 3)]
        md.append(f"| {label} | " + " | ".join(cells) + f" | {100 * weighted_mean(s[out], w):.1f} | {len(s)} | {s.economy.nunique()} |")
    md += ["", "Weights rescaled to a mean of one within each economy. Victimisation sample excludes economies where no targeted respondent (or every one) sent money: "
           + ", ".join(f"{k}: {len(v[1])}" for k, v in samples.items()) + " economies dropped.", ""]

    # ---------- Nepal descriptives ----------
    md += ["## Nepal: weighted outcome rates by education (%)", "",
           "| Outcome | Primary or less | Secondary | Tertiary | All | N |", "| --- | --- | --- | --- | --- | --- |"]
    for out, label in OUTCOMES.items():
        s = samples[out][0]
        s = s[s.economy == "Nepal"]
        if len(s) == 0:
            md.append(f"| {label} | n/a | | | | 0 |")
            continue
        w = rescale_weights(s)
        cells = [f"{100 * weighted_mean(s.loc[s.educ == e, out], w[s.educ == e]):.1f} (n={int((s.educ == e).sum())})" for e in (1, 2, 3)]
        md.append(f"| {label} | " + " | ".join(cells) + f" | {100 * weighted_mean(s[out], w):.1f} | {len(s)} |")
    md.append("")

    # ---------- Table 3: AMEs, Models 1 and 2 ----------
    md += ["## Table 3. Average marginal effects of education (percentage points)", "",
           "| | " + " | ".join(f"{OUTCOMES[o]} {m}" for o in OUTCOMES for m in ("M1", "M2")) + " |",
           "| --- " * (1 + 2 * len(OUTCOMES)) + "|"]
    ames, fits = {}, {}
    for out in OUTCOMES:
        s, _ = samples[out]
        for model, extra in (("M1", []), ("M2", MEDIATORS)):
            print(f"Fitting {out} {model} on {len(s)} respondents ...", flush=True)
            a, res = run(s, out, extra)
            ames[(out, model)] = a
            fits[(out, model)] = res
            log.append(f"{out} {model}: converged={res['converged']} in {res['iterations']} iterations; "
                       f"n={res['n']}; economies={res['clusters']}; loglik={res['loglik']:.2f}")
            for k, (e, se) in a.items():
                rows.append({"outcome": out, "model": model, "education": k, "ame": e, "se": se,
                             "lo": e - 1.96 * se, "hi": e + 1.96 * se, "n": res["n"], "economies": res["clusters"]})
    for k, lab in (("secondary", "Secondary (vs primary or less)"), ("tertiary", "Tertiary (vs primary or less)")):
        md.append(f"| {lab} | " + " | ".join(pp(*ames[(o, m)][k]) for o in OUTCOMES for m in ("M1", "M2")) + " |")
    md.append("| Internet, account, smartphone | " + " | ".join(["No", "Yes"] * len(OUTCOMES)) + " |")
    md.append("| Economy fixed effects | " + " | ".join(["Yes"] * 2 * len(OUTCOMES)) + " |")
    md.append("| Respondents | " + " | ".join(str(fits[(o, m)]["n"]) for o in OUTCOMES for m in ("M1", "M2")) + " |")
    md.append("| Economies | " + " | ".join(str(fits[(o, m)]["clusters"]) for o in OUTCOMES for m in ("M1", "M2")) + " |")
    md += ["", "Survey-weighted logit; average marginal effects in percentage points; standard errors clustered by economy in parentheses (delta method). "
           "Controls: female, age, age squared, income quintile, in workforce, rural. * p<0.05, ** p<0.01, *** p<0.001.", ""]

    for o in OUTCOMES:
        e1, e2 = ames[(o, "M1")]["tertiary"][0], ames[(o, "M2")]["tertiary"][0]
        md.append(f"- {OUTCOMES[o]}: tertiary gap {100 * e1:.1f} -> {100 * e2:.1f} points when internet use, account and "
                  f"smartphone are added ({100 * (e1 - e2) / e1:.0f}% of the Model 1 gap)." if e1 != 0 else "")
    md.append("")

    # ---------- full coefficient tables (log-odds) ----------
    txt = []
    for (out, model), res in fits.items():
        se = np.sqrt(np.diag(res["V"]))
        txt.append(f"=== {out} {model} (log-odds, economy-clustered SE; fixed effects not shown) ===")
        for j, nm in enumerate(res["names"]):
            if nm.startswith("fe:"):
                continue
            txt.append(f"{nm:14s} {res['theta'][j]: .4f} ({se[j]:.4f})  OR={np.exp(res['theta'][j]):.3f}")
        txt.append("")
    for key, res in fits.items():
        log.append(f"{key[0]} {key[1]}:")
        statsmodels_check(res, None, log)

    # ---------- robustness: tertiary AME, Model 1 ----------
    md += ["## Table 4. Robustness: tertiary vs primary or less, Model 1 (percentage points)", "",
           "| Check | " + " | ".join(OUTCOMES.values()) + " |", "| --- " * (1 + len(OUTCOMES)) + "|"]
    md.append("| Baseline | " + " | ".join(pp(*ames[(o, "M1")]["tertiary"]) for o in OUTCOMES) + " |")
    checks = []
    for out in OUTCOMES:
        s, _ = samples[out]
        r = {}
        r["Population weights"] = run(s, out, [], weights="pop")[0]["tertiary"]
        r["Unweighted"] = run(s, out, [], weights="none")[0]["tertiary"]
        r["Linear probability model"] = run(s, out, [], lpm=True)[0]["tertiary"]
        sw = rescale_weights(s).to_numpy()
        cols = ["secondary", "tertiary"] + CONTROLS
        Zn = np.column_stack([np.ones(len(s)), s[cols].to_numpy(float)])
        rn = nr.fit(Zn, s[out].to_numpy(float), sw, clusters=s["economy"].to_numpy())
        r["Without economy fixed effects"] = nr.ame(Zn, sw, rn["theta"], rn["V"], 2, [1])
        sm = s[s["smartphone"].eq(1)]
        sm = sm[sm.groupby("economy")[out].transform(lambda x: x.nunique() > 1)]
        r["Smartphone owners only"] = run(sm, out, [])[0]["tertiary"]
        no_inc = [c for c in CONTROLS if not c.startswith("inc_q")]
        r["Without income control"] = run(s, out, [], controls=no_inc)[0]["tertiary"]
        hi = s["region"].str.strip().str.lower().eq("high income")
        if hi.any() and (~hi).sum() > 1000:
            s2 = s[~hi]
            s2 = s2[s2.groupby("economy")[out].transform(lambda x: x.nunique() > 1)]
            r["Low- and middle-income economies only"] = run(s2, out, [])[0]["tertiary"]
        checks.append(r)
        print(f"Robustness done for {out}", flush=True)
    for name in checks[0]:
        md.append(f"| {name} | " + " | ".join("n/a" if np.isnan(c[name][0]) else pp(*c[name]) for c in checks) + " |")
    md += ["", "Linear probability model: coefficient in percentage points from weighted OLS with economy fixed effects.", ""]

    (RESULTS_DIR / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (RESULTS_DIR / "model_output.txt").write_text("\n".join(log + [""] + txt), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "ames.csv", index=False)
    figure1(pd.DataFrame(rows))
    print("\n".join(md))
    print("\n".join(log))


def figure1(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    a = a[a.model == "M1"]
    order = list(OUTCOMES)
    for i, out in enumerate(order):
        for j, (edu, col) in enumerate((("secondary", "#9aa4b1"), ("tertiary", "#1f5fa8"))):
            r = a[(a.outcome == out) & (a.education == edu)].iloc[0]
            y = i + (0.15 if j else -0.15)
            ax.errorbar(100 * r.ame, y, xerr=[[100 * (r.ame - r.lo)], [100 * (r.hi - r.ame)]], fmt="o", color=col,
                        label=edu.capitalize() if i == 0 else None, capsize=3)
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_yticks(range(len(order)), [OUTCOMES[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlabel("Difference from primary education or less (percentage points, 95% CI)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "figure1_ames.png", dpi=200)


if __name__ == "__main__":
    main()
