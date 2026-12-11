"""Shared paths, data loading and recoding for the Findex digital-safety study.

Put the Global Findex 2025 microdata file (Stata .dta or .csv, as downloaded from
https://microdata.worldbank.org/catalog/7860) in the data/ folder. Any file whose
name contains "findex" is used.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FX_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("FX_RESULTS", ROOT / "results"))

KEEP = ["economy", "economycode", "regionwb", "pop_adult", "wgt", "female", "age", "educ",
        "inc_q", "emp_in", "urbanicity", "account", "internet_use", "con1", "con9", "con18", "con19", "con21", "con22"]


def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def find_raw():
    files = [p for p in DATA_DIR.iterdir()
             if "findex" in p.name.lower() and p.suffix.lower() in (".dta", ".csv")]
    if not files:
        raise SystemExit(f"No Findex microdata file (.dta or .csv with 'findex' in its name) in {DATA_DIR}")
    return sorted(files, key=lambda p: (p.suffix.lower() != ".dta", p.name))[0]


def read_raw(path, log):
    """Return the data as codes plus a dict of value labels {var: {code: label}}."""
    labels = {}
    if path.suffix.lower() == ".dta":
        with pd.io.stata.StataReader(path) as rd:
            df = rd.read(convert_categoricals=False, columns=None)
            vl = rd.value_labels()
            lab_of = rd._lbllist if hasattr(rd, "_lbllist") else None
            varlist = rd._varlist if hasattr(rd, "_varlist") else list(df.columns)
        if lab_of is not None:
            for var, lab in zip(varlist, lab_of):
                if lab and lab in vl:
                    labels[var] = {float(k): str(v) for k, v in vl[lab].items()}
    else:
        df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    labels = {k.lower(): v for k, v in labels.items()}
    missing = [c for c in KEEP if c not in df.columns]
    if missing:
        raise SystemExit(f"These expected variables are missing from {path.name}: {missing}")
    log.append(f"Read {path.name}: {len(df)} rows, {df.shape[1]} columns")
    return df[KEEP].copy(), labels


def _norm(x):
    return str(x).strip().lower()


def code_for(labels, var, *words):
    """Find the numeric code whose value label contains any of the words."""
    for code, lab in labels.get(var, {}).items():
        if any(w in _norm(lab) for w in words):
            return code
    return None


def yes_no(s, labels, var):
    """1 = yes, 0 = no, NaN = don't know / refused / not asked."""
    if s.dtype == object:
        t = s.map(_norm)
        out = pd.Series(np.nan, index=s.index)
        out[t.str.startswith("yes")] = 1.0
        out[t.str.startswith("no")] = 0.0
        return out
    v = pd.to_numeric(s, errors="coerce")
    vals = set(v.dropna().unique())
    if vals <= {0, 1}:
        return v.astype(float)
    yes = code_for(labels, var, "yes") or 1
    no = code_for(labels, var, "no") or 2
    return v.map({yes: 1.0, no: 0.0})


def recode(df, labels, log):
    out = pd.DataFrame(index=df.index)
    out["economy"] = df["economy"].astype(str)
    out["economycode"] = df["economycode"].astype(str)
    out["region"] = df["regionwb"].astype(str)
    out["pop_adult"] = pd.to_numeric(df["pop_adult"], errors="coerce")
    out["wgt"] = pd.to_numeric(df["wgt"], errors="coerce")

    # education: 1 primary or less, 2 secondary, 3 tertiary
    e = df["educ"]
    if e.dtype == object:
        t = e.map(_norm)
        e = pd.Series(np.nan, index=t.index)
        e[t.str.contains("primary")] = 1
        e[t.str.contains("secondary")] = 2
        e[t.str.contains("tertiary")] = 3
    e = pd.to_numeric(e, errors="coerce").where(lambda x: x.isin([1, 2, 3]))
    out["educ"] = e
    out["secondary"] = (e == 2).astype(float).where(e.notna())
    out["tertiary"] = (e == 3).astype(float).where(e.notna())
    out["educ_score"] = e - 1

    # female
    f = df["female"]
    if f.dtype == object:
        out["female"] = f.map(_norm).map(lambda x: 1.0 if x.startswith("female") else (0.0 if x.startswith("male") else np.nan))
    else:
        f = pd.to_numeric(f, errors="coerce")
        fcode = code_for(labels, "female", "female")
        mcode = None
        for code, lab in labels.get("female", {}).items():
            if _norm(lab) == "male" or _norm(lab).startswith("male"):
                mcode = code
        if fcode is None:
            fcode, mcode = 1, 2
            log.append("female: no value labels found; assumed 1 = female, 2 = male (Findex convention)")
        else:
            log.append(f"female: label check -> female = {fcode}, male = {mcode}")
        if set(f.dropna().unique()) <= {0, 1} and mcode is None:
            out["female"] = f.astype(float)
        else:
            out["female"] = f.map({fcode: 1.0, mcode if mcode is not None else 2: 0.0})

    # rural
    u = df["urbanicity"]
    if u.dtype == object:
        out["rural"] = u.map(_norm).map(lambda x: 1.0 if "rural" in x else (0.0 if ("urban" in x or "city" in x or "town" in x) else np.nan))
    else:
        u = pd.to_numeric(u, errors="coerce")
        rcode = code_for(labels, "urbanicity", "rural")
        if rcode is None:
            rcode = 1
            log.append("urbanicity: no value labels found; assumed 1 = rural, any other valid code = urban")
        else:
            log.append(f"urbanicity: label check -> rural = {rcode}; labels = {labels.get('urbanicity')}")
        valid = u.isin([c for c in labels.get("urbanicity", {1: 0, 2: 0}).keys()
                        if not any(w in _norm(labels.get('urbanicity', {}).get(c, '')) for w in ("know", "refus"))]) if labels.get("urbanicity") else u.isin([1, 2])
        out["rural"] = (u == rcode).astype(float).where(valid)

    out["age"] = pd.to_numeric(df["age"], errors="coerce").where(lambda a: (a >= 15) & (a <= 99))
    out["age2"] = out["age"] ** 2 / 100
    iq = df["inc_q"]
    if iq.dtype == object:
        iq = iq.map(_norm).map(lambda x: next((i for i, w in enumerate(["poorest", "second", "middle", "fourth", "richest"], 1) if w in x), np.nan))
    out["inc_q"] = pd.to_numeric(iq, errors="coerce").where(lambda x: x.isin([1, 2, 3, 4, 5]))
    for q in (2, 3, 4, 5):
        out[f"inc_q{q}"] = (out["inc_q"] == q).astype(float).where(out["inc_q"].notna())
    ew = df["emp_in"]
    if ew.dtype == object:
        out["employed"] = ew.map(_norm).map(lambda x: 0.0 if "out" in x else (1.0 if "in workforce" in x or x.startswith("in") else np.nan))
    else:
        out["employed"] = yes_no(ew, labels, "emp_in")
        icode = code_for(labels, "emp_in", "in workforce")
        ocode = code_for(labels, "emp_in", "out of")
        if icode is not None and ocode is not None:
            out["employed"] = pd.to_numeric(ew, errors="coerce").map({icode: 1.0, ocode: 0.0})
    for v in ("account", "internet_use", "con1", "con18", "con19", "con21", "con22"):
        out[v] = yes_no(df[v], labels, v)
    # con9: 1 = smartphone, 2 = basic phone
    sp = pd.to_numeric(df["con9"], errors="coerce")
    out["smartphone"] = sp.map({1: 1.0, 2: 0.0})
    out = out.rename(columns={"con1": "phone", "con18": "protection", "con19": "pin_change",
                              "con21": "exposure", "con22": "victim"})
    for v in ["female", "rural", "employed", "account", "internet_use", "smartphone", "phone", "protection",
              "pin_change", "exposure", "victim"]:
        vc = out[v].value_counts(dropna=False).to_dict()
        log.append(f"{v}: {vc}")
    return out


def rescale_weights(d, how="mean1"):
    """mean1: weights average 1 within each economy; pop: economy totals = adult population."""
    w = d["wgt"].astype(float)
    if how == "mean1":
        return w / d.groupby("economy")["wgt"].transform("mean")
    if how == "pop":
        share = w / d.groupby("economy")["wgt"].transform("sum")
        out = share * d["pop_adult"]
        return out / out.mean()
    if how == "none":
        return pd.Series(1.0, index=d.index)
    raise ValueError(how)
