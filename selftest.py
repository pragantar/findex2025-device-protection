"""Self-test with SYNTHETIC data shaped like the Findex 2025 file (Stata format with value labels).

    python selftest.py
Everything in selftest_output/ is made up. Never copy any number from it into the paper.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "selftest_output"


def make(path, n_econ=40, n_per=500, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_econ):
        inet_level = rng.uniform(-1.5, 2.0)
        exposure_asked = c % 8 != 0
        for i in range(n_per):
            educ = rng.choice([1, 2, 3], p=[0.3, 0.5, 0.2])
            female = rng.choice([1, 2])
            age = int(rng.integers(15, 80))
            inc_q = int(rng.integers(1, 6))
            urb = rng.choice([1, 2])
            emp = rng.choice([1, 2])
            inet = rng.random() < 1 / (1 + np.exp(-(inet_level + 0.8 * (educ - 2))))
            acct = rng.random() < 0.6 + 0.1 * (educ - 2)
            phone = rng.random() < 0.85 + 0.05 * (educ - 2)
            row = dict(economy=f"Econ {c:02d}", economycode=f"E{c:02d}",
                       regionwb="High income" if c < 6 else "Sub-Saharan Africa (excluding high income)",
                       pop_adult=float(rng.integers(1, 100)) * 1e6, wgt=rng.uniform(0.3, 2.5),
                       female=female, age=age, educ=educ, inc_q=inc_q, emp_in=emp, urbanicity=urb,
                       account=int(acct), internet_use=int(inet), con1=1 if phone else 2,
                       con18=np.nan, con21=np.nan, con22=np.nan)
            if phone:
                row["con18"] = 1 if rng.random() < 1 / (1 + np.exp(-(-0.5 + 0.6 * (educ - 1) + inet))) else 2
                if exposure_asked:
                    exp_ = rng.random() < 1 / (1 + np.exp(-(-1.6 + 0.25 * (educ - 1) + 0.5 * inet)))
                    row["con21"] = 1 if exp_ else 2
                    if exp_:
                        row["con22"] = 1 if rng.random() < 1 / (1 + np.exp(-(-2.0 - 0.4 * (educ - 1)))) else 2
                    if rng.random() < 0.003:
                        row["con21"] = 8
            rows.append(row)
    df = pd.DataFrame(rows)
    yn = {1: "Yes", 2: "No", 8: "Don't know", 9: "Refused"}
    vl = {"female": {1: "Female", 2: "Male"}, "educ": {1: "Primary education or less", 2: "Secondary education", 3: "Tertiary education or more"},
          "urbanicity": {1: "Rural", 2: "Urban"}, "emp_in": {1: "In workforce", 2: "Out of workforce"},
          "con1": yn, "con18": yn, "con21": yn, "con22": yn,
          "inc_q": {1: "Poorest 20%", 2: "Second 20%", 3: "Middle 20%", 4: "Fourth 20%", 5: "Richest 20%"}}
    df.to_stata(path, write_index=False, value_labels=vl, version=118)


def run(script, env):
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], env=env, check=True, cwd=ROOT)


def main():
    data, res = OUT / "data", OUT / "results"
    data.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    make(data / "findex_SYNTHETIC.dta")
    env = dict(os.environ, FX_DATA=str(data), FX_RESULTS=str(res))
    for s in ("step1_prepare.py", "step2_models.py", "step3_twostep.py"):
        run(s, env)
    print("\nSELF-TEST FINISHED. Everything in selftest_output/ is SYNTHETIC.")


if __name__ == "__main__":
    main()
