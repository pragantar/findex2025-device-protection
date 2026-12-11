"""Step 1 - read the Findex 2025 microdata, recode it and describe the three samples.

    python step1_prepare.py
Writes data/analysis.pkl and results/sample_report.md
"""
import pandas as pd

from common import DATA_DIR, RESULTS_DIR, ensure_dirs, find_raw, read_raw, recode

CONTROLS = ["female", "age", "age2", "inc_q", "employed", "rural"]


def main():
    ensure_dirs()
    log = []
    raw, labels = read_raw(find_raw(), log)
    d = recode(raw, labels, log)
    d.to_pickle(DATA_DIR / "analysis.pkl")

    base = d["educ"].notna() & d[CONTROLS].notna().all(axis=1) & d["wgt"].notna()
    samples = {
        "Exposure (con21, phone owners asked)": d["exposure"].notna(),
        "Victimisation (con22, targeted)": d["exposure"].eq(1) & d["victim"].notna(),
        "Protection (con18, phone owners asked)": d["protection"].notna(),
        "PIN self-efficacy (con19, phones with a lock)": d["protection"].eq(1) & d["pin_change"].notna(),
    }
    lines = ["# Sample report", "", "## Recoding checks", ""] + [f"- {x}" for x in log] + [
        "", "## Samples", "",
        "| Sample | Valid answers | With complete controls | Positive (unweighted) | Economies |",
        "| --- | --- | --- | --- | --- |"]
    for name, m in samples.items():
        col = ("exposure" if "Exposure" in name else "victim" if "Victim" in name
               else "pin_change" if "PIN" in name else "protection")
        full = m & base
        lines.append(f"| {name} | {int(m.sum())} | {int(full.sum())} | {int(d.loc[full, col].sum())} | "
                     f"{d.loc[full, 'economy'].nunique()} |")
    lines += ["", f"- Respondents in file: {len(d)}; economies in file: {d['economy'].nunique()}",
              f"- Missing education: {int(d['educ'].isna().sum())}",
              f"- Missing any control (among those with education): {int((d['educ'].notna() & ~d[CONTROLS].notna().all(axis=1)).sum())}",
              "", "## Economies where the exposure question was asked", "",
              ", ".join(sorted(d.loc[d['exposure'].notna(), 'economy'].unique()))]
    lines += ["", "## Economies where the exposure question was NOT asked", "",
              ", ".join(sorted(set(d['economy']) - set(d.loc[d['exposure'].notna(), 'economy'])))]
    (RESULTS_DIR / "sample_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
