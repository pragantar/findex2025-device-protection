# findex2025-device-protection

Replication code for:

**Chand, P. (2026). *Who Locks the Door? Education Gaps in Mobile Phone Protection and Digital Safety across 74 Economies.* Working paper.**

The code reads the public Global Findex 2025 microdata and produces every table and figure in the paper:
education gaps in locking one's mobile phone, in being able to change the PIN or password without help,
and (as a replication) in scam exposure and sending money to scammers, across the 74 economies where the
digital safety questions were asked.

## Methods in brief
- Survey-weighted logistic regressions with economy fixed effects and economy-clustered standard errors;
  results reported as average marginal effects with delta-method standard errors.
- The weighted logit is programmed from first principles with a Newton-Raphson algorithm (`nr_logit.py`)
  and checked against statsmodels (largest coefficient difference across all models: 1.9e-10).
- Two-step multilevel analysis: one education slope per economy, then a random-effects meta-regression
  (DerSimonian-Laird) of the slopes on the economy's internet use.

## Data
The microdata are **not** included (the World Bank's terms of use do not allow redistribution).
See [`data/README.md`](data/README.md) for how to download them.

World Bank (2025). *The Global Findex Database 2025: Connectivity and Financial Inclusion in the Digital Economy*
[Data set, WLD_2024_FINDEX_v02_M, version 02]. https://doi.org/10.48529/bk9n-8r43

## How to run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python selftest.py          # optional: runs everything on SYNTHETIC data
python step1_prepare.py     # read and recode the Findex file, describe the samples
python step2_models.py      # pooled models, marginal effects, robustness, Figure 1
python step3_twostep.py     # per-economy slopes and meta-regression, Figure 2
```
In PyCharm you can instead write a task name (`selftest`, `prepare`, `models`, `twostep`, `all`) in
`task.txt` and run `run_task.py`; output is saved in `logs/`.

## Files
| File | Purpose |
| --- | --- |
| `common.py` | paths, data loading and recoding |
| `nr_logit.py` | Newton-Raphson weighted logit, clustered sandwich SEs, marginal effects, meta-regression |
| `step1_prepare.py` | recoding checks and sample sizes -> `results/sample_report.md` |
| `step2_models.py` | Tables 2-4, `results/ames.csv`, Figure 1 |
| `step3_twostep.py` | Table 5, `results/economy_slopes.csv`, Figure 2 |
| `selftest.py` | end-to-end test on synthetic data |
| `results/` | outputs from the run of 10 December 2026 (aggregate statistics only) |

## Licence
Code: MIT (see `LICENSE`). Data: World Bank Microdata Library terms of use.
