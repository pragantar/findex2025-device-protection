"""Runner logic used by run_task.py. Write ONE task name in task.txt, then run run_task.py.

Tasks:
  selftest  - create .venv, install requirements, run the pipeline on SYNTHETIC data
  prepare   - step 1: read the Findex file in data/, recode, describe the samples
  models    - step 2: pooled weighted logits, marginal effects, robustness, Figure 1
  twostep   - step 3: one education slope per economy + meta-regression, Figure 2
  all       - prepare, models and twostep in a row
Output of every run is saved in logs/<task>_log.txt.
"""
import subprocess
import sys
import venv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
LOGS = ROOT / "logs"
SCRIPTS = {
    "selftest": [["selftest.py"]],
    "prepare": [["step1_prepare.py"]],
    "models": [["step2_models.py"]],
    "twostep": [["step3_twostep.py"]],
    "all": [["step1_prepare.py"], ["step2_models.py"], ["step3_twostep.py"]],
    "results": [["step2_models.py"], ["step3_twostep.py"]],
}


def run(cmd, log):
    log.write(f"\n$ {' '.join(map(str, cmd))}\n")
    log.flush()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        print(line, end="")
        log.write(line)
        log.flush()
    p.wait()
    log.write(f"[exit code {p.returncode}]\n")
    return p.returncode


def main():
    task = (ROOT / "task.txt").read_text(encoding="utf-8").strip().split()[0]
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / f"{task}_log.txt", "w", encoding="utf-8") as log:
        log.write(f"task={task} started {datetime.now().isoformat()} python={sys.version}\n")
        if not PY.exists():
            log.write("creating .venv\n")
            venv.create(VENV, with_pip=True)
        req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        stamp = VENV / "installed.ok"
        if not stamp.exists() or stamp.read_text(encoding="utf-8") != req:
            if run([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt"], log) != 0:
                log.write("INSTALL FAILED\n")
                return
            stamp.write_text(req, encoding="utf-8")
        for script in SCRIPTS[task]:
            code = run([PY, *script], log)
            if code != 0:
                break
        log.write(f"DONE task={task} exit={code} at {datetime.now().isoformat()}\n")


if __name__ == "__main__":
    main()
