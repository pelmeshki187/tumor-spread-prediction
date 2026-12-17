"""Rebuild local experiments from seven existing tables. No network or GPU."""
import os
import subprocess
import sys

from project_data import DATA, ROOT


def main():
    audit = DATA / "derived/duke/audit"
    tasks = [
        ["project_data.py"], ["prepare_rueda.py"], ["estimate_rueda_risk.py"],
        ["rueda_after_local.py"], ["audit_duke.py", "--output-dir", str(audit)],
        ["prepare_duke_baseline.py", "--report-dir", str(audit)],
        ["run_duke_risk.py"], ["pilot_duke.py"], ["duke_nested.py"], ["local_cohorts.py"],
    ]
    env = dict(os.environ, TUMOR_DATA_ROOT=str(DATA), PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1")
    for name, *args in tasks:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args],
                       env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
