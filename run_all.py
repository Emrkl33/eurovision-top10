"""Reproduce every table, figure and result file:  python run_all.py"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
for script in ["s01_eda_missing.py", "s02_cda_rules.py", "s03_features_dr.py", "s04_models.py"]:
    print(f"=== {script}", flush=True)
    subprocess.run([sys.executable, str(SRC / script)], cwd=SRC, check=True)
