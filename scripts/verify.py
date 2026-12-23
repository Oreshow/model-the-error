"""
Recompute every result from the CFD surfaces and compare it with the committed one.

    python scripts/verify.py

Runs the eight analysis scripts, compares each JSON file they write with the
version in data/, prints the largest difference per file, then puts the
committed files back so the working tree stays clean. Exits non-zero if a
script fails or any number differs by more than TOL.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PIPE = os.path.join(ROOT, "scripts", "pipeline")
DATA = os.path.join(ROOT, "data")
TOL = 1e-6

# script -> the files it writes under data/
RUNS = {
    "run_study.py": ["studyA_results.json", "studyB_results.json"],
    "ablation.py": ["ablation_results.json"],
    "forces.py": ["forces_A.json", "forces_B.json"],
    "study_c.py": ["studyC_loo_A.json", "studyC_loo_B.json",
                   "studyC_budget_A.json", "studyC_budget_B.json",
                   "studyC_subsets_A.json", "studyC_subsets_B.json"],
    "compressibility.py": ["compressibility.json"],
    "reflection.py": ["reflection_A.json", "reflection_B.json"],
    "gain.py": ["gain_A.json", "gain_B.json"],
    "map_check.py": ["map_check.json"],
}
# reflection.py also redraws these two figures
SIDE_EFFECTS = [os.path.join(ROOT, "figures", f"study{k}", "14_reflection_psi0_five_modes.png")
                for k in "AB"]


def differences(new, ref, where=""):
    """Yield (path, absolute difference) for every number; text must match exactly."""
    if isinstance(ref, dict):
        if not isinstance(new, dict) or set(new) != set(ref):
            yield where + " (keys)", float("inf")
            return
        for k in ref:
            yield from differences(new[k], ref[k], f"{where}/{k}")
    elif isinstance(ref, list):
        if not isinstance(new, list) or len(new) != len(ref):
            yield where + " (length)", float("inf")
            return
        for i, (n, r) in enumerate(zip(new, ref)):
            yield from differences(n, r, f"{where}/{i}")
    elif isinstance(ref, (int, float)) and not isinstance(ref, bool):
        yield where, abs(new - ref)
    elif new != ref:
        yield where, float("inf")


def main() -> int:
    outputs = [os.path.join(DATA, f) for files in RUNS.values() for f in files]
    committed = {p: open(p, "rb").read() for p in outputs + SIDE_EFFECTS}
    env = dict(os.environ, MPLBACKEND="Agg")
    total, bad = 0, 0
    try:
        for script, files in RUNS.items():
            run = subprocess.run([sys.executable, os.path.join(PIPE, script)],
                                 cwd=ROOT, env=env, capture_output=True, text=True)
            if run.returncode != 0:
                print(f"FAIL  {script} exited with {run.returncode}\n{run.stderr[-2000:]}")
                bad += 1
                continue
            for name in files:
                path = os.path.join(DATA, name)
                with open(path, encoding="utf-8") as fh:
                    diffs = list(differences(json.load(fh), json.loads(committed[path])))
                where, worst = max(diffs, key=lambda d: d[1])
                ok = worst <= TOL
                total += len(diffs)
                bad += not ok
                print(f"{'ok  ' if ok else 'FAIL'}  {name:26s} {len(diffs):5d} numbers, "
                      f"largest difference {worst:.1e}" + ("" if ok else f" at {where}"))
    finally:
        for path, content in committed.items():
            with open(path, "wb") as fh:
                fh.write(content)
    print(f"\n{total} numbers compared, {bad} problem(s), tolerance {TOL:g}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
