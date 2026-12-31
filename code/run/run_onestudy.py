"""Overnight rerun that makes the whole paper one study: every model selected by BALANCED accuracy,
all 20 datasets wherever 4 features suffice, the 14 datasets with >= 8 features wherever a design needs more.

What it reruns (old results are never touched; everything goes to results_onestudy/):
  main      main comparison with kernel diagnostics, 20 datasets  (+ stationarity index, rank / effective dimension)
  fixed     fixed-bandwidth reference, 20 datasets
  amp       amplitude check, 20 datasets
  graph     entanglement placement (graph-restricted ZZ), 14 datasets
  dense     dense encoding, 14 datasets
  reduce    feature reductions (PCA, MI, PCA+MI, PLS), 14 datasets
  reup      re-uploading circuits, per-component scaling, 14 datasets
  reupc     re-uploading circuits, common scaling, 14 datasets
  pls       PLS + re-uploading, 14 datasets (+ extra metrics)
  datasize  Nystroem at a fixed loading budget, its 6 large datasets
  qubits    qubit sweep 4..12 qubits, 20 datasets (the longest step)
  gdevice   entanglement placement under device noise (FakeFez, FakeSherbrooke)

Safety for an unattended night:
  1. PREFLIGHT: every step first runs in its quick mode on two datasets (one tabular, one image or time series).
     If any preflight fails, NOTHING long is started and the window says which step failed (about 10 minutes).
  2. FULL RUN: each step runs on its own. A failed step is retried once with half the parallel jobs (helps when
     memory runs out); if it fails again it is marked FAILED and the next step starts anyway.
  3. RESUME: a finished step leaves a DONE marker. Running the same command again skips finished steps.
  4. The computer is kept awake while this script runs (Windows only; nothing is changed in the settings).
  5. results_onestudy/SUMMARY.txt is updated after every step.

Usage:  python run/run_onestudy.py --n-jobs 8          (or run_onestudy.bat 8)
        python run/run_onestudy.py --preflight-only    (only the 10-minute check)
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]          # the folder code/
ROOT = HERE / "results_onestudy"
PY = sys.executable

TABULAR16 = ["moons", "circles", "breast_cancer", "iris", "wine", "digits38", "digits17", "digits49",
             "ionosphere", "sonar", "banknote", "pima", "blood", "haberman", "ilpd", "spambase"]
MODAL4 = ["pneumonia", "breast_us", "ecg200", "forda"]
D20 = TABULAR16 + MODAL4
D14 = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
       "digits17", "digits38", "digits49"] + MODAL4
PRE = ["wine", "ecg200"]          # preflight: one tabular, one time series

ENV = dict(os.environ, QK_METRIC="bacc", QK_TIE="middle",
           QK_S_GRID="0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8", PYTHONIOENCODING="utf-8",
           MPLBACKEND="Agg")
ENV.pop("PYTHONSAFEPATH", None)                       # the study scripts import each other from this folder
ENV["PYTHONPATH"] = str(HERE) + (os.pathsep + ENV["PYTHONPATH"] if ENV.get("PYTHONPATH") else "")


def steps(nj: int, pre: bool):
    """(name, out folder, list of commands, estimated minutes).  pre=True gives the quick preflight versions."""
    base = ROOT / "_preflight" if pre else ROOT
    o = lambda s: str(base / s)
    q = ["--quick"] if pre else []
    d20 = PRE if pre else D20
    d14 = PRE if pre else D14
    J = ["--n-jobs", str(nj)]
    return [
        ("main", o("main"), [
            [PY, "multi_dataset_study.py", "--out", o("main"), "--datasets", *d20, "--extra-baselines", "--diagnostics", *J, *q],
            [PY, "stationarity_study.py", "--results", o("main"), "--out", o("main"), *(["--max-resamples", "1"] if pre else [])],
            [PY, "rank_check.py", "--out", o("main"), "--results", o("main"), *(["--points", "200"] if pre else [])],
        ], 35),
        # reads the tuned results (mds_cells.csv) of the main step, so it writes into the same folder
        ("fixed", o("main"), [[PY, "fixed_bandwidth_study.py", "--out", o("main"), "--datasets", *d20, *J, *q]], 3),
        ("amp", o("amp"), [[PY, "amplitude_centred_check.py", "--out", o("amp"), "--datasets", *d20, *J, *q]], 4),
        ("graph", o("graph"), [[PY, "graph_guided_study.py", "--out", o("graph"), "--datasets", *d14,
                                *([] if pre else ["--full"]), *J, *q]], 15),
        ("dense", o("dense"), [[PY, "dense_encoding_study.py", "--out", o("dense"), "--datasets", *d14, *J, *q]], 6),
        ("reduce", o("reduce"), [[PY, "reduction_methods_study.py", "--out", o("reduce"), "--datasets", *d14, *J, *q]], 8),
        ("reup", o("reup"), [[PY, "reupload_scaling_study.py", "--out", o("reup"), "--datasets", *d14, *J, *q]], 35),
        ("reupc", o("reupc"), [[PY, "reupload_scaling_study.py", "--out", o("reupc"), "--scale", "common",
                                "--datasets", *d14, *J, *q]], 40),
        ("pls", o("pls"), [
            [PY, "pls_reupload_study.py", "--out", o("pls"), "--datasets", *d14, *J, *q],
            [PY, "pls_reupload_metrics.py", "--results", o("pls"), *J],
        ], 75),
        ("datasize", o("datasize"), [[PY, "data_size_study.py", "--out", o("datasize"), *J,
                                      *(["--datasets", "breast_cancer", "--quick"] if pre else [])]], 10),
        ("qubits", o("qubits"), [[PY, "qubit_scaling_study.py", "--out", o("qubits"), "--datasets", *d20,
                                  "--extra-baselines", *J, *(["--quick"] if pre else ["--repeats", "2"])]], 150),
        ("gdevice", o("gdevice"), [[PY, "graph_device.py", "--selftest"]] if pre else
                                   [[PY, "graph_device.py", "--out", o("gdevice"), "--R", "5", *J]], 75),
    ]


def keep_awake(on: bool):
    """Windows: ask the system not to sleep while this process runs (no setting is changed)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception as e:  # never stop the run for this
        print(f"(could not keep the computer awake: {e})")


def run_cmds(cmds, out: Path, log: Path, nj: int) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        for c in cmds:
            c = [str(nj) if (i > 0 and c[i - 1] == "--n-jobs") else x for i, x in enumerate(c)]
            c = [folders.find(x) if x.endswith(".py") else x for x in c]
            f.write(f"\n$ {' '.join(c)}\n")
            f.flush()
            r = subprocess.run(c, cwd=HERE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                f.write(f"\n!! exit code {r.returncode}\n")
                return False
    return True


def tail(p: Path, n=15):
    try:
        return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def check_inputs() -> list[str]:
    """Every dataset must load from the local cache before anything runs."""
    sys.path.insert(0, str(HERE))
    os.environ.update({k: v for k, v in ENV.items() if k.startswith("QK_")})
    problems = []
    try:
        from datasets_cv import load_full
        import gram_spread
        assert gram_spread.tune_metric() == "bacc"
    except Exception as e:
        return [f"cannot import the study code: {e!r}"]
    for name in D20:
        try:
            X, y, _ = load_full(name, 500, str(HERE / "data_cache"), None)
            assert len(y) > 50 and X.shape[1] >= 2
        except Exception as e:
            problems.append(f"dataset {name}: {e!r}")
    return problems


def write_summary(rows, t0, note=""):
    ROOT.mkdir(exist_ok=True)
    lines = ["ONE-STUDY RERUN (selection by balanced accuracy)",
             f"started {time.strftime('%Y-%m-%d %H:%M', time.localtime(t0))}, "
             f"last update {time.strftime('%Y-%m-%d %H:%M')}", note, ""]
    lines += [f"{n:10s} {s:8s} {m:6.1f} min   {o}" for n, s, m, o in rows]
    (ROOT / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true", help="only when the preflight passed earlier")
    ap.add_argument("--only", nargs="*", default=None, help="run only these steps")
    a = ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    t0 = time.time()
    keep_awake(True)
    try:
        print(f"[{time.strftime('%H:%M')}] checking that all 20 datasets load from data_cache ...", flush=True)
        probs = check_inputs()
        if probs:
            print("STOPPED BEFORE STARTING - input problems:\n  " + "\n  ".join(probs))
            write_summary([], t0, "STOPPED: input problems: " + "; ".join(probs))
            sys.exit(2)
        print("  all 20 datasets load; selection metric = balanced accuracy", flush=True)

        if not a.skip_preflight:
            pre_dir = ROOT / "_preflight"
            pre_dir.mkdir(exist_ok=True)
            failed = []
            for name, out, cmds, _ in steps(max(1, min(a.n_jobs, 4)), pre=True):
                if a.only and name not in a.only:
                    continue
                t = time.time()
                log = pre_dir / f"log_{name}.txt"
                log.write_text("", encoding="utf-8")
                ok = run_cmds(cmds, Path(out), log, max(1, min(a.n_jobs, 4)))
                print(f"[{time.strftime('%H:%M')}] preflight {name:9s} {'ok' if ok else 'FAILED'} "
                      f"({(time.time() - t) / 60:.1f} min)", flush=True)
                if not ok:
                    failed.append(name)
                    print(tail(log))
            if failed:
                msg = f"PREFLIGHT FAILED for {failed}: nothing long was started. Send the logs in {pre_dir} to Claude."
                print("\n" + msg)
                write_summary([], t0, msg)
                sys.exit(1)
            print(f"\nPREFLIGHT PASSED for every step ({(time.time() - t0) / 60:.1f} min). "
                  f"The full run starts now; you can leave the computer.\n", flush=True)
            if a.preflight_only:
                return

        plan = [s for s in steps(a.n_jobs, pre=False) if not a.only or s[0] in a.only]
        print("full run, estimated " + f"{sum(s[3] for s in plan) / 60:.1f} h: " + ", ".join(s[0] for s in plan), flush=True)
        rows = []
        for name, out, cmds, est in plan:
            out = Path(out)
            done = out / f"DONE_{name}.txt"
            if done.exists():
                rows.append((name, "skipped", 0.0, "already DONE"))
                write_summary(rows, t0)
                continue
            log = ROOT / f"log_{name}.txt"
            log.write_text("", encoding="utf-8")
            t = time.time()
            print(f"[{time.strftime('%H:%M')}] {name}: started (about {est} min)", flush=True)
            ok = run_cmds(cmds, out, log, a.n_jobs)
            if not ok:
                nj2 = max(1, a.n_jobs // 2)
                print(f"[{time.strftime('%H:%M')}] {name}: failed, retrying once with {nj2} jobs", flush=True)
                ok = run_cmds(cmds, out, log, nj2)
            m = (time.time() - t) / 60
            if ok:
                done.write_text(time.strftime("%Y-%m-%d %H:%M") + "\n", encoding="utf-8")
            rows.append((name, "OK" if ok else "FAILED", m, str(out.relative_to(HERE)) if ok else f"see {log.name}"))
            print(f"[{time.strftime('%H:%M')}] {name}: {'OK' if ok else 'FAILED'} ({m:.1f} min)", flush=True)
            write_summary(rows, t0)
        n_bad = sum(r[1] == "FAILED" for r in rows)
        note = "ALL STEPS FINISHED" if n_bad == 0 else f"{n_bad} STEP(S) FAILED - send their log files to Claude"
        write_summary(rows, t0, note + f"; total {(time.time() - t0) / 3600:.1f} h")
        print("\n" + note + f". Summary: {ROOT / 'SUMMARY.txt'}")
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
