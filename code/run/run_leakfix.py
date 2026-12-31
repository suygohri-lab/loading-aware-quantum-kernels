"""Overnight run after the pre-submission review (23 Dec 2026): removes the label leak from model selection and adds
the circuits without CZ gates to the design search.  Old result folders are never changed; everything goes to
results_leakfix/.

Option 2: the pre-specified design space is kept (PCA and PLS).  PLS, which uses the labels, is now refitted inside
every inner fold.  The saved PCA cells are not affected by the leak and are reused; everything that changes is computed:
  search_part     PLS designs with the in-fold fix, the RBF on PLS features with the same fix, and the circuits WITHOUT
                  CZ gates (product states) for PCA and PLS, 14 datasets                     (new computing)
  search          merge with the saved clean cells of results_pareto + results_modalities_pareto and select again
  shots           finite-shot test of the newly selected designs (both inversion methods are saved)
  device          device-noise replay of the newly selected designs (FakeFez, FakeSherbrooke, FakeCusco)
  part_teacher    positive control (teacher labels): the same recomputation + the extended-grid RBF
  control_teacher merge with the saved PCA designs of results_pareto_control_teacher and select again
  noisy_teacher   noisy positive control with the newly selected design
  reduce          feature-reduction study; PLS and mutual-information selection now refitted inside every inner fold
  pls             PLS + re-uploading study; PLS now refitted inside every inner fold (+ extra metrics)
  part_huang, control_huang, noisy_huang   the same three control steps for the labels of Huang et al.

Safety for an unattended night (as run_onestudy.py): a quick PREFLIGHT of every step first (about 10 min; nothing long
starts if one fails); each step retried once with half the jobs; DONE markers (run again to resume); Windows is kept
awake; results_leakfix/SUMMARY.txt is updated after every step.

Usage:  python run/run_leakfix.py --n-jobs 8          (or run_leakfix.bat 8)
        python run/run_leakfix.py --preflight-only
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
ROOT = HERE / "results_leakfix"
PY = sys.executable

MODAL4 = ["pneumonia", "breast_us", "ecg200", "forda"]
D14 = ["pima", "ilpd", "wine", "breast_cancer", "ionosphere", "sonar", "spambase",
       "digits17", "digits38", "digits49"] + MODAL4
PRE = ["wine", "ecg200"]

ENV = dict(os.environ, QK_METRIC="bacc", QK_TIE="middle", QK_METHODS="pca,pls", QK_COST="all",
           QK_S_GRID="0.002,0.005,0.01,0.02,0.05,0.1,0.25,0.5,1,2,4,8", PYTHONIOENCODING="utf-8",
           MPLBACKEND="Agg")
ENV.pop("PYTHONSAFEPATH", None)
ENV["PYTHONPATH"] = str(HERE) + (os.pathsep + ENV["PYTHONPATH"] if ENV.get("PYTHONPATH") else "")
PART = {"QK_RECOMPUTE": "pls", "QK_ADD_NOCZ": "1"}


def steps(nj: int, pre: bool):
    """(name, out folder, [(extra env, argv), ...], estimated minutes), most important first."""
    base = ROOT / "_preflight" if pre else ROOT
    o = lambda s: str(base / s)
    q = ["--quick"] if pre else []
    d14 = PRE if pre else D14
    J = ["--n-jobs", str(nj)]
    out = [
        ("search_part", o("search_part"), [(PART, [PY, "pareto_search.py", "--out", o("search_part"), "--datasets", *d14, *J, *q])], 180),
        ("search", o("search"), [({}, [PY, "pareto_search.py", "--reselect", "results_pareto", "results_modalities_pareto",
                                       o("search_part"), "--out", o("search")])], 1),
        ("shots", o("shots"), [({}, [PY, "pareto_shots.py", "--pareto", o("search"), "--out", o("shots"), *J, *q])], 3),
        ("device", o("device"), [({}, [PY, "pareto_device.py", "--pareto", o("search"), "--out", o("device"),
                                       "--previous", "results_pareto_device_bc", *J, *q])], 35),
    ]
    for kind, saved in (("teacher", "results_pareto_control_teacher"), ("huang", "results_pareto_control")):
        L = {"QK_LABELS": kind}
        lab = ["--labels", "G41"] if pre else []
        out += [
            (f"part_{kind}", o(f"part_{kind}"), [({**L, **PART}, [PY, "pareto_control.py", "--out", o(f"part_{kind}"), *lab, *J, *q])], 210),
            (f"control_{kind}", o(f"control_{kind}"), [(L, [PY, "pareto_control.py", "--reselect", saved, o(f"part_{kind}"),
                                                            "--out", o(f"control_{kind}")])], 1),
            (f"noisy_{kind}", o(f"noisy_{kind}"), [(L, [PY, "noisy_control.py", "--control", o(f"control_{kind}"),
                                                        "--out", o(f"noisy_{kind}"), *J, *q])], 20),
        ]
        if kind == "teacher":
            out += [
                ("reduce", o("reduce"), [({}, [PY, "reduction_methods_study.py", "--out", o("reduce"), "--datasets", *d14, *J, *q])], 30),
                ("pls", o("pls"), [({}, [PY, "pls_reupload_study.py", "--out", o("pls"), "--datasets", *d14, *J, *q]),
                                   ({}, [PY, "pls_reupload_metrics.py", "--results", o("pls"), *J])], 120),
            ]
    return out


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
    """Each command is (extra environment, argv)."""
    out.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        for extra, c in cmds:
            c = [str(nj) if (i > 0 and c[i - 1] == "--n-jobs") else x for i, x in enumerate(c)]
            c = [folders.find(x) if x.endswith(".py") else x for x in c]
            f.write(f"\n$ {' '.join(f'{k}={v}' for k, v in extra.items())} {' '.join(c)}\n")
            f.flush()
            r = subprocess.run(c, cwd=HERE, env={**ENV, **extra}, stdout=f, stderr=subprocess.STDOUT)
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


def check_inputs() -> list[str]:
    sys.path.insert(0, str(HERE))
    os.environ.update({k: v for k, v in ENV.items() if k.startswith("QK_")})
    problems = []
    try:
        from datasets_cv import load_full
        import gram_spread, foldtune  # noqa: F401
        assert gram_spread.tune_metric() == "bacc"
    except Exception as e:
        return [f"cannot import the study code: {e!r}"]
    for d in ("results_pareto", "results_modalities_pareto"):
        if not (HERE / d / "ps_cells.csv").exists():
            problems.append(f"missing {d}/ps_cells.csv")
    for d in ("results_pareto_control_teacher", "results_pareto_control", "results_pareto_device_bc"):
        if not (HERE / d).exists():
            problems.append(f"missing folder {d}")
    for name in D14:
        try:
            X, y, _ = load_full(name, 500, str(HERE / "data_cache"), None)
            assert len(y) > 50
        except Exception as e:
            problems.append(f"dataset {name}: {e!r}")
    return problems


def write_summary(rows, t0, note=""):
    ROOT.mkdir(exist_ok=True)
    lines = ["LEAK-FIX RUN, option 2 (PCA + PLS search, PLS refitted per inner fold; circuits without CZ added)",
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
        print(f"[{time.strftime('%H:%M')}] checking the inputs ...", flush=True)
        probs = check_inputs()
        if probs:
            print("STOPPED BEFORE STARTING - input problems:\n  " + "\n  ".join(probs))
            write_summary([], t0, "STOPPED: input problems: " + "; ".join(probs))
            sys.exit(2)
        print("  inputs found; selection metric = balanced accuracy; search reductions = PCA and PLS (PLS refitted per inner fold)", flush=True)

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
