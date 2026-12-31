"""Projected kernels in the joint search: runs every step of projected_search.py (see its header for the design).
Reads results_leakfix/lfo_refit, writes only to results_projected/.  Changes no published file or result.
A quick preflight of every step runs first; finished steps are skipped when the command is run again.
Usage:  python run/run_projected.py --n-jobs 8        python run/run_projected.py --preflight-only
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import argparse
import sys
import time
from pathlib import Path

import run_leakfix as R

ROOT = R.HERE / "results_projected"
PUB = Path("results_leakfix") / "lfo_refit"


def steps(nj, pre):
    base = ROOT / "_preflight" if pre else ROOT
    o = lambda s: str(base / s)
    J = ["--n-jobs", str(nj)]
    q = ["--quick"] if pre else []
    d2 = ["--datasets", "breast_cancer", "wine"] if pre else []
    d1 = ["--datasets", "breast_cancer"] if pre else []
    py = [R.PY, "projected_search.py"]
    out = [
        ("search", [({}, [*py, "selftest"]), ({}, [*py, "search", "--out", o("search"), *d2, *q, *J])]),
        ("joint", [({}, [*py, "select", "--cells", o("search"), "--base", str(PUB / "search"), "--out", o("joint")])]),
        ("joint_nocz", [({}, [*py, "select", "--nocz", "--cells", o("search"), "--base", str(PUB / "search_nocz"),
                              "--out", o("joint_nocz")])]),
        ("shots", [({}, [*py, "shots", "--sel", o("joint"), "--out", o("shots"), *d2, *q, *J])]),
        ("device", [({}, [*py, "device", "--sel", o("joint"), "--out", o("device"), "--published",
                          str(PUB / "device" / "pd_cells.csv"), *d1, *q, *J])]),
    ]
    for kind in ("teacher", "huang"):
        L = {"QK_LABELS": kind}
        out += [
            (f"control_{kind}", [
                (L, [*py, "control", "--kind", kind, "--out", o(f"control_{kind}"), *d1, *q, *J]),
                (L, [*py, "select_control", "--cells", o(f"control_{kind}"), "--base", str(PUB / f"control_{kind}"),
                     "--out", o(f"control_{kind}_joint")])]),
            (f"noisy_{kind}", [(L, [*py, "noisy", "--sel", o(f"control_{kind}_joint"), "--out", o(f"noisy_{kind}"),
                                    "--published", str(PUB / f"noisy_{kind}" / "nc_cells.csv"), *d1, *q, *J])]),
        ]
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args()
    need = [PUB / "search" / "ps_cells.csv", PUB / "search_nocz" / "ps_cells.csv", PUB / "device" / "pd_cells.csv"]
    need += [PUB / f"control_{k}" / "pc_cells.csv" for k in ("teacher", "huang")]
    miss = [str(p) for p in need if not (R.HERE / p).exists()]
    if miss:
        sys.exit("missing: " + ", ".join(miss))
    R.keep_awake(True)
    try:
        base, todo = steps(min(a.n_jobs, 4), True)
        for name, cmds in todo:
            log = base / f"log_{name}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("", encoding="utf-8")
            t = time.time()
            ok = R.run_cmds(cmds, base / name, log, min(a.n_jobs, 4))
            print(f"[{time.strftime('%H:%M')}] preflight {name}: {'ok' if ok else 'FAILED'} ({time.time() - t:.0f} s)", flush=True)
            if not ok:
                print(R.tail(log))
                sys.exit("PREFLIGHT FAILED: nothing long was started. See the log.")
        print("PREFLIGHT PASSED", flush=True)
        if a.preflight_only:
            return
        base, todo = steps(a.n_jobs, False)
        rows, t0, bad = [], time.time(), 0
        for name, cmds in todo:
            done = base / f"DONE_{name}.txt"
            if done.exists():
                rows.append(f"{name:16s} already done")
                continue
            log = base / f"log_{name}.txt"
            log.write_text("", encoding="utf-8")
            t = time.time()
            print(f"[{time.strftime('%H:%M')}] {name}: started", flush=True)
            ok = R.run_cmds(cmds, base / name, log, a.n_jobs) or R.run_cmds(cmds, base / name, log, max(1, a.n_jobs // 2))
            m = (time.time() - t) / 60
            rows.append(f"{name:16s} {'OK' if ok else 'FAILED'} {m:6.1f} min")
            print(f"[{time.strftime('%H:%M')}] {rows[-1]}", flush=True)
            if ok:
                done.write_text(time.strftime("%Y-%m-%d %H:%M") + "\n", encoding="utf-8")
            else:
                bad += 1
                if name in ("search", "joint"):
                    break                                      # later steps depend on these two
        txt = [f"PROJECTED-KERNEL RUN: {'ALL STEPS FINISHED' if not bad else 'NOT COMPLETE'}; {(time.time() - t0) / 60:.0f} min", *rows]
        for f in ("joint", "joint_nocz", "shots", "device", "control_teacher_joint", "noisy_teacher", "control_huang_joint",
                  "noisy_huang"):
            p = base / f / "report.txt"
            if p.exists():
                txt += ["", "=" * 100, f, "=" * 100, p.read_text(encoding="utf-8")]
        (base / "SUMMARY.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
        print(f"{txt[0]}\nOpen results_projected\\SUMMARY.txt")
    finally:
        R.keep_awake(False)


if __name__ == "__main__":
    main()
