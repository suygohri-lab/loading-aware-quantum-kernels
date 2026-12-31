"""Leak fix only (24 Dec 2026): replays of the v9 design space without the circuits that have no CZ gates.
The selections were already made, with no new computing, by
    QK_DROP_NOCZ=1 pareto_search.py  --reselect results_pareto results_modalities_pareto results_leakfix/search_part
    QK_DROP_NOCZ=1 pareto_control.py --reselect <saved control> results_leakfix/part_<labels>
into results_leakfix/lfo/{search, control_teacher, control_huang}.  This script runs what depends on them:
    shots, device, noisy_teacher, noisy_huang      (about 40-60 min with 8 jobs)
A quick preflight of each step runs first.  Output: results_leakfix/lfo/.   Usage: python run/run_lfo.py --n-jobs 8
"""
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders
import argparse, sys, time
from pathlib import Path
import run_leakfix as R

O = R.ROOT / "lfo"


def set_root(sub):
    global O
    O = R.ROOT / sub


def steps(nj, pre):
    base = O / "_preflight" if pre else O
    q = ["--quick"] if pre else []
    J = ["--n-jobs", str(nj)]
    PY = R.PY
    s = [("shots", [({}, [PY, "pareto_shots.py", "--pareto", str(O / "search"), "--out", str(base / "shots"), *J, *q])]),
         ("device", [({}, [PY, "pareto_device.py", "--pareto", str(O / "search"), "--out", str(base / "device"),
                           "--previous", "results_pareto_device_bc", *J, *q])])]
    for kind in ("teacher", "huang"):
        s.append((f"noisy_{kind}", [({"QK_LABELS": kind}, [PY, "noisy_control.py", "--control", str(O / f"control_{kind}"),
                                                           "--out", str(base / f"noisy_{kind}"), *J, *q])]))
    return [(n, base / n, c) for n, c in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--sub", default="lfo", help="folder under results_leakfix with the selections (lfo or lfo_refit)")
    a = ap.parse_args()
    set_root(a.sub)
    for d in ("search", "control_teacher", "control_huang"):
        if not (O / d).exists():
            sys.exit(f"missing {O / d}: the selections must be made first")
    t0 = time.time()
    R.keep_awake(True)
    try:
        for name, out, cmds in steps(min(a.n_jobs, 4), True):
            log = O / "_preflight" / f"log_{name}.txt"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("", encoding="utf-8")
            ok = R.run_cmds(cmds, out, log, min(a.n_jobs, 4))
            print(f"[{time.strftime('%H:%M')}] preflight {name}: {'ok' if ok else 'FAILED'}", flush=True)
            if not ok:
                print(R.tail(log))
                sys.exit("PREFLIGHT FAILED: nothing long was started. Send the log to Claude.")
        print("PREFLIGHT PASSED; full run starts now.", flush=True)
        rows = []
        for name, out, cmds in steps(a.n_jobs, False):
            done = out / f"DONE_{name}.txt"
            if done.exists():
                rows.append(f"{name:14s} skipped (already DONE)")
                continue
            log = O / f"log_{name}.txt"
            log.write_text("", encoding="utf-8")
            t = time.time()
            print(f"[{time.strftime('%H:%M')}] {name}: started", flush=True)
            ok = R.run_cmds(cmds, out, log, a.n_jobs) or R.run_cmds(cmds, out, log, max(1, a.n_jobs // 2))
            m = (time.time() - t) / 60
            if ok:
                done.write_text(time.strftime("%Y-%m-%d %H:%M") + "\n", encoding="utf-8")
            rows.append(f"{name:14s} {'OK' if ok else 'FAILED'} {m:6.1f} min")
            print(f"[{time.strftime('%H:%M')}] {name}: {'OK' if ok else 'FAILED'} ({m:.1f} min)", flush=True)
            (O / "SUMMARY.txt").write_text(f"LEAK FIX ONLY replays (no circuits without CZ), {O.name}\n" + "\n".join(rows) + "\n", encoding="utf-8")
        bad = sum("FAILED" in r for r in rows)
        note = "ALL STEPS FINISHED" if not bad else f"{bad} STEP(S) FAILED"
        (O / "SUMMARY.txt").write_text(f"LEAK FIX ONLY replays (no circuits without CZ), {O.name}; {note}; total "
                                       f"{(time.time() - t0) / 60:.0f} min\n" + "\n".join(rows) + "\n", encoding="utf-8")
        print(note)
    finally:
        R.keep_awake(False)


if __name__ == "__main__":
    main()
