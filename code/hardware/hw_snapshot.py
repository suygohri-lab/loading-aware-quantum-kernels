"""Hardware snapshot: (1) live calibration of a real IBM backend, (2) raw shot data from kernel circuits.

What this stores, and why
  * calibration snapshot  -> hw_snapshot_<backend>_<UTC>.json : T1/T2, readout and gate errors, coupling map,
    native gates, calibration time, library versions.  Gate-count and noise studies are then reproducible from a file,
    and the paper can state exactly which device state was used (replacing the stored 2025 FakeSherbrooke replay).
  * raw shot data          -> hw_raw_<backend>_<UTC>.json   : bitstring counts of fidelity-kernel circuits
    (compute-uncompute), each distinct circuit repeated K times, plus self-pair circuits (ideal kernel value 1)
    that expose the hardware noise floor.  hw_randomness_analysis.py tests whether the shot statistics follow
    the Binomial(N, k) model assumed in the paper and measures the bias from readout/gate errors.

Honesty guard: every file carries "source".  Dry-run files say SIMULATED_FAKE_BACKEND and must never be cited
as hardware results.

Setup (once):
  1. Create an IBM Quantum Platform account, create an API key.
  2. Windows PowerShell:  $env:IBM_QUANTUM_TOKEN = "<your key>"      (do not put the key in any file)
     optional:            $env:IBM_QUANTUM_INSTANCE = "<instance CRN or name>"
  3. pip install qiskit qiskit-ibm-runtime qiskit-aer numpy pandas scikit-learn scipy

Usage:
  python hardware/hw_snapshot.py --dry-run --run                    # no account needed, simulated, tests the pipeline
  python hardware/hw_snapshot.py --snapshot-only                    # live calibration only (no QPU time used)
  python hardware/hw_snapshot.py --estimate                         # prints circuit/shot counts, submits nothing
  python hardware/hw_snapshot.py --run --backend ibm_fez            # snapshot + hardware job (uses QPU time)
"""
from __future__ import annotations
import sys, pathlib; sys.path.append(str(pathlib.Path(__file__).resolve().parents[1])); import folders  # finds the scripts in the other folders

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from qkcommon import fidelity_circuit, load_split, states, fidelity_gram

SKIP_OPS = {"measure", "delay", "reset", "if_else", "for_loop", "while_loop", "switch_case", "break_loop",
            "continue_loop"}
NATIVE_OK = {"cx", "ecr", "cz", "rz", "sx", "x", "rx", "ry", "id"}


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def get_backend(args):
    if args.dry_run:
        from qiskit_ibm_runtime.fake_provider import FakeSherbrooke

        return FakeSherbrooke(), "SIMULATED_FAKE_BACKEND", None
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    inst = os.environ.get("IBM_QUANTUM_INSTANCE")
    kw = {}
    if token:
        kw = dict(channel="ibm_quantum_platform", token=token)
        if inst:
            kw["instance"] = inst
    try:
        service = QiskitRuntimeService(**kw)
    except Exception as e:
        sys.exit("Could not open the IBM Quantum service. Set IBM_QUANTUM_TOKEN (see the docstring). Error: %r" % (e,))
    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=args.min_qubits)
    return backend, "REAL_HARDWARE", service


def snapshot_backend(backend, source):
    t = backend.target
    qubits = []
    for q in range(t.num_qubits):
        qp = t.qubit_properties[q] if t.qubit_properties else None
        ro = None
        if "measure" in t.operation_names and (q,) in t["measure"]:
            ip = t["measure"][(q,)]
            ro = dict(error=getattr(ip, "error", None), duration=getattr(ip, "duration", None))
        qubits.append(dict(qubit=q, t1_s=getattr(qp, "t1", None), t2_s=getattr(qp, "t2", None),
                           frequency_hz=getattr(qp, "frequency", None), readout=ro))
    gates = []
    for op in t.operation_names:
        if op in SKIP_OPS:
            continue
        for qargs, ip in t[op].items():
            if qargs is None:
                continue
            gates.append(dict(op=op, qargs=list(qargs), error=getattr(ip, "error", None),
                              duration=getattr(ip, "duration", None)))
    edges = [list(e) for e in t.build_coupling_map().get_edges()]
    native = sorted(o for o in t.operation_names if o in NATIVE_OK)
    cal_time, props_raw = None, None
    try:
        props = backend.properties()
        if props is not None:
            cal_time = str(props.last_update_date)
            props_raw = props.to_dict()
    except Exception:
        pass
    two_q = [g["error"] for g in gates if len(g["qargs"]) == 2 and g["error"] is not None]
    ro_err = [q["readout"]["error"] for q in qubits if q["readout"] and q["readout"]["error"] is not None]
    t1 = [q["t1_s"] for q in qubits if q["t1_s"]]
    t2 = [q["t2_s"] for q in qubits if q["t2_s"]]
    import qiskit
    try:
        import qiskit_ibm_runtime as qir
        qir_v = qir.__version__
    except Exception:
        qir_v = None
    snap = dict(
        backend_name=backend.name, source=source, dumped_at_utc=datetime.now(timezone.utc).isoformat(),
        calibration_last_update=cal_time, num_qubits=t.num_qubits, native_basis=native, coupling_map=edges,
        summary=dict(median_twoq_error=float(np.median(two_q)) if two_q else None,
                     median_readout_error=float(np.median(ro_err)) if ro_err else None,
                     median_t1_us=float(np.median(t1) * 1e6) if t1 else None,
                     median_t2_us=float(np.median(t2) * 1e6) if t2 else None),
        qubits=qubits, gates=gates, properties_raw=props_raw,
        versions=dict(python=platform.python_version(), qiskit=qiskit.__version__, qiskit_ibm_runtime=qir_v,
                      numpy=np.__version__),
    )
    return snap


def write_json(obj, path):
    text = json.dumps(obj, indent=1, default=str)
    Path(path).write_text(text)
    Path(str(path) + ".sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")


def build_circuits(args):
    """Distinct fidelity circuits: for each (embedding, s): P random training pairs + 1 self pair."""
    Xtr, _, ytr, _ = load_split(args.dataset, args.rep, args.n_qubits)
    rng = np.random.default_rng(2026 + args.rep)
    pairs = [tuple(int(v) for v in rng.choice(len(Xtr), 2, replace=False)) for _ in range(args.pairs)]
    j = int(rng.integers(len(Xtr)))
    pairs.append((j, j))  # self pair: ideal kernel value 1 -> noise floor
    items = []
    for emb in args.embeddings:
        for s in args.s_values:
            for (a, b) in pairs:
                k = float(fidelity_gram(states(Xtr[a:a + 1], s, emb), states(Xtr[b:b + 1], s, emb))[0, 0])
                items.append(dict(embedding=emb, s=s, i=int(a), j=int(b), self_pair=bool(a == b), k_ideal=k,
                                  x1=Xtr[a].tolist(), x2=Xtr[b].tolist()))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--backend", default=None, help="e.g. ibm_fez; default = least busy with enough qubits")
    ap.add_argument("--min-qubits", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="FakeSherbrooke + Aer noise, no account needed")
    ap.add_argument("--snapshot-only", action="store_true")
    ap.add_argument("--run", action="store_true", help="submit the raw-shot job (uses QPU time)")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--dataset", default="moons")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--n-qubits", type=int, default=4)
    ap.add_argument("--embeddings", nargs="+", default=["angle", "iqp", "zz"])
    ap.add_argument("--s-values", nargs="+", type=float, default=[0.05, 1.0])
    ap.add_argument("--pairs", type=int, default=3, help="random training pairs per (embedding, s), plus 1 self pair")
    ap.add_argument("--repeats", type=int, default=5, help="K identical repeats of every circuit")
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--opt-level", type=int, default=1)
    ap.add_argument("--seed-transpiler", type=int, default=2026)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = build_circuits(args)
    n_pubs = len(items) * args.repeats
    print(f"{len(items)} distinct circuits x {args.repeats} repeats = {n_pubs} circuit runs, "
          f"{n_pubs * args.shots:,} shots in total")
    if args.estimate:
        print("Rough QPU time: a few hundred microseconds per shot -> about "
              f"{n_pubs * args.shots * 3e-4 / 60:.1f} to {n_pubs * args.shots * 6e-4 / 60:.1f} minutes. "
              "Check your plan's allowance before using --run.")
        return

    backend, source, service = get_backend(args)
    stamp = utc_stamp()
    snap = snapshot_backend(backend, source)
    sp = out / f"hw_snapshot_{backend.name}_{stamp}.json"
    write_json(snap, sp)
    print("Snapshot saved:", sp, "| source:", source)
    print("Summary:", snap["summary"], "| calibration:", snap["calibration_last_update"])
    if args.snapshot_only or not args.run:
        if not args.run:
            print("(no --run given: raw-shot job not submitted)")
        return

    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    pm = generate_preset_pass_manager(optimization_level=args.opt_level, backend=backend,
                                      seed_transpiler=args.seed_transpiler)
    isa = []
    for it in items:
        qc = fidelity_circuit(np.array(it["x1"]), np.array(it["x2"]), it["s"], it["embedding"], measure=True)
        t = pm.run(qc)
        it["twoq_gates"] = int(t.num_nonlocal_gates())
        it["physical_qubits"] = [int(i) for i in t.layout.final_index_layout()] if t.layout else None
        isa.append(t)

    t_submit = datetime.now(timezone.utc).isoformat()
    raw = []
    if source == "REAL_HARDWARE":
        from qiskit_ibm_runtime import SamplerV2

        sampler = SamplerV2(mode=backend)
        sampler.options.default_shots = args.shots
        for attr in ("dynamical_decoupling.enable", "twirling.enable_gates", "twirling.enable_measure"):
            try:
                obj = sampler.options
                parts = attr.split(".")
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                setattr(obj, parts[-1], False)
            except Exception as e:  # option names change between versions
                print("could not set option", attr, "->", repr(e))
        pubs = [(c,) for _ in range(args.repeats) for c in isa]
        job = sampler.run(pubs)
        job_id = job.job_id()
        print("Submitted job", job_id, "- waiting for result (may queue)")
        result = job.result()
        for r in range(args.repeats):
            for ci, it in enumerate(items):
                pub_res = result[r * len(isa) + ci]
                raw.append(dict(circuit=ci, repeat=r, counts=dict(pub_res.data.meas.get_counts())))
    else:
        from qiskit_aer import AerSimulator

        sim = AerSimulator.from_backend(backend)
        job_id = "dry-run"
        for r in range(args.repeats):
            res = sim.run(isa, shots=args.shots, seed_simulator=1000 + r).result()
            for ci in range(len(isa)):
                raw.append(dict(circuit=ci, repeat=r, counts=res.get_counts(ci)))
    t_done = datetime.now(timezone.utc).isoformat()
    payload = dict(source=source, backend_name=backend.name, job_id=job_id, submitted_utc=t_submit, finished_utc=t_done,
                   snapshot_file=sp.name, config=vars(args), circuits=items, runs=raw,
                   warning=("SIMULATED data - not a hardware result" if source != "REAL_HARDWARE" else None))
    rp = out / f"hw_raw_{backend.name}_{stamp}.json"
    write_json(payload, rp)
    print("Raw shot data saved:", rp)
    print("Next: python hardware/hw_randomness_analysis.py", rp)


if __name__ == "__main__":
    main()
