#!/usr/bin/env python3
"""Hardware comparison of the two coupling maps: bipartite against all-pairs.

Measures the compute-uncompute fidelity circuits of both trained maps on the windows of the
50-window hardware block. The circuits of the two maps alternate inside the job, so device drift
affects them equally. Windows, support set, pinned layout, shots and compiler settings are those of
the 50-window runs of scripts/ibm_devgrid_kernel.py. This script only builds, compiles, submits and
fetches; the analysis is scripts/studies/hardware_topology.py.

The landmark block measures, with the bipartite map only, the kernel entries a landmark detector needs:
the same 50 test windows against the landmark windows of a plan file. Detector, plan file and analysis
are those of scripts/studies/hardware_landmark.py.

Blocks
  paired    50 test windows x 12 support windows x 2 maps                       1,200 circuits
  subset    --windows W test windows (balanced; --skip S to move on) x 12 x 2    24*W circuits
  smoke     3 test-support pairs x 2 maps                                           6 circuits
  landmark  50 test windows x the l landmark windows of --plan-file, bipartite    50*l circuits (l = 8: 400)

Usage
  python scripts/ibm_topology_kernel.py --block smoke --backend fake       # offline: device snapshot with its noise model, no account
  export QISKIT_IBM_TOKEN="<YOUR_IBM_QUANTUM_TOKEN>"                       # your own account (README, Section 7)
  python scripts/ibm_topology_kernel.py --block paired                     # plan and cost estimate only
  python scripts/ibm_topology_kernel.py --block paired --confirm           # submit
  python scripts/ibm_topology_kernel.py --block landmark --confirm         # the block of the landmark detector
  python scripts/ibm_topology_kernel.py --fetch JOB_ID                     # collect the finished job

Cost on ibm_marrakesh at 1,024 shots: about 0.30 QPU seconds per circuit plus about 2.4 s per job
(the paired block used 368 s, the landmark block 123 s). --max-seconds sets the job's max_execution_time; a job that reaches it
is cancelled by the service, returns nothing and is still charged.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "studies"))
import gate_count as gc  # noqa: E402  circuits, windows and trained parameters of the block

OUT = REPO / "results" / "dev_grid_multiseed" / "ibm_hardware"
SHOTS = 1024
DEVICE = "ibm_marrakesh"
RATE, OVERHEAD = 0.305, 2.4          # QPU seconds per circuit and per job, measured on ibm_marrakesh


def balanced(y_te, n, skip=0):
    """n/2 attack and n/2 benign test windows in index order, after skipping the first skip/2 of each."""
    s = skip // 2
    pos, neg = np.where(y_te == 1)[0][s: s + n // 2], np.where(y_te == 0)[0][s: s + n - n // 2]
    return sorted(pos.tolist() + neg.tolist())


def calibration(backend):
    """Reported calibration of the pinned qubits and of the CZ gates between them (stored with the result, not used)."""
    try:
        t, out = backend.target, {"qubits": {}, "cz": {}}
        for q in gc.PINNED:
            qp = backend.qubit_properties(q)
            out["qubits"][str(q)] = {"t1_us": round(qp.t1 * 1e6, 1) if qp.t1 else None, "t2_us": round(qp.t2 * 1e6, 1) if qp.t2 else None,
                                     "readout_error": t["measure"][(q,)].error}
        for (a, b), prop in t["cz"].items():
            if a in gc.PINNED and b in gc.PINNED and prop is not None:
                out["cz"][f"{a}-{b}"] = prop.error
        return out
    except Exception as e:  # noqa: BLE001 - a missing property must never block a run
        return {"unavailable": type(e).__name__}


def plan(block, y_te, windows, skip=0, n_landmarks=0):
    """List of (map, test position, support or landmark position); the two maps alternate."""
    if block == "landmark":
        return [("bipartite", i, j) for i in range(len(y_te)) for j in range(n_landmarks)]
    if block == "smoke":
        return [(d, i, j) for i, j in ((0, 0), (1, 1), (2, 2)) for d in ("bipartite", "all_pairs")]
    if block == "subset":
        return [(d, i, j) for i in balanced(y_te, windows, skip) for j in range(12) for d in ("bipartite", "all_pairs")]
    return [(d, i, j) for i in range(len(y_te)) for j in range(12) for d in ("bipartite", "all_pairs")]


def write_result(backend, block, stamp, qpu_seconds, meta, p0, submitted=None, extra=None):
    name = f"landmark_hw_{backend}_s{gc.SEED}_{stamp}.json" if block == "landmark" else f"topology_hw_{backend}_s{gc.SEED}_{block}_{stamp}.json"
    path = OUT / name
    path.write_text(json.dumps({"dataset": "dev_grid", "backend": backend, "seed": gc.SEED, "block": block, "shots": SHOTS,
                                "initial_layout": gc.PINNED, "optimization_level": 3, "seed_transpiler": gc.SEED,
                                "qpu_seconds": qpu_seconds, "n_circuits": len(p0), "submitted_utc": submitted, **(extra or {}),
                                "circuits": [{**c, "p0": p} for c, p in zip(meta, p0)]}, indent=1))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--block", choices=["paired", "subset", "smoke", "landmark"])
    ap.add_argument("--plan-file", default=str(REPO / "results" / "studies" / "hardware_landmark_plan.json"),
                    help="landmark block: the plan file that lists the landmark windows")
    ap.add_argument("--windows", type=int, default=12, help="subset block: number of test windows (even)")
    ap.add_argument("--skip", type=int, default=0, help="subset block: skip this many windows (even) measured before")
    ap.add_argument("--backend", default=DEVICE, help=f"device name (default {DEVICE}) | fake (offline snapshot, no account)")
    ap.add_argument("--max-seconds", type=int, default=None, help="max_execution_time of the job in QPU seconds")
    ap.add_argument("--confirm", action="store_true", help="submit; without it the script only prints the plan")
    ap.add_argument("--fetch", default=None, metavar="JOB_ID")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ collect a finished job
    if args.fetch:
        from qkv2x.quantum.ibm_account import get_service
        svc, _ = get_service()
        job = svc.job(args.fetch)
        status = str(job.status())
        print(f"[fetch] {args.fetch} status {status}")
        if "DONE" not in status.upper():
            return
        stub = json.loads((OUT / f"topology_pending_{args.fetch}.json").read_text())
        res, zeros, p0 = job.result(), "0" * gc.N, []
        for k in range(len(stub["circuits"])):
            d = res[k].data
            counts = d.c.get_counts() if hasattr(d, "c") else next(iter(d.values())).get_counts()
            p0.append(counts.get(zeros, 0) / SHOTS)
        stamp = int(datetime.fromisoformat(stub["submitted_utc"]).timestamp())
        path = write_result(job.backend().name, stub["block"], stamp, float(job.usage()), stub["circuits"], p0, stub["submitted_utc"],
                            stub.get("extra"))
        print(f"[fetch] {len(p0)} circuits, {float(job.usage()):.1f} QPU s -> {path}")
        return

    # ------------------------------------------------------------------ plan
    if not args.block:
        ap.error("--block or --fetch is required")
    run, tr, te, x_tr, x_te, params = gc.load_block()
    y_te = np.array(run["detection"]["y_test"])
    kind, extra = "support", {}
    if args.block == "landmark":                     # the counterpart windows are the landmarks of the plan file, not the support set
        import hashlib
        from hardware_landmark import window_inputs
        raw = Path(args.plan_file).read_bytes()
        lp = json.loads(raw)
        if lp["block_test_idx"] != te.tolist():
            raise SystemExit("[ABORT] the plan file was made for other test windows")
        tr, kind, extra = np.array(lp["landmark_idx"]), "landmark", {"plan_md5": hashlib.md5(raw).hexdigest()}
        x_tr = window_inputs(tr)
        print(f"[plan] landmark windows {tr.tolist()} (plan file MD5 {extra['plan_md5']})")
    items = plan(args.block, y_te, args.windows, args.skip, len(tr))
    est = OVERHEAD + RATE * len(items)
    print(f"[plan] block {args.block}: {len(items)} circuits ({len(items) // len({d for d, _, _ in items})} per map) x {SHOTS} shots; "
          f"estimated {est:.0f} QPU s on {DEVICE}")
    circs = [gc.pair_circuit(x_te[i], x_tr[j], params[d], gc.COUPLES[d]) for d, i, j in items]
    meta = [{"design": d, "test_pos": int(i), f"{kind}_pos": int(j), "test_idx": int(te[i]), f"{kind}_idx": int(tr[j]),
             "y_test": int(y_te[i])} for d, i, j in items]
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

    if args.backend == "fake":                       # offline check of the whole path
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
        backend = FakeMarrakesh()
        pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=gc.SEED,
                                          initial_layout=gc.PINNED)
        isa = pm.run(circs)
        r = AerSimulator.from_backend(backend, seed_simulator=gc.SEED).run(isa, shots=SHOTS).result()
        p0 = [r.get_counts(k).get("0" * gc.N, 0) / SHOTS for k in range(len(isa))]
        path = write_result("fake_marrakesh", args.block, "offline", None, meta, p0, None, extra)
        twoq = [sum(v for g, v in c.count_ops().items() if g in gc.TWOQ) for c in isa]
        print(f"[fake] wrote {path}; two-qubit gates per circuit {min(twoq)} to {max(twoq)}")
        return

    # ------------------------------------------------------------------ device
    from qkv2x.quantum.ibm_account import get_service, remaining_seconds
    svc, who = get_service()
    rem = remaining_seconds(svc).get("remaining_s")
    print(f"[account] {who}: {rem} QPU s left")
    if isinstance(rem, (int, float)) and rem < est:
        raise SystemExit(f"[ABORT] the account has {rem} s left, the estimate is {est:.0f} s; use --block subset")
    if args.max_seconds is not None and est * 1.08 > args.max_seconds:
        raise SystemExit(f"[ABORT] the estimate {est:.0f} s (+8%) does not fit --max-seconds {args.max_seconds}")
    backend = svc.backend(args.backend)
    print(f"[device] {backend.name}: queue {backend.status().pending_jobs}, operational {backend.status().operational}")
    extra["calibration_at_submission"] = calibration(backend)
    if not args.confirm:
        print("[dry-run] nothing submitted; add --confirm to submit")
        return
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=gc.SEED, initial_layout=gc.PINNED)
    isa = pm.run(circs)
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)                 # default options: no error mitigation
    if args.max_seconds is not None:
        sampler.options.max_execution_time = int(args.max_seconds)
    job = sampler.run(isa, shots=SHOTS)
    jid = job.job_id()
    (OUT / f"topology_pending_{jid}.json").write_text(json.dumps(
        {"job_id": jid, "block": args.block, "submitted_utc": datetime.now(timezone.utc).isoformat(), "extra": extra,
         "circuits": meta}, indent=1))
    print(f"[submitted] job {jid} on {backend.name}: {len(isa)} circuits, estimate {est:.0f} s")
    print(f"            collect with: python scripts/ibm_topology_kernel.py --fetch {jid}")


if __name__ == "__main__":
    main()
