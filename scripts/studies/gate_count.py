"""Compiled gate counts of the fidelity circuits: bipartite against all-pairs coupling.

Counts the two-qubit gates and the two-qubit depth of the compute-uncompute circuits of the
50-window hardware block (50 test windows x 12 support windows) after compilation for
ibm_marrakesh, for the trained bipartite map and the trained all-pairs map. No QPU time and no
IBM account are needed: the device is the offline snapshot shipped with qiskit-ibm-runtime
(FakeMarrakesh). The compiler settings are those of the hardware runs (optimisation level 3,
transpiler seed 7, pinned layout). A default-layout comparison and a sweep over ten transpiler
seeds are included. The script first checks that the bipartite circuits built here have the
exact kernel stored with the hardware run.

Reads   results/dev_grid_multiseed/ibm_hardware/devgrid_hw_ibm_marrakesh_s7_n50_trgram_1792280663.json
        results/dev_grid_multiseed/checkpoints/reduced_s7.npz    (written by scripts/dev_multiseed.py)
        runs/dev_grid/features.parquet                            (age of information of each window)
        results/trained_parameters/{bipartite,all_pairs}_split7_restart0.json
Writes  results/studies/gate_counts.csv           one row per compiled circuit
        results/studies/gate_counts_by_seed.csv   medians for ten transpiler seeds, pinned layout
        results/studies/gate_count_summary.json   counts, savings, check and settings

Run: python scripts/studies/gate_count.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "studies"
RUN = REPO / "results/dev_grid_multiseed/ibm_hardware/devgrid_hw_ibm_marrakesh_s7_n50_trgram_1792280663.json"
N, N_MOB, KAPPA, SEED = 8, 4, 0.5, 7
PINNED = [33, 34, 35, 39, 51, 52, 53, 58]
COUPLES = {"bipartite": [(i, j) for i in range(N_MOB) for j in range(N_MOB, N)],
           "all_pairs": [(i, j) for i in range(N) for j in range(i + 1, N)]}
TWOQ = {"cx", "cz", "ecr", "rzz"}


def u_gate(qc, x, p, couples):
    """The feature map of src/qkv2x/quantum/featuremap.py as a Qiskit circuit."""
    for layer in range(p["w"].shape[0]):
        for i in range(N):
            qc.ry(float(p["w"][layer, i] * x[i]), i)
            qc.rz(float(p["u"][layer, i] * x[i]), i)
        for c, (i, j) in enumerate(couples):
            psi = (np.pi - x[i]) * (np.pi - x[j])
            qc.rzz(float(-2.0 * p["gamma"][layer, c] * psi), i, j)


def pair_circuit(x_i, x_j, p, couples, measure=True):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N, N)
    u_gate(qc, x_i, p, couples)
    inv = QuantumCircuit(N)
    u_gate(inv, x_j, p, couples)
    qc.compose(inv.inverse(), inplace=True)
    if measure:
        qc.measure(range(N), range(N))
    return qc


def load_block():
    """Windows, model inputs and trained parameters of the 50-window hardware block."""
    run = json.loads(RUN.read_text())
    tr, te = np.array(run["train_idx"]), np.array(run["test_idx"])
    assert run["initial_layout"] == PINNED and len(tr) == 12 and len(te) == 50
    Xr = np.load(REPO / "results/dev_grid_multiseed/checkpoints/reduced_s7.npz")["Xr"].astype(np.float64)
    aoi = pd.read_parquet(REPO / "runs/dev_grid/features.parquet", columns=["aoi"]).aoi.to_numpy(np.float64)
    x_tr, x_te = Xr[tr].copy(), Xr[te].copy()
    x_tr[:, N_MOB:] *= np.exp(-aoi[tr] / KAPPA)[:, None]          # age-of-information modulation
    x_te[:, N_MOB:] *= np.exp(-aoi[te] / KAPPA)[:, None]
    params = {}
    for arm in COUPLES:
        d = json.loads((REPO / f"results/trained_parameters/{arm}_split7_restart0.json").read_text())
        params[arm] = {k: np.array(v, dtype=np.float64) for k, v in d["parameters"]["best_batch"].items()}
        assert params[arm]["gamma"].shape == (2, len(COUPLES[arm]))
    return run, tr, te, x_tr, x_te, params


def exact_kernel(xa, xb, p, couples):
    """Statevector fidelity of the circuits pair_circuit(a, b) for a in xa, b in xb."""
    from qiskit.quantum_info import Statevector
    return np.array([[abs(Statevector(pair_circuit(a, b, p, couples, measure=False)).data[0]) ** 2 for b in xb]
                     for a in xa])


def counts(isa):
    ops = dict(isa.count_ops())
    return {"twoq_gates": int(sum(v for g, v in ops.items() if g in TWOQ)),
            "twoq_depth": int(isa.depth(lambda inst: len(inst.qubits) == 2)),
            "depth": int(isa.depth()), "total_gates": int(sum(ops.values()))}


def summarise(df, sd, dev, versions):
    """Summary of the two tables written by main()."""
    summ = df.groupby(["layout", "design"]).agg(
        n_circuits=("circuit", "size"), logical_rzz=("logical_rzz", "first"),
        twoq_min=("twoq_gates", "min"), twoq_median=("twoq_gates", "median"), twoq_max=("twoq_gates", "max"),
        twoq_depth_median=("twoq_depth", "median"), twoq_depth_max=("twoq_depth", "max"),
        depth_median=("depth", "median")).reset_index()
    out = {"device": "offline snapshot of ibm_marrakesh (qiskit_ibm_runtime.fake_provider.FakeMarrakesh); no QPU, no account",
           "settings": {"optimization_level": 3, "seed_transpiler": SEED, "pinned_layout": PINNED},
           "versions": versions,
           "check_exact_kernel_vs_hardware_run_max_abs_diff": dev,
           "summary": json.loads(summ.to_json(orient="records"))}
    for lname in ("pinned", "default"):
        a = summ[(summ.layout == lname) & (summ.design == "bipartite")].iloc[0]
        b = summ[(summ.layout == lname) & (summ.design == "all_pairs")].iloc[0]
        out[f"{lname}_layout"] = {
            "twoq_gates_bipartite": float(a.twoq_median), "twoq_gates_all_pairs": float(b.twoq_median),
            "fewer_twoq_gates_pct": round(float(100 * (1 - a.twoq_median / b.twoq_median)), 1),
            "twoq_depth_bipartite": float(a.twoq_depth_median), "twoq_depth_all_pairs": float(b.twoq_depth_median),
            "lower_twoq_depth_pct": round(float(100 * (1 - a.twoq_depth_median / b.twoq_depth_median)), 1)}
    piv = sd.pivot(index="seed", columns="design", values="twoq_median")
    by_seed = 100 * (1 - piv["bipartite"] / piv["all_pairs"])
    out["ten_transpiler_seeds_pinned"] = {
        "twoq_gates_bipartite_range": [float(piv["bipartite"].min()), float(piv["bipartite"].max())],
        "twoq_gates_all_pairs_range": [float(piv["all_pairs"].min()), float(piv["all_pairs"].max())],
        "fewer_twoq_gates_pct_range": [round(float(by_seed.min()), 1), round(float(by_seed.max()), 1)]}
    return summ, out


def main() -> None:
    import qiskit
    import qiskit_ibm_runtime
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

    run, tr, te, x_tr, x_te, params = load_block()
    pairs = [(i, j) for i in range(len(te)) for j in range(len(tr))]

    def circuits(arm, sel):
        return [pair_circuit(x_te[i], x_tr[j], params[arm], COUPLES[arm]) for i, j in sel]

    # the bipartite circuits built here must be those of the hardware run
    K = exact_kernel(x_te, x_tr, params["bipartite"], COUPLES["bipartite"])
    dev = float(np.max(np.abs(K - np.array(run["K_te_sim"]))))
    if dev > 1e-3:
        raise SystemExit(f"check FAILED: exact kernel differs from the stored kernel of the hardware run by {dev:.2e}")
    print(f"check: exact kernel of the bipartite circuits vs the hardware run, max |diff| = {dev:.1e} (OK)")

    backend = FakeMarrakesh()
    rows = []
    for lname, layout, sel in (("pinned", PINNED, pairs), ("default", None, pairs[:60])):
        pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=SEED,
                                          initial_layout=layout)
        for arm in COUPLES:
            logical = int(dict(circuits(arm, sel[:1])[0].count_ops()).get("rzz", 0))
            for k, isa in enumerate(pm.run(circuits(arm, sel))):
                rows.append({"layout": lname, "design": arm, "circuit": k, "logical_rzz": logical, **counts(isa)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "gate_counts.csv", index=False)

    # transpiler seeds 0-9, pinned layout, 60 circuits spread over the block
    sub, srows = [(i, j) for i in range(0, len(te), 5) for j in range(0, len(tr), 2)], []
    for seed in range(10):
        pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=seed,
                                          initial_layout=PINNED)
        for arm in COUPLES:
            c = [counts(isa) for isa in pm.run(circuits(arm, sub))]
            g = [x["twoq_gates"] for x in c]
            srows.append({"seed": seed, "design": arm, "twoq_median": float(np.median(g)),
                          "twoq_min": int(min(g)), "twoq_max": int(max(g)),
                          "twoq_depth_median": float(np.median([x["twoq_depth"] for x in c]))})
    sd = pd.DataFrame(srows)
    sd.to_csv(OUT / "gate_counts_by_seed.csv", index=False)

    summ, out = summarise(df, sd, dev, {"qiskit": qiskit.__version__,
                                        "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__})
    (OUT / "gate_count_summary.json").write_text(json.dumps(out, indent=1))
    print(summ.to_string(index=False))
    print("pinned layout :", out["pinned_layout"])
    print("default layout:", out["default_layout"])
    print("ten seeds     :", out["ten_transpiler_seeds_pinned"])


if __name__ == "__main__":
    main()
