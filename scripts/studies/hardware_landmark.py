#!/usr/bin/env python3
"""hardware_landmark -- a landmark detector, trained on the full training set, scored on hardware.

The dense detector needs the kernel between a test window and every support vector: 888 circuits per
window on split 7. A landmark (Nystrom) detector needs only the kernel between the window and its l
landmark windows: l circuits. Its landmark features are a linear map of those l entries, so the trained
detector is  score = beta . k + b.  The weights are fixed in simulation; hardware supplies the l measured
kernel entries of each test window.

Detector of the hardware run, fixed before the job (the plan file; the result file stores its MD5):
  training set   the 3,023 training windows of split 7 (the three-split protocol of the paper)
  landmarks      l = 8, draw 0 of landmark_sweep.py for split 7, with that script's ridge (1e-10)
  SVM            same class, C grid and group-aware cross-validation as the dense detector
  test windows   the 50 held-out windows of the hardware block (those of the three earlier runs)
  circuits       trained bipartite map, results/trained_parameters/bipartite_split7_restart0.json

Second detector, no additional QPU time: the 12 support windows of the hardware block as landmarks,
scored on the 50 x 12 blocks measured in the three earlier runs. These landmarks were not drawn by the
rule above, so this part is exploratory.

The script rebuilds both detectors in simulation, compares the first with the plan file and scores the
measured blocks. The hardware numbers of the first detector use the weights stored in the plan file.

Reads   results/studies/hardware_landmark_plan.json                        the detector fixed before the job
        results/dev_grid_multiseed/ibm_hardware/landmark_hw_ibm_*.json     measured 50 x l block, written by
                                                                           scripts/ibm_topology_kernel.py --block landmark
        results/dev_grid_multiseed/ibm_hardware/devgrid_hw_ibm_marrakesh_s7_n50*_*.json, topology_hw_*_paired_*.json
                                                                           the three earlier runs of the block
        the inputs of gate_count.py; configs/{features,quantum}.yaml; results/studies/landmark_sweep.csv
        if present: results/dev_grid_multiseed/checkpoints/{gram,res}_qsvm_crosslayer_s7.*   (cross-checks only)
Writes  results/studies/hardware_landmark_summary.json, hardware_landmark_runs.csv
        with --write-plan: the plan file, if it does not exist yet (the step before a hardware job)

No QPU or account is needed. Run: python scripts/studies/hardware_landmark.py
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_count as gc                                                     # noqa: E402  circuits, windows, trained parameters
from hardware_check import delong_paired, grouped_paired_bootstrap, stable  # noqa: E402

HW = REPO / "results" / "dev_grid_multiseed" / "ibm_hardware"
CK = REPO / "results" / "dev_grid_multiseed" / "checkpoints"
OUT = REPO / "results" / "studies"
PLAN = OUT / "hardware_landmark_plan.json"
SEED, ELL, DRAW = 7, 8, 0
REGS = (1e-10, 1e-3, 1e-2, 1e-1)     # ridge of the landmark features; 1e-10 is the value of landmark_sweep.py
N_EMU, EMU_SEED = 2000, 20261130     # noise emulation made before the job
N_JOBS = 8                           # detector fits in parallel threads


def window_inputs(idx):
    """Circuit inputs of dev_grid windows: reduced features with the age-of-information modulation
    (what gate_count.load_block() returns for the windows of the hardware block)."""
    Xr = np.load(CK / "reduced_s7.npz")["Xr"].astype(np.float64)
    aoi = pd.read_parquet(REPO / "runs/dev_grid/features.parquet", columns=["aoi"]).aoi.to_numpy(np.float64)
    x = Xr[idx].copy()
    x[:, gc.N_MOB:] *= np.exp(-aoi[idx] / gc.KAPPA)[:, None]
    return x


def states(X, p, couples):
    """Statevectors of the feature map for all rows of X at once. Per layer: RY then RZ on every qubit, then
    RZZ(theta) = exp(-i theta/2 ZZ) on the couples, which is diagonal. Qubit q is bit q of the basis index,
    as in Qiskit. main() checks the result against the circuits of gate_count.py."""
    n, X = gc.N, np.asarray(X, float)
    zsign = np.array([[1 - 2 * ((i >> q) & 1) for i in range(2 ** n)] for q in range(n)], float)   # Z eigenvalue of qubit q
    zz = np.array([zsign[i] * zsign[j] for i, j in couples])                                       # couples x 2^n
    psi = np.zeros((len(X),) + (2,) * n, complex)
    psi[(slice(None),) + (0,) * n] = 1.0
    for layer in range(p["w"].shape[0]):
        for q in range(n):
            th, ph = p["w"][layer, q] * X[:, q], p["u"][layer, q] * X[:, q]
            c, s, e = np.cos(th / 2), np.sin(th / 2), np.exp(-0.5j * ph)
            U = np.empty((len(X), 2, 2), complex)                           # RZ(ph) RY(th)
            U[:, 0, 0], U[:, 0, 1], U[:, 1, 0], U[:, 1, 1] = e * c, -e * s, np.conj(e) * s, np.conj(e) * c
            ax = 1 + (n - 1 - q)
            psi = np.moveaxis(np.einsum("n...b,nab->n...a", np.moveaxis(psi, ax, -1), U), -1, ax)
        theta = np.stack([-2.0 * p["gamma"][layer, k] * (np.pi - X[:, i]) * (np.pi - X[:, j])
                          for k, (i, j) in enumerate(couples)], axis=1)
        psi = (psi.reshape(len(X), -1) * np.exp(-0.5j * (theta @ zz))).reshape(psi.shape)
    return psi.reshape(len(X), -1)


def kern(A, B):
    return np.abs(A.conj() @ B.T) ** 2                                      # |<a|b>|^2


def agreement(K_hw, K_ex):
    """Measured against exact kernel entries: correlation, regression line and residual spread."""
    from scipy.stats import pearsonr
    a, c = np.polyfit(K_ex.ravel(), K_hw.ravel(), 1)
    return {"pearson_r": float(pearsonr(K_hw.ravel(), K_ex.ravel())[0]), "slope": float(a), "intercept": float(c),
            "residual_sd": float((K_hw.ravel() - (a * K_ex.ravel() + c)).std(ddof=2))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-plan", action="store_true",
                    help="write the plan file from the detector built here (before a hardware job); never overwrites")
    args = ap.parse_args()
    t0 = time.time()
    import qiskit
    import scipy
    import sklearn
    from joblib import Parallel, delayed
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from scipy.stats import rankdata
    from sklearn.metrics import average_precision_score, roc_auc_score
    from qkv2x.config import load_yaml
    from qkv2x.experiments.common import _cap_train_groupwise, group_split
    from qkv2x.models.qsvm import QuantumKernelSVM
    from qkv2x.quantum.kernels import nystrom_features

    run, sup, blk, x_sup, x_blk, params = gc.load_block()
    p, couples = params["bipartite"], gc.COUPLES["bipartite"]
    y_blk = np.array(run["detection"]["y_test"]).astype(int)
    fcfg, qcfg = load_yaml(str(REPO / "configs/features.yaml")), load_yaml(str(REPO / "configs/quantum.yaml"))
    C_grid, cv_folds = qcfg["svm"]["C_grid"], qcfg["svm"]["cv_folds"]
    df = pd.read_parquet(REPO / "runs/dev_grid/features.parquet", columns=["y", "group"])
    y, groups = df["y"].to_numpy().astype(int), df["group"].to_numpy()

    # ---------------------------------------------------------------- windows of split 7, exact kernels
    tr_all, _va, te = group_split(groups, y, fcfg["splits"]["test_frac"], fcfg["splits"]["val_frac"], SEED)
    tr = _cap_train_groupwise(tr_all, groups, qcfg.get("max_train", 3000), SEED)
    te6 = _cap_train_groupwise(te, groups, 6000, SEED + 1)
    assert set(blk.tolist()) <= set(te.tolist()), "a block window is not in the held-out split"
    assert not set(groups[blk]) & set(groups[tr]), "a block window shares a sender group with training"
    assert np.array_equal(window_inputs(blk), x_blk) and np.array_equal(window_inputs(sup), x_sup)
    S_tr, S_blk, S_sup, S_te6 = (states(x, p, couples) for x in (window_inputs(tr), x_blk, x_sup, window_inputs(te6)))
    ref = []
    for x in x_blk[:6]:                                                     # the simulator above against the Qiskit circuits
        qc = QuantumCircuit(gc.N)
        gc.u_gate(qc, x, p, couples)
        ref.append(Statevector(qc).data)
    ref = np.array(ref)
    sim_check = float(max(np.abs(kern(ref, S_blk[:6]) - kern(ref, ref)).max(),
                          np.abs(np.abs(np.sum(ref.conj() * S_blk[:6], axis=1)) - 1).max()))
    if sim_check > 1e-10:
        raise SystemExit(f"check FAILED: the statevectors built here differ from the Qiskit circuits ({sim_check:.1e})")
    y_tr, g_tr, g_blk = y[tr], groups[tr], groups[blk]
    K_tr, K_sup_exact = kern(S_tr, S_tr), kern(S_blk, S_sup)
    checks = {"simulator_vs_qiskit_circuits_max_abs_diff": sim_check, "n_train": int(len(tr)), "n_test": int(len(te6)),
              "block_windows_in_held_out_split": True, "block_shares_no_sender_group_with_training": True,
              "block_windows_in_the_6000_test_windows": int(len(set(blk.tolist()) & set(te6.tolist()))),
              "support_windows_in_training_split": int(len(set(sup.tolist()) & set(tr_all.tolist()))),
              "support_windows_in_capped_training_set": int(len(set(sup.tolist()) & set(tr.tolist()))),
              "max_abs_diff_vs_exact_block_of_the_earlier_runs": float(np.abs(K_sup_exact - np.array(run["K_te_sim"])).max())}
    if (CK / "gram_qsvm_crosslayer_s7.npz").exists():                       # Gram of the dense detector of dev_multiseed.py
        G = np.load(CK / "gram_qsvm_crosslayer_s7.npz")["K_tr"]
        checks["max_abs_diff_vs_dense_gram_checkpoint"] = float(np.abs(K_tr - G).max()) if G.shape == K_tr.shape else None
    print("checks:", json.dumps(checks), flush=True)

    # ---------------------------------------------------------------- dense detector on the same windows (reference, simulation only)
    m = QuantumKernelSVM(C_grid=C_grid, cv_folds=cv_folds).fit(K_tr, y_tr, groups=g_tr)
    s6, sb = m.decision_function(kern(S_te6, S_tr)), stable(m.decision_function(kern(S_blk, S_tr)))
    dense = {"C": float(m.best_C_), "n_support": int(len(m.svc_.support_)), "roc_6000": float(roc_auc_score(y[te6], s6)),
             "pr_6000": float(average_precision_score(y[te6], s6)), "roc_block": float(roc_auc_score(y_blk, sb))}
    if (CK / "res_qsvm_crosslayer_s7.json").exists():
        res = json.loads((CK / "res_qsvm_crosslayer_s7.json").read_text())
        if np.array_equal(np.array(res["y"]).astype(int), y[te6]):
            dense["roc_6000_of_dev_multiseed"] = float(res["row"]["roc_auc"])
    print("dense detector:", dense, flush=True)

    # ---------------------------------------------------------------- a landmark detector as  score = beta . k + b
    def landmark_detector(S_lm, reg):
        W, C_tr = kern(S_lm, S_lm), kern(S_tr, S_lm)
        phi_tr = nystrom_features(C_tr, W, reg=reg)
        svm = QuantumKernelSVM(C_grid=C_grid, cv_folds=cv_folds).fit(phi_tr @ phi_tr.T, y_tr, groups=g_tr)

        def f(K):
            return svm.decision_function(nystrom_features(np.atleast_2d(K), W, reg=reg) @ phi_tr.T)

        ell = len(S_lm)
        b = float(f(np.zeros((1, ell)))[0])
        beta = f(np.eye(ell)) - b
        K6 = kern(S_te6, S_lm)
        assert np.abs((K6 @ beta + b) - f(K6)).max() < 1e-8                 # the detector is linear in the l kernel entries
        return {"reg": reg, "C": float(svm.best_C_), "n_support": int(len(svm.svc_.support_)), "beta": beta.tolist(), "b": b,
                "W": W.tolist(), "W_eigenvalues": np.linalg.eigvalsh(W).tolist(), "beta_norm": float(np.linalg.norm(beta)),
                "roc_6000": float(roc_auc_score(y[te6], K6 @ beta + b)),
                "pr_6000": float(average_precision_score(y[te6], K6 @ beta + b))}

    def score(det, K):
        return stable(np.asarray(K) @ np.array(det["beta"]) + det["b"])

    def paired(s_hw, s_ex):
        dl, gb = delong_paired(y_blk, s_hw, s_ex), grouped_paired_bootstrap(y_blk, s_hw, s_ex, g_blk)
        return {"roc_hw": float(roc_auc_score(y_blk, s_hw)), "roc_exact": float(roc_auc_score(y_blk, s_ex)), "delta": dl["delta"],
                "delong_p": dl["p"], "boot_lo": gb["lo"], "boot_hi": gb["hi"], "boot_p": gb["p_two_sided"]}

    def auc_many(S):                                                        # ROC-AUC of every row of S (draws x windows)
        R, n_pos = rankdata(S, axis=1), int(y_blk.sum())
        return (R[:, y_blk == 1].sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y_blk) - n_pos))

    lm = np.sort(np.random.default_rng(100000 * SEED + 100 * ELL + DRAW).choice(len(tr), ELL, replace=False))
    K_blk_lm = kern(S_blk, S_tr[lm])
    # threads, not processes: the SVM solver and the matrix products release the interpreter lock
    fitted = Parallel(n_jobs=N_JOBS, backend="threading")(delayed(landmark_detector)(S, reg) for S in (S_tr[lm], S_sup) for reg in REGS)
    built, built_sup = fitted[:len(REGS)], fitted[len(REGS):]

    # ---------------------------------------------------------------- the three earlier runs: 50 x 12 measured entries each
    earlier = {}
    for f in sorted(glob.glob(str(HW / "devgrid_hw_ibm_marrakesh_s7_n50*_*.json"))):
        d = json.loads(Path(f).read_text())
        assert d["test_idx"] == blk.tolist() and d["train_idx"] == sup.tolist()
        earlier[Path(f).name] = np.array(d["K_hw"], float)
    for f in sorted(glob.glob(str(HW / "topology_hw_ibm_*_paired_*.json"))):
        d, K = json.loads(Path(f).read_text()), np.full((len(blk), len(sup)), np.nan)
        for c in d["circuits"]:
            if c["design"] == "bipartite":
                assert c["test_idx"] == blk[c["test_pos"]] and c["support_idx"] == sup[c["support_pos"]]
                K[c["test_pos"], c["support_pos"]] = c["p0"]
        assert not np.isnan(K).any()
        earlier[Path(f).name] = K
    noise = {name: agreement(K, K_sup_exact) for name, K in earlier.items()}

    # ---------------------------------------------------------------- noise of the earlier runs on the new entries (made before the job)
    emu_rng = np.random.default_rng(EMU_SEED)
    for det in built:
        s_ex = score(det, K_blk_lm)
        det["roc_block"], det["scores_block_exact"], emu = float(roc_auc_score(y_blk, s_ex)), s_ex.tolist(), {}
        for name, nz in noise.items():
            Kn = nz["slope"] * K_blk_lm + nz["intercept"] + emu_rng.normal(0, nz["residual_sd"], (N_EMU,) + K_blk_lm.shape)
            aucs = auc_many(stable(Kn @ np.array(det["beta"]) + det["b"]))
            emu[name] = {"mean": float(np.mean(aucs)), "p05": float(np.percentile(aucs, 5)), "p95": float(np.percentile(aucs, 95))}
        det["emulated_hardware_roc_block"] = emu

    # ---------------------------------------------------------------- the plan file
    if args.write_plan:
        if PLAN.exists():
            raise SystemExit(f"{PLAN} exists: it is the detector of a measured run and is not overwritten")
        sweep = pd.read_csv(OUT / "landmark_sweep.csv")
        pub = sweep[(sweep.seed == SEED) & (sweep.landmarks == ELL)]
        PLAN.write_text(json.dumps({
            "study": "landmark detector on hardware", "seed": SEED, "landmarks": ELL, "draw": DRAW,
            "landmark_rule": "np.random.default_rng(100000*seed + 100*l + draw).choice(n_train, l, replace=False), sorted",
            "landmark_pos_in_training_set": lm.tolist(), "landmark_idx": tr[lm].tolist(), "landmark_y": y_tr[lm].tolist(),
            "block_test_idx": blk.tolist(), "block_y": y_blk.tolist(), "K_block_landmarks_exact": K_blk_lm.tolist(),
            "public_sweep_roc_6000_this_draw": float(pub[pub.draw == DRAW].roc_auc.iloc[0]),
            "public_sweep_roc_6000_ten_draws": sorted(pub.roc_auc.round(4).tolist()),
            "detectors": built, "dense_detector": dense, "checks": checks, "primary_reg": REGS[0],
            "primary_reg_reason": "the detector of landmark_sweep.py, unchanged",
            "frozen_utc": datetime.now(timezone.utc).isoformat()}, indent=1))
        print(f"plan written: {PLAN}, MD5 {hashlib.md5(PLAN.read_bytes()).hexdigest()}; landmark windows {tr[lm].tolist()}")
        return
    if not PLAN.exists():
        raise SystemExit(f"{PLAN} not found (it ships with the repository; --write-plan builds a new one)")
    raw = PLAN.read_bytes()
    plan, plan_md5 = json.loads(raw), hashlib.md5(raw).hexdigest()
    if plan["landmark_idx"] != tr[lm].tolist() or plan["block_test_idx"] != blk.tolist() or plan["block_y"] != y_blk.tolist():
        raise SystemExit("check FAILED: the landmark or test windows built here are not those of the plan file")
    dets = {d["reg"]: d for d in plan["detectors"]}
    primary = plan["primary_reg"]
    K_ex = np.array(plan["K_block_landmarks_exact"], float)
    checks["rebuilt_vs_plan"] = {
        "exact_block_max_abs_diff": float(np.abs(K_ex - K_blk_lm).max()),
        "weights_max_abs_diff": float(max(np.abs(np.array(d["beta"] + [d["b"]]) - np.array(dets[d["reg"]]["beta"] + [dets[d["reg"]]["b"]])).max() for d in built)),
        "exact_scores_max_abs_diff": float(max(np.abs(np.array(d["scores_block_exact"]) - np.array(dets[d["reg"]]["scores_block_exact"])).max() for d in built)),
        "same_C": all(d["C"] == dets[d["reg"]]["C"] for d in built)}
    print("rebuilt against the plan file:", json.dumps(checks["rebuilt_vs_plan"]), flush=True)
    if checks["rebuilt_vs_plan"]["weights_max_abs_diff"] > 1e-3 or checks["rebuilt_vs_plan"]["exact_block_max_abs_diff"] > 1e-6:
        raise SystemExit("check FAILED: the detector rebuilt here is not the detector of the plan file")

    # ---------------------------------------------------------------- the landmark detector on its measured block
    runs, K_all, table = [], [], []
    for f in sorted(glob.glob(str(HW / "landmark_hw_ibm_*.json"))):
        d = json.loads(Path(f).read_text())
        if d["plan_md5"] != plan_md5:
            raise SystemExit(f"{Path(f).name} was measured for another plan file")
        K = np.full(K_ex.shape, np.nan)
        for c in d["circuits"]:
            assert c["design"] == "bipartite" and c["test_idx"] == blk[c["test_pos"]] and c["y_test"] == y_blk[c["test_pos"]]
            assert c["landmark_idx"] == plan["landmark_idx"][c["landmark_pos"]]
            K[c["test_pos"], c["landmark_pos"]] = c["p0"]
        assert not np.isnan(K).any(), f"{Path(f).name}: missing entries"
        row = {"file": Path(f).name, "backend": d["backend"], "shots": d["shots"], "n_circuits": d["n_circuits"],
               "qpu_seconds": d["qpu_seconds"], "submitted_utc": d["submitted_utc"], "initial_layout": d["initial_layout"],
               "n_entries": int(K.size), **agreement(K, K_ex), **paired(score(dets[primary], K), score(dets[primary], K_ex)),
               "other_ridge_values": {str(r): paired(score(det, K), score(det, K_ex)) for r, det in dets.items() if r != primary},
               "calibration_at_submission": d.get("calibration_at_submission")}
        runs.append(row)
        K_all.append(K)
        table.append({"detector": f"{ELL} landmarks, draw {DRAW}", "file": row["file"],
                      **{k: row[k] for k in ("pearson_r", "slope", "roc_hw", "roc_exact", "delta", "delong_p", "boot_lo", "boot_hi")}})
    if not runs:
        raise SystemExit("no landmark_hw_ibm_*.json result file found")
    run_avg = None
    if len(runs) > 1:
        run_avg = paired(stable(np.mean([score(dets[primary], K) for K in K_all], axis=0)), score(dets[primary], K_ex))

    # ---------------------------------------------------------------- 12 support windows as landmarks, on the three earlier runs
    support = []
    for det in built_sup:
        s_ex = score(det, K_sup_exact)
        per_run = {name: {**noise[name], **paired(score(det, K), s_ex)} for name, K in earlier.items()}
        rocs = [v["roc_hw"] for v in per_run.values()]
        support.append({**det, "roc_block": float(roc_auc_score(y_blk, s_ex)), "per_run": per_run,
                        "roc_hw_mean": float(np.mean(rocs)), "roc_hw_sd": float(np.std(rocs, ddof=1)),
                        "run_averaged": paired(stable(np.mean([score(det, K) for K in earlier.values()], axis=0)), s_ex)})
    for name, v in support[0]["per_run"].items():
        table.append({"detector": f"{len(sup)} support windows as landmarks", "file": name,
                      **{k: v[k] for k in ("pearson_r", "slope", "roc_hw", "roc_exact", "delta", "delong_p", "boot_lo", "boot_hi")}})

    keep = ("C", "n_support", "beta_norm", "roc_6000", "pr_6000", "roc_block")
    out = {"what": "landmark detectors trained on the full training set of split 7, scored with kernel entries measured on hardware",
           "protocol": {"training_windows": int(len(tr)), "test_windows_hardware": int(len(blk)), "test_windows_simulation": int(len(te6)),
                        "map": "trained bipartite map (bipartite_split7_restart0, best_batch)", "ridge": primary,
                        "landmark_rule": plan["landmark_rule"], "initial_layout": gc.PINNED, "optimization_level": 3,
                        "seed_transpiler": gc.SEED, "error_mitigation": "none",
                        "tests": "DeLong paired test; sender-grouped bootstrap (B=2000), hardware against exact scores on the same windows",
                        "scores": "decision scores rounded to 10 decimals, so mathematically tied windows are tied on every machine"},
           "plan": {"file": PLAN.name, "md5": plan_md5, "fixed_utc": plan.get("frozen_utc"), "landmarks": ELL, "draw": DRAW,
                    "landmark_idx": plan["landmark_idx"], "landmark_labels": plan["landmark_y"]},
           "checks": checks,
           "dense_detector_simulation": dense,
           "landmark_detector": {**{k: dets[primary][k] for k in keep},
                                 "roc_6000_fraction_of_dense": dets[primary]["roc_6000"] / dense["roc_6000"],
                                 "circuits_per_window": ELL, "runs": runs, "run_averaged": run_avg,
                                 "emulated_before_the_job": dets[primary]["emulated_hardware_roc_block"]},
           "support_windows_as_landmarks": {"note": "exploratory: these landmarks were not drawn by the rule of the plan; no QPU time",
                                            "n_landmarks": int(len(sup)), "landmark_idx": sup.tolist(),
                                            **{k: support[0][k] for k in keep + ("beta", "b", "per_run", "roc_hw_mean", "roc_hw_sd", "run_averaged")},
                                            "other_ridge_values": {str(s["reg"]): {"roc_block": s["roc_block"], "roc_hw_mean": s["roc_hw_mean"],
                                                                                   "roc_hw": [v["roc_hw"] for v in s["per_run"].values()]}
                                                                   for s in support[1:]}},
           "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "qiskit": qiskit.__version__},
           "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hardware_landmark_summary.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(table).to_csv(OUT / "hardware_landmark_runs.csv", index=False)

    d8 = dets[primary]
    print(f"landmark detector, {ELL} landmarks: C {d8['C']}, ROC-AUC {d8['roc_6000']:.4f} on {len(te6)} windows "
          f"(dense {dense['roc_6000']:.4f}, {dense['n_support']} support vectors), {d8['roc_block']:.4f} on the block (dense {dense['roc_block']:.4f})")
    for r in runs:
        print(f"  {r['file']}: r {r['pearson_r']:.3f}, slope {r['slope']:.4f}; hardware ROC-AUC {r['roc_hw']:.4f} against {r['roc_exact']:.4f} exact "
              f"(delta {r['delta']:+.4f}, DeLong p {r['delong_p']:.3f}, bootstrap CI [{r['boot_lo']:+.3f}, {r['boot_hi']:+.3f}]); "
              f"other ridge values " + ", ".join(f"{v['roc_hw']:.4f}" for v in r["other_ridge_values"].values()))
    s0 = support[0]
    print(f"{len(sup)} support windows as landmarks: C {s0['C']}, ROC-AUC {s0['roc_6000']:.4f} on {len(te6)} windows, {s0['roc_block']:.4f} on the block; "
          f"hardware " + ", ".join(f"{v['roc_hw']:.4f} (p {v['delong_p']:.3f})" for v in s0["per_run"].values())
          + f"; mean {s0['roc_hw_mean']:.4f} +- {s0['roc_hw_sd']:.4f}; run-averaged {s0['run_averaged']['roc_hw']:.4f} (p {s0['run_averaged']['delong_p']:.3f})")


if __name__ == "__main__":
    main()
