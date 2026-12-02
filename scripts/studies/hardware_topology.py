#!/usr/bin/env python3
"""hardware_topology -- the bipartite and the all-pairs map measured in the same device job.

Reads   results/dev_grid_multiseed/ibm_hardware/topology_hw_*_paired_*.json    both maps, 50 windows, one job
        results/dev_grid_multiseed/ibm_hardware/topology_hw_*_subset_*.json    replicate jobs on some of the windows
        results/dev_grid_multiseed/ibm_hardware/devgrid_hw_ibm_marrakesh_s7_n50*_*.json
                                                                               the two earlier runs of the bipartite block
        the inputs of gate_count.py (trained parameters, reduced inputs, feature table)
Writes  results/studies/hardware_topology_summary.json, hardware_topology_runs.csv

Result files of the first two kinds are written by scripts/ibm_topology_kernel.py: the zero-outcome
frequency of every compute-uncompute circuit, with the circuits of the two maps alternating inside
the job.

For each map: correlation and regression slope of the measured kernel against the exact kernel of
the same circuits, and the ROC-AUC of the 12-support-vector surrogate SVM scored with the measured
test block (DeLong paired test and sender-grouped bootstrap against the exact scores, the functions
of hardware_check.py; decision scores are rounded to 10 decimals as explained there, so that windows
with mathematically equal scores are tied on every machine). Between the maps, same job: difference of the correlations and ratio of the
slopes with a bootstrap over the test windows, and a DeLong test of the two hardware ROC-AUCs. The
bipartite block of the paired job is a third run of the 50-window execution check, so the three runs
are summarised together (per run, and for the decision scores averaged over the runs). The replicate
jobs are pooled and analysed with the same window bootstrap.

No QPU or account is needed. Run: python scripts/studies/hardware_topology.py
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_count as gc                                             # noqa: E402  circuits, windows, trained parameters
from hardware_check import delong_paired, grouped_paired_bootstrap, stable  # noqa: E402

HW = REPO / "results" / "dev_grid_multiseed" / "ibm_hardware"
OUT = REPO / "results" / "studies"
N_BOOT, SEED = 4000, 7


def block_of(d, design, n_te=50, n_tr=12):
    """Measured test-by-support matrix of one map in one job (NaN where not measured)."""
    M = np.full((n_te, n_tr), np.nan)
    for c in d["circuits"]:
        if c["design"] == design:
            M[c["test_pos"], c["support_pos"]] = c["p0"]
    return M


def agreement(K_hw, K_ex):
    from scipy.stats import pearsonr
    a, b = np.polyfit(K_ex.ravel(), K_hw.ravel(), 1)
    return {"n_entries": int(K_hw.size), "pearson_r": float(pearsonr(K_hw.ravel(), K_ex.ravel())[0]),
            "slope": float(a), "intercept": float(b),
            "measured_mean": float(K_hw.mean()), "exact_mean": float(K_ex.mean())}


def scored(K_hw, K_ex, svm, s_ex, y, g):
    """Kernel agreement plus the surrogate detector scored on the measured block, paired with the exact scores."""
    from sklearn.metrics import roc_auc_score
    s_hw = stable(svm.decision_function(K_hw))
    dl = delong_paired(y, s_hw, s_ex)
    gb = grouped_paired_bootstrap(y, s_hw, s_ex, g)
    return {**agreement(K_hw, K_ex), "roc_hw": float(roc_auc_score(y, s_hw)), "roc_exact": float(roc_auc_score(y, s_ex)),
            "delta": dl["delta"], "delong_p": dl["p"], "boot_ci": [gb["lo"], gb["hi"]], "boot_p": gb["p_two_sided"]}, s_hw


def window_bootstrap(pick, wins):
    """Bootstrap over test windows of (r_bipartite - r_all_pairs, slope_bipartite / slope_all_pairs).
    pick(design, windows) returns the measured and exact entries of the listed windows (with repeats)."""
    from scipy.stats import pearsonr
    rng = np.random.default_rng(SEED)
    dr, ds = [], []
    for _ in range(N_BOOT):
        w = rng.choice(wins, size=len(wins), replace=True)
        s = {}
        for arm in gc.COUPLES:
            hw, ex = pick(arm, w)
            s[arm] = (pearsonr(hw, ex)[0], np.polyfit(ex, hw, 1)[0])
        dr.append(s["bipartite"][0] - s["all_pairs"][0])
        ds.append(s["bipartite"][1] / s["all_pairs"][1])
    dr, ds = np.array(dr), np.array(ds)
    return {"r_difference_ci": [float(np.quantile(dr, .025)), float(np.quantile(dr, .975))],
            "r_difference_p": float(min(1.0, 2 * min((dr <= 0).mean(), (dr >= 0).mean()))),
            "slope_ratio_ci": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))]}


def main() -> None:
    t0 = time.time()
    import qiskit
    import scipy
    import sklearn
    from qkv2x.models.qsvm import QuantumKernelSVM

    run, tr, te, x_tr, x_te, params = gc.load_block()
    y_te, y_tr = np.array(run["detection"]["y_test"]), np.array(run["y_train"])
    g = pd.read_parquet(REPO / "runs" / "dev_grid" / "features.parquet", columns=["group"])["group"].to_numpy()[te]

    # exact kernels: the bipartite ones are stored with the earlier runs (checked against the circuits built here)
    K_ex = {"bipartite": np.array(run["K_te_sim"]),
            "all_pairs": gc.exact_kernel(x_te, x_tr, params["all_pairs"], gc.COUPLES["all_pairs"])}
    K_tr = {"bipartite": np.array(run["K_tr_sim"]),
            "all_pairs": gc.exact_kernel(x_tr, x_tr, params["all_pairs"], gc.COUPLES["all_pairs"])}
    check = float(np.abs(gc.exact_kernel(x_te, x_tr, params["bipartite"], gc.COUPLES["bipartite"]) - K_ex["bipartite"]).max())
    if check > 1e-3:
        raise SystemExit(f"check FAILED: the bipartite circuits do not reproduce the stored exact kernel ({check:.2e})")
    svm, s_ex = {}, {}
    for arm in gc.COUPLES:
        svm[arm] = QuantumKernelSVM(C_grid=[0.1, 1.0, 10.0, 100.0], cv_folds=3)
        svm[arm].fit(K_tr[arm], y_tr)
        s_ex[arm] = stable(svm[arm].decision_function(K_ex[arm]))

    jobs = []
    for f in sorted(glob.glob(str(HW / "topology_hw_*_paired_*.json"))):
        d = json.loads(Path(f).read_text())
        assert all(int(te[c["test_pos"]]) == c["test_idx"] and int(tr[c["support_pos"]]) == c["support_idx"] for c in d["circuits"])
        jobs.append({**d, "file": Path(f).name})
    if not jobs:
        raise SystemExit("no paired result file found")

    # ---------------------------------------------------------------- the bipartite block: all runs on the 50 windows
    runs = []
    for f in sorted(glob.glob(str(HW / "devgrid_hw_ibm_marrakesh_s7_n50*_*.json")), key=lambda p: int(Path(p).stem.split("_")[-1])):
        d = json.loads(Path(f).read_text())
        assert d["test_idx"] == run["test_idx"] and d["train_idx"] == run["train_idx"]
        runs.append((Path(f).name, np.array(d["K_hw"]), d.get("qpu_usage_s")))
    for j in jobs:
        runs.append((j["file"], block_of(j, "bipartite"), j.get("qpu_seconds")))
    per_run, S, table = [], [], []
    for name, K_hw, qpu in runs:
        assert not np.isnan(K_hw).any()
        st, s_hw = scored(K_hw, K_ex["bipartite"], svm["bipartite"], s_ex["bipartite"], y_te, g)
        per_run.append({"file": name, "qpu_seconds_of_job": qpu, **st})
        S.append(s_hw)
        table.append({"file": name, "design": "bipartite", **{k: v for k, v in st.items() if k != "boot_ci"},
                      "boot_lo": st["boot_ci"][0], "boot_hi": st["boot_ci"][1]})
    rs = np.array([r["pearson_r"] for r in per_run])
    rocs = np.array([r["roc_hw"] for r in per_run])
    s_avg = stable(np.mean(S, axis=0))
    dl = delong_paired(y_te, s_avg, s_ex["bipartite"])
    gb = grouped_paired_bootstrap(y_te, s_avg, s_ex["bipartite"], g)
    bip_runs = {"n_runs": len(per_run), "n_entries_total": int(sum(r["n_entries"] for r in per_run)), "runs": per_run,
                "r_mean": float(rs.mean()), "r_sd": float(rs.std(ddof=1)), "slopes": [r["slope"] for r in per_run],
                "roc_hw_mean": float(rocs.mean()), "roc_hw_sd": float(rocs.std(ddof=1)), "roc_exact": per_run[0]["roc_exact"],
                "per_run_delta": [r["delta"] for r in per_run], "per_run_delong_p": [r["delong_p"] for r in per_run],
                "run_averaged_score": {"roc_hw": dl["auc_a"], "roc_exact": dl["auc_b"], "delta": dl["delta"], "delong_p": dl["p"],
                                       "boot_ci": [gb["lo"], gb["hi"]], "boot_p": gb["p_two_sided"], "n_boot": gb["n_boot"]}}

    # ---------------------------------------------------------------- the two maps in the same job
    same_job = []
    for k, j in enumerate(jobs):
        M = {arm: block_of(j, arm) for arm in gc.COUPLES}
        assert not any(np.isnan(v).any() for v in M.values())
        st, s_hw = {}, {}
        for arm in gc.COUPLES:
            st[arm], s_hw[arm] = scored(M[arm], K_ex[arm], svm[arm], s_ex[arm], y_te, g)
        table.append({"file": j["file"], "design": "all_pairs", **{k2: v for k2, v in st["all_pairs"].items() if k2 != "boot_ci"},
                      "boot_lo": st["all_pairs"]["boot_ci"][0], "boot_hi": st["all_pairs"]["boot_ci"][1]})
        dl = delong_paired(y_te, s_hw["bipartite"], s_hw["all_pairs"])
        gb = grouped_paired_bootstrap(y_te, s_hw["bipartite"], s_hw["all_pairs"], g)
        boot = window_bootstrap(lambda arm, w: (M[arm][w].ravel(), K_ex[arm][w].ravel()), np.arange(len(te)))
        same_job.append({"file": j["file"], "backend": j.get("backend"), "qpu_seconds": j.get("qpu_seconds"),
                         "n_circuits": j.get("n_circuits"), "n_test_windows": int(len(te)),
                         "bipartite": st["bipartite"], "all_pairs": st["all_pairs"],
                         "r_difference": st["bipartite"]["pearson_r"] - st["all_pairs"]["pearson_r"],
                         "slope_ratio": st["bipartite"]["slope"] / st["all_pairs"]["slope"], **boot,
                         "roc_hw_difference": dl["delta"], "roc_delong_p": dl["p"],
                         "roc_boot_ci": [gb["lo"], gb["hi"]], "n_sender_groups": int(len(np.unique(g)))})

    # ---------------------------------------------------------------- replicate jobs on some of the windows, pooled
    replicate = None
    sub = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(HW / "topology_hw_*_subset_*.json")))]
    if sub:
        rows = [(c["design"], c["test_pos"], c["support_pos"], c["p0"]) for d in sub for c in d["circuits"]]
        wins = sorted({r[1] for r in rows})

        def pick(arm, w):
            w = [int(v) for v in w]
            hw = np.array([r[3] for r in rows if r[0] == arm and r[1] in w for _ in range(w.count(r[1]))])
            ex = np.array([K_ex[arm][r[1], r[2]] for r in rows if r[0] == arm and r[1] in w for _ in range(w.count(r[1]))])
            return hw, ex

        pooled = {arm: agreement(*pick(arm, wins)) for arm in gc.COUPLES}
        replicate = {"n_jobs": len(sub), "n_circuits": int(sum(d.get("n_circuits", len(d["circuits"])) for d in sub)),
                     "qpu_seconds": float(sum(float(d.get("qpu_seconds") or 0) for d in sub)),
                     "test_windows": [int(w) for w in wins], "n_test_windows": len(wins),
                     "bipartite": pooled["bipartite"], "all_pairs": pooled["all_pairs"],
                     "r_difference": pooled["bipartite"]["pearson_r"] - pooled["all_pairs"]["pearson_r"],
                     "slope_ratio": pooled["bipartite"]["slope"] / pooled["all_pairs"]["slope"],
                     **window_bootstrap(pick, wins)}

    out = {"what": "bipartite and all-pairs map measured in the same job; three runs of the bipartite 50-window block; replicate jobs",
           "protocol": {"backend": jobs[0].get("backend"), "initial_layout": gc.PINNED, "shots": jobs[0].get("shots"),
                        "optimization_level": 3, "seed_transpiler": gc.SEED, "error_mitigation": "none",
                        "circuit_order": "the circuits of the two maps alternate inside each job",
                        "surrogate": "12-support-vector SVM fitted on the exact training Gram of each map",
                        "tests": f"DeLong paired test; sender-grouped bootstrap (B=2000); bootstrap over test windows (B={N_BOOT}, seed {SEED})",
                        "scores": "decision scores rounded to 10 decimals, so mathematically tied windows are tied on every machine"},
           "check_bipartite_exact_kernel_max_abs_diff": check,
           "bipartite_block_all_runs": bip_runs, "same_job": same_job, "replicate_jobs": replicate,
           "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "qiskit": qiskit.__version__},
           "runtime_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hardware_topology_summary.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(table).to_csv(OUT / "hardware_topology_runs.csv", index=False)

    for r in per_run:
        print(f"bipartite {r['file'][-34:]:34s} r {r['pearson_r']:.3f} slope {r['slope']:.4f} ROC {r['roc_hw']:.3f} "
              f"(exact {r['roc_exact']:.3f}) delta {r['delta']:+.3f} DeLong p {r['delong_p']:.3f}")
    a = bip_runs["run_averaged_score"]
    print(f"bipartite, {bip_runs['n_runs']} runs: r {bip_runs['r_mean']:.3f} +- {bip_runs['r_sd']:.3f}; ROC {bip_runs['roc_hw_mean']:.3f} "
          f"+- {bip_runs['roc_hw_sd']:.3f} vs {bip_runs['roc_exact']:.3f}; run-averaged score ROC {a['roc_hw']:.3f}, delta {a['delta']:+.3f}, "
          f"DeLong p {a['delong_p']:.3f}, CI [{a['boot_ci'][0]:+.3f}, {a['boot_ci'][1]:+.3f}]")
    for s in same_job:
        print(f"same job {s['file']}: r {s['bipartite']['pearson_r']:.3f} vs {s['all_pairs']['pearson_r']:.3f} (difference "
              f"{s['r_difference']:+.3f}, CI [{s['r_difference_ci'][0]:.3f}, {s['r_difference_ci'][1]:.3f}], p {s['r_difference_p']:.4f}); "
              f"slope {s['bipartite']['slope']:.4f} vs {s['all_pairs']['slope']:.4f} (ratio {s['slope_ratio']:.2f}, CI "
              f"[{s['slope_ratio_ci'][0]:.2f}, {s['slope_ratio_ci'][1]:.2f}]); hardware ROC {s['bipartite']['roc_hw']:.3f} vs "
              f"{s['all_pairs']['roc_hw']:.3f} (DeLong p {s['roc_delong_p']:.3f})")
    if replicate:
        print(f"replicate: {replicate['n_jobs']} jobs, {replicate['n_test_windows']} windows; slope ratio {replicate['slope_ratio']:.2f}, CI "
              f"[{replicate['slope_ratio_ci'][0]:.2f}, {replicate['slope_ratio_ci'][1]:.2f}]; r difference {replicate['r_difference']:+.3f}, CI "
              f"[{replicate['r_difference_ci'][0]:+.3f}, {replicate['r_difference_ci'][1]:+.3f}], p {replicate['r_difference_p']:.3f}")


if __name__ == "__main__":
    main()
