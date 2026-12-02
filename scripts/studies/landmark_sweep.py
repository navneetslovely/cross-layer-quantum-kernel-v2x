#!/usr/bin/env python3
"""landmark_sweep -- detection accuracy against the number of landmark windows.

On hardware one kernel entry is one circuit. The dense SVM needs the kernel between a test window and
every support vector, that is, one circuit per support vector. A Nystrom approximation with l landmark
windows needs only the kernel between the test window and the l landmarks: l circuits per window.
This script measures how much accuracy l landmarks keep, with the same trained kernel, the same SVM,
the same C grid and the same cross-validation as the dense detector.

Reads   results/dev_grid_multiseed/checkpoints/gram_qsvm_crosslayer_s{7,17,27}.npz   K_tr, K_te of the trained
                                                                                      cross-layer kernel
        results/dev_grid_multiseed/checkpoints/res_qsvm_crosslayer_s{7,17,27}.json   test labels, published scores
        runs/dev_grid/features.parquet                                                labels and groups
        (the first two are written by scripts/dev_multiseed.py)
Writes  results/studies/landmark_sweep.csv            one row per split, landmark count and landmark draw
        results/studies/landmark_sweep_summary.json   means over splits and draws, dense reference, cost per window

Protocol: three sender-grouped splits (seeds 7, 17, 27), 3,023 to 3,0xx training windows and 6,000 test
windows each (the replication protocol of the paper). Landmarks are drawn uniformly at random from the
training windows, ten draws per landmark count. The approximated kernel is C W^+ C^T.

Run: python scripts/studies/landmark_sweep.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
CK = REPO / "results" / "dev_grid_multiseed" / "checkpoints"
OUT = REPO / "results" / "studies"
SEEDS = (7, 17, 27)
LANDMARKS = (8, 16, 32, 64, 128, 256, 512, 1024)
N_DRAWS = 10
SECONDS_PER_CIRCUIT = 0.30          # measured on ibm_marrakesh at 1,024 shots


def fit_score(K_tr, y_tr, g_tr, K_te, y_te, C_grid, cv_folds):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from qkv2x.models.qsvm import QuantumKernelSVM
    svm = QuantumKernelSVM(C_grid=C_grid, cv_folds=cv_folds)
    svm.fit(K_tr, y_tr, groups=g_tr)
    s = svm.decision_function(K_te)
    return {"roc_auc": float(roc_auc_score(y_te, s)), "pr_auc": float(average_precision_score(y_te, s)),
            "best_C": float(svm.best_C_), "n_support": int(len(svm.svc_.support_))}


def published_dense(K_tr, y_tr, K_te, y_te, res, C_grid):
    """The dense detector of the published run: its stored test scores, and the C that reproduces them."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.svm import SVC
    pub = np.array(res["scores"], float)
    out = {"roc_auc": float(roc_auc_score(y_te, pub)), "pr_auc": float(average_precision_score(y_te, pub)), "best_C": None, "n_support": None}
    for C in C_grid:
        svc = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(K_tr, y_tr)
        if np.abs(svc.decision_function(K_te) - pub).max() < 1e-6:
            out.update({"best_C": float(C), "n_support": int(len(svc.support_))})
            break
    return out


def one_draw(seed, ell, draw, K_tr, K_te, y_tr, g_tr, y_te, C_grid, cv_folds):
    from qkv2x.quantum.kernels import nystrom_features
    rng = np.random.default_rng(100000 * seed + 100 * ell + draw)
    lm = np.sort(rng.choice(len(y_tr), ell, replace=False))
    W = K_tr[np.ix_(lm, lm)]
    phi_tr, phi_te = nystrom_features(K_tr[:, lm], W), nystrom_features(K_te[:, lm], W)
    r = fit_score(phi_tr @ phi_tr.T, y_tr, g_tr, phi_te @ phi_tr.T, y_te, C_grid, cv_folds)
    return {"seed": seed, "landmarks": ell, "draw": draw, **r}


def main() -> None:
    t0 = time.time()
    import sklearn
    from joblib import Parallel, delayed
    from qkv2x.config import load_yaml
    from qkv2x.experiments.common import _cap_train_groupwise, group_split

    fcfg, qcfg = load_yaml(str(REPO / "configs/features.yaml")), load_yaml(str(REPO / "configs/quantum.yaml"))
    C_grid, cv_folds = qcfg["svm"]["C_grid"], qcfg["svm"]["cv_folds"]
    df = pd.read_parquet(REPO / "runs" / "dev_grid" / "features.parquet", columns=["y", "group"])
    y, groups = df["y"].to_numpy(), df["group"].to_numpy()

    rows, dense = [], []
    for seed in SEEDS:
        tr, _va, te = group_split(groups, y, fcfg["splits"]["test_frac"], fcfg["splits"]["val_frac"], seed)
        tr = _cap_train_groupwise(tr, groups, qcfg.get("max_train", 3000), seed)
        te = _cap_train_groupwise(te, groups, 6000, seed + 1)
        z = np.load(CK / f"gram_qsvm_crosslayer_s{seed}.npz")
        K_tr, K_te = z["K_tr"], z["K_te"]
        res = json.loads((CK / f"res_qsvm_crosslayer_s{seed}.json").read_text())
        assert K_tr.shape == (len(tr), len(tr)) and K_te.shape == (len(te), len(tr)), (K_tr.shape, K_te.shape, len(tr), len(te))
        assert np.array_equal(np.array(res["y"]).astype(int), y[te].astype(int)), "test windows differ from the published run"
        y_tr, g_tr, y_te = y[tr].astype(int), groups[tr], y[te].astype(int)
        d = published_dense(K_tr, y_tr, K_te, y_te, res, C_grid)
        assert d["n_support"] is not None, f"seed {seed}: no C of the grid reproduces the published dense scores"
        assert abs(d["roc_auc"] - float(res["row"]["roc_auc"])) < 1e-9
        refit = fit_score(K_tr, y_tr, g_tr, K_te, y_te, C_grid, cv_folds)      # model selection repeated here
        d.update({"seed": seed, "n_train": int(len(tr)), "n_test": int(len(te)),
                  "refit_here_roc_auc": refit["roc_auc"], "refit_here_C": refit["best_C"]})
        dense.append(d)
        print(f"seed {seed}: dense ROC-AUC {d['roc_auc']:.4f}, PR-AUC {d['pr_auc']:.4f}, {d['n_support']} support vectors, C {d['best_C']} "
              f"(cross-validation repeated here selects C {refit['best_C']}: {refit['roc_auc']:.4f})", flush=True)
        jobs = [(seed, ell, k) for ell in LANDMARKS if ell <= len(tr) for k in range(N_DRAWS)]
        rows += Parallel(n_jobs=16)(delayed(one_draw)(s, ell, k, K_tr, K_te, y_tr, g_tr, y_te, C_grid, cv_folds) for s, ell, k in jobs)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "landmark_sweep.csv", index=False)
    dref = pd.DataFrame(dense)
    roc_d, pr_d, sv_d = float(dref.roc_auc.mean()), float(dref.pr_auc.mean()), float(dref.n_support.mean())
    per_seed = df.groupby(["landmarks", "seed"])[["roc_auc", "pr_auc"]].mean().reset_index()
    table = []
    for ell, g in per_seed.groupby("landmarks"):
        draws = df[df.landmarks == ell]
        table.append({"landmarks": int(ell), "circuits_per_window": int(ell),
                      "qpu_seconds_per_window": round(SECONDS_PER_CIRCUIT * ell, 1),
                      "roc_auc_mean": float(g.roc_auc.mean()), "roc_auc_sd_over_splits": float(g.roc_auc.std(ddof=1)),
                      "roc_auc_sd_over_draws": float(draws.groupby("seed").roc_auc.std(ddof=1).mean()),
                      "pr_auc_mean": float(g.pr_auc.mean()), "pr_auc_sd_over_splits": float(g.pr_auc.std(ddof=1)),
                      "roc_auc_minus_dense": float(g.roc_auc.mean() - roc_d),
                      "roc_auc_fraction_of_dense": float(g.roc_auc.mean() / roc_d)})
    within = [t["landmarks"] for t in table if t["roc_auc_minus_dense"] >= -0.01]
    summ = {"what": "accuracy of the trained cross-layer kernel with a Nystrom approximation on l landmark windows; l circuits per window on hardware",
            "protocol": {"splits": list(SEEDS), "n_test": 6000, "landmark_draws_per_count": N_DRAWS, "landmark_choice": "uniform at random from the training windows",
                         "svm": "same class, C grid and group-aware cross-validation as the dense detector", "seconds_per_circuit": SECONDS_PER_CIRCUIT,
                         "dense_reference": "the published dense detector of each split (stored test scores; C identified by reproducing them)"},
            "dense_reference": {"per_split": dense, "roc_auc_mean": roc_d, "roc_auc_sd": float(dref.roc_auc.std(ddof=1)), "pr_auc_mean": pr_d,
                                "support_vectors_mean": sv_d, "circuits_per_window": sv_d,
                                "qpu_seconds_per_window": round(SECONDS_PER_CIRCUIT * sv_d, 1)},
            "by_landmarks": table,
            "smallest_landmark_count_within_0.01_roc_auc_of_dense": (min(within) if within else None),
            "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__}, "runtime_s": round(time.time() - t0, 1)}
    (OUT / "landmark_sweep_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"dense: ROC-AUC {roc_d:.4f}, PR-AUC {pr_d:.4f}, {sv_d:.0f} support vectors = circuits per window")
    for t in table:
        print(f"l = {t['landmarks']:5d}: ROC-AUC {t['roc_auc_mean']:.4f} +- {t['roc_auc_sd_over_splits']:.4f} (dense {t['roc_auc_minus_dense']:+.4f}), "
              f"PR-AUC {t['pr_auc_mean']:.4f}; {t['qpu_seconds_per_window']:.0f} QPU s per window")


if __name__ == "__main__":
    main()
