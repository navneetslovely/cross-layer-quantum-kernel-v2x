"""Adaptive-mimicry control: a classical kernel on identical inputs, and common false-positive rates.

The mimicry study (scripts/mimicry_evasion.py) compares the cross-layer QSVM with random forest
and XGBoost at each model's default threshold. Default thresholds give different false-positive
rates, and no classical kernel is included. This script adds a tuned RBF-SVM on the same reduced
inputs (built by `build_baseline` with the grid of configs/baselines.yaml) and compares all four
models at common false-positive rates calibrated on validation data: the threshold of a model is
the quantile of its validation benign scores at 1 - alpha, alpha in {1 %, 2 %, 5 %}.

Protocol: same data, split, reducer, seed and candidate generator as mimicry_evasion.py; white-box
best-of-M per model, M in {8, 16, 32, 64, 128}, both envelopes. The candidates are regenerated from
the same seeded stream, and the recalls saved by mimicry_evasion.py are re-derived first: the script
stops if they do not match.

Reads   results/veremi_nextgen/checkpoints/ (the VeReMi NextGen experiment) and results/evasion/,
        written by
            python scripts/mimicry_evasion.py                               # M = 32
            python scripts/mimicry_evasion.py --k-cand 8 --out-suffix _k8   # likewise 16, 64, 128
Writes  results/studies/mimicry_control.csv            recall before/after at default thresholds
        results/studies/mimicry_common_fpr.csv         recall after at validation-calibrated rates
        results/studies/mimicry_control_summary.json   operating points, intervals, reproduction check

Run: python scripts/studies/mimicry_kernel_control.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "studies"))

import mimicry_evasion as T                                          # noqa: E402
from mimicry_ci import _boot                                         # noqa: E402
from qkv2x.config import load_yaml                                   # noqa: E402
from qkv2x.experiments.common import make_feature_map                # noqa: E402
from qkv2x.features.reduce import BlockReducer                       # noqa: E402
from qkv2x.models.baselines import baseline_scores, build_baseline   # noqa: E402
from qkv2x.models.qsvm import QuantumKernelSVM                       # noqa: E402
from qkv2x.quantum.kernels import fidelity_gram                      # noqa: E402

OUT = REPO / "results" / "studies"
MS = [8, 16, 32, 64, 128]
TOL = 5e-3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, aoi, atk_name, names, blocks, tr, te = T._load()
    z = np.load(T.NCK / "assembled.npz", allow_pickle=True)
    groups, split = np.asarray(z["groups"]), z["split"].astype(str)
    cfgs = {"features": load_yaml(str(REPO / "configs/features_veremi_nextgen.yaml")),
            "quantum": load_yaml(str(REPO / "configs/quantum.yaml")),
            "baselines": load_yaml(str(REPO / "configs/baselines.yaml"))}
    reducer = BlockReducer(cfgs["features"]["reduction"]).fit(X[tr], blocks)
    Xr = reducer.transform(X)
    va = np.where(split == "Validation")[0]
    atk_te, ben_te, ben_tr, ben_va = te[y[te] == 1], te[y[te] == 0], tr[y[tr] == 0], va[y[va] == 0]
    atk = atk_name[atk_te]

    # ---- score functions and default thresholds (as in mimicry_evasion.py) -----------------
    st = torch.load(T.NCK / "qtrain_binary_full_qsvm_crosslayer.pt", weights_only=False)
    qparams = dict(st["best_params"])
    fm = make_feature_map("qsvm_crosslayer", cfgs["quantum"], cfgs["features"]["reduction"],
                          cfgs["features"])
    Kz = np.load(T.NCK / "gram_binary_full_qsvm_crosslayer.npz")
    qsvm = QuantumKernelSVM(C_grid=cfgs["quantum"]["svm"]["C_grid"],
                            cv_folds=cfgs["quantum"]["svm"]["cv_folds"])
    qsvm.fit(Kz["K_tr"], y[tr], groups=None)
    s_tr = fm.statevectors(Xr[tr], aoi[tr], qparams)

    def q_score(Xraw, aoi_rows, chunk=4096):
        out = []
        for i in range(0, len(Xraw), chunk):
            s = fm.statevectors(reducer.transform(Xraw[i:i + chunk]), aoi_rows[i:i + chunk], qparams)
            out.append(qsvm.decision_function(fidelity_gram(s, s_tr)))
        return np.concatenate(out)

    handles = {"qsvm_crosslayer": (q_score, 0.0)}
    for m in ("random_forest", "xgboost"):
        est = joblib.load(T.CK / f"model_{m}.joblib")
        handles[m] = (lambda Xraw, _a, e=est: baseline_scores(e, reducer.transform(Xraw)), 0.5)
    rbf = build_baseline("rbf_svm", cfgs["baselines"], seed=T.SEED)
    rbf.fit(Xr[tr], y[tr])
    handles["rbf_svm"] = (lambda Xraw, _a: baseline_scores(rbf, reducer.transform(Xraw)), 0.0)

    s_ben = {m: fn(X[ben_te], aoi[ben_te]) for m, (fn, _) in handles.items()}
    s_bef = {m: fn(X[atk_te], aoi[atk_te]) for m, (fn, _) in handles.items()}
    s_val = {m: fn(X[ben_va], aoi[ben_va]) for m, (fn, _) in handles.items()}
    op = {m: {"threshold": thr, "test_fpr": float((s_ben[m] > thr).mean()),
              "recall_before_all": float((s_bef[m] > thr).mean())}
          for m, (_, thr) in handles.items()}

    # ---- mimicry: regenerate the seeded candidates for every M --------------------------------
    rows, s_aft32 = [], {}
    for k in MS:
        rng = np.random.default_rng(T.SEED)
        for env, feats in T.ENVELOPES.items():           # same order as mimicry_evasion: one stream
            cols = [names.index(f) for f in feats]
            cand = T._candidates(X, cols, atk_te, ben_tr, rng, k)
            n, K, F = cand.shape
            aoi_rep = np.repeat(aoi[atk_te], K)
            for m in (list(handles) if k == 32 else ["random_forest", "xgboost", "rbf_svm"]):
                fn, thr = handles[m]
                s_after = fn(cand.reshape(n * K, F), aoi_rep).reshape(n, K).min(axis=1)
                if k == 32:
                    s_aft32[(env, m)] = s_after
                for a in sorted(set(atk)) + ["ALL"]:
                    msk = np.ones(n, bool) if a == "ALL" else atk == a
                    rows.append({"envelope": env, "model": m, "k_cand": k, "attack": a,
                                 "n": int(msk.sum()),
                                 "recall_before": float((s_bef[m][msk] > thr).mean()),
                                 "recall_after": float((s_after[msk] > thr).mean())})
    res = pd.DataFrame(rows)

    # ---- reproduction check: the saved recalls must be re-derived ------------------------------
    checks = []
    for k in MS:
        pub = pd.read_csv(T.OUT / ("evasion_results.csv" if k == 32 else f"evasion_results_k{k}.csv"))
        for _, p in pub.iterrows():
            if p.model == "qsvm_crosslayer" and k != 32:
                continue
            r = res[(res.envelope == p.envelope) & (res.model == p.model) & (res.k_cand == k)
                    & (res.attack == p.attack)]
            checks.append(abs(float(r.recall_after.iloc[0]) - float(p.recall_after)))
    max_dev = float(max(checks))
    if max_dev > TOL:
        raise SystemExit(f"reproduction check FAILED: max |recall_after - saved| = {max_dev:.4f}")
    res.to_csv(OUT / "mimicry_control.csv", index=False)

    # ---- M = 32, strong envelope: default thresholds and validation-calibrated common rates ----
    g, dos, every = groups[atk_te], atk == "dosAttack", np.ones(len(atk), bool)
    summ, vrows = {}, []
    for m, (_, thr) in handles.items():
        sb, sa = s_bef[m], s_aft32[("strong", m)]
        ent = {}
        for tag, msk in (("dos", dos), ("all", every)):
            fb, fa = (sb[msk] > thr).astype(float), (sa[msk] > thr).astype(float)
            cb, ca, cd = _boot(fb, fa, g[msk])
            ent[tag] = {"n": int(msk.sum()), "recall_before": float(fb.mean()),
                        "recall_after": float(fa.mean()), "after_ci": ca,
                        "drop": float(fb.mean() - fa.mean()), "drop_ci": cd}
        summ[m] = {"operating_point": op[m], "k32_strong": ent}
        for alpha in (0.01, 0.02, 0.05):
            t = float(np.quantile(s_val[m], 1 - alpha))
            for tag, msk in (("dos", dos), ("all", every)):
                fb, fa = (sb[msk] > t).astype(float), (sa[msk] > t).astype(float)
                cb, ca, cd = _boot(fb, fa, g[msk])
                vrows.append({"model": m, "val_fpr": alpha, "subset": tag, "threshold": t,
                              "test_fpr": float((s_ben[m] > t).mean()),
                              "recall_before": float(fb.mean()), "recall_after": float(fa.mean()),
                              "after_lo": ca[0], "after_hi": ca[1]})
    vf = pd.DataFrame(vrows)
    vf.to_csv(OUT / "mimicry_common_fpr.csv", index=False)

    sweep = {}
    for k in MS:
        pub = pd.read_csv(T.OUT / ("evasion_results.csv" if k == 32 else f"evasion_results_k{k}.csv"))
        for a in ("ALL", "dosAttack"):
            sweep[f"{a}_k{k}"] = float(pub[(pub.envelope == "strong") & (pub.model == "qsvm_crosslayer")
                                           & (pub.attack == a)].recall_after.iloc[0])
    (OUT / "mimicry_control_summary.json").write_text(json.dumps({
        "protocol": "mimicry_evasion white-box best-of-M, seed 7, VeReMi NextGen official split",
        "n_attack_windows": int(len(atk_te)), "n_benign_test": int(len(ben_te)),
        "n_dos": int(dos.sum()), "n_validation_benign": int(len(ben_va)),
        "reproduction_check": {"max_abs_deviation_from_saved": max_dev, "tolerance": TOL,
                               "n_compared": len(checks)},
        "rbf_svm_best_params": dict(rbf.best_params_),
        "models": summ,
        "validation_calibrated": vrows,
        "qsvm_saved_sweep_strong": sweep,
    }, indent=1, default=float))

    print(f"reproduction check: max deviation {max_dev:.4f} over {len(checks)} saved recalls (OK)")
    print(pd.DataFrame(op).T.round(3).to_string())
    print(vf[vf.subset == "dos"].pivot_table(index="val_fpr", columns="model",
                                             values="recall_after").round(3).to_string())


if __name__ == "__main__":
    main()
