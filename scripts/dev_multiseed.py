#!/usr/bin/env python3
"""Multi-seed replication + Holm-corrected significance for the MAIN-TASK
(dev_grid) binary detection at matched N.

The NextGen external evaluation already has 3-seed mean±std + corrected paired
tests; this brings the main co-simulation task to the same statistical standard:
seeds {7,17,27} vary the group split, the train cap, the KTA
training, and the model seeds. Models: the two quantum kernels + the strongest
classical baselines incl. XGBoost. Matched N: train capped group-wise to
quantum.yaml::max_train for ALL models (the established RQ1 protocol).

Checkpointed under results/dev_grid_multiseed/checkpoints (QKV2X_BUDGET_S aware;
KTA training resumes epoch-exact). Outputs: binary CSV (per seed), multiseed
mean±std CSV, Holm-corrected significance CSV (seed 7).

Group key. By default the split is grouped by claimed sender identity
(configs/features.yaml, splits.group_by: sender), as in the main tables. A Sybil
attacker transmits several identities, so one vehicle can then have windows on
more than one side of the split. `--group-key vehicle` repeats the same protocol
with the group key replaced by the physical vehicle (simulation run and SUMO
vehicle id, read from the tx.csv logs) in the split, the train and test caps, the
quantum SVM's cross-validation folds and the bootstraps, so that no vehicle is on
two sides of a split. The classical grid searches use stratified folds in both
modes (models/baselines.py). That run is checkpointed under
results/dev_grid_vehicle_split/ and writes results/studies/vehicle_split_*.csv
and vehicle_split_audit.json; paired tests are then run on every seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qkv2x.config import load_yaml                                  # noqa: E402
from qkv2x.experiments.common import (ExperimentData, _cap_train_groupwise,
                                      fit_reducer, group_split,
                                      make_feature_map)             # noqa: E402
from qkv2x.experiments.veremi_nextgen_exp import (BudgetExceeded,
                                                  _check_budget,
                                                  _qtrain_checkpointed,
                                                  _savez_atomic)    # noqa: E402
from qkv2x.features.crosslayer import FEATURE_SPEC                  # noqa: E402
from qkv2x.models.baselines import baseline_scores, build_baseline  # noqa: E402
from qkv2x.models.metrics import (detection_report, grouped_bootstrap_ci,
                                  holm_bonferroni,
                                  paired_bootstrap_auc_diff)        # noqa: E402
from qkv2x.models.qsvm import QuantumKernelSVM                      # noqa: E402
from qkv2x.quantum.kernels import fidelity_gram                     # noqa: E402

OUT = REPO / "results" / "dev_grid_multiseed"
CK = OUT / "checkpoints"
STUDIES = REPO / "results" / "studies"
SEEDS = [7, 17, 27]
MODELS = ["qsvm_crosslayer", "qsvm_zz", "rbf_svm", "random_forest", "xgboost"]
N_BOOT = 200


def _load():
    df = pd.read_parquet(REPO / "runs" / "dev_grid" / "features.parquet")
    names = [s[0] for s in FEATURE_SPEC]
    blocks = [s[3] for s in FEATURE_SPEC]
    return ExperimentData(
        X=df[names].to_numpy(), y=df["y"].to_numpy(),
        attack_name=df["attack_name"].to_numpy(object),
        groups=df["group"].to_numpy(), aoi=df["aoi"].to_numpy(),
        t_end=df["t_end"].to_numpy(), feature_names=names, blocks=blocks,
        points=pd.DataFrame(index=range(len(df))))


def _vehicle_groups():
    """Physical-vehicle key of every window: (simulation run, claimed identity) -> SUMO
    vehicle id in that run's tx.csv; key = run_index * 1_000_000 + sumo_id, with runs in
    the order of the sorted tx.csv paths (the order in which the per-run claimed-identity
    groups were offset when the feature table was assembled)."""
    root = REPO / "runs" / "dev_grid"
    df = pd.read_parquet(root / "features.parquet")
    run_dirs = [p.parent for p in sorted(root.rglob("tx.csv"))]
    keys = [(float(d.parent.name.split("density_scale")[1].split("_")[0].replace("p", ".")),
             d.name) for d in run_dirs]
    run_key = pd.Series(list(zip(df.point_density_scale.astype(float), df.point_run)))
    assert set(run_key) == set(keys), "run folders do not match features.parquet"
    veh, offset = np.full(len(df), -1, dtype=np.int64), 0
    for i, (k, d) in enumerate(zip(keys, run_dirs)):
        m = (run_key == k).to_numpy()
        claimed = df.loc[m, "group"] - offset          # undo the per-run group offset
        offset = int(df.loc[m, "group"].max()) + 1
        tx = pd.read_csv(d / "tx.csv", usecols=["sumo_id", "claimed_id"])
        assert tx.groupby("claimed_id").sumo_id.nunique().max() == 1
        sumo = claimed.map(tx.drop_duplicates("claimed_id").set_index("claimed_id").sumo_id)
        assert sumo.notna().all(), f"{d}: windows whose claimed identity is not in tx.csv"
        veh[m] = i * 1_000_000 + sumo.astype(np.int64).to_numpy()
    return veh


def _audit(veh, y, tr, va, te):
    """Split sizes and how many physical vehicles have windows on more than one side."""
    sides = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        for v in np.unique(veh[idx]):
            sides.setdefault(int(v), set()).add(name)
    return {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "pos_test": int(y[te].sum()),
            "physical_vehicles_on_more_than_one_side": int(sum(len(s) > 1 for s in sides.values())),
            "test_windows_sharing_a_vehicle_with_train": int(np.isin(veh[te], np.unique(veh[tr])).sum())}


def _eval(model, data, Xr, idx, cfgs, seed):
    rpath = CK / f"res_{model}_s{seed}.json"
    if rpath.exists():
        return json.loads(rpath.read_text())
    _check_budget()
    tr, va, te = idx["tr"], idx["va"], idx["te"]
    qc = cfgs["quantum"]
    if model in ("qsvm_crosslayer", "qsvm_zz"):
        fm = make_feature_map(model, qc, cfgs["features"]["reduction"],
                              cfgs["features"])
        if model == "qsvm_zz":
            params = fm.fixed_params()
        else:
            params, _ = _qtrain_checkpointed(
                fm, Xr[tr], data.y[tr], data.aoi[tr], qc["train"],
                CK / f"qtrain_{model}_s{seed}.pt", multiclass=False)
        gpath = CK / f"gram_{model}_s{seed}.npz"
        if gpath.exists():
            z = np.load(gpath)
            K_tr, K_te = z["K_tr"], z["K_te"]
        else:
            _check_budget()
            s_tr = fm.statevectors(Xr[tr], data.aoi[tr], params)
            K_tr = fidelity_gram(s_tr)
            K_te = fidelity_gram(fm.statevectors(Xr[te], data.aoi[te], params),
                                 s_tr)
            _savez_atomic(gpath, K_tr=K_tr, K_te=K_te)
        svm = QuantumKernelSVM(C_grid=qc["svm"]["C_grid"],
                               cv_folds=qc["svm"]["cv_folds"])
        svm.fit(K_tr, data.y[tr], groups=data.groups[tr])
        scores, preds = svm.decision_function(K_te), svm.predict(K_te)
    else:
        est = build_baseline(model, cfgs["baselines"], seed=seed)
        est.fit(Xr[tr], data.y[tr])
        scores, preds = baseline_scores(est, Xr[te]), est.predict(Xr[te])

    rep = detection_report(data.y[te], scores, preds)
    ci = grouped_bootstrap_ci(data.y[te], scores, data.groups[te],
                              n_boot=N_BOOT, seed=seed)
    out = {"row": {"model": model, "seed": seed,
                   **{k: rep.get(k) for k in
                      ["pr_auc", "roc_auc", "f1", "mcc"]},
                   "pr_auc_lo": ci["pr_auc"]["lo"],
                   "pr_auc_hi": ci["pr_auc"]["hi"],
                   "n_train": int(len(tr)), "n_test": rep["n"],
                   "n_pos": rep["n_pos"]},
           "scores": np.asarray(scores, float).tolist(),
           "y": data.y[idx["te"]].tolist(),
           "groups": data.groups[idx["te"]].tolist()}
    rpath.write_text(json.dumps(out, default=float))
    return out


def main():
    ap = argparse.ArgumentParser(description="Three-split replication on dev_grid.")
    ap.add_argument("--group-key", choices=["sender", "vehicle"], default="sender",
                    help="unit of the group split: claimed sender identity (default, the main "
                         "tables) or physical vehicle (no vehicle on two sides of a split)")
    vehicle = ap.parse_args().group_key == "vehicle"
    global OUT, CK
    if vehicle:
        OUT = REPO / "results" / "dev_grid_vehicle_split"
        CK = OUT / "checkpoints"
    CK.mkdir(parents=True, exist_ok=True)
    data = _load()
    audit = {}
    if vehicle:
        sender, veh = data.groups, _vehicle_groups()
        data = replace(data, groups=veh)
    cfgs = {"features": load_yaml(str(REPO / "configs/features.yaml")),
            "quantum": load_yaml(str(REPO / "configs/quantum.yaml")),
            "baselines": load_yaml(str(REPO / "configs/baselines.yaml"))}
    rows = []
    try:
        for seed in SEEDS:
            s = cfgs["features"]["splits"]
            tr, va, te = group_split(data.groups, data.y, s["test_frac"],
                                     s["val_frac"], seed)
            if vehicle:
                audit[f"vehicle_s{seed}"] = _audit(veh, data.y, tr, va, te)
                audit[f"sender_s{seed}"] = _audit(veh, data.y, *group_split(
                    sender, data.y, s["test_frac"], s["val_frac"], seed))
            tr = _cap_train_groupwise(tr, data.groups,
                                      cfgs["quantum"].get("max_train", 3000),
                                      seed)
            # cap the ~27k-window test split group-wise to keep the quantum
            # test Gram tractable; the SAME capped test set serves every model
            # (matched comparison; n_test recorded in the CSV)
            te = _cap_train_groupwise(te, data.groups, 6000, seed + 1)
            rpath = CK / f"reduced_s{seed}.npz"
            if not rpath.exists():
                _check_budget()
                red = fit_reducer(cfgs["features"]["reduction"], data.X,
                                  data.blocks, tr)
                _savez_atomic(rpath, Xr=red.transform(data.X))
            Xr = np.load(rpath)["Xr"]
            idx = {"tr": tr, "va": va, "te": te}
            for model in MODELS:
                rows.append(_eval(model, data, Xr, idx, cfgs, seed))
    except BudgetExceeded as exc:
        print(json.dumps({"status": "in_progress", "reason": str(exc),
                          "n_checkpoints": len(list(CK.iterdir()))}))
        return

    res = pd.DataFrame([r["row"] for r in rows])
    agg = []
    for model, g in res.groupby("model"):
        agg.append({"model": model, "n_seeds": g.seed.nunique(),
                    **{f"{m}_mean": g[m].mean() for m in
                       ["pr_auc", "roc_auc", "f1", "mcc"]},
                    **{f"{m}_std": g[m].std(ddof=1) for m in
                       ["pr_auc", "roc_auc", "f1", "mcc"]}})
    if vehicle:
        STUDIES.mkdir(parents=True, exist_ok=True)
        res.to_csv(STUDIES / "vehicle_split_per_seed.csv", index=False)
        pd.DataFrame(agg).to_csv(STUDIES / "vehicle_split_summary.csv", index=False)
        (STUDIES / "vehicle_split_audit.json").write_text(json.dumps(audit, indent=1))
    else:
        res.to_csv(OUT / "binary_results.csv", index=False)
        pd.DataFrame(agg).to_csv(OUT / "multiseed.csv", index=False)

    # Holm-corrected paired significance, qsvm_crosslayer vs classical: seed 7 for the
    # sender-grouped split (the main tables), every seed for the vehicle-grouped split
    sig = []
    for seed in (SEEDS if vehicle else [7]):
        by = {r["row"]["model"]: r for r in rows if r["row"]["seed"] == seed}
        base, part, raw = by["qsvm_crosslayer"], [], {"pr_auc": {}, "roc_auc": {}}
        for m in ["rbf_svm", "random_forest", "xgboost"]:
            for metric in ("pr_auc", "roc_auc"):
                cpath = CK / (f"sig_{m}_{metric}_s{seed}.json" if vehicle
                              else f"sig_{m}_{metric}.json")
                if cpath.exists():
                    t = json.loads(cpath.read_text())
                else:
                    _check_budget()
                    t = paired_bootstrap_auc_diff(
                        np.array(base["y"]), np.array(base["scores"]),
                        np.array(by[m]["scores"]), np.array(base["groups"]),
                        n_boot=N_BOOT, seed=seed, metric=metric)
                    cpath.write_text(json.dumps(t, default=float))
                raw[metric][m] = t["p_two_sided"]
                part.append({**({"seed": seed} if vehicle else {}),
                             "comparison": f"qsvm_crosslayer_vs_{m}",
                             "metric": metric, "delta": t["delta"],
                             "delta_lo": t["lo"], "delta_hi": t["hi"],
                             "p_raw": t["p_two_sided"]})
        for metric in ("pr_auc", "roc_auc"):
            adj = holm_bonferroni(raw[metric])
            for r in part:
                if r["metric"] == metric:
                    r["p_holm"] = adj[r["comparison"].replace(
                        "qsvm_crosslayer_vs_", "")]
        sig += part
    pd.DataFrame(sig).to_csv((STUDIES / "vehicle_split_significance.csv") if vehicle
                             else (OUT / "significance.csv"), index=False)
    print(pd.DataFrame(agg).round(3).to_string(index=False))
    print(pd.DataFrame(sig).round(4).to_string(index=False))
    print("status: done")


if __name__ == "__main__":
    main()
