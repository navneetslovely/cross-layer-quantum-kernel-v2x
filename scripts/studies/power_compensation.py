#!/usr/bin/env python3
"""power_compensation -- an attacker that adjusts its transmit power to hide a false position.

The cross-layer residual compares the claimed distance with the distance implied by the received signal
strength. An attacker that knows its own true position and the position of one target receiver can change
its transmit power so that the two agree at that receiver. One power offset is common to all receivers, so
it cannot make them agree at every receiver. This script measures both effects on the recorded receptions of
the dev_grid co-simulation runs.

Emulation, per transmitted attack message
  * target receiver of an attacker identity: the receiver with the most receptions of that identity;
  * power offset dP = 10 * eta * log10(d_true / d_claim) at the target, limited to +-LIMIT dB
    (the attacker knows the path-loss exponent but not the shadowing);
  * the offset is added to the received power of that message at every receiver; receptions that fall below
    the receiver sensitivity are lost. Receptions that a higher power would newly create are not emulated.

Measured
  * the residual |d_claim - d_rssi| (metres) before and after, at the target and at the other receivers;
  * ROC-AUC of the window mean of that residual (the feature e_xl_mean: blocks of 10 consecutive receptions of
    one sender at one receiver) for attack against benign blocks;
  * a multi-receiver statistic that a common power offset cannot change: for one message received by at least
    two receivers, the spread across receivers of log10(d_claim / d_rssi), averaged per sender and second.

Reads   runs/dev_grid/<point>/seed<k>/{rx.csv, truth.csv, meta.json}   (written by `python -m qkv2x.cli cosim`)
Writes  results/studies/power_compensation_summary.json, power_compensation_by_attack.csv

Run: python scripts/studies/power_compensation.py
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
RUNS = REPO / "runs" / "dev_grid"
OUT = REPO / "results" / "studies"
LIMITS = {"limit_6dB": 6.0, "unlimited": np.inf}
POSITION_ATTACKS = ("const_pos", "const_offset", "random_pos", "random_offset", "eventual_stop", "drift", "replay", "sybil")
BLOCK, MIN_BLOCK = 10, 5
USE = ["bsm_id", "rx_node", "rx_x", "rx_y", "rssi_dbm", "claimed_id", "claimed_x", "claimed_y", "t_gen", "tx_node", "attack_type", "is_attack"]


def blocks(df, value, extra=()):
    """Mean of `value` over blocks of 10 consecutive receptions of one sender identity at one receiver."""
    df = df.sort_values(["rx_node", "claimed_id", "t_gen"])
    k = df.groupby(["rx_node", "claimed_id"], sort=False).cumcount() // BLOCK
    g = df.assign(_blk=k.to_numpy()).groupby(["rx_node", "claimed_id", "_blk"], sort=False)
    out = g[value].agg(["mean", "size"]).rename(columns={"mean": value, "size": "n"})
    for c in extra:
        out[c] = g[c].first()
    return out.reset_index()


def auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def one_run(d):
    """All per-reception and per-block quantities of one simulation run."""
    from qkv2x.cosim.schema import ATTACK_CODE_TO_NAME
    meta = json.loads((d / "meta.json").read_text())
    ptx, eta, pl0, d0 = meta["tx_power_dbm"], meta["pl_exponent"], meta["ref_loss_db"], meta["ref_distance"]
    sens, step = meta["rx_sensitivity_dbm"], meta["step_len"]
    rx = pd.read_csv(d / "rx.csv", usecols=USE)
    truth = pd.read_csv(d / "truth.csv", usecols=["t", "node", "true_x", "true_y"])
    truth["step"] = np.rint(truth["t"] / step).astype(np.int64)
    rx["step"] = np.rint(rx["t_gen"] / step).astype(np.int64)
    rx = rx.merge(truth.rename(columns={"node": "tx_node"})[["tx_node", "step", "true_x", "true_y"]], on=["tx_node", "step"], how="left")
    rx["d_claim"] = np.hypot(rx.claimed_x - rx.rx_x, rx.claimed_y - rx.rx_y).clip(lower=1.0)
    rx["d_true"] = np.hypot(rx.true_x - rx.rx_x, rx.true_y - rx.rx_y).clip(lower=1.0)
    rx["d_rssi"] = d0 * np.power(10.0, (ptx - pl0 - rx.rssi_dbm) / (10.0 * eta))
    rx["e"] = (rx.d_claim - rx.d_rssi).abs()
    rx["u"] = np.log10(rx.d_claim / rx.d_rssi)
    rx["attack"] = rx.attack_type.map(ATTACK_CODE_TO_NAME)
    rx["sec"] = np.floor(rx.t_gen).astype(np.int64)

    ben = rx[rx.is_attack == 0]
    att_all = rx[(rx.is_attack == 1) & rx.attack.isin(POSITION_ATTACKS)]
    att = att_all[att_all.true_x.notna()].copy()
    # target receiver of each attacker identity
    cnt = att.groupby(["tx_node", "claimed_id", "rx_node"]).size().rename("n").reset_index()
    tgt = cnt.sort_values("n", ascending=False).drop_duplicates(["tx_node", "claimed_id"]).rename(columns={"rx_node": "target"})[["tx_node", "claimed_id", "target"]]
    att = att.merge(tgt, on=["tx_node", "claimed_id"], how="left")
    att["at_target"] = att.rx_node == att.target
    need = att[att.at_target].drop_duplicates("bsm_id").set_index("bsm_id")
    raw_dp = 10.0 * eta * np.log10(need.d_true / need.d_claim)          # offset that makes d_rssi equal d_claim at the target
    att["dp_raw"] = att.bsm_id.map(raw_dp)
    coverage = {"attack_receptions": int(len(att_all)), "with_true_position": int(len(att)), "message_received_by_target": int(att.dp_raw.notna().sum())}
    att = att[att.dp_raw.notna()].copy()

    ben_blk = blocks(ben, "e")
    ben_blk = ben_blk[ben_blk.n >= MIN_BLOCK]
    # multi-receiver spread, benign messages
    gb = ben.groupby("bsm_id")["u"].agg(["min", "max", "size"])
    gb = gb[gb["size"] >= 2]
    key = ben.drop_duplicates("bsm_id").set_index("bsm_id")[["claimed_id", "sec"]]
    sp_b = (gb["max"] - gb["min"]).rename("spread").to_frame().join(key).groupby(["claimed_id", "sec"]).spread.mean().to_numpy()

    out = {"coverage": coverage, "benign": {"e": ben.e.to_numpy(np.float32), "block": ben_blk.e.to_numpy(np.float32), "spread": sp_b.astype(np.float32)}, "limits": {}}
    for name, lim in LIMITS.items():
        a = att.copy()
        a["dp"] = a.dp_raw.clip(-lim, lim)
        a["kept"] = (a.rssi_dbm + a.dp) >= sens
        a["e2"] = (a.d_claim - a.d_rssi * np.power(10.0, -a.dp / (10.0 * eta))).abs()
        a["u2"] = a.u + a.dp / (10.0 * eta)
        b1 = blocks(a, "e", extra=("at_target", "attack"))
        b2 = blocks(a[a.kept], "e2", extra=("at_target", "attack"))
        b1, b2 = b1[b1.n >= MIN_BLOCK], b2[b2.n >= MIN_BLOCK]
        g1 = a.groupby("bsm_id")["u"].agg(["min", "max", "size"]); g1 = g1[g1["size"] >= 2]
        g2 = a[a.kept].groupby("bsm_id")["u2"].agg(["min", "max", "size"]); g2 = g2[g2["size"] >= 2]
        k = a.drop_duplicates("bsm_id").set_index("bsm_id")[["claimed_id", "sec"]]
        s1 = (g1["max"] - g1["min"]).rename("spread").to_frame().join(k).groupby(["claimed_id", "sec"]).spread.mean().to_numpy()
        s2 = (g2["max"] - g2["min"]).rename("spread").to_frame().join(k).groupby(["claimed_id", "sec"]).spread.mean().to_numpy()
        msg = a.drop_duplicates("bsm_id")
        out["limits"][name] = {
            "rec": a[["at_target", "attack", "e", "e2", "kept"]].assign(e=a.e.astype(np.float32), e2=a.e2.astype(np.float32)),
            "blk_before": b1[["at_target", "attack", "e"]], "blk_after": b2[["at_target", "attack", "e2"]],
            "spread_before": s1.astype(np.float32), "spread_after": s2.astype(np.float32),
            "dp_abs": msg.dp.abs().to_numpy(np.float32), "dp_clipped": float((msg.dp_raw.abs() > lim).mean()) if np.isfinite(lim) else 0.0,
            "messages_with_two_receivers": float((a.groupby("bsm_id").size() >= 2).mean())}
    return out


def summarise(runs, name):
    """Pooled statistics over all runs for one power limit, and their spread across runs."""
    ben_e = np.concatenate([r["benign"]["e"] for r in runs])
    ben_blk = np.concatenate([r["benign"]["block"] for r in runs])
    ben_sp = np.concatenate([r["benign"]["spread"] for r in runs])
    rec = pd.concat([r["limits"][name]["rec"] for r in runs], ignore_index=True)
    b1 = pd.concat([r["limits"][name]["blk_before"] for r in runs], ignore_index=True)
    b2 = pd.concat([r["limits"][name]["blk_after"] for r in runs], ignore_index=True)
    s1 = np.concatenate([r["limits"][name]["spread_before"] for r in runs])
    s2 = np.concatenate([r["limits"][name]["spread_after"] for r in runs])
    p95 = float(np.percentile(ben_e, 95))

    def view(rec_, b1_, b2_):
        o = {}
        for where, flag in (("target", True), ("other_receivers", False)):
            r_, x1, x2 = rec_[rec_.at_target == flag], b1_[b1_.at_target == flag], b2_[b2_.at_target == flag]
            kept = r_[r_.kept]
            o[where] = {"receptions": int(len(r_)), "receptions_lost_after": int((~r_.kept).sum()),
                        "residual_median_m_before": float(r_.e.median()) if len(r_) else None,
                        "residual_median_m_after": float(kept.e2.median()) if len(kept) else None,
                        "below_benign_p95_before": float((r_.e <= p95).mean()) if len(r_) else None,
                        "below_benign_p95_after": float((kept.e2 <= p95).mean()) if len(kept) else None,
                        "blocks_before": int(len(x1)), "blocks_after": int(len(x2)),
                        "auc_window_residual_before": auc(x1.e.to_numpy(), ben_blk), "auc_window_residual_after": auc(x2.e2.to_numpy(), ben_blk)}
        return o

    res = {"benign": {"receptions": int(len(ben_e)), "residual_median_m": float(np.median(ben_e)), "residual_p95_m": p95, "blocks": int(len(ben_blk))},
           "power_offset_db": {"median_abs": float(np.median(np.concatenate([r["limits"][name]["dp_abs"] for r in runs]))),
                               "share_of_messages_at_the_limit": float(np.mean([r["limits"][name]["dp_clipped"] for r in runs]))},
           **view(rec, b1, b2),
           "multi_receiver_spread": {"sender_seconds_attack_before": int(len(s1)), "sender_seconds_attack_after": int(len(s2)), "sender_seconds_benign": int(len(ben_sp)),
                                     "auc_before": auc(s1, ben_sp), "auc_after": auc(s2, ben_sp),
                                     "median_attack_before": float(np.median(s1)), "median_attack_after": float(np.median(s2)), "median_benign": float(np.median(ben_sp)),
                                     "attack_messages_with_two_or_more_receivers": float(np.mean([r["limits"][name]["messages_with_two_receivers"] for r in runs]))}}
    per_run = []
    for r in runs:
        L = r["limits"][name]
        v = {}
        for where, flag in (("target", True), ("other", False)):
            x1, x2 = L["blk_before"][L["blk_before"].at_target == flag], L["blk_after"][L["blk_after"].at_target == flag]
            v[f"auc_{where}_before"], v[f"auc_{where}_after"] = auc(x1.e.to_numpy(), r["benign"]["block"]), auc(x2.e2.to_numpy(), r["benign"]["block"])
        v["auc_spread_before"], v["auc_spread_after"] = auc(L["spread_before"], r["benign"]["spread"]), auc(L["spread_after"], r["benign"]["spread"])
        per_run.append(v)
    pr = pd.DataFrame(per_run)
    res["across_runs_mean"] = {k: float(pr[k].mean()) for k in pr}
    res["across_runs_sd"] = {k: float(pr[k].std(ddof=1)) for k in pr}
    by = []
    for atk in POSITION_ATTACKS:
        v = view(rec[rec.attack == atk], b1[b1.attack == atk], b2[b2.attack == atk])
        by.append({"limit": name, "attack": atk, **{f"{w}_{k}": x for w, d in v.items() for k, x in d.items()}})
    return res, by


def main() -> None:
    t0 = time.time()
    dirs = sorted(Path(p) for p in glob.glob(str(RUNS / "*" / "seed*")) if (Path(p) / "rx.csv").exists())
    if not dirs:
        raise SystemExit("no run folder with rx.csv found under runs/dev_grid")
    runs = []
    for d in dirs:
        runs.append(one_run(d))
        print(f"{d.parent.name[:22]}/{d.name}: {runs[-1]['coverage']}", flush=True)
    meta = json.loads((dirs[0] / "meta.json").read_text())
    out = {"what": "transmit-power compensation of a false position, emulated on the recorded receptions",
           "protocol": {"runs": len(dirs), "attacks": list(POSITION_ATTACKS), "limits_db": {k: (v if np.isfinite(v) else None) for k, v in LIMITS.items()},
                        "target": "receiver with the most receptions of the attacker identity",
                        "offset": "10 * eta * log10(d_true / d_claim) at the target, clipped to the limit; added at every receiver",
                        "window": f"blocks of {BLOCK} consecutive receptions of one identity at one receiver (at least {MIN_BLOCK})",
                        "path_loss_exponent": meta["pl_exponent"], "rx_sensitivity_dbm": meta["rx_sensitivity_dbm"],
                        "not_emulated": "receptions that a higher transmit power would newly create"},
           "coverage": {k: int(sum(r["coverage"][k] for r in runs)) for k in runs[0]["coverage"]}}
    table = []
    for name in LIMITS:
        out[name], by = summarise(runs, name)
        table += by
    out["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "power_compensation_summary.json").write_text(json.dumps(out, indent=1))
    pd.DataFrame(table).to_csv(OUT / "power_compensation_by_attack.csv", index=False)
    print("coverage:", out["coverage"])
    for name in LIMITS:
        r = out[name]
        print(f"--- {name}: |dP| median {r['power_offset_db']['median_abs']:.2f} dB, at the limit {r['power_offset_db']['share_of_messages_at_the_limit']:.1%}; "
              f"benign residual median {r['benign']['residual_median_m']:.1f} m, 95th percentile {r['benign']['residual_p95_m']:.1f} m")
        for w in ("target", "other_receivers"):
            v = r[w]
            print(f"   {w:16s} residual {v['residual_median_m_before']:.1f} -> {v['residual_median_m_after']:.1f} m; below benign 95th percentile "
                  f"{v['below_benign_p95_before']:.1%} -> {v['below_benign_p95_after']:.1%}; window AUC {v['auc_window_residual_before']:.3f} -> "
                  f"{v['auc_window_residual_after']:.3f}; receptions lost {v['receptions_lost_after']} of {v['receptions']}")
        s = r["multi_receiver_spread"]
        print(f"   multi-receiver spread AUC {s['auc_before']:.3f} -> {s['auc_after']:.3f} (attack sender-seconds {s['sender_seconds_attack_before']}, benign {s['sender_seconds_benign']}); "
              f"across runs: target {r['across_runs_mean']['auc_target_before']:.3f} -> {r['across_runs_mean']['auc_target_after']:.3f} +- {r['across_runs_sd']['auc_target_after']:.3f}, "
              f"others {r['across_runs_mean']['auc_other_before']:.3f} -> {r['across_runs_mean']['auc_other_after']:.3f} +- {r['across_runs_sd']['auc_other_after']:.3f}, "
              f"spread {r['across_runs_mean']['auc_spread_after']:.3f} +- {r['across_runs_sd']['auc_spread_after']:.3f}")


if __name__ == "__main__":
    main()
