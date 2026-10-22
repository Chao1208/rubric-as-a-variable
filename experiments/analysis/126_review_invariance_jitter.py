#!/usr/bin/env python3
"""评审复算 R5（红队数学 RM-01）与 R6（RM-06）：不变性增量的抖动扣除与同单元；人 vs judge 抖动倍数同项。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:30
工单：openspec/changes/paper-rewrite/review-r1-recompute.md（R5、R6）。只用已有数据，不新增判定。

R5  F2.2 第 4 节的增量 Δflip_k − Δflip_0 = [改判率_k − θ̂_g] − [改判率_0 − θ̂_g]：θ̂_g 恒等相消，增量 = 朴素改判率之差；
    而且现口径下 M1–M4 取主网格单次判定（各自的单元集）、M0 取 m0_t0 第一次判定（282 个单元），三者不是同一批单元。
    本脚本给三种口径并排（每条记录 = judge × 单元，面板均值 = 记录等权，同 93）：
      (A) 现口径（读 102 json 的 pr_j1flip_vs0，不重算）；
      (B) 同单元·现口径：只留同时有 gold、Mk、M0 的单元（主网格 gold/Mk + m0_t0 第一次 M0，与 (A) 同一取数），单侧；
      (C1) 同单元·重复判定·单侧：三臂合并的重复判定（同 93 的 all 切片，另收 M1），`formulas.flip_increment_vs_m0` 的 one_sided；
      (C2) 同单元·重复判定·双侧：同一批记录的 two_sided = [Δ̂_k − (θ̂_g + θ̂_k)/2] − [Δ̂_0 − (θ̂_g + θ̂_0)/2]（≡ V̂_k − V̂_0）；
      gap = C2 − C1 = −(θ̂_k − θ̂_0)/2。
R6  同一批 232 个稳定性臂金标准重测项上：人 = 同人重测翻转率（101.load_stability 的 Rt/Bt，项等权 = bt_within，
    按重测对加权 = rt_flip 的同项版）；judge = stability_t0 臂 gold 重复判定的两两不一致（`stats.discordance`，9 judge 平均、
    4 个代表 judge 平均与逐个）；倍数 `formulas.matched_instability_ratio`，比值在同一组任务簇重抽上算。
    时间间隔：人 ≥ 5 天；stability_t0 臂内重跑为同期。附注跨期：同一 judge 主网格单次判定 vs stability_t0 各次的
    不一致率（`stats.cross_discordance`，两次运行相隔数周，日期从 ts 字段现读）。
CI：任务簇 bootstrap（簇 = task），B = 2000，各表联合重抽（`stats.joint_cluster_bootstrap`）。
产出：results/analysis/126_review_invariance_jitter.json（F2.2 技术版第 9 节、F2.1 技术版 R6 小节与两份人话版读取）。
用法（工作区根目录）：.venv/bin/python experiments/analysis/126_review_invariance_jitter.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, grid, ids, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m98 = _load("m98", "experiments/analysis/98_three_layer.py")
m93 = _load("m93", "experiments/analysis/93_invariance.py")
m102 = _load("m102", "experiments/analysis/102_judge_instability.py")

OUT = REPO / "results/analysis/126_review_invariance_jitter.json"
F102_JSON = REPO / "results/analysis/102_judge_instability.json"
F101_JSON = REPO / "results/analysis/101_human_instability.json"
AUTHOR = "develop agent（评审复算 R1–R7）"
MKS = ["M1", "M2", "M3", "M4"]
#: 重复判定三臂（同 93.ARMS，另收 M1：93 不报 M1 的不变性，但 F2.2 的 Δflip 含 M1）
ARMS = {"noisefloor_t0": {"gold", "M1", "M2", "M3", "M4"}, "stability_t0": {"gold", "M0", "M1", "M2"}, "m0_t0": {"M0"}}
REP = m102.REP
B, SEED = 2000, 20261019


# ================================================================ R5
def r5_records(models: list) -> pd.DataFrame:
    """重复判定（三臂合并）→ 每条 = judge × 单元 × Mk，三者（gold、Mk、M0）都有判定的单元。"""
    fails = {k for k, v in json.loads(m98.M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}
    m93.ARMS = ARMS                                   # 只改本脚本里这份模块副本的取数范围
    units, D, info = m93.load_slice(tuple(ARMS), models, fails)
    rows = []
    for j, md in enumerate(models):
        d = D[md]
        for (fam, st), v in units.items():
            g, z = d.get(v.get("gold"), []), d.get(v.get("M0"), [])
            if not g or not z:
                continue
            for mk in MKS:
                b = d.get(v.get(mk), [])
                if not b:
                    continue
                r = F.flip_increment_vs_m0(g, b, z)
                rows.append({"j": j, "unit": f"{fam}__{st}", "task": ids.task_id_of(fam), "mk": mk,
                             "one": r["one_sided"], "two": r["two_sided"], "gap": r["gap"],
                             "dfk": r["dflip_k"], "df0": r["dflip_0"], "Rg": len(g), "Rk": len(b), "R0": len(z)})
    return pd.DataFrame(rows)


def r5_single(models: list) -> tuple[pd.DataFrame, dict]:
    """(B)：102 的配对表（主网格 gold/Mk + m0_t0 第一次 M0）里，同时有 Mk 与 M0 的单元 → 每条 = judge × 单元 × Mk。"""
    W = m102.load_main(models)
    per, _ = m102.load_repeated(models)
    P = m102.pair_table(W, per, len(models))
    nj = len(models)
    one = (P[[f"g{j}" for j in range(nj)]].to_numpy() != P[[f"k{j}" for j in range(nj)]].to_numpy()).astype(float)
    m0 = P["version"] == "M0"
    F0 = pd.DataFrame(one[m0.to_numpy()], index=P.loc[m0, "unit"])
    rows = []
    for c, r in P[~m0 & P["version"].isin(MKS)].iterrows():
        if r["unit"] not in F0.index:
            continue
        z = F0.loc[r["unit"]].to_numpy()
        for j in range(nj):
            rows.append({"j": j, "unit": r["unit"], "task": r["task"], "mk": r["version"], "one": one[c, j] - z[j]})
    info = {"units_all": {v: int((P["version"] == v).sum()) for v in ["M0"] + MKS}}
    return pd.DataFrame(rows), info


def spec_r5(T: pd.DataFrame, cols: list, tag: str) -> m98.Spec:
    mi = T["mk"].map({k: i for i, k in enumerate(MKS)}).to_numpy()
    X = T[cols].to_numpy(float)
    names = [f"{tag}_{c}|{k}" for c in cols for k in MKS]

    def fn(idx):
        o = np.full((len(cols), len(MKS)), np.nan)
        for i in range(len(MKS)):
            r = idx[mi[idx] == i]
            if len(r):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    o[:, i] = np.nanmean(X[r], axis=0)
        return o.ravel()
    return m98.Spec(names, fn)


# ================================================================ R6
def r6_table(models: list) -> tuple[pd.DataFrame, dict]:
    """232 个同人重测项 × 一行：人翻转（项内均值、对数）、judge 臂内两两不一致（逐 judge）、judge 跨期不一致（逐 judge）。"""
    m101 = _load("m101", "experiments/analysis/101_human_instability.py")
    Rt, Bt, _, sinfo = m101.load_stability()
    h = Rt.assign(f=(Rt["y1"] != Rt["y2"]).astype(float)).groupby("item_id")["f"].agg(["mean", "size"])
    items = set(h.index)
    nj = len(models)
    T = pd.DataFrame({"item_id": h.index, "hflip": h["mean"].to_numpy(), "hpairs": h["size"].to_numpy()})
    T["task"] = T["item_id"].map(ids.task_id_of)
    ts = {"stab": [], "main": []}
    for j, md in enumerate(models):
        ps = m98.JUDGE_D / "stability_t0" / ids.model_slug(md) / "results.jsonl"
        pm = m98.JUDGE_D / ids.model_slug(md) / "results.jsonl"
        ds = libio.draws_by_item(ps, keep=items, drop_ca=True, on_error="skip")
        dm = libio.load_judge_verdicts(pm, keep=items, drop_ca=True, on_error="skip")
        T[f"w{j}"] = T["item_id"].map(lambda i: S.discordance(ds.get(i, [])) if len(ds.get(i, [])) >= 2 else np.nan)
        T[f"R{j}"] = T["item_id"].map(lambda i: len(ds.get(i, [])))
        T[f"x{j}"] = T["item_id"].map(lambda i: S.cross_discordance([dm[i]], ds[i]) if i in dm and ds.get(i) else np.nan)
        for k, p in (("stab", ps), ("main", pm)):
            ts[k] += [r["ts"][:10] for r in libio.iter_jsonl(p, on_error="skip")
                      if r.get("item_id") in items and r.get("status") == "ok" and r.get("ts")]
    dates = {k: {"min": min(v), "max": max(v)} for k, v in ts.items() if v}
    info = {"n_items": len(T), "n_pairs": int(T["hpairs"].sum()), "n_task": int(T["task"].nunique()),
            "stab": sinfo, "dates": dates,
            "judge_items_ok": {md: int(T[f"w{j}"].notna().sum()) for j, md in enumerate(models)},
            "judge_mean_R": {md: float(T[f"R{j}"].mean()) for j, md in enumerate(models)},
            "judge_cross_items": {md: int(T[f"x{j}"].notna().sum()) for j, md in enumerate(models)}}
    return T, info


def spec_r6(T: pd.DataFrame, models: list) -> m98.Spec:
    nj = len(models)
    ri = [models.index(m) for m in REP]
    hf, hp = T["hflip"].to_numpy(float), T["hpairs"].to_numpy(float)
    Wj = T[[f"w{j}" for j in range(nj)]].to_numpy(float)
    Xj = T[[f"x{j}" for j in range(nj)]].to_numpy(float)
    groups = {"p9": list(range(nj)), "p4": ri}
    names = ["h_item", "h_pair"]
    for g in groups:
        names += [f"j_{g}", f"jx_{g}", f"ratio_item_{g}", f"ratio_pair_{g}", f"ratio_x_{g}"]
    names += [f"jw|{m}" for m in models] + [f"jx|{m}" for m in models] + [f"ratio_item|{m}" for m in REP]

    def fn(idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = [np.mean(hf[idx]), np.sum(hf[idx] * hp[idx]) / np.sum(hp[idx])]
            for g, js in groups.items():
                jw, jx = np.nanmean(Wj[idx][:, js], axis=1), np.nanmean(Xj[idx][:, js], axis=1)
                ri_ = F.matched_instability_ratio(hf[idx], jw)
                rp_ = F.matched_instability_ratio(hf[idx], jw, w_a=hp[idx])
                rx_ = F.matched_instability_ratio(hf[idx], jx)
                out += [ri_["b"], rx_["b"], ri_["ratio"], rp_["ratio"], rx_["ratio"]]
            out += list(np.nanmean(Wj[idx], axis=0)) + list(np.nanmean(Xj[idx], axis=0))
            out += [F.matched_instability_ratio(hf[idx], Wj[idx][:, j])["ratio"] for j in ri]
        return np.array(out, float)
    return m98.Spec(names, fn)


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args()
    t0 = time.time()
    models = grid.panel(m98.PANEL)
    R5r = r5_records(models)
    R5s, sinfo = r5_single(models)
    R6, r6info = r6_table(models)
    print(f"[装载] R5 重复判定记录 {len(R5r)}、单次同单元记录 {len(R5s)}；R6 {len(R6)} 项（{time.time() - t0:.0f}s）", flush=True)
    specs = {"rep": ("R5r", spec_r5(R5r, ["one", "two", "gap", "dfk", "df0"], "r5c")),
             "sgl": ("R5s", spec_r5(R5s, ["one"], "r5b")),
             "r6": ("R6", spec_r6(R6, models))}
    tabs = {"R5r": R5r, "R5s": R5s, "R6": R6}
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                      {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                      b=a.b, rng=np.random.default_rng(SEED))
    col = {name: draws[nm][:, c] for nm, (tb, sp) in specs.items() for c, name in enumerate(sp.names)}
    # 派生：同单元单次 vs 现口径（A 读 102，不在同一重抽，只给点差）
    res = {}
    for name, c in col.items():
        lo, hi = S.percentile_ci(c)
        res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(c).sum())}
    old = {}
    if F102_JSON.exists():
        T = json.loads(F102_JSON.read_text("utf-8"))
        St, n = T["stats"], T["n"]
        old["r5a"] = {k: St[f"pr_j1flip_vs0|{k}"] for k in MKS} | {"dflip_M0": St["pr_dflip|M0"]}
        old["r5a_n"] = {k: n["P_by_version"][k] for k in ["M0"] + MKS}
        old["judge_within_all"] = St["rp_within|all"]
        old["judge_within_gold"] = St["rp_within|gold"]
    if F101_JSON.exists():
        H = json.loads(F101_JSON.read_text("utf-8"))["stats"]
        old["human_rt_flip"], old["human_bt_within"] = H["rt_flip"], H["bt_within"]
    if "human_rt_flip" in old and "judge_within_all" in old:
        old["ratio_paper"] = old["human_rt_flip"]["est"] / old["judge_within_all"]["est"]
        old["ratio_gold_all"] = old["human_rt_flip"]["est"] / old["judge_within_gold"]["est"]
    n = {"r5_rep": {k: {"rec": int((R5r["mk"] == k).sum()), "unit": int(R5r.loc[R5r["mk"] == k, "unit"].nunique()),
                        "task": int(R5r.loc[R5r["mk"] == k, "task"].nunique()),
                        "rec_two": int(R5r.loc[R5r["mk"] == k, "two"].notna().sum())} for k in MKS},
         "r5_sgl": {k: {"rec": int((R5s["mk"] == k).sum()), "unit": int(R5s.loc[R5s["mk"] == k, "unit"].nunique()),
                        "task": int(R5s.loc[R5s["mk"] == k, "task"].nunique())} for k in MKS} | {"units_all": sinfo["units_all"]},
         "r5_rep_meanR": {k: float(R5r.loc[R5r["mk"] == k, ["Rg", "Rk", "R0"]].mean().mean()) for k in MKS},
         "r6": r6info, "models": models, "rep": REP}
    out = {"meta": {"script": "experiments/analysis/126_review_invariance_jitter.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": a.b, "seed": SEED, "cluster": "task",
                    "work_order": "openspec/changes/paper-rewrite/review-r1-recompute.md R5/R6",
                    "arms_r5": {k: sorted(v) for k, v in ARMS.items()}, "runtime_sec": round(time.time() - t0, 1)},
           "n": n, "stats": res, "old": old}
    libio.atomic_write_json(OUT, out, indent=None, default=float)
    print(f"[产出] {OUT}（{out['meta']['runtime_sec']}s）")
    for k in MKS:
        print(k, *(f"{t} {res[f'{t}|{k}']['est'] * 100:+.2f} [{res[f'{t}|{k}']['ci'][0] * 100:+.2f}, {res[f'{t}|{k}']['ci'][1] * 100:+.2f}]"
                   for t in ("r5b_one", "r5c_one", "r5c_two", "r5c_gap")))
    for g in ("p9", "p4"):
        print(g, {x: (round(res[f'{x}_{g}']['est'], 3), [round(v, 3) for v in res[f'{x}_{g}']['ci']])
                  for x in ("j", "jx", "ratio_item", "ratio_pair", "ratio_x")})
    print("h", res["h_item"], res["h_pair"])


if __name__ == "__main__":
    main()
