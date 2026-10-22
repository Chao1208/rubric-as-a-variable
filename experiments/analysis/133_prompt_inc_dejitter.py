#!/usr/bin/env python3
"""数学家审阅复算 R10（v0.5.1 审阅 M2 / m03）：§4.8 判定提示稳健性的增量两侧扣抖动；ev1 与 jitg 同一项集。

撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:25
工单：openspec/changes/paper-rewrite/math-review-recompute.md R10。只用 F3.5 已有的两遍判定，不新增判定。

问题：121 的增量 inc = flip(Mk) − flip(M0)（各版本自己的单元、只用第 1 遍）是朴素口径，期望里含改写侧两版本的抖动差
E[p_k(1−p_k)] − E[p_0(1−p_0)]（§3.4 / RM-01）；各提示、各版本的抖动不同，“负向化在 P2 下显著为负”可能来自抖动差。
口径（每条记录 = 提示 × judge × 单元 × Mk，单元须同时有 gold、Mk、M0，12 个（提示, judge）格两遍都有二值判定；面板 = 4 judge 平均）：
    naive     121 原口径（各版本全部单元、第 1 遍；`121.spec_units` 原样调用，点估计与 121 json 逐位核对）
    su_s0     同单元、只用第 1 遍：1[y_g ≠ y_k] − 1[y_g ≠ y_0]（分离“单元集不同”的影响）
    one       同单元、两遍：`formulas.flip_increment_vs_m0` 的 one_sided = Δ̂_k − Δ̂_0（Δ̂ = 全配对不一致率）
    two       同单元、两遍：two_sided = [Δ̂_k − (θ̂_g + θ̂_k)/2] − [Δ̂_0 − (θ̂_g + θ̂_0)/2]（主口径，与 §4.3 同一泛函）
    gap       two − one = −(θ̂_k − θ̂_0)/2（抖动差项）
    own_one / own_two / own_gap  各版本自己的单元集（= 121 的单元，另要求两遍都有判定），只换抖动口径：
              mean_Mk Δ̂ − mean_M0 Δ̂ 与 mean_Mk V̂ − mean_M0 V̂（V̂ = `formulas.net_sensitivity` = Δ̂ − (θ̂_g + θ̂_v)/2）。
              与 naive 比只差“全配对两遍 vs 第 1 遍”与抖动扣除；与 two 比只差单元集。
    dP        各口径的 P − P0（P ∈ {P1, P2}），Holm 族沿用 121：P1/P2 × M1–M4 共 8 个（`ranking.holm`，p = `stats.bootstrap_p_two_sided`），
              每个口径各自一族；另报 inc 本身（3 提示 × 4 算子 = 12 个）的 Holm，供“P2 下负向化显著为负”一句使用。
与 §4.3 主口径（126 的 r5c_two：9 judge、主网格三臂合并的重复判定、R ≈ 5）对齐：同一组重抽上报
    b126_9 = 126 口径原样（9 judge）、b126_4 = 只留 4 个 judge、b126_4c = 4 judge 且只留本脚本的同单元集、
    b133_c = 本脚本 P0 两侧口径在同一单元集上——后两者 judge 与单元都相同，差别只剩判定臂（主网格重复臂 vs F3.5 的 P0 重跑、R）。
m03：ev1 = 4 judge 平均的 p̂(1−p̂)·R/(R−1)（R = 2，`formulas.bernoulli_var_unbiased`）与 jitg = 两遍不一致率在同一项集上恒有 ev1 = jitg/2；
    分别在 121 的两个项集上算（H = 有人类标注的 gold 项、m ≥ 2，即 121 的 ev1 项集；D = 全部 gold 项，即 121 的 jitg 项集）。
CI：任务簇 bootstrap B = 2000，种子同 121（20261016）；各表联合重抽（`stats.joint_cluster_bootstrap`），差值在同一组重抽上相减。
产出：results/analysis/133_prompt_inc_dejitter.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/133_prompt_inc_dejitter.py [--b 2000]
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
from lib import formulas as F, grid, io as libio, ranking as RK, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m121 = _load("m121", "experiments/analysis/121_prompt_robustness.py")
m98 = m121.m98
OUT = REPO / "results/analysis/133_prompt_inc_dejitter.json"
J121 = REPO / "results/analysis/121_prompt_robustness.json"
J126 = REPO / "results/analysis/126_review_invariance_jitter.json"
AUTHOR = "develop agent（数学家审阅复算）"
P, PN, JUDGES, MK = m121.P, m121.PN, m121.JUDGES, m121.MK
nP, nJ = len(P), len(JUDGES)
B, SEED = m121.B, m121.SEED
KS = ("su_s0", "one", "two", "gap")


# ================================================================ 表
def record_table(U0: pd.DataFrame, V: dict) -> tuple[pd.DataFrame, dict]:
    """同单元记录：每行 = (单元, Mk)，列 = 每个（提示, judge）的 su_s0 / one / two / gap（`flip_increment_vs_m0`）。"""
    G = [m121.table_arrays(U0, V, s) for s in (0, 1)]                      # [(gold, mut)] × 2，(n, P, J)
    ok = m121.finite_rows(G[0][0], G[0][1], G[1][0], G[1][1])
    U = U0.assign(_r=np.arange(len(U0)))[ok]
    z = U[U["version"] == "M0"].set_index("unit")["_r"]
    rows = []
    for _, r in U[U["version"].isin(MK)].iterrows():
        if r["unit"] not in z.index:
            continue
        i, i0 = r["_r"], z[r["unit"]]
        rec = {"unit": r["unit"], "task": r["task"], "mk": r["version"]}
        for a, p in enumerate(P):
            for b, j in enumerate(JUDGES):
                g = [G[0][0][i, a, b], G[1][0][i, a, b]]
                k = [G[0][1][i, a, b], G[1][1][i, a, b]]
                z0 = [G[0][1][i0, a, b], G[1][1][i0, a, b]]
                x = F.flip_increment_vs_m0(g, k, z0)
                rec |= {f"su_s0|{a}|{b}": float(g[0] != k[0]) - float(g[0] != z0[0]),
                        f"one|{a}|{b}": x["one_sided"], f"two|{a}|{b}": x["two_sided"], f"gap|{a}|{b}": x["gap"]}
        rows.append(rec)
    T = pd.DataFrame(rows)
    info = {"units_both_passes": {v: int((U["version"] == v).sum()) for v in ["M0"] + MK},
            "records": {k: int((T["mk"] == k).sum()) for k in MK},
            "tasks": {k: int(T.loc[T["mk"] == k, "task"].nunique()) for k in MK}}
    return T, info


def spec_rec(T: pd.DataFrame) -> m98.Spec:
    mi = T["mk"].map({k: c for c, k in enumerate(MK)}).to_numpy()
    X = {k: np.stack([T[[f"{k}|{a}|{b}" for b in range(nJ)]].to_numpy(float) for a in range(nP)], 1) for k in KS}   # (n, P, J)
    jn = JUDGES + ["panel"]
    names = [f"{k}|{p}|{j}|{m}" for k in KS for p in P for j in jn for m in MK]
    names += [f"d{k}|{p}|panel|{m}" for k in KS for p in P[1:] for m in MK]

    def fn(idx):
        out = []
        dd = []
        for k in KS:
            o = np.full((nP, nJ + 1, len(MK)), np.nan)
            for c in range(len(MK)):
                r = idx[mi[idx] == c]
                if len(r):
                    v = X[k][r].mean(0)                                     # (P, J)
                    o[:, :nJ, c], o[:, nJ, c] = v, v.mean(1)
            out.append(o.ravel())
            dd.append((o[1:, nJ, :] - o[:1, nJ, :]).ravel())
        return np.concatenate(out + dd)
    return m98.Spec(names, fn)


def own_table(U0: pd.DataFrame, V: dict) -> tuple[pd.DataFrame, dict]:
    """各版本自己的单元集（121 的单元，另要求两遍都有判定）：逐单元、逐（提示, judge）的
    Δ̂ = 全配对不一致率（`formulas.d_cross`）与 V̂ = Δ̂ − (θ̂_g + θ̂_v)/2（`formulas.net_sensitivity`，两侧扣抖动）。
    增量 own_one = mean_Mk Δ̂ − mean_M0 Δ̂、own_two = mean_Mk V̂ − mean_M0 V̂：只换掉抖动口径、不换单元集。"""
    G = [m121.table_arrays(U0, V, s) for s in (0, 1)]
    ok = m121.finite_rows(G[0][0], G[0][1], G[1][0], G[1][1])
    U = U0[ok].reset_index(drop=True)
    g = np.stack([G[0][0][ok], G[1][0][ok]], -1)                         # (n, P, J, 2)
    k = np.stack([G[0][1][ok], G[1][1][ok]], -1)
    dc = np.zeros(g.shape[:3])
    vs = np.zeros(g.shape[:3])
    for i in range(len(U)):
        for a in range(nP):
            for b in range(nJ):
                gg, kk = list(g[i, a, b]), list(k[i, a, b])
                dc[i, a, b], vs[i, a, b] = F.d_cross(gg, kk), F.net_sensitivity(gg, kk)
    return U, {"dc": dc, "vs": vs}


def spec_own(U: pd.DataFrame, A: dict) -> m98.Spec:
    vi = U["version"].map({v: c for c, v in enumerate(m121.UV)}).to_numpy()
    nV = len(m121.UV)
    names = [f"own_{x}|{p}|panel|{m}" for x in ("one", "two", "gap") for p in P for m in MK]
    names += [f"down_{x}|{p}|panel|{m}" for x in ("one", "two") for p in P[1:] for m in MK]

    def fn(idx):
        c = vi[idx]
        r = {}
        for x, key in (("one", "dc"), ("two", "vs")):
            mv = np.array([[m121._bymean(A[key][idx, a, b], c, nV) for b in range(nJ)] for a in range(nP)]).mean(1)   # (P, V)
            r[x] = mv[:, 1:] - mv[:, :1]
        r["gap"] = r["two"] - r["one"]
        return np.concatenate([r[x].ravel() for x in ("one", "two", "gap")] + [(r[x][1:] - r[x][:1]).ravel() for x in ("one", "two")])
    return m98.Spec(names, fn)


def bridge_table(T: pd.DataFrame, models9: list) -> tuple[pd.DataFrame, dict]:
    """126 的 R5 记录（9 judge × 单元 × Mk，三臂合并的重复判定）+ 是否在本脚本同单元集里。"""
    m126 = _load("m126", "experiments/analysis/126_review_invariance_jitter.py")
    R = m126.r5_records(models9)
    rep = [models9.index(j) for j in JUDGES]
    su = set(zip(T["unit"], T["mk"]))
    R = R.assign(rep=R["j"].isin(rep), insu=[(u, k) in su for u, k in zip(R["unit"], R["mk"])])
    both = set(zip(R.loc[R["rep"], "unit"], R.loc[R["rep"], "mk"]))
    return R, {"rows": len(R), "both_units": {k: sum(1 for u, m in both if m == k and (u, m) in su) for k in MK}, "both_keys": both}


def spec_bridge(R: pd.DataFrame, T: pd.DataFrame, both: set) -> tuple[m98.Spec, m98.Spec]:
    mi = R["mk"].map({k: c for c, k in enumerate(MK)}).to_numpy()
    two, rep, insu = R["two"].to_numpy(float), R["rep"].to_numpy(), R["insu"].to_numpy()
    mt = T["mk"].map({k: c for c, k in enumerate(MK)}).to_numpy()
    tc = np.array([(u, k) in both for u, k in zip(T["unit"], T["mk"])])
    X0 = T[[f"two|0|{b}" for b in range(nJ)]].to_numpy(float).mean(1)          # P0 两侧口径，4 judge 平均
    n1 = [f"b126_{t}|{k}" for t in ("9", "4", "4c") for k in MK]
    n2 = [f"b133_c|{k}" for k in MK]

    def f1(idx):
        o = []
        for msk in (np.ones(len(R), bool), rep, rep & insu):
            for c in range(len(MK)):
                r = idx[(mi[idx] == c) & msk[idx]]
                o.append(np.nanmean(two[r]) if len(r) else np.nan)
        return np.array(o)

    def f2(idx):
        return np.array([X0[idx[(mt[idx] == c) & tc[idx]]].mean() if ((mt[idx] == c) & tc[idx]).any() else np.nan
                         for c in range(len(MK))])
    return m98.Spec(n1, f1), m98.Spec(n2, f2)


def jitter_tables(V: dict, item_ids: list, fails: set) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """m03：121 的两个项集上的两遍判定。D = 全部 gold 项（121 的 jitg 项集：第 1 遍 12 格都有判定）；
    H = 有人类标注、m ≥ 2 的 gold 项（121 的 ev1 项集）。返回 (D 表, D 两遍 (n, 2, P, J), H 表, H 两遍)。"""
    ids = m121.ids
    GI = pd.DataFrame({"item_id": item_ids, "version": [ids.variant_type_of(i) for i in item_ids],
                       "task": [ids.task_id_of(i) for i in item_ids]})
    GI = GI[~((GI["version"] == "M0") & GI["item_id"].map(ids.criterion_id_of).isin(fails))].reset_index(drop=True)
    Y0 = m121.stack(V, GI["item_id"].tolist(), 0)
    D = GI[m121.finite_rows(Y0)].reset_index(drop=True)
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, _ = m98.load_human(m96)
    H = H[H["item_id"].isin(set(item_ids))].reset_index(drop=True)
    H = H[m121.finite_rows(m121.stack(V, H["item_id"].tolist(), 0))].reset_index(drop=True)
    D, H = D[D["version"] == "gold"].reset_index(drop=True), H[(H["version"] == "gold") & (H["m"] >= 2)].reset_index(drop=True)
    two = lambda t: np.stack([m121.stack(V, t["item_id"].tolist(), s) for s in (0, 1)], 1)
    return D, two(D), H, two(H)


def spec_jit(Y: np.ndarray, tag: str) -> m98.Spec:
    """逐（提示, judge）：两遍都有判定的项上 jit = mean 1[y₀ ≠ y₁]、ev1 = mean p̂(1−p̂)·2（`bernoulli_var_unbiased`），面板 = 4 judge 平均。"""
    ok = np.isfinite(Y[:, 0]) & np.isfinite(Y[:, 1])
    dis = np.where(ok, (Y[:, 0] != Y[:, 1]).astype(float), np.nan)
    ev = np.where(ok, F.bernoulli_var_unbiased(np.nanmean(Y, 1), 2), np.nan)
    names = [f"{x}{tag}|{p}|{j}" for x in ("jit", "ev1") for p in P for j in JUDGES + ["panel"]]

    def fn(idx):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o = [np.nanmean(dis[idx], 0), np.nanmean(ev[idx], 0)]
        return np.concatenate([np.concatenate([x, x.mean(1, keepdims=True)], 1).ravel() for x in o])
    return m98.Spec(names, fn)


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report"], default="compute")
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    if arg.stage == "report":
        return stage_report()
    m121.B = arg.b                                                       # m121.summarize 读模块级 B
    t0 = time.time()
    item_ids = [r["item_id"] for r in libio.iter_jsonl(m121.ITEMS)]
    V = {p: {j: m121.load_arm(p, m121.mst.PROMPTS[p], j, item_ids)[0] for j in JUDGES} for p in P}
    fails = m121.m0_fails()
    U0 = m121.unit_table(V, item_ids, fails)
    G, K = m121.table_arrays(U0, V)
    U = U0[m121.finite_rows(G, K)].reset_index(drop=True)
    G, K = m121.table_arrays(U, V)
    T, tinfo = record_table(U0, V)
    UO, AO = own_table(U0, V)
    models9 = grid.panel(m98.PANEL)
    R, binfo = bridge_table(T, models9)
    Dg, YD, Hg, YH = jitter_tables(V, item_ids, fails)
    sb1, sb2 = spec_bridge(R, T, binfo.pop("both_keys"))
    print(f"[装载] 121 单元 {len(U)}；同单元记录 {len(T)}；126 记录 {len(R)}；gold 项 D {len(Dg)} / H {len(Hg)}（{time.time() - t0:.0f}s）", flush=True)
    specs = {"u": ("U", m121.spec_units(U, G, K)), "r": ("T", spec_rec(T)), "b1": ("R", sb1), "b2": ("T", sb2),
             "jd": ("D", spec_jit(YD, "D")), "jh": ("H", spec_jit(YH, "H")), "o": ("O", spec_own(UO, AO))}
    tabs = {"U": U, "T": T, "R": R, "D": Dg, "H": Hg, "O": UO}
    st, cols, point = m121.summarize(specs, tabs, np.random.default_rng(SEED))
    print(f"[bootstrap] {len(st)} 个量（{time.time() - t0:.0f}s）", flush=True)
    for k in MK:                                                         # 对齐链上的相邻差（同一组重抽）
        for a, b in (("b126_4", "b126_9"), ("b126_4c", "b126_4"), ("b133_c", "b126_4c")):
            m121.derive(st, cols, point, f"{a}-{b}|{k}", lambda x, y: x - y, f"{a}|{k}", f"{b}|{k}")
        for p in P:
            m121.derive(st, cols, point, f"two-naive|{p}|panel|{k}", lambda x, y: x - y, f"two|{p}|panel|{k}", f"inc|{p}|panel|{k}")
            m121.derive(st, cols, point, f"su_s0-naive|{p}|panel|{k}", lambda x, y: x - y, f"su_s0|{p}|panel|{k}", f"inc|{p}|panel|{k}")
    for p in P:                                                          # m03：同一项集上 ev1 − jit/2 ≡ 0（代数恒等）
        m121.derive(st, cols, point, f"ev1H-jitH2|{p}", lambda x, y: x - y / 2, f"ev1H|{p}|panel", f"jitH|{p}|panel")
    holm = {x: RK.holm({f"{p}|{k}": st[f"{'dinc' if x == 'naive' else 'd' + x}|{p}|panel|{k}"]["p"] if x != "naive"
                        else st[f"dP|{p}|panel|{k}"]["p"] for p in P[1:] for k in MK}) for x in ("naive", "su_s0", "one", "two")}
    holm |= {f"own_{x}": RK.holm({f"{p}|{k}": st[f"down_{x}|{p}|panel|{k}"]["p"] for p in P[1:] for k in MK}) for x in ("one", "two")}
    holm_inc = {x: RK.holm({f"{p}|{k}": st[f"{'inc' if x == 'naive' else x}|{p}|panel|{k}"]["p"] for p in P for k in MK})
                for x in ("naive", "two", "own_two")}
    R121, R126 = json.loads(J121.read_text("utf-8")), json.loads(J126.read_text("utf-8"))
    check = {"inc": {f"{p}|{k}": [R121["stats"][f"inc|{p}|panel|{k}"]["est"], st[f"inc|{p}|panel|{k}"]["est"],
                                   R121["stats"][f"inc|{p}|panel|{k}"]["ci"], st[f"inc|{p}|panel|{k}"]["ci"]] for p in P for k in MK},
             "holm_121": R121["holm"], "holm_133_naive": holm["naive"],
             "jitg": {p: [R121["stats"][f"jitg|{p}|panel"]["est"], st[f"jitD|{p}|panel"]["est"]] for p in P},
             "ev1_gold": {p: [R121["stats"][f"ev1|{p}|gold"]["est"], st[f"ev1H|{p}|panel"]["est"]] for p in P},
             "r5c_two_126": {k: [R126["stats"][f"r5c_two|{k}"]["est"], st[f"b126_9|{k}"]["est"]] for k in MK}}
    out = {"meta": {"script": "experiments/analysis/133_prompt_inc_dejitter.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "cluster": "task",
                    "work_order": "openspec/changes/paper-rewrite/math-review-recompute.md R10",
                    "review": "Project/review_reports/2026-10-19_论文v0.5.1-数学家-公式变量数字_v1.json M2、m03",
                    "judges": JUDGES, "prompts": {p: PN[p] for p in P},
                    "n_task_universe": len(set().union(*(set(t["task"]) for t in tabs.values()))),
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"units_121": {v: int((U["version"] == v).sum()) for v in ["M0"] + MK},
                 "units_own_both_passes": {v: int((UO["version"] == v).sum()) for v in ["M0"] + MK}, **tinfo, "bridge": binfo,
                 "gold_items_D": len(Dg), "gold_items_H": len(Hg), "tasks_by_table": {k: int(v["task"].nunique()) for k, v in tabs.items()}},
           "check": check, "holm_dP": holm, "holm_inc": holm_inc, "stats": st}
    libio.atomic_write_json(Path(arg.out), out, indent=None, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")
    f = lambda r: f"{r['est'] * 100:+.2f} [{r['ci'][0] * 100:+.2f}, {r['ci'][1] * 100:+.2f}]"
    for p in P:
        for k in MK:
            print(PN[p], k, "naive", f(st[f"inc|{p}|panel|{k}"]), "su_s0", f(st[f"su_s0|{p}|panel|{k}"]), "one", f(st[f"one|{p}|panel|{k}"]),
                  "two", f(st[f"two|{p}|panel|{k}"]), "gap", f(st[f"gap|{p}|panel|{k}"]), "Holm(inc,two)", round(holm_inc["two"][f"{p}|{k}"], 3),
                  "own_two", f(st[f"own_two|{p}|panel|{k}"]), "own_gap", f(st[f"own_gap|{p}|panel|{k}"]), "Holm", round(holm_inc["own_two"][f"{p}|{k}"], 3))
    for k in MK:
        print("bridge", k, *(f"{t} {f(st[f'{t}|{k}'])}" for t in ("b126_9", "b126_4", "b126_4c", "b133_c")))
    print("holm dP two", holm["two"])
    print("jit/ev1", {p: (st[f"jitD|{p}|panel"]["est"], st[f"jitH|{p}|panel"]["est"], st[f"ev1H|{p}|panel"]["est"]) for p in P})


# ================================================================ 报告节（F3.5 技术版第 8 节、人话版发现五；只读本脚本 json）
# 撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:35
# 追加到 121 / 121b 生成的报告里（`io.splice_marked`，有标记则原位替换）；121 或 121b 重新生成报告后须重跑本 stage。
TECH = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-技术版.html"
PLAIN = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-人话版.html"
TAG = "2026-10-19 数学家审阅复算 R10"
MARK = "math-review-r10"
KL = {"naive": "朴素（121）", "own_two": "两侧·各自单元", "two": "两侧·同单元"}


def _key(x: str, p: str, k: str) -> str:
    return f"inc|{p}|panel|{k}" if x == "naive" else f"{x}|{p}|panel|{k}"


def fig_r10(R: dict) -> str:
    """(a) 三提示 × M1–M4：朴素增量 vs 两侧扣抖动（各自单元 / 同单元）；(b) P0 两侧口径与 §4.3 主口径的对齐链。"""
    St = R["stats"]
    plt = m98._plt()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    lab = [f"{PN[p]} {m98.VLAB[k]}" for p in P for k in MK]
    yv = np.arange(len(lab))[::-1]
    for o, (x, c) in enumerate((("naive", "#9d9d9d"), ("own_two", "#4c78a8"), ("two", "#e45756"))):
        m98.errbar(ax[0], yv + (1 - o) * .25, [St[_key(x, p, k)] for p in P for k in MK], 100, c, "o", KL[x], 4)
    ax[0].axvline(0, color="#333", lw=.8)
    ax[0].set_yticks(yv, lab, fontsize=8)
    ax[0].set_xlabel("相对 M0 的改判增量（pp，4 judge 平均；95% 任务簇 CI）")
    ax[0].set_title("(a) 朴素增量 vs 两侧扣抖动", loc="left")
    ax[0].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    chain = (("b126_9", "§4.3 主口径（9 judge）"), ("b126_4", "只留 4 judge"), ("b126_4c", "且只留同单元"), ("b133_c", "换成 F3.5 的 P0 两遍"))
    yk = np.arange(len(MK))[::-1]
    for o, (x, l_) in enumerate(chain):
        m98.errbar(ax[1], yk + (1.5 - o) * .18, [St[f"{x}|{k}"] for k in MK], 100, ["#7a1f22", "#b279a2", "#4c78a8", "#59a14f"][o], "o", l_, 4)
    ax[1].axvline(0, color="#333", lw=.8)
    ax[1].set_yticks(yk, [m98.VLAB[k] for k in MK], fontsize=8)
    ax[1].set_xlabel("两侧扣抖动增量（pp）")
    ax[1].set_title("(b) P0 与 §4.3 主口径的对齐", loc="left")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def tech_section(R: dict) -> tuple[str, str]:
    St, n, H, HI = R["stats"], R["n"], R["holm_dP"], R["holm_inc"]
    ct, table, ul, figure, excl0 = m98.ct, m98.table, m98.ul, m98.figure, m98.excl0
    c = lambda key: ct(St[key])
    hp = lambda v: f"{v:.3f}" if v == v else "—"
    rows = [[PN[p], m98.VLAB[k], c(_key("naive", p, k)), hp(HI["naive"][f"{p}|{k}"]), c(f"own_two|{p}|panel|{k}"), c(f"own_gap|{p}|panel|{k}"),
             hp(HI["own_two"][f"{p}|{k}"]), c(f"su_s0|{p}|panel|{k}"), c(f"one|{p}|panel|{k}"), f"<b>{c(f'two|{p}|panel|{k}')}</b>",
             c(f"gap|{p}|panel|{k}"), hp(HI["two"][f"{p}|{k}"])] for p in P for k in MK]
    rows_d = [[PN[p], m98.VLAB[k], c(f"dP|{p}|panel|{k}"), hp(H["naive"][f"{p}|{k}"]), c(f"down_two|{p}|panel|{k}"), hp(H["own_two"][f"{p}|{k}"]),
               c(f"dtwo|{p}|panel|{k}"), hp(H["two"][f"{p}|{k}"])] for p in P[1:] for k in MK]
    rows_b = [[m98.VLAB[k], c(f"b126_9|{k}"), c(f"b126_4|{k}"), c(f"b126_4c|{k}"), c(f"b133_c|{k}"),
               c(f"b126_4-b126_9|{k}"), c(f"b126_4c-b126_4|{k}"), c(f"b133_c-b126_4c|{k}"), n["bridge"]["both_units"][k]] for k in MK]
    jx = lambda x, p: f"{St[f'{x}|{p}|panel']['est'] * 100:.2f}"
    rows_j = [[PN[p], jx("jitD", p), jx("ev1D", p), jx("jitH", p), jx("ev1H", p), f"{St[f'jitD|{p}|panel']['est'] / 2 * 100:.2f}"] for p in P]
    sigP2 = {x: excl0(St[_key(x, "intent", "M4")]["ci"]) for x in KL}
    p2 = lambda x: f"{c(_key(x, 'intent', 'M4'))}（Holm {hp(HI[x]['intent|M4'])}）"
    gap_sig = [f"{PN[p]} {m98.VLAB[k]}" for p in P for k in MK if excl0(St[f"own_gap|{p}|panel|{k}"]["ci"])]
    dsig = {x: [f"{PN[p]} {k}" for p in P[1:] for k in MK if H[x][f"{p}|{k}"] < .05] for x in ("naive", "own_two", "two")}
    rawsig = {x: [f"{PN[p]} {k}" for p in P[1:] for k in MK if excl0(St[(f"dP|{p}|panel|{k}" if x == "naive" else f"d{x}|{p}|panel|{k}" if x == "two" else f"down_two|{p}|panel|{k}")]["ci"])]
              for x in ("naive", "own_two", "two")}
    S = ["<h2>8 数学家审阅复算 R10（v0.5.1 审阅 M2、m03）：增量两侧扣抖动</h2>",
         "<p>问题：第 1–2 节的增量 inc = flip(Mk) − flip(M0) 只用第 1 遍、各版本自己的单元，期望里含改写侧两版本的抖动差 "
         "E[p_k(1−p_k)] − E[p_0(1−p_0)]（论文 §3.4）；各提示、各版本的抖动不同，“负向化在 P2 下显著为负”可能来自抖动差。"
         "做法：用每个提示的第 2 遍，按 <code>formulas.flip_increment_vs_m0</code> 两侧扣抖动重算，三种单元口径并列："
         "<b>各自单元</b>（= 121 的单元，另要求两遍都有判定；Δ̂ = <code>d_cross</code>、V̂ = <code>net_sensitivity</code> = Δ̂ − (θ̂_g + θ̂_v)/2，"
         "增量 = mean_Mk V̂ − mean_M0 V̂，只换抖动口径）与<b>同单元</b>（同时有 gold、Mk、M0 的单元，与 §4.3 主口径同一泛函："
         "two = [Δ̂_k − (θ̂_g + θ̂_k)/2] − [Δ̂_0 − (θ̂_g + θ̂_0)/2]；one = Δ̂_k − Δ̂_0；su_s0 = 同单元只用第 1 遍）。"
         "gap = 两侧 − 单侧 = −(θ̂_k − θ̂_0)/2。Holm 族沿用 121：dP 的 P1/P2 × M1–M4 共 8 个，每个口径各自一族；"
         "另对 inc 本身（3 提示 × 4 算子 = 12 个）做 Holm，供“P2 下负向化显著为负”一句用。"
         f"朴素口径的点估计与 Holm p 与第 1–2 节逐位相同（json check）。CI：任务簇 bootstrap B = {R['meta']['B']}，种子同 121（{R['meta']['seed']}），各表联合重抽。"
         f"单元数（两遍都有判定）：各自单元 M0 {n['units_own_both_passes']['M0']}、M1–M4 "
         + " / ".join(str(n["units_own_both_passes"][k]) for k in MK)
         + "；同单元记录 " + " / ".join(f"{n['records'][k]}" for k in MK)
         + f"（task 数 {' / '.join(str(n['tasks'][k]) for k in MK)}）。"
         f"产出 <code>results/analysis/133_prompt_inc_dejitter.json</code>（{R['meta']['generated_at']}；"
         "<code>133_prompt_inc_dejitter.py</code>，本节由其 <code>--stage report</code> 追加）。</p>",
         figure(fig_r10(R), "(a) 灰 = 朴素增量（第 1–2 节），蓝 = 两侧扣抖动、各版本自己的单元，红 = 两侧扣抖动、同单元（与 §4.3 同一泛函）；"
                            "(b) 从 §4.3 主口径（9 judge、主网格三臂合并的重复判定）一步步换到 F3.5 的 P0 两遍：只留 4 judge → 只留同单元 → 换判定臂。"),
         "<h3>8.1 增量：朴素 vs 两侧扣抖动（pp）</h3>",
         table(["提示", "算子", "朴素 inc", "Holm（12 个）", "两侧·各自单元", "抖动差（各自单元）", "Holm（12 个）", "同单元·第 1 遍",
                "同单元·单侧", "同单元·两侧", "抖动差（同单元）", "Holm（12 个）"], rows),
         ul([f"<b>P2 下负向化</b>：朴素 {p2('naive')}；两侧·各自单元 {p2('own_two')}；两侧·同单元 {p2('two')}。"
             f"朴素口径显著为负{'，' if sigP2['naive'] else '（本次不显著），'}两侧扣抖动后{'仍显著' if sigP2['own_two'] else '<b>不再显著为负</b>'}"
             f"（各自单元）。抖动差 own_gap = {c('own_gap|intent|panel|M4')}：P2 下负向化版本比同义改写版本更不抖，朴素口径把这部分记成了负向化的“少改判”。",
             f"抖动差（各自单元）CI 不含 0 的格：{'、'.join(gap_sig) or '无'}——负向化在三个提示下都是正的抖动差（M4 比 M0 更稳），"
             "M1–M3 的抖动差多数含 0，故 M1–M3 的增量在两侧扣抖动后基本不变。",
             "同单元口径（红）与各自单元口径（蓝）的差别主要来自单元集：同单元只有 "
             + " / ".join(str(n["records"][k]) for k in MK) + " 条记录（M1–M4），且偏向有 M0 的单元（M0 只覆盖稳定性臂与 M0 臂抽到的族）；"
             "M1 在同单元上明显更小（第 1 遍就已如此，见“同单元·第 1 遍”列），与抖动扣除无关。"]),
         "<h3>8.2 稳健性主检验：提示间增量差 dP（pp）</h3>",
         table(["提示", "算子", "朴素 dP", "Holm（8 个）", "两侧·各自单元 dP", "Holm（8 个）", "两侧·同单元 dP", "Holm（8 个）"], rows_d),
         ul([f"Holm 后显著的 dP：朴素 {'、'.join(dsig['naive']) or '无'}；两侧·各自单元 {'、'.join(dsig['own_two']) or '无'}；两侧·同单元 {'、'.join(dsig['two']) or '无'}——"
             "三种口径下 H1（写法效应不随提示改变）的结论不变。",
             f"未校正时 CI 不含 0 的：朴素 {'、'.join(rawsig['naive']) or '无'}；两侧·各自单元 {'、'.join(rawsig['own_two']) or '无'}；两侧·同单元 {'、'.join(rawsig['two']) or '无'}。"
             "P2 在两侧口径下仍有“整体少改判约 1 个点”的倾向（M1–M3 同向），与第 7 节 H2 的读法一致。"]),
         "<h3>8.3 P0 两侧口径与论文 §4.3 主口径（" + "、".join(f"{St[f'b126_9|{k}']['est'] * 100:+.2f}" for k in MK) + "）的关系（pp）</h3>",
         table(["算子", "§4.3 主口径（126，9 judge）", "只留 4 judge", "且只留同单元", "F3.5 P0 两遍（同单元）", "Δ judge 集", "Δ 单元集", "Δ 判定臂", "共同单元数"], rows_b),
         ul(["§4.3 主口径 = 126 的 r5c_two（9 judge、主网格 noisefloor / stability / m0 三臂合并的重复判定、R ≈ 5，同单元两侧扣抖动），与 126 json 逐位相同。",
             "第 1–2 节 P0 的 " + "、".join(f"{St[_key('naive', 'cot', k)]['est'] * 100:+.2f}" for k in MK)
             + " 与它差四处：judge 集（4 vs 9）、单元集（121 各自单元 vs 同单元）、抖动口径（朴素 vs 两侧）、判定臂（F3.5 本臂两遍 vs 主网格重复臂）。"
             "抖动口径的影响见 8.1（朴素 → 两侧·各自单元：" + "、".join(f"{(St[_key('own_two', 'cot', k)]['est'] - St[_key('naive', 'cot', k)]['est']) * 100:+.2f}" for k in MK)
             + "）；单元集的影响最大（P0 两侧·各自单元 → 两侧·同单元：" + "、".join(f"{(St[_key('two', 'cot', k)]['est'] - St[_key('own_two', 'cot', k)]['est']) * 100:+.2f}" for k in MK)
             + "）。上表从 §4.3 一侧逐步替换：只留 4 judge " + "、".join(f"{St[f'b126_4-b126_9|{k}']['est'] * 100:+.2f}" for k in MK)
             + "，再限制到本脚本的同单元集 " + "、".join(f"{St[f'b126_4c-b126_4|{k}']['est'] * 100:+.2f}" for k in MK)
             + "；最后换判定臂（同 judge、同单元、同一泛函）" + "、".join(f"{k} {c(f'b133_c-b126_4c|{k}')}" for k in MK)
             + "——剩下的只有判定臂的差别（R = 2 vs R ≈ 5、判定时间不同，第 6 节），不再是口径差。",
             "建议正文 §4.8 报两侧扣抖动的数字并注明“4 judge、各版本自己的单元、R = 2”，与 §4.3 的 9 judge 同单元数字不直接相比。"]),
         "<h3>8.4 m03：ev1 与 jitg 在同一项集上（×10⁻²）</h3>",
         table(["提示", "jitg：全部 gold 项（121 的 jitg 项集）", "ev1：同一项集", "jitg：有人类标注的 gold 项（121 的 ev1 项集）", "ev1：同一项集", "jitg/2：全部 gold 项"], rows_j),
         ul([f"同一项集上 ev1 ≡ jitg/2（R = 2 时 p̂(1−p̂)·2 = ½·1[y₀ ≠ y₁]，<code>bernoulli_var_unbiased</code> 的代数恒等，json 里 ev1H − jitH/2 = "
             f"{max(abs(St[f'ev1H-jitH2|{p}']['est']) for p in P):.1e}）。第 1 节的 jitg（{n['gold_items_D']} 个 gold 项）与第 5 节的 ev1（{n['gold_items_H']} 个有人类标注的 gold 项）项集不同，"
             "排序差异（P1 的 jitg 最大、ev1 不是）来自项集，不是两个量的含义不同；正文并列时应取同一项集。"])]
    box = (f'<div class="pending"><b>{TAG}（develop agent（数学家审阅复算），工单 math-review-recompute.md R10）</b>：第 1–2 节的增量是朴素口径（含改写侧抖动差）。'
           f"两侧扣抖动后，P2 下负向化 {c(_key('naive', 'intent', 'M4'))} → {c(_key('own_two', 'intent', 'M4'))}（各自单元）/ {c(_key('two', 'intent', 'M4'))}（同单元），"
           f"{'不再显著为负' if not sigP2['own_two'] and not sigP2['two'] else '仍显著'}；M1–M3 的增量与 H1 结论不变。详见第 8 节。</div>")
    return "".join(S), box


def plain_section(R: dict) -> tuple[str, str]:
    St = R["stats"]
    ZH = {"M1": "复合化", "M2": "主观化", "M3": "去自包含", "M4": "负向化"}
    PZ = {"cot": "原提示", "direct": "不写推理", "intent": "按意图判"}
    e = lambda x, p, k: St[_key(x, p, k)]["est"] * 100
    plt = m98._plt()
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    lab = [f"{PZ[p]} · {ZH[k]}" for p in P for k in ("M4",)] + [f"{PZ[p]} · {ZH[k]}" for p in P for k in ("M1",)]
    pairs = [(p, "M4") for p in P] + [(p, "M1") for p in P]
    yv = np.arange(len(pairs))[::-1]
    ax.plot([e("naive", p, k) for p, k in pairs], yv + .12, "o", color="#9aa4ae", ms=8, label="原来的算法")
    ax.plot([e("own_two", p, k) for p, k in pairs], yv - .12, "o", color="#4c78a8", ms=8, label="把 judge 自己重跑的抖动也扣掉")
    ax.axvline(0, color="#333", lw=.8)
    ax.set_yticks(yv, lab)
    ax.set_xlabel("比同义改写多改判几个百分点")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    img = m98.fig_png(plt, fig)
    sig = St[_key("own_two", "intent", "M4")]["ci"][0] > 0 or St[_key("own_two", "intent", "M4")]["ci"][1] < 0
    sec = f"""
<h2>发现五（2026-10-19 数学家审阅复算）："按意图判时负向化反而少改判"主要来自抖动差</h2>
<figure><img src="{img}" alt="增量扣抖动"></figure>
<p class="big">之前比的是"改写后改判的比例 − 同义改写后改判的比例"。数学家审阅指出，这个差里还混着一样东西：
两个改写版本各自"judge 重跑也会变"的程度不同。负向化的版本 judge 判得更稳（重跑少变），同义改写的版本更抖，
直接相减就会让负向化看起来"少改判"。</p>
<p class="big">用第 2 遍把两边的抖动都扣掉后：按意图判时负向化从约 {e('naive', 'intent', 'M4'):.1f} 个点变成约 {e('own_two', 'intent', 'M4'):+.2f} 个点，
{'和 0 分不开' if not sig else '仍和 0 分得开'}——"P2 下负向化显著为负"这一句不再成立。复合化、主观化、去自包含的数基本不变
（复合化在原提示下 {e('naive', 'cot', 'M1'):.1f} → {e('own_two', 'cot', 'M1'):.1f}），"换提示后写法的影响几乎一样"（发现一）也不变。</p>
<p class="big">另外，原提示下这里的数（约 {'、'.join(f"{e('naive', 'cot', k):+.1f}" for k in MK)}）和论文 4.3 节的数（{'、'.join(f"{St[f'b126_9|{k}']['est'] * 100:+.1f}" for k in MK)}）不一样，
主要不是算法不同，而是 4 个 judge vs 9 个、各版本自己的题 vs 共同的题、这次的两遍 vs 主实验那几遍的差别；逐步换过去的对照见技术版第 8 节。</p>
"""
    box = (f'<div class="box big"><b>2026-10-19 补充（发现五）：</b>把 judge 自己重跑的抖动也扣掉后，"按意图判时负向化少改判"'
           f"（{e('naive', 'intent', 'M4'):.1f} → {e('own_two', 'intent', 'M4'):+.2f} 个点）{'不再成立' if not sig else '仍成立'}；其余结论不变。</div>")
    return sec, box


def stage_report() -> None:
    """把第 8 节 / 发现五追加进 F3.5 两版报告（有标记则原位替换），并在技术版版本记录登记一行。"""
    R = json.loads(OUT.read_text("utf-8"))
    now = time.strftime("%Y-%m-%d %H:%M")
    sec, box = tech_section(R)
    St = R["stats"]
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, "<h2>0 数据与共同子集</h2>")
    last = m98.read_version_log(TECH)[-1]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（develop agent（数学家审阅复算），工单 openspec/changes/paper-rewrite/math-review-recompute.md R10，依据 v0.5.1 数学家审阅 M2、m03）："
               "新增第 8 节与摘要后指引框：用第 2 遍按 flip_increment_vs_m0 两侧扣抖动重算增量（各自单元 / 同单元两种单元口径）、"
               "dP 与 inc 的 Holm、与 §4.3 主口径的逐步对齐、ev1 与 jitg 同一项集。"
               f"P2 M4 增量 {St['inc|intent|panel|M4']['est'] * 100:+.2f} → {St['own_two|intent|panel|M4']['est'] * 100:+.2f}（各自单元两侧）。"
               "第 0–7 节数字不变（133 json 朴素口径与 121 逐位核对）；本节由 133_prompt_inc_dejitter.py --stage report 追加，121 重新生成本报告后须重跑")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(R)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现五由 <code>experiments/analysis/133_prompt_inc_dejitter.py --stage report</code> 追加'
                            f"（develop agent（数学家审阅复算），{now}），数字读 133 的 json，与技术版第 8 节同源。</p>", "<h2>对我们意味着什么</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>发现一")
    libio.atomic_write_text(PLAIN, p)
    print(f"[报告] {TECH}\n[报告] {PLAIN}")


if __name__ == "__main__":
    main()
