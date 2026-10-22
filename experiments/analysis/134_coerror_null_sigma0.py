#!/usr/bin/env python3
"""数学家复审复算 R11（v0.6 复审 NB1）：全票项上“judge 没有共享偏差”的正确零点（σ²_η = 0 面板）。

撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:20
工单：openspec/changes/paper-rewrite/math-review-r2-recompute.md R11。只用已有数据，不新增判定。

理论（先写进报告第 12.1 节）：全票项按 q̂ 选出，给定全票时人类总体倾向 q 仍有后验离散，r = q̂ − q ≠ 0。
σ²_η = 0 面板（p_j = q + μ_j + ξ_j，ξ 跨 judge 独立；给定项 judge 条件独立、与人类票独立）在全票项上：
    E[σ̂²_η | 全票] = E[r² | 全票] − (E[r | 全票])²                         `identifiability.sigma0_eta_null`
    E[同错 | 全票] = E[u² | 全票]，u = |o − q|（μ = 0：N1）                 `identifiability.sigma0_coerror_null` null_q
                     u2 − s(μ_a+μ_b)u1 + μ_aμ_b（μ 由格内边际校准：N2）     同上 null_mu（`shift_calibrate`）
R8 的零模型（131，judge 相对真多数的错误率 g 在格内恒定）把 judge 判定当作只依赖 1{q > ½}，不含 p_j = q 的面板。
做法：
    sim     仿真核对：逐版本用实测的项、票数 m、judge 缺失结构与 EB 先验（Beta(α, β)，`formulas.beta_binomial_fit`）生成
            σ²_η = 0 面板（y ~ Bern(q)），跑与实测相同的估计流程（先验在仿真数据上重拟合），N_SIM 次：全票项 σ̂²_η 与零点、
            原比值（122 ceu_ratio 口径）/ R8 EB 比值 / N1、N2 比值，以及 K = 1、9 的多数票一致率。
    real    实测（与 122/131/132 同一批行）：逐版本、全部版本合并、去掉复合化的合并（n10）：同错对 N1 / N2 / R8 EB / R8 LP
            （z196 与锐集 z0 两种上端点）的倍数，全票项 σ̂²_η − 零点；g < 0 被截的格数（n1）；K = 1 → 9 judge 多数票相对人类
            多数的一致率（全部项 / 全票项，9 judge 齐全项）与 σ²_η = 0 面板（N1、N2）的预期提升（`sigma0_majority_agreement`）。
    lp      N1 零点的 LP 区间（`sigma0_unan_bounds`）：锐识别集（逐 k 容差 1e-4，同 122 的 z0）与逐 k 放宽 1.96·SE 的集合
            （不是识别集）；比值 / 超出量的识别集与“锐集 × bootstrap”外包区间（不在放宽集上叠 bootstrap）。
CI：任务簇 bootstrap B = 2000、种子 20261019（同 122/131/132）；簇全集固定为 data/items.jsonl 的全部 task（排序后，
`stats.joint_cluster_bootstrap(universe=...)`，n8）——与本表的簇集相同，故与缺省口径逐位一致。
产出：results/analysis/134_coerror_null_sigma0.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/134_coerror_null_sigma0.py [--b 2000] [--n-sim 200]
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
from lib import formulas as F, identifiability as I, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m122 = _load("m122", "experiments/analysis/122_binarization_floor.py")
m100 = _load("m100", "experiments/analysis/100_four_layer.py")
m98 = m122.m98
OUT = REPO / "results/analysis/134_coerror_null_sigma0.json"
J122 = REPO / "results/analysis/122_binarization_floor.json"
ITEMS = REPO / "data/items.jsonl"
AUTHOR = "develop agent（数学家复审复算）"
HV = m122.HV
B, SEED = m122.B, m122.SEED
N_SIM = 200
KODD = m100.KODD
GROUPS = {"all": HV, "noM1": [v for v in HV if v != "M1"]}
N_NODES = 200                       # N2 多数票一致率的后验求积节点（bootstrap 内）


def task_universe() -> list:
    """n8：固定簇全集 = 全部判定项的 task（排序）。"""
    return libio.task_universe(ITEMS)


def lp_bounds(J: pd.DataFrame) -> dict:
    """逐版本 m = 5 项的票数分布 → N1 零点（E[u²|全票]、Var(r|全票)）的锐集与放宽集（同 122 的 z0 / z196 口径）。"""
    H = J.drop_duplicates("item_id")
    out = {}
    for v in HV:
        h5 = H[(H["version"] == v) & (H["m"] == 5)]
        P, se = I.vote_dist_tol(h5["k"].to_numpy(int))
        out[v] = {"z0": I.sigma0_unan_bounds(P, tol=1e-4), "z196": I.sigma0_unan_bounds(P, tol=se), "n_m5": int(len(h5))}
    return out


# ================================================================ 实测统计量（全票项同错与 σ̂²_η）
STAT = ("coerr", "null_indep", "null_eb", "null_lp", "null_lp0", "null_q", "null_mu", "ratio_indep", "ratio_eb", "ratio_lp",
        "ratio_lp0", "ratio_q", "ratio_mu", "excess_q", "excess_mu", "u1", "u2", "mu", "f", "mis_eb", "clip_eb", "clip_lp",
        "clip_lp0", "uncal_mu", "eta", "eta0", "eta_ex", "n_items")


def _coerr_block(e, it, cell, pm, mis, sg, lp196, lp0) -> dict:
    n1 = I.sigma0_coerror_null(e, it, cell, pm["u1"], pm["u2"], sign=sg)
    r8 = I.coerror_truth_null(e, it, cell, mis)
    l1 = I.coerror_truth_null(e, it, cell, lp196)
    ok0 = np.isfinite(lp0)                          # 锐集不可行的版本（去自包含）不进 LP z0 比值；合并组即“可行版本合并”
    l0 = I.coerror_truth_null(e[ok0], it[ok0], cell[ok0], lp0[ok0]) if ok0.any() else None
    nan = float("nan")
    return {"coerr": n1["coerr"], "null_indep": r8["null_indep"], "null_eb": r8["null_truth"], "null_lp": l1["null_truth"],
            "null_lp0": l0["null_truth"] if l0 else nan, "null_q": n1["null_q"], "null_mu": n1["null_mu"],
            "ratio_indep": r8["ratio_indep"], "ratio_eb": r8["ratio_truth"], "ratio_lp": l1["ratio_truth"],
            "ratio_lp0": l0["ratio_truth"] if l0 else nan, "ratio_q": n1["ratio_q"], "ratio_mu": n1["ratio_mu"],
            "excess_q": n1["excess_q"], "excess_mu": n1["excess_mu"], "u1": n1["u1_mean"], "u2": n1["u2_mean"],
            "mu": n1["mu_mean"], "f": n1["f_mean"], "mis_eb": r8["mis_mean"], "clip_eb": r8["n_cells_clipped"],
            "clip_lp": l1["n_cells_clipped"], "clip_lp0": l0["n_cells_clipped"] if l0 else nan,
            "uncal_mu": n1["n_cells_uncal"], "n_items": n1["n_items"]}


def make_fn(J: pd.DataFrame, models: list, lp_hi: dict):
    """→ (names, fn(idx))：逐版本与合并组（all、noM1）的全票项同错（N1 / N2 / R8 EB / R8 LP z196 / z0）与 σ̂²_η − 零点。"""
    vi = J["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    y, q, k, m = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    err = 1.0 - F.majority_agreement(y, q)
    sg = 2.0 * I.majority_oracle_votes(q) - 1.0
    unan = I.unanimous_mask(k, m)
    nJ = len(models)
    names = [f"{s}|{v}" for v in HV + list(GROUPS) for s in STAT]
    names += [f"{s}|{v}" for v in HV for s in ("eta0_allitems", "alpha", "beta")]

    def fn(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        out, keep = {}, {}
        for c, v in enumerate(HV):
            sv = vi[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            kk, mm = k[idx][sv][first], m[idx][sv][first]
            al, be = F.beta_binomial_fit(kk.astype(int), mm.astype(int))
            su = sv & unan[idx]
            R = idx[su]
            pm = I.posterior_ref_moments(k[R], m[R], al, be)
            mis = I.majority_mismatch_prob(k[R], m[R], al, be)
            l196, l0 = np.full(len(R), lp_hi[v]["z196"]), np.full(len(R), lp_hi[v]["z0"])
            blk = _coerr_block(err[R], it[su], mi[R], pm, mis, sg[R], l196, l0)
            eta = F.shared_item_var(y[R] - q[R], it[su], mi[R], np.zeros(len(R)))["sigma2_eta"]
            _, fi, cnt = np.unique(it[su], return_index=True, return_counts=True)
            ok = cnt >= 2
            z = I.sigma0_eta_null(k[R][fi][ok], m[R][fi][ok], al, be)
            out |= {f"{s}|{v}": x for s, x in blk.items()}
            out |= {f"eta|{v}": eta, f"eta0|{v}": z["eta0"], f"eta_ex|{v}": eta - z["eta0"],
                    f"eta0_allitems|{v}": I.sigma0_eta_null(kk, mm, al, be)["eta0"], f"alpha|{v}": al, f"beta|{v}": be}
            keep[v] = dict(e=err[R], it=it[su], cell=c * nJ + mi[R], u1=pm["u1"], u2=pm["u2"], mis=mis, sg=sg[R],
                           l196=l196, l0=l0, d=y[R] - q[R], eta0=z["eta0"], n=int(ok.sum()))
        for g, vs in GROUPS.items():
            cat = lambda key: np.concatenate([keep[v][key] for v in vs])
            pm = {"u1": cat("u1"), "u2": cat("u2")}
            blk = _coerr_block(cat("e"), cat("it"), cat("cell"), pm, cat("mis"), cat("sg"), cat("l196"), cat("l0"))
            eta = F.shared_item_var(cat("d"), cat("it"), cat("cell"), np.zeros(len(cat("d"))))["sigma2_eta"]
            w = np.array([keep[v]["n"] for v in vs], float)
            e0 = float(np.sum(w * np.array([keep[v]["eta0"] for v in vs])) / w.sum())      # 版本内去均值 ⇒ 项数加权
            out |= {f"{s}|{g}": x for s, x in blk.items()}
            out |= {f"eta|{g}": eta, f"eta0|{g}": e0, f"eta_ex|{g}": eta - e0}
        return np.array([out[nm] for nm in names], float)
    return names, fn


# ================================================================ “投票消不掉”：K 个 judge 多数票的一致率 vs σ²_η = 0 面板
ENS_K = (1, 9)
SUBS = ("all", "unan")


def make_ens_fn(E: pd.DataFrame, nJ: int):
    """→ (names, fn(idx))。E：9 judge 齐全、m ≥ 2 的项级宽表（`100.ensemble_table`）。逐版本 / 合并（项数加权）、全部项 / 全票项：
    实测 K = 1, 3, …, 9 多数票与人类样本多数的一致率（`formulas.ensemble_majority_agreement`，子集同 100 `judge_subsets`），
    σ²_η = 0 面板的预期：N1（p = q）与 N2（p = q + μ_j，μ_j 在同一项集上按 judge 边际校准，`shift_calibrate`）（`sigma0_majority_agreement`），
    以及提升 A(9) − A(1) 的实测 − 预期。先验在该版本的 E 项上现拟合（E ⊂ 主表，9 judge 齐全）。"""
    vi = E["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    subs = {K: m100.judge_subsets(nJ, K) for K in KODD}
    vs_ = HV + ["pool"]
    names = [f"ens_obs|{s}|{v}|{K}" for s in SUBS for v in vs_ for K in KODD]
    names += [f"ens_{x}|{s}|{v}|{K}" for x in ("n1", "n2") for s in SUBS for v in vs_ for K in ENS_K]
    names += [f"gain_{x}|{s}|{v}" for x in ("obs", "n1", "n2") for s in SUBS for v in vs_]
    names += [f"dgain_{x}|{s}|{v}" for x in ("n1", "n2") for s in SUBS for v in vs_]
    names += [f"keep_{x}|{s}|{v}" for x in ("obs", "n1", "n2") for s in SUBS for v in vs_]   # (1 − A9)/(1 − A1)：投票后剩下的错误份额
    names += [f"n|{s}|{v}" for s in SUBS for v in vs_]

    def fn(idx):
        o = {}
        acc = {s: [] for s in SUBS}
        for c, v in enumerate(HV):
            r = idx[vi[idx] == c]
            al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
            for s in SUBS:
                rr = r[un[r]] if s == "unan" else r
                if len(rr) < 2:
                    continue
                obs = {K: float(F.ensemble_majority_agreement(Y[rr], q[rr], subs[K]).mean()) for K in KODD}
                pm = I.posterior_ref_moments(k[rr], m[rr], al, be)
                err = (1.0 - F.majority_agreement(Y[rr], q[rr][:, None])).ravel()
                cell = np.tile(np.arange(nJ), len(rr))
                sg = np.repeat(2.0 * I.majority_oracle_votes(q[rr]) - 1.0, nJ)
                mu = I.shift_calibrate(err, cell, np.repeat(pm["u1"], nJ), sg)[0][:nJ]
                n1 = {K: float(I.sigma0_majority_agreement(k[rr], m[rr], al, be, K).mean()) for K in ENS_K}
                n2 = {9: float(I.sigma0_majority_agreement(k[rr], m[rr], al, be, 9, shift=mu, n_nodes=N_NODES).mean()),
                      1: float(np.mean([I.sigma0_majority_agreement(k[rr], m[rr], al, be, 1, shift=mu[j:j + 1], n_nodes=N_NODES).mean()
                                        for j in range(nJ)]))}
                acc[s].append((len(rr), obs, n1, n2))
                o |= {f"ens_obs|{s}|{v}|{K}": obs[K] for K in KODD}
                o |= {f"ens_n1|{s}|{v}|{K}": n1[K] for K in ENS_K} | {f"ens_n2|{s}|{v}|{K}": n2[K] for K in ENS_K}
                o[f"n|{s}|{v}"] = len(rr)
        for s in SUBS:                                              # 合并：各版本项数加权
            w = np.array([a[0] for a in acc[s]], float)
            for x, ix, Ks in (("obs", 1, KODD), ("n1", 2, ENS_K), ("n2", 3, ENS_K)):
                for K in Ks:
                    o[f"ens_{x}|{s}|pool|{K}"] = float(np.sum(w * np.array([a[ix][K] for a in acc[s]])) / w.sum())
            o[f"n|{s}|pool"] = float(w.sum())
            for v in vs_:
                for x in ("obs", "n1", "n2"):
                    o[f"gain_{x}|{s}|{v}"] = o.get(f"ens_{x}|{s}|{v}|9", np.nan) - o.get(f"ens_{x}|{s}|{v}|1", np.nan)
                    o[f"keep_{x}|{s}|{v}"] = (1 - o.get(f"ens_{x}|{s}|{v}|9", np.nan)) / (1 - o.get(f"ens_{x}|{s}|{v}|1", np.nan))
                for x in ("n1", "n2"):
                    o[f"dgain_{x}|{s}|{v}"] = o[f"gain_obs|{s}|{v}"] - o[f"gain_{x}|{s}|{v}"]
        return np.array([o.get(nm, np.nan) for nm in names], float)
    return names, fn


# ================================================================ 仿真：σ²_η = 0 面板（p_j = q）
def simulate_sigma0(J: pd.DataFrame, AB: dict, rng) -> pd.DataFrame:
    """同一批行（项、m、judge 缺失结构不变），逐版本 q_i ~ Beta(α_v, β_v)（实测 EB 先验），k_i ~ Binom(m_i, q_i)
    （平票重抽，与实测剔除平票同口径），y_ij ~ Bern(q_i)：给定项 judge 条件独立、与票独立、σ²_η = 0。"""
    T = J[["model", "item_id", "task", "version", "m"]].copy()
    H = T.drop_duplicates("item_id")[["item_id", "version", "m"]].reset_index(drop=True)
    qv = np.empty(len(H))
    for v in HV:
        s = (H["version"] == v).to_numpy()
        qv[s] = rng.beta(*AB[v], s.sum())
    mm = H["m"].to_numpy(float)
    kk = rng.binomial(mm.astype(int), qv).astype(float)
    tie = 2 * kk == mm
    while tie.any():
        kk[tie] = rng.binomial(mm[tie].astype(int), qv[tie])
        tie = 2 * kk == mm
    H = H.assign(k=kk, q=kk / mm, qtrue=qv)
    T = T.merge(H[["item_id", "k", "q", "qtrue"]], on="item_id", how="left")
    T["y"] = (rng.random(len(T)) < T["qtrue"].to_numpy()).astype(float)
    return T


SIM_KEYS = [f"{s}|{v}" for v in HV + list(GROUPS) for s in ("ratio_indep", "ratio_eb", "ratio_q", "ratio_mu", "eta", "eta0",
                                                              "eta_ex", "coerr", "null_q")]
SIM_ENS = [f"{x}|{s}|{v}" for v in HV + ["pool"] for s in SUBS for x in ("gain_obs", "gain_n1", "dgain_n1", "dgain_n2",
                                                                            "keep_obs", "keep_n1")]


def run_sim(J: pd.DataFrame, models: list, lp_hi: dict, AB: dict, n_sim: int, rng) -> dict:
    """σ²_η = 0 面板的 n_sim 份仿真，每份跑与实测相同的 fn（先验在仿真数据上重拟合）→ 每个量的均值、2.5/97.5% 与“实测在仿真分布中的百分位”。"""
    draws = {k: [] for k in SIM_KEYS + SIM_ENS}
    for t in range(n_sim):
        T = simulate_sigma0(J, AB, rng)
        nm, fn = make_fn(T, models, lp_hi)
        v = dict(zip(nm, fn(np.arange(len(T)))))
        E = m100.ensemble_table(T, models)
        ne, fe = make_ens_fn(E, len(models))
        v |= dict(zip(ne, fe(np.arange(len(E)))))
        for k in draws:
            draws[k].append(v[k])
        if (t + 1) % 20 == 0:
            print(f"    [仿真] {t + 1}/{n_sim}", flush=True)
    out = {}
    for k, a in draws.items():
        a = np.asarray(a, float)
        out[k] = {"mean": float(np.nanmean(a)), "sd": float(np.nanstd(a, ddof=1)), "q025": float(np.nanpercentile(a, 2.5)),
                  "q975": float(np.nanpercentile(a, 97.5)), "n": int(np.isfinite(a).sum())}
    return out, {k: np.asarray(a, float) for k, a in draws.items()}


# ================================================================ LP（N1 零点的锐集 / 放宽集）
def lp_block(res: dict, lpb: dict, n_unan: dict) -> dict:
    """N1 零点（E[u²|全票]）与 σ̂²_η 零点（Var(r|全票)）的 LP 区间 → 同错倍数与 σ̂²_η 超出量的识别集，
    以及只在锐集（z0）上叠 bootstrap 的外包区间 [CI_lo / hi, CI_hi / lo]、[CI_lo − hi, CI_hi − lo]。
    合并组：各版本区间按全票项数加权相加（版本间无联合约束，偏保守）；含不可行版本时只在可行版本上合并并注明。"""
    out = {}
    for v in HV + list(GROUPS):
        vs = GROUPS.get(v, [v])
        co, et = res[f"coerr|{v}"], res[f"eta|{v}"]
        o = {}
        for z in ("z0", "z196"):
            ok = [x for x in vs if lpb[x][z]["feasible"]]
            if not ok:
                o[z] = None
                continue
            w = np.array([n_unan[x] for x in ok], float)
            agg = lambda key, e: float(np.sum(w * np.array([lpb[x][z][key][e] for x in ok])) / w.sum())
            r2, var = [agg("r2", 0), agg("r2", 1)], [agg("var", 0), agg("var", 1)]
            o[z] = {"null_q": r2, "eta0": var, "versions": ok, "excluded": [x for x in vs if x not in ok],
                    "ratio_ident": [co["est"] / r2[1], co["est"] / r2[0]], "eta_ex_ident": [et["est"] - var[1], et["est"] - var[0]]}
            if z == "z0":                                           # 锐集 × bootstrap（不在放宽集上叠）
                o[z] |= {"ratio_outer": [co["ci"][0] / r2[1], co["ci"][1] / r2[0]],
                         "eta_ex_outer": [et["ci"][0] - var[1], et["ci"][1] - var[0]]}
        out[v] = o
    return out


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    t0 = time.time()
    J, models, hinfo = m122.load()
    R122 = json.loads(J122.read_text("utf-8"))
    TM = R122["true_majority"]
    nan = float("nan")
    lp_hi = {v: {"z196": (TM[v]["lp_unan_z196"] or [nan, nan])[1], "z0": (TM[v]["lp_unan_z0"] or [nan, nan])[1]} for v in HV}
    lpb = lp_bounds(J)
    E = m100.ensemble_table(J, models)
    names, fn = make_fn(J, models, lp_hi)
    ne, fe = make_ens_fn(E, len(models))
    point = dict(zip(names, fn(np.arange(len(J))))) | dict(zip(ne, fe(np.arange(len(E)))))
    uni = task_universe()
    print(f"[装载] {len(J)} 行、{J['item_id'].nunique()} 项；合议表 {len(E)} 项；簇全集 {len(uni)}；点估计 {time.time() - t0:.0f}s", flush=True)
    AB = {v: (point[f"alpha|{v}"], point[f"beta|{v}"]) for v in HV}
    sim, sdraws = run_sim(J, models, lp_hi, AB, arg.n_sim, np.random.default_rng(SEED + 7))
    for k_, a in sdraws.items():                                    # 实测在 σ²_η = 0 仿真分布中的位置（`null_percentile`）
        sim[k_]["obs"] = float(point[k_])
        sim[k_] |= {f"obs_{x}": y for x, y in I.null_percentile(point[k_], a).items()}
    print(f"[仿真] {arg.n_sim} 份（{time.time() - t0:.0f}s）；bootstrap B = {arg.b}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"J": J["task"].tolist(), "E": E["task"].tolist()},
                                       {"x": ("J", fn), "e": ("E", fe)}, b=arg.b, rng=np.random.default_rng(SEED), universe=uni)
    cols = {nm: dr["x"][:, c] for c, nm in enumerate(names)} | {nm: dr["e"][:, c] for c, nm in enumerate(ne)}
    res = {}
    for nm, c in cols.items():
        lo, hi = S.percentile_ci(c)
        res[nm] = {"est": float(point[nm]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(c), "n_valid": int(np.isfinite(c).sum()),
                   "max": float(np.nanmax(c)) if np.isfinite(c).any() else float("nan")}
    for v in HV + list(GROUPS):
        for x in ("indep", "eb", "lp", "lp0", "q", "mu"):
            res[f"ratio_{x}|{v}"]["p_vs1"] = S.bootstrap_p_two_sided(cols[f"ratio_{x}|{v}"], null=1.0)
    unan_n ={v: int(J.loc[(J["version"] == v) & I.unanimous_mask(J["k"], J["m"]), "item_id"].nunique()) for v in HV}
    lp = lp_block(res, lpb, unan_n)
    R131 = json.loads((REPO / "results/analysis/131_coerror_reference_adjust.json").read_text("utf-8"))["stats"]
    check = {v: {x: [R131[f"{x}|{v}"]["est"], res[f"{x}|{v}"]["est"], R131[f"{x}|{v}"]["ci"], res[f"{x}|{v}"]["ci"]]
                 for x in ("ratio_indep", "ratio_eb", "ratio_lp", "clip_lp")} for v in HV + ["all"]}
    R100 = json.loads((REPO / "results/analysis/100_four_layer_g1g8.json").read_text("utf-8"))["stats"]
    check_ens = {v: {K: [R100[f"ensA|{v}|{K}"]["est"], res[f"ens_obs|all|{v}|{K}"]["est"]] for K in KODD} for v in HV}
    out = {"meta": {"script": "experiments/analysis/134_coerror_null_sigma0.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "n_sim": arg.n_sim,
                    "sim_seed": SEED + 7, "cluster": "task", "universe": "data/items.jsonl 全部 task（排序）",
                    "n_universe": len(uni), "work_order": "openspec/changes/paper-rewrite/math-review-r2-recompute.md R11",
                    "review": "Project/review_reports/2026-10-19_论文v0.6-数学家-复审_v1.json NB1、n1、n10",
                    "models": models, "human_tag": hinfo["tag"], "lp_unan_hi_r8": lp_hi, "groups": GROUPS,
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "unan_items": unan_n, "ens_items": {v: int((E["version"] == v).sum()) for v in HV},
                 "tasks": int(J["task"].nunique())},
           "check_vs_131": check, "check_vs_100_ensA": check_ens,
           "lp_bounds": {v: {z: lpb[v][z] for z in ("z0", "z196")} for v in HV}, "lp": lp, "sim": sim, "stats": res}
    libio.atomic_write_json(Path(arg.out), out, indent=1, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")
    f = lambda r, d=2: f"{r['est']:.{d}f} [{r['ci'][0]:.{d}f}, {r['ci'][1]:.{d}f}]"
    for v in HV + list(GROUPS):
        print(v, "N1", f(res[f"ratio_q|{v}"]), "N2", f(res[f"ratio_mu|{v}"]), "EB", f(res[f"ratio_eb|{v}"]),
              "LP0", f(res[f"ratio_lp0|{v}"]), "eta_ex×100", f"{res[f'eta_ex|{v}']['est'] * 100:+.2f}",
              "sim N1", round(sim[f"ratio_q|{v}"]["mean"], 2), "sim EB", round(sim[f"ratio_eb|{v}"]["mean"], 2))


if __name__ == "__main__":
    main()
