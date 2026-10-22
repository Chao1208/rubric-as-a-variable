#!/usr/bin/env python3
"""数学家第三轮复审复算 R14（v0.7 复审 TB1 / TM1 / TM2 / t1 / t3 / t5）：按单 judge 一致率校准的零点 N3 与“可消部分”的消除比例。

撰写者：develop agent（数学家第三轮复审复算）　时间：2026-10-20 13:20
工单：openspec/changes/paper-rewrite/math-review-r3-recompute.md。只用已有判定，不调用大模型；131–136 不改，只 import。

理论（先写进 F1.1.2 技术版第 13.1 节）：
    D_K = 1 − A_K（K 个 judge 多数票与人类样本多数不一致）。N1（p_j = q）下单个 judge 的 D_1 与实测不同源（合并 8.69% 对 7.31%），
    消除比例 elim = (D_1 − D_9)/D_1 的零点因此依赖单个 judge 的准确度。三种读法：
    (1) N3 校准零点：p_j = g_{a_j}(q) = expit(a_j·logit q)，给定 q 条件独立，a_j 逐 judge（逐版本、逐项集）使单次一致率 = 实测
        （`identifiability.calibrate_logit_slopes`；N3c = 全体 judge 共用一个 a，即审稿人的 L 零点）；
    (2) 可消部分的消除比例 red = (D_1 − D_9)/(D_1 − D∞)，D∞ = mean mis（`majority_limit_agreement`、`reducible_elimination`）：
        条件独立面板 K → ∞ 时只剩 D∞，elim = red × share；
    (3) 全票项：N1 在 K = 1 已近校准，直接比实测与 N1 / N3。
    同错（全票项）：N1 / N2（134 原式）/ N3（`calibrated_coerror_null`）；σ̂²_η 超出：全票项 N1 / N3，全部项 dcov + dcross（t3）N1 / N3。
做法：
    real   与 134 同一批行与合议表（4,867 项），逐版本 / 合并（项数加权）/ 去掉复合化；任务簇 bootstrap B = 2000、种子 20261019、
           簇全集 universe240，且与 134 同表同种子 ⇒ 同一组重抽（N1 / N2 量与 134、135 逐位一致，json check）。比例差、水平差均在同一重抽上相减（TM1）。
    t1     读 134 json：EB 点估计的 N1 倍数 / 零点落在锐识别集外的行。
    sim    t5：与实测同项、同票数、同 judge 缺失结构、EB 先验，四个情景各 N_SIM 份，跑同一流程：
           S0 N1（y ~ Bern(q)）；S1 N3（a 取实测校准值，无共享偏差）；S2 / S3 含共享偏差 p = expit(a·logit q + η_i)，η_i ~ N(0, τ²)，τ = 0.5 / 1.0
           （logit 尺度、对同项所有 judge 相同）。检出 = 统计量偏离零点的方向量 > 1.96 × 该情景的仿真 SD（以仿真 SD 代替单份数据的 bootstrap SE）。
产出：results/analysis/137_majority_calibrated_null.json；`--stage report` 追加 F1.1.2 技术版第 13 节 / 人话版发现十。
用法（工作区根目录）：.venv/bin/python experiments/analysis/137_majority_calibrated_null.py [--stage compute|report] [--b 2000] [--n-sim 100]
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


m134 = _load("m134", "experiments/analysis/134_coerror_null_sigma0.py")
m122, m100, m98 = m134.m122, m134.m100, m134.m98
RES = REPO / "results/analysis"
OUT = RES / "137_majority_calibrated_null.json"
AUTHOR = "develop agent（数学家第三轮复审复算）"
HV = m134.HV
GROUPS = m134.GROUPS                                   # all / noM1
B, SEED = m134.B, m134.SEED
N_SIM = 100
SIM_SEED = SEED + 37
N_NODES = 400                                          # 后验分位中点求积节点（同审稿人）
TAUS = {"S0": None, "S1": 0.0, "S2": 0.5, "S3": 1.0}   # None = N1（a ≡ 1、τ = 0）
SUBS = ("all", "unan")
NULLS = ("n1", "n3", "n3c")


def _full_a(cal: dict, nJ: int) -> np.ndarray:
    a = np.ones(nJ)
    a[np.asarray(cal["judges"], int)] = cal["a"]
    return a


# ================================================================ 合议表：多数票（TB1 / TM1）
def make_ens_fn(E: pd.DataFrame, nJ: int):
    vi = E["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    allj = [list(range(nJ))]
    vs_ = HV + ["pool", "noM1"]
    base = ("d1_obs", "d9_obs", "d1_n1", "d9_n1", "d9_n3", "d9_n3c", "dinf", "n")
    der = [f"{x}_{t}" for t in ("obs",) + NULLS for x in ("elim", "share", "red")]
    der += [f"{d}_{x}" for x in NULLS for d in ("delim", "dred", "dd9")] + ["dd1_n1", "a_c", "uncal"]
    names = [f"{x}|{s}|{v}" for s in SUBS for v in vs_ for x in base + tuple(der)]
    names += [f"a{j}|{s}|{v}" for s in SUBS for v in HV for j in range(nJ)]

    def derive(o, s, v):
        g = lambda x: o[f"{x}|{s}|{v}"]
        d1n = {"obs": g("d1_obs"), "n1": g("d1_n1"), "n3": g("d1_obs"), "n3c": g("d1_obs")}
        d9n = {"obs": g("d9_obs"), "n1": g("d9_n1"), "n3": g("d9_n3"), "n3c": g("d9_n3c")}
        for t in ("obs",) + NULLS:
            r = I.reducible_elimination(d1n[t], d9n[t], g("dinf"))
            o |= {f"elim_{t}|{s}|{v}": r["elim"], f"share_{t}|{s}|{v}": r["share"], f"red_{t}|{s}|{v}": r["red_elim"]}
        for x in NULLS:
            o[f"delim_{x}|{s}|{v}"] = g("elim_obs") - g(f"elim_{x}")
            o[f"dred_{x}|{s}|{v}"] = g("red_obs") - g(f"red_{x}")
            o[f"dd9_{x}|{s}|{v}"] = g("d9_obs") - g(f"d9_{x}")
        o[f"dd1_n1|{s}|{v}"] = g("d1_obs") - g("d1_n1")

    def fn(idx):
        o = {}
        for c, v in enumerate(HV):
            r = idx[vi[idx] == c]
            al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
            for s in SUBS:
                rr = r[un[r]] if s == "unan" else r
                n = len(rr)
                kr, mr = k[rr], m[rr]
                agr = F.majority_agreement(Y[rr], q[rr][:, None])
                jj = np.tile(np.arange(nJ), n)
                cal = I.calibrate_logit_slopes(np.repeat(kr, nJ), np.repeat(mr, nJ), jj, agr.ravel(), al, be, N_NODES)
                cc = I.calibrate_logit_slopes(np.repeat(kr, nJ), np.repeat(mr, nJ), jj, agr.ravel(), al, be, N_NODES, common=True)
                a = _full_a(cal, nJ)
                o |= {f"d1_obs|{s}|{v}": 1 - agr.mean(),
                      f"d9_obs|{s}|{v}": 1 - F.ensemble_majority_agreement(Y[rr], q[rr], allj)[0],
                      f"d1_n1|{s}|{v}": 1 - I.sigma0_majority_agreement(kr, mr, al, be, 1).mean(),
                      f"d9_n1|{s}|{v}": 1 - I.sigma0_majority_agreement(kr, mr, al, be, nJ).mean(),
                      f"d9_n3|{s}|{v}": 1 - I.calibrated_majority_agreement(kr, mr, al, be, a, N_NODES).mean(),
                      f"d9_n3c|{s}|{v}": 1 - I.calibrated_majority_agreement(kr, mr, al, be, np.full(nJ, cc["a"][0]), N_NODES).mean(),
                      f"dinf|{s}|{v}": I.majority_mismatch_prob(kr, mr, al, be).mean(), f"n|{s}|{v}": n,
                      f"a_c|{s}|{v}": cc["a"][0], f"uncal|{s}|{v}": cal["n_uncal"] + cc["n_uncal"]}
                o |= {f"a{j}|{s}|{v}": a[j] for j in range(nJ)}
                derive(o, s, v)
        for s in SUBS:                                              # 合并：各版本项数加权
            for g, vs in (("pool", HV), ("noM1", GROUPS["noM1"])):
                w = np.array([o[f"n|{s}|{v}"] for v in vs], float)
                for x in base[:-1]:
                    o[f"{x}|{s}|{g}"] = float(np.sum(w * np.array([o[f"{x}|{s}|{v}"] for v in vs])) / w.sum())
                o[f"n|{s}|{g}"] = w.sum()
                o[f"a_c|{s}|{g}"], o[f"uncal|{s}|{g}"] = np.nan, sum(o[f"uncal|{s}|{v}"] for v in vs)
                derive(o, s, g)
        return np.array([o.get(nm, np.nan) for nm in names], float)
    return names, fn


# ================================================================ 主表：全票项同错（TM2）与 σ̂²_η 超出（全票项 / 全部项 dcov + dcross，t3）
MAIN_V = ("coerr", "null_q", "null_mu", "null_n3", "null_n3c", "eta_u", "eta0u_n1", "eta0u_n3", "eta0u_n3c",
          "eta", "floor", "cross", "cov", "floor0", "cross0_n1", "cov0_n1", "cross0_n3", "cov0_n3", "cross0_n3c", "cov0_n3c",
          "e1u_obs", "e1u_n1", "e1_obs", "e1_n1")
MAIN_W = {"coerr": "nu", "null_q": "nu", "null_mu": "nu", "null_n3": "nu", "null_n3c": "nu", "eta_u": "nu", "eta0u_n1": "nu",
          "eta0u_n3": "nu", "eta0u_n3c": "nu", "e1u_obs": "ru", "e1u_n1": "ru", "e1_obs": "ra", "e1_n1": "ra"}   # 其余按 na 加权
MAIN_D = ("ratio_q", "ratio_mu", "ratio_n3", "ratio_n3c", "exu_n1", "exu_n3", "exu_n3c", "de1u_n1", "de1_n1",
          *(f"{x}_{t}" for t in NULLS for x in ("deta", "dcov", "dcross", "eta0")))


def _main_derive(o: dict, v: str) -> None:
    g = lambda x: o[f"{x}|{v}"]
    div = lambda a, b: a / b if b > 0 else np.nan
    o |= {f"ratio_q|{v}": div(g("coerr"), g("null_q")), f"ratio_mu|{v}": div(g("coerr"), g("null_mu")),
          f"ratio_n3|{v}": div(g("coerr"), g("null_n3")), f"ratio_n3c|{v}": div(g("coerr"), g("null_n3c")),
          f"de1u_n1|{v}": g("e1u_obs") - g("e1u_n1"), f"de1_n1|{v}": g("e1_obs") - g("e1_n1")}
    for t in NULLS:
        o[f"exu_{t}|{v}"] = g("eta_u") - g(f"eta0u_{t}")
        c0, v0 = g(f"cross0_{t}"), g(f"cov0_{t}")
        o |= {f"eta0_{t}|{v}": g("floor0") + c0 + v0, f"dcov_{t}|{v}": g("cov") - v0, f"dcross_{t}|{v}": g("cross") - c0,
              f"deta_{t}|{v}": g("eta") - g("floor0") - c0 - v0}


def make_main_fn(J: pd.DataFrame, models: list):
    vi = J["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    y, q, k, m = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    nJ = len(models)
    err = 1.0 - F.majority_agreement(y, q)
    sg = 2.0 * I.majority_oracle_votes(q) - 1.0
    hn = q * (1 - q) / (m - 1)
    unan = I.unanimous_mask(k, m)
    vs_ = HV + list(GROUPS)
    names = [f"{x}|{v}" for v in vs_ for x in MAIN_V + MAIN_D + ("nu", "na", "ru", "ra")]
    names += [f"a{s}{j}|{v}" for v in HV for s in ("u", "a") for j in range(nJ)] + [f"ac{s}|{v}" for v in HV for s in ("u", "a")]

    def fn(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        o = {}
        for c, v in enumerate(HV):
            sv = vi[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            al, be = F.beta_binomial_fit(k[idx][sv][first].astype(int), m[idx][sv][first].astype(int))
            for s, msk in (("u", sv & unan[idx]), ("a", sv)):
                R, iR, jR = idx[msk], it[msk], mi[idx[msk]]
                cal = I.calibrate_logit_slopes(k[R], m[R], jR, 1 - err[R], al, be, N_NODES)
                cc = I.calibrate_logit_slopes(k[R], m[R], jR, 1 - err[R], al, be, N_NODES, common=True)
                a, ac = _full_a(cal, nJ), np.full(nJ, cc["a"][0])
                o |= {f"a{s}{j}|{v}": a[j] for j in range(nJ)} | {f"ac{s}|{v}": ac[0]}
                pm = I.posterior_ref_moments(k[R], m[R], al, be)
                _, fi, cnt = np.unique(iR, return_index=True, return_counts=True)
                ok = cnt >= 2
                if s == "u":
                    n1 = I.sigma0_coerror_null(err[R], iR, jR, pm["u1"], pm["u2"], sign=sg[R])
                    o |= {f"coerr|{v}": n1["coerr"], f"null_q|{v}": n1["null_q"], f"null_mu|{v}": n1["null_mu"],
                          f"null_n3|{v}": I.calibrated_coerror_null(k[R], m[R], iR, jR, al, be, a, N_NODES)["null"],
                          f"null_n3c|{v}": I.calibrated_coerror_null(k[R], m[R], iR, jR, al, be, ac, N_NODES)["null"],
                          f"eta_u|{v}": F.shared_item_var(y[R] - q[R], iR, jR, np.zeros(len(R)))["sigma2_eta"],
                          f"eta0u_n1|{v}": I.sigma0_eta_null(k[R][fi][ok], m[R][fi][ok], al, be)["eta0"],
                          f"eta0u_n3|{v}": I.calibrated_floor_decomposition_null(k[R], m[R], iR, jR, al, be, a, N_NODES)["eta0"],
                          f"eta0u_n3c|{v}": I.calibrated_floor_decomposition_null(k[R], m[R], iR, jR, al, be, ac, N_NODES)["eta0"],
                          f"e1u_obs|{v}": err[R].mean(), f"e1u_n1|{v}": pm["u1"].mean(), f"nu|{v}": n1["n_items"], f"ru|{v}": len(R)}
                else:
                    dec = I.eta_floor_decomposition(y[R], q[R], iR, jR, hn[R])
                    z1 = I.floor_decomposition_null(k[R][fi][ok], m[R][fi][ok], al, be)
                    z3 = I.calibrated_floor_decomposition_null(k[R], m[R], iR, jR, al, be, a, N_NODES)
                    z3c = I.calibrated_floor_decomposition_null(k[R], m[R], iR, jR, al, be, ac, N_NODES)
                    o |= {f"{x}|{v}": dec[x] for x in ("eta", "floor", "cross", "cov")} | {f"floor0|{v}": z1["floor0"]}
                    for t, z in (("n1", z1), ("n3", z3), ("n3c", z3c)):
                        o |= {f"cross0_{t}|{v}": z["cross0"], f"cov0_{t}|{v}": z["cov0"]}
                    o |= {f"e1_obs|{v}": err[R].mean(), f"e1_n1|{v}": pm["u1"].mean(), f"na|{v}": int(ok.sum()), f"ra|{v}": len(R)}
            _main_derive(o, v)
        for g, vs in GROUPS.items():                                 # 合并：版本内去均值 ⇒ 项数（或行数）加权即与拼接后逐位相同
            for x in MAIN_V:
                w = np.array([o[f"{MAIN_W.get(x, 'na')}|{v}"] for v in vs], float)
                o[f"{x}|{g}"] = float(np.sum(w * np.array([o[f"{x}|{v}"] for v in vs])) / w.sum())
            for x in ("nu", "na", "ru", "ra"):
                o[f"{x}|{g}"] = sum(o[f"{x}|{v}"] for v in vs)
            _main_derive(o, g)
        return np.array([o.get(nm, np.nan) for nm in names], float)
    return names, fn


# ================================================================ t5：按“含共享偏差”的模型生成的仿真（功效）与 N1 / N3 下的无偏性
def simulate_scenario(J: pd.DataFrame, AB: dict, A_ver: dict | None, tau: float, models: list, rng) -> pd.DataFrame:
    """同一批行（项、m、judge 缺失结构不变），q_i ~ Beta(α_v, β_v)，k_i ~ Binom(m_i, q_i)（平票重抽，同 134 `simulate_sigma0`），
    y_ij ~ Bern(expit(a_vj·logit q_i + η_i))，η_i ~ N(0, τ²)（同项所有 judge 相同 ⇒ 给定 q 后 judge 相关）。
    A_ver = None 时 a ≡ 1（τ = 0 即 N1：y ~ Bern(q)）；τ = 0 即 N3。"""
    from scipy.special import expit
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
    eta = rng.normal(0.0, tau, len(H)) if tau else np.zeros(len(H))
    H = H.assign(k=kk, q=kk / mm, qtrue=np.clip(qv, 1e-12, 1 - 1e-12), eta=eta)
    T = T.merge(H[["item_id", "k", "q", "qtrue", "eta"]], on="item_id", how="left")
    mi = T["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    a = np.ones(len(T)) if A_ver is None else np.array([A_ver[v][j] for v, j in zip(T["version"], mi)])
    lq = np.log(T["qtrue"].to_numpy() / (1 - T["qtrue"].to_numpy()))
    T["y"] = (rng.random(len(T)) < expit(a * lq + T["eta"].to_numpy())).astype(float)
    return T.drop(columns=["eta"])


SIM_G = ("gold", "M1", "M4", "pool", "noM1", "all")
SIM_KEYS = ([f"{x}|{s}|{v}" for s in SUBS for v in ("gold", "M1", "M4", "pool", "noM1")
             for x in ("d1_obs", "d1_n1", "dd1_n1", "elim_obs", "elim_n1", "elim_n3", "red_obs", "red_n1", "red_n3",
                       "delim_n1", "delim_n3", "dred_n1", "dred_n3", "dd9_n1", "dd9_n3")]
            + [f"{x}|{v}" for v in ("gold", "M1", "M4", "all", "noM1")
               for x in ("ratio_q", "ratio_mu", "ratio_n3", "ratio_n3c", "exu_n1", "exu_n3", "deta_n1", "deta_n3",
                         "dcov_n1", "dcov_n3", "dcross_n1", "dcross_n3", "de1u_n1", "de1_n1")])
SIM_DIR = {"ratio": 1, "exu": 1, "deta": 1, "dcov": 1, "dcross": 1, "dd9": 1, "dred": -1, "delim": -1, "de1u": -1, "de1": -1}
SIM_NULL = {"ratio": 1.0}


def run_sims(J, models, AB, A_ver, n_sim: int, rng, log) -> dict:
    out = {}
    for sc, tau in TAUS.items():
        draws = {x: [] for x in SIM_KEYS}
        t0 = time.time()
        for t in range(n_sim):
            T = simulate_scenario(J, AB, None if tau is None else A_ver, tau or 0.0, models, rng)
            nm, fn = make_main_fn(T, models)
            v = dict(zip(nm, fn(np.arange(len(T)))))
            E = m100.ensemble_table(T, models)
            ne, fe = make_ens_fn(E, len(models))
            v |= dict(zip(ne, fe(np.arange(len(E)))))
            for x in SIM_KEYS:
                draws[x].append(v[x])
            if (t + 1) % 10 == 0:
                log(f"    [仿真 {sc}] {t + 1}/{n_sim}（{time.time() - t0:.0f}s）")
        res = {}
        for x, a in draws.items():
            a = np.asarray(a, float)
            pre = x.split("|")[0].split("_")[0]
            sd = float(np.nanstd(a, ddof=1))
            dev = SIM_DIR.get(pre, 0) * (a - SIM_NULL.get(pre, 0.0))
            res[x] = {"mean": float(np.nanmean(a)), "sd": sd, "q025": float(np.nanpercentile(a, 2.5)),
                      "q975": float(np.nanpercentile(a, 97.5)), "n": int(np.isfinite(a).sum())}
            if pre in SIM_DIR:
                res[x]["detect"] = float(np.nanmean(dev > 1.96 * sd)) if sd > 0 else float("nan")
        out[sc] = {"tau": tau, "a": "ones" if tau is None else "calibrated", "stats": res}
    return out


# ================================================================ t1：EB 点估计落在锐识别集外的行
def t1_section(A134: dict) -> list:
    S1, lp, lb = A134["stats"], A134["lp"], A134["lp_bounds"]
    rows = []
    for v in HV + list(GROUPS):
        z0 = lp[v]["z0"]
        if z0 is None:
            rows.append({"group": v, "feasible": False})
            continue
        r = {"group": v, "feasible": True, "excluded": z0["excluded"]}
        for key, est, iv in (("ratio_q", S1[f"ratio_q|{v}"]["est"], z0["ratio_ident"]), ("null_q", S1[f"null_q|{v}"]["est"], z0["null_q"]),
                             ("eta0", S1[f"eta0|{v}"]["est"], z0["eta0"]), ("eta_ex", S1[f"eta_ex|{v}"]["est"], z0["eta_ex_ident"])):
            r[key] = {"eb": est, "sharp": iv, "outside": bool(est < iv[0] or est > iv[1]),
                      "side": "below" if est < iv[0] else ("above" if est > iv[1] else "inside")}
        rows.append(r)
    return rows


# ================================================================ compute
def _res(point: dict, cols: dict) -> dict:
    res = {}
    for nm, c in cols.items():
        lo, hi = S.percentile_ci(c)
        res[nm] = {"est": float(point[nm]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(c), "n_valid": int(np.isfinite(c).sum())}
        if nm.startswith("ratio"):
            res[nm]["p_vs1"] = S.bootstrap_p_two_sided(c, null=1.0)
    return res


def stage_compute(b: int, n_sim: int, out_path: Path) -> None:
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    J, models, hinfo = m122.load()
    E = m100.ensemble_table(J, models)
    nm, fm = make_main_fn(J, models)
    ne, fe = make_ens_fn(E, len(models))
    point = dict(zip(nm, fm(np.arange(len(J))))) | dict(zip(ne, fe(np.arange(len(E)))))
    uni = m134.task_universe()
    log(f"[装载] {len(J)} 行；合议表 {len(E)} 项；簇全集 {len(uni)}；点估计 {time.time() - t0:.0f}s")
    A134 = json.loads(m134.OUT.read_text("utf-8"))
    D135 = json.loads((RES / "135_floor_decomp.json").read_text("utf-8"))["stats"]
    AB = {v: (A134["stats"][f"alpha|{v}"]["est"], A134["stats"][f"beta|{v}"]["est"]) for v in HV}
    A_ver = {v: np.array([point[f"aa{j}|{v}"] for j in range(len(models))]) for v in HV}
    t_b = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"J": J["task"].tolist(), "E": E["task"].tolist()}, {"x": ("J", fm), "e": ("E", fe)},
                                       b=b, rng=np.random.default_rng(SEED), universe=uni)
    log(f"[bootstrap] B = {b}（{time.time() - t_b:.0f}s）")
    cols = {n: dr["x"][:, c] for c, n in enumerate(nm)} | {n: dr["e"][:, c] for c, n in enumerate(ne)}
    res = _res(point, cols)
    S134 = A134["stats"]
    tol = lambda a, b_: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b_, float))))
    check = {"vs134_main": {v: {x: tol([S134[f"{x}|{v}"]["est"], *S134[f"{x}|{v}"]["ci"]], [res[f"{x}|{v}"]["est"], *res[f"{x}|{v}"]["ci"]])
                                for x in ("coerr", "null_q", "null_mu", "ratio_q", "ratio_mu")}
                             | {"eta_u": tol([S134[f"eta|{v}"]["est"], *S134[f"eta|{v}"]["ci"]], [res[f"eta_u|{v}"]["est"], *res[f"eta_u|{v}"]["ci"]]),
                                "exu_n1": tol([S134[f"eta_ex|{v}"]["est"], *S134[f"eta_ex|{v}"]["ci"]], [res[f"exu_n1|{v}"]["est"], *res[f"exu_n1|{v}"]["ci"]])}
                             for v in HV + list(GROUPS)},
             "vs134_ens": {f"{s}|{v}": {"d1": tol([1 - S134[f"ens_obs|{s}|{v}|1"]["est"], 1 - S134[f"ens_obs|{s}|{v}|1"]["ci"][1]],
                                                  [res[f"d1_obs|{s}|{v}"]["est"], res[f"d1_obs|{s}|{v}"]["ci"][0]]),
                                        "d9_n1": tol(1 - S134[f"ens_n1|{s}|{v}|9"]["est"], res[f"d9_n1|{s}|{v}"]["est"]),
                                        "elim_obs": tol([1 - S134[f"keep_obs|{s}|{v}"]["est"]], [res[f"elim_obs|{s}|{v}"]["est"]]),
                                        "elim_n1": tol([1 - S134[f"keep_n1|{s}|{v}"]["est"]], [res[f"elim_n1|{s}|{v}"]["est"]])}
                           for s in SUBS for v in HV + ["pool"]},
             "vs135": {v: {x: tol([D135[f"{x}|all|{v}"]["est"], *D135[f"{x}|all|{v}"]["ci"]], [res[f"{x}_n1|{v}"]["est"], *res[f"{x}_n1|{v}"]["ci"]])
                           for x in ("dcov", "dcross", "deta")} for v in HV}}
    mx = max(x for blk in check.values() for d in blk.values() for x in d.values())
    log(f"[核对] 与 134 / 135 的最大差 {mx:.1e}")
    sims = run_sims(J, models, AB, A_ver, n_sim, np.random.default_rng(SIM_SEED), log) if n_sim > 0 else {}
    out = {"meta": {"script": "experiments/analysis/137_majority_calibrated_null.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": b, "seed": SEED, "cluster": "task",
                    "universe": "data/items.jsonl 全部 task（排序）", "n_universe": len(uni), "n_sim": n_sim, "sim_seed": SIM_SEED,
                    "n_nodes": N_NODES, "taus": TAUS, "work_order": "openspec/changes/paper-rewrite/math-review-r3-recompute.md",
                    "review": "Project/review_reports/2026-10-20_论文v0.7-数学家-第三轮复审_v1.json TB1、TM1、TM2、t1、t3、t5",
                    "models": models, "human_tag": hinfo["tag"], "groups": GROUPS, "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "ens_items": len(E)}, "check": check, "check_max_abs": mx, "t1": t1_section(A134),
           "sim": sims, "stats": res}
    libio.atomic_write_json(out_path, out, indent=1, default=float)
    log(f"[产出] {out_path}（{time.time() - t0:.0f}s）")


# ================================================================ report（F1.1.2 技术版第 13 节 / 人话版发现十；标记块追加）
TECH = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-技术版.html"
PLAIN = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-人话版.html"
TAG = "2026-10-20 数学家第三轮复审复算 R14"
MARK = "math-review-r3"
VL = {"gold": "金标准", "M1": "M1 复合化", "M2": "M2 主观化", "M3": "M3 去自包含", "M4": "M4 负向化", "M5": "M5 粗粒化",
      "pool": "全部版本合并", "all": "全部版本合并", "noM1": "去掉复合化的合并"}
ZH = {"gold": "原判据", "M1": "复合化", "M2": "主观化", "M3": "去自包含", "M4": "负向化", "M5": "粗粒化", "pool": "合并", "all": "合并",
      "noM1": "去掉复合化"}
SUB_ZH = {"all": "全部项", "unan": "全票项"}
EV = HV + ["pool", "noM1"]                  # 合议表的组名
MV = HV + ["all", "noM1"]                   # 主表的组名


def _pc(r: dict, d: int = 1, sign: bool = False) -> str:
    """百分数（×100）带 CI。"""
    f = (lambda v: f"{v * 100:+.{d}f}") if sign else (lambda v: f"{v * 100:.{d}f}")
    return f"{f(r['est'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]"


def _x(r: dict, d: int = 2) -> str:
    return f"{r['est']:.{d}f} [{r['ci'][0]:.{d}f}, {r['ci'][1]:.{d}f}]"


def _ex(r: dict, null: float = 0.0) -> bool:
    lo, hi = r["ci"]
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > null or hi < null))


def _b(txt: str, on: bool) -> str:
    return f"<b>{txt}</b>" if on else txt


def summary_grid(St: dict) -> list:
    """回报用汇总：三种读法 × {全部项, 全票项} × {逐版本, 合并, 去掉复合化}，统计量为实测 − 无共享偏差预期（同一重抽差）。"""
    readings = (("① N3 校准零点：消除比例 实测 − N3（逐 judge 校准）", "delim_n3"),
                ("① N3c（共用一个 a，审稿人 L 零点）", "delim_n3c"),
                ("② 可消部分消除比例 实测 − N3", "dred_n3"),
                ("② 可消部分消除比例 实测 − N1", "dred_n1"),
                ("③ 直接比 N1：消除比例 实测 − N1（v0.7 口径）", "delim_n1"),
                ("③ 9 票剩余不一致水平 实测 − N1（pp）", "dd9_n1"),
                ("9 票剩余不一致水平 实测 − N3（pp）", "dd9_n3"))
    out = []
    for lab, key in readings:
        for s in SUBS:
            cells = {v: St[f"{key}|{s}|{v}"] for v in EV}
            out.append({"reading": lab, "key": key, "sub": s,
                        "cells": {v: {"est": c["est"], "ci": c["ci"], "excl0": _ex(c)} for v, c in cells.items()}})
    return out


def _fig_tech(A: dict, m98) -> str:
    St = A["stats"]
    plt = m98._plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.8))
    yv = np.arange(len(EV))[::-1]
    for c, (s, key, ttl) in enumerate((("all", "elim", "(a) 全部项：消除比例 (D1 − D9)/D1"), ("all", "red", "(b) 全部项：可消部分消除比例 (D1 − D9)/(D1 − D∞)"),
                                        ("unan", "elim", "(c) 全票项：消除比例"))):
        a_ = ax.flat[c]
        m98.errbar(a_, yv, [St[f"{key}_obs|{s}|{v}"] for v in EV], 100, "#7a1f22", "o", "实测（95% 任务簇 CI）", 6)
        for o, (t, col, mk, lab) in enumerate((("n1", "#e45756", "s", "N1：p = q"), ("n3", "#4c78a8", "D", "N3：单 judge 一致率校准"),
                                               ("n3c", "#9d9d9d", "^", "N3c：共用一个 a"))):
            a_.plot([St[f"{key}_{t}|{s}|{v}"]["est"] * 100 for v in EV], yv + (o - 1) * .18, mk, color=col, ms=6, label=lab, mfc="none" if t == "n3c" else col)
        a_.set_yticks(yv, [VL[v] for v in EV], fontsize=8)
        a_.set_xlabel("%")
        a_.set_title(ttl, loc="left", fontsize=10)
        a_.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=4)
    a_ = ax[1, 1]
    for o, (x, col, lab) in enumerate((("q", "#e45756", "N1"), ("mu", "#f28e2b", "N2"), ("n3", "#4c78a8", "N3"), ("n3c", "#9d9d9d", "N3c"))):
        rs = [St[f"ratio_{x}|{v}"] for v in MV]
        m98.errbar(a_, yv + (1.5 - o) * .17, rs, 1, col, "o", lab, 4)
    a_.axvline(1, color="#333", lw=.8)
    a_.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a_.xaxis.set_major_locator(FixedLocator([.5, 1, 2, 4, 8]))
    a_.xaxis.set_minor_locator(NullLocator())
    a_.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a_.set_yticks(yv, [VL[v] for v in MV], fontsize=8)
    a_.set_xlabel("全票项 judge 两两同错 / 零点（对数轴；95% CI）")
    a_.set_title("(d) 全票项同错倍数：四种零点", loc="left", fontsize=10)
    a_.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=4)
    fig.tight_layout()
    return m98.fig_png(plt, fig)

def tech_section(A: dict, m98) -> tuple[str, str]:
    """F1.1.2 技术版第 13 节 → (节 html, 摘要后指引框)。数字全部从 137 json 现读（N1 / N2 量与 134 / 135 逐位相同，见 check）。"""
    St, sim, meta = A["stats"], A["sim"], A["meta"]
    table, ul, figure = m98.table, m98.ul, m98.figure
    g = lambda k: St[k]
    e = lambda k: St[k]["est"]
    # ---- 13.2 多数票
    rows_ens = []
    for s in SUBS:
        for v in EV:
            k_ = lambda x: f"{x}|{s}|{v}"
            rows_ens.append([SUB_ZH[s] if v == "gold" else "", VL[v], int(e(k_("n"))),
                             f"{e(k_('d1_obs')) * 100:.2f} / {e(k_('d1_n1')) * 100:.2f}（{_b(_pc(g(k_('dd1_n1')), 2, True), _ex(g(k_('dd1_n1'))))}）",
                             f"{e(k_('d9_obs')) * 100:.2f} / {e(k_('d9_n1')) * 100:.2f} / {e(k_('d9_n3')) * 100:.2f}",
                             f"{e(k_('dinf')) * 100:.2f}",
                             _pc(g(k_("elim_obs"))), f"{e(k_('elim_n1')) * 100:.1f} / {e(k_('elim_n3')) * 100:.1f} / {e(k_('elim_n3c')) * 100:.1f}",
                             _b(_pc(g(k_("delim_n1")), 1, True), _ex(g(k_("delim_n1")))), _b(_pc(g(k_("delim_n3")), 1, True), _ex(g(k_("delim_n3")))),
                             _pc(g(k_("red_obs"))), f"{e(k_('red_n1')) * 100:.1f} / {e(k_('red_n3')) * 100:.1f}",
                             _b(_pc(g(k_("dred_n3")), 1, True), _ex(g(k_("dred_n3")))),
                             _b(_pc(g(k_("dd9_n3")), 2, True), _ex(g(k_("dd9_n3"))))])
    grid = summary_grid(St)
    rows_sum = [[r["reading"] if r["sub"] == "all" else "", SUB_ZH[r["sub"]],
                 *(_b(f"{c['est'] * 100:+.1f}", c["excl0"]) for c in r["cells"].values())] for r in grid]
    rows_a = [[VL[v], *(f"{e(f'a{j}|{s}|{v}'):.2f}" for j in range(len(meta["models"]))), f"{e(f'a_c|{s}|{v}'):.2f}"]
              for s in ("all",) for v in HV]
    # ---- 13.3 同错
    rows_co = [[VL[v], int(e(f"nu|{v}")), f"{e(f'coerr|{v}') * 100:.2f}",
                " / ".join(f"{e(f'{x}|{v}') * 100:.2f}" for x in ("null_q", "null_mu", "null_n3", "null_n3c")),
                *(_b(_x(g(f"ratio_{x}|{v}")), _ex(g(f"ratio_{x}|{v}"), 1.0)) for x in ("q", "mu", "n3", "n3c")),
                f"{e(f'e1u_obs|{v}') * 100:.2f} / {e(f'e1u_n1|{v}') * 100:.2f}（{_b(_pc(g(f'de1u_n1|{v}'), 2, True), _ex(g(f'de1u_n1|{v}')))}）"]
               for v in MV]
    # ---- 13.4 σ̂²_η
    rows_eu = [[VL[v], f"{e(f'eta_u|{v}') * 100:.2f}",
                " / ".join(f"{e(f'eta0u_{t}|{v}') * 100:.2f}" for t in NULLS),
                *(_b(_pc(g(f"exu_{t}|{v}"), 2, True), _ex(g(f"exu_{t}|{v}"))) for t in NULLS)] for v in MV]
    rows_ea = [[VL[v], f"{e(f'eta|{v}') * 100:.2f}", f"{e(f'eta0_n1|{v}') * 100:+.2f} / {e(f'eta0_n3|{v}') * 100:+.2f}",
                *(_b(_pc(g(f"{x}_{t}|{v}"), 2, True), _ex(g(f"{x}_{t}|{v}"))) for t in ("n1", "n3") for x in ("deta", "dcov", "dcross"))]
               for v in MV]
    z_diff = {t: e(f"eta0u_{t}|M1") - e(f"eta0u_{t}|gold") for t in NULLS}
    d_eta = e("eta_u|M1") - e("eta_u|gold")
    ex_n3c = " / ".join(f"{e(f'exu_n3c|{v}') * 100:+.2f}" for v in HV)
    # ---- 13.5 t1
    t1 = A["t1"]
    lab1 = {"ratio_q": "N1 倍数", "null_q": "N1 同错零点", "eta0": "σ̂²_η 零点", "eta_ex": "σ̂²_η 超出"}
    sc = lambda x: 1 if x == "ratio_q" else 100
    rows_t1 = [[VL[r["group"]], lab1[x], f"{r[x]['eb'] * sc(x):.3f}", f"[{r[x]['sharp'][0] * sc(x):.3f}, {r[x]['sharp'][1] * sc(x):.3f}]",
                {"below": "低于下端", "above": "高于上端"}[r[x]["side"]]]
               for r in t1 if r["feasible"] for x in lab1 if r[x]["outside"]]
    infeas = [VL[r["group"]] for r in t1 if not r["feasible"]]
    # ---- 13.6 仿真
    SK = (("dd1_n1|all|pool", "全部项 D1 实测 − N1（pp）", 100), ("delim_n1|all|pool", "全部项消除比例 实测 − N1", 100),
          ("delim_n3|all|pool", "全部项消除比例 实测 − N3", 100), ("dred_n1|all|pool", "全部项可消部分 实测 − N1", 100),
          ("dred_n3|all|pool", "全部项可消部分 实测 − N3", 100), ("delim_n1|unan|pool", "全票项消除比例 实测 − N1", 100),
          ("delim_n3|unan|pool", "全票项消除比例 实测 − N3", 100), ("dd9_n3|unan|pool", "全票项 D9 实测 − N3（pp）", 100),
          ("ratio_q|all", "全票项同错 N1 倍数", 1), ("ratio_mu|all", "N2 倍数", 1), ("ratio_n3|all", "N3 倍数", 1),
          ("ratio_q|M1", "复合化 N1 倍数", 1), ("ratio_n3|M1", "复合化 N3 倍数", 1),
          ("exu_n1|all", "全票项 σ̂²_η − N1 零点（×10⁻²）", 100), ("exu_n3|all", "全票项 σ̂²_η − N3 零点（×10⁻²）", 100),
          ("dcov_n1|all", "全部项 dcov（N1，×10⁻²）", 100), ("dcov_n3|all", "全部项 dcov（N3，×10⁻²）", 100),
          ("dcross_n1|all", "全部项 dcross（N1，×10⁻²）", 100), ("dcross_n3|all", "全部项 dcross（N3，×10⁻²）", 100))
    scen = list(sim)
    s0d = [r["detect"] for r in sim["S0"]["stats"].values() if r.get("detect") is not None and np.isfinite(r["detect"])] if "S0" in sim else [np.nan]
    s0_lo, s0_hi = min(s0d), max(s0d)
    def cell(sc_, k, f):
        r = sim[sc_]["stats"][k]
        det = r.get("detect")
        return f"{r['mean'] * f:+.2f} [{r['q025'] * f:+.2f}, {r['q975'] * f:+.2f}]" + ("" if det is None else f"；{det:.0%}")
    rows_sim = [[lab, *(cell(sc_, k, f) for sc_ in scen)] for k, lab, f in SK]
    obs_sim = [[lab, (f"{e(k) * f:+.2f}" if k in St else "—")] for k, lab, f in SK]
    scen_lab = {"S0": "S0 N1（a ≡ 1，τ = 0）", "S1": "S1 N3（a = 实测校准，τ = 0）", "S2": "S2 共享偏差 τ = 0.5", "S3": "S3 共享偏差 τ = 1.0"}
    sim_m = lambda sc_, k: sim[sc_]["stats"][k]["mean"]
    sim_d = lambda sc_, k: sim[sc_]["stats"][k].get("detect", float("nan"))
    # ---- 文字
    sig_v = lambda key, s: [VL[v] for v in EV if _ex(g(f"{key}|{s}|{v}"))]
    T = [f"<h2>13 数学家第三轮复审复算 R14（v0.7 复审 TB1、TM1、TM2、t1、t3、t5）：零点在单个 judge 层的校准</h2>",
         "<h3>13.1 理论：消除比例依赖单个 judge 的准确度；校准零点 N3 与“可消部分”</h3>",
         "<p>记 D_K = 1 − A_K 为 K 个 judge 多数票与人类 5 票样本多数的不一致率（A_K 即第 12.4 节的一致率），"
         "第 12 节的消除比例 elim = (D_1 − D_9)/D_1。N1（p_j = q，给定项条件独立）把每个 judge 当作“从标注员总体随机抽一人”："
         f"它在全部项上的 D_1 = {e('d1_n1|all|pool') * 100:.2f}%，实测 {e('d1_obs|all|pool') * 100:.2f}%（差 {_pc(g('dd1_n1|all|pool'), 2, True)} pp）。"
         "elim 的分子、分母都随单个 judge 的准确度变，零点与实测不同源；两个反例："
         "（i）“真多数判定者”面板（每个成员输出 1{q &gt; ½}）有 D_1 = D_9 = D∞，elim = 0，但成员相对真多数从不出错；"
         "（ii）比人更果断、给定 q 条件独立的面板，D_1 比 N1 小，elim 的预期也比 N1 小。</p>"
         "<p><b>N3（校准零点）</b>：p_j = g_{a_j}(q) = expit(a_j·logit q)，给定 q 各 judge 条件独立、与人类票独立；a_j 逐 judge（逐版本、逐项集）"
         "取使单次一致率等于实测的值（<code>identifiability.calibrate_logit_slopes</code>，brentq；单 judge 层<b>精确</b>复现实测，单测核对）。"
         "a = 1 即 N1，a → ∞ 即真多数判定者；a &gt; 1 时按本文定义 σ²_η &gt; 0（定义性成分，同二值化地板），但 judge 之间没有条件相关。"
         "N3c 为全体 judge 共用一个 a（审稿人的 L 零点）。N3 下 K 票多数为 Poisson-二项上尾对后验求积（<code>calibrated_majority_agreement</code>，400 个分位中点）。</p>"
         "<p><b>可消部分</b>：凡给定 q 条件独立、且 g_j(q) &gt; ½ ⇔ q &gt; ½ 的面板（N1、N3 都是），K → ∞ 时多数票 → 1{q &gt; ½}，"
         "与样本多数的不一致 → D∞ = mean mis（<code>majority_limit_agreement</code>）——这是任何这样的面板都消不掉的参照错误。于是</p>"
         "<p style='margin-left:2em'>elim = red × share，red = (D_1 − D_9)/(D_1 − D∞)（可消部分被消掉的比例），share = (D_1 − D∞)/D_1"
         "　（<code>reducible_elimination</code>）</p>"
         "<p>真多数判定者：D_1 = D∞，red 为 0/0（定义退化）；条件独立面板的 red 随 K 增大 → 1，且对单个 judge 的准确度远不如 elim 敏感"
         f"（N1 / N3 全部项合并 {e('red_n1|all|pool') * 100:.1f}% / {e('red_n3|all|pool') * 100:.1f}%，elim 为 {e('elim_n1|all|pool') * 100:.1f}% / {e('elim_n3|all|pool') * 100:.1f}%）。"
         f"全票项上 N1 在 K = 1 已近校准（D_1 实测 − N1 {_pc(g('dd1_n1|unan|pool'), 2, True)} pp），可以直接比。"
         "同错与 σ̂²_η 的 N3 零点：给定 k 的条件矩 M_jj′ = E[(g_j − o)(g_j′ − o) | k] 按项内在场的 judge 求和（<code>calibrated_coerror_null</code>），"
         "地板分解三项的期望含逐 judge 去均值与 judge 缺失（<code>calibrated_floor_decomposition_null</code>）；a ≡ 1 时与第 12 节 N1 逐项相同（单测）。</p>",
         figure(_fig_tech(A, m98), "(a) 全部项消除比例：深红 = 实测（95% CI），红方 = N1，蓝菱 = N3（逐 judge 校准），灰三角 = N3c（共用 a）；"
                "(b) 可消部分消除比例（D∞ = mean mis）；(c) 全票项消除比例；(d) 全票项 judge 两两同错对 N1 / N2 / N3 / N3c 的倍数。"),
         "<h3>13.2 多数票：三种读法，全部带同一重抽的差值区间（TB1、TM1）</h3>",
         f"<p>合议表与第 12.4 节相同（9 judge 齐全、m ≥ 2，{A['n']['ens_items']:,} 项）。CI 为任务簇 bootstrap B = {meta['B']}、种子 {meta['seed']}、"
         f"簇全集 {meta['n_universe']} 个 task，与 134 同表同种子，故为<b>同一组重抽</b>：N1 量的点估计与区间与 134 逐位相同（json check，最大差 {A['check_max_abs']:.0e}）。"
         "N3 的 a 在每次重抽内对该版本、该项集重新校准（先验同版本现拟合），故“实测 − N3”的区间含校准的抽样误差；合并为项数加权后再取比。"
         "加粗 = 区间不含 0（差值）。D 列单位 %，差值单位 pp。</p>",
         table(["项集", "版本", "项数", "D1 实测 / N1（差）", "D9 实测 / N1 / N3", "D∞", "消除比例 实测", "预期 N1 / N3 / N3c",
                "实测 − N1", "实测 − N3", "可消部分 实测", "预期 N1 / N3", "可消部分 实测 − N3", "D9 实测 − N3"], rows_ens),
         "<p>汇总（实测 − 无共享偏差的预期，×100；加粗 = 同一重抽差值区间不含 0）：</p>",
         table(["读法", "项集", *(VL[v] for v in EV)], rows_sum),
         table(["版本（全部项）", *(f"a{j}" for j in range(len(meta["models"]))), "共用 a（N3c）"], rows_a),
         ul([f"<b>读法 ①（N3）</b>：全部项合并预期消除比例 {e('elim_n3|all|pool') * 100:.1f}%（N3c {e('elim_n3c|all|pool') * 100:.1f}%，审稿人 38.5%），"
             f"实测 {_pc(g('elim_obs|all|pool'))}%，差 {_pc(g('delim_n3|all|pool'), 1, True)}；逐版本差值显著的：{'、'.join(sig_v('delim_n3', 'all')) or '无'}。"
             f"负向化实测 {e('elim_obs|all|M4') * 100:.1f}% 高于 N3 预期 {e('elim_n3|all|M4') * 100:.1f}%。",
             f"<b>读法 ②（可消部分）</b>：全部项合并实测 {_pc(g('red_obs|all|pool'))}%，N1 {e('red_n1|all|pool') * 100:.1f}%、N3 {e('red_n3|all|pool') * 100:.1f}%"
             f"（N3c {e('red_n3c|all|pool') * 100:.1f}%；审稿人 43% 对 78% / 80%）；差（N3）{_pc(g('dred_n3|all|pool'), 1, True)}。"
             f"逐版本显著：{'、'.join(sig_v('dred_n3', 'all')) or '无'}；全票项 {'、'.join(sig_v('dred_n3', 'unan')) or '无'}。"
             f"负向化 D9 实测 {e('d9_obs|all|M4') * 100:.2f}% 低于 D∞ {e('dinf|all|M4') * 100:.2f}%，可消部分比例 &gt; 100%：在“人类票给定 q 可交换、judge 看不到人类票”的模型下，任何判定者与样本多数的不一致都不低于 D∞，故这只能来自 D∞ 的 EB 估计在该版本偏大（Beta 先验口径，参见 13.5 t1：负向化的 EB 零点落在锐集外）或抽样误差。",
             f"<b>读法 ③（全票项）</b>：合并实测 {_pc(g('elim_obs|unan|pool'))}%，N1 {e('elim_n1|unan|pool') * 100:.1f}%、N3 {e('elim_n3|unan|pool') * 100:.1f}%、N3c {e('elim_n3c|unan|pool') * 100:.1f}%"
             f"（审稿人 50% 对 81.6% / 81.4%）；9 票剩余比 N1 多 {_pc(g('dd9_n1|unan|pool'), 2, True)} pp。逐版本消除比例差显著（N1）：{'、'.join(sig_v('delim_n1', 'unan')) or '无'}；"
             f"（N3）：{'、'.join(sig_v('delim_n3', 'unan')) or '无'}。",
             f"<b>TM1</b>：v0.7 的“六个版本均显著少于预期”按消除比例本身（实测 − N1，同一重抽）在全部项上显著的为 {'、'.join(sig_v('delim_n1', 'all')) or '无'}"
             f"（{len(sig_v('delim_n1', 'all'))} / {len(EV)} 组）；按 9 票剩余水平（实测 − N1）显著 &gt; 0 的为 {'、'.join(sig_v('dd9_n1', 'all')) or '无'}。"]),
         "<h3>13.3 全票项同错：N1 / N2 / N3 / N3c（TM2）</h3>",
         "<p>与第 12.3 节同一批行（主网格单次判定，含 judge 缺失）。N3 / N3c 的 a 在<b>全票项</b>上按单 judge 一致率校准（每次重抽重校准）。"
         "末列为全票项单 judge 错误率 实测 / N1（差的区间）：N1 倍数的分母 mean u² 随它按平方变化。</p>",
         table(["版本", "全票项数", "同错（×10⁻²）", "零点 N1 / N2 / N3 / N3c（×10⁻²）", "N1 倍数", "N2 倍数", "N3 倍数", "N3c 倍数",
                "单 judge 错误率 实测 / N1（%，差 pp）"], rows_co),
         ul([f"合并倍数：N1 {_x(g('ratio_q|all'))}、N2 {_x(g('ratio_mu|all'))}、N3 {_x(g('ratio_n3|all'))}、N3c {_x(g('ratio_n3c|all'))}（审稿人 1.86 / 1.86 / 2.01）。",
             f"复合化：N1 {_x(g('ratio_q|M1'))} → N2 {_x(g('ratio_mu|M1'))} → N3 {_x(g('ratio_n3|M1'))}（N3c {e('ratio_n3c|M1'):.2f}；审稿人 3.74 → 3.26 → 2.42）；"
             f"复合化全票项单 judge 错误率实测比 N1 高 {_pc(g('de1u_n1|M1'), 2, True)} pp。",
             f"区间下端 &gt; 1 的组：N1 {'、'.join(VL[v] for v in MV if _ex(g(f'ratio_q|{v}'), 1.0) and e(f'ratio_q|{v}') > 1) or '无'}；"
             f"N3 {'、'.join(VL[v] for v in MV if _ex(g(f'ratio_n3|{v}'), 1.0) and e(f'ratio_n3|{v}') > 1) or '无'}；"
             f"N3c {'、'.join(VL[v] for v in MV if _ex(g(f'ratio_n3c|{v}'), 1.0) and e(f'ratio_n3c|{v}') > 1) or '无'}。"
             f"去掉复合化的合并：N1 {e('ratio_q|noM1'):.2f} → N3 {e('ratio_n3|noM1'):.2f}（N3c {e('ratio_n3c|noM1'):.2f}）——“合并值主要来自复合化”只在 N1 下成立。"]),
         "<h3>13.4 σ̂²_η 超出零点：全票项，与全部项的 dcov + dcross（t3）</h3>",
         table(["版本", "全票项 σ̂²_η（×10⁻²）", "零点 N1 / N3 / N3c", "超出 N1", "超出 N3", "超出 N3c"], rows_eu),
         table(["版本", "全部项 σ̂²_η（×10⁻²）", "零点 N1 / N3", "超出 N1 = dcov + dcross", "dcov（N1）", "dcross（N1）",
                "超出 N3", "dcov（N3）", "dcross（N3）"], rows_ea),
         ul([f"t3：全部项上 σ̂²_η 超出 N1 的部分 = dcov + dcross（逐位恒等；N1 列与 135 json 逐位相同）。金标准 dcross（N1）{_pc(g('dcross_n1|gold'), 2, True)}，"
             f"占超出 {_pc(g('deta_n1|gold'), 2, True)} 的约 {e('dcross_n1|gold') / e('deta_n1|gold'):.0%}；N3 下 dcross 缩为 {_pc(g('dcross_n3|gold'), 2, True)}"
             "——交叉项超出 N1 的部分大半来自“judge 比随机标注员更少站到少数一方”（单 judge 更准），由校准吸收；只有 dcov 读作同错。",
             f"dcov 显著 &gt; 0 的版本：N1 {'、'.join(VL[v] for v in MV if _ex(g(f'dcov_n1|{v}')) and e(f'dcov_n1|{v}') > 0) or '无'}；"
             f"N3 {'、'.join(VL[v] for v in MV if _ex(g(f'dcov_n3|{v}')) and e(f'dcov_n3|{v}') > 0) or '无'}。",
             f"全票项超出 N3c：{ex_n3c}（审稿人 +0.34 / +1.26 / +0.31 / +0.21 / +0.13 / +0.52）。"
             f"复合化与金标准的零点差：N1 {z_diff['n1'] * 100:.2f}、N3 {z_diff['n3'] * 100:.2f}、N3c {z_diff['n3c'] * 100:.2f}（审稿人 0.13 / — / 0.50），"
             f"均小于全票项 Δσ̂²_η {d_eta * 100:+.2f}（×10⁻²）。"]),
         "<h3>13.5 t1：EB 点估计落在锐识别集外的行</h3>",
         "<p>读 134 json：EB（Beta 先验）下的 N1 量对“不设先验”的锐识别集（第 12.6 节 z0）。落在集外即 Beta 先验与该版本的票数分布不完全相容。</p>",
         table(["组", "量", "EB 点估计", "锐识别集", "位置"], rows_t1) if rows_t1 else "<p>无。</p>",
         ul([f"锐集不可行（不参与比较）：{'、'.join(infeas) or '无'}。N1 零点偏大的行，倍数偏小（偏保守）；σ̂²_η 零点偏大的行，超出量偏小。"]),
         "<h3>13.6 t5：按“含共享偏差”的模型生成的仿真（功效）与零点无偏性</h3>",
         f"<p>与实测同项、同票数、同 judge 缺失结构、同版本 EB 先验（134 的 α、β），每个情景 {meta['n_sim']} 份（种子 {meta['sim_seed']}），每份跑与实测完全相同的流程"
         "（先验与 a 在仿真数据上重拟合 / 重校准）。S1–S3 的 a 取实测全部项上逐 judge 的校准值；S2 / S3 加 logit 尺度的共同偏移 η_i ~ N(0, τ²)（对同项所有 judge 相同）。"
         "每格：仿真均值 [2.5%, 97.5%]；检出率 = 偏离零点的方向量 &gt; 1.96 × 该情景仿真 SD 的比例（以仿真 SD 代替单份数据的 bootstrap SE；方向：倍数 &gt; 1、差值朝“少消 / 多同错”一侧）。</p>",
         table(["统计量", *(scen_lab.get(x, x) for x in scen)], rows_sim),
         table(["统计量", "实测"], obs_sim),
         ul([f"S0（N1 成立）：N1 读数以零为中心（全部项消除比例 实测 − N1 均值 {sim_m('S0', 'delim_n1|all|pool') * 100:+.2f}，N1 倍数 {sim_m('S0', 'ratio_q|all'):.2f}），"
             f"S0 各统计量的检出率 {s0_lo:.0%}–{s0_hi:.0%}（名义单侧 2.5%）。这只说明 <b>N1 成立时</b>估计流程无偏（t5），不说明 N1 是正确零点。",
             f"S1（N3 成立、无共享偏差）：N1 读数有偏——全部项消除比例 实测 − N1 均值 {sim_m('S1', 'delim_n1|all|pool') * 100:+.2f}、误检率 {sim_d('S1', 'delim_n1|all|pool'):.0%}；"
             f"N1 同错倍数 {sim_m('S1', 'ratio_q|all'):.2f}（偏小，偏保守）；全部项 dcross（N1）{sim_m('S1', 'dcross_n1|all') * 100:+.2f}、误检 {sim_d('S1', 'dcross_n1|all'):.0%}"
             f"（N3 {sim_m('S1', 'dcross_n3|all') * 100:+.2f}）——t3 的交叉项超出在无共享偏差时就会出现。N3 读数：消除比例差 {sim_m('S1', 'delim_n3|all|pool') * 100:+.2f}（误检 {sim_d('S1', 'delim_n3|all|pool'):.0%}）、"
             f"可消部分差 {sim_m('S1', 'dred_n3|all|pool') * 100:+.2f}（{sim_d('S1', 'dred_n3|all|pool'):.0%}）；N3 同错倍数 {sim_m('S1', 'ratio_n3|all'):.3f}"
             f"（误检 {sim_d('S1', 'ratio_n3|all'):.0%}）、全票项 σ̂²_η − N3 {sim_m('S1', 'exu_n3|all') * 100:+.3f}（误检 {sim_d('S1', 'exu_n3|all'):.0%}）："
             "<b>N3 同错倍数与全票项超出 N3 有约 4%–5% 的向上偏差</b>（S0 下同样，倍数 " + f"{sim_m('S0', 'ratio_n3|all'):.3f}" + "），"
             "来源是 a 在同一份数据上估计（校准的过拟合）；相对实测的 2.15 可以忽略，但 N3 倍数的区间下端贴近 1 时应按此打折。",
             f"S2 / S3（含共享偏差 τ = 0.5 / 1.0）：可消部分 实测 − N3 均值 {sim_m('S2', 'dred_n3|all|pool') * 100:+.1f} / {sim_m('S3', 'dred_n3|all|pool') * 100:+.1f}，"
             f"检出率 {sim_d('S2', 'dred_n3|all|pool'):.0%} / {sim_d('S3', 'dred_n3|all|pool'):.0%}；N3 同错倍数 {sim_m('S2', 'ratio_n3|all'):.2f} / {sim_m('S3', 'ratio_n3|all'):.2f}，"
             f"检出率 {sim_d('S2', 'ratio_n3|all'):.0%} / {sim_d('S3', 'ratio_n3|all'):.0%}；全票项消除比例 实测 − N3 检出率 {sim_d('S2', 'delim_n3|unan|pool'):.0%} / {sim_d('S3', 'delim_n3|unan|pool'):.0%}；"
             f"N1 同错倍数 {sim_m('S2', 'ratio_q|all'):.2f} / {sim_m('S3', 'ratio_q|all'):.2f}（检出 {sim_d('S2', 'ratio_q|all'):.0%} / {sim_d('S3', 'ratio_q|all'):.0%}）——"
             "N1 在 judge 比人更果断时功效最低。实测的可消部分差（" + f"{e('dred_n3|all|pool') * 100:+.1f}" + "）比 S3 的均值更负，即实测的共享偏差强于 logit 尺度 τ = 1 的情景。"]),
         "<h3>13.7 结论层变化</h3>",
         ul([f"<b>TB1</b>：“应消 44%、实测 21%”的 44% 依赖单个 judge 的准确度；校准后预期 {e('elim_n3|all|pool') * 100:.0f}%（N3c {e('elim_n3c|all|pool') * 100:.1f}%），"
             f"差 {_pc(g('delim_n3|all|pool'), 1, True)}。不依赖 K = 1 校准的读法：可消部分实测只消 {e('red_obs|all|pool') * 100:.0f}% [{g('red_obs|all|pool')['ci'][0] * 100:.0f}, {g('red_obs|all|pool')['ci'][1] * 100:.0f}]，"
             f"条件独立面板 {e('red_n1|all|pool') * 100:.0f}%（N1）/ {e('red_n3|all|pool') * 100:.0f}%（N3）；全票项 {e('elim_obs|unan|pool') * 100:.0f}% 对 {e('elim_n1|unan|pool') * 100:.0f}% / {e('elim_n3|unan|pool') * 100:.0f}%。",
             f"<b>TM1</b>：逐版本判断改按同一重抽的差值区间（上方汇总表）；全部项消除比例 实测 − N1 显著的为 {'、'.join(sig_v('delim_n1', 'all')) or '无'}，"
             f"实测 − N3 显著的 {'、'.join(sig_v('delim_n3', 'all')) or '无'}。",
             f"<b>TM2</b>：合并同错倍数稳健（N1 {e('ratio_q|all'):.2f} / N2 {e('ratio_mu|all'):.2f} / N3 {e('ratio_n3|all'):.2f}）；复合化 3.7 在 N3 下为 {e('ratio_n3|M1'):.2f}，"
             "“合并值主要来自复合化”“逐版本只有复合化 &gt; 1”只在 N1 下成立。",
             "<b>t3</b>：全部项 σ̂²_η 超出 N1 = dcov + dcross，交叉项部分主要是单 judge 更准的定义性成分；只读 dcov。<b>t5</b>：N1 仿真只验证流程；"
             "共享偏差仿真给出各零点的功效（13.6）。"])]
    box = (f'<div class="pending"><b>{TAG}（{AUTHOR}，工单 math-review-r3-recompute.md）</b>：第 12 节的 N1 零点在单个 judge 层没有校准'
           f"（全部项 D1 实测比 N1 低 {abs(e('dd1_n1|all|pool')) * 100:.2f} pp）。按单 judge 一致率校准（N3）后，全部项合并预期消除比例 {e('elim_n3|all|pool') * 100:.1f}%"
           f"（N1 {e('elim_n1|all|pool') * 100:.1f}%），实测 {e('elim_obs|all|pool') * 100:.1f}%；可消部分实测 {e('red_obs|all|pool') * 100:.0f}% 对 N3 {e('red_n3|all|pool') * 100:.0f}%；"
           f"全票项 {e('elim_obs|unan|pool') * 100:.0f}% 对 {e('elim_n3|unan|pool') * 100:.0f}%；合并同错倍数 N1 / N2 / N3 = {e('ratio_q|all'):.2f} / {e('ratio_mu|all'):.2f} / {e('ratio_n3|all'):.2f}。详见第 13 节。</div>")
    return "".join(T), box

def plain_section(A: dict, m98) -> tuple[str, str]:
    """F1.1.2 人话版发现十（只读 137 json，与技术版第 13 节同源）→ (节, 开头指引框)。"""
    St = A["stats"]
    e = lambda k: St[k]["est"]
    plt = m98._plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for c, (s, ttl) in enumerate((("all", "所有题"), ("unan", "5 人全同意的题"))):
        xs = ["真实 judge", "按人的倾向\n随机判（旧）", "同样准、但\n各错各的（新）"]
        key = "red" if s == "all" else "elim"
        vals = [e(f"{key}_obs|{s}|pool"), e(f"{key}_n1|{s}|pool"), e(f"{key}_n3|{s}|pool")]
        ax[c].bar(xs, [v * 100 for v in vals], color=["#7a1f22", "#e8a0a0", "#4c78a8"], width=.6)
        for i, v in enumerate(vals):
            ax[c].text(i, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=10)
        ax[c].set_ylim(0, 105)
        ax[c].set_ylabel("9 个 judge 投票能消掉的不一致（%）" if s == "unan" else "能消掉的那部分里，投票消掉了多少（%）", fontsize=8)
        ax[c].set_title(ttl, loc="left")
    img = m98.fig_png(plt, fig)
    sec = f"""
<h2>发现十（2026-10-20 数学家第三轮复审复算）：“投票消不掉”换了公平的比较对象，结论还在，但头条数字要换</h2>
<figure><img src="{img}" alt="可消部分与全票题上的投票消除比例"></figure>
<p class="big">发现九说：如果 judge 之间没有共同偏差，9 个 judge 投票应能消掉约 {e('elim_n1|all|pool'):.0%} 的“和人的多数不一致”，实际只消掉约 {e('elim_obs|all|pool'):.0%}。
数学家指出这个比较不公平：那个“没有共同偏差”的 judge 是“按人的倾向随机判”的，单个就比真实 judge 更常和人的多数不一致（约 {e('d1_n1|all|pool'):.1%} 对 {e('d1_obs|all|pool'):.1%}）。
起点不一样，“消掉百分之几”就没法直接比。</p>
<p class="big">我们换了一个公平的比较对象：让每个假想的 judge <b>单个和真实 judge 一样准</b>，但彼此各错各的。这时 9 个投票应消掉约 {e('elim_n3|all|pool'):.0%}（不是 {e('elim_n1|all|pool'):.0%}），实际 {e('elim_obs|all|pool'):.0%}，差距变小了；
负向化的实际值（{e('elim_obs|all|M4'):.0%}）甚至比这个预期（{e('elim_n3|all|M4'):.0%}）还高。</p>
<p class="big">更稳的读法有两个（上图）。左：有一部分不一致是任何投票都消不掉的——5 个人的多数本身偶尔和“所有人的多数”不同。把这部分扣掉，剩下“能消掉的那部分”里，
各错各的 judge 投票能消掉约 {e('red_n3|all|pool'):.0%}，真实 judge 只消掉约 {e('red_obs|all|pool'):.0%}。右：在 5 人全同意的题上，单个 judge 的起点本来就差不多，
投票应消掉约 {e('elim_n3|unan|pool'):.0%}，实际约 {e('elim_obs|unan|pool'):.0%}。两种读法都说明：judge 的错在同一道题上是一起发生的，投票去不掉。</p>
<div class="box big"><b>另外两处要改的数：</b>(1) 5 人全同意的题上“judge 一起错是没有共同偏差时的几倍”：全部合起来约 {e('ratio_q|all'):.1f}–{e('ratio_n3|all'):.1f} 倍，换哪种比较对象都差不多；
但复合化的“3.7 倍”换成公平对象后约 {e('ratio_n3|M1'):.1f} 倍，“合起来的倍数主要来自复合化”这句话也不再成立。
(2) 发现九里“六种写法都显著少消”说的是另一个数；按“消掉的比例”本身，所有题上能和预期分开的只有{'、'.join(ZH[v] for v in EV if _ex(St[f'delim_n1|all|{v}'])) or '无'}。细节见技术版第 13 节。</div>
"""
    box = (f'<div class="box big"><b>2026-10-20 补充（发现十）：</b>和“同样准、各错各的 judge”比，能消掉的那部分不一致里，9 个 judge 投票只消掉约 '
           f"{e('red_obs|all|pool'):.0%}（应约 {e('red_n3|all|pool'):.0%}）；5 人全同意的题上只消掉约 {e('elim_obs|unan|pool'):.0%}（应约 {e('elim_n3|unan|pool'):.0%}）。</div>")
    return sec, box


def stage_report(json_path: Path) -> None:
    """F1.1.2 技术版第 13 节 / 人话版发现十（有标记则原位替换），技术版版本记录登记一行。"""
    m98r = _load("m98r", "experiments/analysis/98_three_layer.py")
    A = json.loads(json_path.read_text("utf-8"))
    now = time.strftime("%Y-%m-%d %H:%M")
    St = A["stats"]
    sec, box = tech_section(A, m98r)
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, '<p class="meta">模型（本文）')
    last = m98r.read_version_log(TECH)[-1]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（{AUTHOR}，工单 openspec/changes/paper-rewrite/math-review-r3-recompute.md，依据 v0.7 数学家第三轮复审 TB1、TM1、TM2、t1、t3、t5）："
               "新增第 13 节与摘要后指引框：按单 judge 一致率校准的零点 N3、可消部分消除比例、同一重抽的比例差区间、全票项同错 N1/N2/N3、"
               "全部项 σ̂²_η 超出拆 dcov + dcross、EB 点估计落在锐集外的行、含共享偏差的功效仿真。"
               f"全部项合并预期消除比例 N1 {St['elim_n1|all|pool']['est'] * 100:.1f}% → N3 {St['elim_n3|all|pool']['est'] * 100:.1f}%；"
               f"合并同错倍数 N3 {St['ratio_n3|all']['est']:.2f}。第 0–12 节数字不变（137 json check 与 134/135 逐位一致）；"
               "本节由 137_majority_calibrated_null.py --stage report 追加，100 重新生成本报告后须重跑 136 与 137 的 report")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(A, m98r)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现十由 <code>experiments/analysis/137_majority_calibrated_null.py --stage report</code> 追加'
                            f"（{AUTHOR}，{now}），数字读 137 的 json，与技术版第 13 节同源。</p>", "<h2>还没搞清楚的</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>我们想验证什么</h2>")
    libio.atomic_write_text(PLAIN, p)
    for x in (TECH, PLAIN):
        print(f"[报告] {x}")

# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report"], default="compute")
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.stage == "report":
        return stage_report(Path(a.out))
    stage_compute(a.b, a.n_sim, Path(a.out))


if __name__ == "__main__":
    main()
