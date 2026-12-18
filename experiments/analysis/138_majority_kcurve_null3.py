#!/usr/bin/env python3
"""数学家第四轮复审复算 R15（v0.8 复审 UM1 / u1 / u3 / u4 / u5 / u8）：零点 III 的收敛求积、K 曲线、按票数分层的形状诊断。

撰写者：develop agent（数学家第四轮复审复算）　时间：2026-10-20 16:40
工单：openspec/changes/paper-rewrite/math-review-r4-recompute.md。只用已有判定，不调用大模型；131–137 不改，只 import。

理论（先写进 F1.1.2 技术版第 14.1 节）：
    零点 III = “给定判定项各 judge 条件独立、单 judge 准确度校准到实测”的面板，并依赖响应曲线族 g_a(q) = expit(a·logit q)
    的形状限制。按本文定义它的 σ²_η 可以 > 0，故称“条件独立面板”，不称“无共享偏差”。不加形状限制时消除比例的零点不可识别：
    硬币带族（`identifiability.coin_band_response`，人类较不清楚的带内抛硬币、其余判真多数）可精确复现任何不太大的 D_1 而 D_K ≡ D_1
    （消除比例 0）；独立失误族（`lapse_response`）则给出比 logit 族更大的消除比例。形状由数据检查：按票数分层比较实测单 judge
    不一致率与各族的预测（硬币带要求错误集中在 3:2、4:1 层）。“投票消不掉这部分”的直接读数是 K 曲线：多出的不一致是否随
    judge 增多而减少（D_5 → D_9 的再降比例，实测 vs 零点 III）；K 曲线同样依赖形状（硬币带再降 0），须与分层诊断合读。
做法：
    u1   137 的 make_main_fn / make_ens_fn 原样 import，求积节点由 400 个分位中点改为 "seg:12"（`beta_posterior_quadrature`，
         几何分级复合 Gauss，相对 40 阶参照误差 < 1e-9）；同表、同种子、同簇全集 ⇒ 与 137 同一组重抽，旧值 → 新值并列。
    K    合议表（9 judge 齐全）上 K = 1, 3, 5, 7, 9，子集同图 2(d)（`m100.judge_subsets`：全部组合 ≤ 36 全取，否则固定种子抽 36）；
         实测 `subset_majority_disagreement`，零点 III `calibrated_subset_disagreement`（a 逐 judge、逐版本、逐项集校准，每次重抽重校准）；
         再降比例 `further_drop`；全票项为主、全部项为辅；逐版本 / 合并（项数加权）/ 去掉复合化；另报全部子集的点估计（审稿人口径）。
    分层 全部项上校准的 a（逐 judge 与共用）对 m = 5 项按 5:0 / 4:1 / 3:2 分层预测单 judge 不一致率（`slope_agreement_by_stratum`）；
         另以共用参数的独立失误族与硬币带族（`calibrate_response_family`）做同样预测（点估计）。
    u5   同一重抽上的版本差：零点 I / II / III 倍数 复合化 − 其他；Δ(σ̂²_η − 零点 III) 各版本 − 金标准；零点差。
    u3   共用 a 的预期消除比例随 a 的曲线（`slope_elimination_curve`，点估计），标出峰值与实测校准的共用 a。
    u4   复现 137 的仿真数据（同 SIM_SEED、同生成顺序；逐份核对均值与 137 json 相同），在每份上：头条统计量 delim_n3|unan|pool 的
         任务簇 bootstrap（B_SIM 次）⇒ 检出规则改用 bootstrap（区间上端 < 0；或 |·|/SE_boot > 1.96）；零点 I / III 情景下
         零点 III 读数的偏差拆成 求积（400 → seg）+ 同数据校准（校准 a → 真 a）+ 剩余。
    并行：bootstrap 与仿真按块（`stats.joint_cluster_bootstrap_chunk`：分块拼接与一次性调用逐次相同）由多个 worker 认领，
         每块一个 `gateway.ProcessLock`，产出原子写 npz，已完成跳过（断点续跑）；launcher 先清孤儿与陈旧锁，由 tmux 持有。
产出：results/analysis/138_majority_kcurve_null3.json；`--stage report` 追加 F1.1.2 技术版第 14 节 / 人话版发现十一。
用法（工作区根目录）：
    .venv/bin/python experiments/analysis/138_majority_kcurve_null3.py --stage launch      # tmux 发射全部
    .venv/bin/python experiments/analysis/138_majority_kcurve_null3.py --stage assemble|report
"""
from __future__ import annotations

import argparse
import re
import importlib.util
import json
import os
import subprocess
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, identifiability as I, io as libio, stats as S  # noqa: E402
from lib.gateway import ProcessLock, kill_orphans  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m137 = _load("m137", "experiments/analysis/137_majority_calibrated_null.py")
m134, m122, m100, m98 = m137.m134, m137.m122, m137.m100, m137.m98
RES = REPO / "results/analysis"
OUT = RES / "138_majority_kcurve_null3.json"
OLD = m137.OUT
CHUNKS = RES / "138_chunks"
LOG = RES / "138_majority_kcurve_null3.log"
AUTHOR = "develop agent（数学家第四轮复审复算）"
HV, GROUPS, SUBS = m137.HV, m137.GROUPS, m137.SUBS
B, SEED = m137.B, m137.SEED
NODES = "seg:12"
m137.N_NODES = NODES                                   # 137 的函数在调用时读模块全局 ⇒ 改用收敛求积
KS = (1, 3, 5, 7, 9)
DROPS = ((5, 9), (3, 9), (1, 9), (1, 5), (7, 9))
EV = HV + ["pool", "noM1"]
POOLS = {"pool": HV, "noM1": GROUPS["noM1"]}
STRATA = (0, 1, 2)                                     # 少数票数：5:0、4:1、3:2
B_CHUNK = 100
N_SIM, SIM_SEED, TAUS = m137.N_SIM, m137.SIM_SEED, m137.TAUS
B_SIM, SIM_BLOCK = 200, 10
TMUX = "r15_138"


# ================================================================ K 曲线与分层诊断（合议表）
def make_kcurve_fn(E: pd.DataFrame, nJ: int, full: bool = False):
    """K 曲线与分层诊断。`full=True`：每个 K 取全部 C(9, K) 个子集（审稿人口径，只作点估计）。"""
    vi = E["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    subs = {K: ([list(c) for c in combinations(range(nJ), K)] if full else m100.judge_subsets(nJ, K)) for K in KS}
    names = []
    for s in SUBS:
        for v in EV:
            names += [f"n|{s}|{v}"] + [f"dk_{t}|{s}|{v}|{K}" for t in ("obs", "n3", "n3c") for K in KS]
            names += [f"{x}|{s}|{v}|{K}" for x in ("ddk_n3", "rk_n3") for K in KS]
            names += [f"{x}_{t}|{s}|{v}|{a}-{b}" for x in ("drop",) for t in ("obs", "n3", "n3c") for a, b in DROPS]
            names += [f"ddrop_{t}|{s}|{v}|{a}-{b}" for t in ("n3", "n3c") for a, b in DROPS]
    names += [f"st_{x}|{v}|{z}" for v in EV for z in STRATA for x in ("n", "obs", "n3", "n3c", "d_n3", "d_n3c")]

    def derive(o, s, v):
        for K in KS:
            o[f"ddk_n3|{s}|{v}|{K}"] = o[f"dk_obs|{s}|{v}|{K}"] - o[f"dk_n3|{s}|{v}|{K}"]
            o[f"rk_n3|{s}|{v}|{K}"] = o[f"dk_obs|{s}|{v}|{K}"] / o[f"dk_n3|{s}|{v}|{K}"]
        for a, b in DROPS:
            for t in ("obs", "n3", "n3c"):
                o[f"drop_{t}|{s}|{v}|{a}-{b}"] = I.further_drop(o[f"dk_{t}|{s}|{v}|{a}"], o[f"dk_{t}|{s}|{v}|{b}"])
            for t in ("n3", "n3c"):
                o[f"ddrop_{t}|{s}|{v}|{a}-{b}"] = o[f"drop_obs|{s}|{v}|{a}-{b}"] - o[f"drop_{t}|{s}|{v}|{a}-{b}"]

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
                kk, mm = np.repeat(kr, nJ), np.repeat(mr, nJ)
                cal = I.calibrate_logit_slopes(kk, mm, jj, agr.ravel(), al, be, NODES)
                cc = I.calibrate_logit_slopes(kk, mm, jj, agr.ravel(), al, be, NODES, common=True)
                a, ac = m137._full_a(cal, nJ), np.full(nJ, cc["a"][0])
                o[f"n|{s}|{v}"] = n
                for K in KS:
                    o[f"dk_obs|{s}|{v}|{K}"] = I.subset_majority_disagreement(Y[rr], q[rr], subs[K])
                    o[f"dk_n3|{s}|{v}|{K}"] = I.calibrated_subset_disagreement(kr, mr, al, be, a, subs[K], NODES)
                    o[f"dk_n3c|{s}|{v}|{K}"] = I.calibrated_subset_disagreement(kr, mr, al, be, ac, subs[K], NODES)
                derive(o, s, v)
                if s == "all":                                       # 分层：全部项上校准的 a
                    r1 = I.slope_agreement_by_stratum(kk, mm, jj, agr.ravel(), al, be, a, NODES)
                    r2 = I.slope_agreement_by_stratum(kk, mm, jj, agr.ravel(), al, be, ac, NODES)
                    for z in STRATA:
                        h = r1["strata"].index(z) if z in r1["strata"] else None
                        o[f"st_n|{v}|{z}"] = float(r1["n"][h]) if h is not None else 0.0
                        o[f"st_obs|{v}|{z}"] = r1["obs"][h] if h is not None else np.nan
                        o[f"st_n3|{v}|{z}"] = r1["pred"][h] if h is not None else np.nan
                        o[f"st_n3c|{v}|{z}"] = r2["pred"][h] if h is not None else np.nan
        for s in SUBS:
            for gname, vs in POOLS.items():
                w = np.array([o[f"n|{s}|{v}"] for v in vs], float)
                for t in ("obs", "n3", "n3c"):
                    for K in KS:
                        o[f"dk_{t}|{s}|{gname}|{K}"] = float(w @ np.array([o[f"dk_{t}|{s}|{v}|{K}"] for v in vs]) / w.sum())
                o[f"n|{s}|{gname}"] = w.sum()
                derive(o, s, gname)
        for gname, vs in POOLS.items():
            for z in STRATA:
                w = np.array([o[f"st_n|{v}|{z}"] for v in vs], float)
                o[f"st_n|{gname}|{z}"] = w.sum()
                for x in ("obs", "n3", "n3c"):
                    vals = np.array([o[f"st_{x}|{v}|{z}"] for v in vs], float)
                    o[f"st_{x}|{gname}|{z}"] = float(np.nansum(w * vals) / w.sum())
        for v in EV:
            for z in STRATA:
                o[f"st_d_n3|{v}|{z}"] = o[f"st_obs|{v}|{z}"] - o[f"st_n3|{v}|{z}"]
                o[f"st_d_n3c|{v}|{z}"] = o[f"st_obs|{v}|{z}"] - o[f"st_n3c|{v}|{z}"]
        return np.array([o.get(nm, np.nan) for nm in names], float)
    return names, fn


# ================================================================ u4：仿真上头条统计量的轻量函数（只算全票项）
HEAD_VARS = (("c400", 400, False), ("cseg", NODES, False), ("t400", 400, True), ("tseg", NODES, True))


def make_head_fn(J: pd.DataFrame, E: pd.DataFrame, models: list, a_true: dict | None, variants=HEAD_VARS):
    """仿真用：全票项头条 delim_n3|unan|pool（合议表）与全票项同错倍数 ratio_n3|all（主表）。
    逐版本给出 4 种零点口径：nodes ∈ {400, seg} × a ∈ {逐 judge 校准, 真 a（a_true；None = a ≡ 1）}，用于把偏差拆成求积与同数据校准。
    口径与 137 make_ens_fn / make_main_fn 逐式相同（先验同表现拟合；合并 = 项数加权后再取比）。返回 (names, fn_E, names_J, fn_J)。"""
    nJ = len(models)
    VARS = variants
    # ---- 合议表
    vi = E["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    allj = [list(range(nJ))]
    ne = [f"delim_{x}|{g}" for x in [v[0] for v in VARS] for g in ("pool",) + tuple(HV)]

    def fe(idx):
        o, nn = {}, {}
        for c, v in enumerate(HV):
            r = idx[vi[idx] == c]
            al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
            rr = r[un[r]]
            kr, mr = k[rr], m[rr]
            agr = F.majority_agreement(Y[rr], q[rr][:, None])
            jj = np.tile(np.arange(nJ), len(rr))
            nn[v] = len(rr)
            o[f"d1|{v}"] = 1 - agr.mean()
            o[f"d9|{v}"] = 1 - F.ensemble_majority_agreement(Y[rr], q[rr], allj)[0]
            for lab, nd, tr in VARS:
                if tr:
                    a = np.ones(nJ) if a_true is None else a_true[v]
                else:
                    a = m137._full_a(I.calibrate_logit_slopes(np.repeat(kr, nJ), np.repeat(mr, nJ), jj, agr.ravel(), al, be, nd), nJ)
                o[f"d9n_{lab}|{v}"] = 1 - I.calibrated_majority_agreement(kr, mr, al, be, a, nd).mean()
                o[f"d1n_{lab}|{v}"] = float(np.mean([1 - I.slope_agreement(kr, mr, al, be, x, nd).mean() for x in a]))
        w = np.array([nn[v] for v in HV], float)
        pool = lambda x: float(w @ np.array([o[f"{x}|{v}"] for v in HV]) / w.sum())
        out = []
        for lab, _, tr in VARS:
            # delim = elim_obs − elim_零点；校准口径的零点 D1 = 实测 D1（同 137 derive），真 a 口径用零点自身的 D1
            for g in ("pool",) + tuple(HV):
                gv = (lambda x: pool(x)) if g == "pool" else (lambda x: o[f"{x}|{g}"])
                d1, d9, d9n = gv("d1"), gv("d9"), gv(f"d9n_{lab}")
                d1n = gv(f"d1n_{lab}") if tr else d1
                out.append((d1 - d9) / d1 - (d1n - d9n) / d1n)
        return np.array(out, float)
    # ---- 主表（全票项同错）
    vJ = J["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({mm: c for c, mm in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    yJ, qJ, kJ, mJ = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    err = 1.0 - F.majority_agreement(yJ, qJ)
    unJ = I.unanimous_mask(kJ, mJ)
    nj = [f"ratio_{x}|all" for x in [v[0] for v in VARS]]

    def fj(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        co, nu, nul = [], [], {v[0]: [] for v in VARS}
        for c, v in enumerate(HV):
            sv = vJ[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            al, be = F.beta_binomial_fit(kJ[idx][sv][first].astype(int), mJ[idx][sv][first].astype(int))
            msk = sv & unJ[idx]
            R, iR, jR = idx[msk], it[msk], mi[idx[msk]]
            n1 = I.sigma0_coerror_null(err[R], iR, jR, 0, 0)
            co.append(n1["coerr"])
            nu.append(n1["n_items"])
            for lab, nd, tr in VARS:
                if tr:
                    a = np.ones(nJ) if a_true is None else a_true[v]
                else:
                    a = m137._full_a(I.calibrate_logit_slopes(kJ[R], mJ[R], jR, 1 - err[R], al, be, nd), nJ)
                nul[lab].append(I.calibrated_coerror_null(kJ[R], mJ[R], iR, jR, al, be, a, nd)["null"])
        w = np.array(nu, float)
        cw = float(w @ np.array(co) / w.sum())
        return np.array([cw / float(w @ np.array(nul[v[0]]) / w.sum()) for v in VARS], float)
    return ne, fe, nj, fj


# ================================================================ 数据装载与任务表
def load_all():
    J, models, hinfo = m122.load()
    E = m100.ensemble_table(J, models)
    return J, E, models, hinfo


def real_fns(J, E, models):
    nm, fm = m137.make_main_fn(J, models)
    ne, fe = m137.make_ens_fn(E, len(models))
    nk, fk = make_kcurve_fn(E, len(models))
    return {"x": ("J", nm, fm), "e": ("E", ne, fe), "k": ("E", nk, fk)}


def sim_data_path() -> Path:
    return CHUNKS / "sim_data.npz"


def build_sim_data(J, models) -> None:
    """按 137 run_sims 的顺序与种子重生成全部仿真数据（只有 simulate_scenario 消耗 rng），存 y / k 两列（行序 = J）。"""
    out = sim_data_path()
    if out.exists():
        return
    A137 = json.loads(OLD.read_text("utf-8"))
    A134 = json.loads(m134.OUT.read_text("utf-8"))
    AB = {v: (A134["stats"][f"alpha|{v}"]["est"], A134["stats"][f"beta|{v}"]["est"]) for v in HV}
    A_ver = {v: np.array([A137["stats"][f"aa{j}|{v}"]["est"] for j in range(len(models))]) for v in HV}
    rng = np.random.default_rng(SIM_SEED)
    Ys, Ks = [], []
    for sc, tau in TAUS.items():
        for t in range(N_SIM):
            T = m137.simulate_scenario(J, AB, None if tau is None else A_ver, tau or 0.0, models, rng)
            Ys.append(T["y"].to_numpy(np.uint8))
            Ks.append(T["k"].to_numpy(np.uint8))
    CHUNKS.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, y=np.stack(Ys), k=np.stack(Ks), a_ver=np.stack([A_ver[v] for v in HV]))
    os.replace(tmp, out)


def sim_table(J, SD, s: int) -> pd.DataFrame:
    T = J[["model", "item_id", "task", "version", "m"]].copy()
    T["k"] = SD["k"][s].astype(float)
    T["q"] = T["k"] / T["m"]
    T["y"] = SD["y"][s].astype(float)
    return T


def tasks() -> list:
    t = [("real", c) for c in range(B // B_CHUNK)]
    t += [("sim", c) for c in range(len(TAUS) * N_SIM // SIM_BLOCK)]
    return t


def chunk_path(kind: str, c: int) -> Path:
    return CHUNKS / f"{kind}_{c:03d}.npz"


def run_real_chunk(c: int, J, E, models, uni) -> None:
    fns = real_fns(J, E, models)
    tabs = {"J": J["task"].tolist(), "E": E["task"].tolist()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap_chunk(tabs, {x: (tb, fn) for x, (tb, _, fn) in fns.items()}, seed=SEED,
                                             start=c * B_CHUNK, stop=(c + 1) * B_CHUNK, universe=uni)
    _save(chunk_path("real", c), {x: dr[x] for x in fns})


def run_sim_chunk(c: int, J, models, uni) -> None:
    SD = np.load(sim_data_path())
    scen = list(TAUS)
    res = {}
    for s in range(c * SIM_BLOCK, (c + 1) * SIM_BLOCK):
        sc = scen[s // N_SIM]
        a_true = None if TAUS[sc] is None else {v: SD["a_ver"][i] for i, v in enumerate(HV)}
        T = sim_table(J, SD, s)
        ET = m100.ensemble_table(T, models)
        ne, fe, nj, fj = make_head_fn(T, ET, models, a_true)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pe, pj = fe(np.arange(len(ET))), fj(np.arange(len(T)))
            _, fb, _, _ = make_head_fn(T, ET, models, a_true, variants=HEAD_VARS[1:2])     # bootstrap 只算头条（seg、逐 judge 校准）
            dr = S.joint_cluster_bootstrap_chunk({"E": ET["task"].tolist()}, {"e": ("E", fb)},
                                                 seed=SIM_SEED + 1000 + s, start=0, stop=B_SIM, universe=uni)
        res[f"pe_{s}"], res[f"pj_{s}"], res[f"be_{s}"] = pe, pj, dr["e"]
    _save(chunk_path("sim", c), res)


def _save(path: Path, arrs: dict) -> None:
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _claim(path: Path):
    """原子认领块：O_CREAT | O_EXCL 建锁文件（同时启动的多个 worker 只有一个成功；ProcessLock 的“读 pid → 写 pid”有竞态，
    首轮实测 9 个 worker 同时算了第 0 块）。锁文件已存在 → 交给 ProcessLock 判活：持锁进程活着返回 None，已死则夺锁。"""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:                                            # 别人刚建、还没写进 pid（建与写之间的空窗）→ 视为被持有
            if path.stat().st_size == 0 and time.time() - path.stat().st_mtime < 120:
                return None
        except FileNotFoundError:
            return None
        lk = ProcessLock(path)
        return lk if lk.acquire() else None
    os.write(fd, f"{os.getpid()}\n{time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
    os.close(fd)
    lk = ProcessLock(path)
    lk.acquired, lk.holder = True, os.getpid()
    return lk


def stage_worker(wid: int) -> None:
    log = lambda s_: print(f"[w{wid} {time.strftime('%H:%M:%S')}] {s_}", flush=True)
    J, E, models, _ = load_all()
    uni = m134.task_universe()
    for kind, c in tasks():
        out = chunk_path(kind, c)
        if out.exists():
            continue
        lock = _claim(CHUNKS / f"{kind}_{c:03d}.lock")
        if lock is None:
            continue
        try:
            if out.exists():
                continue
            t0 = time.time()
            if kind == "real":
                run_real_chunk(c, J, E, models, uni)
            else:
                run_sim_chunk(c, J, models, uni)
            log(f"{kind} {c} 完成（{time.time() - t0:.0f}s）")
        except Exception as ex:                         # 记下失败，块留给下次重跑
            log(f"{kind} {c} 失败：{type(ex).__name__}: {ex}")
        finally:
            lock.release()
    log("无剩余块，退出")


def stage_launch(n_workers: int) -> None:
    """清孤儿与陈旧锁 → 生成仿真数据 → tmux 起 n 个 worker（进程归 tmux 持有）。"""
    me = Path(__file__).resolve()
    subprocess.run(["tmux", "kill-session", "-t", TMUX], capture_output=True)
    killed = kill_orphans(re.escape(str(me)) + r" --stage worker\b")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for lk in CHUNKS.glob("*.lock"):
        lk.unlink()
    for tp in CHUNKS.glob("*.tmp.npz"):
        tp.unlink()
    print(f"[launch] 清孤儿 {len(killed)} 个；清陈旧锁")
    J, _, models, _ = load_all()
    build_sim_data(J, models)
    py = Path(sys.executable)
    env = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1"
    for w in range(n_workers):
        cmd = f"cd {ROOT} && {env} {py} {me} --stage worker --wid {w} >> {LOG} 2>&1"
        if w == 0:
            subprocess.run(["tmux", "new-session", "-d", "-s", TMUX, cmd], check=True)
        else:
            subprocess.run(["tmux", "new-window", "-t", TMUX, cmd], check=True)
    print(f"[launch] tmux 会话 {TMUX}：{n_workers} 个 worker；日志 {LOG}；任务块 {len(tasks())}")


# ================================================================ assemble：拼块 → 区间、核对、u1 / u5 / u3 / 族与分层 / u4
U1_KEYS = ([f"{x}|{s}|{g}" for s in SUBS for g in EV for x in ("elim_n3", "delim_n3", "elim_n3c", "delim_n3c", "red_n3", "dred_n3", "d9_n3", "dd9_n3")]
           + [f"{x}|{v}" for v in HV + list(GROUPS) for x in ("ratio_n3", "ratio_n3c", "null_n3", "exu_n3", "exu_n3c", "eta0u_n3",
                                                             "dcov_n3", "dcross_n3", "deta_n3")])
SAME_KEYS = ([f"{x}|{s}|{g}" for s in SUBS for g in EV for x in ("d1_obs", "d9_obs", "elim_obs", "elim_n1", "delim_n1", "red_obs", "dinf")]
             + [f"{x}|{v}" for v in HV + list(GROUPS) for x in ("coerr", "null_q", "null_mu", "ratio_q", "ratio_mu", "exu_n1", "deta_n1")])


def _diff_res(cols: dict, point: dict, a: str, b: str) -> dict:
    d = cols[a] - cols[b]
    lo, hi = S.percentile_ci(d)
    return {"est": float(point[a] - point[b]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(d)}


def u5_section(cols: dict, point: dict) -> dict:
    """同一重抽上的版本差（u5）：倍数 复合化 − 其他（零点 I / II / III）、Δ(σ̂²_η − 零点 III) 各版本 − 金标准、零点差与 Δσ̂²_η。"""
    out = {}
    for x in ("ratio_q", "ratio_mu", "ratio_n3", "ratio_n3c"):
        for v in [u for u in HV if u != "M1"] + ["noM1"]:
            out[f"{x}|M1-{v}"] = _diff_res(cols, point, f"{x}|M1", f"{x}|{v}")
    for x in ("exu_n3", "exu_n1", "exu_n3c", "eta0u_n3", "eta0u_n1", "eta_u"):
        for v in HV[1:]:
            out[f"{x}|{v}-gold"] = _diff_res(cols, point, f"{x}|{v}", f"{x}|gold")
    return out


def _pool_w(vals: dict, w: dict, vs) -> float:
    ww = np.array([w[v] for v in vs], float)
    return float(ww @ np.array([vals[v] for v in vs], float) / ww.sum())


def families_section(E: pd.DataFrame, nJ: int, point: dict) -> dict:
    """点估计：不同响应曲线族在同一 D_1 下的 D_K（全票项）与分层预测（全部项校准）。logit 族用共用 a（同 n3c），
    独立失误族 g = ε + (1 − 2ε)1{q > ½}、硬币带族 g = ½（|q − ½| < c）各用一个共用参数校准到实测 D_1。"""
    vi = E["version"].to_numpy()
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    fams = {"logit": (lambda qq, t: I.logit_slope_response(qq, t), (1e-3, 200.0)),
            "lapse": (I.lapse_response, (0.0, 0.5)), "coin": (I.coin_band_response, (0.0, 0.5))}
    out = {"kcurve": {}, "strata": {}, "theta": {}}
    nk, ns = {}, {}
    for v in HV:
        r = np.flatnonzero(vi == v)
        al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
        for s in SUBS:
            rr = r[un[r]] if s == "unan" else r
            d1 = 1 - F.majority_agreement(Y[rr], q[rr][:, None]).mean()
            nk[(s, v)] = len(rr)
            for f, (fam, bd) in fams.items():
                # tol = ∞：保持 R15 口径（brentq 找到变号点即 ok）。R16 / v4 给 calibrate_response_family 加了 |D_1 − 目标| 校验，
                # 硬币带族在固定节点下 D_1(c) 是阶梯函数、过不了校验；其修正值由 141 v4_section（闭式 D_1）重报，141 把本节当作"旧值"读入。
                c = I.calibrate_response_family(k[rr], m[rr], al, be, fam, d1, bd, NODES, tol=float("inf"))
                out["theta"][f"{f}|{s}|{v}"] = c["theta"] if c["ok"] else float("nan")
                g = lambda qq, fam=fam, t=c["theta"]: fam(qq, t)
                dk = I.response_family_disagreement(k[rr], m[rr], al, be, g, KS, NODES) if c["ok"] else {K: np.nan for K in KS}
                for K in KS:
                    out["kcurve"][f"{f}|{s}|{v}|{K}"] = dk[K]
                if s == "all" and c["ok"]:
                    m5 = rr[m[rr] == 5]
                    sm = np.minimum(k[m5], 5 - k[m5])
                    for z in STRATA:
                        rz = m5[sm == z]
                        ns[(v, z)] = len(rz)
                        out["strata"][f"{f}|{v}|{z}"] = I.response_family_disagreement(k[rz], m[rz], al, be, g, (1,), NODES)[1]
                        out["strata"][f"obs|{v}|{z}"] = float(np.mean(1 - F.majority_agreement(Y[rz], q[rz][:, None])))
    for gname, vs in POOLS.items():
        for s in SUBS:
            for f in fams:
                for K in KS:
                    out["kcurve"][f"{f}|{s}|{gname}|{K}"] = _pool_w({v: out["kcurve"][f"{f}|{s}|{v}|{K}"] for v in vs}, {v: nk[(s, v)] for v in vs}, vs)
        for z in STRATA:
            for f in ("obs",) + tuple(fams):
                out["strata"][f"{f}|{gname}|{z}"] = _pool_w({v: out["strata"][f"{f}|{v}|{z}"] for v in vs}, {v: ns[(v, z)] for v in vs}, vs)
    for key in list(out["kcurve"]):
        if key.endswith("|9"):
            f, s, g, _ = key.split("|")
            out["kcurve"][f"drop|{f}|{s}|{g}|5-9"] = I.further_drop(out["kcurve"][f"{f}|{s}|{g}|5"], out["kcurve"][key])
            out["kcurve"][f"elim|{f}|{s}|{g}"] = I.further_drop(out["kcurve"][f"{f}|{s}|{g}|1"], out["kcurve"][key])
    return out


def u3_section(E: pd.DataFrame, nJ: int, point: dict) -> dict:
    """共用 a 的预期消除比例随 a 的曲线（全票项，逐版本与合并；点估计）。"""
    grid = np.unique(np.r_[np.geomspace(0.05, 50, 61), [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]])
    vi = E["version"].to_numpy()
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    cur, nn = {}, {}
    for v in HV:
        r = np.flatnonzero(vi == v)
        al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
        rr = r[un[r]]
        cur[v] = I.slope_elimination_curve(k[rr], m[rr], al, be, grid, nJ, NODES)
        nn[v] = len(rr)
    out = {"a": grid.tolist()}
    for v in HV:
        out[v] = {x: np.asarray(cur[v][x]).tolist() for x in ("d1", "dK", "elim", "share", "red")} | {
            "dinf": cur[v]["dinf"], "a_peak": cur[v]["a_peak"], "elim_peak": cur[v]["elim_peak"], "a_cal": point[f"a_c|unan|{v}"]}
    for gname, vs in POOLS.items():
        d1 = np.array([_pool_w({v: cur[v]["d1"][i] for v in vs}, nn, vs) for i in range(len(grid))])
        dK = np.array([_pool_w({v: cur[v]["dK"][i] for v in vs}, nn, vs) for i in range(len(grid))])
        di = _pool_w({v: cur[v]["dinf"] for v in vs}, nn, vs)
        el = (d1 - dK) / d1
        i = int(np.argmax(el))
        out[gname] = {"d1": d1.tolist(), "dK": dK.tolist(), "elim": el.tolist(), "share": ((d1 - di) / d1).tolist(), "dinf": di,
                      "a_peak": float(grid[i]), "elim_peak": float(el[i])}
    return out


def sim_section(A137: dict) -> dict:
    """u4：逐情景汇总仿真块。检出规则三种：(a) 137 原规则 方向量 > 1.96 × 该情景仿真 SD（oracle）；
    (b) 单份数据的任务簇 bootstrap 95% 区间上端 < 0；(c) 点估计 / bootstrap SE < −1.96。偏差拆分（S0 / S1）：
    求积 = mean(c400) − mean(cseg)；同数据校准 = mean(cseg) − mean(tseg)；剩余 = mean(tseg) − 零点值。"""
    scen = list(TAUS)
    PE, PJ, BE = [], [], []
    for c in range(len(scen) * N_SIM // SIM_BLOCK):
        z = np.load(chunk_path("sim", c))
        for s in range(c * SIM_BLOCK, (c + 1) * SIM_BLOCK):
            PE.append(z[f"pe_{s}"]); PJ.append(z[f"pj_{s}"]); BE.append(z[f"be_{s}"])
    PE, PJ, BE = np.array(PE), np.array(PJ), np.array(BE)            # (400, 4·7)、(400, 4)、(400, B_SIM, 7)
    labs = [v[0] for v in HEAD_VARS]
    groups = ("pool",) + tuple(HV)
    col = {f"{lab}|{g}": i * len(groups) + j for i, lab in enumerate(labs) for j, g in enumerate(groups)}
    out = {"B_sim": int(BE.shape[1]), "n_sim": N_SIM, "rules": "a：|偏离| > 1.96 × 仿真 SD；b：bootstrap 95% 区间上端 < 0；c：点估计 / SE_boot < −1.96",
           "check_vs137": {}, "scen": {}}
    for i, sc in enumerate(scen):
        sl = slice(i * N_SIM, (i + 1) * N_SIM)
        pe, pj, be = PE[sl], PJ[sl], BE[sl]
        r = {"tau": TAUS[sc]}
        for key, ci in col.items():
            x = pe[:, ci]
            r[f"delim_{key}"] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "q025": float(np.percentile(x, 2.5)), "q975": float(np.percentile(x, 97.5))}
        for j, lab in enumerate(labs):
            x = pj[:, j]
            r[f"ratio_{lab}"] = {"mean": float(x.mean()), "sd": float(x.std(ddof=1))}
        for gi, g in enumerate(groups):
            est = pe[:, col[f"cseg|{g}"]]
            bt = be[:, :, gi]
            se = np.nanstd(bt, axis=1, ddof=1)
            hi = np.nanpercentile(bt, 97.5, axis=1)
            sd = est.std(ddof=1)
            r[f"detect|{g}"] = {"a_oracle": float(np.mean(-est > 1.96 * sd)), "b_ci": float(np.mean(hi < 0)),
                                "c_se": float(np.mean(est / se < -1.96)), "se_boot_mean": float(np.mean(se)), "sd_sim": float(sd)}
        old = A137["sim"][sc]["stats"]
        out["check_vs137"][sc] = {"delim_c400|pool": float(abs(r["delim_c400|pool"]["mean"] - old["delim_n3|unan|pool"]["mean"])),
                                  "ratio_c400": float(abs(r["ratio_c400"]["mean"] - old["ratio_n3|all"]["mean"])),
                                  "detect_a_c400_vs137": [float(np.mean(-pe[:, col["c400|pool"]] > 1.96 * pe[:, col["c400|pool"]].std(ddof=1))),
                                                          old["delim_n3|unan|pool"]["detect"]]}
        if sc in ("S0", "S1"):
            dm = lambda lab: r[f"delim_{lab}|pool"]["mean"]
            rm = lambda lab: r[f"ratio_{lab}"]["mean"]
            r["decomp"] = {"delim": {"total_400": dm("c400"), "quad": dm("c400") - dm("cseg"), "calib": dm("cseg") - dm("tseg"), "resid": dm("tseg")},
                           "ratio": {"total_400": rm("c400") - 1, "quad": rm("c400") - rm("cseg"), "calib": rm("cseg") - rm("tseg"), "resid": rm("tseg") - 1}}
        out["scen"][sc] = r
    return out


def stage_assemble() -> None:
    t0 = time.time()
    miss = [t for t in tasks() if not chunk_path(*t).exists()]
    if miss:
        raise SystemExit(f"还缺 {len(miss)} 块：{miss[:5]}…")
    J, E, models, hinfo = load_all()
    nJ = len(models)
    fns = real_fns(J, E, models)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point, cols = {}, {}
        for x, (tb, nm, fn) in fns.items():
            point |= dict(zip(nm, fn(np.arange(len(J) if tb == "J" else len(E)))))
            dr = np.concatenate([np.load(chunk_path("real", c))[x] for c in range(B // B_CHUNK)])
            cols |= {n: dr[:, i] for i, n in enumerate(nm)}
        res = m137._res(point, cols)
        nf, ff = make_kcurve_fn(E, nJ, full=True)
        kfull = {n: float(v) for n, v in zip(nf, ff(np.arange(len(E)))) if n.startswith(("dk_", "drop_", "ddrop_", "rk_"))}
        A137 = json.loads(OLD.read_text("utf-8"))
        S137 = A137["stats"]
        tol = lambda a_, b_: float(np.max(np.abs(np.asarray(a_, float) - np.asarray(b_, float))))
        same = {x: tol([S137[x]["est"], *S137[x]["ci"]], [res[x]["est"], *res[x]["ci"]]) for x in SAME_KEYS}
        u1 = {x: {"old": {"est": S137[x]["est"], "ci": S137[x]["ci"]}, "new": {"est": res[x]["est"], "ci": res[x]["ci"]}} for x in U1_KEYS}
        u5 = u5_section(cols, point)
        for sub in SUBS:                                  # 超出（实测 − 零点 III）随 K 的变化：K = 9 对 K = 5、K = 3（同一重抽差）
            for g in EV:
                for k0 in (3, 5):
                    u5[f"dexcess|{sub}|{g}|{k0}-9"] = _diff_res(cols, point, f"ddk_n3|{sub}|{g}|9", f"ddk_n3|{sub}|{g}|{k0}")
        fam = families_section(E, nJ, point)
        u3 = u3_section(E, nJ, point)
        sim = sim_section(A137)
    out = {"meta": {"script": "experiments/analysis/138_majority_kcurve_null3.py", "author": AUTHOR, "generated_at": time.strftime("%Y-%m-%d %H:%M"),
                    "B": B, "seed": SEED, "cluster": "task", "n_universe": len(m134.task_universe()), "nodes": NODES, "nodes_137": 400,
                    "Ks": list(KS), "subsets": {K: len(m100.judge_subsets(nJ, K)) for K in KS}, "drops": [f"{a}-{b}" for a, b in DROPS],
                    "n_sim": N_SIM, "sim_seed": SIM_SEED, "B_sim": B_SIM, "models": models, "human_tag": hinfo["tag"], "groups": GROUPS,
                    "work_order": "openspec/changes/paper-rewrite/math-review-r4-recompute.md",
                    "review": "Project/review_reports/2026-10-20_论文v0.8-数学家-第四轮复审_v1.json UM1、u1、u3、u4、u5、u8",
                    "runtime_assemble_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "ens_items": len(E)}, "check_same_as_137_max": max(same.values()), "check_same_as_137": same,
           "u1": u1, "u5": u5, "kfull": kfull, "families": fam, "u3": u3, "sim": sim, "stats": res}
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）；与 137 不依赖求积的量最大差 {out['check_same_as_137_max']:.1e}")


# ================================================================ report（F1.1.2 技术版第 14 节 / 人话版发现十一；标记块追加）
TECH, PLAIN = m137.TECH, m137.PLAIN
TAG = "2026-10-20 数学家第四轮复审复算 R15"
MARK = "math-review-r4"
VL, ZH, SUB_ZH = m137.VL, m137.ZH, m137.SUB_ZH
_pc, _x, _ex, _b = m137._pc, m137._x, m137._ex, m137._b
FAM_ZH = {"logit": "logit 族（共用 a）", "lapse": "独立失误族", "coin": "硬币带族"}


def _fig_tech(A: dict, m98) -> str:
    St, fam, u3 = A["stats"], A["families"], A["u3"]
    plt = m98._plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 9.4))
    for c, s in enumerate(("unan", "all")):
        a_ = ax[0, c]
        for t, col, mk, lab in (("obs", "#7a1f22", "o", "实测"), ("n3", "#4c78a8", "D", "零点 III（逐 judge 校准）")):
            rs = [St[f"dk_{t}|{s}|pool|{K}"] for K in KS]
            m98.errbar(a_, np.array(KS) + (-.08 if t == "obs" else .08), rs, 100, col, mk, lab, 5, horiz=False)
            a_.plot(KS, [r["est"] * 100 for r in rs], "-", color=col, lw=.8)
        for f, col, ls in (("lapse", "#f28e2b", "--"), ("coin", "#9d9d9d", ":")):
            a_.plot(KS, [fam["kcurve"][f"{f}|{s}|pool|{K}"] * 100 for K in KS], ls, color=col, marker=".", label=FAM_ZH[f] + "（同 D1）")
        a_.axhline(St[f"dinf|{s}|pool"]["est"] * 100, color="#333", lw=.6, ls="-.", label="D∞")
        a_.set_xticks(KS)
        a_.set_xlabel("多数票的 judge 数 K")
        a_.set_ylabel("与人类样本多数不一致（%）")
        a_.set_title(f"({'ab'[c]}) {SUB_ZH[s]}（合并）：D_K", loc="left")
        a_.legend(fontsize=7, frameon=False)
    a_ = ax[1, 0]
    xs = np.arange(len(STRATA))
    vals = [("obs", "实测", "#7a1f22"), ("logit", FAM_ZH["logit"], "#4c78a8"), ("lapse", FAM_ZH["lapse"], "#f28e2b"), ("coin", FAM_ZH["coin"], "#9d9d9d")]
    for i, (f, lab, col) in enumerate(vals):
        a_.bar(xs + (i - 1.5) * .2, [fam["strata"][f"{f}|pool|{z}"] * 100 for z in STRATA], .2, color=col, label=lab)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a_.set_yscale("log")
    a_.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    a_.yaxis.set_minor_locator(NullLocator())
    a_.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a_.set_xticks(xs, ["5:0", "4:1", "3:2"])
    a_.set_ylabel("单 judge 与样本多数不一致（%，对数轴）")
    a_.set_title("(c) 按票数分层：实测对三族预测（全部项校准，合并）", loc="left")
    a_.legend(fontsize=7, frameon=False)
    a_ = ax[1, 1]
    ag = np.array(u3["a"])
    for g, col in (("gold", "#54a24b"), ("M1", "#e45756"), ("pool", "#4c78a8")):
        a_.plot(ag, np.array(u3[g]["elim"]) * 100, "-", color=col, label=VL[g])
        a_.plot([u3[g]["a_peak"]], [u3[g]["elim_peak"] * 100], "o", color=col, ms=4)
        if g != "pool":
            ac = u3[g]["a_cal"]
            a_.plot([ac], [np.interp(ac, ag, np.array(u3[g]["elim"])) * 100], "x", color=col, ms=7)
    a_.set_xscale("log")
    a_.xaxis.set_major_locator(FixedLocator([.1, .3, 1, 3, 10, 30]))
    a_.xaxis.set_minor_locator(NullLocator())
    a_.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a_.set_xlabel("共用斜率 a（对数轴；a = 1 即零点 I）")
    a_.set_ylabel("9 票预期消除比例（%）")
    a_.set_title("(d) 全票项：零点 III 的预期消除比例随 a（圆点 = 峰值，× = 实测校准的共用 a）", loc="left", fontsize=9)
    a_.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def tech_section(A: dict, m98) -> tuple[str, str]:
    """F1.1.2 技术版第 14 节 → (节 html, 摘要后指引框)。数字全部从 138 json 现读。"""
    St, u1, u5, fam, u3, sim, meta, kf = A["stats"], A["u1"], A["u5"], A["families"], A["u3"], A["sim"], A["meta"], A["kfull"]
    table, ul, figure = m98.table, m98.ul, m98.figure
    g, e = (lambda k: St[k]), (lambda k: St[k]["est"])
    on = lambda r: _b(_pc(r, 1, True), _ex(r))
    # ---- 14.2 u1
    U1R = (("elim_n3|unan|pool", "全票项 合并 预期消除比例", "%"), ("delim_n3|unan|pool", "全票项 合并 实测 − 零点 III", "pp"),
           ("elim_n3|unan|gold", "全票项 金标准 预期", "%"), ("elim_n3|unan|M2", "全票项 主观化 预期", "%"), ("elim_n3|unan|M4", "全票项 负向化 预期", "%"),
           ("delim_n3|unan|noM1", "全票项 去复合化 实测 − 零点 III", "pp"), ("elim_n3c|unan|pool", "全票项 合并 预期（共用 a）", "%"),
           ("elim_n3|all|pool", "全部项 合并 预期", "%"), ("dred_n3|all|pool", "全部项 可消部分 实测 − 零点 III", "pp"),
           ("ratio_n3|all", "全票项同错倍数（零点 III）合并", "×"), ("ratio_n3|M1", "  复合化", "×"), ("ratio_n3|noM1", "  去复合化合并", "×"),
           ("exu_n3|all", "全票项 σ̂²_η 超出零点 III（×10⁻²）合并", "e"), ("exu_n3|gold", "  金标准", "e"), ("exu_n3|M1", "  复合化", "e"))
    fmt = lambda r, u: _x(r) if u == "×" else _pc(r, 2 if u == "e" else 1, u in ("pp", "e"))
    rows_u1 = [[lab, fmt(u1[k]["old"], u), fmt(u1[k]["new"], u)] for k, lab, u in U1R]
    mx_same = A["check_same_as_137_max"]
    # ---- 14.3 K 曲线
    rows_k = []
    for s in SUBS:
        for v in EV:
            ks = lambda t: " / ".join(f"{e(f'dk_{t}|{s}|{v}|{K}') * 100:.2f}" for K in KS)
            rows_k.append([SUB_ZH[s] if v == "gold" else "", VL[v], int(e(f"n|{s}|{v}")), ks("obs"), ks("n3"),
                           _pc(g(f"drop_obs|{s}|{v}|5-9")), _pc(g(f"drop_n3|{s}|{v}|5-9")), on(g(f"ddrop_n3|{s}|{v}|5-9")),
                           " / ".join(_b(f"{e(f'ddk_n3|{s}|{v}|{K}') * 100:+.2f}", _ex(g(f"ddk_n3|{s}|{v}|{K}"))) for K in (3, 5, 9)),
                           _b(_pc(u5[f"dexcess|{s}|{v}|5-9"], 2, True), _ex(u5[f"dexcess|{s}|{v}|5-9"]))])
    rows_kf = [[SUB_ZH[s], " / ".join(f"{kf[f'dk_obs|{s}|pool|{K}'] * 100:.2f}" for K in KS), " / ".join(f"{kf[f'dk_n3|{s}|pool|{K}'] * 100:.2f}" for K in KS),
                f"{kf[f'drop_obs|{s}|pool|5-9'] * 100:.1f}", f"{kf[f'drop_n3|{s}|pool|5-9'] * 100:.1f}"] for s in SUBS]
    rows_fk = [[FAM_ZH[f], SUB_ZH[s], " / ".join(f"{fam['kcurve'][f'{f}|{s}|pool|{K}'] * 100:.2f}" for K in KS),
                f"{fam['kcurve'][f'elim|{f}|{s}|pool'] * 100:.1f}", f"{fam['kcurve'][f'drop|{f}|{s}|pool|5-9'] * 100:.1f}"]
               for s in SUBS for f in ("logit", "lapse", "coin")]
    # ---- 14.4 分层
    rows_st = []
    for v in EV:
        for z in STRATA:
            rows_st.append([VL[v] if z == 0 else "", ("5:0", "4:1", "3:2")[z], int(e(f"st_n|{v}|{z}")), _pc(g(f"st_obs|{v}|{z}"), 2),
                            f"{e(f'st_n3|{v}|{z}') * 100:.2f}", _b(_pc(g(f"st_d_n3|{v}|{z}"), 2, True), _ex(g(f"st_d_n3|{v}|{z}"))),
                            f"{e(f'st_n3c|{v}|{z}') * 100:.2f}", f"{fam['strata'][f'lapse|{v}|{z}'] * 100:.2f}", f"{fam['strata'][f'coin|{v}|{z}'] * 100:.2f}"])
    # ---- 14.5 u5
    rows_u5 = [[f"{x} 复合化 − {VL[v]}", *(_b(_x(u5[f"{y}|M1-{v}"]), _ex(u5[f"{y}|M1-{v}"])) for y in ("ratio_q", "ratio_mu", "ratio_n3", "ratio_n3c"))]
               for x, v in (("倍数", u) for u in [w for w in HV if w != "M1"] + ["noM1"])]
    rows_u5b = [[VL[v], *(_b(_pc(u5[f"{y}|{v}-gold"], 2, True), _ex(u5[f"{y}|{v}-gold"])) for y in ("exu_n3", "exu_n1", "exu_n3c", "eta0u_n3", "eta_u"))] for v in HV[1:]]
    # ---- 14.6 u3
    ag = np.array(u3["a"])
    at = lambda gname, x: np.interp(x, ag, np.array(u3[gname]["elim"]))
    rows_u3 = [[VL[v], *(f"{at(v, x) * 100:.1f}" for x in (0.5, 0.8, 1, 1.5, 2, 3, 5)), f"{u3[v]['a_peak']:.2f}（{u3[v]['elim_peak'] * 100:.1f}）",
                (f"{u3[v]['a_cal']:.2f}（{at(v, u3[v]['a_cal']) * 100:.1f}）" if "a_cal" in u3[v] else "—"), f"{u3[v]['dinf'] * 100:.2f}"] for v in EV]
    # ---- 14.7 u4
    sc_lab = {"S0": "S0 零点 I（a ≡ 1，τ = 0）", "S1": "S1 零点 III（a = 实测校准，τ = 0）", "S2": "S2 共享偏差 τ = 0.5", "S3": "S3 共享偏差 τ = 1.0"}
    SS = sim["scen"]
    rows_sim = [[sc_lab[sc], f"{SS[sc]['delim_c400|pool']['mean'] * 100:+.2f}", f"{SS[sc]['delim_cseg|pool']['mean'] * 100:+.2f}",
                 f"{SS[sc]['detect|pool']['sd_sim'] * 100:.2f} / {SS[sc]['detect|pool']['se_boot_mean'] * 100:.2f}",
                 f"{SS[sc]['detect|pool']['a_oracle']:.0%}", f"{SS[sc]['detect|pool']['b_ci']:.0%}", f"{SS[sc]['detect|pool']['c_se']:.0%}",
                 f"{SS[sc]['ratio_c400']['mean']:.3f} → {SS[sc]['ratio_cseg']['mean']:.3f}"] for sc in SS]
    rows_dec = [[sc_lab[sc], *(f"{SS[sc]['decomp'][x][y] * (100 if x == 'delim' else 1):+.{2 if x == 'delim' else 3}f}"
                               for x in ("delim", "ratio") for y in ("total_400", "quad", "calib", "resid"))] for sc in ("S0", "S1")]
    ck = sim["check_vs137"]
    ck_mx = max(max(d["delim_c400|pool"], d["ratio_c400"]) for d in ck.values())
    return _tech_text(A, locals()), _tech_box(A)


def _tech_text(A: dict, L: dict) -> str:
    St, u1, u5, fam, u3, sim, meta = A["stats"], A["u1"], A["u5"], A["families"], A["u3"], A["sim"], A["meta"]
    m98, table, ul, figure = L["m98"], L["table"], L["ul"], L["figure"]
    g, e = (lambda k: St[k]), (lambda k: St[k]["est"])
    fk = lambda f, s, x: fam["kcurve"][f"{x}|{f}|{s}|pool" + ("|5-9" if x == "drop" else "")]
    stp = lambda f, z: fam["strata"][f"{f}|pool|{z}"] * 100
    SS = sim["scen"]
    T = ["<h2>14 数学家第四轮复审复算 R15（v0.8 复审 UM1、u1、u3、u4、u5）：零点 III 的形状假设、收敛求积与 K 曲线</h2>",
         "<h3>14.1 理论：零点 III 是“条件独立 + 单 judge 校准 + 形状限制”的面板</h3>",
         "<p>零点 III 令 judge j 的倾向 p_j = g_{a_j}(q) = expit(a_j·logit q)，给定 q 各 judge 条件独立、与人类票独立，a_j 使单次一致率等于实测（第 13 节）。"
         "a_j ≠ 1 时按本文定义 σ²_η &gt; 0，它没有的只是<b>给定判定项的条件相关</b>，因此应称“条件独立面板”，不称“无共享偏差”。</p>"
         "<p><b>不加形状限制时消除比例的零点不可识别</b>。倾向只是 q 的函数、给定 q 条件独立的面板，可以在同一个 D_1 下给出任意小的消除比例："
         "硬币带族 g_c(q) = ½（|q − ½| &lt; c），否则 1{q &gt; ½}（<code>coin_band_response</code>）成员倾向逐点 ∈ {0, ½, 1}，任意奇数 K 的多数票分布与单个成员相同，"
         "D_K ≡ D_1、消除比例 = 0；独立失误族 g_ε(q) = ε + (1 − 2ε)·1{q &gt; ½}（<code>lapse_response</code>）则把错误均匀撒在各票数层，消除比例比 logit 族更大。"
         "零点 III 选的 logit 族介于两者之间（平滑、单调、与人类同一难度次序）。三族都能精确复现实测 D_1（<code>calibrate_response_family</code>），"
         "区分它们靠<b>按票数分层的单 judge 不一致率</b>：硬币带要求错误集中在 4:1、3:2 层，独立失误要求 5:0 层的错误与 4:1 层同量级。</p>"
         "<p>“投票消不掉这部分”的直接读数是 <b>K 曲线</b> D_K（K = 1, 3, 5, 7, 9，子集同图 2(d)）：多出的不一致（实测 − 零点）是否随 judge 增多而减少。"
         "“再降比例”1 − D_9/D_5（<code>further_drop</code>）同样依赖形状（硬币带为 0），须与分层诊断合读。"
         "u3：消除比例关于共用斜率 a 不单调（a → 0 硬币、a → ∞ 真多数判定者两端都 → 0），见 14.6。</p>",
         figure(_fig_tech(A, m98), "(a)(b) 全票项 / 全部项合并的 D_K：深红 = 实测，蓝 = 零点 III（逐 judge 校准），均为 95% 任务簇 CI；橙虚线 = 独立失误族、灰点线 = 硬币带族（同 D_1，点估计）；"
                "点划线 = D∞。(c) m = 5 项按票数分层的单 judge 不一致率：实测对三族预测（各族在全部项上校准到实测 D_1）。(d) 全票项零点 III 预期消除比例随共用 a。"),
         "<h3>14.2 u1：求积收敛后的头条数字（旧值 → 新值）</h3>",
         f"<p>137 用 400 个等概率分位中点对后验 Beta(α + k, β + m − k) 求积；全票项后验（β ≈ 0.11–0.21）的质量贴在 q = 1，决定 D_9 / D∞ 的 q &lt; ½ 薄尾只落几个点。"
         f"改用 <code>identifiability.beta_posterior_quadrature</code>（{meta['nodes']}：以 q = ½ 为界、向两端与 ½ 几何分级的复合 Gauss，最内段 Gauss–Jacobi 吸收端点幂奇性；"
         "单测中对 200,000 个分位中点与闭式 BetaBin 的误差 &lt; 1e-7，400 个中点 &gt; 5e-5）。其余代码原样 import 137，"
         f"同表、同种子 {meta['seed']}、同簇全集 {meta['n_universe']}、B = {meta['B']}（分 {B // B_CHUNK} 块并行，<code>stats.joint_cluster_bootstrap_chunk</code> 拼接与一次性调用逐次相同）"
         f"⇒ 与 137 是<b>同一组重抽</b>：不依赖求积的量（实测、零点 I / II）与 137 逐位相同（最大差 {L['mx_same']:.0e}）。</p>",
         table(["统计量", "137（400 个分位中点）", "138（收敛求积）"], L["rows_u1"]),
         "<h3>14.3 K 曲线：多出的不一致不随 judge 增多而减少吗（UM1）</h3>",
         "<p>合议表（9 judge 齐全）上 K = 1, 3, 5, 7, 9，每个 K 的子集与图 2(d) 相同（全部组合 ≤ 36 全取，否则固定种子抽 36）；零点 III 的 a 逐 judge、逐版本、逐项集在每次重抽内重校准，"
         "K = 1 时零点与实测按构造相等。D 单位 %，差值 pp；加粗 = 同一重抽差值区间不含 0。末列为“超出”（实测 − 零点 III）从 K = 5 到 K = 9 的变化。</p>",
         table(["项集", "版本", "项数", "D_K 实测（K = 1/3/5/7/9）", "D_K 零点 III", "再降 5→9 实测", "再降 5→9 零点 III", "差", "超出 K = 3 / 5 / 9", "超出变化 5→9"], L["rows_k"]),
         "<p>审稿人口径（每个 K 取全部 C(9, K) 个子集，点估计）：</p>",
         table(["项集（合并）", "D_K 实测", "D_K 零点 III", "再降 5→9 实测（%）", "零点 III（%）"], L["rows_kf"]),
         "<p>同一 D_1 下三个响应曲线族（共用参数，点估计）的 D_K：</p>",
         table(["族", "项集（合并）", "D_K（K = 1/3/5/7/9，%）", "9 票消除比例（%）", "再降 5→9（%）"], L["rows_fk"]),
         ul([f"全票项合并：实测 D_5 → D_9 再降 {_pc(g('drop_obs|unan|pool|5-9'))}%，零点 III {_pc(g('drop_n3|unan|pool|5-9'))}%，差 {_pc(g('ddrop_n3|unan|pool|5-9'), 1, True)}"
             f"（全部子集点估计 {A['kfull']['drop_obs|unan|pool|5-9'] * 100:.1f}% 对 {A['kfull']['drop_n3|unan|pool|5-9'] * 100:.1f}%，复现审稿人 14% 对 36%）。",
             f"“超出”随 K：K = 3 / 5 / 9 为 {e('ddk_n3|unan|pool|3') * 100:+.2f} / {e('ddk_n3|unan|pool|5') * 100:+.2f} / {e('ddk_n3|unan|pool|9') * 100:+.2f} pp，"
             f"5 → 9 变化 {_pc(u5['dexcess|unan|pool|5-9'], 2, True)} pp：多出的部分在 K ≥ 5 后不再随 judge 增多而减少。",
             f"<b>形状依赖</b>：再降比例的零点值依族而变——logit 族 {fk('logit', 'unan', 'drop') * 100:.0f}%、独立失误族 {fk('lapse', 'unan', 'drop') * 100:.0f}%（它在 K = 5 已接近 D∞，几乎无可再降）、"
             f"硬币带族 0%。所以“14% 对 36%”的对比只在 logit 族下成立；独立失误族下零点的再降比例反而低于实测，但它的 D_K 水平更低（D_9 {fam['kcurve']['lapse|unan|pool|9'] * 100:.2f}% 对实测 {e('dk_obs|unan|pool|9') * 100:.2f}%），"
             f"预期消除比例 {fk('lapse', 'unan', 'elim') * 100:.0f}%（logit 族 {fk('logit', 'unan', 'elim') * 100:.0f}%）。跨族稳健的读法是 D_K 的水平差与“超出不随 K 减少”，不是再降比例本身。",
             f"全部项合并：再降 5→9 实测 {_pc(g('drop_obs|all|pool|5-9'))}%、零点 III {_pc(g('drop_n3|all|pool|5-9'))}%，差 {_pc(g('ddrop_n3|all|pool|5-9'), 1, True)}。"]),
         "<h3>14.4 按票数分层的形状诊断</h3>",
         "<p>m = 5 项按少数票数分层（5:0、4:1、3:2），比较实测单 judge 不一致率与各族预测；logit 族的 a 在<b>全部项</b>上逐 judge 校准（列“零点 III”，差值带同一重抽 CI）或共用，"
         "独立失误与硬币带各用一个共用参数在全部项上校准到实测 D_1（点估计）。三族在全部项上的 D_1 都等于实测，差别只在错误落在哪一层。</p>",
         table(["版本", "层", "行数", "实测（%）", "零点 III", "实测 − 零点 III（pp）", "logit 共用 a", "独立失误", "硬币带"], L["rows_st"]),
         ul([f"合并：5:0 层实测 {stp('obs', 0):.2f}%，logit {stp('logit', 0):.2f}%、独立失误 {stp('lapse', 0):.2f}%、硬币带 {stp('coin', 0):.2f}%；"
             f"4:1 层实测 {stp('obs', 1):.1f}%，三族 {stp('logit', 1):.1f}% / {stp('lapse', 1):.1f}% / {stp('coin', 1):.1f}%。"
             f"实测落在 logit 族与独立失误族<b>之间</b>，硬币带族在两层上都离实测最远（5:0 低估、4:1 高估得更多）。",
             "读法：使消除比例零点变小的那类形状（错误集中在人类较不清楚的项上）与数据方向相反；与数据相容的两族给出的全票项预期消除比例为 "
             f"{fk('logit', 'unan', 'elim') * 100:.0f}%（logit）到 {fk('lapse', 'unan', 'elim') * 100:.0f}%（独立失误），实测 {e('elim_obs|unan|pool') * 100:.0f}%。"
             "分层是点对点比较，族的集合也不穷尽，这条诊断是支持证据，不是识别。"]),
         "<h3>14.5 u5：同一重抽上的版本差</h3>",
         table(["差值", "零点 I", "零点 II", "零点 III", "零点 III（共用 a）"], L["rows_u5"]),
         table(["版本 − 金标准（×10⁻²）", "超出零点 III", "超出零点 I", "超出零点 III（共用 a）", "零点 III 本身", "全票项 σ̂²_η"], L["rows_u5b"]),
         ul([f"复合化的同错倍数与其他版本之差（零点 III）：" + "、".join(f"{VL[v]} {_x(u5[f'ratio_n3|M1-{v}'])}" for v in [w for w in HV if w != 'M1'] + ['noM1'])
             + "——“三种零点下都最高”只是点估计排序。",
             f"写法放大的直接检验 Δ(σ̂²_η − 零点 III) 复合化 − 金标准 {_pc(u5['exu_n3|M1-gold'], 2, True)}；零点 III 本身之差 {_pc(u5['eta0u_n3|M1-gold'], 2, True)}。"
             f"其余版本 − 金标准：" + "、".join(f"{VL[v]} {_pc(u5[f'exu_n3|{v}-gold'], 2, True)}" for v in HV[2:]) + "。"]),
         "<h3>14.6 u3：预期消除比例随共用 a 的曲线</h3>",
         table(["版本（全票项）", *(f"a = {x}" for x in (0.5, 0.8, 1, 1.5, 2, 3, 5)), "峰值 a（消除 %）", "实测校准 a（消除 %）", "D∞（%）"], L["rows_u3"]),
         ul([f"合并曲线峰值在 a ≈ {u3['pool']['a_peak']:.2f}（{u3['pool']['elim_peak'] * 100:.1f}%），两端 → 0；“比人更果断 ⇒ 预期消除比例更小”只在 a 高于峰值一侧成立。"
             "全票项 D∞ 接近 0 只说明几乎全部不一致都是可消的（可消份额 ≈ 1），K = 9 的预期仍只有约八成。"]),
         "<h3>14.7 u4：头条统计量的水平、功效与偏差来源</h3>",
         f"<p>复现 137 的仿真数据（同种子 {meta['sim_seed']}、同生成顺序；每情景 {meta['n_sim']} 份；137 口径的仿真均值与 137 json 的最大差 {L['ck_mx']:.0e}）。"
         f"每份数据上对头条统计量 delim_n3|unan|pool（全票项合并 实测 − 零点 III 的消除比例差）做 B = {sim['B_sim']} 的任务簇 bootstrap。"
         "检出规则三种：(a) 137 原规则，偏离 &gt; 1.96 × 该情景仿真 SD（oracle SE）；(b) 单份数据的 bootstrap 95% 区间上端 &lt; 0；(c) 点估计 / bootstrap SE &lt; −1.96。</p>",
         table(["情景", "均值（400 中点，pp）", "均值（收敛求积）", "仿真 SD / 平均 bootstrap SE（pp）", "检出 (a)", "检出 (b)", "检出 (c)", "同错倍数均值 400 → 收敛"], L["rows_sim"]),
         "<p>偏差拆分（零点成立的两个情景）：总偏差（400 个中点）= 求积（400 → 收敛）+ 同数据校准（校准 a → 真 a）+ 剩余（真 a 下的偏差：先验现拟合、比值非线性）。</p>",
         table(["情景", "消除比例差 总（pp）", "求积", "校准", "剩余", "同错倍数 − 1 总", "求积", "校准", "剩余"], L["rows_dec"]),
         ul([f"头条统计量的水平：S0 / S1 下检出 (b) {SS['S0']['detect|pool']['b_ci']:.0%} / {SS['S1']['detect|pool']['b_ci']:.0%}；功效：τ = 0.5 / 1.0 下 (b) "
             f"{SS['S2']['detect|pool']['b_ci']:.0%} / {SS['S3']['detect|pool']['b_ci']:.0%}（(a) {SS['S2']['detect|pool']['a_oracle']:.0%} / {SS['S3']['detect|pool']['a_oracle']:.0%}）。",
             f"S1 下同错倍数的向上偏差 {SS['S1']['decomp']['ratio']['total_400']:+.3f} 中，求积 {SS['S1']['decomp']['ratio']['quad']:+.3f}、同数据校准 {SS['S1']['decomp']['ratio']['calib']:+.3f}、"
             f"剩余 {SS['S1']['decomp']['ratio']['resid']:+.3f}；S0 下分别为 {SS['S0']['decomp']['ratio']['quad']:+.3f} / {SS['S0']['decomp']['ratio']['calib']:+.3f} / {SS['S0']['decomp']['ratio']['resid']:+.3f}。"]),
         "<h3>14.8 结论层变化</h3>",
         ul([f"<b>u1</b>：全票项合并预期消除比例 {u1['elim_n3|unan|pool']['old']['est'] * 100:.1f}% → {_pc(g('elim_n3|unan|pool'))}%，"
             f"实测 {_pc(g('elim_obs|unan|pool'))}%，差 {_pc(g('delim_n3|unan|pool'), 1, True)}；同错倍数（零点 III）合并 {u1['ratio_n3|all']['old']['est']:.2f} → {_x(g('ratio_n3|all'))}。",
             f"<b>UM1</b>：K 曲线复现审稿人（实测 5→9 再降 {e('drop_obs|unan|pool|5-9') * 100:.0f}%，零点 III {e('drop_n3|unan|pool|5-9') * 100:.0f}%）；多出的不一致在 K ≥ 5 后不随 judge 增多而减少。"
             "但再降比例的零点值依赖曲线族，跨族稳健的是水平差；分层诊断排除了使零点变小的硬币带方向。",
             "<b>u3 / u4 / u5</b>：见 14.5–14.7。本节只进实验报告，论文改稿由主 session 另行处理。"])]
    return "".join(T)


def _tech_box(A: dict) -> str:
    St = A["stats"]
    e = lambda k: St[k]["est"]
    return (f'<div class="pending"><b>{TAG}（{AUTHOR}，工单 math-review-r4-recompute.md）</b>：零点 III 改用收敛求积后，全票项合并预期消除比例 '
            f"{A['u1']['elim_n3|unan|pool']['old']['est'] * 100:.1f}% → {e('elim_n3|unan|pool') * 100:.1f}%（实测 {e('elim_obs|unan|pool') * 100:.1f}%）；"
            f"K 曲线 5 → 9 再降 实测 {e('drop_obs|unan|pool|5-9') * 100:.0f}% 对零点 III {e('drop_n3|unan|pool|5-9') * 100:.0f}%（依赖曲线族）；详见第 14 节。</div>")


def plain_section(A: dict, m98) -> tuple[str, str]:
    """F1.1.2 人话版发现十一（只读 138 json，与技术版第 14 节同源）→ (节, 开头指引框)。"""
    St, fam = A["stats"], A["families"]
    e = lambda k: St[k]["est"]
    plt = m98._plt()
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2))
    for t, col, lab in (("obs", "#7a1f22", "真实的 9 个 judge"), ("n3", "#4c78a8", "同样准、但各错各的 judge")):
        ys = [e(f"dk_{t}|unan|pool|{K}") * 100 for K in KS]
        ax.plot(KS, ys, "o-", color=col, label=lab)
        for K, y in zip(KS, ys):
            ax.text(K, y + .07, f"{y:.1f}", ha="center", fontsize=8, color=col)
    ax.set_xticks(KS)
    ax.set_xlabel("参与投票的 judge 个数")
    ax.set_ylabel("投票结果和 5 人一致意见不同（%）")
    ax.set_ylim(0, 2.9)
    ax.legend(frameon=False)
    ax.set_title("5 人全同意的题：judge 越多，错得越少吗？", loc="left")
    img = m98.fig_png(plt, fig)
    sec = f"""
<h2>发现十一（2026-10-20 数学家第四轮复审复算）：多加 judge 投票，多出来的那部分错误几乎不减少</h2>
<figure><img src="{img}" alt="投票人数与不一致率"></figure>
<p class="big">在 5 个人全同意的题上，单个 judge 约有 {e('dk_obs|unan|pool|1'):.1%} 的时候和这 5 人不一致。如果 judge 们各错各的（单个准确度不变），
5 个 judge 投票应把它降到约 {e('dk_n3|unan|pool|5'):.1%}、9 个降到约 {e('dk_n3|unan|pool|9'):.1%}；真实的 judge 是 {e('dk_obs|unan|pool|5'):.1%} 和 {e('dk_obs|unan|pool|9'):.1%}。
从 5 个加到 9 个，真实 judge 只再降约 {e('drop_obs|unan|pool|5-9'):.0%}，各错各的 judge 应再降约 {e('drop_n3|unan|pool|5-9'):.0%}。
真实 judge 比“各错各的”多出来的那部分（5 个时约 {e('ddk_n3|unan|pool|5') * 100:.2f}、9 个时约 {e('ddk_n3|unan|pool|9') * 100:.2f} 个百分点）几乎没变——这才是“投票消不掉”的确切意思。</p>
<p class="big">两处要说清楚的：(1) “各错各的 judge”不等于“没有共同偏差”：它们只是看到同一道题后彼此不受影响，还假定了 judge 觉得难的题和人觉得难的题是同一批。
如果完全不做这个假定，“应该消掉多少”是算不出来的——比如一种 judge 只在人有点犹豫的题上乱猜，投多少票都消不掉。我们按“人投票是 5:0、4:1 还是 3:2”分开看了 judge 的错误，
真实 judge 在 5:0 的题上错得比这种“乱猜型”多、在 4:1 的题上错得少，和它正好相反，所以这条反例不符合数据。(2) 之前的计算方法在“人很确定”的题上精度不够，
9 个 judge 应消掉的比例从约 {A['u1']['elim_n3|unan|pool']['old']['est']:.0%} 修正为约 {e('elim_n3|unan|pool'):.0%}（实际约 {e('elim_obs|unan|pool'):.0%}），结论不变。</p>
<div class="box big"><b>对论文的意思：</b>“投票消不掉这部分”可以写，但要写成“多出来的这部分不随 judge 增多而减少”，并把“各错各的”这一比较对象的假定写清楚；
“从 5 到 9 再降 {A['kfull']['drop_obs|unan|pool|5-9']:.0%} 对 {A['kfull']['drop_n3|unan|pool|5-9']:.0%}”（取全部 judge 组合）这组数依赖上面那个难度假定（换一种同样合理的假定，后者会变成约 {fam['kcurve']['drop|lapse|unan|pool|5-9']:.0%}），
更稳的说法是多出来的部分基本不变。细节见技术版第 14 节。</div>
"""
    box = (f'<div class="box big"><b>2026-10-20 补充（发现十一）：</b>5 人全同意的题上，从 5 个 judge 加到 9 个，真实 judge 多出来的错误几乎不减少；'
           f"9 个 judge 应消掉的比例修正为约 {e('elim_n3|unan|pool'):.0%}（实际约 {e('elim_obs|unan|pool'):.0%}）。</div>")
    return sec, box


def stage_report() -> None:
    """F1.1.2 技术版第 14 节 / 人话版发现十一（有标记则原位替换），技术版版本记录登记一行。"""
    m98r = _load("m98r", "experiments/analysis/98_three_layer.py")
    A = json.loads(OUT.read_text("utf-8"))
    now = time.strftime("%Y-%m-%d %H:%M")
    St = A["stats"]
    sec, box = tech_section(A, m98r)
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, '<p class="meta">模型（本文）')
    last = m98r.read_version_log(TECH)[-1]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（{AUTHOR}，工单 openspec/changes/paper-rewrite/math-review-r4-recompute.md，依据 v0.8 数学家第四轮复审 UM1、u1、u3、u4、u5）："
               "新增第 14 节与摘要后指引框：零点 III 的形状假设与不可识别反例（硬币带 / 独立失误族）、收敛求积重报第 13 节零点 III 各量（旧值 → 新值）、"
               "K = 1–9 曲线与 5 → 9 再降比例、按票数分层的形状诊断、同一重抽的版本差、预期消除比例随 a 的曲线、头条统计量的 bootstrap 检出与偏差拆分。"
               f"全票项合并预期消除比例 {A['u1']['elim_n3|unan|pool']['old']['est'] * 100:.1f}% → {St['elim_n3|unan|pool']['est'] * 100:.1f}%；"
               "第 0–13 节数字不变（第 13 节零点 III 列以第 14.2 节为准）；本节由 138_majority_kcurve_null3.py --stage report 追加")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(A, m98r)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现十一由 <code>experiments/analysis/138_majority_kcurve_null3.py --stage report</code> 追加'
                            f"（{AUTHOR}，{now}），数字读 138 的 json，与技术版第 14 节同源。</p>", "<h2>还没搞清楚的</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>我们想验证什么</h2>")
    libio.atomic_write_text(PLAIN, p)
    for x in (TECH, PLAIN):
        print(f"[报告] {x}")


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["launch", "worker", "assemble", "report", "status"], required=True)
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    if a.stage == "launch":
        return stage_launch(a.workers)
    if a.stage == "worker":
        return stage_worker(a.wid)
    if a.stage == "status":
        done = [t for t in tasks() if chunk_path(*t).exists()]
        print(f"完成 {len(done)} / {len(tasks())}（real {sum(t[0] == 'real' for t in done)}，sim {sum(t[0] == 'sim' for t in done)}）")
        return None
    if a.stage == "assemble":
        return stage_assemble()
    return stage_report()


if __name__ == "__main__":
    main()
