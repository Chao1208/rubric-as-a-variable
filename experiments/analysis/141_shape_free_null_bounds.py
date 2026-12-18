#!/usr/bin/env python3
"""数学家第五轮复审复算 R16（v0.9 复审 v2 / v3 / v4 / v7）：不设响应曲线形状时零点 III 各量的确界。

撰写者：develop agent（数学家第五轮复审复算）　时间：2026-10-20 22:50
工单：openspec/changes/paper-rewrite/math-review-r5-recompute.md。只用已有判定，不调用大模型；128–140 不改，只 import。

理论（先写进 F1.1.2 技术版第 15.1 节）：
    面板 = 全部 judge 共用一条响应曲线 g(q)，给定 q 条件独立，g 单调不减、与人类同侧；约束 = 按票数分层（5:0 / 4:1 / 3:2）的
    单 judge 不一致率。四种约束集：A 三层精确；B 4:1 取 95% 区间上端（5:0、3:2 精确）；C 4:1 取下端；D 5:0 精确、4:1 与 3:2 落在
    各自 95% 区间内（5:0 层就是全票项，D_1 固定 = 实测，消除比例的分母与头条相同）。g 离散为 q 网格上的分段常数
    （`identifiability.shape_q_grid`，含审稿人 64 段网格的断点 ⇒ 审稿人的面板在类内）。
    D_K（K = 3, 5, 7, 9）与同错零点的 inf / sup：`shape_free_bound`（空间分支定界，结点 LP 上界严格、LP 解可行）；
    消除比例 = 1 − D_9/D_1（D_1 固定 ⇒ 由 D_9 的确界直接得到）；同错倍数 = 实测同错 / 零点（零点的 inf / sup 换算）；
    再降比例 1 − D_9/D_5 是比值：`shape_free_ratio_bound`（Dinkelbach + 二分），可行值另由 `shape_free_primal` 多起点给出；
    其严格外界另取 1 − sup D_9 / inf D_5 与 1 − inf D_9 / sup D_5 中更紧者（两者都由 D_K 的确界推出）。
    确界只对所用网格上的分段常数类成立；网格嵌套加密（10/20 → 20/40 → 40/80）报 D_9 与同错零点的收敛。
v3：头条零点（全票项校准的逐 judge 斜率 / 共用斜率）本身在各票数层的单 judge 不一致率预测，与 138 的全部项校准并列。
v4：硬币带族改用闭式 D_1（`coin_band_disagreement`），`calibrate_response_family` 校验 |D_1 − 目标|；重报 138 中硬币带的各数。
v7：138 仿真块的偏差拆分（S0 / S1）原样读出。
并行：任务（约束集 × 量 × 方向 × 网格）由 tmux 持有的多个 worker 原子认领（O_EXCL 锁文件，同 138），各写一个 json，已完成跳过；
    launcher 先清孤儿与陈旧锁。
产出：results/analysis/141_shape_free_null_bounds.json；`--stage report` 追加 F1.1.2 技术版第 15 节 / 人话版发现十二。
用法（工作区根目录）：
    .venv/bin/python experiments/analysis/141_shape_free_null_bounds.py --stage launch [--workers 9]
    .venv/bin/python experiments/analysis/141_shape_free_null_bounds.py --stage status|assemble|report
"""
from __future__ import annotations

import argparse
import re
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, identifiability as I, io as libio  # noqa: E402
from lib.gateway import kill_orphans  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m138 = _load("m138", "experiments/analysis/138_majority_kcurve_null3.py")
HV, POOLS = m138.HV, m138.POOLS
RES = REPO / "results/analysis"
OUT = RES / "141_shape_free_null_bounds.json"
A138 = m138.OUT
CHUNKS = RES / "141_chunks"
LOG = RES / "141_shape_free_null_bounds.log"
AUTHOR = "develop agent（数学家第五轮复审复算）"
TMUX = "r16_141"
GRIDS = {"g1": (10, 20), "g2": (20, 40), "g3": (40, 80)}
MAIN = "g2"
SETS = ("A", "B", "C", "D")
SET_ZH = {"A": "三层精确", "B": "4:1 取 95% 区间上端", "C": "4:1 取 95% 区间下端", "D": "5:0 精确，4:1、3:2 在 95% 区间内"}
# 审稿人（第五轮）64 段网格的断点：放进每个网格 ⇒ 审稿人的可行例子在分段常数类内
RV_EDGES = np.unique(np.r_[np.linspace(0, 1, 41), 1 - np.geomspace(1e-6, 0.01, 12), np.geomspace(1e-6, 0.01, 12)])
TOL, T_LIMIT, N_LIMIT = 1e-7, 1500.0, 40000
RATIO_LIMIT, RATIO_ITERS = 400.0, 6


# ================================================================ 问题装配
def problem(grid_key: str) -> dict:
    """合议表（9 judge 齐全）m = 5 项按 (版本, k) 分组；后验 Beta(α_v + k, β_v + 5 − k)（逐版本 EB，同 138）。"""
    J, E, models, _ = m138.load_all()
    nJ = len(models)
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    v = E["version"].to_numpy()
    keys, ab = [], []
    for vv in HV:
        r = np.flatnonzero(v == vv)
        al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
        for kk in range(6):
            keys.append((vv, kk))
            ab.append((al + kk, be + 5 - kk))
    gid = {x: i for i, x in enumerate(keys)}
    r5 = np.flatnonzero(m == 5)
    grp = np.array([gid[(v[i], int(k[i]))] for i in r5])
    o = np.array([1.0 if kk > 2.5 else 0.0 for _, kk in keys])
    sm = np.minimum(k[r5], 5 - k[r5])

    def w_of(msk):
        w = np.bincount(grp[msk], minlength=len(keys)).astype(float)
        return w / w.sum()
    G = I.shape_q_grid(ab, *GRIDS[grid_key], extra=RV_EDGES)
    wU = w_of(sm == 0)
    fun = {f"D{K}": I.shape_functional(o, wU, K) for K in (1, 3, 5, 7, 9)}
    fun["co"] = I.shape_functional(o, wU, kind="coerr")
    for z in (0, 1, 2):
        fun[f"z{z}"] = I.shape_functional(o, w_of(sm == z), 1)
    d1i = (1 - F.majority_agreement(Y, q[:, None])).mean(1)[r5]
    obs = {z: float(d1i[sm == z].mean()) for z in (0, 1, 2)}
    St = json.loads(A138.read_text("utf-8"))["stats"]
    ci = {z: St[f"st_obs|pool|{z}"]["ci"] for z in (0, 1, 2)}
    U = r5[sm == 0]
    Eu = (Y[U] != (q[U] > .5)[:, None]).astype(float)
    co_obs = float(np.mean([(Eu[:, a] * Eu[:, b]).mean() for a, b in itertools.combinations(range(nJ), 2)]))
    dk_obs = {K: float(1 - np.mean(F.ensemble_majority_agreement(Y[U], q[U], [list(c) for c in itertools.combinations(range(nJ), K)])))
              for K in (1, 3, 5, 7, 9)}
    return {"G": G, "fun": fun, "obs": obs, "ci": ci, "co_obs": co_obs, "dk_obs": dk_obs, "n": {z: int((sm == z).sum()) for z in (0, 1, 2)}}


def constraints(P: dict, s: str) -> list:
    f, obs, ci = P["fun"], P["obs"], P["ci"]
    ex = lambda z: (f[f"z{z}"], obs[z], obs[z])
    if s == "A":
        return [ex(0), ex(1), ex(2)]
    if s in ("B", "C"):
        e = ci[1][1] if s == "B" else ci[1][0]
        return [ex(0), (f["z1"], e, e), ex(2)]
    return [ex(0), (f["z1"], *ci[1]), (f["z2"], *ci[2])]


def seg_mid(G: dict) -> np.ndarray:
    e = G["q_edges"]
    return (e[:-1] + e[1:]) / 2


def reviewer_panels(G: dict) -> dict:
    """审稿人第五轮的两个可行例子（64 段分段常数；本网格含其全部断点 ⇒ 逐段映射精确）。只读其 npy 副本（data/aux/r16/）。"""
    d = ROOT / "data/aux/r16"
    idx = np.clip(np.searchsorted(RV_EDGES, seg_mid(G), side="right") - 1, 0, len(RV_EDGES) - 2)
    out = {}
    for nm, fn, row in (("rv_min_elim_sharp", "rv5_shape_g2.npy", 1), ("rv_fit_box", "rv5_fit_box.npy", None)):
        p = d / fn
        if p.exists():
            a = np.load(p)
            out[nm] = (a[row] if row is not None else a)[idx]
    return out


def logit_common(P: dict) -> tuple:
    """网格上共用斜率 logit 曲线、在全票项上校准到实测 D_1（审稿人参照：头条零点的共用斜率版）。"""
    from scipy.optimize import brentq
    G, f = P["G"], P["fun"]
    qm = seg_mid(G)
    gb = lambda b: I.logit_slope_response(qm, b)
    b = brentq(lambda b: I.shape_eval(f["D1"], G["M"], gb(b)) - P["obs"][0], .05, 20)
    return b, gb(b)


# ================================================================ 任务
QTY = ("D3", "D5", "D7", "D9", "co")


def tasks() -> list:
    t = [("bound", g, s, x, sg) for g in ("g1", "g2") for s in SETS for x in QTY for sg in (1, -1)]
    t += [("bound", "g3", s, x, sg) for s in ("A", "D") for x in ("D9", "co") for sg in (1, -1)]
    t += [("ratio", MAIN, s, "drop", sg) for s in SETS for sg in (1, -1)]
    return t


def tname(t) -> str:
    return "_".join(str(x) for x in t).replace("-1", "m1")


def run_task(t, cache: dict) -> dict:
    kind, gk, s, x, sg = t
    if gk not in cache:
        cache[gk] = problem(gk)
    P = cache[gk]
    G, f = P["G"], P["fun"]
    cons = constraints(P, s)
    init = [g for g in reviewer_panels(G).values() if I.shape_constraint_violation(G, cons, g) <= 1e-8]
    t0 = time.time()
    if I.shape_free_bound(G, f["z1"], cons, 1, tol=1e-6, max_nodes=50)["status"] == "infeasible":      # 约束集本身不可行（如 C）
        nan = float("nan")
        return {"lo": nan, "hi": nan, "status": "infeasible", "sec": 0.0, "at_g": None, "g": None, "task": list(t)}
    if kind == "bound":
        r = I.shape_free_bound(G, f[x], cons, sg, tol=TOL, max_nodes=N_LIMIT, time_limit=T_LIMIT, init=init)
        g = r["g"]
        out = {k: r[k] for k in ("lo", "hi", "status", "nodes", "sec", "lp_fail", "viol")}
    else:
        dr = I.shape_combine((1, f["D5"]), (-1, f["D9"]))
        cg = I.shape_coarsen(G, 80)
        qm = seg_mid(G)
        qc = np.array([qm[cg["block"] == b].mean() for b in range(cg["M"].shape[1])])
        rng = np.random.default_rng(141)
        starts = ([I.logit_slope_response(qc, b) for b in (.3, .6, 1, 1.5, 2.5, 5)] + [I.lapse_response(qc, e) for e in (.01, .03, .06)]
                  + [I.coin_band_response(qc, c) for c in (.05, .15, .3)] + [np.sort(rng.uniform(0, 1, qc.size)) for _ in range(6)])
        pr = I.shape_free_primal(cg, ("ratio", dr, f["D5"]), cons, starts, sg)
        seeds = ([pr["g"][cg["block"]]] if pr["g"] is not None else []) + init
        r = I.shape_free_ratio_bound(G, dr, f["D5"], cons, sg, rtol=1e-3, iters=RATIO_ITERS, seeds=seeds, tol=1e-8,
                                     max_nodes=N_LIMIT, time_limit=RATIO_LIMIT)
        g = r["g"]
        out = {k: r[k] for k in ("lo", "hi", "status", "iters", "d_min")} | {"primal": pr["val"], "sec": round(time.time() - t0, 1)}
    out["at_g"] = {k: I.shape_eval(fn, G["M"], g) for k, fn in f.items()} if g is not None else None
    out["g"] = None if g is None else np.asarray(g).tolist()
    out["task"] = list(t)
    return out


def _claim(path: Path) -> bool:
    """原子认领（O_CREAT | O_EXCL）；锁文件里的 pid 已死则夺锁（同 138 `_claim` 的判活逻辑，这里不复用其 ProcessLock 句柄）。"""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            txt = path.read_text().split()
            if not txt:                                      # 刚建、还没写 pid（建与写之间的空窗）→ 视为被持有
                return time.time() - path.stat().st_mtime > 120 and (path.unlink(missing_ok=True) or _claim(path))
            os.kill(int(txt[0]), 0)
            return False
        except (ProcessLookupError, ValueError):
            path.unlink(missing_ok=True)
            return _claim(path)
        except (PermissionError, FileNotFoundError):
            return False
    os.write(fd, f"{os.getpid()}\n".encode())
    os.close(fd)
    return True


def stage_worker(wid: int) -> None:
    log = lambda s_: print(f"[w{wid} {time.strftime('%H:%M:%S')}] {s_}", flush=True)
    cache = {}
    order = tasks()
    order = order[wid % len(order):] + order[: wid % len(order)]          # 错开起点
    for t in order:
        out = CHUNKS / f"{tname(t)}.json"
        lk = CHUNKS / f"{tname(t)}.lock"
        if out.exists() or not _claim(lk):
            continue
        try:
            if out.exists():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = run_task(t, cache)
            libio.atomic_write_json(out, r, indent=None, default=float)
            log(f"{tname(t)} 完成：[{r['lo']:.6g}, {r['hi']:.6g}] {r['status']}（{r['sec']}s）")
        except Exception as ex:                              # 记下失败，留给下次重跑
            log(f"{tname(t)} 失败：{type(ex).__name__}: {ex}")
        finally:
            lk.unlink(missing_ok=True)
    log("无剩余任务，退出")


def stage_launch(n_workers: int) -> None:
    me = Path(__file__).resolve()
    subprocess.run(["tmux", "kill-session", "-t", TMUX], capture_output=True)
    killed = kill_orphans(re.escape(str(me)) + r" --stage worker\b")
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for lk in CHUNKS.glob("*.lock"):
        lk.unlink()
    print(f"[launch] 清孤儿 {len(killed)} 个；清陈旧锁；任务 {len(tasks())}，已完成 {sum((CHUNKS / f'{tname(t)}.json').exists() for t in tasks())}")
    py = Path(sys.executable)
    env = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1"
    for w in range(n_workers):
        cmd = f"cd {ROOT} && {env} {py} {me} --stage worker --wid {w} >> {LOG} 2>&1"
        if w == 0:
            subprocess.run(["tmux", "new-session", "-d", "-s", TMUX, cmd], check=True)
        else:
            subprocess.run(["tmux", "new-window", "-t", TMUX, cmd], check=True)
    print(f"[launch] tmux 会话 {TMUX}：{n_workers} 个 worker；日志 {LOG}")


# ================================================================ v3 / v4 / v7（点估计，直接算）
STRATA = (0, 1, 2)


def v3_section(A: dict) -> dict:
    """头条零点（全票项校准：逐 judge 斜率 a{j}|unan|v、共用斜率 a_c|unan|v，138 stats）在 m = 5 各票数层的单 judge 不一致率预测，
    与 138 的全部项校准（st_n3 / st_n3c）并列；合并 = 各版本行数加权（同 138）。"""
    J, E, models, _ = m138.load_all()
    nJ = len(models)
    St = A["stats"]
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    vi = E["version"].to_numpy()
    out, nn = {}, {}
    for v in HV:
        r = np.flatnonzero(vi == v)
        al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
        agr = F.majority_agreement(Y[r], q[r][:, None])
        jj = np.tile(np.arange(nJ), len(r))
        kk, mm = np.repeat(k[r], nJ), np.repeat(m[r], nJ)
        a_j = np.array([St[f"a{j}|unan|{v}"]["est"] for j in range(nJ)])
        a_c = np.full(nJ, St[f"a_c|unan|{v}"]["est"])
        for lab, a in (("unan_j", a_j), ("unan_c", a_c)):
            rr = I.slope_agreement_by_stratum(kk, mm, jj, agr.ravel(), al, be, a, m138.NODES)
            for z in STRATA:
                h = rr["strata"].index(z)
                out[f"{lab}|{v}|{z}"] = float(rr["pred"][h])
                nn[(v, z)] = float(rr["n"][h])
    for g, vs in POOLS.items():
        for z in STRATA:
            w = np.array([nn[(v, z)] for v in vs])
            for lab in ("unan_j", "unan_c"):
                out[f"{lab}|{g}|{z}"] = float(w @ np.array([out[f"{lab}|{v}|{z}"] for v in vs]) / w.sum())
    for v in HV + list(POOLS):
        for z in STRATA:
            out[f"obs|{v}|{z}"] = St[f"st_obs|{v}|{z}"]["est"]
            out[f"all_j|{v}|{z}"] = St[f"st_n3|{v}|{z}"]["est"]
            out[f"all_c|{v}|{z}"] = St[f"st_n3c|{v}|{z}"]["est"]
            out[f"ci_obs|{v}|{z}"] = St[f"st_obs|{v}|{z}"]["ci"]
    out["a"] = {v: {"unan_c": St[f"a_c|unan|{v}"]["est"], "all_c": St[f"a_c|all|{v}"]["est"],
                    "unan_j": [St[f"a{j}|unan|{v}"]["est"] for j in range(nJ)], "all_j": [St[f"a{j}|all|{v}"]["est"] for j in range(nJ)]} for v in HV}
    return out


def v4_section(A: dict) -> dict:
    """硬币带族改用闭式 D_1（`coin_band_disagreement`），`calibrate_response_family`（d1_fn = 闭式，|D_1 − 目标| ≤ 1e-7 才 ok）逐版本、
    逐项集校准 c；D_K ≡ D_1；全部项校准的 c 给各票数层预测。旧值 = 138 families（固定节点 seg:12）。"""
    J, E, models, _ = m138.load_all()
    nJ = len(models)
    fam = A["families"]
    Y = E[[f"y{j}" for j in range(nJ)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    k = np.rint(q * m)
    un = I.unanimous_mask(k, m)
    vi = E["version"].to_numpy()
    out = {"theta": {}, "d1": {}, "ok": {}, "strata": {}, "old": {}}
    nk, ns = {}, {}
    for v in HV:
        r = np.flatnonzero(vi == v)
        al, be = F.beta_binomial_fit(k[r].astype(int), m[r].astype(int))
        for s in m138.SUBS:
            rr = r[un[r]] if s == "unan" else r
            d1 = float(1 - F.majority_agreement(Y[rr], q[rr][:, None]).mean())
            c = I.calibrate_response_family(k[rr], m[rr], al, be, I.coin_band_response, d1, (0.0, 0.5),
                                            d1_fn=lambda t, rr=rr: I.coin_band_disagreement(k[rr], m[rr], al, be, t))
            key = f"{s}|{v}"
            out["theta"][key], out["d1"][key], out["ok"][key] = c["theta"], c["d1"], c["ok"]
            out["d1"][f"obs|{key}"] = d1
            out["old"][key] = {"theta": fam["theta"][f"coin|{s}|{v}"], "d1": fam["kcurve"][f"coin|{s}|{v}|1"]}
            nk[(s, v)] = len(rr)
            if s == "all":
                m5 = rr[m[rr] == 5]
                sm = np.minimum(k[m5], 5 - k[m5])
                for z in STRATA:
                    rz = m5[sm == z]
                    ns[(v, z)] = len(rz)
                    out["strata"][f"{v}|{z}"] = I.coin_band_disagreement(k[rz], m[rz], al, be, c["theta"])
                    out["old"][f"strata|{v}|{z}"] = fam["strata"][f"coin|{v}|{z}"]
    for g, vs in POOLS.items():
        for s in m138.SUBS:
            w = np.array([nk[(s, v)] for v in vs], float)
            out["d1"][f"{s}|{g}"] = float(w @ np.array([out["d1"][f"{s}|{v}"] for v in vs]) / w.sum())
            out["d1"][f"obs|{s}|{g}"] = float(w @ np.array([out["d1"][f"obs|{s}|{v}"] for v in vs]) / w.sum())
            out["old"][f"{s}|{g}"] = {"d1": fam["kcurve"][f"coin|{s}|{g}|1"]}
        for z in STRATA:
            w = np.array([ns[(v, z)] for v in vs], float)
            out["strata"][f"{g}|{z}"] = float(w @ np.array([out["strata"][f"{v}|{z}"] for v in vs]) / w.sum())
            out["old"][f"strata|{g}|{z}"] = fam["strata"][f"coin|{g}|{z}"]
    out["max_abs_d1_err"] = max(abs(out["d1"][f"{s}|{v}"] - out["d1"][f"obs|{s}|{v}"]) for s in m138.SUBS for v in HV)
    out["old_max_abs_d1_err"] = max(abs(out["old"][f"{s}|{v}"]["d1"] - out["d1"][f"obs|{s}|{v}"]) for s in m138.SUBS for v in HV)
    return out


def v7_section(A: dict) -> dict:
    """138 仿真块（S0 / S1）的偏差拆分原样读出：同错倍数 − 1 与头条统计量 delim_n3|unan|pool 的 总（400 中点）/ 求积 / 校准 / 剩余。"""
    sc = A["sim"]["scen"]
    return {s: {"decomp": sc[s]["decomp"], "delim_cseg_mean": sc[s]["delim_cseg|pool"]["mean"], "ratio_cseg_mean": sc[s]["ratio_cseg"]["mean"]}
            for s in ("S0", "S1")}


# ================================================================ assemble
def _ld(t) -> dict | None:
    p = CHUNKS / f"{tname(t)}.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else None


def feasible_z1(P: dict) -> dict:
    """5:0 与 3:2 精确时，4:1 层单 judge 不一致率在该类面板上可取的范围（线性目标 ⇒ 结点 LP 精确，根结点收敛）。"""
    f, obs = P["fun"], P["obs"]
    cons = [(f["z0"], obs[0], obs[0]), (f["z2"], obs[2], obs[2])]
    lo = I.shape_free_bound(P["G"], f["z1"], cons, -1, tol=1e-10)
    hi = I.shape_free_bound(P["G"], f["z1"], cons, 1, tol=1e-10)
    return {"min": [lo["lo"], lo["hi"]], "max": [hi["lo"], hi["hi"]]}


def bounds_section(P_main: dict) -> dict:
    """逐 (网格, 约束集) 汇总：D_K 与同错零点的 inf / sup 区间 → 消除比例、同错倍数、再降比例的确界区间。
    记号：sup X ∈ [sup_lo, sup_hi]（sup_lo = 可行值，sup_hi = 严格上界）；inf X ∈ [inf_lo, inf_hi]（inf_hi = 可行值，inf_lo = 严格下界）。"""
    out = {}
    co_obs = P_main["co_obs"]
    d1 = P_main["obs"][0]
    for gk in GRIDS:
        for s in SETS:
            r = {}
            for x in QTY:
                for sg, nm in ((1, "sup"), (-1, "inf")):
                    d = _ld(("bound", gk, s, x, sg))
                    if d is not None:
                        r[f"{x}|{nm}"] = {k: d.get(k) for k in ("lo", "hi", "status", "nodes", "sec")} | {"at_g": d["at_g"]}
            if not r:
                continue
            fin = lambda x: x is not None and np.isfinite(x)
            if "D9|sup" in r and fin(r["D9|sup"]["lo"]):                 # 消除比例 1 − D9/D1，D1 = 实测（5:0 层精确或 D 集 5:0 精确）
                r["elim|inf"] = [1 - r["D9|sup"]["hi"] / d1, 1 - r["D9|sup"]["lo"] / d1]
            if "D9|inf" in r and fin(r["D9|inf"]["lo"]):
                r["elim|sup"] = [1 - r["D9|inf"]["hi"] / d1, 1 - r["D9|inf"]["lo"] / d1]
            if "co|sup" in r and fin(r["co|sup"]["lo"]):                 # 同错倍数 = 实测 / 零点：inf 倍数 ↔ sup 零点
                r["ratio|inf"] = [co_obs / r["co|sup"]["hi"], co_obs / r["co|sup"]["lo"]]
            if "co|inf" in r and fin(r["co|inf"]["lo"]) and r["co|inf"]["lo"] > 0:
                r["ratio|sup"] = [co_obs / r["co|inf"]["hi"], co_obs / r["co|inf"]["lo"]]
            if all(fin((r.get(x) or {}).get("lo")) for x in ("D9|sup", "D9|inf", "D5|sup", "D5|inf")):   # 由 D_K 确界推出的再降比例外界（宽松）
                r["drop|outer"] = [1 - r["D9|sup"]["hi"] / r["D5|inf"]["lo"], 1 - r["D9|inf"]["lo"] / r["D5|sup"]["hi"]]
            for sg, nm in ((1, "sup"), (-1, "inf")):
                d = _ld(("ratio", gk, s, "drop", sg))
                if d is not None:
                    r[f"drop|{nm}"] = {k: d.get(k) for k in ("lo", "hi", "status", "iters", "d_min", "primal")} | {"at_g": d["at_g"]}
            out[f"{gk}|{s}"] = r
    return out


def reviewer_section(P: dict) -> dict:
    """审稿人两个可行例子在本网格上的各量与各约束集下的最大违反量（审稿人自用的可行性容差为 2e−5）。"""
    out = {}
    for nm, g in reviewer_panels(P["G"]).items():
        out[nm] = {"at_g": {k: I.shape_eval(f, P["G"]["M"], g) for k, f in P["fun"].items()},
                   "viol": {s: I.shape_constraint_violation(P["G"], constraints(P, s), g) for s in SETS}}
    b, g = logit_common(P)
    out["logit_common_unan"] = {"b": b, "at_g": {k: I.shape_eval(f, P["G"]["M"], g) for k, f in P["fun"].items()},
                                "viol": {s: I.shape_constraint_violation(P["G"], constraints(P, s), g) for s in SETS}}
    return out


def stage_assemble() -> None:
    t0 = time.time()
    miss = [t for t in tasks() if _ld(t) is None]
    if miss:
        print(f"[assemble] 还缺 {len(miss)} 个任务（缺的格子记为空）：{[tname(t) for t in miss[:6]]}…")
    A = json.loads(A138.read_text("utf-8"))
    St = A["stats"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = problem(MAIN)
        out = {"meta": {"script": "experiments/analysis/141_shape_free_null_bounds.py", "author": AUTHOR,
                        "generated_at": time.strftime("%Y-%m-%d %H:%M"), "grids": GRIDS, "main_grid": MAIN,
                        "n_segments": {gk: None for gk in GRIDS}, "tol": TOL, "time_limit": T_LIMIT, "node_limit": N_LIMIT,
                        "ratio_time_limit": RATIO_LIMIT, "ratio_iters": RATIO_ITERS, "sets": SET_ZH, "missing": [tname(t) for t in miss],
                        "work_order": "openspec/changes/paper-rewrite/math-review-r5-recompute.md",
                        "review": "Project/review_reports/2026-10-20_论文v0.9-数学家-第五轮复审_v1.json v2、v3、v4、v7"},
               "data": {"obs_strata": P["obs"], "ci_strata": P["ci"], "n_strata": P["n"], "co_obs_unan": P["co_obs"], "dk_obs_unan_allsubsets": P["dk_obs"],
                        "elim_obs": St["elim_obs|unan|pool"], "drop_obs": St["drop_obs|unan|pool|5-9"],
                        "drop_obs_allsubsets": A["kfull"]["drop_obs|unan|pool|5-9"], "elim_n3": St["elim_n3|unan|pool"],
                        "drop_n3": St["drop_n3|unan|pool|5-9"], "ratio_n3": St["ratio_n3|all"], "coerr_main": St["coerr|all"]},
               "bounds": bounds_section(P), "feasible_z1": feasible_z1(P), "reviewer": reviewer_section(P),
               "v3": v3_section(A), "v4": v4_section(A), "v7": v7_section(A)}
    out["meta"]["n_segments"] = {gk: int(problem(gk)["G"]["M"].shape[1]) for gk in GRIDS}
    out["meta"]["runtime_assemble_sec"] = round(time.time() - t0, 1)
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）")


# ================================================================ report（F1.1.2 技术版第 15 节 / 人话版发现十二；标记块追加）
TECH, PLAIN = m138.TECH, m138.PLAIN
TAG = "2026-10-20 数学家第五轮复审复算 R16"
MARK = "math-review-r5"
KS = (1, 3, 5, 7, 9)
VL = m138.VL


def _iv(x, k=100, d=1) -> str:
    """区间 [a, b] → 'a–b'（a = b 到显示精度时只写一个数）。"""
    if x is None:
        return "—"
    a, b = (float(v) * k for v in x)
    if not (np.isfinite(a) and np.isfinite(b)):
        return "不可行"
    fa, fb = f"{a:.{d}f}", f"{b:.{d}f}"
    return fa if fa == fb else f"{fa}–{fb}"


def _bd(r: dict, key: str):
    """bounds 里 D_K / 同错的 sup / inf 区间 [lo, hi]（缺 → None）。"""
    x = r.get(key)
    return None if x is None else [x["lo"], x["hi"]]


def _fig(A: dict, m98) -> str:
    plt = m98._plt()
    B, D = A["bounds"], A["data"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    a_ = ax[0]
    ys = np.arange(len(SETS))[::-1]
    for y, s in zip(ys, SETS):
        r = B.get(f"{MAIN}|{s}", {})
        lo, hi = r.get("elim|inf"), r.get("elim|sup")
        if lo is None or hi is None or not np.isfinite(lo[0]):
            a_.text(5, y, "不可行（无满足约束的单调同侧面板）", va="center", fontsize=8, color="#666")
            continue
        a_.plot([lo[0] * 100, hi[1] * 100], [y, y], color="#4c78a8", lw=7, alpha=.35, solid_capstyle="butt")
        a_.plot([lo[1] * 100, hi[0] * 100], [y, y], color="#4c78a8", lw=7, solid_capstyle="butt")
    e = D["elim_obs"]
    a_.axvline(e["est"] * 100, color="#7a1f22", lw=1.2, label=f"实测 {e['est'] * 100:.1f}%")
    a_.axvspan(e["ci"][0] * 100, e["ci"][1] * 100, color="#7a1f22", alpha=.08)
    a_.axvline(D["elim_n3"]["est"] * 100, color="#333", ls="--", lw=.9, label=f"零点 III（logit）{D['elim_n3']['est'] * 100:.1f}%")
    a_.set_yticks(ys, [f"{s}：{SET_ZH[s]}" for s in SETS], fontsize=8)
    a_.set_xlim(0, 100)
    a_.set_xlabel("全票项 9 票多数的预期消除比例（%）")
    a_.set_title("(a) 不设形状时预期消除比例的范围（深色 = 可行面板取到的值，浅色延伸到严格界）", loc="left", fontsize=9)
    a_.legend(fontsize=7, frameon=False, loc="lower right")
    a_ = ax[1]
    obs = [D["dk_obs_unan_allsubsets"][str(K)] * 100 for K in KS]
    for s, col in (("A", "#4c78a8"), ("D", "#f28e2b")):
        r = B.get(f"{MAIN}|{s}", {})
        lo = [D["obs_strata"]["0"] * 100] + [(_bd(r, f"D{K}|inf") or [np.nan])[0] * 100 for K in KS[1:]]
        hi = [D["obs_strata"]["0"] * 100] + [(_bd(r, f"D{K}|sup") or [np.nan, np.nan])[1] * 100 for K in KS[1:]]
        a_.fill_between(KS, lo, hi, color=col, alpha=.25, label=f"{s}：{SET_ZH[s]}（inf–sup）")
    a_.plot(KS, obs, "o-", color="#7a1f22", label="实测（全部子集）")
    a_.set_xticks(KS)
    a_.set_xlabel("多数票的 judge 数 K")
    a_.set_ylabel("全票项 D_K（%）")
    a_.set_title("(b) 全票项 K 曲线：可行面板的范围与实测", loc="left", fontsize=9)
    a_.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def _verdict(A: dict) -> dict:
    """每个约束集：实测消除比例是否低于预期消除比例的严格下界；同错倍数严格下界；再降比例范围。"""
    B, D = A["bounds"], A["data"]
    e = D["elim_obs"]["est"]
    out = {}
    for s in SETS:
        r = B.get(f"{MAIN}|{s}", {})
        li = r.get("elim|inf")
        if li is None or not np.isfinite(li[0]):
            out[s] = {"feasible": False}
            continue
        out[s] = {"feasible": True, "elim_lb": li[0], "below": bool(e < li[0]), "below_ci_hi": bool(D["elim_obs"]["ci"][1] < li[0]),
                  "ratio_lb": (r.get("ratio|inf") or [np.nan])[0]}
    return out


def tech_section(A: dict, m98) -> str:
    B, D, V3, V4, V7, RV, Z1, meta = A["bounds"], A["data"], A["v3"], A["v4"], A["v7"], A["reviewer"], A["feasible_z1"], A["meta"]
    table, ul, figure = m98.table, m98.ul, m98.figure
    pc = lambda x, d=1: f"{x * 100:.{d}f}"
    ob = D["obs_strata"]
    ci = D["ci_strata"]
    vd = _verdict(A)
    # ---- 15.2 主表
    rows = []
    for s in SETS:
        r = B.get(f"{MAIN}|{s}", {})
        if not vd[s]["feasible"]:
            rows.append([s, SET_ZH[s], "不可行", "—", "—", "—", "—", "—"])
            continue
        rows.append([s, SET_ZH[s], f"{_iv(r.get('elim|inf'))} / {_iv(r.get('elim|sup'))}",
                     _drop_cell(r),
                     f"{_iv(_bd(r, 'co|inf'), 100, 3)} / {_iv(_bd(r, 'co|sup'), 100, 3)}",
                     f"{_iv(r.get('ratio|inf'), 1, 2)} / {_iv(r.get('ratio|sup'), 1, 2)}",
                     " / ".join(f"[{_iv(_bd(r, f'D{K}|inf'), 100, 2)}, {_iv(_bd(r, f'D{K}|sup'), 100, 2)}]" for K in (3, 5, 9)),
                     "是" if vd[s]["below"] else "否"])
    # ---- 15.3 网格收敛
    rows_g = []
    for s in ("A", "D"):
        for x, lab in (("D9", "D_9（%）"), ("co", "同错零点（×10⁻²）")):
            for nm in ("inf", "sup"):
                cells = []
                for gk in GRIDS:
                    r = B.get(f"{gk}|{s}", {}).get(f"{x}|{nm}")
                    cells.append("—" if r is None else f"{_iv([r['lo'], r['hi']], 100, 4)}（{r['status']}）")
                rows_g.append([s, f"{nm} {lab}", *cells])
    # ---- 15.4 审稿人两例
    rows_rv = []
    nm_zh = {"rv_min_elim_sharp": "审稿人例 1：三层精确、使消除比例最小", "rv_fit_box": "审稿人例 2：区间约束下拟合全票项 K 曲线",
             "logit_common_unan": "参照：logit 共用斜率（全票项校准）"}
    for nm, d in RV.items():
        g = d["at_g"]
        el = 1 - g["D9"] / g["D1"]
        rows_rv.append([nm_zh.get(nm, nm), " / ".join(f"{g[f'D{K}'] * 100:.2f}" for K in KS), pc(el), pc(1 - g["D9"] / g["D5"]),
                        f"{g['co'] * 100:.3f}（{D['co_obs_unan'] / g['co']:.2f} 倍）", " / ".join(f"{g[f'z{z}'] * 100:.2f}" for z in (0, 1, 2)),
                        " ".join(f"{s}:{d['viol'][s]:.0e}" for s in SETS)])
    # ---- 15.6 v3
    rows_v3 = []
    for v in HV + ["pool"]:
        for z in STRATA:
            rows_v3.append([VL[v] if z == 0 else "", ("5:0", "4:1", "3:2")[z], pc(V3[f"obs|{v}|{z}"], 2),
                            pc(V3[f"unan_j|{v}|{z}"], 2), pc(V3[f"unan_c|{v}|{z}"], 2), pc(V3[f"all_j|{v}|{z}"], 2), pc(V3[f"all_c|{v}|{z}"], 2)])
    # ---- 15.7 v4
    rows_v4 = []
    for v in HV + ["pool"]:
        for sub in ("unan", "all"):
            key = f"{sub}|{v}"
            old = V4["old"].get(key, {})
            rows_v4.append([VL[v] if sub == "unan" else "", m138.SUB_ZH[sub], pc(V4["d1"][f"obs|{key}"], 3),
                            pc(old.get("d1", np.nan), 3), pc(V4["d1"][key], 3),
                            f"{old['theta']:.4f}" if "theta" in old else "—", f"{V4['theta'][key]:.4f}" if key in V4["theta"] else "—",
                            ("是" if V4["ok"][key] else "否") if key in V4["ok"] else "—"])
    rows_v4s = [[VL[v], *(f"{V4['old'][f'strata|{v}|{z}'] * 100:.2f} → {V4['strata'][f'{v}|{z}'] * 100:.2f}" for z in STRATA)] for v in HV + ["pool"]]
    # ---- 15.8 v7
    rows_v7 = [[sc, *(f"{V7[sc]['decomp'][x][y] * (100 if x == 'delim' else 1):+.{2 if x == 'delim' else 3}f}" for x in ("ratio", "delim")
                     for y in ("total_400", "quad", "calib", "resid"))] for sc in ("S0", "S1")]
    T = [f"<h2>15 数学家第五轮复审复算 R16（v0.9 复审 v2、v3、v4、v7）：不设形状时零点的确界</h2>",
         "<h3>15.1 理论：在哪一类面板上取确界，为什么是确界</h3>",
         "<p><b>面板类</b>：全部 judge 共用一条响应曲线 g(q)，给定判定项（即给定人类总体倾向 q）各 judge 条件独立；g 单调不减、与人类同侧"
         "（q &lt; ½ 时 g ≤ ½，q &gt; ½ 时 g ≥ ½）。后验 q | k ~ Beta(α_v + k, β_v + 5 − k)（逐版本 EB，同 138）。"
         "<b>约束</b>：m = 5 项按少数票数分层（5:0 / 4:1 / 3:2）的单 judge 不一致率；5:0 层即全票项，其 D_1 就是消除比例的分母。四种约束集：</p>",
         ul([f"<b>{s}</b>：{SET_ZH[s]}" + ({"A": "（三层都等于实测点估计）", "B": f"（4:1 取 {pc(ci['1'][1])}%，5:0、3:2 精确）",
                                            "C": f"（4:1 取 {pc(ci['1'][0])}%，5:0、3:2 精确）",
                                            "D": f"（4:1 ∈ [{pc(ci['1'][0])}, {pc(ci['1'][1])}]%，3:2 ∈ [{pc(ci['2'][0])}, {pc(ci['2'][1])}]%；区间取 138 st_obs|pool|z 的任务簇 95% CI）"}[s])
             for s in SETS]),
         "<p><b>离散化</b>：g 取 q 网格上的分段常数（<code>identifiability.shape_q_grid</code>：[0, 1] 等分 ∪ 每个后验的等概率分位点 ∪ 审稿人 64 段网格的全部断点，"
         "以 ½ 为界上半用 1 − q 表示以免全票后验的质量丢精度；段概率用 Beta CDF 闭式）。于是 D_K（<code>shape_functional</code>）、同错零点、各层 D_1 都是"
         "g 的<b>可分离</b>函数 Φ(g) = c₀ + Σ_s Σ_r C_rs ψ_r(g_s)，ψ ∈ {x, x², (1 − x)², T_3, …, T_9}，T_K(x) = P(Binom(K, x) ≥ (K + 1)/2)；"
         "分层约束只含 ψ = x（线性），单调 + 同侧是线性链约束，可行集是多面体。</p>"
         "<p><b>为什么是确界（对该网格上的分段常数类）</b>：ψ 在每一半上的凹凸已知（x 线性；x²、(1 − x)² 凸；T_K 在 [0, ½] 凸、[½, 1] 凹），"
         "每段目标拆成凸部分 + 凹部分。空间分支定界（<code>shape_free_bound</code>；Horst &amp; Tuy《Global Optimization》凸最大化 / DC 规划的矩形剖分）："
         "在值盒 l ≤ g ≤ u 上，凸部分 ≤ 端点弦、凹部分 ≤ 任意切线，故 LP max Σ[弦 + τ]（τ ≤ 切线，s.t. 多面体 ∩ 盒）的值 ≥ 盒内真最大值——<b>严格上界</b>；"
         "LP 的解满足全部约束，代入真目标即<b>可行值</b>（下界）。分支切盒并按单调性传播，子盒之并 = 父盒，故未剪结点的最大 LP 值是全局严格上界；"
         "盒缩小时弦缺口 → 0，两界收敛。inf 问题是 −Φ 的 sup。目标若只有凹部分（如 inf D_9：极小化凸函数），根结点的切平面即给出精确最优。"
         "这不是阶梯函数枚举或局部优化：报出的每个 [a, b] 都是 a = 某个可行面板的值、b = 证明过的界。"
         "<b>比值</b>：消除比例 1 − D_9/D_1 的分母 D_1 在全部四个约束集里都固定为实测（5:0 层精确），故由 D_9 的确界直接换算；"
         "同错倍数 = 实测同错 / 零点，由零点的确界换算；再降比例 1 − D_9/D_5 是比值，用 Dinkelbach 参数化（sup N/D ≥ t ⇔ sup(N − tD) ≥ 0）加二分"
         "（<code>shape_free_ratio_bound</code>），证书 t + U/D_min；D_5 可很小，证书收敛慢，未收敛时如实报区间。</p>"
         "<p><b>边界</b>：确界只对所用网格上的分段常数类成立；网格嵌套加密（断点集合包含关系）时该类单调扩大，sup 不减、inf 不增，"
         f"以 {', '.join(f'{gk} = {GRIDS[gk]}（{meta['n_segments'][gk]} 段）' for gk in GRIDS)} 的序列报收敛（15.3），这是数值证据，不是对连续类的证明。"
         "共用一条 g 是本类的定义（与 138 硬币带 / 独立失误族一致；与逐 judge 斜率的头条零点不同）。单测（tests/test_review_math_r5.py）在小问题上与值格点穷举对照，"
         "穷举极值都落在报出的区间内。</p>",
         figure(_fig(A, m98), f"(a) 主网格 {MAIN} 上四种约束集下全票项预期消除比例的 [inf, sup]：深色段两端是可行面板取到的值，浅色延伸到严格界（两者在显示精度下多重合）；"
                "深红竖线与带 = 实测 49.7% 与 95% CI，虚线 = 头条零点 III（logit）。(b) 约束集 A、D 下全票项 D_K 的 inf–sup 带与实测 K 曲线（全部 C(9, K) 子集）。"),
         f"<h3>15.2 结果（主网格 {MAIN}，全票项合并；实测消除比例 {pc(D['elim_obs']['est'])}% [{pc(D['elim_obs']['ci'][0])}, {pc(D['elim_obs']['ci'][1])}]，"
         f"5→9 再降 {pc(D['drop_obs']['est'])}%（36 子集）/ {pc(D['drop_obs_allsubsets'])}%（全部子集），同错 {D['co_obs_unan'] * 100:.3f} × 10⁻²）</h3>",
         "<p>每格写 inf / sup，每个确界是区间 [严格界, 可行值]（或反之），显示精度下相同的只写一个数。同错倍数 = 实测同错（合议表全票项 36 对 judge 平均）/ 零点。"
         f"再降比例的比值分支定界在时限（{RATIO_LIMIT:.0f} s × {RATIO_ITERS} 轮）内未收敛：表中“≤ x”是<b>可行例子</b>取到的值（不是确界），括号内是严格界"
         "（比值证书与由 D_K 确界推出的外界取交），两者之间的区间未缩小，不能称确界。</p>",
         table(["集", "约束", "预期消除比例 inf / sup（%）", "5→9 再降 inf / sup（%）", "同错零点 inf / sup（×10⁻²）", "同错倍数 inf / sup", "D_3 / D_5 / D_9 范围（%）",
                "实测 50% 低于下确界"], rows),
         _z1_text(Z1, ob, ci, pc),
         "<h3>15.3 网格加密</h3>",
         table(["集", "量", *(f"{gk} {GRIDS[gk]}" for gk in GRIDS)], rows_g),
         "<h3>15.4 审稿人两个可行例子</h3>",
         "<p>审稿人的 64 段阶梯函数在本网格上逐段映射（本网格含其全部断点，映射精确）。末列为各约束集下的最大约束违反量（审稿人自用的可行性容差 2e−5）。</p>",
         table(["面板", "D_K（K = 1/3/5/7/9，%）", "消除（%）", "再降 5→9（%）", "同错零点（倍数）", "5:0 / 4:1 / 3:2 层 D_1（%）", "约束违反"], rows_rv),
         ul(_rv_text(A))]
    T += ["<h3>15.5 v3：头条零点自身的分层预测</h3>",
          "<p>头条零点 III 的斜率在<b>全票项</b>上校准（逐 judge：a_j|unan；共用：a_c|unan；138 stats）；138 的分层诊断（第 14.4 节）用的是<b>全部项</b>上校准的斜率。"
          "两组斜率对 m = 5 各层的单 judge 不一致率预测并列如下（%，合并 = 各版本行数加权）：</p>",
          table(["版本", "层", "实测", "头条零点 逐 judge（全票项校准）", "头条零点 共用（全票项校准）", "138 分层 逐 judge（全部项校准）", "138 分层 共用（全部项校准）"], rows_v3),
          ul([f"合并 4:1 层：实测 {pc(V3['obs|pool|1'])}%，头条零点预测 {pc(V3['unan_j|pool|1'])}%（逐 judge）/ {pc(V3['unan_c|pool|1'])}%（共用；审稿人网格计算 20.6%），"
              f"全部项校准 {pc(V3['all_j|pool|1'])}% / {pc(V3['all_c|pool|1'])}%。头条零点偏离 4:1 层实测比 138 分层诊断报的更远。",
              "“logit 族”以后注明逐 judge / 共用斜率与校准项集：138 §14.4 的“零点 III”列是逐 judge、全部项校准；“logit 共用 a”列是共用、全部项校准。"]),
          "<h3>15.6 v4：硬币带族改闭式</h3>",
          "<p>硬币带 g_c 在 |q − ½| = c 处间断，138 用固定节点（seg:12）求 D_1(c) 得阶梯函数，brentq 停在跳跃点而 ok 仍为 True。改用闭式 "
          "E g_c = P(q &gt; ½ + c) + ½P(|q − ½| &lt; c)（<code>coin_band_disagreement</code>），<code>calibrate_response_family</code> 只在 |D_1 − 目标| ≤ 1e−7 时置 ok。"
          f"逐版本 D_1 与实测的最大差：138 {V4['old_max_abs_d1_err'] * 100:.3f} pp → 现 {V4['max_abs_d1_err'] * 100:.1e} pp。硬币带的 D_K ≡ D_1（任意奇数 K），故 K 曲线 = 实测 D_1 的水平线、消除比例 = 再降比例 = 0（不变）。</p>",
          table(["版本", "项集", "实测 D_1（%）", "138 D_1", "闭式 D_1", "138 c", "闭式 c", "ok"], rows_v4),
          "<p>全部项校准的 c 对各票数层的预测（%，138 → 闭式）：</p>",
          table(["版本", "5:0", "4:1", "3:2"], rows_v4s),
          "<h3>15.7 v7：仿真偏差拆分（138 sim 原样读出）</h3>",
          table(["情景", "同错倍数 − 1 总（400 中点）", "求积", "校准", "剩余", "头条消除比例差 总（pp）", "求积", "校准", "剩余"], rows_v7),
          ul([f"“同数据校准几乎为 0”只在 S1（零点 III 情景）成立：同错倍数的校准项 S1 {V7['S1']['decomp']['ratio']['calib']:+.3f}、S0 {V7['S0']['decomp']['ratio']['calib']:+.3f}。",
              f"头条统计量 delim_n3|unan|pool 的同数据校准偏差 S0 / S1 为 {V7['S0']['decomp']['delim']['calib'] * 100:+.2f} / {V7['S1']['decomp']['delim']['calib'] * 100:+.2f} pp，"
              f"收敛求积下总偏差 {V7['S0']['delim_cseg_mean'] * 100:+.2f} / {V7['S1']['delim_cseg_mean'] * 100:+.2f} pp，相对头条差 −33 pp 可以忽略。"]),
          "<h3>15.8 结论层变化</h3>", ul(_concl(A, pc))]
    return "".join(T)


def _dr(r: dict, nm: str):
    """再降比例的确界区间：比值 B&B 的 [lo, hi] 与由 D_K 确界推出的外界取交（两者都严格）。"""
    x = r.get(f"drop|{nm}")
    if x is None or x["lo"] is None or not np.isfinite(x["lo"]):
        return None
    lo, hi = x["lo"], x["hi"]
    o = r.get("drop|outer")
    if o is not None:
        lo, hi = (max(lo, o[0]), hi) if nm == "inf" else (lo, min(hi, o[1]))
    return [lo, hi]


def _drop_cell(r: dict) -> str:
    """inf 写“≤ 可行值（严格下界）”、sup 写“≥ 可行值（严格上界）”；收敛时只写一个数。"""
    out = []
    for nm in ("inf", "sup"):
        x = _dr(r, nm)
        if x is None:
            out.append("—")
            continue
        conv = r[f"drop|{nm}"]["status"] == "optimal" or abs(x[1] - x[0]) < 1e-3
        feas, strict = (x[1], x[0]) if nm == "inf" else (x[0], x[1])
        out.append(f"{feas * 100:.1f}" if conv else f"{'≤' if nm == 'inf' else '≥'} {feas * 100:.1f}（严格界 {strict * 100:.0f}）")
    return " / ".join(out)


def _z1_text(Z1, ob, ci, pc) -> str:
    mn, mx = Z1["min"], Z1["max"]
    inside = lambda v: mn[0] - 1e-9 <= v <= mx[1] + 1e-9
    return ("<p><b>4:1 层的可行范围</b>：5:0、3:2 两层精确时，该类面板的 4:1 层单 judge 不一致率只能取 "
            f"[{pc(mn[0], 2)}, {pc(mx[1], 2)}]%（线性目标、LP 精确）。实测 {pc(ob['1'], 2)}% {'在' if inside(ob['1']) else '不在'}其中；"
            f"区间下端 {pc(ci['1'][0], 2)}% {'在' if inside(ci['1'][0]) else '不在'}其中（约束集 C {'可行' if inside(ci['1'][0]) else '不可行'}），"
            f"上端 {pc(ci['1'][1], 2)}% {'在' if inside(ci['1'][1]) else '不在'}其中。</p>")


def _rv_text(A: dict) -> list:
    B, RV, D = A["bounds"], A["reviewer"], A["data"]
    out = []
    for nm, s, lab in (("rv_min_elim_sharp", "A", "例 1"), ("rv_fit_box", "D", "例 2")):
        if nm not in RV:
            continue
        g = RV[nm]["at_g"]
        r = B.get(f"{MAIN}|{s}", {})
        el = 1 - g["D9"] / g["D1"]
        li = r.get("elim|inf")
        ri = r.get("ratio|inf")
        cov = li is not None and el >= li[0] - 1e-9
        out.append(f"{lab}（约束违反 {RV[nm]['viol'][s]:.0e}，在约束集 {s} 内）：消除比例 {el * 100:.1f}%，"
                   f"{'不低于' if cov else '低于'}该约束集的下确界 {_iv(li)}%（{'被确界覆盖' if cov else '与确界矛盾'}）；同错倍数 {D['co_obs_unan'] / g['co']:.2f}"
                   + (f"，不低于下确界 {_iv(ri, 1, 2)}" if ri else "") + "。")
    return out


def _concl(A: dict, pc) -> list:
    vd, B, D = _verdict(A), A["bounds"], A["data"]
    out = []
    for s in SETS:
        if not vd[s]["feasible"]:
            out.append(f"<b>{s}</b>（{SET_ZH[s]}）：不可行。")
            continue
        r = B[f"{MAIN}|{s}"]
        out.append(f"<b>{s}</b>（{SET_ZH[s]}）：预期消除比例下确界 {_iv(r.get('elim|inf'))}%，实测 {pc(D['elim_obs']['est'])}% "
                   + ("<b>低于</b>它" if vd[s]["below"] else "<b>不低于</b>它") + ("（实测 95% CI 上端也低于）" if vd[s]["below_ci_hi"] else "")
                   + f"；同错倍数下确界 {_iv(r.get('ratio|inf'), 1, 2)}；5→9 再降比例 inf / sup {_drop_cell(r)}%"
                   + f"（实测 {pc(D['drop_obs']['est'])}%）。")
    z = A["feasible_z1"]
    out.append(f"读法：5:0、3:2 两层精确时，该类面板的 4:1 层单 judge 不一致率只能在 [{pc(z['min'][0], 2)}, {pc(z['max'][1], 2)}]%，实测 {pc(D['obs_strata']['1'], 2)}% 贴近下端——"
               "正是 4:1 层这个量把 inf 消除比例托在 65% 左右；它取到 95% 区间上端（B）或连同 3:2 层在区间内放开（D）时，下确界降到实测之下。"
               "不设形状时，全票项“一起错”的证据落在 4:1 层这一个量上（与审稿人 v2 的判断一致），头条区间 [−43.5, −22.8] 只计入了 logit 形状下的抽样误差。")
    out.append("本节只进实验报告，论文改稿由主 session 另行处理。")
    return out


def _tech_box(A: dict) -> str:
    vd, B, D = _verdict(A), A["bounds"], A["data"]
    li = {s: B[f"{MAIN}|{s}"].get("elim|inf") for s in SETS if vd[s]["feasible"]}
    return (f'<div class="pending"><b>{TAG}（{AUTHOR}，工单 math-review-r5-recompute.md）</b>：不设响应曲线形状（单调、同侧、给定 q 条件独立、共用一条曲线）时，'
            "全票项预期消除比例的下确界：" + "；".join(f"{s} {_iv(v)}%" for s, v in li.items())
            + f"（实测 {D['elim_obs']['est'] * 100:.1f}%）；详见第 15 节。</div>")


def plain_section(A: dict, m98) -> tuple[str, str]:
    """F1.1.2 人话版发现十二（只读 141 json，与技术版第 15 节同源）→ (节, 开头指引框)。"""
    vd, B, D = _verdict(A), A["bounds"], A["data"]
    rA = B[f"{MAIN}|A"]
    e = D["elim_obs"]["est"]
    feas = [s for s in SETS if vd[s]["feasible"]]
    lbs = {s: B[f"{MAIN}|{s}"]["elim|inf"][0] for s in feas}
    worst = min(lbs, key=lbs.get)
    plt = m98._plt()
    fig, ax = plt.subplots(1, 1, figsize=(7.5, 3.4))
    lab = {"A": "三层都按实测", "B": "4:1 层取误差范围上端", "C": "4:1 层取误差范围下端", "D": "4:1、3:2 层在误差范围内任取"}
    ys = np.arange(len(SETS))[::-1]
    for y, s in zip(ys, SETS):
        if not vd[s]["feasible"]:
            ax.text(2, y, "这种组合不可能出现", va="center", fontsize=8, color="#666")
            continue
        r = B[f"{MAIN}|{s}"]
        lo, hi = r["elim|inf"][0] * 100, r["elim|sup"][1] * 100
        ax.plot([lo, hi], [y, y], color="#4c78a8", lw=8, solid_capstyle="butt")
        ax.text(lo - 1, y, f"{lo:.0f}%", ha="right", va="center", fontsize=8)
    ax.axvline(e * 100, color="#7a1f22", lw=1.4)
    ax.text(e * 100 + 1, ys[0] + .4, f"真实 judge：{e * 100:.0f}%", color="#7a1f22", fontsize=8)
    ax.set_yticks(ys, [lab[s] for s in SETS], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(-.6, len(SETS) - .2)
    ax.set_xlabel("9 个“各错各的” judge 投票，应消掉单个 judge 不一致的比例（%）")
    ax.set_title("不限定难度曲线的形状：应消掉的比例最少能到多少", loc="left", fontsize=10)
    img = m98.fig_png(plt, fig)
    sa = rA["elim|inf"][0]
    sec = f"""
<h2>发现十二（2026-10-20 数学家第五轮复审复算）：不假定难度曲线的形状，“比各错各的少消”按人类分层的点估计{'仍成立' if vd['A']['below'] else '不成立'}，放宽到误差范围后{'仍成立' if vd['D']['below'] else '不再成立'}</h2>
<figure><img src="{img}" alt="不同约束下预期消除比例的范围"></figure>
<p class="big">之前“各错各的 judge 应消掉约八成”，用的是一条特定形状的难度曲线（judge 觉得难的题和人觉得难的题按同一条 logit 曲线对应）。这次不再指定形状，
只要求：judge 们共用一条随人类倾向单调变化的曲线、看同一道题时彼此不受影响，并且在“人投 5:0、4:1、3:2”的三类题上，单个 judge 的出错率和实测一样。
在所有这样的 judge 组合里，9 个投票应消掉的比例<b>最少</b>也有约 {sa:.0%}（我们证明了不会更低，不是只找到一个例子），真实的 judge 消掉 {e:.0%}，
{'所以“judge 一起错”的方向在这一口径下站得住' if vd['A']['below'] else '所以这一口径下方向不成立'}。</p>
<p class="big">但这个结论只靠一个量撑着：4:1 那类题上单个 judge 的出错率。它的实测是 {D['obs_strata']['1']:.1%}，有抽样误差；
只把它挪到误差范围的上端（{D['ci_strata']['1'][1]:.1%}），最少就只需消掉约 {lbs.get('B', float('nan')):.0%}；把它和 3:2 层都放到误差范围内任取，最少只需消掉约 {lbs.get('D', float('nan')):.0%}，真实 judge 的 {e:.0%} {'仍低于它们' if vd['B']['below'] and vd['D']['below'] else '就不再低于它们了'}。
审稿人找到的两个例子（66%；以及一个能把整条“投票人数—出错率”曲线都复现出来的组合）都落在我们算出的范围里。</p>
<div class="box big"><b>对论文的意思：</b>“约八成”必须写成“在 logit 形状下”；不限定形状时，方向在点估计下成立（下确界约 {sa:.0%}），但证据强度取决于 4:1 层的单 judge 出错率，
不能当作和 −33 个百分点同样强的结论；“5→9 再降 13% 对 35%”依赖形状，不宜进核心句。细节见技术版第 15 节。</div>
"""
    box = (f'<div class="box big"><b>2026-10-20 补充（发现十二）：</b>不限定难度曲线形状时，9 个“各错各的” judge 应消掉的比例最少约 {sa:.0%}（真实 {e:.0%}）；'
           f"若 4:1 层放到误差范围内，最少约 {lbs.get('D', float('nan')):.0%}。</div>")
    return sec, box


def stage_report() -> None:
    m98r = _load("m98r", "experiments/analysis/98_three_layer.py")
    A = json.loads(OUT.read_text("utf-8"))
    now = time.strftime("%Y-%m-%d %H:%M")
    sec = tech_section(A, m98r)
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", _tech_box(A), '<p class="meta">模型（本文）')
    last = m98r.read_version_log(TECH)[-1]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（{AUTHOR}，工单 openspec/changes/paper-rewrite/math-review-r5-recompute.md，依据 v0.9 数学家第五轮复审 v2、v3、v4、v7）："
               "新增第 15 节与摘要后指引框：不设响应曲线形状时零点的确界（空间分支定界，四种分层约束集下的预期消除比例、5→9 再降比例、同错倍数 inf / sup，"
               "网格加密，审稿人两例复核）、头条零点的分层预测（v3）、硬币带族闭式重算（v4，138 旧值 → 新值）、仿真偏差拆分 S0 / S1（v7）。"
               "第 0–14 节数字不变（硬币带族的逐版本 D_1 与分层预测以第 15.6 节为准）；本节由 141_shape_free_null_bounds.py --stage report 追加")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(A, m98r)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现十二由 <code>experiments/analysis/141_shape_free_null_bounds.py --stage report</code> 追加'
                            f"（{AUTHOR}，{now}），数字读 141 的 json，与技术版第 15 节同源。</p>", "<h2>还没搞清楚的</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>我们想验证什么</h2>")
    libio.atomic_write_text(PLAIN, p)
    for x in (TECH, PLAIN):
        print(f"[报告] {x}")


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["launch", "worker", "status", "assemble", "report"], required=True)
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    if a.stage == "launch":
        return stage_launch(a.workers)
    if a.stage == "worker":
        return stage_worker(a.wid)
    if a.stage == "status":
        done = [t for t in tasks() if (CHUNKS / f"{tname(t)}.json").exists()]
        print(f"完成 {len(done)} / {len(tasks())}；进行中 {len(list(CHUNKS.glob('*.lock')))}")
        return None
    if a.stage == "assemble":
        return stage_assemble()
    return stage_report()


if __name__ == "__main__":
    main()
