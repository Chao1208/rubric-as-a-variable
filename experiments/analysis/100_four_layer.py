#!/usr/bin/env python3
"""F1.1.2 四层模型：把 F1.1.1 的层③ 逐项偏差拆成"judge 共享"与"judge 独有"，并用第二组人复核共享偏。

撰写者：主 session（Ducc）　时间：2026-10-10 21:25（21:05 v2：主估计改为单次判定，加负向化排查）
修订：develop agent（D3 口径修正）　时间：2026-10-13 16:40（第 3–5 处，依据 F3.4 技术版命题 1(f)/2/3，
      工单 openspec/changes/contribution-upgrade/d3-tasks.md）：
      ① ev1 不再在重抽中固定，改为**每次重抽内现估**（旧口径的 σ²_ε/σ²_ξ/份额 CI 偏窄，覆盖率 83%–90%；
         现估回到 90%–96%。点估计不变——全样本上两口径相同；旧键保留并排对照）；
      ② 逐 judge 共享占比改用单因子三元组 λ_j²σ²（`identifiability.one_factor_shared`），
         不再给每个 judge 套用面板 σ²_η（等价于假设各 judge 载荷相同）；"总误差越小、共享占比越高"撤下；
      ③ 第二组人复核加报 σ̂²_η 的三种参照（第一组 / 跨组 / 第二组，`identifiability.xpool_stats`），
         rho1 ≡ η̂₁ − η̂ₓ 的解释更正（旧稿"标注员宽严不一导致多扣"不成立）。

修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 14:30（第 9 节：二值化地板，只读 122_binarization_floor.json，不改第 0–8 节口径）。

模型（本文；用户 2026-10-10 确认由三层扩为四层）
    y ~ Bernoulli(p_j(u_v))                                   ① 抽样噪声（手抖）
    p_j(u_v) = q(u_v) + μ_{j,v} + η(u_v) + ξ_j(u_v)            ② 整体偏   ③a 共享偏（所有 judge 共同）  ③b 独有偏
    E[(y − q)²] = E[p(1−p)] + μ² + σ²_η + σ²_ξ                 （σ²_η + σ²_ξ = F1.1.1 的 σ²_ε）
识别
    σ²_η：同一项不同 judge 的 d = p̂ − q̂（扣 μ̂_j）两两相乘取均值，再扣人类抽样噪声（`formulas.shared_item_var`）；
          judge 噪声跨 judge 独立，乘积里期望为 0，故单次判定（主网格，项多）与重复判定（与 ①③ 同项集）都能估。
    σ²_ξ = σ²_ε（`item_deviation_var`，同 F1.1.1）− σ²_η，在重复判定项上同一重抽相减。
    逐 judge 的共享偏：λ_j²σ²_η = median_(k≠l) C_jk C_jl / C_kl（`identifiability.one_factor_shared`，
          输入 `formulas.pairwise_judge_cov`）；面板 σ²_η = mean_(j≠j′) λ_jλ_j′σ² 是交叉平均，不等于某一个 judge 的量。
    第二组人复核（`formulas.cross_pool_check`、`identifiability.xpool_stats`）：稳定性臂已回收各波的标注员与 G 系列
          完全不重叠（用户 2026-10-10 确认），与主批次重合的 gold/M1/M2 项上报出三种参照下的 σ̂²_η 与 rho1。
数据：同 98（复用其装载函数），另加 `data/human_labels/stability_wave*_*.jsonl`（全部已回收波次，`libio.stability_wave_files`；去 QC、去“无法判定”，
      同一人同一项只留最早一波，保证第二组的抽样误差是二项的）。
CI：联合任务簇 bootstrap（簇 = task，B = 2000），重抽里同一 task 的多份拷贝当作不同的项（98.occurrence）；
    ev1 在每次重抽内由同批 task 的重复判定行现估（JV 表 = 主网格单次判定行 + 重复判定行拼在一张表里，
    保证两者按同一组 task 一起进出；重复判定臂的 task 全在原簇全集内，故簇全集与 v2 相同、其余统计量逐位不变）。
产出
    results/analysis/100_four_layer_<tag>.json                  compute
    Project/experiment_reports/2026-10-10-F1.1.2-四层模型-技术版.html  report（人话版由 100b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/100_four_layer.py --stage compute
    .venv/bin/python experiments/analysis/100_four_layer.py --stage report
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
from lib import formulas as F, grid, identifiability as I, ids, io as libio, stats as S  # noqa: E402

spec98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(spec98)
spec98.loader.exec_module(m98)

OUT_D = REPO / "results/analysis"
STAB = list(libio.stability_wave_files(REPO / "data/human_labels").values())   # 全部已回收波次（与 94 的 HUMAN_GLOB 同口径）
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-技术版.html"
PLAIN = "2026-10-10-F1.1.2-四层模型-人话版.html"
F111 = "2026-10-10-F1.1.1-三层模型-技术版.html"
F34 = "2026-10-12-F3.4-四层分解可识别性-技术版.html"
D3TAG = "develop agent（D3 口径修正）"
REVTAG = "develop agent（F3.4 评审修正）"
F23 = "2026-10-14-F2.3-同义改写的人类对照-技术版.html"
F118J = REPO / "results/analysis/118_m0_human.json"
AUTHOR = "主 session（Ducc）"
HV, MK, MIN_N = m98.HV, m98.MK, m98.MIN_N
XV = ["gold", "M1", "M2"]            # 稳定性臂覆盖的版本
B, SEED = 2000, 20261010


# ================================================================ 装载
def load_second_pool(H: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """稳定性臂已回收各波 → 每项第二组人的 k₂/m₂（去 QC、去 CANNOT_ASSESS、同人同项只留最早一波）。"""
    S_ = pd.DataFrame([r for f in STAB for r in libio.iter_jsonl(f)])
    n0 = len(S_)
    S_ = S_[~S_["is_qc"].astype(bool) & S_["label"].isin(["MET", "UNMET"])]
    n_rep = int(S_.duplicated(["item_id", "assignee"]).sum())
    S_ = S_.sort_values("wave").drop_duplicates(["item_id", "assignee"], keep="first")
    S_["y"] = (S_["label"] == "MET").astype(float)
    g = S_.groupby("item_id").agg(k2=("y", "sum"), m2=("y", "size"))
    g["q2"] = g["k2"] / g["m2"]
    info = {"rows_raw": n0, "same_person_repeat_dropped": n_rep, "items": len(g),
            "waves": sorted(int(w) for w in S_["wave"].unique()),
            "n_annotators": int(S_["assignee"].nunique()),
            "overlap_with_main": int(g.index.isin(H["item_id"]).sum())}
    return g, info


def cross_table(H: pd.DataFrame, J: pd.DataFrame, g2: pd.DataFrame) -> pd.DataFrame:
    """重合项 × 一行：q̂₁/m₁（主批次）、q̂₂/m₂（第二组）、gap1 = mean_j(y − μ̂_j) − q̂₁（主网格 9 judge）。"""
    J = J.copy()
    J["yc"] = J["y"] - J.groupby(["model", "version"])["y"].transform("mean") + \
        J.groupby(["model", "version"])["q"].transform("mean")          # y − μ̂_j（μ̂ = mean(y − q̂)）
    jb = J.groupby("item_id").agg(jbar=("yc", "mean"), nj=("y", "size"))
    X = H.set_index("item_id").join(g2, how="inner").join(jb, how="inner")
    X = X[(X["m"] >= 2) & (X["m2"] >= 2) & (X["nj"] >= 2) & X["version"].isin(XV)].reset_index()
    X["gap1"] = X["jbar"] - X["q"]
    return X


# ================================================================ 统计量
def item_codes(df: pd.DataFrame, idx: np.ndarray, items: np.ndarray) -> np.ndarray:
    """拷贝感知的项码：重抽里同一 task 抽中 k 次，其每项按出现次序拆成 k 个不同的项。"""
    return m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]


def spec_layers(RH: pd.DataFrame, models: list) -> m98.Spec:
    """重复判定项：逐版本 ① ev1、② mu2、③ s2eps（逐 judge 后面板平均，同 98）与 ③a eta（项级）、③b xi = s2eps − eta；
    以及 Mk − gold 的差。"""
    vi = RH["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = RH["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    items = pd.factorize(RH["item_id"])[0]
    p, r, q, m = (RH[c].to_numpy(float) for c in ("p", "R", "q", "m"))
    v1, d = RH["v1"].to_numpy(), (RH["p"] - RH["q"]).to_numpy(float)
    hn = q * (1 - q) / (m - 1)
    nM, nV = len(models), len(HV)
    keys = ["ev1", "mu2", "s2eps", "eta", "xi", "etapc", "etanh", "share"]
    names = [f"{k}|{v}" for k in keys for v in HV] + [f"d{k}|{mk}" for k in keys[:5] for mk in MK]

    def fn(idx):
        it = item_codes(RH, idx, items)
        A = np.full((3, nM, nV), np.nan)
        c_ = mi[idx] * nV + vi[idx]
        o = np.argsort(c_, kind="stable")
        cuts = np.searchsorted(c_[o], np.arange(nM * nV + 1))
        for g_ in range(nM * nV):
            rows = idx[o[cuts[g_]:cuts[g_ + 1]]]
            if len(rows) < max(MIN_N, 2):
                continue
            a, b_ = divmod(g_, nV)
            A[:, a, b_] = [v1[rows].mean(), F.squared_mean_unbiased(d[rows]),
                           F.item_deviation_var(p[rows], r[rows], q[rows], m[rows])["sigma2_eps"]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pan = np.nanmean(A, axis=1)
        eta, pc, nh = np.full(nV, np.nan), np.full(nV, np.nan), np.full(nV, np.nan)
        for b_ in range(nV):
            sel = idx[vi[idx] == b_]
            if len(sel) < 2:
                continue
            e = F.shared_item_var(d[sel], it[vi[idx] == b_], mi[sel], hn[sel])
            eta[b_], pc[b_], nh[b_] = e["sigma2_eta"], e["pair_cov"], e["noise_human"]
        L = np.vstack([pan, eta, pan[2] - eta, pc, nh, eta / pan[2]])
        return np.concatenate([L.ravel(), (L[:5, 1:] - L[:5, :1]).ravel()])
    return m98.Spec(names, fn)


#: 代表 judge（2026-10-11 用户定：OpenAI / Anthropic / DeepSeek / 智谱 各一个、取该家与人多数一致率最高的；Gemini 暂不纳入）
REP = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]
REP_SHORT = {"gpt-6-astra": "OpenAI gpt-6-astra", "claude-opus-5": "Anthropic opus-5",
             "DeepSeek-V4-Flash": "DeepSeek V4-Flash", "GLM-5.2": "智谱 GLM-5.2"}
VC_REP = ["#4c78a8", "#e15759", "#59a14f", "#b07aa1"]


#: 旧口径（ev1 在重抽中固定）与新口径（每次重抽内现估）并排的四个量
LK_FIX = ["Jev1", "Jmu2", "Jeps", "etaJ", "Jxi", "Jshare"]
LK_RS = ["Jev1rs", "Jepsrs", "Jxirs", "Jsharers"]
REP_K = ("ev1", "mu2", "eps", "acc", "ev1rs", "epsrs", "own")


def spec_eta_single(J: pd.DataFrame, RV: pd.DataFrame, models: list, overlap: set, nv1: np.ndarray) -> m98.Spec:
    """主网格单次判定（项多，**主估计**；2026-10-10 21:05 起）：逐版本四层
    ① ev1 = 该 judge × 版本 在重复判定项上的 E[p(1−p)]、② mu2、③ eps（逐 judge 后面板平均）、
    ③a σ²_η（项级）、③b xi = eps − η、share = η / eps；Mk − gold；另给第二组人重合项上的 σ²_η。

    表为 `JV`（前 len(J) 行 = 主网格单次判定，其后 = 重复判定行 RV），两段按同一组 task 一起重抽：
    * `Jev1|v` 等旧口径键用全样本 ev1 点估计 `nv1`（在重抽中固定，F1.1.2 v2 口径）；
    * `Jev1rs|v` 等新口径键在每次重抽内由该批 task 的 RV 行现估 ev1（D3 修正，F3.4 命题 1 的 CI 口径）。
    ev1 在 `single_shot_item_var` 里只以常数出现，故只影响 ε、ξ、份额；总误差 tot = ev1 + μ² + ε 与
    rem = ev1 + ε − η 中 ev1 恒等相消，两种口径下相同（命题 1(f)）。
    逐 judge 的共享偏 `rep_own` 由单因子三元组估（`identifiability.one_factor_shared`），不借面板 σ²_η。"""
    vi = J["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    d = (J["y"] - J["q"]).to_numpy(float)
    q, m = J["q"].to_numpy(float), J["m"].to_numpy(float)
    ok_m = m >= 2
    hn = np.where(ok_m, q * (1 - q) / np.where(ok_m, m - 1, 1), np.nan)
    inov = J["item_id"].isin(overlap).to_numpy()
    nM, nV = len(models), len(HV)
    nrJ = len(J)
    rv_cell = (RV["model"].map({m_: k for k, m_ in enumerate(models)}).to_numpy() * nV
               + RV["version"].map({v: k for k, v in enumerate(HV)}).to_numpy())
    rv_v1 = RV["v1"].to_numpy(float)
    names = [f"{k}|{v}" for k in LK_FIX for v in HV] + [f"d{k}|{mk}" for k in LK_FIX[:5] for mk in MK] \
        + [f"{k}|{v}" for k in LK_RS for v in HV] + [f"d{k}|{mk}" for k in LK_RS[:3] for mk in MK] \
        + [f"etaJov|{v}" for v in XV] + ["etaJov|all"]
    ri = [models.index(md) for md in REP]
    names += [f"rep_{k}|{r}|{v}" for k in REP_K for r in range(len(REP)) for v in HV]
    agr = np.where(ok_m & (q != .5), F.majority_agreement(J["y"].to_numpy(float), np.where(q == .5, .4, q)), np.nan)

    def eta_of(sel_mask, ij, it):
        sel = ij[sel_mask]
        return F.shared_item_var(d[sel], it[sel_mask], mi[sel], hn[sel])["sigma2_eta"] if len(sel) >= 2 else np.nan

    def fn(idx):
        ij = idx[idx < nrJ]                                  # 主网格行
        ir = idx[idx >= nrJ] - nrJ                           # 重复判定行（同一批 task）
        it = item_codes(J, ij, items)
        base = ok_m[ij]
        cnt = np.bincount(rv_cell[ir], minlength=nM * nV).astype(float)
        sm = np.bincount(rv_cell[ir], rv_v1[ir], minlength=nM * nV)
        with np.errstate(invalid="ignore"):
            nv1r = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan).reshape(nM, nV)
        A = np.full((5, nM, nV), np.nan)                     # ev1固定 / mu2 / raw=Var(d)−人类噪声 / 一致率 / ev1现估
        ib = ij[base]
        c_ = mi[ib] * nV + vi[ib]
        o = np.argsort(c_, kind="stable")
        cuts = np.searchsorted(c_[o], np.arange(nM * nV + 1))
        for g_ in range(nM * nV):
            rows = ib[o[cuts[g_]:cuts[g_ + 1]]]
            a, b_ = divmod(g_, nV)
            if len(rows) < max(MIN_N, 2) or not np.isfinite(nv1[a, b_]):
                continue
            A[:, a, b_] = [nv1[a, b_], F.squared_mean_unbiased(d[rows]),
                           F.single_shot_item_var(d[rows], 0.0, hn[rows]), np.nanmean(agr[rows]), nv1r[a, b_]]
        eps_fix, eps_rs = A[2] - A[0], A[2] - A[4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pan = np.nanmean(np.stack([A[0], A[1], eps_fix]), axis=1)      # (3, nV)：ev1、mu2、eps（旧口径）
            pan_rs = np.nanmean(np.stack([A[4], eps_rs]), axis=1)          # (2, nV)：ev1、eps（现估）
        e = np.full(nV, np.nan)
        own = np.full((nM, nV), np.nan)
        for b_ in range(nV):
            msk = base & (vi[ij] == b_)
            sel = ij[msk]
            if len(sel) < 2:
                continue
            e[b_] = F.shared_item_var(d[sel], it[msk], mi[sel], hn[sel])["sigma2_eta"]
            own[:, b_] = I.one_factor_shared(F.pairwise_judge_cov(d[sel], it[msk], mi[sel], hn[sel], nM))
        L = np.vstack([pan, e, pan[2] - e, e / pan[2]])
        Lr = np.vstack([pan_rs, pan_rs[1] - e, e / pan_rs[1]])
        ov = [eta_of(base & inov[ij] & (vi[ij] == HV.index(v)), ij, it) for v in XV]
        # all：三个版本各自扣 μ̂_j 后合并（版本不同的 μ 不能混在一个均值里）
        sel_all = base & inov[ij] & np.isin(vi[ij], [HV.index(v) for v in XV])
        sel = ij[sel_all]
        ov_all = F.shared_item_var(d[sel], it[sel_all], mi[sel] * len(HV) + vi[sel], hn[sel])["sigma2_eta"] \
            if len(sel) >= 2 else np.nan
        RA = np.stack([A[0], A[1], eps_fix, A[3], A[4], eps_rs, own])
        return np.concatenate([L.ravel(), (L[:5, 1:] - L[:5, :1]).ravel(), Lr.ravel(),
                               (Lr[:3, 1:] - Lr[:3, :1]).ravel(), ov, [ov_all], RA[:, ri, :].ravel()])
    return m98.Spec(names, fn)


def xpool_eta_table(X: pd.DataFrame, E: pd.DataFrame, models: list) -> pd.DataFrame:
    """第二组人重合项里 9 judge 齐全的那些 → 宽表（y0..y8 + q/m/q2/m2/version/task），供 `identifiability.xpool_stats`。"""
    Ei = E.set_index("item_id")
    Xs = X[X["item_id"].isin(Ei.index)].reset_index(drop=True)
    W = Ei.loc[Xs["item_id"], [f"y{k}" for k in range(len(models))]].reset_index(drop=True)
    return pd.concat([Xs[["item_id", "version", "task", "q", "m", "q2", "m2"]], W], axis=1)


#: 第二组人复核里逐版本给出的 σ̂²_η 诊断量（`identifiability.xpool_stats` 的键）
XE_K = ["eta1", "etax", "eta2", "rho1", "eta1_minus_etax", "eta2_minus_eta1", "s2rho1", "s2rho2",
        "cov1", "cov2", "dcov12", "dvq21"]           # 后四个：η̂₂ − η̂₁ ≈ dvq21 + 2·dcov12（F3.4 评审 B1，2026-10-14 加）


def spec_xpool_eta(XE: pd.DataFrame, n_judge: int) -> m98.Spec:
    """三种参照下的 σ̂²_η（第一组人 / 两组交叉 / 第二组人）与 rho1、σ̂²_ρ（`identifiability.xpool_stats`）。

    恒等式 rho1 ≡ η̂₁ − η̂ₓ 使 rho1 < 0 读作"换第二组人当参照时共享偏更大"，而不是第一组标注员的宽严异质
    （随机分派时人类噪声扣除项无偏，F3.4 命题 2 附注）。η̂ₓ 不需要扣二项噪声，组内相关也不影响。"""
    vi = XE["version"].map({v: k for k, v in enumerate(XV)}).to_numpy()
    Y = XE[[f"y{k}" for k in range(n_judge)]].to_numpy(float)
    q1, m1, q2, m2 = (XE[c].to_numpy(float) for c in ("q", "m", "q2", "m2"))
    names = [f"xe_{k}|{v}" for k in XE_K for v in XV + ["all"]]

    def fn(idx):
        out = np.full((len(XE_K), len(XV) + 1), np.nan)
        for b_ in range(len(XV) + 1):
            allv = b_ == len(XV)
            sel = idx if allv else idx[vi[idx] == b_]
            if len(sel) >= 3:
                r = I.xpool_stats(Y[sel], q1[sel], m1[sel], q2[sel], m2[sel], version=vi[sel] if allv else None)
                out[:, b_] = [r[k] for k in XE_K]
        return out.ravel()
    return m98.Spec(names, fn)


def spec_eta_batch(J: pd.DataFrame, models: list) -> m98.Spec:
    """σ̂²_η 先扣标注批次均值的敏感性（`identifiability.eta_batch_centered`；F3.4 评审 m6，2026-10-14 加）。
    批次 = 876 / G1–G8（每批固定 5 人）；judge × 版本 先去均值，再按批次去均值，项码拷贝感知。"""
    keep = np.flatnonzero((J["m"] >= 2).to_numpy())
    vi = J["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    gi = J["model"].map({m: k for k, m in enumerate(models)}).to_numpy() * len(HV) + vi
    bi = pd.factorize(J["src"])[0]
    items = pd.factorize(J["item_id"])[0]
    d = (J["y"] - J["q"]).to_numpy(float)
    q, m = J["q"].to_numpy(float), J["m"].to_numpy(float)
    hn = np.where(m >= 2, q * (1 - q) / np.where(m >= 2, m - 1, 1), np.nan)
    ok = np.zeros(len(J), bool)
    ok[keep] = True
    names = [f"etaJbc|{v}" for v in HV]

    def fn(idx):
        it = item_codes(J, idx, items)
        out = []
        for b_ in range(len(HV)):
            s_ = ok[idx] & (vi[idx] == b_)
            r = idx[s_]
            out.append(I.eta_batch_centered(d[r], it[s_], gi[r], bi[r], hn[r]) if len(r) >= 2 else np.nan)
        return np.array(out, float)
    return m98.Spec(names, fn)


def spec_cross_pool(X: pd.DataFrame) -> m98.Spec:
    """第二组人复核（`formulas.cross_pool_check`）：逐版本与合并。"""
    vi = X["version"].map({v: k for k, v in enumerate(XV)}).to_numpy()
    cols = [X[c].to_numpy(float) for c in ("q", "m", "q2", "m2", "gap1")]
    keys = ["excess", "rho1", "slope", "slope_null", "var_gap", "noise1"]
    names = [f"xp_{k}|{v}" for k in keys for v in XV + ["all"]]

    def fn(idx):
        out = np.full((len(keys), len(XV) + 1), np.nan)
        for b_ in range(len(XV) + 1):
            sel = idx if b_ == len(XV) else idx[vi[idx] == b_]
            if len(sel) >= 3:
                r = F.cross_pool_check(*(c[sel] for c in cols))
                out[:, b_] = [r[k] for k in keys]
        return out.ravel()
    return m98.Spec(names, fn)


KS = list(range(1, 10))          # 合议规模
KODD = [1, 3, 5, 7, 9]


def judge_subsets(n_judge: int, k: int, cap: int = 36, seed: int = SEED) -> list:
    """大小为 k 的 judge 子集：全部组合不超过 cap 个则全取，否则固定种子抽 cap 个（不放回）。"""
    from itertools import combinations
    allc = list(combinations(range(n_judge), k))
    if len(allc) <= cap:
        return [list(c) for c in allc]
    pick = np.random.default_rng(seed + k).choice(len(allc), cap, replace=False)
    return [list(allc[i]) for i in sorted(pick)]


def ensemble_table(J: pd.DataFrame, models: list) -> pd.DataFrame:
    """项级宽表：9 个 judge 都有判定、m ≥ 2 的项，每行 y_<j>（j = 0..8）+ q、m、version、task。"""
    W = J.pivot_table(index="item_id", columns="model", values="y")[models]
    W = W.dropna()
    W.columns = [f"y{k}" for k in range(len(models))]
    h = J.drop_duplicates("item_id").set_index("item_id")[["q", "m", "version", "task"]]
    E = W.join(h, how="inner")
    return E[E["m"] >= 2].reset_index()


def spec_ensemble(E: pd.DataFrame, n_judge: int) -> m98.Spec:
    """多 judge 合议（`formulas.ensemble_mse` / `ensemble_majority_agreement`）：逐版本、逐 K 的子集平均。
    ensM：先在本次重抽内按 judge 去 μ̂_j 再取平均；ensA：原始 0/1 多数票；ensG = ensA(K=9) − ensA(K=1)。"""
    vi = E["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    Y = E[[f"y{k}" for k in range(n_judge)]].to_numpy(float)
    q, m = E["q"].to_numpy(float), E["m"].to_numpy(float)
    hn = q * (1 - q) / (m - 1)
    subs = {k: judge_subsets(n_judge, k) for k in KS}
    names = [f"ensM|{v}|{k}" for v in HV for k in KS] + [f"ensA|{v}|{k}" for v in HV for k in KODD] + [f"ensG|{v}" for v in HV]

    def fn(idx):
        M, A = np.full((len(HV), len(KS)), np.nan), np.full((len(HV), len(KODD)), np.nan)
        for b_ in range(len(HV)):
            r = idx[vi[idx] == b_]
            if len(r) < 2:
                continue
            Yc = Y[r] - (Y[r] - q[r][:, None]).mean(0)            # 去 μ̂_j
            M[b_] = [F.ensemble_mse(Yc, q[r], hn[r], subs[k]).mean() for k in KS]
            A[b_] = [F.ensemble_majority_agreement(Y[r], q[r], subs[k]).mean() for k in KODD]
        return np.concatenate([M.ravel(), A.ravel(), A[:, -1] - A[:, 0]])
    return m98.Spec(names, fn)


PV = ["M1", "M2", "M3", "M4"]      # 有 gold 配对单元的改写（M5 在任务层合并，无单元）


def paired_flow_table(E: pd.DataFrame, n_judge: int) -> pd.DataFrame:
    """同一单元 u = (回答, 判据族) 的 gold 项与 Mk 项配成一行，各自给共识类别（`formulas.consensus_category`）。"""
    E = E.copy()
    E["unit"] = E["item_id"].map(lambda i: ids.family_id_of(i) + "__" + ids.variant_of(i))
    E["cat"] = F.consensus_category(E[[f"y{k}" for k in range(n_judge)]].sum(1), np.full(len(E), n_judge), E["q"])
    g = E[E["version"] == "gold"].set_index("unit")[["cat"]].rename(columns={"cat": "cg"})
    k = E[E["version"].isin(PV)][["unit", "version", "cat", "task"]].rename(columns={"cat": "ck"})
    return k.join(g, on="unit", how="inner").reset_index(drop=True)


def spec_flow(P: pd.DataFrame) -> m98.Spec:
    """配对单元上：反向占比 gold / Mk 及其差；Mk 反向项里 gold 时是"同向"的占比（被写法带偏）。"""
    vi = P["version"].map({v: k for k, v in enumerate(PV)}).to_numpy()
    cg, ck = P["cg"].to_numpy(), P["ck"].to_numpy()
    names = [f"fl_{k}|{v}" for k in ("redg", "redk", "dred", "fromgreen") for v in PV]

    def fn(idx):
        o = np.full((4, len(PV)), np.nan)
        for b_ in range(len(PV)):
            r = idx[vi[idx] == b_]
            if not len(r):
                continue
            rg, rk = (cg[r] == 2).mean(), (ck[r] == 2).mean()
            red = r[ck[r] == 2]
            o[:, b_] = [rg, rk, rk - rg, (cg[red] == 0).mean() if len(red) else np.nan]
        return o.ravel()
    return m98.Spec(names, fn)


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    models = grid.panel(m98.PANEL)
    H, hinfo = m98.load_human(m96)
    J, _ = m98.load_single(H, models)
    RP, _, _ = m98.load_repeated(H, models)
    RH = RP[RP["q"].notna() & (RP["m"] >= 2)].reset_index(drop=True)
    g2, pinfo = load_second_pool(H)
    X = cross_table(H, J, g2)
    print(f"[装载] 人类 {len(H)} 项；单次 {len(J)} 行；重复（有人类）{len(RH)} 行；第二组人重合 {len(X)} 项"
          f"（{time.time() - t0:.0f}s）", flush=True)
    # 单次判定的 judge 噪声：每个 judge × 版本 取重复判定项（不限有无人类标注）上的 E[p(1−p)] 点估计
    RV = RP[RP["version"].isin(HV)].reset_index(drop=True)
    nv1 = np.full((len(models), len(HV)), np.nan)
    for (mm, v), x in RV.groupby(["model", "version"]):
        nv1[models.index(mm), HV.index(v)] = x["v1"].mean()
    E = ensemble_table(J, models)
    XE = xpool_eta_table(X, E, models)
    # JV：主网格行 + 重复判定行拼一张表，使 ev1 能在每次重抽内按同一批 task 现估（D3 修正）
    JV = pd.DataFrame({"task": pd.concat([J["task"], RV["task"]], ignore_index=True)})
    specs = {"layers": ("RH", spec_layers(RH, models)),
             "etaJ": ("JV", spec_eta_single(J, RV, models, set(X["item_id"]), nv1)),
             "xp": ("X", spec_cross_pool(X)),
             "xe": ("XE", spec_xpool_eta(XE, len(models))),
             "bc": ("JB", spec_eta_batch(J, models))}
    specs["ens"] = ("E", spec_ensemble(E, len(models)))
    Pf = paired_flow_table(E, len(models))
    specs["flow"] = ("P", spec_flow(Pf))
    tabs = {"RH": RH, "JV": JV, "X": X, "E": E, "P": Pf, "XE": XE, "JB": J}
    print(f"[装载] 重复判定（HV 版本）{len(RV)} 行；JV {len(JV)} 行；第二组人 ∩ 9judge 齐全 {len(XE)} 项", flush=True)
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    print(f"[点估计] {len(point)} 个（{time.time() - t0:.0f}s）；联合重抽 B={B}", flush=True)
    draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                      {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                      b=B, rng=np.random.default_rng(SEED))
    res = {}
    for nm, (tb, sp) in specs.items():
        for c, name in enumerate(sp.names):
            col = draws[nm][:, c]
            lo, hi = S.percentile_ci(col)
            res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(col).sum())}
    # 代表 judge 的派生量（同一组重抽上运算）：ξ_j = ε_j − η、η 占 ε_j 的份额、总误差、η 占总误差（合议去不掉的那部分）、
    # rem = ① + ③b（重跑、合议能去掉的）。ev1 逐 judge × 版本取自重复判定项（M3–M5 每 judge 只有 60–75 项），
    # ① 与 ③b 的单独拆分逐 judge 不稳；总误差 tot = ① + ② + ③ 中 ① 相消（= mean(d²) − 人类噪声），tot、rem、shtot
    # 在两种 ev1 口径下相同（命题 1(f)）。shown / shdiff：逐 judge 自己的共享偏占总误差，及其与借面板 σ²_η 的配对差（D3 修正）。
    en = specs["etaJ"][1].names
    dc = lambda nm: draws["etaJ"][:, en.index(nm)]
    for r in range(len(REP)):
        for v in HV:
            ev, mu, ep, et = (f"rep_ev1|{r}|{v}", f"rep_mu2|{r}|{v}", f"rep_eps|{r}|{v}", f"etaJ|{v}")
            epr, ow = f"rep_epsrs|{r}|{v}", f"rep_own|{r}|{v}"
            ks = (ev, mu, ep, et, epr, ow)
            P_ = {k: point[k] for k in ks}
            C_ = {k: dc(k) for k in ks}
            tot_ = lambda X: X[ev] + np.maximum(X[mu], 0) + X[ep]
            for nm, f_ in ((f"rep_xi|{r}|{v}", lambda X: X[ep] - X[et]), (f"rep_share|{r}|{v}", lambda X: X[et] / X[ep]),
                           (f"rep_tot|{r}|{v}", tot_),
                           (f"rep_shtot|{r}|{v}", lambda X: X[et] / tot_(X)),
                           (f"rep_rem|{r}|{v}", lambda X: X[ev] + X[ep] - X[et]),
                           (f"rep_xirs|{r}|{v}", lambda X: X[epr] - X[et]),
                           (f"rep_sharers|{r}|{v}", lambda X: X[et] / X[epr]),
                           (f"rep_shown|{r}|{v}", lambda X: X[ow] / tot_(X)),
                           (f"rep_shdiff|{r}|{v}", lambda X: (X[ow] - X[et]) / tot_(X))):
                cc = f_(C_)
                lo, hi = S.percentile_ci(cc)
                res[nm] = {"est": float(f_(P_)), "ci": [lo, hi], "n_valid": int(np.isfinite(cc).sum())}
    # 不含 ev1 的共享占比（F3.4 评审 I4，2026-10-14 加）：σ²_η / (ev1 + σ²_ε) = σ²_η / (Var(d) − h̄)，ev1 恒等相消；
    # 及 σ²_η / tot（tot = ev1 + μ² + σ²_ε，面板）。两者都不依赖重复判定子集，取代 σ²_η/σ²_ε 当头条。
    for v in HV:
        X_ = {k: (point[f"{k}|{v}"], dc(f"{k}|{v}")) for k in ("etaJ", "Jev1", "Jeps", "Jmu2")}
        for nm, f_ in ((f"Jshev|{v}", lambda e, a, b, u: e / (a + b)), (f"Jshtot|{v}", lambda e, a, b, u: e / (a + np.maximum(u, 0) + b))):
            cc = f_(*(X_[k][1] for k in ("etaJ", "Jev1", "Jeps", "Jmu2")))
            lo, hi = S.percentile_ci(cc)
            res[nm] = {"est": float(f_(*(X_[k][0] for k in ("etaJ", "Jev1", "Jeps", "Jmu2")))), "ci": [lo, hi],
                       "n_valid": int(np.isfinite(cc).sum())}
    # 三元图的 bootstrap 云：σ²_η、σ²_ξ 的重抽值（各版本前 400 次；Jxirs = ev1 现估口径）
    cloud = {nm: draws["etaJ"][:400, en.index(nm)].tolist() for nm in en if nm.split("|")[0] in ("etaJ", "Jxi", "Jxirs")}
    flows = {v: pd.crosstab(Pf.loc[Pf["version"] == v, "cg"], Pf.loc[Pf["version"] == v, "ck"])
             .reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).values.tolist() for v in PV}
    # 逐对 judge 的共享偏（主网格 gold，点估计）：看是全体共有还是某几家抱团
    Jg = J[(J["version"] == "gold") & (J["m"] >= 2)]
    pair = F.pairwise_judge_cov((Jg["y"] - Jg["q"]).to_numpy(float), Jg["item_id"].to_numpy(),
                                Jg["model"].map({m: k for k, m in enumerate(models)}).to_numpy(),
                                (Jg["q"] * (1 - Jg["q"]) / (Jg["m"] - 1)).to_numpy(float), len(models))
    # 排查（第 6 节）：重复判定项集 vs 全部项，同用单次判定算 σ²_η；逐项贡献（项均 pair − 人类噪声）
    diag = {}
    for v in HV:
        sub = set(RH.loc[RH["version"] == v, "item_id"])
        x = J[(J["version"] == v) & (J["m"] >= 2)]
        args = lambda z: ((z["y"] - z["q"]).to_numpy(float), z["item_id"].to_numpy(),
                          z["model"].map({m: k for k, m in enumerate(models)}).to_numpy(),
                          (z["q"] * (1 - z["q"]) / (z["m"] - 1)).to_numpy(float))
        hv = H[H["version"] == v]
        diag[v] = {"eta_single_on_RH": F.shared_item_var(*args(x[x["item_id"].isin(sub)]))["sigma2_eta"],
                   "n_RH": len(sub), "eta_single_all": F.shared_item_var(*args(x))["sigma2_eta"], "n_all": int(x["item_id"].nunique()),
                   "mid_share_RH": float(((hv["q"] > 0) & (hv["q"] < 1))[hv["item_id"].isin(sub)].mean()),
                   "mid_share_all": float(((hv["q"] > 0) & (hv["q"] < 1)).mean())}
    E["nmet"] = E[[f"y{k}" for k in range(len(models))]].sum(1).astype(int)
    grid_counts = (E.assign(qr=E["q"].round(2)).groupby(["version", "qr", "nmet"]).size()
                   .rename("n").reset_index().to_dict("records"))
    xpts = X[["version", "q", "q2", "m2", "gap1"]].to_dict("records")
    n = {"P_units": {v: int((Pf["version"] == v).sum()) for v in PV}, "H": hinfo, "pool2": pinfo, "diag": diag, "E_items": {v: int((E["version"] == v).sum()) for v in HV},
         "RH_items": {v: int(RH.loc[RH["version"] == v, "item_id"].nunique()) for v in HV},
         "J_items": {v: int(J.loc[(J["version"] == v) & (J["m"] >= 2), "item_id"].nunique()) for v in HV},
         "X_items": {v: int((X["version"] == v).sum()) for v in XV} | {"all": len(X)},
         "XE_items": {v: int((XE["version"] == v).sum()) for v in XV} | {"all": len(XE)},
         "RV_rows": {v: int((RV["version"] == v).sum()) for v in HV} | {"all": len(RV)},
         "X_m2": {str(k): int(v) for k, v in X["m2"].value_counts().sort_index().items()},
         "n_task": {k: int(v["task"].nunique()) for k, v in tabs.items()}}
    out = {"meta": {"script": "experiments/analysis/100_four_layer.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "panel": m98.PANEL, "models": models, "B": B,
                    "seed": SEED, "cluster": "task", "min_n": MIN_N, "runtime_sec": round(time.time() - t0, 1),
                    "revised": "2026-10-13 develop agent（D3 口径修正）：ev1 改为每次重抽内现估（新键 Jev1rs/Jepsrs/"
                               "Jxirs/Jsharers、rep_ev1rs/rep_epsrs/rep_sharers；旧的固定 ev1 键原样保留）；"
                               "逐 judge 共享偏改用单因子三元组（rep_own/rep_shown/rep_shdiff）；"
                               "第二组人复核加三种参照的 σ̂²_η（xe_*）。依据 F3.4 技术版命题 1(f)/2/3。"
                               "2026-10-14 develop agent（F3.4 评审修正）：加 Jshev/Jshtot（不含 ev1 的共享占比，头条）、"
                               "etaJbc（扣批次均值的 σ̂²_η 敏感性）、xe_cov1/cov2/dcov12/dvq21（η̂₂ − η̂₁ 的拆分）；旧键不变"},
           "n": n, "stats": res, "pair_gold": pair.tolist(), "grid_counts": grid_counts, "xpool_points": xpts, "cloud": cloud, "flows": flows}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")
# @@REPORT@@
# ================================================================ 共用画法（人话版 100b 也用）
CAT_COL = ("#59a14f", "#9aa4ae", "#e15759")      # 同向 / 分裂 / 反向


def draw_waterfall(ax, parts: list, labels: list, colors: list, total_label: str, rest_label: str, fmt="{:.2f}"):
    """瀑布图：首柱 = 各块之和；中间每步减掉一块（浮动柱）；末柱 = 剩下的最后一块。parts 末项即剩余。"""
    tot = sum(parts)
    ax.bar(0, tot, color="#555", width=.6)
    ax.text(0, tot, fmt.format(tot), ha="center", va="bottom", fontsize=9)
    level = tot
    for i, (x, lab, c) in enumerate(zip(parts[:-1], labels, colors), start=1):
        ax.bar(i, -x, bottom=level, color=c, width=.6)
        ax.text(i, level, "-" + fmt.format(x), ha="center", va="bottom", fontsize=9, color=c)
        ax.plot([i - .7, i + .3], [level, level], color="#999", lw=.6, ls=":")
        level -= x
    k = len(parts)
    ax.plot([k - 1.7, k - .7], [level, level], color="#999", lw=.6, ls=":")
    ax.bar(k, parts[-1], color=colors[-1], width=.6)
    ax.text(k, parts[-1], fmt.format(parts[-1]), ha="center", va="bottom", fontsize=9, color=colors[-1])
    ax.set_xticks(range(k + 1), [total_label] + labels + [rest_label], fontsize=9)


def draw_alluvial(ax, M, left: str, right: str, names=("同向", "分裂", "反向"), skip_00=True, gap=.04):  # noqa: C901
    """两列冲积图：M[i][j] = 左列类别 i → 右列类别 j 的项数。skip_00：不画"两边都同向"的流（它比其余大一两个量级），
    在图上注明其数量。高度按项数线性。"""
    M = np.array(M, float)
    n00 = M[0, 0]
    if skip_00:
        M[0, 0] = 0
    tot = M.sum()
    hl, hr = M.sum(1) / tot, M.sum(0) / tot
    yl = np.r_[0, np.cumsum(hl + gap)][:3]
    yr = np.r_[0, np.cumsum(hr + gap)][:3]
    ol, or_ = yl.copy(), yr.copy()
    t = np.linspace(0, 1, 60)
    sig = 3 * t ** 2 - 2 * t ** 3
    for i in range(3):
        for j in range(3):
            h = M[i, j] / tot
            if h <= 0:
                continue
            y0 = ol[i] + (or_[j] - ol[i]) * sig
            ax.fill_between(.08 + t * .84, y0, y0 + h, color=CAT_COL[i], alpha=.45, lw=0)
            ol[i] += h
            or_[j] += h
    for x0, ys, hs in ((0, yl, hl), (.92, yr, hr)):
        for c in range(3):
            if hs[c] > 0:
                ax.add_patch(__import__("matplotlib").patches.Rectangle((x0, ys[c]), .08, hs[c], color=CAT_COL[c]))
                lab = f"{names[c]} {int(hs[c] * tot)}"
                ax.text(x0 - .02 if x0 == 0 else x0 + .1, ys[c] + hs[c] / 2, lab, ha="right" if x0 == 0 else "left",
                        va="center", fontsize=8.5, color=CAT_COL[c])
    ax.text(.04, -.05, left, ha="center", va="top", fontsize=9.5)
    ax.text(.96, -.05, right, ha="center", va="top", fontsize=9.5)
    if skip_00:
        ax.text(.5, 1 + 3 * gap + .03, f"另有 {int(n00)} 项两边都是“{names[0]}”（未画）", ha="center", va="top", fontsize=8, color="#666")
    ax.set_xlim(-.35, 1.35); ax.set_ylim(-.12, 1 + 3 * gap + .14)
    ax.invert_yaxis(); ax.axis("off")


def ternary_xy(a, b, c):
    """(a, b, c) ≥ 0 → 三角形内坐标：a 在左下角、b 在右下角、c 在顶角。"""
    a, b, c = (np.clip(np.asarray(x, float), 0, None) for x in (a, b, c))
    t = a + b + c
    return (b + c / 2) / t, (np.sqrt(3) / 2) * c / t


# ================================================================ report
C1, C2, C3, C4, CG = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9d9d9d"
LAYERS = [("ev1", "① 手抖 E[p(1−p)]", C1), ("mu2", "② 整体偏 μ²", C2), ("eta", r"③a 共享偏 $\sigma^2_\eta$", C3),
          ("xi", r"③b 独有偏 $\sigma^2_\xi$", C4)]
VCR = {"gold": "#222222", "M1": C3, "M2": "#b07aa1", "M3": "#76b7b2", "M4": C1, "M5": C4}   # 本报告的版本配色


def figures(R: dict) -> dict:
    plt = m98._plt()
    St, n, models = R["stats"], R["n"], R["meta"]["models"]
    out = {}
    # ---- 1 四层总览 + 共享占比（主估计 = 主网格单次判定；重复判定项为对照）
    # (a) 与论文图 2(a) 同一函数（panels.four_layers；键 Jev1rs/Jmu2/etaJ/Jxirs，点估计与 Jev1/Jxi 相同），报告配色、不写条上 s_η
    PNL, PST = m98.panels()
    ps = PST.report_ps(lc={k: c for k, _, c in LAYERS}, vc=VCR, bar_ec="none", ms=4.5)
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
    PNL.four_layers(ax[0], St, HV, ps, share_label=False, width=.6, names={k: lab for k, lab, _ in LAYERS}, hatches={},
                    headroom=False)
    ax[0].axhline(0, color=CG, lw=.8)
    ax[0].set_xticks(np.arange(len(HV)), [f"{m98.VLAB[v]}\n(n={n['J_items'][v]})" for v in HV])
    ax[0].set_ylabel("E[(y − q)²] ×100")
    ax[0].set_title("(a) 四层分解（主网格单次判定，9 judge）", loc="left")
    ax[0].legend(fontsize=7.5, frameon=False, ncol=2)
    yv = np.arange(len(HV))[::-1]
    m98.errbar(ax[1], yv + .2, [St[f"Jsharers|{v}"] for v in HV], 100, C3, "o", "主网格单次判定（主估计，ev1 现估）")
    m98.errbar(ax[1], yv, [St[f"Jshare|{v}"] for v in HV], 100, "#f2a3a4", "v", "同上但 ev1 在重抽中固定（旧口径，CI 偏窄）", 4)
    m98.errbar(ax[1], yv - .2, [St[f"share|{v}"] for v in HV], 100, CG, "s", f"重复判定项（{min(R['n']['RH_items'][v] for v in HV)}–{max(R['n']['RH_items'][v] for v in HV)} 项，对照）", 4)
    for i, v in enumerate(HV):
        ax[1].text(St[f"Jshare|{v}"]["est"] * 100, yv[i] + .4, f"{St[f'Jshare|{v}']['est']:.0%}", ha="center", fontsize=7.5)
    ax[1].legend(fontsize=7, frameon=False, loc="lower left")
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_xlim(-150, 150)
    ax[1].set_yticks(yv, [m98.VLAB[v] for v in HV])
    ax[1].set_xlabel("$\\sigma^2_\\eta\\,/\\,\\sigma^2_\\varepsilon$（%，95% CI；轴截到 ±150）")
    ax[1].set_title("(b) 单题偏里 judge 共享的份额", loc="left")
    fig.tight_layout()
    out["layers"] = m98.fig_png(plt, fig)
    # ---- 2 $\\sigma^2_\\eta$ 两套数据 + 版本差
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    m98.errbar(ax[0], yv + .12, [St[f"eta|{v}"] for v in HV], 100, C3, "o", "重复判定项（p̂，与 ①③ 同项集）")
    m98.errbar(ax[0], yv - .12, [St[f"etaJ|{v}"] for v in HV], 100, "#7a1f22", "s", "主网格单次判定（y，项多）")
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yv, [f"{m98.VLAB[v]}\n(n={n['RH_items'][v]} / {n['J_items'][v]})" for v in HV])
    ax[0].set_xlabel("$\\sigma^2_\\eta$ ×100（95% 任务簇 CI）")
    ax[0].set_title("(a) 共享偏：两套判定数据", loc="left")
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    yk = np.arange(len(MK))[::-1]
    m98.errbar(ax[1], yk + .12, [St[f"deta|{k}"] for k in MK], 100, C3, "o", "$\\Delta\\sigma^2_\\eta$（重复）")
    m98.errbar(ax[1], yk - .12, [St[f"detaJ|{k}"] for k in MK], 100, "#7a1f22", "s", "$\\Delta\\sigma^2_\\eta$（单次）")
    m98.errbar(ax[1], yk - .36, [St[f"dJxirs|{k}"] for k in MK], 100, C4, "^", "$\\Delta\\sigma^2_\\xi$（单次）")
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yk, [m98.VLAB[k] for k in MK])
    ax[1].set_xlabel("Mk − gold ×100（同一重抽相减）")
    ax[1].set_title("(b) 改写后共享偏 / 独有偏的变化", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    out["eta"] = m98.fig_png(plt, fig)
    # ---- 3 逐对 judge
    P = np.array(R["pair_gold"], float) * 100
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    vmax = np.nanmax(np.abs(P))
    im = ax.imshow(P, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    short = [mm.replace("-20251001", "").replace("-260628", "") for mm in models]
    ax.set_xticks(range(len(models)), short, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(models)), short, fontsize=7.5)
    for a in range(len(models)):
        for b_ in range(len(models)):
            if a != b_:
                ax.text(b_, a, f"{P[a, b_]:.1f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, shrink=.8, label="$\\sigma^2_\\eta(j,j')$ ×100")
    ax.set_title("逐对 judge 的共享偏（gold，主网格单次判定）", loc="left")
    fig.tight_layout()
    out["pair"] = m98.fig_png(plt, fig)
    # ---- 4 第二组人复核
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    vv = XV + ["all"]
    lab = {**{v: m98.VLAB[v] for v in XV}, "all": "合并"}
    yy = np.arange(len(vv))[::-1]
    m98.errbar(ax[0], yy + .2, [St[f"etaJov|{v}"] for v in vv], 100, C3, "o", "$\\sigma^2_\\eta$（同一批重合项，主网格）")
    m98.errbar(ax[0], yy, [St[f"xp_rho1|{v}"] for v in vv], 100, "#555", "D", "$\\sigma^2_{\\rho_1}$：主批次 5 人的整组偏离")
    m98.errbar(ax[0], yy - .2, [St[f"xp_excess|{v}"] for v in vv], 100, CG, "s", "两组人分歧超出二项噪声的部分")
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yy, [f"{lab[v]}\n(n={n['X_items'][v]})" for v in vv])
    ax[0].set_xlabel("×100（95% 任务簇 CI）")
    ax[0].set_title("(a) 共享偏 vs 第一组人自己的偏", loc="left")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    m98.errbar(ax[1], yy + .1, [St[f"xp_slope|{v}"] for v in vv], 1, "#333", "D", "实测斜率")
    ax[1].plot([St[f"xp_slope_null|{v}"]["est"] for v in vv], yy - .1, "|", color=C1, ms=14, mew=2,
               label="η 全归 judge 时的期望")
    ax[1].plot([St[f"xp_slope_null|{v}"]["est"] + St[f"etaJov|{v}"]["est"] / St[f"xp_var_gap|{v}"]["est"] for v in vv],
               yy - .1, "|", color=C3, ms=14, mew=2, label="η 全归第一组人时的期望")
    ax[1].set_yticks(yy, [lab[v] for v in vv])
    ax[1].set_xlabel("$(\\hat q_2-\\hat q_1)$ 对 $(\\mathrm{judge}-\\hat q_1)$ 的回归斜率")
    ax[1].set_title("(b) 第二组人站在哪一边", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout()
    out["xpool"] = m98.fig_png(plt, fig)
    # ---- 4b 三种参照下的 σ²_η，与 rho1 ≡ η̂₁ − η̂ₓ 的恒等式 + 零模型范围（F3.4 仿真）
    nul = ((R.get("_f34") or {}).get("xnull") or {}).get("基线：第一组人无自身偏离") or {}
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    for dy, k_, col, mk, lb in ((.22, "eta1", C3, "o", "参照 = 第一组人（主批次 5 人）"),
                                (0, "etax", C1, "D", "两组交叉 $\\hat\\sigma^2_{\\eta,\\times}$（不扣二项噪声）"),
                                (-.22, "eta2", "#b07aa1", "s", "参照 = 第二组人（稳定性臂）")):
        m98.errbar(ax[0], yy + dy, [St[f"xe_{k_}|{v}"] for v in vv], 100, col, mk, lb, 5)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yy, [f"{lab[v]}\n(n={n['XE_items'][v]})" for v in vv])
    ax[0].set_xlabel("$\\sigma^2_\\eta$ ×100（95% 任务簇 CI）")
    ax[0].set_title("(a) 换一群人当参照，共享偏就变（依赖参照人群）", loc="left", fontsize=9.5)
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    for dy, k_, col, mk, lb in ((.14, "rho1", "#555", "D", "$\\rho_1$（cross_pool_check）"),
                                (-.14, "eta1_minus_etax", C1, "o", "$\\hat\\sigma^2_\\eta$(第一组) $-\\ \\hat\\sigma^2_{\\eta,\\times}$")):
        m98.errbar(ax[1], yy + dy, [St[f"xe_{k_}|{v}"] for v in vv], 100, col, mk, lb, 5)
    if nul.get("rho1"):
        ax[1].axvspan(nul["rho1"]["lo"] * 100, nul["rho1"]["hi"] * 100, color="#59a14f", alpha=.14,
                      label="零模型（第一组人无自身偏离）95% 范围")
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yy, [lab[v] for v in vv])
    ax[1].set_xlabel("×100（95% 任务簇 CI）")
    ax[1].set_title("(b) 两种算法给出同一个数：$\\rho_1$ 是参照之差", loc="left", fontsize=9.5)
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout()
    out["xeta"] = m98.fig_png(plt, fig)

    VC = VCR
    # ---- 5 多 judge 合议：折线（均方差 vs K + 四层预测；一致率 vs K）
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
    # (a) 与论文图 2(b) 同一函数（panels.ensemble_floor；预测用 Jxirs/Jev1rs，点估计与 Jxi/Jev1 相同；9 以上虚线 = 外推）
    PNL.ensemble_floor(ax[0], St, HV, ps, ks=KS, kk=np.linspace(1, 30, 200), hollow=False)
    ax[0].set_xlabel("合议的 judge 数 K（对数轴；9 以上为四层模型外推）")
    ax[0].set_ylabel(r"$E[(\bar y_K - q)^2]$ ×100（judge 已各自扣 $\hat\mu_j$）")
    ax[0].set_title(r"(a) 点 = 实测（子集平均），实线 = $\sigma^2_\eta + (\sigma^2_\xi + E[p(1-p)])/K$（9 以上虚线 = 外推），点线 = 地板 $\sigma^2_\eta$", loc="left", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False, ncol=3)
    for v in HV:
        rs = [St[f"ensA|{v}|{k}"] for k in KODD]
        est = np.array([r["est"] for r in rs]) * 100
        lo, hi = (np.array([r["ci"][i] for r in rs]) * 100 for i in (0, 1))
        ax[1].plot(KODD, est, "-o", color=VC[v], ms=4, lw=1.4, label=m98.VLAB[v])
        ax[1].fill_between(KODD, lo, hi, color=VC[v], alpha=.08)
    ax[1].set_xticks(KODD)
    ax[1].set_xlabel("多数票的 judge 数 K（奇数；子集平均）")
    ax[1].set_ylabel("与人类多数票一致的题数（每 100 道）")
    ax[1].set_title("(b) 多 judge 多数票的一致率（阴影 = 95% 任务簇 CI）", loc="left")
    ax[1].legend(fontsize=7, frameon=False, ncol=3, loc="lower right")
    fig.tight_layout()
    out["ens"] = m98.fig_png(plt, fig)

    # ---- 6 共享偏 vs 独有偏：气泡 + 箭头（gold → Mk）
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    xg, yg = St["etaJ|gold"]["est"] * 100, St["Jxi|gold"]["est"] * 100
    for v in HV:
        xe, ye = St[f"etaJ|{v}"], St[f"Jxirs|{v}"]
        x_, y_ = xe["est"] * 100, ye["est"] * 100
        ax.errorbar(x_, y_, xerr=[[x_ - xe["ci"][0] * 100], [xe["ci"][1] * 100 - x_]],
                    yerr=[[y_ - ye["ci"][0] * 100], [ye["ci"][1] * 100 - y_]], color=VC[v], lw=.8, alpha=.5, zorder=1)
        ax.scatter(x_, y_, s=n["J_items"][v] * .6, color=VC[v], alpha=.75, edgecolor="white", zorder=3)
        ax.annotate(m98.VLAB[v], (x_, y_), xytext=(10, -14) if v == "gold" else (8, 6), textcoords="offset points", fontsize=8.5, color=VC[v])
        if v != "gold":
            ax.annotate("", xy=(x_, y_), xytext=(xg, yg), arrowprops=dict(arrowstyle="->", color=VC[v], lw=.9, alpha=.6), zorder=2)
    lim = max(St[f"etaJ|{v}"]["ci"][1] for v in HV) * 100 * 1.05
    for sh, ls in ((0.5, "--"), (0.4, ":"), (0.6, ":")):
        xx = np.linspace(0, lim, 10)
        ax.plot(xx, xx * (1 - sh) / sh, ls, color=CG, lw=.8)
        ax.text(lim * .98, lim * .98 * (1 - sh) / sh, f"共享 {sh:.0%}", fontsize=7.5, color=CG, ha="right", va="bottom")
    ax.set_xlim(0, lim); ax.set_ylim(0, None)
    ax.set_xlabel(r"共享偏 $\sigma^2_\eta$ ×100")
    ax.set_ylabel(r"独有偏 $\sigma^2_\xi$ ×100")
    ax.set_title("改写把各版本推向哪里（气泡面积 ∝ 项数；箭头 gold → Mk；灰线 = 等共享份额）", loc="left", fontsize=9)
    fig.tight_layout()
    out["etaxi"] = m98.fig_png(plt, fig)

    # ---- 7 项级气泡：人判满足的比例 × 9 个 judge 里判满足的个数
    G = pd.DataFrame(R["grid_counts"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a_, v in zip(ax, ("gold", "M1")):
        g = G[G["version"] == v]
        maj = g["qr"] > .5
        wrong = (maj & (g["nmet"] <= 2)) | (~maj & (g["nmet"] >= 7))
        col = np.where(wrong, C3, np.where((maj & (g["nmet"] >= 7)) | (~maj & (g["nmet"] <= 2)), C2, CG))
        a_.scatter(g["qr"], g["nmet"], s=np.sqrt(g["n"]) * 22, c=col, alpha=.7, edgecolor="white")
        for _, r in g[g["n"] >= 15].iterrows():
            a_.text(r["qr"], r["nmet"], str(int(r["n"])), ha="center", va="center", fontsize=6.5, color="white")
        nw, nt = int(g.loc[wrong, "n"].sum()), int(g["n"].sum())
        a_.set_title(f"{m98.VLAB[v]}（{nt} 项；红 = 至少 7 个 judge 与人类多数相反：{nw} 项，{nw / nt:.1%}）", loc="left", fontsize=9)
        a_.set_xticks([0, .2, .4, .6, .8, 1], ["0/5", "1/5", "2/5", "3/5", "4/5", "5/5"])
        a_.set_xlabel("5 名标注员中判“满足”的人数")
        a_.axvline(.5, color=CG, lw=.6, ls=":")
    ax[0].set_ylabel("9 个 judge 中判“满足”的个数")
    ax[0].set_yticks(range(10))
    fig.tight_layout()
    out["grid"] = m98.fig_png(plt, fig)

    # ---- 8 第二组人：散点 + 三条斜率线
    Xp = pd.DataFrame(R["xpool_points"])
    rng_ = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for v in XV:
        x = Xp[Xp["version"] == v]
        ax.scatter(x["gap1"] + rng_.normal(0, .006, len(x)), x["q2"] - x["q"] + rng_.normal(0, .015, len(x)),
                   s=14, color=VC[v], alpha=.45, label=f"{m98.VLAB[v]}（{len(x)}）", edgecolor="none")
    mx, my = Xp["gap1"].mean(), (Xp["q2"] - Xp["q"]).mean()
    xx = np.linspace(Xp["gap1"].min(), Xp["gap1"].max(), 10)
    s0 = St["xp_slope_null|all"]["est"]
    s1 = s0 + St["etaJov|all"]["est"] / St["xp_var_gap|all"]["est"]
    for sl, c, lab, ls in ((St["xp_slope|all"]["est"], "#111", "实测斜率", "-"), (s0, C1, "共享偏全是 judge 的", "--"),
                           (s1, C3, "共享偏全是第一组人的", "--")):
        ax.plot(xx, my + sl * (xx - mx), ls, color=c, lw=1.6 if ls == "-" else 1.2, label=f"{lab}：{sl:.2f}")
    ax.axhline(0, color=CG, lw=.6); ax.axvline(0, color=CG, lw=.6)
    ax.set_xlabel(r"judge 面板均值 − 第一组人 $\hat q_1$（judge 各自扣 $\hat\mu_j$）")
    ax.set_ylabel(r"第二组人 $\hat q_2$ − 第一组人 $\hat q_1$")
    ax.set_title(f"每点一项（{len(Xp)} 项，加了少量抖动以免重叠）", loc="left", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    out["xscatter"] = m98.fig_png(plt, fig)
    # ---- 9 瀑布：每种补救办法能去掉多少
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for a_, v in zip(axs, ("gold", "M1", "M5")):
        parts = [max(St[f"{k}|{v}"]["est"], 0) * 100 for k in ("Jev1", "Jmu2", "Jxi", "etaJ")]
        draw_waterfall(a_, parts, ["重跑多次\n去手抖", "校准\n去整体偏", "多 judge 投票\n去独有偏"], [C1, C2, C4, C3],
                       "单个 judge\n总误差", "剩下：\n共享偏")
        a_.set_title(m98.VLAB[v], loc="left")
    axs[0].set_ylim(0, max(sum(max(St[f"{k}|{v}"]["est"], 0) for k in ("Jev1", "Jmu2", "Jxi", "etaJ")) for v in ("gold", "M1", "M5")) * 100 * 1.12)
    axs[0].set_ylabel("E[(y − q)²] ×100")
    fig.tight_layout()
    out["waterfall"] = m98.fig_png(plt, fig)

    # ---- 10 三元图：手抖 / 独有偏 / 共享偏 的构成（点 = 点估计，云 = 400 次重抽）
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    tri = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(tri[:, 0], tri[:, 1], color="#333", lw=1)
    for f_ in (.2, .4, .6, .8):
        for (a0, b0, c0), (a1, b1, c1) in (((f_, 1 - f_, 0), (f_, 0, 1 - f_)), ((1 - f_, f_, 0), (0, f_, 1 - f_)),
                                            ((1 - f_, 0, f_), (0, 1 - f_, f_))):
            x0, y0 = ternary_xy(a0, b0, c0); x1, y1 = ternary_xy(a1, b1, c1)
            ax.plot([x0, x1], [y0, y1], color="#ddd", lw=.6, zorder=0)
        xt, yt = ternary_xy(0, 1 - f_, f_)
        ax.text(xt + .02, yt, f"{f_:.0%}", fontsize=7, color=C3)
    VC = {"gold": "#222222", "M1": C3, "M2": "#b07aa1", "M3": "#76b7b2", "M4": C1, "M5": C4}
    for v in HV:
        ev = St[f"Jev1|{v}"]["est"]
        cx, cy = ternary_xy(np.full(len(R["cloud"][f"etaJ|{v}"]), ev), R["cloud"][f"Jxirs|{v}"], R["cloud"][f"etaJ|{v}"])
        ax.scatter(cx, cy, s=3, color=VC[v], alpha=.12, edgecolor="none")
        px, py = ternary_xy(ev, St[f"Jxi|{v}"]["est"], St[f"etaJ|{v}"]["est"])
        ax.scatter(px, py, s=70, color=VC[v], edgecolor="white", zorder=3)
        off = {"gold": (-34, 6), "M2": (-10, -16), "M5": (8, 6)}.get(v, (8, 4))
        ax.annotate(m98.VLAB[v], (float(px), float(py)), xytext=off, textcoords="offset points", fontsize=8.5, color=VC[v])
    ax.text(-.03, -.04, "手抖", ha="right", fontsize=10, color=C1)
    ax.text(1.03, -.04, "独有偏", ha="left", fontsize=10, color=C4)
    ax.text(.5, np.sqrt(3) / 2 + .03, "共享偏", ha="center", fontsize=10, color=C3)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("误差构成（整体偏 < 5%，略去）；红色刻度 = 共享偏占比", loc="left", fontsize=9)
    fig.tight_layout()
    out["ternary"] = m98.fig_png(plt, fig)

    # ---- 11 冲积图：同一单元从 gold 到 Mk，每项的共识类别流向
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9))
    for a_, v in zip(axs, PV):
        draw_alluvial(a_, R["flows"][v], "原判据", m98.VLAB[v])
        a_.set_title(f"{m98.VLAB[v]}（{n['P_units'][v]} 个配对单元）", loc="left", fontsize=9.5)
    fig.tight_layout()
    out["alluvial"] = m98.fig_png(plt, fig)
    # ---- 代表 judge 逐个：总误差拆成 整体偏 / 重跑+合议能去掉的 / 该 judge 自己的共享偏（单因子，去不掉）；右：共享占总误差
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    w = .2
    x = np.arange(len(HV))
    pos = lambda k, r, v: max(St[f"rep_{k}|{r}|{v}"]["est"], 0)
    for r, md in enumerate(REP):
        xr = x + (r - 1.5) * w
        b0 = np.zeros(len(HV))
        parts = {"mu2": np.array([pos("mu2", r, v) for v in HV]),
                 "own": np.array([pos("own", r, v) for v in HV])}
        parts["rem"] = np.array([max(St[f"rep_tot|{r}|{v}"]["est"] - pos("mu2", r, v) - pos("own", r, v), 0) for v in HV])
        for k, col, lab in (("mu2", "#59a14f", "② 整体偏"), ("rem", "#9aa4ae", "①+③b 重跑、合议能去掉"),
                            ("own", "#e15759", "③a 该 judge 自己的共享偏（去不掉）")):
            vals = parts[k] * 100
            ax[0].bar(xr, vals, w * .92, bottom=b0, color=col, label=lab if r == 0 else None, edgecolor="white", lw=.4)
            b0 += vals
        for xx, t in zip(xr, b0):
            ax[0].text(xx, t + .08, "OADG"[r], ha="center", fontsize=7, color="#555")
    ax[0].set_xticks(x, [m98.VLAB[v] for v in HV], fontsize=8)
    ax[0].set_ylabel("judge 与人的差距 E[(y - q)^2]（×100）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[0].set_title("(a) 每组 4 根：O = gpt-6-astra、A = opus-5、D = DS-V4-Flash、G = GLM-5.2", loc="left", fontsize=9)
    yv = np.arange(len(HV))[::-1]
    for r, (md, mk) in enumerate(zip(REP, "osD^")):
        m98.errbar(ax[1], yv + (r - 1.5) * .17, [St[f"rep_shown|{r}|{v}"] for v in HV], 100, VC_REP[r], mk, REP_SHORT[md], 5)
        ax[1].plot([St[f"rep_shtot|{r}|{v}"]["est"] * 100 for v in HV], yv + (r - 1.5) * .17, "|", color="#777", ms=9,
                   mew=1.2, label="旧口径：借面板 $\\sigma^2_\\eta$" if r == 0 else None)
    ax[1].set_yticks(yv, [m98.VLAB[v] for v in HV], fontsize=8)
    ax[1].set_xlabel("共享偏占该 judge 总误差（%）")
    ax[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3)
    ax[1].set_title("(b) 单个 judge 的误差里，换 judge、合议都去不掉的比例（实心 = 单因子 $\\lambda_j^2\\sigma^2$）",
                    loc="left", fontsize=9)
    fig.tight_layout()
    out["rep"] = m98.fig_png(plt, fig)
    return out


def _load104():
    """104 的报告用语函数（pctxt），只借用措辞，不重算。"""
    sp = importlib.util.spec_from_file_location("m104r", REPO / "experiments/analysis/104_identifiability_sim.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    if not in_json.exists():
        sys.exit(f"[错误] 缺 {in_json}，先跑 --stage compute")
    R = json.loads(in_json.read_text(encoding="utf-8"))
    f34 = OUT_D / "104_identifiability.json"
    R["_f34"] = json.loads(f34.read_text(encoding="utf-8")) if f34.exists() else None
    St, n, models = R["stats"], R["n"], R["meta"]["models"]
    Fg = figures(R)
    ct, sig, ul, table, figure = m98.ct, m98.sig, m98.ul, m98.table, m98.figure
    m122 = m98.load_module("m122", "experiments/analysis/122_binarization_floor.py")      # 评审复算 R1（只读其 json）
    R122 = m122.load_json()
    r1_sec, r1_sum = m122.tech_section(R122, m98, m98.VLAB) if R122 else ("", "")
    now = time.strftime("%Y-%m-%d %H:%M")
    span = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py").span_name(n["H"]["groups"])
    rng = f"876 + {span}（{n['H']['n']:,} 项人类标注）；第二组人重合 {n['X_items']['all']} 项"
    key = {"共享占比 gold": round(St["Jshare|gold"]["est"], 2), "共享占比 M4": round(St["Jshare|M4"]["est"], 2),
           "σ²_η M1×100": round(St["etaJ|M1"]["est"] * 100, 2), "σ²_ρ₁ 合并×100": round(St["xp_rho1|all"]["est"] * 100, 2),
           "份额 gold CI（ev1 现估）": [round(x, 2) for x in St["Jsharers|gold"]["ci"]],
           "逐 judge 共享占比 gpt-6-astra（单因子）": round(St["rep_shown|0|gold"]["est"], 2)}
    P = np.array(R["pair_gold"], float)
    off = P[~np.eye(len(models), dtype=bool)]
    pc = lambda r: f"{r['est']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}]"
    sv = {v: St[f"Jsharers|{v}"] for v in HV}
    svf = {v: St[f"Jshare|{v}"] for v in HV}
    import re as _re
    _m = _re.search(r'id="version-log">(.*?)</script>', out_html.read_text("utf-8"), _re.S) if out_html.exists() else None
    prev_rows = json.loads(_m.group(1)) if _m else []          # 改动前的版本记录（原样保留，见下）
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key})
    d3 = (f"口径修正（{D3TAG}，依据 F3.4 四层分解可识别性）：① ev1 由“在重抽中固定”改为“每次重抽内现估”"
          f"——点估计全部不变，σ²_ε/σ²_ξ/份额的 CI 变宽（份额：原判据 {pc(svf['gold'])} → {pc(sv['gold'])}、"
          f"粗粒化 {pc(svf['M5'])} → {pc(sv['M5'])}）；② 逐 judge 共享占比改用单因子三元组 λ_j²σ²"
          f"（原判据 gpt-6-astra {pc(St['rep_shtot|0|gold'])} → {pc(St['rep_shown|0|gold'])}、"
          f"opus-5 {pc(St['rep_shtot|1|gold'])} → {pc(St['rep_shown|1|gold'])}），"
          f"“总误差越小、共享占比越高”撤下；③ 第 4 节 ρ₁ 为负的旧解释（标注员宽严异质多扣噪声）撤回，"
          f"改为 ρ₁ ≡ η̂₁ − η̂ₓ，并报三种参照下的 σ̂²_η（第一组 {St['xe_eta1|all']['est'] * 100:.2f}、"
          f"跨组 {St['xe_etax|all']['est'] * 100:.2f}、第二组 {St['xe_eta2|all']['est'] * 100:.2f} ×10⁻²），σ̂²_η 读作下界。"
          f"json 新增键 Jev1rs/Jepsrs/Jxirs/Jsharers、rep_ev1rs/rep_epsrs/rep_sharers/rep_own/rep_shown/rep_shdiff、xe_*；"
          f"旧键 484 个（含点估计与 CI）逐位不变。")
    if not any(D3TAG in (v.get("变化") or "") for v in vlog):
        pv = {v["版本"]: v for v in prev_rows}                 # 既有行原样保留（撤回 version_log 对上一行的时间刷新 / “补齐”）
        vlog = [pv.get(v["版本"], v) for v in vlog]
        vlog = vlog + [{"更新时间": now, "数据范围": rng, "key": key,
                        "版本": f"v{int(vlog[-1]['版本'][1:]) + 1}" if vlog else "v1", "变化": d3}]
    rev = (f"{REVTAG}（工单 openspec/changes/contribution-upgrade/review-fix-f34.md，依据 F3.4 评审 v1 与 F2.3 第三组人）："
           f"① 第 4 节撤回“σ̂²_η 只是下界、真值只会更大”与“两组人松紧不同导致 σ²_η 变”，改为“依赖参照人群；同一批 gold 项上三组人给出 "
           "η̂₁/η̂₂/η̂₃，以 G1–G8 为参照时最小、可能偏低”，并补 ΔVar/ΔCov 拆分；② ρ₁ 改为边缘证据（零模型百分位）；"
           "③ 斜率图读法改正（实测斜率低于零值本身就偏离零模型）；④ 头条份额改用不含 ev1 的 σ²_η/(ev1 + σ²_ε)，"
           f"原 σ²_η/σ²_ε 降为辅助（原判据 {pc(sv['gold'])} → {pc(St['Jshev|gold'])}）；⑤ 加扣批次均值的 σ̂²_η 敏感性"
           f"（原判据 {St['etaJ|gold']['est'] * 100:.3f} → {St['etaJbc|gold']['est'] * 100:.3f} ×10⁻²）；⑥ 逐 judge 份额注明 CI 只反映题抽样。"
           "新键 Jshev/Jshtot/etaJbc/xe_cov1/cov2/dcov12/dvq21；旧键逐位不变。")
    if not any(REVTAG in (v.get("变化") or "") for v in vlog):
        pv = {v["版本"]: v for v in prev_rows}                 # 既有行原样保留
        vlog = [pv.get(v["版本"], v) for v in vlog]
        vlog = vlog + [{"更新时间": now, "数据范围": rng, "key": key,
                        "版本": f"v{int(vlog[-1]['版本'][1:]) + 1}", "变化": rev}]
    vlog = m98.gapfill_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = m98.wave3_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="本报告受影响的是第 4 节第二组人复核（稳定性臂各波的第二组人票数变多）与引用的 F2.3 / F3.4 数字")
    vlog = m98.wave4_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="本报告受影响的是第 4 节第二组人复核（第二组人“同人同项只留最早一波”，第 4 波只补入此前没见过的项）与引用的 F2.3 / F3.4 数字")
    if R122:
        vlog = m98.once_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng, "key": key}, m122.R1TAG,
                             f"{m122.R1TAG}（{m122.AUTHOR}，工单 openspec/changes/paper-rewrite/review-r1-recompute.md R1，依据 v0.4 第 1 轮白队 M3）："
                             "新增第 9 节：同一批行、同一估计量下多数票 oracle 地板、独立翻转零模型、人类全票项上的 σ̂²_η 与同错超额、"
                             "“真多数”oracle 地板的识别区间；结论摘要加一条。第 0–8 节数字不变（122 json 的真实面板 σ̂²_η 与本报告逐位相同）")
    m127 = m98.load_module("m127", "experiments/analysis/127_review_minor.py")       # 评审复算 R7 RM-02（只读其 json）
    R127 = m127.load_json()
    if R127:
        vlog = m98.once_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng, "key": key}, m127.R7TAG,
                             f"{m127.R7TAG}（{m127.AUTHOR}，工单 review-r1-recompute.md R7，依据 v0.4 第 1 轮红队数学 RM-02）："
                             "新增第 10 节：全子集平均的代数恒等式逐 K 核对，图上点为“≤ 36 全取、否则抽 36 个”的子集平均；第 0–9 节数字不变")
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    P = np.array(R["pair_gold"], float)
    off = P[~np.eye(len(models), dtype=bool)]
    pc = lambda r: f"{r['est']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}]"
    sv = {v: St[f"Jsharers|{v}"] for v in HV}
    svf = {v: St[f"Jshare|{v}"] for v in HV}
    sr = {v: St[f"share|{v}"] for v in HV}
    nul = ((R.get("_f34") or {}).get("xnull") or {}).get("基线：第一组人无自身偏离") or {}
    nulr = (f"[{nul['rho1']['lo'] * 100:+.2f}, {nul['rho1']['hi'] * 100:+.2f}]" if nul.get("rho1") else "见 F3.4")
    mg = (((R.get("_f34") or {}).get("real100") or {}).get("stats") or {}).get("mean_gap")
    gapq = (f"{mg['est'] * 100:.1f} [{mg['ci'][0] * 100:.1f}, {mg['ci'][1] * 100:.1f}]" if mg else "见 F3.4")
    xn0 = ((R.get("_f34") or {}).get("xnull") or {}).get("基线：第一组人无自身偏离") or {}
    NP = {k: I.null_percentile(St[sk]["est"], xn0[k]["draws"]) for k, sk in
          (("rho1", "xe_rho1|all"), ("eta2_minus_eta1", "xe_eta2_minus_eta1|all"), ("s2rho1", "xe_s2rho1|all"), ("dcov12", "xe_dcov12|all"))
          if "draws" in xn0.get(k, {}) and sk in St}
    m104 = _load104()
    npx = lambda k: (m104.pctxt(NP[k]) if k in NP else "见 F3.4")
    j118 = json.loads(F118J.read_text("utf-8")) if F118J.exists() else {}
    f118 = j118.get("stats", {})
    n118 = j118.get("n", {}).get("pools", {}).get("n_X3", "—")
    e118 = lambda k: (f"{100 * f118[k]['est']:+.2f} [{100 * f118[k]['ci'][0]:+.2f}, {100 * f118[k]['ci'][1]:+.2f}]" if k in f118 else "（F2.3 未产出）")
    shev = {v: St[f"Jshev|{v}"] for v in HV}
    L4 = lambda v: " ".join(f"{t} {St[f'{k}|{v}']['est'] * 100:.2f}" for t, k in (("①", "Jev1"), ("②", "Jmu2"), ("③a", "etaJ"), ("③b", "Jxi")))
    summ = [
        "四层（主网格单次判定，9 judge，×10⁻²）：" + "；".join(f"{v} {L4(v)}" for v in HV) + "。",
        f"<b>共享偏占 judge 全部误差（不含整体偏）的比例</b> σ²_η/(ev1 + σ²_ε)（主结论；ev1 在分母里恒等相消，不依赖重复判定子集）："
        + "、".join(f"{m98.VLAB[v]} {pc(shev[v])}" for v in HV)
        + f"，即约 {min(x['est'] for x in shev.values()):.0%}–{max(x['est'] for x in shev.values()):.0%}，CI 都不含 0。"
        "辅助口径“占单题偏 σ²_ε 的份额” σ²_η/σ²_ε：" + "、".join(f"{m98.VLAB[v]} {pc(sv[v])}" for v in HV)
        + "——它要用从重复判定子集借来的 ev1，而该子集不是主网格的随机子集（F3.4 情景 S1：ev1 的偏差一比一转进 σ²_ε），"
        "逐版本读数依赖这一近似，<b>不作头条</b>（2026-10-14 按 F3.4 评审 I4 更正：上一版头条写“四到六成”）。",
        f"更正（2026-10-10 21:05，v2）：v1 以重复判定项为主估计，负向化只有 {n['RH_items']['M4']} 项，σ²_η 为 {ct(St['eta|M4'])} ×10⁻²、份额 {St['share|M4']['est']:.0%}（数字为当前数据重算；v1 时为 42 项、−41%）。"
        f"排查（第 6 节）表明这是小样本问题：同一批 {n['RH_items']['M4']} 项换成单次判定也为负，而负向化全部 {n['J_items']['M4']} 项上 σ²_η = {ct(St['etaJ|M4'], sign=False)}。"
        "单次判定项多 4–13 倍、σ²_η 不需要扣 judge 噪声，改作主估计；重复判定项作对照。",
        f"<b>口径更正（2026-10-13，v3，依据 <a href=\"{F34}\">F3.4 可识别性</a>）</b>：① 手抖 ev1 原先在 bootstrap 中固定为全样本点估计，"
        f"使 σ²_ε、σ²_ξ、份额的 CI 漏掉了 ev1 的抽样方差（F3.4 仿真：覆盖率 83%–90%，现估后回到 90%–96%）。"
        f"改为每次重抽内现估：<b>点估计全部不变</b>，CI 变宽，例如原判据份额 {pc(svf['gold'])} → {pc(sv['gold'])}。"
        f"② 逐 judge 的共享占比（第 8 节）原先给每个 judge 套用面板 σ²_η，等于假设各 judge 的载荷相同；改用单因子三元组逐个估后，"
        f"gpt-6-astra 的占比 {pc(St['rep_shtot|0|gold'])} → {pc(St['rep_shown|0|gold'])}、opus-5 {pc(St['rep_shtot|1|gold'])} → {pc(St['rep_shown|1|gold'])}，"
        f"<b>“总误差越小、共享占比越高”这条单调关系予以撤下</b>。③ 第 4 节 ρ₁ &lt; 0 的解释（“标注员宽严不一导致多扣”）不成立，改写见该节。",
        f"改写的影响（Mk − gold）：共享偏 " + "；".join(f"{k} {ct(St[f'detaJ|{k}'])}{sig(St[f'detaJ|{k}'])}" for k in MK)
        + "；独有偏 " + "；".join(f"{k} {ct(St[f'dJxirs|{k}'])}{sig(St[f'dJxirs|{k}'])}" for k in MK)
        + " ×10⁻²。复合化、粗粒化让两块都变大，份额基本不变；v1 说“独有偏不变、涨的主要是共享偏”是重复判定小样本下的读法，予以撤回。",
        f"逐对 judge（gold）：36 对的 σ²_η(j,j′) 在 {np.nanmin(off) * 100:.2f}–{np.nanmax(off) * 100:.2f} ×10⁻² 之间，"
        f"{int((off > 0).sum() / 2)}/36 对为正——共享偏是全体 judge 共有，不是某几家抱团。",
        f"第二组人复核（稳定性臂标注员，与 G 系列完全不重叠；{n['XE_items']['all']} 个 9 judge 齐全的重合项）："
        f"σ²_η 换参照就变——第一组人 {ct(St['xe_eta1|all'], sign=False)}、两组交叉 {ct(St['xe_etax|all'], sign=False)}、"
        f"第二组人 {ct(St['xe_eta2|all'], sign=False)} ×10⁻²（第二组 − 第一组 {ct(St['xe_eta2_minus_eta1|all'])}，{npx('eta2_minus_eta1')}）。"
        f"ρ₁ = {ct(St['xe_rho1|all'])} ≡ η̂(第一组) − η̂(跨组)，{npx('rho1')}：<b>边缘证据</b>。"
        f"<b>第三组人</b>（<a href=\"{F23}\">F2.3</a>，同一批 {n118} 个 gold 项）：σ̂²_η = {e118('x_eta1|x3')}（G1–G8）/ {e118('x_eta2|x3')}（稳定性臂）/ "
        f"{e118('x_eta3|x3')}（G9/G10）×10⁻²，η̂₂ − η̂₁ {e118('x_d21|x3')}、η̂₃ − η̂₁ {e118('x_d31|x3')}、η̂₃ − η̂₂ 不显著——"
        "选题效应不足以解释，读作人群判读风格差异。换任何一组不重叠的人当参照，共享偏都不降反升：这一块记在 judge 头上方向不变；"
        "<b>σ̂²_η 依赖参照人群，以 G1–G8 为参照时可能偏低</b>（上一版“只是下界、真值只会更大”撤回：哪组更接近标注员总体，数据定不了）。",
    ]
    if r1_sum:
        summ.append(r1_sum)
    S_ = [f"""<h1>F1.1.2 四层模型：把单题偏拆成 judge 共享与 judge 独有</h1>
<p class="meta">撰写者：{AUTHOR}　修订：{D3TAG}（口径修正，2026-10-13）；{REVTAG}（评审修正，2026-10-14）；develop agent（评审复算 R1–R7，2026-10-19）　生成时间：{now}　<a href="{PLAIN}">人话版</a>　前置报告 <a href="{F111}">F1.1.1 三层模型</a>
　旁证报告 <a href="{F34}">F3.4 四层分解可识别性</a>、<a href="{F23}">F2.3 同义改写的人类对照（第三组人）</a>
　生成脚本 <code>experiments/analysis/100_four_layer.py</code>（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　活文档。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">模型（本文）：y ~ Bernoulli(p_j(u_v))；p_j(u_v) = q(u_v) + μ_(j,v) + η(u_v) + ξ_j(u_v)。
η 为所有 judge 在该判定项上共同的偏离（版本内均值 0），ξ_j 为 judge j 独有的偏离（跨 judge 独立、均值 0）。
E[(y − q)²] = E[p(1−p)] + μ² + σ²_η + σ²_ξ，其中 σ²_η + σ²_ξ = F1.1.1 的 σ²_ε。
人类倾向 q̂ = 5 人中判“满足”的比例（不是多数票）。CI：95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，
各表联合重抽，重抽里同一 task 的多份拷贝当作不同的项；<b>ev1 在每次重抽内由同一批 task 的重复判定行现估</b>
（2026-10-13 起；旧口径把 ev1 固定为全样本点估计，σ²_ε/σ²_ξ/份额的 CI 因此偏窄约 5 pp，见 <a href="{F34}">F3.4</a>）。</p>"""]
    S_.append("<h2>0 数据与识别</h2>" + table(["来源", "规模", "用于"], [
        ["人类主批次（876 + " + span + "）", f"{n['H']['n']:,} 项；m 分布 {n['H']['m_dist']}", "q̂、m"],
        ["judge 重复判定（同 F1.1.1 第 3 节）", "、".join(f"{v} {n['RH_items'][v]}" for v in HV) + " 项 × 9 judge", "四层对照（与 F1.1.1 同项集）"],
        ["judge 主网格单次判定", "、".join(f"{v} {n['J_items'][v]}" for v in HV) + " 项 × 9 judge", "四层主估计、逐对 judge、复核"],
        [f"第二组人：稳定性臂第 {'、'.join(map(str, n['pool2'].get('waves', [1, 2])))} 波（与 G 系列标注员完全不重叠）",
         f"{n['pool2']['n_annotators']} 名标注员、{n['pool2']['items']} 项；同人同项重复 {n['pool2']['same_person_repeat_dropped']} 条只留最早一波；"
         f"与主批次重合且 m₂ ≥ 2：" + "、".join(f"{v} {n['X_items'][v]}" for v in XV) + f" 项（m₂ 分布 {n['X_m2']}）；"
         f"其中 9 judge 齐全（第 4 节的 σ̂²_η 口径）" + "、".join(f"{v} {n['XE_items'][v]}" for v in XV) + " 项", "第 4 节复核"]]))
    S_.append(ul([
        "σ²_η 的识别（formulas.shared_item_var）：每个 judge × 版本先减掉 μ̂_j，同一项不同 judge 的 d = p̂ − q̂ 两两相乘取均值，"
        "期望为 σ²_η + Var(q̂ − q)；judge 的抽样噪声跨 judge 独立，乘积里期望为 0，所以单次判定也能用；人类抽样噪声 q̂(1−q̂)/(m−1) 对所有 judge 相同，必须扣。"
        "σ²_η 是<b>相对所选人类总体</b>定义的：换一群人当参照，这个量本身就变（F3.4 命题 2；第 4 节实测）。",
        "单次判定上的 σ²_ε（formulas.single_shot_item_var）= Var_i(y − q̂) − E[p(1−p)] − 人类噪声，逐 judge × 版本计算后面板平均；"
        "E[p(1−p)] 取同一 judge × 版本 在重复判定项上的均值——这是唯一要借重复判定的量，项集不同时为近似。"
        "<b>它在每次 bootstrap 重抽内按同一批 task 的重复判定行现估</b>（2026-10-13 起；旧口径固定为全样本点估计，"
        "使 ε、ξ、份额的 CI 漏掉 ev1 的抽样方差）。ev1 在该式中只以常数出现，故点估计不受口径影响，"
        "总误差 tot = ① + ② + ③ 与 rem = ① + ③b 中 ev1 恒等相消、两种口径完全相同（F3.4 命题 1(f)）。"
        "σ²_ξ = σ²_ε − σ²_η，在同一重抽上相减。重复判定项上 σ²_ε 用 item_deviation_var（同 F1.1.1），作对照。",
        "逐 judge 的共享偏（identifiability.one_factor_shared）：单因子模型 d_j = λ_j η + ξ_j 下 C_jk = λ_jλ_kσ²，"
        "故 λ_j²σ² = median_(k≠l) C_jk C_jl / C_kl（输入 formulas.pairwise_judge_cov）。面板 σ²_η = mean_(j≠j′) λ_jλ_j′σ² 是"
        "<b>交叉平均</b>，不等于某一个 judge 的 λ_j²σ²——把它用于单个 judge 等于假设各 judge 载荷相同（第 8 节）。",
        "复核的识别（formulas.cross_pool_check、identifiability.xpool_stats）：设 q̂_k = q + ρ_k + 二项误差。"
        "ρ₁ = Cov(q̂₂ − q̂₁, judge − q̂₁) − 第一组二项噪声，在代数上<b>恒等于</b> σ̂²_η(参照 = 第一组人) − σ̂²_η,×（两组交叉乘积）；"
        "σ̂²_η,× = mean_(j≠j′) Cov(y_j − q̂₁, y_j′ − q̂₂) 不需要扣二项噪声、也不要求题内票条件独立（F3.4 命题 2(c)）。"
        "第二组人与第一组人完全不重叠，ρ₂ 与 ρ₁ 独立。"]))
    S_.append(f"<h2>1 四层分解</h2>{figure(Fg['layers'], '(a) 主网格单次判定：① 借重复判定的 E[p(1−p)]、② ③b 逐 judge × 版本后面板平均，③a 项级；(b) 共享份额 = σ²_η / σ²_ε：红为主估计（ev1 每次重抽内现估），浅红为旧口径（ev1 固定，CI 偏窄），灰为重复判定项对照。')}")
    S_.append(ul([
        "共享偏占全部误差（不含 μ²）σ²_η/(ev1 + σ²_ε)（主结论）：" + "；".join(f"{m98.VLAB[v]} {pc(shev[v])}" for v in HV)
        + "；含 μ² 的 σ²_η/tot：" + "；".join(f"{m98.VLAB[v]} {St[f'Jshtot|{v}']['est']:.0%}" for v in HV) + "。",
        "辅助：占单题偏的份额 σ²_η/σ²_ε（依赖借来的 ev1，见结论摘要）：" + "；".join(f"{m98.VLAB[v]} {pc(sv[v])}" for v in HV)
        + "。重复判定项对照：" + "；".join(f"{v} {pc(sr[v])}" for v in HV) + "。",
        "gold 上四层大致是 手抖 : 整体偏 : 共享偏 : 独有偏 ≈ " + " : ".join(
            f"{max(St[f'{k}|gold']['est'], 0) / sum(max(St[f'{kk}|gold']['est'], 0) for kk in ('Jev1', 'Jmu2', 'etaJ', 'Jxi')):.0%}"
            for k in ("Jev1", "Jmu2", "etaJ", "Jxi")) + "。",
        f"两套数据在 gold 上的份额差（{sv['gold']['est']:.0%} vs {sr['gold']['est']:.0%}）主要来自分母：单次判定的 σ²_ε 借用的 judge 噪声与重复判定项集不完全同质。"
        "这正是 σ²_η/σ²_ε 对 ev1 敏感的量级，也是头条改用不含 ev1 的比值的原因。σ²_η 本身两套数据同量级（第 2 节）。"]))
    S_.append("<h3>ev1 口径对照（点估计相同，只差 CI）</h3>" + table(
        ["量", "版本", "旧口径：ev1 在重抽中固定", "新口径：每次重抽内现估", "点估计"],
        [[t, m98.VLAB[v], f"[{St[f'{a}|{v}']['ci'][0] * s:+.2f}, {St[f'{a}|{v}']['ci'][1] * s:+.2f}]",
          f"[{St[f'{b}|{v}']['ci'][0] * s:+.2f}, {St[f'{b}|{v}']['ci'][1] * s:+.2f}]",
          f"{St[f'{a}|{v}']['est'] * s:+.2f}"]
         for t, a, b, s in (("① 手抖 ev1 ×10⁻²", "Jev1", "Jev1rs", 100), ("③ 单题偏 σ²_ε ×10⁻²", "Jeps", "Jepsrs", 100),
                            ("③b 独有偏 σ²_ξ ×10⁻²", "Jxi", "Jxirs", 100), ("共享份额 %", "Jshare", "Jsharers", 100))
         for v in ("gold", "M1", "M5")]))
    wid = lambda a, b, v: (St[f"{b}|{v}"]["ci"][1] - St[f"{b}|{v}"]["ci"][0]) / (St[f"{a}|{v}"]["ci"][1] - St[f"{a}|{v}"]["ci"][0])
    S_.append(ul([
        "旧口径下 ① 的 CI 宽度恰好为 0（ev1 被固定成常数），这正是问题的直观形态；现估后原判据 ① 的 CI 为 "
        f"[{St['Jev1rs|gold']['ci'][0] * 100:.2f}, {St['Jev1rs|gold']['ci'][1] * 100:.2f}] ×10⁻²。",
        f"③ 单题偏 σ²_ε 的 CI 只略宽（原判据 ×{wid('Jeps', 'Jepsrs', 'gold'):.2f}、复合化 ×{wid('Jeps', 'Jepsrs', 'M1'):.2f}、"
        f"粗粒化 ×{wid('Jeps', 'Jepsrs', 'M5'):.2f}）：σ²_ε = Var(d) − ev1 − 人类噪声，重抽里 Var(d) 与 ev1 同向波动（judge 抖得多时两者都大），"
        f"相减抵消掉一部分。但 ③b σ²_ξ = σ²_ε − σ²_η 与份额里 σ²_η 不含 ev1，抵消不了，CI 明显变宽"
        f"（σ²_ξ ×{wid('Jxi', 'Jxirs', 'gold'):.2f} / ×{wid('Jxi', 'Jxirs', 'M1'):.2f} / ×{wid('Jxi', 'Jxirs', 'M5'):.2f}，"
        f"份额 ×{wid('Jshare', 'Jsharers', 'gold'):.2f} / ×{wid('Jshare', 'Jsharers', 'M1'):.2f} / ×{wid('Jshare', 'Jsharers', 'M5'):.2f}）。"
        "这与 F3.4 仿真里“固定口径下偏窄的正是 ξ 与份额”一致。",
        "③a 共享偏 σ²_η、总误差 tot、rem、② 整体偏与一致率不含 ev1，两种口径<b>逐位相同</b>，表中不再重复。",
        "F3.4 的仿真给出这一修正的量级：固定口径下 σ²_ξ 的 95% CI 覆盖率 83%–90%、份额 83%–90%；现估后 90%–96%、91%–96%。"
        "本节以下各图各表一律用现估口径，旧口径只在本表留档。"]))
    S_.append(figure(Fg["ternary"], "三元坐标：每个点按（手抖, 独有偏, 共享偏）三块的相对大小定位（整体偏 μ² 不到 5%，略去）；"
                     "小点云为 400 次任务簇重抽（手抖与独有偏按 ev1 现估口径）。"))
    tot3 = lambda v: sum(max(St[f"{k}|{v}"]["est"], 0) for k in ("Jev1", "Jxi", "etaJ"))
    sh3 = {v: St[f"etaJ|{v}"]["est"] / tot3(v) for v in HV}
    S_.append(ul([f"共享偏占全部误差（三块之和）的 {min(sh3.values()):.0%}–{max(sh3.values()):.0%}："
                  + "、".join(f"{m98.VLAB[v]} {sh3[v]:.0%}" for v in HV) + "。",
                  "原判据、复合化、主观化、粗粒化四个点挤在三角形中部一小块、云团大面积重叠：构成比例在这几种写法之间没有可分辨的差别——改写改变的是总量，不是配方；去自包含略偏下。"
                  "负向化的云明显偏向“手抖”一角：它的单题偏（共享 + 独有）本来就最小，剩下的主要是抽样噪声。"]))
    S_.append(f"<h3>共享偏在单项上长什么样</h3>{figure(Fg['grid'], '每个气泡是一组（人判满足的人数, judge 判满足的个数）相同的项，面积 ∝ 项数；绿 = 至少 7 个 judge 与人类多数同向，红 = 至少 7 个 judge 与人类多数相反，灰 = judge 自己分裂。主网格单次判定，9 judge 都有判定的项。')}")
    G_ = pd.DataFrame(R["grid_counts"])
    G_["red"] = ((G_["qr"] > .5) & (G_["nmet"] <= 2)) | ((G_["qr"] < .5) & (G_["nmet"] >= 7))
    red = {v: G_[(G_["version"] == v) & G_["red"]] for v in HV}
    tot = {v: int(G_.loc[G_["version"] == v, "n"].sum()) for v in HV}
    near = lambda v: int(red[v].loc[red[v]["qr"].isin([.4, .6]), "n"].sum())
    clear = lambda v: int(red[v].loc[red[v]["qr"] >= .8, "n"].sum())
    S_.append(ul(["红色气泡是“大家一起偏”最极端的样子：9 个 judge 里至少 7 个站在人类多数的反面。各版本占比："
                  + "、".join(f"{m98.VLAB[v]} {int(red[v]['n'].sum())}/{tot[v]}（{red[v]['n'].sum() / tot[v]:.1%}）" for v in HV) + "。",
                  f"原判据上红色主要在人类 3:2 的两列（2/5、3/5，{near('gold')}/{int(red['gold']['n'].sum())} 项）：人自己就分裂，judge 整体倒向少数一方。"
                  f"复合化、粗粒化上红色移到人类明确判满足的 4/5、5/5 列（M1 {clear('M1')} 项 = {clear('M1') / tot['M1']:.1%}、M5 {clear('M5')} 项 = {clear('M5') / tot['M5']:.1%}，原判据 {clear('gold')} 项 = {clear('gold') / tot['gold']:.1%}）："
                  "人基本都认为满足，judge 却集体判不满足——与 F1.1.1 中 M1/M5 上 judge 整体更严一致。",
                  "这与第 2 节 σ²_η 变大是同一件事的两种看法。"]))
    S_.append(figure(Fg["alluvial"], "同一单元 u = (回答, 判据族) 的原判据项与改写项配对（formulas.consensus_category，k = 7）；"
                     "左列为原判据上的类别，右列为改写后的类别，带宽 ∝ 项数。“两边都同向”的流比其余大一两个量级，未画，数量标在图上方。M5 在任务层合并，无配对单元。"))
    S_.append(ul([
        "配对单元上“反向”占比（原判据 → 改写）：" + "；".join(
            f"{m98.VLAB[v]} {St[f'fl_redg|{v}']['est']:.1%} → {St[f'fl_redk|{v}']['est']:.1%}（差 {ct(St[f'fl_dred|{v}'], d=1)} pp）" for v in PV) + "。",
        f"复合化后的反向项里，{St['fl_fromgreen|M1']['est']:.0%} [{St['fl_fromgreen|M1']['ci'][0]:.0%}, {St['fl_fromgreen|M1']['ci'][1]:.0%}] "
        f"在原判据上是“同向”的（{R['flows']['M1'][0][2]}/{sum(r[2] for r in R['flows']['M1'])} 项）：同一个回答、同一条要求，原写法下 judge 与人站在一边，"
        "改成复合写法后 judge 集体倒向了另一边。这是“写法把 judge 一起带偏”最直接的配对证据。",
        "反向并不“粘”在某些题上：原判据上反向的项，改写后大多回到同向（M1 "
        f"{R['flows']['M1'][2][0]}/{sum(R['flows']['M1'][2])}、M2 {R['flows']['M2'][2][0]}/{sum(R['flows']['M2'][2])}）。"
        "共享偏是“回答 × 具体写法”层面的，不是某些回答天生让 judge 一起出错。",
        "反向项本身少（每版本 4–24 项），比例差的 CI 宽；只有复合化的差不含 0。"]))
    S_.append(f"<h2>2 共享偏：两套数据与版本差</h2>{figure(Fg['eta'], '括号内为（重复判定项 / 主网格项）。单次判定不需要扣 judge 噪声，项数大 4–13 倍，作为主估计。')}")
    S_.append(ul([
        "主网格单次判定的 σ²_η：" + "；".join(f"{m98.VLAB[v]} {ct(St[f'etaJ|{v}'], sign=False)}" for v in HV) + "（×10⁻²）。",
        "复合化、粗粒化让共享偏和独有偏都变大（见结论摘要），负向化的共享偏略小于原判据；份额在各写法间大体稳定。",
        "<b>标注批次结构的敏感性</b>（2026-10-14 按 F3.4 评审 m6 加；<code>identifiability.eta_batch_centered</code>）：每个批次（876、G1–G8）由固定 5 人标注、"
        "每个 task 跨多个批次，批次层面的整组宽严差对同批次所有题、所有 judge 相同，会冒充共享偏；任务簇 bootstrap 不重抽批次。"
        "先扣批次均值后 σ̂²_η：" + "；".join(f"{m98.VLAB[v]} {St[f'etaJ|{v}']['est'] * 100:.3f} → {ct(St[f'etaJbc|{v}'], d=3, sign=False)}" for v in HV)
        + "（×10⁻²）。影响小，方向是不扣时略偏大；扣批次均值也会去掉真 η 里与批次相关的部分，所以这是敏感性，不是修正。"]))
    S_.append(figure(Fg["etaxi"], "横轴共享偏、纵轴独有偏，点估计 ± 95% CI；灰线为等共享份额线。主网格单次判定。"))
    S_.append(ul(["复合化、粗粒化的箭头沿 40%–60% 等份额线向右上走：两块同比例放大；负向化往左下，两块都变小。"
                  "改写改变的是单题偏的总量，共享份额在各写法间大体稳定。"]))
    S_.append(f"<h2>3 逐对 judge</h2>{figure(Fg['pair'], 'σ²_η(j,j′) = 两 judge 共有项上 mean(d̃_j·d̃_j′) − 人类噪声（formulas.pairwise_judge_cov），点估计。')}")
    S_.append(ul([f"36 对全部在 {np.nanmin(off) * 100:.2f}–{np.nanmax(off) * 100:.2f} ×10⁻²（{int((off > 0).sum() / 2)}/36 为正），没有明显的“同厂抱团”块：共享偏是全体 judge 共有的。"]))
    S_.append(f"<h2>4 第二组人复核：共享偏是不是主批次标注员的错</h2>{figure(Fg['xpool'], 'judge 侧用主网格 9 judge 的均值（各自扣 μ̂）。(a) 灰方块为 E[(q̂₁ − q̂₂)²] 扣掉两侧二项噪声后的剩余；(b) 两条竖线为两种极端解释下的期望斜率。')}")
    S_.append(ul([
        f"两组人之间超出二项噪声的分歧：合并 {ct(St['xp_excess|all'])} ×10⁻²，" + "、".join(f"{v} {ct(St[f'xp_excess|{v}'])}" for v in XV)
        + "。它是两组人整组偏离之和 σ²_ρ₁ + σ²_ρ₂ 的上界，量级远小于 σ²_η。",
        f"ρ₁ 合并 {ct(St['xp_rho1|all'])}，" + "、".join(f"{v} {ct(St[f'xp_rho1|{v}'])}" for v in XV)
        + f" ×10⁻²；同一批项上 σ²_η = {ct(St['etaJov|all'], sign=False)}。"
        "<b>ρ₁ 为负不是“标注员多扣噪声”</b>——见下一小节的更正。",
        "所以：judge 与主批次人类分歧的地方，换一组完全不重叠的人来标，多半仍不往 judge 那边挪；换参照后共享偏不降反升，"
        "这一块记在 judge 头上。人类整体对判据的理解本身就是我们的参照（q 的定义），但“人类整体”只能由抽到的几组人代表，"
        "所以 σ²_η 的大小依赖参照人群（下一小节与 F2.3 第三组人）。",
        "局限：复核只覆盖 gold/M1/M2（稳定性臂的设计），复合化之外的改写版本无法复核；第二组每项 2–5 人，二项噪声较大，CI 偏宽。",
        f"更正：此前在对话中给出的探索性数字（超出噪声部分 0.23 ×10⁻²、斜率 0.16）未对第二组同人重复标注去重、也没有 CI；"
        f"去重后为 {St['xp_excess|all']['est'] * 100:.2f} ×10⁻² 与 {St['xp_slope|all']['est']:.2f}，结论不变。"]))
    S_.append(f"<h3>更正（2026-10-13 / 2026-10-14）：ρ₁ 是两种参照之差，σ̂²_η 依赖参照人群</h3>{figure(Fg['xeta'], '仅用第二组人重合项里 9 judge 齐全的那些（逐版本各自扣 μ̂_j；identifiability.xpool_stats）。(a) 同一批 judge 数据配三种人类参照；(b) ρ₁ 的两种算法与零模型范围（绿带，来自 F3.4 的 400 份仿真：按实测 k₁ 分布抽同样多的项、第二组人数按实测 m₂ 分布，第一组人没有自身偏离）。')}")
    S_.append(ul([
        f"<b>2026-10-13 的更正（保留）</b>：v2 把 σ̂²_ρ₁ &lt; 0 读成“同一项上 5 名标注员的倾向不同（宽严异质）时扣除项多扣约 s²_p/(m(m−1))”。"
        "推导与仿真都否定这一解释：标注员从总体随机分派时，条件于这 m 人确实“多扣” s²_π/(m−1)，但这 m 人整组偏离 ρ = π̄ − q 的方差"
        "恰好等于它（E ρ² = σ²_π/m = E[s²_π/(m−1)]），<b>相对总体倾向 q，q̂(1−q̂)/(m−1) 是 E(q̂ − q)² 的无偏估计，异质本身不造成偏差</b>"
        f"（identifiability.leniency_overdeduction 的附注；F3.4 情景 S3，单测 test_leniency_heterogeneity_does_not_bias_eta）。",
        f"<b>ρ₁ 的真身是一个恒等式</b>：ρ₁ ≡ σ̂²_η(参照 = 第一组人) − σ̂²_η,×（两组交叉）。在同一批 "
        f"{n['XE_items']['all']} 项上按版本内扣 μ̂_j 重算，ρ₁ = {ct(St['xe_rho1|all'])}、η̂₁ − η̂ₓ = {ct(St['xe_eta1_minus_etax|all'])} ×10⁻²，"
        f"逐位相符（第 4 节开头的 {St['xp_rho1|all']['est'] * 100:+.2f} 用的是 cross_pool_check 的口径：judge 侧的 μ̂_j 在全主网格上估、"
        "项集放宽到 nj ≥ 2，差别只在去均值的样本；下文与零模型比较一律用 xpool_stats 口径的值，避免口径混用）。"
        "所以 ρ₁ &lt; 0 的意思是：<b>把一半参照换成第二组人以后，算出来的共享偏更大</b>。",
        f"<b>ρ₁ 是边缘证据</b>（2026-10-14 更正）：零模型（第一组人没有自身偏离、两组同一总体）下 ρ₁ 的 95% 范围 {nulr} ×10⁻²"
        + (f"（均值 {nul['rho1']['mean'] * 100:+.2f}）" if nul.get("rho1") else "")
        + f"，实测 {St['xe_rho1|all']['est'] * 100:+.2f} 在{npx('rho1')}（<code>identifiability.null_percentile</code>）；任务簇 CI 也不含零模型均值。"
        "两种推断宽度相近、结论一致：单看 ρ₁ 不足以下结论。上一版“与零模型相容”“任务簇 CI 不含 0 不是设计意义上的显著”撤回——"
        "任务簇 bootstrap 本来就是对题总体的基于设计的推断。",
        f"<b>σ²_η 依赖参照人群</b>：参照 = 第一组人时 {ct(St['xe_eta1|all'], sign=False)}、两组交叉 {ct(St['xe_etax|all'], sign=False)}、"
        f"参照 = 第二组人时 {ct(St['xe_eta2|all'], sign=False)} ×10⁻²（第二组 − 第一组 {ct(St['xe_eta2_minus_eta1|all'])}"
        + (f"，零模型 95% 范围 [{nul['eta2_minus_eta1']['lo'] * 100:+.2f}, {nul['eta2_minus_eta1']['hi'] * 100:+.2f}]" if nul.get("eta2_minus_eta1") else "")
        + f"，实测在{npx('eta2_minus_eta1')}：<b>零模型被拒绝</b>）。",
        "<b>为什么不是“两组人松紧不同”</b>（2026-10-14 撤回上一版的这句机制解释）：η̂_k ≈ K − 2·Cov(ȳ, q̂_k) + [Var(q̂_k) − h̄_k]（ȳ = judge 面板均值，版本内去均值），"
        "若第二组人只是整体更严 q₂ = q − c，Var 与 Cov 都不变，c 只进 μ̂_j、被按 judge 去均值消掉，不进 η̂；二项噪声扣除项对两组各自无偏。"
        f"实测拆分：ΔVar = Var(q̂₂) − Var(q̂₁)（各扣噪声）= {ct(St['xe_dvq21|all'])}，Cov(ȳ, q̂₁) − Cov(ȳ, q̂₂) = {ct(St['xe_dcov12|all'])}"
        f"（{npx('dcov12')}），η̂₂ − η̂₁ ≈ ΔVar + 2 × 后者：驱动项是 judge 均值与第一组人的协方差比与第二组人的大。"
        f"两组满足率整体差 {gapq} 个百分点，按上面的说明不进 η̂。",
        f"<b>第三组人（<a href=\"{F23}\">F2.3</a>）把差别定位到第二组</b>：同一批 {n118} 个 gold 项、三组互不重叠的人当参照，"
        f"σ̂²_η = {e118('x_eta1|x3')}（G1–G8）/ {e118('x_eta2|x3')}（稳定性臂）/ {e118('x_eta3|x3')}（G9/G10 gold）×10⁻²；"
        f"η̂₂ − η̂₁ = {e118('x_d21|x3')}（同一批项上仍在 → 选题效应不足以解释）、η̂₃ − η̂₁ = {e118('x_d31|x3')}、η̂₃ − η̂₂ = {e118('x_d32|x3')}（不显著）。"
        f"协方差通道上 Cov(ȳ, q̂₁) − Cov(ȳ, q̂₂) = {e118('x_dcov12|x3')}、Cov(ȳ, q̂₁) − Cov(ȳ, q̂₃) = {e118('x_dcov13|x3')}（≈ 0）："
        "第三组人与第一组一致，第二组（稳定性臂，设计也不同：同人连标 gold 与改写、按共识强度分层选题、每项 2–5 人）偏低；η̂₃ 高于 η̂₁ 主要来自第三组 q 的方差更大。"
        "<b>读作人群判读风格差异</b>。",
        "<b>结论</b>：方向不变——换任何一组不重叠的人当参照，共享偏都不降反升，这一块记在 judge 头上。"
        "<b>以 G1–G8 为参照时 σ̂²_η 在三组里最小、可能偏低</b>；但上一版“σ̂²_η 只是下界、真值只会更大”撤回，哪一组更接近“标注员总体”，三组数据定不了。"
        "用户已确认标注员对 judge 输出全盲，本报告不使用“人参考了 judge”一类解释。",
        f"σ̂²_ρ₁ = Var̂(q̂₁) − Cov(q̂₁, q̂₂) = {ct(St['xe_s2rho1|all'])}（{npx('s2rho1')}）、σ̂²_ρ₂ = {ct(St['xe_s2rho2|all'])} ×10⁻²"
        + (f"（零模型 [{nul['s2rho1']['lo'] * 100:+.2f}, {nul['s2rho1']['hi'] * 100:+.2f}] / "
           f"[{nul['s2rho2']['lo'] * 100:+.2f}, {nul['s2rho2']['hi'] * 100:+.2f}]）" if nul.get("s2rho1") else "")
        + "：第一组人有一点第二组人没有的题间变化，与上面“第二组人与 judge 的协方差偏低”是同一现象的另一侧。"]))
    dg = n["diag"]
    S_.append(figure(Fg["xscatter"], "同一数据的散点版：横轴是 judge 与第一组人的差，纵轴是换一组人以后人的判断挪了多少。"
                     "若共享偏是第一组人的错，点云应沿红虚线（斜率大）；若是 judge 的，沿蓝虚线（只剩第一组人自身二项噪声带来的回归）。"))
    S_.append(ul([f"点云的走向（黑实线，斜率 {ct(St['xp_slope|all'], k=1)}）离红虚线很远：judge 与第一组人差得多的项上，第二组人并没有跟着往 judge 那边挪，"
                  "共享偏不是第一组人的错这一方向成立。",
                  f"但实测斜率<b>低于</b>蓝虚线（“全归 judge”时的零值 {ct(St['xp_slope_null|all'], k=1)}；两者之差 = ρ₁/Var(gap)），"
                  "这本身就是偏离零模型的地方，与上一小节 ρ₁ &lt; 0、η̂₂ &gt; η̂₁ 是同一个信号：第二组人在这些项上与 judge 的协方差比第一组人更低。"
                  "上一版把“比蓝虚线还平”当作支持“不是第一组人的错”的证据，读法有误，予以更正（2026-10-14）。"]))
    S_.append("<h2>7 多 judge 合议能救回多少</h2>" + figure(Fg["ens"],
        "从 9 个 judge 里取 K 个（全部组合不超过 36 个则全取，否则固定种子抽 36 个），对子集取平均；"
        "(a) 均方差（formulas.ensemble_mse，judge 已各自扣 μ̂）与四层模型预测（formulas.ensemble_mse_pred）；"
        "(b) K 个 judge 多数票与人类多数票的一致率（formulas.ensemble_majority_agreement，原始判定，不扣 μ）。主网格单次判定，9 judge 都有判定的项。"))
    S_.append(ul([
        "(a) 实测点沿四层模型的 1/K 曲线下降，K 越大越贴近地板 σ²_η（虚线），永远到不了 0：合议只能消掉手抖与独有偏，共享偏原样留下。"
        "实测与预测吻合主要检验的是“各 judge 独有偏与噪声等方差、互相独立”的近似（两者有代数联系，见 ensemble_mse docstring），不是独立证据。",
        "(b) 一致率是直接读数：" + "；".join(f"{m98.VLAB[v]} {St[f'ensA|{v}|1']['est'] * 100:.1f} → {St[f'ensA|{v}|9']['est'] * 100:.1f}"
                                    f"（{ct(St[f'ensG|{v}'], d=1)}）" for v in HV) + "（每 100 道；K = 1 → 9）。",
        f"9 个 judge 多数票只把一致率提高约 1–2 道/100 道；复合化在 K = 9 时（{St['ensA|M1|9']['est'] * 100:.1f}）仍低于原判据的单个 judge（{St['ensA|gold|1']['est'] * 100:.1f}）。"
        "坏写法造成的一致率损失，靠多 judge 合议补不回来——这是共享偏在价目表口径上的直接后果。"]))
    S_.append(figure(Fg["waterfall"], "从单个 judge 的总误差（四层之和）出发，依次去掉各补救手段能消掉的部分：重跑多次（去手抖，K→∞）、"
                     "校准（减常数，去整体偏）、多 judge 合议（去独有偏，K→∞）；最后一柱是这些办法都去不掉的共享偏。主网格单次判定，点估计。"))
    S_.append(ul([f"三种补救都用到极限后，原判据还剩 {St['etaJ|gold']['est'] * 100:.2f}、复合化 {St['etaJ|M1']['est'] * 100:.2f}、"
                  f"粗粒化 {St['etaJ|M5']['est'] * 100:.2f}（×10⁻²）：复合化、粗粒化剩下的地板约为原判据单个 judge 总误差的 "
                  f"{St['etaJ|M1']['est'] / sum(max(St[f'{k}|gold']['est'], 0) for k in ('Jev1', 'Jmu2', 'Jxi', 'etaJ')):.0%}"
                  f"、{St['etaJ|M5']['est'] / sum(max(St[f'{k}|gold']['est'], 0) for k in ('Jev1', 'Jmu2', 'Jxi', 'etaJ')):.0%}。"
                  "这是理想化的上界（无限次重跑、无限个 judge），实际 9 个 judge 的效果见上图 (a)。"]))
    S_.append("<h2>6 排查：负向化的共享偏为什么在 v1 里是负的</h2>" + table(
        ["版本", "重复判定项数", "其上 σ²_η（重复 p̂）", "同一批项、改用单次判定", "全部项数", "全部项、单次判定", "q̂ 居中占比（重复项 / 全部）"],
        [[m98.VLAB[v], dg[v]["n_RH"], f"{St[f'eta|{v}']['est'] * 100:+.2f}", f"{dg[v]['eta_single_on_RH'] * 100:+.2f}", dg[v]["n_all"],
          f"{dg[v]['eta_single_all'] * 100:+.2f}", f"{dg[v]['mid_share_RH']:.0%} / {dg[v]['mid_share_all']:.0%}"] for v in HV]))
    S_.append(ul([
        f"负向化的重复判定项只有 {dg['M4']['n_RH']} 个（来自 39 个 task），其中 q̂ 居中（人有分歧）的只有约 {dg['M4']['mid_share_RH'] * dg['M4']['n_RH']:.0f} 个。"
        "σ²_η 的信息全部来自这些居中项：q̂ = 0 或 1 的项人类噪声为 0，judge 又大多一致，乘积≈0。",
        "在这十来个居中项上，扣掉的人类噪声 q̂(1−q̂)/(m−1)（q̂ = 0.6 时 0.06）是逐项的期望值，而 judge 两两乘积在少数几项上恰好为负"
        "（judge 之间意见分裂、正负相抵），几项就把均值拉成负的。换成同一批项的单次判定也为负，说明不是 p̂ 与 y 的差别，而是这批项本身太少。",
        f"负向化全部 {dg['M4']['n_all']} 项上 σ²_η = {ct(St['etaJ|M4'], sign=False)} ×10⁻²，份额 {pc(sv['M4'])}，与其他写法同一量级。"
        "负向化的共享偏点估计确实是六种里最低的，且比原判据小（"
        f"{ct(St['detaJ|M4'])}），这与 F1.1.1 里负向化的单题偏 σ²_ε 最小一致：负向改写后 judge 与人的分歧整体就少。",
        f"其余写法的重复判定项（{min(n['RH_items'][v] for v in HV)}–{max(n['RH_items'][v] for v in HV)}）与全部项给出的 σ²_η 同量级；粗粒化同样只有 {n['RH_items']['M5']} 项但没有翻负，说明小样本下的翻负是偶然的，不是负向化特有的现象。"
        "教训：σ²_η 只靠人有分歧的项识别，几十项的估计不能单独读。"]))
    rp = lambda k, r, v: St[f"rep_{k}|{r}|{v}"]
    pc1 = lambda q: f"{q['est']:.1%} [{q['ci'][0]:.1%}, {q['ci'][1]:.1%}]"
    ppd = lambda q: f"{q['est'] * 100:+.0f} [{q['ci'][0] * 100:+.0f}, {q['ci'][1] * 100:+.0f}] pp"
    S_.append("<h2>8 代表 judge 逐个（主表口径）</h2><p>OpenAI / Anthropic / DeepSeek / 智谱 各取一个，取该家原判据上与人多数一致率最高的型号（2026-10-11 定；Gemini 暂不纳入，"
              "唯一可用的 Gemini 3.7 Flash 因循环性退出 v1.2 面板）。逐个报告：总误差 E[(y − q)²]（扣人类抽样噪声）、② 整体偏、"
              "<b>③a 该 judge 自己的共享偏 λ_j²σ²_η</b>（单因子三元组，<code>identifiability.one_factor_shared</code>）、"
              "其余 = 总误差 − ② − ③a（重跑与合议能去掉的部分）。"
              "① 与 ③b 不再逐个拆：① 逐 judge × 版本取自重复判定项，M3–M5 每 judge 只有 60–75 项，拆开不稳；总误差里 ① 相消，不受影响。</p>"
              f"<p><b>口径更正（2026-10-13）</b>：v2 给每个 judge 套用<b>面板</b> σ²_η = mean_(j≠j′) λ_jλ_j′σ²。它是交叉平均，"
              "等于假设各 judge 的载荷 λ_j 相同；载荷不等时这一口径会把趋势画反——F3.4 的仿真里真值随 λ 增大（19% → 37%），"
              "面板口径却随 λ 减小（46% → 22%），因为载荷大的 judge 总误差也大。下表与下图改用逐 judge 的单因子估计，"
              f"面板口径作对照（配对差：" + "、".join(f"{REP_SHORT[md]} {ppd(rp('shdiff', r, 'gold'))}" for r, md in enumerate(REP))
              + "，原判据）。</p>"
              + figure(Fg["rep"], "主网格单次判定；与第 1 节同一组重抽。(b) 共享占比 = 该 judge 的 λ_j²σ²_η / 该 judge 总误差（实心点），"
                                  "灰竖线为旧口径（借面板 σ²_η）；这一块换成更强的 judge、做多 judge 合议都去不掉。")
              + table(["judge", "版本", "总误差（×10⁻²）", "② 整体偏", "其余（能去掉）", "③a 自己的共享偏", "占总误差（单因子）", "占总误差（旧：借面板）", "与人多数一致"],
                      [[REP_SHORT[md] if c == 0 else "", m98.VLAB[v], ct(rp("tot", r, v), sign=False), ct(rp("mu2", r, v)),
                        f"{(rp('tot', r, v)['est'] - max(rp('mu2', r, v)['est'], 0) - max(rp('own', r, v)['est'], 0)) * 100:+.2f}",
                        ct(rp("own", r, v), sign=False), pc(rp("shown", r, v)), pc(rp("shtot", r, v)), pc1(rp("acc", r, v))]
                       for r, md in enumerate(REP) for c, v in enumerate(HV)]))
    shn = {r: rp("shown", r, "gold") for r in range(len(REP))}
    S_.append(ul([
        "原判据上总误差：" + "、".join(f"{REP_SHORT[md]} {rp('tot', r, 'gold')['est'] * 100:.2f}" for r, md in enumerate(REP))
        + "；逐 judge 自己的共享偏占比 " + "、".join(f"{REP_SHORT[md]} {pc(shn[r])}" for r, md in enumerate(REP)) + "。",
        f"<b>撤下 v2 的“总误差越小的 judge，共享占比越高（四家单调）”</b>：那条单调关系是等载荷假设的产物。"
        f"按单因子逐个估后，四家都落在 {min(shn[r]['est'] for r in shn):.0%}–{max(shn[r]['est'] for r in shn):.0%} 之间、CI 大面积重叠，"
        f"与总误差的排序不再单调（总误差最大的 gpt-6-astra 占比 {shn[0]['est']:.0%}，最小的 GLM-5.2 {shn[3]['est']:.0%}）。"
        "配对差里只有 gpt-6-astra 与 opus-5 的 CI 贴着 0，其余两家可忽略——也就是说数据既不支持“占比随总误差单调下降”，"
        "也不支持“各家载荷相同”，只支持“四家都有三到五成是去不掉的共享偏”。"
        "这些 CI 只反映题抽样（任务簇 bootstrap 不重抽 judge，是条件于这 9 个 judge 的区间），单因子 CI 的覆盖率也还没有仿真验证。",
        f"复合化：面板共享偏 {St['etaJ|M1']['est'] * 100:.2f} ×10⁻²，单这一块就与 opus-5 在原判据上的全部误差（{rp('tot', 1, 'gold')['est'] * 100:.2f}）相当；"
        "四家总误差都约翻倍（" + "、".join(f"{rp('tot', r, 'M1')['est'] * 100:.2f}" for r in range(len(REP))) + "）。换成最强的单个 judge，坏写法的代价仍在。",
        "整体偏 ② 四家都接近 0（≤ 0.6 ×10⁻²），与面板结论一致：差距主要不是可以一次校准掉的常数。",
        "与人多数一致率：原判据 " + "、".join(f"{rp('acc', r, 'gold')['est']:.1%}" for r in range(len(REP))) + "；复合化 "
        + "、".join(f"{rp('acc', r, 'M1')['est']:.1%}" for r in range(len(REP))) + f"，都低于 9 票合议在原判据上的 {St['ensA|gold|9']['est']:.1%}，也都低于各自在原判据上的水平。",
        "限定：单因子口径假设 d_j = λ_jη + ξ_j（一个共同因子）。第 3 节的 36 对协方差全为正、无抱团块，支持单因子；"
        "但三元组比值在 C_kl 很小时不稳，逐 judge 的 CI 比面板宽，M3–M5 尤其宽（项少）。"]))
    S_.append("<h2>5 对模型与论文的含义</h2>" + ul([
        "四层各自能用什么办法去掉：① 手抖——多跑几次；② 整体偏——校准一个常数；③b 独有偏——多 judge 合议；"
        "③a 共享偏——重跑、校准、合议都去不掉，只能改判据。",
        f"共享偏在所有写法上都占 judge 全部误差（不含整体偏）的约 {min(x['est'] for x in shev.values()):.0%}–{max(x['est'] for x in shev.values()):.0%}"
        "（σ²_η/(ev1 + σ²_ε)，不依赖重复判定子集）；复合化、粗粒化让它的绝对量变大（独有偏也同步变大）。"
        "“判据写法是变量”的落点：坏写法放大的误差里，有相当一部分是所有 judge 一起犯的，换 judge、多 judge 合议都去不掉。"
        "（“占单题偏的四到六成”是依赖借来的 ev1 的辅助口径，不作头条。）",
        "<b>进论文时要带的四条限定（2026-10-13 按 F3.4 补，2026-10-14 修订）</b>："
        "(i) σ²_η 是相对所选人类参照人群定义的，换一群人当参照它就变（第 4 节与 F2.3：同一批项上三组人给出不同的值，"
        "以 G1–G8 为参照时最小、可能偏低）；论文须注明参照人群，不写“下界”；"
        "(ii) 逐 judge 的共享占比必须用单因子口径，不能把面板 σ²_η 除以单个 judge 的总误差（第 8 节），"
        "“越准的 judge 共享占比越高”这条不能写进论文；"
        "(iii) ① 与 ③b 的拆分依赖“重复判定子集是主网格的随机子集”，而 M3–M5 每 judge 只有 60–75 项，"
        "逐版本只宜把 σ²_η、tot、σ²_η/tot、σ²_η/(ev1 + σ²_ε) 当主结论（F3.4 情景 S1），σ²_η/σ²_ε 只作辅助；"
        "(iv) 任务簇 bootstrap 的名义 95% CI 实际覆盖约 93%（F3.4 合并 10 个配置），且不重抽批次与 judge，按略窄读。",
        "待定：这条主张进论文的验证标准由用户看完结果后定。"]))
    if r1_sec:
        S_.append(r1_sec)
    if R127:
        S_.append(m127.tech_rm02(R127, m98))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/100_four_layer.py --stage compute</code>", "装载（复用 98）+ 联合任务簇 bootstrap", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/100_four_layer.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/100b_four_layer_plain.py</code>", "人话版", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>experiments/analysis/122_binarization_floor.py</code>", "评审复算 R1：二值化地板（第 9 节；新函数在 <code>lib/identifiability.py</code> 末尾分节，单测 <code>tests/test_review_r1.py</code>）",
         "<code>results/analysis/122_binarization_floor.json</code>"],
        ["<code>lib/formulas.py</code>（四层模型段）", "shared_item_var、pairwise_judge_cov、cross_pool_check、single_shot_item_var、ensemble_mse、ensemble_mse_pred、ensemble_majority_agreement、consensus_category（另用 item_deviation_var、squared_mean_unbiased、bernoulli_var_unbiased）",
         "单测 <code>tests/test_three_layer.py</code>"],
        ["<code>lib/identifiability.py</code>（D3 修正用）", "one_factor_shared（逐 judge 共享偏）、xpool_stats（三种参照的 σ̂²_η）、cross_pool_eta",
         "单测 <code>tests/test_identifiability.py</code>；证明与仿真见 <a href=\"" + F34 + "\">F3.4</a>"],
        ["输入", "人类、judge、第二组人", "同 98；<code>data/human_labels/stability_wave*_*.jsonl</code>（第 " + "、".join(map(str, n['pool2'].get('waves', [1, 2]))) + " 波）；"
         "零模型范围读 <code>results/analysis/104_identifiability.json</code>（F3.4 产出，不重算）"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F1.1.2 四层模型</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")


def main() -> None:
    global B
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--b", type=int, default=B, help="调试用；正式产出 B = 2000")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    B = a.b
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    tag = m96.tag_of(list(libio.latest_batch_files(m98.LABEL_D)))
    out_json = Path(a.out_json) if a.out_json else OUT_D / f"100_four_layer_{tag}.json"
    if a.stage == "compute":
        stage_compute(out_json)
    else:
        stage_report(out_json, Path(a.out))


if __name__ == "__main__":
    main()