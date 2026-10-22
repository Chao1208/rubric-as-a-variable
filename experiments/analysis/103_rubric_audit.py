#!/usr/bin/env python3
"""F3.1 零人工判据体检（线 A · A1 可行性）：只用 judge 的信号 s1 / s2 能否预测判据在人类参照下的问题。

撰写者：develop agent（线 A）　时间：2026-10-12 12:20

理论（design.md 第 1 节，待验证）
    判据 c 出问题 = 在人类参照下 judge 误差大。误差里重跑抖动与 judge 间分歧 judge 自己看得见，共享偏 η 看不见。
    假设：判据对"意思不变的改写"敏感，是共享偏的可观测代理。
零人工信号（逐判据，`lib.audit`；分析单元 = gold criterion_id，项级算完取项均值，一条判据 1–2 个回答）
    s1  面板分歧扣重跑抖动 `panel_disagreement_net`（gold 重复判定，9 judge 各 R ≥ 2）
    s2a 同义改写净翻转 Δflip `paraphrase_flip_net`（gold 与 M0 各自重复判定，逐 judge 扣两侧抖动）
    s2b 同义改写下面板均值移动 |Δp̄| `paraphrase_shift`
人类真值（逐判据，`audit.human_truth`；judge 侧取主网格单次判定，与信号用的重复判定是**不同批调用**，避免共享抽样噪声）
    tot  单个 judge 与人的期望平方误差（扣人类二项噪声；F1.1.2 tot 的项级版）
    bias 面板均值（扣各 judge 整体偏 μ̂_j）与人的平方差（扣人类与 judge 噪声）：共享偏的项级量，合议去不掉
    hdis 两名标注员不一致的概率（人与人分歧）
    mism 9 票多数 ≠ 人类多数
评估：Spearman ρ、AUC（tot / bias / hdis 取最高 20% 为正类；mism 取 > 0），偏 Spearman ρ(s2, 真值 | s1) 与
    ΔAUC = AUC(rank(s1) + rank(s2a)) − AUC(s1) 作为增量；judge 拆半（4 / 5，20 种固定拆法）的半信度。
已知组效度：版本层 s1（单次判定 pdis − θ̄_v；重复判定 s1 均值）Mk − gold，与人的 hdis、tot 的 Mk − gold 对照；
    人类测得的排序 M1、M3、M5 高，M2、M4 低 → sep = min(Δ_{M1,M3,M5}) − max(Δ_{M2,M4})。
CI：任务簇 bootstrap（簇 = task，B = 2000），四张表联合重抽（`stats.joint_cluster_bootstrap`），派生量在同一组重抽上运算。
复用：装载走 102 的 load_main / load_repeated（重复判定臂在 98.ARMS 上加入 stability_t0 的 M0，见 ARMS_A1）与 98 的 load_human。
产出
    results/analysis/103_rubric_audit.json
    Project/experiment_reports/2026-10-12-F3.1-零人工判据体检-技术版.html（人话版由 103b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/103_rubric_audit.py --stage compute
    .venv/bin/python experiments/analysis/103_rubric_audit.py --stage report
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
from lib import audit as A, formulas as F, grid, ids, io as libio, stats as S  # noqa: E402

spec102 = importlib.util.spec_from_file_location("m102", REPO / "experiments/analysis/102_judge_instability.py")
m102 = importlib.util.module_from_spec(spec102)
spec102.loader.exec_module(m102)
m98 = m102.m98

OUT = REPO / "results/analysis/103_rubric_audit.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.1-零人工判据体检-技术版.html"
PLAIN = "2026-10-12-F3.1-零人工判据体检-人话版.html"
F112 = "2026-10-10-F1.1.2-四层模型-技术版.html"
F22 = "2026-10-11-F2.2-judge不稳定性-技术版.html"
AUTHOR = "develop agent（线 A）；评审修正：develop agent（F3.1/F3.2 评审修正）"
HV = m98.HV
MK = HV[1:]
RV = ["gold", "M0"] + MK
HIGH, LOW = ["M1", "M3", "M5"], ["M2", "M4"]        # 人类测得的排序（F2.1：人与人分歧 Mk − gold 显著升高 / 不变）
BASE = ["s0", "s1", "s2a", "s2b", "s2q"]              # s0 抖动基线；s2q = Δp̄² − 噪声（无偏，s2b 的平方版）
REPS = ["r_s1", "r_s2a", "r_s2b"]                     # 4 个代表 judge 上的同名信号（A3 拟用的面板）
S2 = ["s2a", "s2b"]
COMBO = {"c1a": ("s1", "s2a"), "c1b": ("s1", "s2b")}  # 等权秩和，不拟合
SIG = BASE + list(COMBO)
SIGPAIRS = [("s0", "s1"), ("s0", "s2a"), ("s0", "s2b"), ("s1", "s2a"), ("s1", "s2b"), ("s2a", "s2b"), ("s1", "r_s1"), ("s2b", "r_s2b")]
TR = ["tot", "bias", "hdis", "mism"]
#: 评审修正后的真值全集（F3.1 评审 B1）：bias = 旧口径（â 与 s0 同批，Σâ/J² ≡ s0/(2J)）；
#: bias_c = 常数修正（â 取全部项的均值，与秩无关，排序上等价于不扣）；bias_cf = cross-fit（每 judge 前 CF_AUX 次只估 â，
#: 信号改用其余各次算的 s*_cf）。
TRX = ["tot", "bias", "bias_c", "bias_cf", "hdis", "mism"]
CF_AUX = 2
NULL_NS, NULL_SEED = 300, 20261014                    # 零假设模拟次数（与评审核对脚本同为 300）
CORE_SIG = ["s0", "s1", "s2a", "s2b", "s2q"]
BIAS_ABS = 0.05                                       # "大 bias"绝对阈值（评审 B2 / I3 的直接点数口径）
SPLIT_SIG = ["s1", "s2a", "s2b", "s2q"]
KG_SIG = ["s1s", "s1r", "s0r"]                        # 已知组：单次判定 s1、重复判定 s1、重复判定抖动 s0
KG = KG_SIG + ["tot", "bias", "hdis", "mism"]
N_SPLIT, TOP = 20, 0.2
B, SEED = 2000, 20261012
REP = m102.REP
#: 2026-10-12：stability_t0 的 M0 补跑已落盘（9 judge 各 229–232 项），98/102 定稿时尚未纳入；A1 两臂 M0 都用。
ARMS_A1 = {**m98.ARMS, "stability_t0": m98.ARMS["stability_t0"] | {"M0"}}


def lab(d):
    """102 的 0/1 判定 → MET/UNMET（`formulas.propensity` 只收标签）。"""
    return ["MET" if x == 1.0 else "UNMET" for x in d]


# ================================================================ 装载
def load_all(models: list):
    m98.ARMS = ARMS_A1                     # 102.load_repeated 读 m98.ARMS
    W = m102.load_main(models)
    per, rinfo = m102.load_repeated(models)
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, hinfo = m98.load_human(m96)
    H2 = H[H["m"] >= 2].set_index("item_id")
    return W, per, rinfo, H2, hinfo


def full(per: dict, i: str, js) -> list | None:
    d = [per.get((j, i)) for j in js]
    return None if any(x is None or len(x) < 2 for x in d) else d


def item_table(W, per, H2, nj: int, splits: list, ri: list) -> tuple[pd.DataFrame, dict]:
    """每个 M0 项一行（配对 gold 项 = 同族同回答）：信号（9 judge 两侧都 R ≥ 2）、4 个代表 judge 的信号（r_*）、
    拆半信号，有人类标注时加真值。"""
    ycols = [f"y{j}" for j in range(nj)]
    Wi = W.set_index("item_id")
    g_h = Wi[(Wi["version"] == "gold")].join(H2[["q", "m"]], how="inner")
    mu = np.array([F.judge_bias(g_h[c].to_numpy(float), g_h["q"].to_numpy(float)) for c in ycols])
    m0 = sorted({i for _, i in per if ids.variant_type_of(i) == "M0"})
    drop = {"m0_items": len(m0), "m0_lack_rerun": 0, "gold_lack_rerun": 0}
    rows = []
    js = list(range(nj))
    for i0 in m0:
        g = ids.family_id_of(i0) + "__" + ids.variant_of(i0)
        dm = full(per, i0, js)
        if dm is None:
            drop["m0_lack_rerun"] += 1
            continue
        dg = full(per, g, js)
        if dg is None:
            drop["gold_lack_rerun"] += 1
            continue
        sh = A.paraphrase_shift([(lab(a), lab(b)) for a, b in zip(dg, dm)])
        r = {"item_id": g, "m0_item": i0, "criterion": ids.criterion_id_of(g), "task": ids.task_id_of(g), "domain": ids.domain_of(g),
             "s0": A.self_jitter(dg), "s1": A.panel_disagreement_net(dg), "s2a": A.paraphrase_flip_net(zip(dg, dm)),
             "s2b": sh["abs"], "s2q": sh["sq"], "dp": sh["delta"], "pg": float(np.mean([np.mean(d) for d in dg]))}
        g4, m4 = [dg[j] for j in ri], [dm[j] for j in ri]
        r |= {"r_s1": A.panel_disagreement_net(g4), "r_s2a": A.paraphrase_flip_net(zip(g4, m4)),
              "r_s2b": A.paraphrase_shift([(lab(a), lab(b)) for a, b in zip(g4, m4)])["abs"]}
        for t, (ha, hb) in enumerate(splits):
            for h, jj in (("A", ha), ("B", hb)):
                g_, m_ = [dg[j] for j in jj], [dm[j] for j in jj]
                r[f"s1{h}{t}"] = A.panel_disagreement_net(g_)
                r[f"s2a{h}{t}"] = A.paraphrase_flip_net(zip(g_, m_))
                sh_ = A.paraphrase_shift([(lab(a), lab(b)) for a, b in zip(g_, m_)])
                r[f"s2b{h}{t}"], r[f"s2q{h}{t}"] = sh_["abs"], sh_["sq"]
        r["has_h"] = g in H2.index and g in Wi.index
        if r["has_h"]:
            Y = Wi.loc[[g], ycols].to_numpy(float)
            q, m = H2.at[g, "q"], H2.at[g, "m"]
            a_hat = A.a_hat(dg)                     # 旧口径：与 s0 同批（Σâ/J² ≡ s0/(2J)，评审 B1）
            t_ = A.human_truth(Y, [q], [m], a_hat=a_hat, mu=mu)
            r |= {"tot": t_["tot"][0], "bias": t_["bias"][0], "hdis": t_["hdis"][0],
                  "mism": A.majority_mismatch(Y, [q])[0], "q": q, "m": m,
                  "braw": A.human_truth(Y, [q], [m], a_hat=np.zeros(nj), mu=mu)["bias"][0],   # 不扣 judge 噪声；bias_c 在 compute 里扣版本层常数
                  "k_h": float(H2.at[g, "k"]), "y_sum": float(Y.sum()), "p_rep": float(np.mean([np.mean(x) for x in dg])),
                  "rep_unanimous": bool(all(len(set(x)) == 1 for x in dg) and len({x[0] for x in dg}) == 1)}
            sp = A.crossfit_split(dg, CF_AUX)       # cross-fit：前 CF_AUX 次只估 â，其余只算信号
            if sp is not None:
                r["bias_cf"] = r["braw"] - A.a_hat(sp[0]).sum() / nj ** 2
                r |= {f"{k}_cf": v for k, v in A.signals(sp[1], dm).items() if k in ("s0", "s1", "s2a", "s2b", "s2q")}
        rows.append(r)
    D = pd.DataFrame(rows)
    drop |= {"paired": len(D), "paired_with_human": int(D["has_h"].sum()), "mu_gold": mu.tolist()}
    return D, drop


def criterion_table(D: pd.DataFrame) -> pd.DataFrame:
    """项 → 判据：数值列取项均值，task 取首个（同一判据只属一个 task）。"""
    num = [c for c in D.columns if c not in ("item_id", "m0_item", "criterion", "task", "domain", "has_h")]
    C = D.groupby("criterion").agg({**{c: "mean" for c in num}, "task": "first", "domain": "first", "item_id": "size"})
    return C.rename(columns={"item_id": "n_items"}).reset_index().copy()


def version_tables(W, per, H2, nj: int):
    """已知组效度用：Rv（重复判定项，9 judge 各 R ≥ 2，含 M0）项级 s1 / θ；HJ（主网格 ∩ 人类 m ≥ 2）项级 tot / bias / hdis / mism。
    bias 的 â_j 与 μ̂_j 取 judge × 版本层的点估计（â 来自重复判定项，μ̂ 来自 HJ 同版本项；重抽中固定，同 F1.1.2 的 nv1）。"""
    rows = []
    for i in sorted({i for _, i in per}):
        d = full(per, i, range(nj))
        if d is None or ids.variant_type_of(i) not in RV:
            continue
        rows.append({"item_id": i, "version": ids.variant_type_of(i), "task": ids.task_id_of(i),
                     "s1": A.panel_disagreement_net(d), "theta": float(np.mean([S.discordance(x) for x in d])),
                     **{f"a{j}": F.bernoulli_var_unbiased(np.mean(d[j]), len(d[j])) for j in range(nj)}})
    Rv = pd.DataFrame(rows)
    ycols = [f"y{j}" for j in range(nj)]
    HJ = W.set_index("item_id").join(H2[["q", "m"]], how="inner").reset_index()
    out = []
    for v in HV:
        x = HJ[HJ["version"] == v]
        Y, q, m = x[ycols].to_numpy(float), x["q"].to_numpy(float), x["m"].to_numpy(float)
        a_v = Rv.loc[Rv["version"] == v, [f"a{j}" for j in range(nj)]].mean().to_numpy()
        mu_v = np.array([F.judge_bias(Y[:, j], q) for j in range(nj)])
        t_ = A.human_truth(Y, q, m, a_hat=a_v, mu=mu_v)
        out.append(x[["item_id", "version", "task"]].assign(tot=t_["tot"], bias=t_["bias"], hdis=t_["hdis"],
                                                            mism=A.majority_mismatch(Y, q)))
    return Rv, pd.concat(out, ignore_index=True)


# ================================================================ 统计量
def _label(t, name):
    return (np.asarray(t) > 0).astype(float) if name == "mism" else A.top_fraction_label(t, TOP)


def spec_crit(C: pd.DataFrame) -> m98.Spec:
    """判据层：ρ / AUC（信号 × 真值）、偏 ρ(s2 | s1) 与 ρ(s2 | s0, s1)、组合分数相对 s1 的 ΔAUC / Δρ、信号间 ρ、
    人类参照 ρ(hdis, ·)、4 个代表 judge 的信号、拆半信度、均值。"""
    X = {c: C[c].to_numpy(float) for c in BASE + REPS + TR}
    halves = {(s, h, t): C[f"{s}{h}{t}"].to_numpy(float) for s in SPLIT_SIG for h in "AB" for t in range(N_SPLIT)}
    names = ([f"rho|{s}|{t}" for s in SIG + REPS for t in TR] + [f"auc|{s}|{t}" for s in SIG + REPS for t in TR]
             + [f"pr|{s}|{t}" for s in S2 for t in TR] + [f"pr2|{s}|{t}" for s in S2 for t in TR]
             + [f"dauc|{c}|{t}" for c in COMBO for t in TR] + [f"drho|{c}|{t}" for c in COMBO for t in TR]
             + [f"rho|{a}|{b}" for a, b in SIGPAIRS] + [f"rho|hdis|{t}" for t in ("tot", "bias", "mism")]
             + [f"auc|hdis|{t}" for t in ("tot", "bias", "mism")]
             + [f"half|{s}" for s in SPLIT_SIG] + [f"pos|{t}" for t in TR] + [f"mean|{c}" for c in X])

    def fn(idx):
        x = {k: v[idx] for k, v in X.items()}
        for c, (a, b) in COMBO.items():
            x[c] = A.rank_combo(x[a], x[b])
        lb = {t: _label(x[t], t) for t in TR}
        o = [A.spearman(x[s], x[t]) for s in SIG + REPS for t in TR] + [A.auc(x[s], lb[t]) for s in SIG + REPS for t in TR]
        o += [A.partial_spearman(x[s], x[t], x["s1"]) for s in S2 for t in TR]
        o += [A.partial_spearman(x[s], x[t], [x["s0"], x["s1"]]) for s in S2 for t in TR]
        o += [A.auc(x[c], lb[t]) - A.auc(x["s1"], lb[t]) for c in COMBO for t in TR]
        o += [A.spearman(x[c], x[t]) - A.spearman(x["s1"], x[t]) for c in COMBO for t in TR]
        o += [A.spearman(x[a], x[b]) for a, b in SIGPAIRS]
        o += [A.spearman(x["hdis"], x[t]) for t in ("tot", "bias", "mism")] + [A.auc(x["hdis"], lb[t]) for t in ("tot", "bias", "mism")]
        o += [np.nanmean([A.spearman(halves[(s, "A", t)][idx], halves[(s, "B", t)][idx]) for t in range(N_SPLIT)]) for s in SPLIT_SIG]
        o += [np.nanmean(lb[t]) for t in TR] + [np.nanmean(x[c]) for c in X]
        return np.array(o, float)
    return m98.Spec(names, fn)


def spec_vmean(T: pd.DataFrame, cols: list, vers: list, tag: str) -> m98.Spec:
    """逐版本项均值（项等权）。"""
    vi = T["version"].map({v: k for k, v in enumerate(vers)}).to_numpy()
    X = {c: T[c].to_numpy(float) for c in cols}
    names = [f"{tag}{c}|{v}" for c in cols for v in vers]

    def fn(idx):
        o = np.full((len(cols), len(vers)), np.nan)
        for b_ in range(len(vers)):
            r = idx[vi[idx] == b_]
            if len(r):
                o[:, b_] = [np.nanmean(X[c][r]) for c in cols]
        return o.ravel()
    return m98.Spec(names, fn)


def binned(C: pd.DataFrame, by: str, k: int = 5) -> list:
    """按信号五分位分箱：每箱 n、信号均值、各真值均值（点估计，作图用）。"""
    b = pd.qcut(C[by].rank(method="first"), k, labels=False)
    return [{"bin": int(g), "n": int(len(x)), "x": float(x[by].mean()), **{t: float(x[t].mean()) for t in TR}}
            for g, x in C.groupby(b)]


# ================================================================ 评审修正：去循环真值 + 零假设（F3.1 评审 B1 / B2 / I1 / I3）
BIAS_T = ["bias", "bias_c", "bias_cf"]


def xstat_names() -> list:
    names = []
    for t in BIAS_T:
        names += [f"x|{k}|{s}|{t}" for s in CORE_SIG for k in ("rho", "auc")]
        names += [f"x|aucabs|{s}|{t}" for s in ("s0", "s1", "s2b")]
        names += [f"x|pr2|s2a|{t}", f"x|pr2|s2b|{t}", f"x|dauc|c1b|{t}", f"x|rho|hdis|{t}"]
    return names + ["x|rho|mech|tot"]


def xstats(x: dict, nj: int) -> list:
    """以三种 bias 口径为真值的 ρ / AUC / 偏 ρ / ΔAUC（bias_cf 配 cross-fit 信号 s*_cf）+ tot 的机械基线 ρ。"""
    o = []
    for t in BIAS_T:
        sg = (lambda s_: x[f"{s_}_cf"]) if t == "bias_cf" else (lambda s_: x[s_])
        y = x[t]
        lb = A.top_fraction_label(y, TOP)
        la = np.where(np.isfinite(y), (y > BIAS_ABS).astype(float), np.nan)
        for s_ in CORE_SIG:
            o += [A.spearman(sg(s_), y), A.auc(sg(s_), lb)]
        o += [A.auc(sg(s_), la) for s_ in ("s0", "s1", "s2b")]
        o += [A.partial_spearman(sg(s_), y, [sg("s0"), sg("s1")]) for s_ in ("s2a", "s2b")]
        o += [A.auc(A.rank_combo(sg("s1"), sg("s2b")), lb) - A.auc(sg("s1"), lb), A.spearman(x["hdis"], y)]
    o.append(A.spearman(x["s0"] / 2 + (nj - 1) / (2 * nj) * x["s1"], x["tot"]))   # tot 的机械成分（评审 I2）
    return o


def spec_x(C: pd.DataFrame, nj: int) -> m98.Spec:
    cols = CORE_SIG + [f"{s}_cf" for s in CORE_SIG] + BIAS_T + ["hdis", "tot"]
    X = {c: C[c].to_numpy(float) for c in cols}
    return m98.Spec(xstat_names(), lambda idx: np.array(xstats({k: v[idx] for k, v in X.items()}, nj), float))


def null_block(Dh: pd.DataFrame, per: dict, mu: np.ndarray, nj: int, C_obs: pd.DataFrame) -> dict:
    """η ≡ 0 零假设模拟（`audit.null_sim_items`，NULL_NS 次）：xstats 的零分布（ξ̄ ≡ 0 与保留 ξ̄ 两套）+ bias 真值信度上界。"""
    js = list(range(nj))
    G = [full(per, i, js) for i in Dh["item_id"]]
    M = [full(per, i, js) for i in Dh["m0_item"]]
    P = np.array([[np.mean(d) for d in g] for g in G])
    R = np.array([[len(d) for d in g] for g in G])
    PM = np.array([[np.mean(d) for d in g] for g in M])
    RM = np.array([[len(d) for d in g] for g in M])
    m = Dh["m"].to_numpy(float)
    xi_sd = np.sqrt(np.var(P - mu, axis=1, ddof=1) / nj)
    rng = np.random.default_rng(NULL_SEED)
    names = xstat_names()
    sims = {"null0": [], "nullxi": []}
    crit = Dh["criterion"].to_numpy()
    bias_draw = {t: [] for t in BIAS_T}
    t0 = time.time()
    for k in range(NULL_NS):
        o = A.null_sim_items(P, R, PM, RM, m, mu, rng, xi_sd=xi_sd, n_aux=CF_AUX)
        for tag, suf in (("null0", ""), ("nullxi", "_xi")):
            df = pd.DataFrame({**{c: o[c] for c in CORE_SIG + [f"{s}_cf" for s in CORE_SIG]},
                               **{c: o[c + suf] for c in BIAS_T + ["hdis", "tot", "q"]}, "criterion": crit})
            Cs = df[df["q"] != .5].groupby("criterion").mean()
            sims[tag].append(xstats({c: Cs[c].to_numpy(float) for c in Cs.columns}, nj))
            if tag == "null0":
                for t in BIAS_T:
                    bias_draw[t].append(Cs[t].reindex(C_obs["criterion"]).to_numpy(float))
        if k % 50 == 49:
            print(f"    [零假设] {k + 1}/{NULL_NS}（{time.time() - t0:.0f}s）", flush=True)
    out = {tag: {nm: A.null_summary(np.array(v)[:, c]) for c, nm in enumerate(names)} for tag, v in sims.items()}
    out["draws0"] = {nm: np.array(sims["null0"])[:, c].tolist() for c, nm in enumerate(names)}
    out["rel_upper"] = {}
    for t in BIAS_T:
        nv = float(np.nanmean(np.nanvar(np.array(bias_draw[t]), axis=0)))
        ov = float(C_obs[t].var())
        out["rel_upper"][t] = {"noise_var_null": nv, "obs_var": ov, "rel": 1 - nv / ov}
    out["meta"] = {"ns": NULL_NS, "seed": NULL_SEED, "n_items": len(Dh), "cf_aux": CF_AUX}
    return out


def big_bias_cases(C: pd.DataFrame, D: pd.DataFrame) -> dict:
    """评审 B2 的直接点数：bias > BIAS_ABS 的判据里人有分歧 / 人全一致的条数，以及 judge 重复判定全票一致（s0 = s1 = 0）
    却 bias 高的判据（案例表：判据 id、人类票型 k/m、主网格满足票数 / 9、重复判定满足率；不含标注员信息）。"""
    out = {}
    for t in ("bias", "bias_cf"):
        big = C[C[t] > BIAS_ABS]
        zero = big[(big["s0"].abs() < 1e-12) & (big["s1"].abs() < 1e-12)]
        pos = C.loc[C[t] > 0, t].sum()
        out[t] = {"n_big": len(big), "q_mid": int(((big["q"] > 0) & (big["q"] < 1)).sum()), "q1": int((big["q"] == 1).sum()),
                  "q0": int((big["q"] == 0).sum()), "n_zero": len(zero),
                  "zero_share_of_pos": float(zero[t].sum() / pos) if pos > 0 else float("nan"),
                  "zero_criteria": zero["criterion"].tolist()}
    zc = sorted(set(out["bias"]["zero_criteria"]) | set(out["bias_cf"]["zero_criteria"]))
    rows = []
    for r in D[D["criterion"].isin(zc)].sort_values("item_id").itertuples():
        rows.append({"criterion": r.criterion, "item_id": r.item_id, "task": r.task, "human": f"{int(r.k_h)}/{int(r.m)}",
                     "grid_met": f"{int(r.y_sum)}/9", "rep_p": r.p_rep, "unanimous": r.rep_unanimous,
                     "s2a": r.s2a, "bias": r.bias, "bias_cf": getattr(r, "bias_cf", float("nan"))})
    out["cases"] = rows
    return out


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    models = grid.panel(m98.PANEL)
    nj = len(models)
    W, per, rinfo, H2, hinfo = load_all(models)
    W = W.copy()
    Ym = W[[f"y{j}" for j in range(nj)]].to_numpy(float)
    W["pdis"] = 2 * Ym.sum(1) * (nj - Ym.sum(1)) / (nj * (nj - 1))
    ri = [models.index(m) for m in REP]
    rng = np.random.default_rng(SEED)
    splits = []
    for _ in range(N_SPLIT):
        p = rng.permutation(nj)
        splits.append((sorted(p[:nj // 2].tolist()), sorted(p[nj // 2:].tolist())))
    D, drop = item_table(W, per, H2, nj, splits, ri)
    Dh = D[D["has_h"]].copy()
    # bias_c：版本层常数修正（â 取全部有人类项的均值），与秩无关（评审 B1 建议 ②）
    Dh["bias_c"] = Dh["braw"] - float((Dh["s0"] / (2 * nj)).mean())     # = mean_i Σ_j â_ij / J²
    C = criterion_table(Dh)
    Call = criterion_table(D)
    Rv, HJ = version_tables(W, per, H2, nj)
    print(f"[装载] M0 配对 {len(D)} 项（有人类 {len(Dh)} 项 / {len(C)} 判据 / {C['task'].nunique()} task）；"
          f"重复判定 {len(Rv)} 项；主网格 ∩ 人类 {len(HJ)} 项（{time.time() - t0:.0f}s）", flush=True)
    specs = {"crit": ("C", spec_crit(C)), "x": ("C", spec_x(C, nj)),
             "kw": ("W", spec_vmean(W, ["pdis"], HV, "kw_")),
             "kr": ("R", spec_vmean(Rv, ["s1", "theta"], RV, "kr_")),
             "kh": ("H", spec_vmean(HJ, ["tot", "bias", "hdis", "mism"], HV, "kh_"))}
    tabs = {"C": C, "W": W, "R": Rv, "H": HJ}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = {}
        for nm, (tb, sp) in specs.items():
            point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
        print(f"[点估计] {len(point)} 个；联合重抽 B={B}", flush=True)
        draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                          {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                          b=B, rng=np.random.default_rng(SEED))
    col = {name: draws[nm][:, c] for nm, (tb, sp) in specs.items() for c, name in enumerate(sp.names)}
    # 派生：拆半 → 全面板信度（Spearman–Brown，k = 2；两半为 4 / 5 个 judge，近似）
    for s in SPLIT_SIG:
        point[f"rel|{s}"] = A.spearman_brown(point[f"half|{s}"], 2)
        col[f"rel|{s}"] = np.array([A.spearman_brown(x, 2) if np.isfinite(x) else np.nan for x in col[f"half|{s}"]])
    # 派生：已知组（版本层）s1ˢ = pdis − θ̄_v；Mk − gold；排序分离 sep；跨 5 个 Mk 与人的 Δ 的 ρ
    for P_ in (point, col):
        for v in HV:
            P_[f"k_s1s|{v}"] = P_[f"kw_pdis|{v}"] - P_[f"kr_theta|{v}"]
            P_[f"k_s1r|{v}"] = P_[f"kr_s1|{v}"]
            P_[f"k_s0r|{v}"] = P_[f"kr_theta|{v}"]
            for c in ("tot", "bias", "hdis", "mism"):
                P_[f"k_{c}|{v}"] = P_[f"kh_{c}|{v}"]
        for x in KG:
            for k in MK:
                P_[f"d_{x}|{k}"] = P_[f"k_{x}|{k}"] - P_[f"k_{x}|gold"]
            hi = np.min([P_[f"d_{x}|{k}"] for k in HIGH], axis=0)
            lo = np.max([P_[f"d_{x}|{k}"] for k in LOW], axis=0)
            P_[f"sep|{x}"] = hi - lo
    for x in KG_SIG:
        for ref in ("hdis", "tot"):
            dx = np.array([col[f"d_{x}|{k}"] for k in MK]).T
            dr = np.array([col[f"d_{ref}|{k}"] for k in MK]).T
            col[f"vrho|{x}|{ref}"] = np.array([A.spearman(a, b) for a, b in zip(dx, dr)])
            point[f"vrho|{x}|{ref}"] = A.spearman([point[f"d_{x}|{k}"] for k in MK], [point[f"d_{ref}|{k}"] for k in MK])
    res = {}
    for name, c in col.items():
        lo, hi = S.percentile_ci(c)
        res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(c).sum())}
    for x in KG:
        res[f"sep|{x}"]["p_pos"] = float(np.nanmean(col[f"sep|{x}"] > 0))
    for nm in xstat_names():
        res[nm]["se"] = float(np.nanstd(col[nm]))
    # ---- 评审修正：零假设、真值信度、检验力、平票、案例
    print("[零假设] η ≡ 0 模拟", flush=True)
    mu = np.array(drop["mu_gold"])
    null = null_block(Dh, per, mu, nj, C)
    for nm in xstat_names():
        d0 = np.asarray(null["draws0"][nm], float)
        d0 = d0[np.isfinite(d0)]
        res[nm]["null_pct"] = float(np.mean(d0 <= res[nm]["est"])) if d0.size else float("nan")
    null.pop("draws0")
    power = {}
    for t in BIAS_T:
        for s_ in ("s2a", "s2b"):
            k = f"x|pr2|{s_}|{t}"
            power[k] = A.detectable_latent(res[k]["se"], res[f"rel|{'s2a' if s_ == 's2a' else 's2q'}"]["est"],
                                           null["rel_upper"][t]["rel"])
    ties = {t: A.mode_share(C[t]) for t in TRX}
    cases = big_bias_cases(C, Dh)
    # A3 规模：有人类标注的 gold 项 / 判据，及 4 个代表 judge 是否已有 gold 重复判定
    gh = HJ[HJ["version"] == "gold"]
    lack_g_rep = int(sum(full(per, i, ri) is None for i in gh["item_id"]))
    lack_g_all = int(sum(full(per, i, range(nj)) is None for i in gh["item_id"]))
    a3 = {"gold_items_h": len(gh), "gold_crit_h": int(gh["item_id"].map(ids.criterion_id_of).nunique()),
          "gold_task_h": int(gh["task"].nunique()), "gold_items_lack_rerun_rep": lack_g_rep, "gold_items_lack_rerun_all9": lack_g_all,
          "a1_crit": len(C), "a1_items": len(Dh)}
    n = {"models": models, "short": [m102.SHORT.get(m, m) for m in models], "drop": drop, "rinfo": rinfo,
         "hinfo": {k: hinfo[k] for k in ("tag", "n", "n_task", "by_version")},
         "C": len(C), "C_task": int(C["task"].nunique()), "C_items": len(Dh), "C_nitems": {str(k): int(v) for k, v in C["n_items"].value_counts().items()},
         "C_domain": {k: int(v) for k, v in C["domain"].value_counts().items()},
         "Call": len(Call), "Call_task": int(Call["task"].nunique()),
         "q_mid_items": float(((Dh["q"] > 0) & (Dh["q"] < 1)).mean()), "W": len(W), "W_by_version": {v: int((W["version"] == v).sum()) for v in HV},
         "Rv_by_version": {v: int((Rv["version"] == v).sum()) for v in RV}, "HJ_by_version": {v: int((HJ["version"] == v).sum()) for v in HV},
         "splits": splits, "a3": a3}
    # 无人类标注也可算的：全部配对判据上 s1 与 s2 的关系（点估计）
    sig_only = {"rho_s1_s2a_all": A.spearman(Call["s1"], Call["s2a"]), "rho_s1_s2b_all": A.spearman(Call["s1"], Call["s2b"]),
                "mean_s2a_all": float(Call["s2a"].mean()), "mean_s2b_all": float(Call["s2b"].mean())}
    pts = C[["criterion", "task", "s0", "s1", "s2a", "s2b", "tot", "bias", "bias_c", "bias_cf", "hdis", "mism", "n_items", "q"]].to_dict("records")
    out = {"meta": {"script": "experiments/analysis/103_rubric_audit.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": B, "seed": SEED, "cluster": "task", "panel": m98.PANEL,
                    "top": TOP, "n_split": N_SPLIT, "rep": REP, "arms": {a: sorted(v) for a, v in ARMS_A1.items()},
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": n, "stats": res, "sig_only": sig_only, "points": pts,
           "null": null, "power": power, "ties": ties, "cases": cases,
           "binned": {s: binned(C, s) for s in ("s0", "s1", "s2a", "s2b", "s2q")}}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")
# ================================================================ report
C1, C2, C3, C4, CG, CP = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9d9d9d", "#b07aa1"
SLAB = {"s0": "s0 重跑抖动（基线）", "s1": "s1 面板分歧-抖动", "s2a": "s2a 同义改写 Δflip", "s2b": "s2b 同义改写 面板均值移动（绝对值）",
        "s2q": "s2q 同义改写 移动平方扣噪声", "c1a": "秩和 s1+s2a", "c1b": "秩和 s1+s2b",
        "r_s1": "s1（4 个代表 judge）", "r_s2a": "s2a（4 个代表）", "r_s2b": "s2b（4 个代表）"}
TLAB = {"tot": "tot 单 judge 误差", "bias": "bias 面板共享偏", "hdis": "hdis 人与人分歧", "mism": "mism 9 票多数≠人多数"}
TCOL = {"tot": C1, "bias": C3, "hdis": C2, "mism": C4}
KLAB = {"s1s": "s1 单次判定（pdis 扣抖动）", "s1r": "s1 重复判定", "s0r": "s0 重复判定抖动",
        "hdis": "人与人分歧", "tot": "单 judge 误差", "bias": "面板共享偏", "mism": "多数票不一致"}
#: 调用量估算参数（A3 建议用；不在本脚本里发起任何调用）
A3_K, A3_R, A3_J = 3, 5, 4


def a3_plan(n: dict) -> dict:
    """A3（全量 M0 扩充）与 A3-pilot 的规模与调用量（点估计；只是计划，不发起调用）。"""
    a = n["a3"]
    full_ = {"criteria": a["gold_crit_h"], "items": a["gold_items_h"], "tasks": a["gold_task_h"],
             "gen": a["gold_crit_h"] * A3_K, "audit": a["gold_crit_h"] * A3_K,
             "judge_m0": a["gold_items_h"] * A3_K * A3_J * A3_R,
             "judge_gold_rerun": a["gold_items_lack_rerun_rep"] * A3_J * A3_R}
    full_["judge_total"] = full_["judge_m0"] + full_["judge_gold_rerun"]
    full_["judge_total_r3"] = round(full_["judge_total"] * 3 / A3_R)
    pilot = {"criteria": a["a1_crit"], "items": a["a1_items"], "gen": a["a1_crit"] * (A3_K - 1), "audit": a["a1_crit"] * (A3_K - 1),
             "judge_m0": a["a1_items"] * (A3_K - 1) * A3_J * A3_R}
    return {"full": full_, "pilot": pilot}


def figures(R: dict) -> dict:
    plt = m98._plt()
    St = R["stats"]
    out = {}
    # ---- 1 信号 × 真值：ρ 与 AUC
    sigs = ["s0", "s1", "s2a", "s2b", "s2q", "c1b"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.4))
    yy = np.arange(len(sigs))[::-1]
    for c, t in enumerate(TR):
        off = (c - 1.5) * .18
        m98.errbar(ax[0], yy + off, [St[f"rho|{s}|{t}"] for s in sigs], 1, TCOL[t], "o", TLAB[t], 4)
        m98.errbar(ax[1], yy + off, [St[f"auc|{s}|{t}"] for s in sigs], 1, TCOL[t], "o", None, 4)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[1].axvline(.5, color=CG, lw=.8)
    for a_ in ax:
        a_.set_yticks(yy, [SLAB[s] for s in sigs])
    ax[0].set_xlabel("判据层 Spearman ρ（95% 任务簇 CI）")
    ax[1].set_xlabel("AUC（正类 = 该真值最高 20%；mism 为多数票不一致 > 0）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(1.05, -.14), ncol=4)
    ax[0].set_title("(a) 信号与人类真值的秩相关", loc="left")
    ax[1].set_title("(b) 找出问题判据的能力", loc="left")
    fig.tight_layout()
    out["main"] = m98.fig_png(plt, fig)
    # ---- 2 分箱：信号五分位 × 真值均值
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.7))
    for a_, t in zip(ax, ("tot", "bias", "hdis")):
        for s, c, mk in (("s0", CG, "s"), ("s1", C1, "o"), ("s2a", C4, "^"), ("s2b", C3, "D"), ("s2q", CP, "v")):
            b = R["binned"][s]
            a_.plot([x["bin"] + 1 for x in b], [x[t] * 100 for x in b], "-" + mk, color=c, ms=5, lw=1.3, label=SLAB[s])
        a_.set_xticks(range(1, 6))
        a_.set_xlabel("按信号排序的五等分（1 = 最低）")
        a_.set_ylabel(f"{TLAB[t]} 均值（×100）")
        a_.set_title(TLAB[t], loc="left")
    ax[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    out["binned"] = m98.fig_png(plt, fig)
    # ---- 3 增量：s2 在 s1（与 s0）之外
    rows = [("pr|s2a", "偏 ρ(s2a, 真值 | s1)"), ("pr|s2b", "偏 ρ(s2b, 真值 | s1)"), ("pr2|s2a", "偏 ρ(s2a, 真值 | s0, s1)"),
            ("pr2|s2b", "偏 ρ(s2b, 真值 | s0, s1)"), ("dauc|c1a", "AUC(秩和 s1+s2a) - AUC(s1)"), ("dauc|c1b", "AUC(秩和 s1+s2b) - AUC(s1)")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    yy = np.arange(len(rows))[::-1]
    for c, t in enumerate(TR):
        m98.errbar(ax, yy + (c - 1.5) * .17, [St[f"{k}|{t}"] for k, _ in rows], 1, TCOL[t], "o", TLAB[t], 4)
    ax.axvline(0, color=CG, lw=.8)
    ax.set_yticks(yy, [r[1] for r in rows])
    ax.set_xlabel("增量（95% 任务簇 CI；0 = 没有增量）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.4, -.14), ncol=4)
    fig.tight_layout()
    out["incr"] = m98.fig_png(plt, fig)
    # ---- 4 已知组效度
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9))
    yk = np.arange(len(MK))[::-1]
    for c, (x, col_) in enumerate((("s1s", C1), ("s1r", "#1f3b63"), ("s0r", CG))):
        m98.errbar(ax[0], yk + (1 - c) * .2, [St[f"d_{x}|{k}"] for k in MK], 100, col_, "os^"[c], KLAB[x], 5)
    for c, (x, col_) in enumerate((("hdis", C2), ("tot", C4), ("bias", C3))):
        m98.errbar(ax[1], yk + (1 - c) * .2, [St[f"d_{x}|{k}"] for k in MK], 100, col_, "os^"[c], KLAB[x], 5)
    for a_ in ax:
        a_.axvline(0, color=CG, lw=.8)
        a_.set_yticks(yk, [m98.VLAB[k] + (" ▲" if k in HIGH else " ▽") for k in MK])
        a_.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3)
    ax[0].set_xlabel("零人工信号 Mk - gold（×100，版本层项均值）")
    ax[1].set_xlabel("人类侧 Mk - gold（×100）")
    ax[0].set_title("(a) judge 自己看得见的", loc="left")
    ax[1].set_title("(b) 人类测得的（▲ 预期高，▽ 预期低）", loc="left")
    fig.tight_layout()
    out["known"] = m98.fig_png(plt, fig)
    return out


REASON = ("F3.1 评审修正（Project/review_reports/2026-10-13_F3.1-评审_v1.html）：bias 去循环（常数修正 bias_c、cross-fit bias_cf，旧口径并列）；"
          "全部以 bias 为真值的 ρ / AUC / ΔAUC 与 η ≡ 0 零假设分布并列；撤回\u201c零人工信号看不见共享偏\u201d与\u201c共享偏集中在人一致、judge 一致站另一边\u201d；"
          "结论改为\u201c未检出 s2 的增量，与命题 2 相容\u201d并写明检验力；tot 移出已验证；已知组改为\u201c预设排序检验未通过\u201d。"
          "旧口径与新口径（bias_c、bias_cf）逐项并排见第 2b 节表")


def ties_txt(R: dict) -> str:
    t = R["ties"]
    return ("平票结构：判据层取值并列在众数上的比例 " + "、".join(f"{k} {v:.0%}" for k, v in t.items())
            + "——\u201c最高 20%\u201d的正类实际是\u201c严格高于众数\u201d，AUC 会被平票结构抬高。")


def section_2b(R: dict, f2, s2_, nl) -> str:
    """第 2b 节：三种 bias 口径 × 观测 / 零假设（ξ̄ ≡ 0、保留 ξ̄）+ 平票 + 真值信度 + 案例表。"""
    import html as _h
    St, N0, NX = R["stats"], R["null"]["null0"], R["null"]["nullxi"]
    nx = lambda k: f"{NX[k]['mean']:+.2f} [{NX[k]['q'][0]:+.2f}, {NX[k]['q'][1]:+.2f}]"
    L = R.get("legacy_stats", {})
    rows = []
    items = ([(f"x|rho|{s}|{{t}}", f"ρ({s}, ·)") for s in CORE_SIG]
             + [("x|rho|hdis|{t}", "ρ(hdis, ·)"), ("x|pr2|s2a|{t}", "偏 ρ(s2a, · | s0, s1)"), ("x|pr2|s2b|{t}", "偏 ρ(s2b, · | s0, s1)"),
                ("x|auc|s1|{t}", "AUC(s1, 最高 20%)"), ("x|auc|s2b|{t}", "AUC(s2b, 最高 20%)"),
                ("x|aucabs|s0|{t}", f"AUC(s0, bias > {BIAS_ABS})"), ("x|dauc|c1b|{t}", "ΔAUC(秩和 s1+s2b − s1)")])
    for k, lab_ in items:
        for t, tl in (("bias", "旧口径"), ("bias_c", "常数修正"), ("bias_cf", "cross-fit")):
            kk = k.format(t=t)
            r = St[kk]
            pct = r.get("null_pct", float("nan"))
            rows.append([lab_, tl, s2_(r), nl(kk), nx(kk), f"{pct:.0%}"])
    rel = R["null"]["rel_upper"]
    cs = R["cases"]
    opp = lambda c: (int(c["human"].split("/")[0]) / int(c["human"].split("/")[1]) > .5) != (c["rep_p"] > .5)
    case_rows = [[_h.escape(c["criterion"]), _h.escape(c["item_id"].split("__")[-1]), c["human"], c["grid_met"], f"{c['rep_p']:.0%}",
                  "<b>相反</b>" if opp(c) else "同向（人有分歧）",
                  "是" if c["unanimous"] else "否", f"{c['s2a'] * 100:+.1f}", f"{c['bias']:.3f}",
                  f"{c['bias_cf']:.3f}" if c["bias_cf"] == c["bias_cf"] else "—"] for c in cs["cases"]]
    cnt = [[t, cs[t]["n_big"], cs[t]["q_mid"], cs[t]["q1"], cs[t]["q0"], cs[t]["n_zero"], f"{cs[t]['zero_share_of_pos']:.0%}"] for t in ("bias", "bias_cf")]
    pw = R["power"]
    return (f"<h2>2b 共享偏真值去循环与零假设对照（评审修正）</h2>"
            f"<p class=\"meta\">三种 bias 口径：旧口径（â 与 s0 同批）；常数修正 bias_c（Σâ/J² 换成全部项均值，排序上等价于不扣）；"
            f"cross-fit bias_cf（每个 judge 的重复判定按位置拆两份：前 {CF_AUX} 次只估 â，其余只算信号 s*_cf，<code>audit.crossfit_split</code>；"
            f"重复判定不足 {CF_AUX + 2} 次的项不进此口径）。零假设：把重复判定的 p̂ 当真倾向，令人类倾向 q = p̄ − μ̄（η ≡ 0），"
            "重抽重复判定、主网格与人类标注后全部重算（<code>audit.null_sim_items</code>）；\"保留 ξ̄\"再从 q 中减去 N(0, Var_j(p_j − μ_j)/J)。"
            "\"观测在零分布的分位\"= 零假设模拟中 ≤ 观测值的比例。<b>读数基准是零假设列，不是 0 / 0.5。</b></p>"
            + m98.table(["统计量", "真值口径", "观测（95% 任务簇 CI）", "零假设 η ≡ 0、ξ̄ ≡ 0", "零假设 η ≡ 0、保留 ξ̄", "观测在零分布的分位（相对 ξ̄ ≡ 0）"], rows)
            + m98.ul([
                f"旧口径 ρ(s0, bias) 的零假设均值是 {N0['x|rho|s0|bias']['mean']:+.2f}，旧报告拿观测值 {St['x|rho|s0|bias']['est']:+.2f} 与 0 比较、读成“看不见”是错的；"
                f"换成不与 s0 耦合的口径后，s0 / s1 / s2b 与 bias_c 的 ρ 在 +0.2 以上、CI 不含 0，并高于 ξ̄ ≡ 0 的零假设，"
                "但大致落在保留 ξ̄ 的零假设区间内或其上沿：<b>与“η 不可见”相容，但这份数据既不能证明不可见，也不能排除弱相关。</b>",
                f"cross-fit 去掉了与 s0 的耦合，但 bias 仍含 −hdis/(2m)，而在零假设下 judge 拿不准的项人也拿不准（q = p̄ − μ̄），"
                f"所以 ρ(s0, bias_cf) 的零假设均值仍为 {N0['x|rho|s0|bias_cf']['mean']:+.2f}；观测 {s2_(St['x|rho|s0|bias_cf'])} 高于它、落在保留 ξ̄ 的零假设 {nx('x|rho|s0|bias_cf')} 之内或上沿。",
                f"窄结论不受口径影响：偏 ρ(s2b, bias | s0, s1) 旧 {s2_(St['x|pr2|s2b|bias'])} / 常数 {s2_(St['x|pr2|s2b|bias_c'])} / cross-fit {s2_(St['x|pr2|s2b|bias_cf'])}，"
                f"都落在零假设分布内（零假设 cross-fit {nl('x|pr2|s2b|bias_cf')}）。",
                f"AUC 与 ΔAUC 在零假设下就明显高于 0.5 / 0（平票结构 + rank_combo 用 s2b 拆 s1 的平票）。{ties_txt(R)}",
                "bias 真值的判据层信度上界（1 − 零假设抽样方差 / 观测方差）：" + "、".join(f"{t} {v['rel']:.2f}" for t, v in rel.items())
                + f"；检验力：偏 ρ 的最小可检出效应（80%、双侧 .05）观测尺度 s2a {pw['x|pr2|s2a|bias_cf']['mde_obs']:.2f} / s2b {pw['x|pr2|s2b|bias_cf']['mde_obs']:.2f}，"
                f"按信度折算到潜在尺度约 {pw['x|pr2|s2a|bias_cf']['mde_latent']:.2f} / {pw['x|pr2|s2b|bias_cf']['mde_latent']:.2f}（<code>audit.detectable_latent</code>）。"])
            + f"<h3>大 bias 判据的直接点数（bias > {BIAS_ABS}，判据层）</h3>"
            + m98.table(["口径", "判据数", "人有分歧（0 < q̂ < 1）", "人全判满足", "人全判不满足", "judge 完全一致（s0 = s1 = 0）", "后者占正 bias 总量"], cnt)
            + "<h3>案例：judge 9 个 × 全部重复判定完全一致，却明显偏离人</h3>"
            "<p class=\"meta\">人类票型 = 判满足人数 / 有效标注人数（不含标注员信息）；主网格 = 9 个 judge 单次判定中判满足的个数；"
            "重复判定满足率 = 9 judge × 约 5 次重复判定中判满足的比例。这些判据 s0 = s1 = 0，任何只看 judge 的信号在构造上都给它们打最低分——"
            "“人类对照不可省”最直接的证据。</p>"
            + m98.table(["判据", "回答", "人类票型", "主网格满足", "重复判定满足率", "与人多数方向", "重复判定全一致", "s2a（pp）", "bias 旧", "bias cross-fit"], case_rows))


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    if not in_json.exists():
        sys.exit(f"[错误] 缺 {in_json}，先跑 --stage compute")
    R = json.loads(in_json.read_text("utf-8"))
    St, n = R["stats"], R["n"]
    Fg = figures(R)
    ct, ul, table, figure = m98.ct, m98.ul, m98.table, m98.figure
    f2 = lambda r: f"{r['est']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
    s2_ = lambda r: f"{r['est']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]"
    now = time.strftime("%Y-%m-%d %H:%M")
    hs = n["hinfo"]
    rng = f"人类 {hs['tag']}（{hs['n']:,} 项）；M0 配对 {n['drop']['paired']} 项，其中有人类 {n['C_items']} 项 / {n['C']} 判据 / {n['C_task']} task"
    key = {"AUC s1 bias": round(St["auc|s1|bias"]["est"], 2), "偏ρ s2b|s0s1 bias": round(St["pr2|s2b|bias"]["est"], 2),
           "ρ s2q bias": round(St["rho|s2q|bias"]["est"], 2), "信度 s2a": round(St["rel|s2a"]["est"], 2),
           "ρ s0 bias_cf": round(St["x|rho|s0|bias_cf"]["est"], 2), "偏ρ s2b|s0s1 bias_cf": round(St["x|pr2|s2b|bias_cf"]["est"], 2)}
    import re
    mo = re.search(r'<script type="application/json" id="version-log">(.*?)</script>', out_html.read_text("utf-8"), re.S) \
        if out_html.exists() else None
    old = json.loads(mo.group(1)) if mo else []
    if old and not any(v["变化"].startswith("F3.1 评审修正") for v in old):   # 数据未变、只改口径：version_log 不会 +1，显式记一版
        vlog = old + [{"更新时间": now, "数据范围": rng, "key": key, "版本": f"v{int(old[-1]['版本'][1:]) + 1}", "变化": REASON}]
    else:
        vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = m98.gapfill_note(vlog, old, {"更新时间": now, "数据范围": rng, "key": key})
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    P3 = a3_plan(n)
    pf, pp = P3["full"], P3["pilot"]
    N0, NX = R["null"]["null0"], R["null"]["nullxi"]
    nl = lambda k: f"{N0[k]['mean']:+.2f} [{N0[k]['q'][0]:+.2f}, {N0[k]['q'][1]:+.2f}]"
    cs = R["cases"]
    pw = R["power"]["x|pr2|s2a|bias_cf"]
    nx = lambda k: f"{NX[k]['mean']:+.2f} [{NX[k]['q'][0]:+.2f}, {NX[k]['q'][1]:+.2f}]"
    lv = [v["mde_latent"] for v in R["power"].values()]
    lat_rng = f"{min(lv):.2f}–{max(lv):.2f}"
    rel_b = R["null"]["rel_upper"]["bias_cf"]["rel"]
    summ = [
        f"<b>结论（窄版本，换了三种真值口径、与 η ≡ 0 零假设对照后都成立）</b>：<b>未检出</b>同义改写敏感度 s2 在抖动 s0 与面板分歧 s1 之外对共享偏的增量预测力——"
        f"cross-fit 口径偏 ρ(s2b, bias | s0, s1) = {s2_(St['x|pr2|s2b|bias_cf'])}，零假设下 {nl('x|pr2|s2b|bias_cf')}；s2a {s2_(St['x|pr2|s2a|bias_cf'])}，零假设 {nl('x|pr2|s2a|bias_cf')}。"
        "这与线 D 命题 2（共享偏在只有 judge 的数据下不可识别）<b>相容</b>，但不是它的经验证明。",
        f"<b>检验力限制</b>：s2a 拆半信度 {St['rel|s2a']['est']:.2f}、bias 真值信度上界约 {rel_b:.2f}，偏 ρ 的 SE ≈ {St['x|pr2|s2a|bias_cf']['se']:.2f}；"
        f"80% 检验力下观测尺度最小可检出约 {pw['mde_obs']:.2f}，折算到潜在尺度约 {pw['mde_latent']:.2f}（各口径 {lat_rng}）——"
        "<b>潜在相关在这一量级以下（评审估计 ≲ 0.3）的增量，这个设计大概率检不出</b>。",
        f"旧版\u201c零人工信号对共享偏完全看不见（ρ ≈ 0）\u201d<b>撤回</b>：旧 bias 扣掉的 judge 噪声项与 s0 来自同一批重复判定、逐项恒等于 s0/(2J)，"
        f"η ≡ 0 下 ρ(s0, bias) 的期望是 {N0['x|rho|s0|bias']['mean']:+.2f} 而不是 0。改用与 s0 无关的修正后："
        f"常数修正 ρ(s0, bias_c) = {s2_(St['x|rho|s0|bias_c'])}（零假设 {nl('x|rho|s0|bias_c')}），"
        f"cross-fit ρ(s0, bias_cf) = {s2_(St['x|rho|s0|bias_cf'])}（零假设 {nl('x|rho|s0|bias_cf')}）。观测值高于 ξ̄ ≡ 0 的零假设，"
        f"但落在保留 ξ̄ 的零假设区间内（常数修正 {nx('x|rho|s0|bias_c')}）：judge 拿不准的判据面板均值也更容易离人远，"
        "这可由 judge 特异偏差残差 ξ̄ 解释，<b>与“η 不可见”相容，但既不能证明不可见，也不能排除弱相关</b>。",
        f"<b>构造性证据（替代旧的机制解释）</b>：bias > {BIAS_ABS} 的判据 {cs['bias_cf']['n_big']} 条（cross-fit 口径）中，人类票型有分歧的 {cs['bias_cf']['q_mid']} 条、人类全票一致的 "
        f"{cs['bias_cf']['q1'] + cs['bias_cf']['q0']} 条；另有 <b>{cs['bias_cf']['n_zero']} 条 judge 9 个 × 全部重复判定完全一致（s0 = s1 = 0）却 bias 高</b>的判据（第 2b 节案例表）——"
        "judge 自身稳定一致却一起偏离人，任何只看 judge 的信号在构造上都给它们打最低分。这比\u201c相关与 0 不可分辨\u201d更硬，也不依赖检验力。",
        f"干净的正面结果只有人类侧<b>人与人分歧</b>：ρ(s0, hdis) = {f2(St['rho|s0|hdis'])}、AUC {f2(St['auc|s0|hdis'])}；以及多数票不一致 mism（AUC {f2(St['auc|s0|mism'])}）。"
        f"单 judge 误差 tot 上的高 ρ（{f2(St['rho|s0|tot'])}）主要是定义重叠：tot 的机械成分 ŝ0/2 + (J−1)/(2J)·ŝ1 与 tot 的 ρ 已达 {f2(St['x|rho|mech|tot'])}，<b>不列为已验证</b>。",
        f"以 bias 为真值的 AUC / ΔAUC 不以 0.5 / 0 为基准：AUC(s1, bias 最高 20%) 观测 {f2(St['x|auc|s1|bias'])}、零假设 {nl('x|auc|s1|bias')}；"
        f"ΔAUC(s1+s2b) 观测 {s2_(St['x|dauc|c1b|bias'])}、零假设 {nl('x|dauc|c1b|bias')}。{ties_txt(R)}",
        f"已知组效度：<b>预设的排序检验未通过</b>（s1 单次判定口径的分离 {ct(St['sep|s1s'], d=1)} pp，重抽中 > 0 的比例 {St['sep|s1s']['p_pos']:.0%}；人类侧自身的分离也只有 {St['sep|hdis']['p_pos']:.0%} 为正）；"
        f"逐版本看，只有复合化 {ct(St['d_s1s|M1'], d=1)}、粗粒化 {ct(St['d_s1s|M5'], d=1)} pp 与人类分歧同向显著升高，其余版本无法区分。",
        "多重比较：本报告约 10 个信号 × 6 个真值 × (ρ, AUC) 加约 30 个增量与零假设对照，均未校正；结论只建立在预先声明的窄版本"
        "（s2 在 s0、s1 之外对 bias 的偏 ρ）与构造性案例上，其余为描述。",
    ]
    S_ = [f"""<h1>F3.1 零人工判据体检：未检出同义改写敏感度 s2 对共享偏的增量预测力（与命题 2 相容）</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　相关：<a href="{F112}">F1.1.2 四层模型</a>、<a href="{F22}">F2.2 judge 不稳定性</a>
　生成脚本 <code>experiments/analysis/103_rubric_audit.py</code>（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　活文档。线 A 第一步 A1（可行性）。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">理论（design.md 第 1 节，本报告检验）：judge 误差里重跑抖动与 judge 间分歧 judge 自己看得见，共享偏 η 看不见；
假设“判据对意思不变的改写敏感”是共享偏的可观测代理。CI：95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，判据表、主网格、重复判定、人类四张表联合重抽；
派生量（增量、Mk − gold、分离）在同一组重抽上运算。零假设：η ≡ 0 模拟 {R['null']['meta']['ns']} 次（<code>audit.null_sim_items</code>，做法同评审核对脚本），
表中"零假设"列为均值 [2.5%, 97.5%]。标注员从未看到 judge 输出，人类侧与 judge 侧的任何关联都不能解释为"人向 judge 靠拢"。</p>"""]
    d = n["drop"]
    S_.append("<h2>0 数据</h2>" + table(["来源", "规模", "用于"], [
        ["M0 重复判定（m0_t0 + stability_t0 的 M0；剔除 2 条认证失败判据）", f"{d['m0_items']} 项 × 9 judge；9 judge 都 R ≥ 2 且配对 gold 也有重复判定：{d['paired']} 项"
         f"（M0 侧不足 {d['m0_lack_rerun']}、gold 侧不足 {d['gold_lack_rerun']}）", "s0、s1、s2"],
        ["gold 重复判定（noisefloor_t0 + stability_t0）", "同上配对项的 gold 侧", "s0、s1、s2 的 gold 侧"],
        ["人类标注（" + hs["tag"] + "，m ≥ 2）", f"{hs['n']:,} 项；与上面配对的 gold 项 {n['C_items']} 项 → <b>{n['C']} 判据</b>（{n['C_task']} task；"
         f"1 个回答 {n['C_nitems'].get('1', 0)} 条、2 个回答 {n['C_nitems'].get('2', 0)} 条）", "tot、bias、hdis、mism"],
        ["主网格单次判定（9 judge）", f"{n['W']:,} 项", "真值的 judge 侧（与信号不同批调用）；已知组的 s1 单次判定口径"],
        ["已知组（版本层）", "重复判定 " + "、".join(f"{v} {n['Rv_by_version'][v]}" for v in RV) + "；主网格 ∩ 人类 " + "、".join(f"{v} {n['HJ_by_version'][v]}" for v in HV),
         "第 5 节"]]))
    S_.append(ul([
        "分析单元为 gold <code>criterion_id</code>（不用 family：M0 与 gold 同族，族层面会把被体检的判据与拿来对照的改写混成一个单元）。项级算完取项均值。",
        "无人类标注时也能算信号：全部 " + f"{n['Call']} 条配对判据上 ρ(s1, s2a) = {R['sig_only']['rho_s1_s2a_all']:.2f}、ρ(s1, s2b) = {R['sig_only']['rho_s1_s2b_all']:.2f}，与有人类子集相近。",
        "judge 侧的真值用主网格单次判定，信号用重复判定臂：两批是独立调用，避免“同一份噪声同时进信号和真值”造成的假相关。"]))
    S_.append("<h2>1 信号与真值（lib/audit.py）</h2>" + table(["量", "项级公式", "期望", "函数"], [
        ["s0 重跑抖动", "mean_j disc(V_j)", "2·mean_j p_j(1−p_j)", "self_jitter"],
        ["s1 面板分歧 − 抖动", "mean_{j&lt;k} cross(V_j,V_k) − mean_j disc(V_j)", "mean_{j&lt;k}(p_j − p_k)²", "panel_disagreement_net"],
        ["s2a 同义改写 Δflip", "mean_j [cross(V_j^g,V_j^M0) − ½(disc^g + disc^M0)]", "mean_j (p_j^M0 − p_j^g)²", "paraphrase_flip_net"],
        ["s2b 同义改写 |Δp̄|", "|mean_j (p̂_j^M0 − p̂_j^g)|", "含噪声，向上有偏", "paraphrase_shift"],
        ["s2q 同上无偏版", "Δp̄² − Var̂(Δp̄)", "(p̄^M0 − p̄^g)²", "paraphrase_shift"],
        ["tot 单 judge 误差", "mean_j (y_j − q̂)² − q̂(1−q̂)/(m−1)", "mean_j [a_j + (p_j − q)²]", "human_truth"],
        ["bias 面板共享偏（旧口径：â 与 s0 同批）", "(mean_j(y_j − μ̂_j) − q̂)² − q̂(1−q̂)/(m−1) − Σ_j â_j / J²", "(η + ξ̄)²", "human_truth"],
        ["bias_c 常数修正", "同上，Σ_j â_j / J² 换成其全部项均值（与秩无关）", "(η + ξ̄)² + 常数", "human_truth（â = 版本层常数）"],
        [f"bias_cf cross-fit", f"同上，â 只取每 judge 前 {CF_AUX} 次重复判定；对应信号 s*_cf 只用其余各次", "(η + ξ̄)²", "crossfit_split + human_truth"],
        ["hdis 人与人分歧", "2 q̂(1−q̂) m/(m−1)", "2q(1−q)", "human_truth"],
        ["mism 多数票不一致", "1[ȳ > ½] ≠ 1[q̂ > ½]", "—", "majority_mismatch"]]))
    S_.append(ul([
        "机械重叠（audit.human_truth docstring）：E[tot] = mean_j a_j + (J−1)/(2J)·E[s1] + E[bias(μ=0)]。tot 定义上含 s0 与 s1 的期望，"
        "所以 s0 / s1 与 tot 的相关不需要任何人类信息就会出现。<b>旧版称\u201cbias、hdis 是非循环的检验\u201d，有误</b>（评审 B1 / B2）："
        "① 旧 bias 的 â 与 s0 同批，逐项恒有 Σ_j â_j / J² = s0 / (2J)（单测 <code>test_a_hat_same_batch_identity_with_s0</code>），bias 机械含 −s0/18；"
        "② 人类噪声项 q̂(1−q̂)/(m−1) = hdis/(2m)，bias 恒含 −hdis/10，ρ(hdis, bias) 在零假设下天然为负；"
        "③ E[bias] = (η + ξ̄)²，ξ̄² 的期望约为 Var_j(p_j)/J，与 E[s1] 同源，bias 不是纯 η。所以以 bias 为真值的统计量一律与 η ≡ 0 零假设并列读（第 2b 节）。",
        "bias 是 F1.1.2 共享偏 σ²_η 的项级版（其判据均值 " + f"{St['mean|bias']['est'] * 100:.2f} ×10⁻²，与 F1.1.2 gold 的 σ²_η 同量级；注意含 ξ̄²，不是纯 σ²_η）。",
        "评估：Spearman ρ；AUC 以“最高 20%”为正类（tot / bias / hdis；实际正类占比 " + "、".join(f"{t} {St[f'pos|{t}']['est']:.0%}" for t in TR) + "），"
        "增量用偏 Spearman（秩残差法）与等权秩和组合的 ΔAUC（不拟合权重，避免在评估样本上过拟合）。"]))
    S_.append(f"<h2>2 零人工信号能预测什么</h2>{figure(Fg['main'], '每个信号与四种人类真值的判据层 Spearman ρ 与 AUC，95% 任务簇 CI。秩和 s1+s2b 为等权秩和。bias 为旧口径；参考线 0 / 0.5 不是零假设基准，去循环口径与零假设见第 2b 节。')}")
    S_.append(table(["信号"] + [f"ρ {t}" for t in TR] + [f"AUC {t}" for t in TR],
                    [[SLAB[s]] + [f2(St[f"rho|{s}|{t}"]) for t in TR] + [f2(St[f"auc|{s}|{t}"]) for t in TR] for s in SIG + REPS]))
    S_.append(ul([
        f"tot：s0、s1、s2b 都强（AUC ≈ {St['auc|s0|tot']['est']:.2f} / {St['auc|s1|tot']['est']:.2f} / {St['auc|s2b|tot']['est']:.2f}），但这基本是定义重叠："
        f"tot 的机械成分 ŝ0/2 + (J−1)/(2J)·ŝ1 与 tot 的 ρ = {f2(St['x|rho|mech|tot'])}（零假设 {nl('x|rho|mech|tot')}），与 ρ(s0, tot) 几乎相等，没有剩余信息需要人来验证。<b>不列为已验证结果。</b>",
        f"hdis（人与人分歧）：s0 ρ = {f2(St['rho|s0|hdis'])}、s1 {f2(St['rho|s1|hdis'])}：<b>judge 拿不准的判据，人也拿不准</b>——干净的正面结果（信号与 hdis 无共享计算项），但它测的是判据或题目的难度，不是共享偏。",
        f"bias 列为<b>旧口径</b>（â 与 s0 同批），只作对照；去循环口径与零假设对照见第 2b 节。旧版据 ρ(hdis, bias) = {s2_(St['rho|hdis|bias'])} 推出的"
        "\u201c共享偏集中在人一致、judge 也一致站到另一边的项上\u201d<b>已删除</b>：bias 恒含 −hdis/(2m)，零假设下该 ρ 均值为 "
        f"{nl('x|rho|hdis|bias')}，观测值反而高于零假设。",
        f"s2a（Δflip）是三个改写信号里最弱的；4 个代表 judge 上的信号与 9 judge 同向但更弱（ρ(s1, s1 四代表) = {f2(St['rho|s1|r_s1'])}）。"]))
    S_.append(f"{figure(Fg['binned'], '把判据按信号从低到高分成五等份，每份内真值的均值（点估计；bias 为旧口径）。')}")
    S_.append(ul(["tot、hdis 随 s0 / s1 / s2b 单调上升；旧口径 bias 的五等分曲线基本平——这一\u201c平\u201d部分是 −s0/(2J) 修正项造成的（第 2b 节），不作为\u201c看不见\u201d的证据。"]))
    S_.append(section_2b(R, f2, s2_, nl))
    S_.append(f"<h2>3 关键问题：s2 在 s1 之外有没有增量</h2>{figure(Fg['incr'], '偏 Spearman：s2 与真值在控制 s1（或 s0 与 s1）后的秩偏相关；ΔAUC：等权秩和组合相对 s1 单独的 AUC 增量。同一组重抽。')}")
    S_.append(table(["增量"] + [TLAB[t] for t in TR],
                    [[lab_] + [s2_(St[f"{k}|{t}"]) for t in TR] for k, lab_ in
                     (("pr|s2a", "偏 ρ(s2a | s1)"), ("pr|s2b", "偏 ρ(s2b | s1)"), ("pr2|s2a", "偏 ρ(s2a | s0, s1)"), ("pr2|s2b", "偏 ρ(s2b | s0, s1)"),
                      ("dauc|c1a", "ΔAUC 秩和 s1+s2a"), ("dauc|c1b", "ΔAUC 秩和 s1+s2b"), ("drho|c1a", "Δρ 秩和 s1+s2a"), ("drho|c1b", "Δρ 秩和 s1+s2b"))]))
    S_.append(ul([
        f"s2a 在 s1 之外对四个真值都没有增量（偏 ρ 均在 ±0.05 附近、CI 含 0）。",
        f"s2b 控制 s1 后对 hdis 的偏 ρ 为 {s2_(St['pr|s2b|hdis'])}（未校正多重比较，处于边缘）；秩和 s1+s2b 的 ΔAUC（bias {s2_(St['dauc|c1b|bias'])}）"
        f"<b>不读作增量</b>：零假设下它本来就在 {nl('x|dauc|c1b|bias')}。再控制 s0 后偏 ρ 消失（hdis {s2_(St['pr2|s2b|hdis'])}、bias {s2_(St['pr2|s2b|bias'])}）。"
        f"原因：|Δp̄| 的期望 ≈ √((p̄^M0 − p̄^g)² + 噪声)，噪声项随 judge 抖动增大，ρ(s0, s2b) = {f2(St['rho|s0|s2b'])}；它多出来的那点信息就是“抖动”。",
        f"扣掉噪声的 s2q 均值 {St['mean|s2q']['est'] * 100:.2f} ×10⁻²（显著 > 0：同义改写确实会挪动面板，与 F2.2 一致），但这个挪动的大小与人类侧的任何问题都不相关。",
        f"因此：在 {n['C']} 条判据、每条 1 个同义改写的设计下，<b>未检出</b> s2 在 s0、s1 之外对共享偏的增量；理论<b>未得到支持</b>（检验力有限，见第 2b、4 节），"
        "不写成\u201c不成立\u201d或\u201c测不出\u201d。"]))
    S_.append("<h2>4 信号本身稳不稳</h2>" + table(["信号", "拆半一致（4 vs 5 个 judge，20 种拆法平均 ρ）", "推到 9 个 judge（Spearman–Brown）"],
                                              [[SLAB[s], f2(St[f"half|{s}"]), f2(St[f"rel|{s}"])] for s in SPLIT_SIG]))
    S_.append(ul([
        f"s2a、s2q 的信度低（{St['rel|s2a']['est']:.2f}、{St['rel|s2q']['est']:.2f}）：每条判据只有 1 个 M0 改写、1–2 个回答，同义改写的真效应又小（s2a 均值 {St['mean|s2a']['est'] * 100:.1f} pp，"
        f"接近 F2.2 的 M0 Δflip）。信度上限压低了它能达到的任何相关；按经典衰减公式，信度 {St['rel|s2a']['est']:.2f} 时可观测相关最多约为真相关的 {np.sqrt(max(St['rel|s2a']['est'], 0)):.0%}。",
        "拆半只覆盖 judge 方向的噪声；改写方向（换一个 M0 写法）的方差在现有数据上无法估计（每条判据只有一个 M0），实际信度更低。这正是 A3 中 K = 3 个改写要补的。"]))
    S_.append(f"<h2>5 已知组效度：gold vs M1–M5</h2>{figure(Fg['known'], '版本层项均值的 Mk - gold，95% 任务簇 CI。(a) 零人工信号：s1 单次判定 = 主网格 9 票 pdis - 该版本重复判定的 θ̄；s1 重复判定 = 重复判定项上的 s1；s0 = 重复判定抖动。(b) 人类侧真值。▲ = 人类测得会升高（M1、M3、M5），▽ = 不变（M2、M4）。')}")
    S_.append(table(["量", "M1 ▲", "M2 ▽", "M3 ▲", "M4 ▽", "M5 ▲", "分离（▲最低 − ▽最高）", "分离 > 0 的重抽比例", "与人 hdis 的 Δ 排序 ρ"],
                    [[KLAB[x]] + [ct(St[f"d_{x}|{k}"], d=1) for k in MK] + [ct(St[f"sep|{x}"], d=1), f"{St[f'sep|{x}'].get('p_pos', float('nan')):.0%}",
                                                                          f2(St[f"vrho|{x}|hdis"]) if x in KG_SIG else "—"] for x in KG]))
    S_.append(ul([
        f"<b>预设的已知组排序检验未通过</b>：s1 单次判定口径的分离 {ct(St['sep|s1s'], d=1)} pp，重抽中 > 0 的比例 {St['sep|s1s']['p_pos']:.0%}"
        f"（重复判定口径 {St['sep|s1r']['p_pos']:.0%}、s0 {St['sep|s0r']['p_pos']:.0%}），人类侧自身排序的确定度也只有 {St['sep|hdis']['p_pos']:.0%}。"
        "逐版本看，仅复合化、粗粒化上零人工 s1 与人类分歧同向显著升高；负向化两边都不显著，<b>不读作\u201c一致\u201d</b>（未做等价检验）。"
        "重复判定口径与抖动 s0 只在复合化上显著（M3–M5 的重复判定项只有 60–75 个）。本节不进论文，至多作附录描述。",
        f"不一致：主观化上 judge 分歧点估计升高（{ct(St['d_s1s|M2'], d=1)} pp{m98.sig(St['d_s1s|M2'])}），人那边不变；去自包含人那边显著升高，judge 只在点估计上升高（{ct(St['d_s1s|M3'], d=1)}{m98.sig(St['d_s1s|M3'])}，重复判定项只有 {n['Rv_by_version']['M3']} 个）。",
        "单 judge 误差 tot 与共享偏 bias 的版本模式是 M1、M5 高，M2、M3、M4 不高，与人与人分歧（M1、M3、M5）也不完全一致：“人类测得的排序”本身依真值而异。",
        "五个版本上的排序相关只有 5 个点，CI 几乎覆盖 [−1, 1]，不能单独作为证据；读法以逐版本的 Mk − gold 为准。"]))
    hw = np.mean([(St[f"pr2|{s}|{t}"]["ci"][1] - St[f"pr2|{s}|{t}"]["ci"][0]) / 2 for s in S2 for t in TR])
    S_.append("<h2>6 A3 是否值得做与规模建议</h2>" + table(["方案", "判据 / 项 / task", "M0 生成 + 认证调用", "judge 调用（R = 5）", "说明"], [
        [f"A3 全量（原设计：每条 gold 判据 K = {A3_K} 个 M0，{A3_J} 个代表 judge）", f"{pf['criteria']:,} / {pf['items']:,} / {pf['tasks']}",
         f"{pf['gen']:,} + {pf['audit']:,}", f"M0 {pf['judge_m0']:,} + gold 补重跑 {pf['judge_gold_rerun']:,} = <b>{pf['judge_total']:,}</b>（R = 3 时约 {pf['judge_total_r3']:,}）",
         f"有人类标注的 gold 项中 {n['a3']['gold_items_lack_rerun_rep']:,} 项缺 gold 重复判定，s1 / s2a 需要两侧都 R ≥ 2"],
        [f"A3-pilot（建议先做）：本报告的 {pp['criteria']} 条判据再补 {A3_K - 1} 个 M0", f"{pp['criteria']} / {pp['items']} / {n['C_task']}",
         f"{pp['gen']:,} + {pp['audit']:,}", f"<b>{pp['judge_m0']:,}</b>（4 个代表 judge；gold 侧已有重复判定）",
         "检验 K = 3 后 s2 信度能否升到 ≥ 0.7、增量是否出现；不需要新的人类标注"]]))
    S_.append(ul([
        f"现状：s2 的增量点估计在 0 附近，偏 ρ(· | s0, s1) 的 CI 半宽约 {hw:.2f}；即使 s2 的真增量存在，按目前的信度（≤ {max(St['rel|s2a']['est'], St['rel|s2q']['est']):.2f}）也会被明显衰减。",
        f"A3 全量把判据数从 {n['C']} 扩到约 {pf['criteria']:,}（约 {pf['criteria'] / max(n['C'], 1):.1f} 倍），偏 ρ 的 CI 半宽大约缩到 {hw / np.sqrt(pf['criteria'] / max(n['C'], 1)):.2f}；"
        "K = 3 个改写取平均可把改写方向的噪声降到约 1/3。两者合起来足以检出 0.1 量级的增量。",
        "但第 3 节的机制性结果不支持乐观预期：扣掉噪声的面板移动 s2q 与 bias 的相关点估计≈0，s2 的可见预测力大部分已被 s0 解释（控制 s0、s1 后剩余的偏 ρ 都含 0）。"
        "另有一类大 bias 判据 judge 完全一致却与人相反（第 2b 节案例），这些项对等价改写不敏感是合理的（judge 一致地理解错，换种说法仍一致地理解错）；"
        "但大 bias 判据多数人类自身也有分歧，不是\u201c集中在\u201d这类项上。（2026-10-12 线 A 已停：A2–A4 不做，本节仅留档。）",
        "<b>建议</b>：A3 全量暂不启动；先做 A3-pilot（约 " + f"{pp['judge_m0']:,}" + " 次 judge 调用 + " + f"{pp['gen'] + pp['audit']:,}" + " 次生成 / 认证，≥ 30 分钟需走 tmux），"
        "预设判据：s2a / s2q 拆半信度 ≥ 0.7 且 ρ(s2q, bias | s0, s1) 的 CI 下界 > 0 → 才扩到全量；否则线 A 改为“零人工体检 = s0 / s1 找难判据”，s2 降为 judge 侧敏感性描述，不作为共享偏代理。",
        "同时建议 A2（s3 rubric lint 基线）照常做：它不依赖 M0，且可直接与 s0 / s1 比较。"]))
    S_.append("<h2>7 对论文的含义与局限</h2>" + ul([
        f"能写的（已验证）：只用 judge 重复判定的抖动 / 面板分歧，就能以 AUC ≈ {St['auc|s0|hdis']['est']:.2f} 找出人与人也会分歧的判据（hdis），并与多数票不一致（mism）同向。"
        "单 judge 误差 tot 上的高 AUC 主要是定义重叠，<b>不列为已验证</b>。",
        f"能写的（构造性证据）：存在 judge 9 个 × 全部重复判定完全一致、却明显偏离人的判据（人有分歧或多数方向相反而 judge 一边倒；第 2b 节案例表，cross-fit 口径 {R['cases']['bias_cf']['n_zero']} 条），"
        "这类判据任何只看 judge 的信号在构造上都看不见——\u201c人类对照不可省\u201d以此与线 D 命题 2（理论）为据。",
        f"能写的（否定结论，限定措辞）：\u201c在 {n['C']} 条判据、每条 1 个同义改写的设计下，未检出 s2 在 s0、s1 之外对共享偏的增量（偏 ρ ≈ {St['pr2|s2b|bias']['est']:+.2f}，与 η ≡ 0 零假设一致），"
        f"也未检出 s2 对共享偏超出零假设的关联；按信度折算，不能排除潜在相关 ≲ {R['power']['x|pr2|s2a|bias_cf']['mde_latent']:.1f}\u201d。与命题 2 相容，不作为其经验证明。",
        "不能写的：\u201c零人工信号对共享偏完全看不见 / 测不出\u201d\u201c共享偏集中在人一致、judge 一致站另一边的项上\u201d\u201c同义改写敏感度是共享偏的零人工代理\u201d。",
        f"局限：{n['C']} 条判据中人有分歧的项只占 {n['q_mid_items']:.0%}，bias 的信息主要来自少数项；M0 判据来自两次构造（m0_t0、stability_t0），覆盖的判据不是随机抽样；"
        "已知组效度的 M3–M5 重复判定项少（41–75 项）。"]))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/103_rubric_audit.py --stage compute</code>", "装载（复用 102 / 98 的 loader）+ 联合任务簇 bootstrap", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/103_rubric_audit.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/103b_rubric_audit_plain.py</code>", "人话版", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>lib/audit.py</code>", "self_jitter、panel_disagreement_net、panel_disagreement_single、paraphrase_flip_net、paraphrase_shift、human_truth、majority_mismatch、"
         "spearman、partial_spearman、auc、top_fraction_label、rank_combo、spearman_brown；评审修正新增 a_hat、crossfit_split、signals、null_sim_items、null_summary、mode_share、detectable_latent（另用 formulas.net_sensitivity / panel_shift / judge_bias / bernoulli_var_unbiased、stats.discordance / cross_discordance / joint_cluster_bootstrap）",
         "单测 <code>tests/test_audit.py</code>"],
        ["输入", "judge 判定、人类标注", "<code>results/judge/{m0_t0,stability_t0,noisefloor_t0}/&lt;model&gt;/results.jsonl</code>、主网格；人类同 98（每组最新合并件）"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.1 零人工判据体检</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")


def main() -> None:
    global B, NULL_NS
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--b", type=int, default=B, help="调试用；正式产出 B = 2000")
    ap.add_argument("--null-ns", type=int, default=NULL_NS, help="调试用；正式产出 300")
    ap.add_argument("--out-json", default=str(OUT))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    B, NULL_NS = a.b, a.null_ns
    if a.stage == "compute":
        stage_compute(Path(a.out_json))
    else:
        stage_report(Path(a.out_json), Path(a.out))


if __name__ == "__main__":
    main()
