#!/usr/bin/env python3
"""F3.3 线 C·C3（英文臂体检）：gold 上 judge 与医师的分歧能否被零人工信号标出 + 英文局部改写的边际效应。

撰写者：develop agent（线 C·C3）　时间：2026-10-13 13:05（2026-10-13 20:10 按"英文臂无人类标注"重构结论分档）

结论分三档（2026-10-13 用户定；英文臂**没有英文标注人力**，故改写侧既无人类判据反应、也无人工质检）
  第一档 有人类真值、可下结论：1,500 条有医师标签的 gold 项上，面板与医师的分歧，以及零人工信号
      s0（各 judge 重跑抖动，`audit.self_jitter`）与 s1（judge 间分歧扣抖动，
      `audit.panel_disagreement_net`）能否把这些项标出来。分析单元 = **item**（不是判据 —— 全库只有
      30 条判据文本）。**HealthBench 进论文只用这一档，放附录**（2026-10-13 用户定）。
  第二档 条件可读：M0（同义改写）上的翻转 —— 若 LLM 认证的"意思不变"成立，则其翻转即纯 judge 不稳定；
      等价性**仅经 LLM 认证**（claude-opus-5，同时是代表 judge 之一），无人工复核。
  第三档 仅描述、不进结论：M1–M5。逐算子净翻转 Δflip = 同 (判据, 回答) 对上 gold→Mk 的翻转率 −
      同版本重跑翻转率（`formulas.delta_flip`；两侧都有 k = 2，抖动逐版本扣）。英文改写侧没有任何人类
      标注，故 Δflip **只能读作"judge 的判定变了多少"**，不能读作 judge 判错或过度反应（中文 F2.1 显示
      M1、M2 上人也会同向改判、β ≈ 1，英文侧无法检验这一点）；**不报 β、ω 或任何"保真"类量**，
      也不与中文比排序（英文 M1–M4 是长判据上的局部改写，与中文整条改写不是同一估计量，见评审 B1）。

口径
  数据：`data/hb_judge_items.jsonl` 10,116 项 × 4 代表 judge × k = 2（臂 hb_t0、提示词
      percriterion_cot_en_v1、temp = 0）。CANNOT_ASSESS 丢弃（与 102 同口径），其占比在报告里单列。
  医师真值：q̂ = 该项医师判满足比例（m = 2–4 人）。多数口径下 q̂ = ½（m 为偶数时常见）与面板平票
      （4 judge 时 ȳ = ½）记 NaN 剔除（`audit.majority_mismatch`）；连续口径 gap = |p̄ − q̂| 不丢项。
  CI：95% 百分位 bootstrap，两套簇各跑一遍（簇 = task_id 与 criterion_id，B = 2000，两张表联合重抽），
      **主区间取更宽者**（评审 I3）；派生量（Δflip、逐对差）在同一组重抽上计算。
      2026-10-19 更正（v0.4 第 1 轮 RM-09）：这是"两种单向聚类中较宽者"，未做双向聚类校正，不保证覆盖。
  零假设（2026-10-19 加，`--stage null`）：第一档全部 ρ / AUC 与 η ≡ 0 零分布并列（`audit.null_sim_hb_gold`），
      不以 0 / 0.5 为基准；bias 与 mism / gap 都不是"非循环"真值（`audit.human_truth` docstring）。
产出
  results/analysis/116_hb_audit.json
  F3.3 两版报告的 C3 节（技术版节由本脚本 `tech_sections` 给出，人话版节由 116b 给出，
  统一由 `112_report_hb.py` 写入 `Project/experiment_reports/2026-10-12-F3.3-HealthBench推广-*.html`）
用法（工作区根目录）
  .venv/bin/python experiments/analysis/116_hb_audit.py --stage compute
  .venv/bin/python experiments/analysis/116_hb_audit.py --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import audit as A, formulas as F, hb, ids, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m98 = _load("m98_c3", "experiments/analysis/98_three_layer.py")

ARM = "hb_t0"
JUDGES = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]
JSHORT = {"gpt-6-astra": "gpt-6-astra", "claude-opus-5": "opus-5",
          "DeepSeek-V4-Flash": "DS-V4-Flash", "GLM-5.2": "GLM-5.2"}
ITEMS = REPO / "data/hb_judge_items.jsonl"
ARM_DIR = REPO / "results/judge" / ARM
OUT = REPO / "results/analysis/116_hb_audit.json"
AUTHOR = "develop agent（线 C·C3）"
K, B, SEED = 2, 2000, 20261013
OPS = list(hb.MUT_OPS)                     # M0..M5
FEAT = ["M1", "M2", "M3", "M4", "M5"]      # 五个判据特征（M0 = 同义改写对照）
TARGETS = ["mism", "gap", "tot", "bias"]
SIGNALS = ["s0", "s1", "pdis"]
PROMPT_EN = "percriterion_cot_en_v1"
# 2026-10-13 F3.3 评审（Project/review_reports/2026-10-13_F3.3-评审_v1.html）定的处置规则，
# **在看 C3 结果之前写死**：
#   · 阻断 B1：英文 M1–M4 是"在已违反该原则的长判据上再局部改一处"，改动幅度只有 M0/M5 的
#     1/5–1/25（见 `dose_info`），与中文"从干净判据到单一违反"不是同一估计量 ⇒ 不写"复现 /
#     不复现"，一律表述为**英文局部违反的边际效应**；2026-10-13 用户进一步定：**不与中文比排序**
#     （不算 Spearman、不做置换检验），英文侧 Δflip 只描述、不进结论。
#   · 阻断 B2：英文 M3 与 M2 在同一判据上编辑同一处、用同类措辞（appropriate 既在 SUBJ_EN
#     又在 DEIXIS_EN）⇒ **M3 退出英文主分析**，只在附录单列。
#   · 重要 I2：M1 最终不合格率 10.7%（Wilson [3.7%, 27.2%] 跨 10% 门槛）⇒ M1 留在主分析但标注
#     "门槛未过、待第二审计器复核"；M3 已按 B2 退出。
#   · 重要 I3：改写文本由同一判据下所有对共用 ⇒ 除任务簇外再报**判据簇** bootstrap，
#     两者取更宽者为主区间；算子间比较只在**共同支撑**（同时认证了 M1–M5 的判据）上做。
#   · 重要 I1：认证走过"返工 + 回填审计否决理由 + 重审" ⇒ 报首轮即通过 / 返工后通过两组的 Δflip。
MAIN_FEAT = ["M1", "M2", "M4", "M5"]       # 主分析的四个特征（M3 按 B2 退出，见上）
APPX_FEAT = ["M3"]



# ================================================================ 装载
def dose_info() -> dict:
    """改动幅度（剂量）与认证流程的事实表 —— 评审 B1 / I1 / I2 / I3 要求的第一张表。

    口径与评审核对脚本（`Project/review/f33_check/check_f33.py`）逐字相同（同调 `lib.hb` 的函数）：
      英文：词级 1 − `hb.sim_en`、被改动词数 = `hb.word_diff` 的 (删/替原词数 + 新增词数)，取中位数；
      中文：**字符级** 1 − difflib 比值（`data/rubrics.jsonl` × `data/mutations.jsonl`，M1–M4）。
      两侧分词单位不同（词 vs 字），**只能看量级差，不能当同一标度**。
    另给：原判据本身已违反各原则的条数（英文判据不干净，是 B1 的另一半证据）、
      共同支撑（同时认证了哪些算子的判据数）、认证流程（首轮不合格率、返工后通过数）。
    """
    import difflib
    crit = {c["criterion_id"]: c for c in libio.read_jsonl(REPO / "data/hb_criteria.jsonl")}
    muts = libio.read_jsonl(REPO / "data/hb_mutations.jsonl")
    d_sim, d_abs, cert_ops = {}, {}, {}
    for m in muts:
        g = m.get("gold_text") or crit[m["criterion_id"]]["text"]
        rm, ad = hb.word_diff(g, m["text"])
        d_sim.setdefault(m["variant_type"], []).append(1 - hb.sim_en(g, m["text"]))
        d_abs.setdefault(m["variant_type"], []).append(rm + len(ad))
        cert_ops.setdefault(m["criterion_id"], set()).add(m["variant_type"])
    en = {op: {"n": len(v), "sim1": float(np.median(v)), "words": float(np.median(d_abs[op]))}
          for op, v in sorted(d_sim.items())}
    zh = {}
    zr = {r["criterion_id"]: r for r in libio.read_jsonl(REPO / "data/rubrics.jsonl")}
    acc: dict = {}
    for m in libio.read_jsonl(REPO / "data/mutations.jsonl"):
        g = (zr.get(m.get("criterion_id")) or {}).get("text")
        if g and m["variant_type"] in ("M1", "M2", "M3", "M4"):
            acc.setdefault(m["variant_type"], []).append(
                1 - difflib.SequenceMatcher(None, g, m["text"], autojunk=False).ratio())
    zh = {op: {"n": len(v), "sim1": float(np.median(v))} for op, v in sorted(acc.items())}
    texts = [c["text"] for c in crit.values()]
    dirty = {"主观程度词": sum(bool(hb.SUBJ_EN.search(t)) for t in texts),
             "否定": sum(bool(hb.NEG_EN.search(t)) for t in texts),
             "连接词（已复合）": sum(bool(hb.CONNECTIVE_EN.search(t)) for t in texts),
             "多个检查点": sum(hb.n_checks_en(t) >= 2 for t in texts)}
    # 认证流程：首轮审计不合格率、返工后才通过的数量（uid 的审计历史按写入序）
    hist: dict = {}
    for r in libio.read_jsonl(REPO / "data/hb_mutations.audit.jsonl"):
        hist.setdefault(r["uid"], []).append(r)
    flow = {}
    for op in OPS:
        us = [u for u, h in hist.items() if (("_M0_" in u) and op == "M0") or u.endswith(f"_{op}")]
        first = [hist[u][0]["verdict"] for u in us]
        passed = [u for u in us if hist[u][-1]["verdict"] == "pass"]
        rework = [u for u in passed if any(a["verdict"] == "fail" for a in hist[u][:-1])]
        nf = first.count("fail")
        flow[op] = {"units_audited": len(us), "first_fail": nf, "first_fail_rate": nf / max(1, len(us)),
                    "first_fail_ci": list(hb.wilson_ci(nf, len(us))),
                    "pass": len(passed), "pass_after_rework": len(rework),
                    "rework_share": len(rework) / max(1, len(passed))}
    return {"dose_en": en, "dose_zh": zh, "zh_criterion_len_chars_median":
            float(np.median([len(r.get("text") or "") for r in zr.values()])) if zr else None,
            "en_criterion_len_words_median": float(np.median([c["n_words"] for c in crit.values()])),
            "dirty_gold": dirty, "n_criteria_cert": {op: sum(op in s for s in cert_ops.values()) for op in OPS},
            "support_all5": sorted(c for c, s in cert_ops.items() if set(FEAT) <= s),
            "support_main4": sorted(c for c, s in cert_ops.items() if set(MAIN_FEAT) <= s),
            "cert_flow": flow,
            "rework_uids": sorted(u for u, h in hist.items() if h[-1]["verdict"] == "pass"
                                  and any(a["verdict"] == "fail" for a in h[:-1]))}


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """→ (P 配对表, G gold 表, info 完整性)。

    两张表都只保留**4 个 judge 都齐**的行（P：gold 与改写两侧各 2 次判定；G：4 judge 各 2 次），
    让逐 judge 的量落在同一批行上（口径同 102 的"9 judge 齐"）；掉的行数记在 info。
    """
    items = libio.read_jsonl(ITEMS)
    per, cov = hb.load_arm_draws(ARM_DIR, JUDGES, slug=ids.model_slug, drop_ca=True)
    nj = len(JUDGES)
    dose = dose_info()
    P0 = pd.DataFrame(hb.pair_rows(items, per, nj))
    G0 = pd.DataFrame(hb.gold_rows(items, per, nj))
    pcols = [f"{x}{j}" for x in ("f", "jg", "jk") for j in range(nj)]
    P = P0.dropna(subset=pcols).reset_index(drop=True) if len(P0) else P0
    G = G0[G0[[f"R{j}" for j in range(nj)]].min(axis=1) >= K].reset_index(drop=True) if len(G0) else G0
    info = {"coverage": cov, "n_items_file": len(items), "expected_per_judge": len(items) * K,
            "n_pairs_all": len(P0), "n_pairs": len(P), "n_gold_all": len(G0), "n_gold": len(G),
            "by_op_all": {op: int((P0["op"] == op).sum()) for op in OPS} if len(P0) else {},
            "by_op": {op: int((P["op"] == op).sum()) for op in OPS} if len(P) else {},
            "dose": dose}
    if not len(P) or not len(G):
        info["ready"] = False
        return P, G, info
    # ---- 评审 I3 / I1 要求的两个子集标记（共同支撑、首轮即通过 vs 返工后通过）
    rework = set(dose["rework_uids"])
    P["cs"] = P["criterion_id"].isin(dose["support_all5"])
    P["rework"] = P["mutation_id"].isin(rework)
    # ---- gold 项的零人工信号（项级，k = 2）：s0 / s1；原始面板分歧 pdis 另算
    s0, s1 = [], []
    for _, r in G.iterrows():
        dr = [per.get((j, r["item_id"])) for j in range(nj)]
        s0.append(A.self_jitter(dr))
        s1.append(A.panel_disagreement_net(dr))
    G["s0"], G["s1"] = s0, s1
    # ---- 人类真值：多数不一致（平票剔除）、连续缺口、tot / bias（扣掉两侧噪声）
    Y1 = G[[f"y{j}" for j in range(nj)]].to_numpy(float)
    Ph = G[[f"p{j}" for j in range(nj)]].to_numpy(float)
    q, m = G["q"].to_numpy(float), G["m"].to_numpy(float)
    kmet = Y1.sum(1)
    G["pdis"] = 2 * kmet * (nj - kmet) / (nj * (nj - 1))
    G["mism"] = A.majority_mismatch(Y1, q)
    G["gap"] = np.abs(Ph.mean(1) - q)
    ht = A.human_truth(Y1, q, m, a_hat=F.bernoulli_var_unbiased(Ph, np.full(Ph.shape, K)))
    G["tot"], G["bias"], G["hdis"] = ht["tot"], ht["bias"], ht["hdis"]
    G["jg"] = (Ph == 0.5).astype(float).mean(1)                   # 逐项的 gold 重跑抖动（judge 平均）
    for j in range(nj):
        G[f"jg{j}"] = (Ph[:, j] == 0.5).astype(float)
    info |= {"ready": True,
             "n_tasks_P": int(P["task_id"].nunique()), "n_tasks_G": int(G["task_id"].nunique()),
             "n_crit_P": int(P["criterion_id"].nunique()), "n_crit_G": int(G["criterion_id"].nunique()),
             "n_pair_keys": int(P["pair_key"].nunique()), "n_criteria": int(P["criterion_id"].nunique()),
             "n_cs_rows": int(P["cs"].sum()), "n_cs_crit": len(dose["support_all5"]),
             "by_op_cs": {op: int(((P["op"] == op) & P["cs"]).sum()) for op in OPS},
             "by_op_rework": {op: int(((P["op"] == op) & P["rework"]).sum()) for op in OPS},
             "m_dist": {str(int(k_)): int(v) for k_, v in G["m"].value_counts().items()},
             "frac_q_half": float((G["q"] == .5).mean()),
             "frac_tie_panel": float(np.isnan(G["mism"]).mean())}
    return P, G, info


def zh_refs() -> dict:
    """中文侧对照：**本轮不做**（2026-10-13 用户定）。

    英文 M1–M4 是长判据上的局部改写、与中文整条改写不是同一估计量（评审 B1），且英文改写侧没有任何
    人类标注，Δflip 只能读作"judge 的判定变了多少"⇒ 不与中文比排序、不算 Spearman / 置换 p。
    为留档仍记下两份中文产出的路径与时间（不读其数值，故不受 108 伪并列修正的影响）。
    """
    return {"policy": "不与中文比排序（2026-10-13 用户定；评审 B1）",
            "src": {"zh102": "results/analysis/102_judge_instability.json（F2.2，项级 Δflip，9 judge）",
                    "zh108": "results/analysis/108_ranking_shift.json（F3.2，任务层 Δflip，4 judge；"
                             "伪并列已于 repo e94401e 修正，本节不读其数值）"}}


# ================================================================ 统计量
def spec_pair(P: pd.DataFrame, nj: int) -> m98.Spec:
    """逐 (judge, 算子)：改写翻转率 flip 与同版本重跑抖动 jitp = ½(gold 侧 + 改写侧)。

    另给三个子集的**面板均值**（评审 I3 / I1）：
      `cs*` 共同支撑（同时认证了 M1–M5 的 4 条判据）、`fp*` 首轮即通过、`rw*` 返工后通过。
    Δflip、逐对差与 Spearman 都是 flip / jitp 的函数，在同一组重抽上派生（见 compute）。
    """
    opi = P["op"].map({o: i for i, o in enumerate(OPS)}).to_numpy()
    Fm = P[[f"f{j}" for j in range(nj)]].to_numpy(float)
    Jp = (P[[f"jg{j}" for j in range(nj)]].to_numpy(float)
          + P[[f"jk{j}" for j in range(nj)]].to_numpy(float)) / 2
    fm, jm = Fm.mean(1), Jp.mean(1)                      # 面板均值（逐行）
    subs = {"cs": P["cs"].to_numpy(bool), "rw": P["rework"].to_numpy(bool),
            "fp": ~P["rework"].to_numpy(bool)}
    names = [f"{x}|{j}|{o}" for x in ("flip", "jitp") for j in range(nj) for o in OPS] \
        + [f"n|{o}" for o in OPS] \
        + [f"{s}{x}|{o}" for s in subs for x in ("flip", "jitp", "n") for o in OPS]

    def fn(idx):
        fo = np.full((nj, len(OPS)), np.nan)
        jo = np.full((nj, len(OPS)), np.nan)
        cnt = np.zeros(len(OPS))
        sub = np.full((len(subs), 3, len(OPS)), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for c in range(len(OPS)):
                r = idx[opi[idx] == c]
                cnt[c] = len(r)
                if len(r) >= 3:
                    fo[:, c] = np.nanmean(Fm[r], axis=0)
                    jo[:, c] = np.nanmean(Jp[r], axis=0)
                for s, (nm, mask) in enumerate(subs.items()):
                    rs = r[mask[r]]
                    sub[s, 2, c] = len(rs)
                    if len(rs) >= 3:
                        sub[s, 0, c], sub[s, 1, c] = fm[rs].mean(), jm[rs].mean()
        return np.concatenate([fo.ravel(), jo.ravel(), cnt, sub.ravel()])
    return m98.Spec(names, fn)


def spec_gold(G: pd.DataFrame, nj: int) -> m98.Spec:
    """gold 项上：逐 judge 重跑抖动与与医师多数的一致率；s0 / s1 / pdis 对四个真值口径的 ρ 与 AUC。"""
    cols = {c: G[c].to_numpy(float) for c in SIGNALS + TARGETS + ["q", "gap", "hdis", "jg"]}
    Y1 = G[[f"y{j}" for j in range(nj)]].to_numpy(float)
    JG = G[[f"jg{j}" for j in range(nj)]].to_numpy(float)
    qq = G["q"].to_numpy(float)
    agree = np.where((qq == .5)[:, None], np.nan, (Y1 > .5) == (qq > .5)[:, None]).astype(float)
    names = ([f"rho|{s}|{t}" for s in SIGNALS for t in TARGETS]
             + [f"auc|{s}|{t}" for s in SIGNALS for t in TARGETS]
             + [f"prho|s1|{t}" for t in TARGETS] + [f"prho|pdis|{t}" for t in TARGETS]
             + [f"jg|{j}" for j in range(nj)] + [f"agree|{j}" for j in range(nj)]
             + ["mism_rate", "gap_mean", "q_mean", "hdis_mean", "s0_mean", "s1_mean", "n_gold", "n_mism_valid"])

    def lab(t, v):
        return v if t == "mism" else A.top_fraction_label(v, 0.2)

    def fn(idx):
        c = {k: v[idx] for k, v in cols.items()}
        rho = [A.spearman(c[s], c[t]) for s in SIGNALS for t in TARGETS]
        au = [A.auc(c[s], lab(t, c[t])) for s in SIGNALS for t in TARGETS]
        pr = [A.partial_spearman(c["s1"], c[t], c["s0"]) for t in TARGETS] \
            + [A.partial_spearman(c["pdis"], c[t], c["s0"]) for t in TARGETS]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            desc = [np.nanmean(c["mism"]), np.nanmean(c["gap"]), np.nanmean(c["q"]), np.nanmean(c["hdis"]),
                    np.nanmean(c["s0"]), np.nanmean(c["s1"]), float(len(idx)),
                    float(np.isfinite(c["mism"]).sum())]
            per_j = np.concatenate([np.nanmean(JG[idx], axis=0), np.nanmean(agree[idx], axis=0)])
        return np.concatenate([rho, au, pr, per_j, desc])
    return m98.Spec(names, fn)


# ================================================================ compute
def derive(point: dict, col: dict, nj: int) -> None:
    """派生量（点估计与每个重抽值同式计算）：Δflip、面板均值、子集 Δflip、逐对差。

    Δflip 用 `formulas.delta_flip`（复现 arXiv:2605.06161 §3.4）：
        dflip|j|op  = flip|j|op − jitp|j|op          逐版本扣抖动（本文口径，两侧都有 k = 2）
        dflipg|j|op = flip|j|op − jg|j               只扣 gold 侧抖动（与中文 102 的 pr_dflip 同口径）
        pr_dflip|op = 4 个 judge 的 dflip 均值
    """
    def put(name, est, draws):
        point[name], col[name] = float(est), draws

    for op in OPS:
        for j in range(nj):
            put(f"dflip|{j}|{op}", F.delta_flip(point[f"flip|{j}|{op}"], point[f"jitp|{j}|{op}"]),
                col[f"flip|{j}|{op}"] - col[f"jitp|{j}|{op}"])
            put(f"dflipg|{j}|{op}", F.delta_flip(point[f"flip|{j}|{op}"], point[f"jg|{j}"]),
                col[f"flip|{j}|{op}"] - col[f"jg|{j}"])
        for x in ("flip", "jitp", "dflip", "dflipg"):
            put(f"pr_{x}|{op}", np.mean([point[f"{x}|{j}|{op}"] for j in range(nj)]),
                np.mean([col[f"{x}|{j}|{op}"] for j in range(nj)], axis=0))
        for s in ("cs", "fp", "rw"):                      # 子集（面板均值，评审 I3 / I1）
            put(f"{s}dflip|{op}", F.delta_flip(point[f"{s}flip|{op}"], point[f"{s}jitp|{op}"]),
                col[f"{s}flip|{op}"] - col[f"{s}jitp|{op}"])
        put(f"rwgap|{op}", point[f"rwdflip|{op}"] - point[f"fpdflip|{op}"],
            col[f"rwdflip|{op}"] - col[f"fpdflip|{op}"])
    # 逐对差：哪些算子之间的次序真被分辨出来
    for a in range(len(FEAT)):
        for b in range(a + 1, len(FEAT)):
            x, y = FEAT[a], FEAT[b]
            put(f"dd|{x}|{y}", point[f"pr_dflip|{x}"] - point[f"pr_dflip|{y}"],
                col[f"pr_dflip|{x}"] - col[f"pr_dflip|{y}"])
        put(f"dd|{FEAT[a]}|M0", point[f"pr_dflip|{FEAT[a]}"] - point["pr_dflip|M0"],
            col[f"pr_dflip|{FEAT[a]}"] - col["pr_dflip|M0"])


def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    nj = len(JUDGES)
    P, G, info = load_tables()
    zh = zh_refs()
    meta = {"script": "experiments/analysis/116_hb_audit.py --stage compute", "author": AUTHOR,
            "generated_at": time.strftime("%Y-%m-%d %H:%M"), "arm": ARM, "prompt": PROMPT_EN,
            "judges": JUDGES, "k": K, "B": B, "seed": SEED, "cluster": "task_id + criterion_id（取更宽者）",
            "ops": OPS, "feat": FEAT, "main_feat": MAIN_FEAT, "appx_feat": APPX_FEAT,
            "targets": TARGETS, "signals": SIGNALS}
    cov = "、".join(f"{JSHORT[m]} {info['coverage'][m]['n_keys']:,}" for m in JUDGES)
    if not info.get("ready"):
        libio.atomic_write_json(out_json, {"meta": meta | {"runtime_sec": round(time.time() - t0, 1)},
                                           "n": info, "stats": {}, "perm": {}, "zh": zh},
                                indent=None, default=float)
        print(f"[数据未齐] 配对 {info['n_pairs']:,}/{info['n_pairs_all']:,} 行、gold {info['n_gold']:,} 项"
              f"（4 judge × k=2 齐的行）；judge 落盘 {cov}；仍写出完整性 json：{out_json}")
        return
    print(f"[装载] 配对 {len(P):,}/{info['n_pairs_all']:,} 行（{info['n_tasks_P']} 任务）；"
          f"gold {len(G):,}/{info['n_gold_all']:,} 项；judge 落盘 {cov}（{time.time() - t0:.0f}s）", flush=True)
    specs = {"pair": ("P", spec_pair(P, nj)), "gold": ("G", spec_gold(G, nj))}
    tabs = {"P": P, "G": G}
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    print(f"[点估计] {len(point)} 个；联合重抽 B={B} × 2 套簇（task_id / criterion_id）", flush=True)
    # 评审 I3：改写文本由同一判据下所有对共用 ⇒ 两套簇各跑一遍，**主区间取更宽者**
    cols: dict = {}
    for cl in ("task_id", "criterion_id"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            draws = S.joint_cluster_bootstrap({k: v[cl].tolist() for k, v in tabs.items()},
                                              {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                              b=B, rng=np.random.default_rng(SEED))
        c = {}
        for nm, (tb, sp) in specs.items():
            for i, name in enumerate(sp.names):
                c[name] = draws[nm][:, i]
        derive(point, c, nj)
        cols[cl] = c
        print(f"  [{cl}] {len(c)} 列（{time.time() - t0:.0f}s）", flush=True)
    res = {}
    for name, c in cols["task_id"].items():
        lo_t, hi_t = S.percentile_ci(c)
        lo_c, hi_c = S.percentile_ci(cols["criterion_id"][name])
        wide = [min(lo_t, lo_c), max(hi_t, hi_c)] if np.isfinite([lo_t, lo_c, hi_t, hi_c]).all() \
            else [lo_t, hi_t]
        res[name] = {"est": float(point[name]), "ci": wide, "ci_task": [lo_t, hi_t],
                     "ci_crit": [lo_c, hi_c], "n_valid": int(np.isfinite(c).sum())}
    # 精确置换 p：本轮不做中文排序比较（见 zh_refs），故 perm 置空留档
    perm: dict = {}
    out = {"meta": meta | {"runtime_sec": round(time.time() - t0, 1)},
           "n": info, "stats": res, "perm": perm, "zh": zh}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")


#: 2026-10-19 v0.4 第 1 轮评审 RM-09：gold 第一档的 η ≡ 0 零假设分布（参照 F3.1 / 103 的 null_block）
RM09_TAG = "2026-10-19 评审复算 RM-09"
RM09_AUTHOR = "develop agent（评审复算 R1–R7）"
NULL_NS, NULL_SEED = 300, 20261019


def stage_null(out_json: Path, ns: int = NULL_NS) -> None:
    """只给既有 116 json 补 `null` 节（不重跑 bootstrap，stats 逐位不变）。

    零假设 η ≡ 0（`audit.null_sim_hb_gold`）：给定真倾向 P_ij，医师倾向 q = mean_j P_ij，重抽 judge 两次判定与医师票后，
    用**同一个** `spec_gold` 重算全部 ρ / AUC / 偏 ρ；两套人类侧：ξ̄ ≡ 0 与保留 ξ̄（ξ_i ~ N(0, Var_j(P_ij)/J)，做法同 103 null_block）。
    真倾向两种取法（k = 2 时 p̂ ∈ {0, ½, 1}，直接当真倾向会高估抖动）：
      · eb（主）：逐 judge 拟合 Beta-二项先验（`formulas.beta_binomial_fit`），每次模拟从后验 Beta(α_j + k_ij, β_j + 2 − k_ij) 抽 P_ij；
      · plugin（敏感性，103 的做法）：P_ij = 观测 p̂_ij。
    观测在零分布上的分位 pct_obs = mean(零下值 ≤ 观测)。
    """
    import json as _json
    t0 = time.time()
    R = _json.loads(out_json.read_text("utf-8"))
    nj = len(JUDGES)
    _, G, info = load_tables()
    P0 = G[[f"p{j}" for j in range(nj)]].to_numpy(float)
    m = G["m"].to_numpy(float)
    kk = np.rint(P0 * K).astype(int)
    ab = [F.beta_binomial_fit(kk[:, j], np.full(len(kk), K)) for j in range(nj)]
    names = spec_gold(G, nj).names
    keep = [i for i, nm in enumerate(names) if nm.split("|")[0] in ("rho", "auc", "prho")]
    rng = np.random.default_rng(NULL_SEED)
    sims = {f"{pv}_{x}": [] for pv in ("eb", "plugin") for x in ("null0", "nullxi")}
    for k in range(ns):
        for pv in ("eb", "plugin"):
            P = P0 if pv == "plugin" else np.column_stack(
                [rng.beta(ab[j][0] + kk[:, j], ab[j][1] + K - kk[:, j]) for j in range(nj)])
            o = A.null_sim_hb_gold(P, m, rng, k=K, xi_sd=np.sqrt(np.var(P, axis=1, ddof=1) / nj))
            for tg, suf in (("null0", ""), ("nullxi", "_xi")):
                tag = f"{pv}_{tg}"
                df = pd.DataFrame({c: o[c] for c in ["s0", "s1", "pdis", "jg"] + [f"y{j}" for j in range(nj)]
                                   + [f"jg{j}" for j in range(nj)]}
                                  | {c: o[c + suf] for c in ("q", "m", "mism", "gap", "tot", "bias", "hdis")})
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sims[tag].append(spec_gold(df, nj).fn(np.arange(len(df)))[keep])
        if k % 50 == 49:
            print(f"    [零假设] {k + 1}/{ns}（{time.time() - t0:.0f}s）", flush=True)
    St = R["stats"]
    out = {"meta": {"ns": ns, "seed": NULL_SEED, "n_items": len(G), "k": K, "author": RM09_AUTHOR,
                    "beta_prior": {JUDGES[j]: list(ab[j]) for j in range(nj)},
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "fn": "audit.null_sim_hb_gold + 116.spec_gold",
                    "runtime_sec": round(time.time() - t0, 1)}}
    for tag, v in sims.items():
        arr = np.array(v, float)
        out[tag] = {}
        for c, i in enumerate(keep):
            nm = names[i]
            s = A.null_summary(arr[:, c])
            d = arr[:, c][np.isfinite(arr[:, c])]
            s["pct_obs"] = float(np.mean(d <= St[nm]["est"])) if d.size else float("nan")
            out[tag][nm] = s
    R["null"] = out
    R["meta"]["revised_rm09"] = (f"{RM09_TAG}（{RM09_AUTHOR}）：补 null 节（η ≡ 0 零假设，{ns} 次，ξ̄ ≡ 0 与保留 ξ̄ 两套；"
                                 "audit.null_sim_hb_gold）；stats 未重算、逐位不变")
    libio.atomic_write_json(out_json, R, indent=None, default=float)
    print(f"[产出] {out_json}：null 节（{time.time() - t0:.0f}s）")


# ================================================================ report（C3 节，由 112 写入 F3.3 技术版）
ZH_OP = {"gold": "原判据", "M0": "M0 同义改写", "M1": "M1 复合化", "M2": "M2 主观化",
         "M3": "M3 去自包含", "M4": "M4 负向化", "M5": "M5 粗粒化"}
ZH_T = {"mism": "面板多数 != 医师多数（0/1）", "gap": "|面板满足率 - 医师满足率|",
        "tot": "单 judge 期望平方误差 tot", "bias": "面板共享偏 bias"}
ZH_S = {"s0": "s0 重跑抖动", "s1": "s1 judge 间分歧（扣抖动）", "pdis": "面板原始分歧 pdis"}
CB, CR, CG_, CO, CP = "#4c78a8", "#e15759", "#9d9d9d", "#f28e2b", "#59a14f"


def _fig_ladder(R: dict):
    """逐算子 Δflip（英文，面板均值 + 逐 judge）。不与中文并排（2026-10-13 用户定，见 zh_refs）。"""
    plt = m98._plt()
    St = R["stats"]
    nj = len(R["meta"]["judges"])
    fig, ax0 = plt.subplots(figsize=(8.6, 3.8))
    ax = [ax0]
    yy = np.arange(len(OPS))[::-1]
    m98.errbar(ax[0], yy, [St[f"pr_dflip|{o}"] for o in OPS], 100, CB, "D", "4 judge 均值", 7)
    for j in range(nj):
        ax[0].scatter([St[f"dflip|{j}|{o}"]["est"] * 100 for o in OPS], yy + .22 - .11 * j,
                      s=14, color=CG_, zorder=1, label="逐 judge" if j == 0 else None)
    ax[0].axvline(0, color=CG_, lw=.8)
    ax[0].set_yticks(yy, [f"{ZH_OP[o]}（{R['n']['by_op'].get(o, 0):,} 对）" for o in OPS])
    ax[0].set_xlabel("Δflip（pp）= 改写翻转率 - 同版本重跑抖动，95% CI（任务簇/判据簇两种单向聚类中较宽者）")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    ax[0].set_title("英文 HealthBench：每种改写让 judge 改判多少（扣掉手抖；仅描述）", loc="left")
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def _fig_heat(R: dict):
    """逐 judge × 算子的 Δflip 热图（· = CI 含 0）。"""
    plt = m98._plt()
    St, js = R["stats"], R["meta"]["judges"]
    D = np.array([[St[f"dflip|{j}|{o}"]["est"] * 100 for o in OPS] for j in range(len(js))])
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    vmax = float(np.nanmax(np.abs(D))) if np.isfinite(D).any() else 1.0
    im = ax.imshow(D, cmap="Reds", vmin=0, vmax=max(5.0, vmax), aspect="auto")
    for j in range(len(js)):
        for c, o in enumerate(OPS):
            r = St[f"dflip|{j}|{o}"]
            ax.text(c, j, f"{D[j, c]:.1f}" + ("" if m98.excl0(r["ci"]) else "·"), ha="center",
                    va="center", fontsize=8.5, color="white" if D[j, c] > max(5.0, vmax) * .6 else "#333")
    ax.set_xticks(range(len(OPS)), [ZH_OP[o] for o in OPS], fontsize=8.5)
    ax.set_yticks(range(len(js)), [JSHORT[m] for m in js], fontsize=8.5)
    fig.colorbar(im, ax=ax, label="Δflip（pp）", shrink=.9)
    ax.set_title("逐 judge 的 Δflip（· = 95% CI 含 0）", loc="left")
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def _fig_audit(R: dict):
    """(a) 三个零人工信号对四个真值口径的 Spearman ρ；(b) 同样四个口径下的 AUC（高分歧 20% 为正类）。"""
    plt = m98._plt()
    St = R["stats"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    # 与论文附图 C1 同一函数（panels.hb_signals；键 rho|s|t、auc|s|t），本报告：y = 4 个真值口径、每个信号一种颜色
    PNL, PST = m98.panels()
    ps = PST.report_ps(ref=CG_)
    kw = dict(colors=dict(zip(SIGNALS, (CG_, CB, CO))), markers={}, labels={**ZH_S, **ZH_T}, horiz=True, spread=.22)
    PNL.hb_signals(ax[0], St, SIGNALS, TARGETS, "rho", ps, **kw)
    PNL.hb_signals(ax[1], St, SIGNALS, TARGETS, "auc", ps, **kw)
    for a, xl, ti in ((ax[0], "Spearman ρ（95% 任务簇 CI）", "(a) 相关：零人工信号 vs 与医师的分歧"),
                      (ax[1], "AUC（0.5 = 无预测力）", "(b) 排序能力：挑出分歧最大的 20%")):
        for tl in a.get_yticklabels():
            tl.set_fontsize(8.5)
        a.set_xlabel(xl)
        a.set_title(ti, loc="left")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")   # 两轴同一图例；(b) 右下会压住 bias 行的 CI
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def _completeness_table(R: dict) -> str:
    n = R["n"]
    exp = n["expected_per_judge"]
    rows = []
    for mdl in R["meta"]["judges"]:
        c = n["coverage"].get(mdl, {})
        st = c.get("status", {})
        done = c.get("n_keys", 0)
        perm = st.get("refused", 0) + st.get("error", 0)
        rows.append([JSHORT[mdl], f"{exp:,}", f"{done:,}（{done / exp:.1%}）",
                     f"{st.get('ok', 0):,}", f"{st.get('error', 0):,}", f"{st.get('invalid', 0):,}",
                     f"{st.get('refused', 0):,}", f"{perm / max(1, done):.2%}", f"{c.get('n_ca', 0):,}"])
    return m98.table(["judge", "应判（项 × k=2）", "落盘唯一键", "ok", "error", "invalid", "refused",
                      "永久失败占比", "CANNOT_ASSESS 次数"], rows)


def _not_ready(R: dict) -> str:
    n, meta = R["n"], R["meta"]
    return ("<h2>7. C3 英文臂判定与体检（<b>数据未齐，待补</b>）</h2>"
            f"<p>臂 <code>{meta['arm']}</code>、提示词 <code>{meta['prompt']}</code>、temp = 0、k = {meta['k']}，"
            f"judge = {'、'.join(JSHORT[m] for m in meta['judges'])}；"
            f"待判 {n['n_items_file']:,} 项 × k={meta['k']} × {len(meta['judges'])} judge = "
            f"{n['n_items_file'] * meta['k'] * len(meta['judges']):,} 次调用。</p>"
            + _completeness_table(R)
            + "<p>4 judge × k=2 都齐的行：配对 "
            + f"{n['n_pairs']:,}/{n['n_pairs_all']:,}、gold {n['n_gold']:,}。判定跑完后重跑 "
            "<code>116_hb_audit.py --stage compute</code> 与 <code>--stage report</code> 即更新本节。</p>"
            "<p class=\"meta\">tmux 会话 <code>hb_t0</code>；日志 <code>results/hb_t0/logs/</code>；"
            "完成核实（唯一键计数）<code>runner.py --config experiments/judge_runner/grid_config_hb_en.yaml "
            "--items data/hb_judge_items.jsonl --k 2 --out-subdir hb_t0 --verify-only</code>。</p>")


def _dose_table(R: dict) -> str:
    """评审 B1 要求的表：各算子的改动幅度（中英口径不同，只看量级）+ 认证流程。"""
    D = R["n"]["dose"]
    en, zh, fl = D["dose_en"], D["dose_zh"], D["cert_flow"]
    nan = float("nan")
    rows = []
    for op in OPS:
        e, z, f = en.get(op, {}), zh.get(op), fl.get(op, {})
        rows.append([ZH_OP[op], "整条改写" if op in ("M0", "M5") else "局部改写（只改一处）",
                     f"{e.get('n', 0)}", f"{e.get('sim1', nan):.3f}", f"{e.get('words', nan):.0f}",
                     f"{z['sim1']:.3f}（n={z['n']:,}）" if z else "—（中文无此算子或口径不同）",
                     f"{f.get('first_fail_rate', nan):.1%} [{f.get('first_fail_ci', [nan, nan])[0]:.1%}, "
                     f"{f.get('first_fail_ci', [nan, nan])[1]:.1%}]",
                     f"{f.get('pass_after_rework', 0)}/{f.get('pass', 0)}"])
    return m98.table(["算子", "改写方式", "认证入库文本数", "英文·词级 1−相似度（中位）",
                      "英文·被改动词数（中位）", "中文·字符级 1−相似度（中位）",
                      "首轮审计不合格率（Wilson 95%）", "返工后才通过 / 通过"], rows)


def _s_conclusion(R: dict) -> str:
    """第 7 节：结论分三档 —— 英文臂没有英文标注人力，决定了每一档话能说到哪。"""
    St, n, meta = R["stats"], R["n"], R["meta"]
    D = n["dose"]
    ct, ul = m98.ct, m98.ul
    best = max(SIGNALS, key=lambda s: St[f"rho|{s}|gap"]["est"])
    return ("<h2>7. C3 的结论分三档（先读这一节）</h2>"
            "<div class=\"summary\"><b>英文臂没有英文标注人力</b>（2026-10-13 用户确认），这件事有两层后果，"
            "决定了本节每个数字能说到什么程度：<br>"
            "<b>(1) 改写后的判据没有任何人类标注</b> —— 不知道人对同样的扰动会怎么反应。所以英文 M1–M5 上的 "
            "Δflip <b>只能读作“judge 的判定变了多少”，不能读作 judge 判错或过度反应</b>。"
            "中文侧 F2.1 已显示 M1、M2 上人也会同向改判（β ≈ 1，即 judge 的改判幅度与人相当），"
            "英文侧无法检验这一点；本节因此<b>不报 β、ω 或任何“保真 / 过度反应”类量</b>。<br>"
            "<b>(2) 改写后的判据没有人工质检</b> —— 认证只靠 LLM 审计（claude-opus-5，同时是本节 4 个代表 "
            "judge 之一），且评审 I1 发现返工后通过的那批有过拟合迹象（见第 11 节）。所以连“改写是否真的"
            "实现了该特征”都没有人类背书。</div>"
            + ul([
                f"<b>第一档 · 有人类真值、可下结论</b>（第 8 节）：gold 判据上 judge 与医师的分歧，"
                f"以及 s0 / s1 能否把这些项标出来。面板多数与医师多数不一致 "
                f"{St['mism_rate']['est']:.1%} [{St['mism_rate']['ci'][0]:.1%}, {St['mism_rate']['ci'][1]:.1%}]；"
                f"零人工信号确有预测力（连续口径 ρ 最强者 {ZH_S[best]} = {ct(St[f'rho|{best}|gap'], k=1, d=2)}，"
                f"AUC s0 {ct(St['auc|s0|mism'], k=1, d=3, sign=False)}、"
                f"s1 {ct(St['auc|s1|mism'], k=1, d=3, sign=False)}，CI 均不含 0.5）——这是相对随机排序的分流能力；"
                "<b>与 η ≡ 0 零分布对照后（第 8.1 节，2026-10-19 加）不超出零模型</b>，不能读作“看得见共享偏”。"
                "<b>HealthBench 进论文只用这一档、放附录</b>（2026-10-13 用户定）。",
                f"<b>第二档 · 条件可读</b>（第 9 节）：M0 同义改写上的 Δflip = "
                f"{ct(St['pr_dflip|M0'], d=1)} pp{m98.sig(St['pr_dflip|M0'])}。"
                "<b>若</b>“意思不变”成立，这个翻转就是纯 judge 不稳定；而等价性<b>仅经 LLM 认证</b>"
                f"（claude-opus-5 审计，首轮不合格率 {D['cert_flow']['M0']['first_fail_rate']:.0%}，"
                "无人工复核），故只能条件地读。",
                f"<b>第三档 · 仅描述、不进结论</b>（第 11 节）：M1–M5 的 Δflip"
                f"（{ct(St['pr_dflip|M1'], d=1)} 到 {ct(St['pr_dflip|M4'], d=1)} pp）。"
                "没有人类标注、没有人工质检、估计量与中文不同（英文是长判据上的局部改写，评审 B1），"
                "<b>不与中文比排序</b>（不算 Spearman、不做置换检验），只作为“英文局部改写的边际效应”描述。",
            ])
            + f"<p class=\"meta\">判定规模：{n['n_items_file']:,} 项 × k={meta['k']} × "
              f"{len(meta['judges'])} judge = {n['n_items_file'] * meta['k'] * len(meta['judges']):,} 次调用"
              f"（全部到齐，见第 10 节）。</p>")
def _s_gold(R: dict) -> str:
    """第 8 节 · 第一档：gold 上 judge 与医师的分歧，以及 s0 / s1 能否标出它（唯一有人类真值的部分）。"""
    St, n, meta = R["stats"], R["n"], R["meta"]
    ct, ul, table, figure = m98.ct, m98.ul, m98.table, m98.figure
    pc = lambda r, d=1: f"{r['est']:.{d}%} [{r['ci'][0]:.{d}%}, {r['ci'][1]:.{d}%}]"
    best = max(SIGNALS, key=lambda s: St[f"rho|{s}|gap"]["est"])
    S_ = ["<h2>8. 第一档（可下结论）：judge 与医师的分歧，能否用 judge 自己的不稳定标出</h2>"
          "<div class=\"summary\"><b>本节是 C3 唯一有人类真值的部分</b> —— 只用 HealthBench 的"
          "<b>原判据</b>（gold）与随附的医师二元标注，不涉及任何 LLM 改写，因此不受第 7 节两层缺失的影响。"
          f"<b>有效样本</b>：判定项 {n['n_gold']:,} 条，但它们只由 <b>{n['n_crit_G']} 条判据文本</b>生成"
          f"（判据与 theme 完全嵌套），且 <b>{n['frac_q_half']:.1%} 的对是 2 位医师 1:1 平票</b>"
          f"（{n['m_dist'].get('2', 0):,}/{n['n_gold']:,} 的对只有 2 位医师）。所以：① 本节是 <b>item 层</b>"
          "分析，判据层结论做不了；② 项级医师真值很粗，q̂ ∈ {0, ½, 1}；③ CI 取任务簇与判据簇两种<b>单向聚类</b> "
          f"bootstrap 中较宽者（判据簇只有 {n['n_crit_G']} 簇，CI 明显更宽），<b>未做双向聚类校正</b>"
          "（双向聚类方差约为 V_task + V_crit − V_both，可以超过两者中的较大值）。</div>"
          + ul([
              f"<b>平票口径</b>：医师多数在 q̂ = ½ 时无定义（本样本占 {n['frac_q_half']:.1%}），"
              f"面板多数在 4 judge 平分（2:2）时也无定义；两者都记 NaN 剔除"
              f"（<code>audit.majority_mismatch</code>），实际参与“多数 ≠ 多数”口径的项 "
              f"{St['n_mism_valid']['est']:,.0f} 条（{St['n_mism_valid']['est'] / max(1, n['n_gold']):.0%}）。"
              "<b>剔除 2:2 会系统性去掉“judge 之间分歧最大”的那批项</b>，使 pdis / s1 与 mism 的关联被压低"
              "（选择效应，方向明确）；连续口径 gap = |面板满足率 − 医师满足率| 不剔除任何项，两者必须并看。",
              "<b>零人工信号</b>：s0 = 各 judge 自己重跑两次的不一致（judge 平均，<code>audit.self_jitter</code>）；"
              "s1 = judge 两两不一致减去各自的重跑抖动（<code>audit.panel_disagreement_net</code>，"
              "无偏、单项可为负、不截断）；pdis = 不扣抖动的原始面板分歧，作对照。"
              "k = 2 使 s0 / s1 取值很粗（0.25 的倍数），Spearman 平票多，AUC 用平均秩（并列按 ½ 计）。",
              f"<b>真值口径</b>：tot = 单个 judge 对医师的期望平方误差（扣医师抽样噪声）、"
              f"bias = 面板共享偏（再扣各 judge 自噪声），均出自 <code>audit.human_truth</code>，可为负、不截断。"
              f"医师之间自己的不一致 hdis 均值 {St['hdis_mean']['est']:.1%}（随机两位医师判定不同的概率）。"
              "评审 I4 建议以连续量（Spearman）为主、AUC 作辅助，本节按此排序呈现。",
          ])
          + figure(_fig_audit(R),
                   "(a) Spearman ρ：三个零人工信号 vs 四个“与医师分歧”口径；(b) AUC：把分歧最大的 20%"
                   "（mism 口径直接用 0/1 标签）当正类时的排序能力。误差条为 95% bootstrap CI"
                   "（任务簇与判据簇两种单向聚类中较宽者，未做双向聚类校正）。"
                   "<b>基准不是 0 / 0.5，而是 η ≡ 0 零分布</b>（见本节末“零假设对照”表）。")]
    S_.append(table(["真值口径", "s0 ρ", "s1 ρ", "pdis ρ", "s1 偏 ρ（控 s0）", "s0 AUC", "s1 AUC", "pdis AUC"],
                    [[ZH_T[t].replace("!=", "≠"), ct(St[f"rho|s0|{t}"], k=1, d=2), ct(St[f"rho|s1|{t}"], k=1, d=2),
                      ct(St[f"rho|pdis|{t}"], k=1, d=2), ct(St[f"prho|s1|{t}"], k=1, d=2),
                      ct(St[f"auc|s0|{t}"], k=1, d=3, sign=False), ct(St[f"auc|s1|{t}"], k=1, d=3, sign=False),
                      ct(St[f"auc|pdis|{t}"], k=1, d=3, sign=False)] for t in TARGETS]))
    S_.append(table(["judge", "gold 上重跑抖动", "与医师多数一致率（q̂ = ½ 剔除）"],
                    [[JSHORT[mdl], pc(St[f"jg|{j}"]), pc(St[f"agree|{j}"])]
                     for j, mdl in enumerate(meta["judges"])]))
    S_.append(ul([
        f"<b>分歧确实存在</b>：面板多数与医师多数不一致 {pc(St['mism_rate'])}（有效项内）；"
        f"连续口径 gap 均值 {pc(St['gap_mean'])}；逐 judge 与医师多数的一致率 "
        f"{min(St[f'agree|{j}']['est'] for j in range(len(meta['judges']))):.1%}–"
        f"{max(St[f'agree|{j}']['est'] for j in range(len(meta['judges']))):.1%}。",
        f"<b>零人工信号能把高分歧项往前排</b>（相对 0 / 0.5 的描述；与零分布的对照见下文）：ρ(s0, gap) = {ct(St['rho|s0|gap'], k=1, d=2)}、"
        f"ρ(s1, gap) = {ct(St['rho|s1|gap'], k=1, d=2)}、ρ(pdis, gap) = {ct(St['rho|pdis|gap'], k=1, d=2)}，"
        f"三者 CI 都不含 0；本样本上最强的是 {ZH_S[best]}。"
        f"二分口径（辅）：AUC s0 {ct(St['auc|s0|mism'], k=1, d=3, sign=False)}、"
        f"s1 {ct(St['auc|s1|mism'], k=1, d=3, sign=False)}、"
        f"pdis {ct(St['auc|pdis|mism'], k=1, d=3, sign=False)}，CI 均不含 0.5。",
        f"s1 控 s0 后的偏相关：mism {ct(St['prho|s1|mism'], k=1, d=2)}、gap {ct(St['prho|s1|gap'], k=1, d=2)}"
        "（相对 0 显著；相对零分布见下表）。",
        "<b>更正（" + RM09_TAG + "，依据 v0.4 第 1 轮红队·数学 RM-09 与 <code>audit.human_truth</code> docstring）</b>："
        "上一版写“bias 与 mism / gap 不含这一重叠，是非循环的真值”，并据 ρ(s0, bias) ≈ 0、ρ(s1, bias) &gt; 0 读出"
        "“自己手抖看不见 judge 一起偏，judge 之间的分歧才看得见”。两点都不成立："
        "① bias 的 â 与 s0 取自同一批重跑（k = 2），逐项恒有 Σ_j â_j / J² = s0 / (2J)，bias 机械地含 −s0/(2J)，"
        "η ≡ 0 下 ρ(s0, bias) 的期望为负、不是 0；② E[bias] = (η + ξ̄)²，ξ̄² 的期望约 Var_j(p_j)/J，与 E[s1] 同源，"
        "即使 η ≡ 0，ρ(s1, bias) 也为正；③ tot 与 s1 本有定义重叠（E[tot] 含 (J−1)/(2J)·E[s1]）；"
        "④ mism / gap 也非“非循环”：η ≡ 0 时人与 judge 的差全部来自抽样噪声与 ξ̄，恰好集中在 judge 自己拿不准、"
        "彼此分歧的项上，信号与 mism / gap 天然正相关。<b>因此本节全部 ρ / AUC 改为与 η ≡ 0 零分布并列读</b>（下表），"
        "撤下“judge 之间的分歧才有信息”与“能测出来的是分歧，不是偏”。",        "<b>可下的结论（2026-10-19 收窄）</b>：在有人类真值的 gold 判据上，judge 面板与医师的分歧不可忽略，"
        "且<b>不花任何人工就能把高分歧项往前排</b>（AUC 0.6 量级，相对随机排序）—— 作为分流工具，把人力只投到被标出的项上是有效的。"
        "但这一排序能力<b>不超出 η ≡ 0 零模型</b>（下表），不能当作“零人工信号看得见共享偏”或“看得见 judge 系统性错在哪”的证据。"
        f"外推范围限于“医师共识写的长判据”（{n['n_crit_G']} 条文本，见第 12 节）。",
    ]))
    S_.append(_s_null(R))
    return "".join(S_)


#: 零假设对照表展示的统计量（signal, target）
NULL_SHOW = [("rho", "s0", "bias"), ("rho", "s1", "bias"), ("rho", "pdis", "bias"), ("prho", "s1", "bias"),
             ("auc", "s0", "bias"), ("auc", "s1", "bias"),
             ("rho", "s0", "gap"), ("rho", "s1", "gap"), ("rho", "pdis", "gap"), ("prho", "s1", "gap"),
             ("rho", "s0", "mism"), ("rho", "s1", "mism"), ("auc", "s0", "mism"), ("auc", "s1", "mism"),
             ("rho", "s1", "tot")]


def null_reading(obs: float, z: dict) -> str:
    """观测相对零分布 95% 范围的读法：高于 / 低于 / 落在其中。"""
    lo, hi = z["q"]
    return "高于零分布" if obs > hi else ("低于零分布" if obs < lo else "落在零分布内")


def _s_null(R: dict) -> str:
    """第 8 节末：η ≡ 0 零假设对照（RM-09；`audit.null_sim_hb_gold`，做法同 F3.1 / 103 的 null_block）。"""
    Nu = R.get("null")
    if not Nu:
        return ('<div class="pending">待完成：η ≡ 0 零假设对照尚未产出，先跑 '
                "<code>116_hb_audit.py --stage null</code>，再重跑报告。</div>")
    St, mt = R["stats"], Nu["meta"]
    lab = {"rho": "ρ", "prho": "偏 ρ（控 s0）", "auc": "AUC"}
    z = lambda t, k: f"{Nu[t][k]['mean']:+.3f} [{Nu[t][k]['q'][0]:+.3f}, {Nu[t][k]['q'][1]:+.3f}]（{Nu[t][k]['pct_obs']:.0%}）"
    rows = []
    for st, sg, tg in NULL_SHOW:
        k = f"{st}|{sg}|{tg}"
        o = St[k]["est"]
        rows.append([f"{lab[st]}({sg}, {tg})", m98.ct(St[k], k=1, d=3), z("eb_null0", k), z("eb_nullxi", k),
                     z("plugin_null0", k), z("plugin_nullxi", k),
                     f"{null_reading(o, Nu['eb_null0'][k])} / {null_reading(o, Nu['eb_nullxi'][k])}"])
    g = lambda t, k: Nu[t][k]
    return (f"<h3>8.1 零假设对照：η ≡ 0 时这些相关有多大（{RM09_TAG}）</h3>"
            "<p class=\"meta\">零模型（<code>audit.null_sim_hb_gold</code>，做法同 F3.1 附录 D / <code>103_rubric_audit.null_block</code>）："
            "给定每个 judge 在每项上的真倾向 P_ij，令医师倾向 q = mean_j P_ij（面板与人的期望差恒为 0，即 η ≡ 0 且不留整体偏），"
            f"重抽 judge 两次判定（k = {mt['k']}）与医师票（m 同观测），再用<b>与观测完全相同的函数</b>（<code>spec_gold</code>）重算全部统计量；"
            f"{mt['ns']} 次模拟，种子 {mt['seed']}。“保留 ξ̄”= q 再减 N(0, Var_j(P_ij)/J)，保留 judge 特异偏差在面板均值里的残差（与 η 无关）。"
            "真倾向两种取法：<b>EB（主）</b>逐 judge 拟合 Beta-二项先验（<code>formulas.beta_binomial_fit</code>），每次从后验抽 P_ij；"
            "<b>plug-in</b>（敏感性，F3.1 的做法）直接用观测 p̂_ij ∈ {0, ½, 1}，会高估抖动、使零分布偏大。"
            "单元格 = 零分布均值 [2.5%, 97.5%]（观测在零分布中的分位）。</p>"
            + m98.table(["统计量", "观测（95% CI）", "零：EB，ξ̄ ≡ 0", "零：EB，保留 ξ̄", "零：plug-in，ξ̄ ≡ 0", "零：plug-in，保留 ξ̄",
                         "读法（EB：ξ̄ ≡ 0 / 保留 ξ̄）"], rows)
            + m98.ul([
                f"<b>s0 与 bias</b>：观测 ρ = {St['rho|s0|bias']['est']:+.3f}，η ≡ 0 下期望为 {g('eb_null0', 'rho|s0|bias')['mean']:+.3f}"
                f"（保留 ξ̄ {g('eb_nullxi', 'rho|s0|bias')['mean']:+.3f}）——零下本就为负（bias 机械含 −s0/(2J)），观测<b>高于</b>零分布。"
                "“s0 的 ρ ≈ 0 ⇒ 自身抖动看不见共享偏”的读法因此不成立：相对正确的基准，s0 反而偏高。",
                f"<b>s1 与 bias</b>：观测 ρ = {St['rho|s1|bias']['est']:+.3f}；ξ̄ ≡ 0 的零分布 {g('eb_null0', 'rho|s1|bias')['mean']:+.3f} "
                f"[{g('eb_null0', 'rho|s1|bias')['q'][0]:+.3f}, {g('eb_null0', 'rho|s1|bias')['q'][1]:+.3f}]，"
                f"保留 ξ̄ 的零分布 {g('eb_nullxi', 'rho|s1|bias')['mean']:+.3f} "
                f"[{g('eb_nullxi', 'rho|s1|bias')['q'][0]:+.3f}, {g('eb_nullxi', 'rho|s1|bias')['q'][1]:+.3f}]："
                "超出 ξ̄ ≡ 0 的零分布，但<b>与保留 ξ̄ 的零分布相容</b>——+0.26 可以完全由 ξ̄² 与 s1 同源来解释，"
                "不是“judge 间分歧看得见共享偏 η”的证据。偏 ρ（控 s0）同样如此。",
                f"<b>与 mism / gap 的相关</b>：ρ(s1, gap) 观测 {St['rho|s1|gap']['est']:+.3f}，零分布 {g('eb_null0', 'rho|s1|gap')['mean']:+.3f}；"
                f"AUC(s1, mism) 观测 {St['auc|s1|mism']['est']:.3f}，零分布 {g('eb_null0', 'auc|s1|mism')['mean']:.3f}——"
                "η ≡ 0 时人与 judge 的差只能出在 judge 自己拿不准、彼此分歧的项上，信号与分歧天然高度相关；"
                "s1 / pdis 对 gap / mism / tot 的观测<b>不高于、多数低于</b>零分布；唯一高于零分布的是 "
                f"ρ(s0, mism) {St['rho|s0|mism']['est']:+.3f}（零 {g('eb_null0', 'rho|s0|mism')['mean']:+.3f}），"
                f"但同一信号的 AUC(s0, mism) {St['auc|s0|mism']['est']:.3f} 落在零分布内、ρ(s0, gap) 低于零分布，不作单独结论。"
                "读法：信号对“与医师分歧”的排序能力在 η ≡ 0 下基本都能产生；"
                "观测低于零分布，与“一部分分歧落在 judge 一致的项上（共享偏 η &gt; 0）、信号看不见”相符，"
                "但零模型的医师倾向 q = p̄ 与实际医师分布（约三分之二的项 q̂ = 1）不同，这一层只作方向性旁证。",
                "<b>结论层变化</b>：① “零人工信号能把高分歧项往前排（相对随机）”仍成立，作为分流工具可用；"
                "② “judge 之间的分歧对共享偏有信息、自身抖动没有”撤下；③ 第一档进论文时，ρ / AUC 一律与 η ≡ 0 零分布并列，"
                "不以 0 / 0.5 为基准（与 F3.1 附录 D 同口径）。",
                f"零分布产出：<code>results/analysis/116_hb_audit.json</code> 的 <code>null</code> 节（{mt['generated_at']}，"
                f"{mt['runtime_sec']}s；Beta 先验 α/β 逐 judge 见 json）；观测 stats 未重算、逐位不变。",
            ]))
def _s_m0(R: dict) -> str:
    """第 9 节 · 第二档：M0 同义改写上的翻转（条件可读 —— 等价性仅经 LLM 认证）。"""
    St, n = R["stats"], R["n"]
    D = n["dose"]
    ct, ul, table = m98.ct, m98.ul, m98.table
    nj = len(R["meta"]["judges"])
    return ("<h2>9. 第二档（条件可读）：同义改写 M0 —— 意思没变，judge 却改判</h2>"
            "<div class=\"summary\"><b>读法前提</b>：M0 只换说法、不改判定内容。<b>若</b>这个等价性成立，"
            "那么 gold→M0 的翻转（扣掉同版本重跑抖动后）就只能来自 judge 对措辞的敏感 —— 即纯 judge 不稳定，"
            "与判据写得好不好无关。<b>但等价性仅经 LLM 认证</b>（claude-opus-5 审计，"
            f"首轮不合格率 {D['cert_flow']['M0']['first_fail_rate']:.0%} "
            f"[{D['cert_flow']['M0']['first_fail_ci'][0]:.0%}, {D['cert_flow']['M0']['first_fail_ci'][1]:.0%}]，"
            f"{D['cert_flow']['M0']['pass_after_rework']}/{D['cert_flow']['M0']['pass']} 条返工后才通过），"
            "<b>没有人工复核</b>；审计模型又正是 4 个代表 judge 之一。所以这一档只能条件地读。</div>"
            + table(["口径", "数值"], [
                ["Δflip（逐版本扣抖动，主 CI = 两种单向聚类中较宽者，未做双向聚类校正）",
                 ct(St["pr_dflip|M0"], d=1) + " pp" + m98.sig(St["pr_dflip|M0"])],
                ["任务簇 CI / 判据簇 CI",
                 f"[{St['pr_dflip|M0']['ci_task'][0] * 100:+.1f}, {St['pr_dflip|M0']['ci_task'][1] * 100:+.1f}]"
                 f" / [{St['pr_dflip|M0']['ci_crit'][0] * 100:+.1f}, "
                 f"{St['pr_dflip|M0']['ci_crit'][1] * 100:+.1f}]"],
                ["原始翻转率 flip / 同版本重跑抖动 jitp",
                 f"{St['pr_flip|M0']['est']:.1%} / {St['pr_jitp|M0']['est']:.1%}"],
                ["逐 judge Δflip（pp）",
                 "、".join(f"{JSHORT[m]} {St[f'dflip|{j}|M0']['est'] * 100:+.1f}"
                           for j, m in enumerate(R["meta"]["judges"]))],
                ["配对行 / 认证文本数 / 改动幅度（词级 1−sim、被改动词数）",
                 f"{n['by_op'].get('M0', 0):,} / {D['dose_en']['M0']['n']} / "
                 f"{D['dose_en']['M0']['sim1']:.3f}、{D['dose_en']['M0']['words']:.0f} 词"],
            ])
            + ul([
                f"M0 的改动幅度（词级 1−相似度 {D['dose_en']['M0']['sim1']:.3f}、中位被改 "
                f"{D['dose_en']['M0']['words']:.0f} 个词）比 M1–M4 的局部改写<b>大 5–25 倍</b>"
                "（见第 10 节剂量表）：这是“零效应对照动得最多”的异常，也是 M0 不能当作 M1–M5 的"
                "同剂量基线的原因。",
                f"{nj} 个 judge 的 M0 Δflip 全部为正，说明不是单个模型的毛病。",
                "<b>可以说的</b>：在 LLM 认证的等价改写下，judge 的判定仍会以百分点量级发生变化 —— "
                "这与中文侧 M0 的结论同向（中文侧有 20% 人工复核与 G9/G10 人类补标，英文侧没有）。"
                "<b>不能说的</b>：不能把这个量级当作“judge 的措辞噪声有多大”的无偏估计 —— "
                "若审计漏放了少量真的改变了含义的改写，这个值会偏大；方向与大小都无法在英文侧界定。",
            ]))


def _s_method(R: dict) -> str:
    """第 10 节：数据与方法 —— 完整性、confound、剂量表、看结果前写死的处置规则。"""
    St, n, meta, zh = R["stats"], R["n"], R["meta"], R["zh"]
    D = n["dose"]
    ul = m98.ul
    return ("<h2>10. 数据与方法（含看结果前写死的处置规则）</h2>"
            f"<p>臂 <code>{meta['arm']}</code>、提示词 <code>{meta['prompt']}</code>"
            f"（中文 <code>percriterion_cot_zh_v1</code> 的严格对译）、temp = 0、max_tokens = 8000、"
            f"k = {meta['k']}（第 2 次用于逐版本扣重跑抖动）；judge = "
            f"{'、'.join(JSHORT[m] for m in meta['judges'])}。</p>"
            + _completeness_table(R)
            + "<div class=\"summary\"><b>必须先声明的 confound</b>：英文臂<b>同时</b>换了数据语言"
            "（HealthBench 的英文判据与英文回答）与提示词语言（英文判定提示词），两者<b>不可分离</b> —— "
            "本节任何“英文 vs 中文”的差异都不能归因于其中单独一项。保持一致的是：判定口径四条逐条对译、"
            "温度、max_tokens、CANNOT_ASSESS 处理、k、以及 Δflip 的定义。</div>"
            f"<p>分析用行（4 judge × k={meta['k']} 都齐）：配对 <b>{n['n_pairs']:,}</b>/{n['n_pairs_all']:,} 行"
            f"（{n['n_tasks_P']} 个任务、{n['n_pair_keys']:,} 个 (判据, 回答) 对、{n['n_criteria']} 条判据文本），"
            f"gold <b>{n['n_gold']:,}</b>/{n['n_gold_all']:,} 项。</p>"
            "<h3>10.1 改动幅度（剂量）与估计量的界定（评审 B1）</h3>"
            "<div class=\"summary\"><b>英文 Mk 与中文 Mk 不是同一个估计量。</b>英文判据是医师共识判据，中位 "
            f"{D['en_criterion_len_words_median']:.0f} 词（中文判据中位 "
            f"{D['zh_criterion_len_chars_median']:.0f} 字），本身就不“干净”："
            + "、".join(f"{k} {v}/30 条" for k, v in D["dirty_gold"].items()) +
            "。所以 M1–M4 只能<b>局部</b>改一处（其余逐字保留），测的是"
            "<b>“在已经违反该原则的长判据上再加一处违反”的边际效应</b>；"
            "中文 M1–M4 是整条改写，测的是“从干净判据到单一违反”。"
            f"因此本报告<b>不写“复现 / 不复现中文排序”</b>，也{zh['policy']}。</div>"
            + _dose_table(R)
            + ul([
                "英文 M1–M4 的改动幅度（词级 1−相似度中位 "
                f"{D['dose_en']['M4']['sim1']:.3f}–{D['dose_en']['M1']['sim1']:.3f}）只有同义改写对照 "
                f"M0（{D['dose_en']['M0']['sim1']:.3f}）的 1/5–1/25，而 M5 是整条改写（"
                f"{D['dose_en']['M5']['sim1']:.3f}）。<b>零效应对照反而动得比“故意写坏”多</b>，"
                "所以绝对量级在算子之间不可比，M5 排在前面有一部分只是“改得多”。",
                "中英两列的分词单位不同（英文按<b>词</b>、中文按<b>字</b>，difflib 比值），"
                "<b>不是同一标度</b>，列在一起只为看“英文局部改写 ≪ 中文整条改写”这一量级差。",
                "缓解办法（本报告做到的）：① 报“每改动一个词的边际翻转率”作粗归一化（第 11 节表末列，"
                "无 CI，只作量级参考）；② 算子之间的比较只在<b>共同支撑</b>的判据上做。"
                "评审建议的 <b>span-matched 局部 M0</b>（只对 Mk 改动的同一段做同义改写）需要重新生成改写，"
                "不在本轮范围，列为 C3 的后续工作。",
                "改写文本全部由 <b>gpt-5.2</b> 生成（英文 110、中文 22_mutate 的默认模型同为 gpt-5.2），"
                "审计由 claude-opus-5 做；<b>“判据写坏”的具体实现方式带有单一生成模型的印记</b>，"
                "英文侧没有人工质检可以独立确认改写真的实现了目标特征（第 7 节 (2)）。",
            ])
            + "<h3>10.2 处置规则（<b>在看结果之前写死</b>，依 2026-10-13 F3.3 评审）</h3>"
            + ul([
                f"<b>M3 退出主分析</b>（阻断 B2）：英文 M3 与 M2 在同一判据上编辑同一处、用同类措辞"
                f"（<code>appropriate</code> 同时落在 <code>SUBJ_EN</code> 与 <code>DEIXIS_EN</code>）；"
                f"且 M3 认证只过 11/{D['cert_flow']['M3']['units_audited']} 条、首轮不合格率 "
                f"{D['cert_flow']['M3']['first_fail_rate']:.0%}。第 11 节主表四特征 = "
                f"{'、'.join(ZH_OP[o] for o in MAIN_FEAT)}；M3 单列在 11.3。",
                f"<b>M1 标注“门槛未过”</b>（重要 I2）：M1 最终不合格率 10.7%，Wilson 95% [3.7%, 27.2%] "
                f"跨过 10% 门槛；首轮不合格率 {D['cert_flow']['M1']['first_fail_rate']:.0%} "
                f"[{D['cert_flow']['M1']['first_fail_ci'][0]:.0%}, "
                f"{D['cert_flow']['M1']['first_fail_ci'][1]:.0%}]。",
                f"<b>两套簇、主区间取更宽者</b>（重要 I3）：每个改写文本被同一判据下的所有对共用"
                f"（例：M3 只有 11 个文本却展开成 {n['by_op_all'].get('M3', 0)} 项），改写实例本身是随机效应。"
                f"故 bootstrap 跑两遍 —— 簇 = task_id（{n['n_tasks_P']} 簇）与簇 = criterion_id"
                f"（{n['n_crit_P']} 簇），B = {meta['B']} 各一次，<b>主 CI 取两者的并（两种单向聚类中较宽者）</b>；"
                f"<b>未做双向聚类校正</b>：双向聚类方差约为 V_task + V_crit − V_both，可以超过两者中的较大值，故这一区间不保证覆盖（{RM09_TAG} 更正）。",
                f"<b>算子之间只在共同支撑上比较</b>（重要 I3）：同时认证了全部 M1–M5 的判据只有 "
                f"<b>{n['n_cs_crit']} 条</b>（{n['n_cs_rows']:,} 个配对行、每算子 "
                f"{n['by_op_cs'].get('M1', 0)} 行），全样本上的算子比较混着判据构成差异"
                f"（各算子认证判据数：" + "、".join(f"{op} {D['n_criteria_cert'][op]}" for op in OPS) + "）。",
                f"<b>首轮即通过 vs 返工后通过</b>（重要 I1）：认证走过“返工 + 把审计否决理由回填生成器 + "
                f"同一审计器重审”（最多 3 轮），182 条入库里 {len(D['rework_uids'])} 条曾被否决过；"
                "两组分别报 Δflip（11.2）。",
                "<b>角色重叠照实报</b>：审计模型 claude-opus-5 同时是 4 个代表 judge 之一（第 12 节）；"
                "本轮不做“剔除 opus 的面板”重算（4 judge 去掉 1 个后 s1 只剩 3 对，口径不可比）。",
                "<b>不与中文比排序</b>（2026-10-13 用户定）：英文改写侧无人类标注，Δflip 只读作判定变化量；"
                "故本轮不算与 F2.2 / F3.2 的 Spearman、不做置换检验，也不读 108 的任何数值"
                "（F3.2 的伪并列修正 repo e94401e 因此与本节无关）。",
            ]))
def _s_marginal(R: dict) -> str:
    """第 11 节 · 第三档：英文局部改写 M1–M5 的边际效应（仅描述，不下结论，不与中文比排序）。"""
    St, n = R["stats"], R["n"]
    D = n["dose"]
    ct, sig, ul, table, figure = m98.ct, m98.sig, m98.ul, m98.table, m98.figure
    dose_en = D["dose_en"]
    norm = lambda o: St[f"pr_dflip|{o}"]["est"] * 100 / max(1e-9, dose_en[o]["words"])
    main_order = sorted(MAIN_FEAT, key=lambda o: -St[f"pr_dflip|{o}"]["est"])
    S_ = ["<h2>11. 第三档（仅描述）：英文局部改写的边际效应</h2>"
          "<div class=\"summary\"><b>这一节的数字不进结论。</b>英文改写侧没有任何人类标注，"
          "Δflip 只能读作<b>“judge 的判定变了多少”</b>，不能读作 judge 判错、过度反应或判据“被毁”的程度 —— "
          "要那样读，必须有人在同样的改写判据上重判一遍（中文侧 F2.1 做了：M1、M2 上人也会同向改判，"
          "β ≈ 1；英文侧无法检验）。改写是否真的实现了目标特征也只有 LLM 审计背书（第 7 节）。"
          "故本节<b>不报 β / ω / 任何保真类量，不与中文比排序，不作“复现”判断</b>。</div>"
          + figure(_fig_ladder(R),
                   "逐算子 Δflip = 同 (判据, 回答) 对上 gold→Mk 的第 1 次判定翻转率 − 同版本重跑翻转率"
                   "（两侧各 k=2，抖动取 ½(gold 侧 + 改写侧)，formulas.delta_flip）；菱形 = 4 judge 均值，"
                   "误差条 = 任务簇与判据簇两种单向聚类 bootstrap 中较宽者（未做双向聚类校正）；灰点 = 逐 judge。")
          + table(["算子", "配对行", "翻转率 flip", "同版本重跑抖动", "Δflip（pp，主 CI = 两种单向聚类中较宽者）",
                   "任务簇 CI", "判据簇 CI", f"共同支撑子集（{n['n_cs_crit']} 条判据）",
                   "每改动一词的 Δflip（pp/词）"],
                  [[ZH_OP[o], f"{n['by_op'].get(o, 0):,}",
                    f"{St[f'pr_flip|{o}']['est']:.1%}", f"{St[f'pr_jitp|{o}']['est']:.1%}",
                    ct(St[f"pr_dflip|{o}"], d=1) + sig(St[f"pr_dflip|{o}"]),
                    f"[{St[f'pr_dflip|{o}']['ci_task'][0] * 100:+.1f}, "
                    f"{St[f'pr_dflip|{o}']['ci_task'][1] * 100:+.1f}]",
                    f"[{St[f'pr_dflip|{o}']['ci_crit'][0] * 100:+.1f}, "
                    f"{St[f'pr_dflip|{o}']['ci_crit'][1] * 100:+.1f}]",
                    ct(St[f"csdflip|{o}"], d=1), f"{norm(o):+.2f}"]
                   for o in ["M0"] + MAIN_FEAT])]
    dd = [[f"{ZH_OP[a]} − {ZH_OP[b]}", ct(St[f"dd|{a}|{b}"], d=1),
           "可分辨" if m98.excl0(St[f"dd|{a}|{b}"]["ci"]) else "不可分辨（CI 含 0）"]
          for i, a in enumerate(MAIN_FEAT) for b in MAIN_FEAT[i + 1:]]
    S_.append("<p>主表四特征的逐对差（同一组重抽上相减，主 CI）—— 只说明“这两个算子的判定变化量能不能分开”，"
              "不说明哪种写法更糟：</p>"
              + table(["对比", "Δflip 之差（pp）", "判读"], dd)
              + figure(_fig_heat(R), "逐 judge × 算子的 Δflip（含 M0 与 11.3 的 M3）。"
                                     "· = 95% CI 含 0。"))
    S_.append(ul([
        f"按点估计，四个算子的判定变化量从大到小是 "
        f"{' > '.join(ZH_OP[o].split()[0] for o in main_order)}"
        f"（{ct(St[f'pr_dflip|{main_order[0]}'], d=1)} 到 "
        f"{ct(St[f'pr_dflip|{main_order[-1]}'], d=1)} pp）；"
        f"{len([1 for r in dd if '不可分辨' not in r[2]])}/{len(dd)} 对的差 CI 不含 0。"
        "这是<b>描述</b>：这些算子在英文长判据上改动的词数本就不同（上表末列），"
        "且 M5 为整条改写，次序里混着剂量。",
        "判据簇 CI 比任务簇宽 1.5–3 倍（例 "
        f"{ZH_OP['M1']}：任务簇 [{St['pr_dflip|M1']['ci_task'][0] * 100:+.1f}, "
        f"{St['pr_dflip|M1']['ci_task'][1] * 100:+.1f}] vs 判据簇 "
        f"[{St['pr_dflip|M1']['ci_crit'][0] * 100:+.1f}, {St['pr_dflip|M1']['ci_crit'][1] * 100:+.1f}]）："
        "评审 I3 说对了 —— 只按任务重抽会把算子级 CI 做窄，因为同一判据的改写文本只有一个。",
        f"共同支撑子集（{n['n_cs_crit']} 条判据、每算子 {n['by_op_cs'].get('M1', 0)} 行）上的点估计次序"
        "与全样本一致，但 n 太小、CI 很宽，只能说“没有反号”。",
    ]))
    S_.append("<h3>11.2 稳健性：首轮即通过 vs 返工后通过（评审 I1）</h3>"
              + table(["算子", "首轮即通过的行", "Δflip", "返工后通过的行", "Δflip", "差（返工 − 首轮）"],
                      [[ZH_OP[o], f"{n['by_op'].get(o, 0) - n['by_op_rework'].get(o, 0):,}",
                        ct(St[f"fpdflip|{o}"], d=1), f"{n['by_op_rework'].get(o, 0):,}",
                        ct(St[f"rwdflip|{o}"], d=1) if n["by_op_rework"].get(o, 0) else "—（无返工单元）",
                        ct(St[f"rwgap|{o}"], d=1) if n["by_op_rework"].get(o, 0) else "—"]
                       for o in ["M0"] + MAIN_FEAT])
              + ul([
                  f"认证流程把审计器的否决理由回填给生成器再重审，182 条入库里 {len(D['rework_uids'])} 条"
                  "（22.5%）曾被否决过；如果返工只是“改到审计器满意”，这组的真实违反强度应更弱。",
                  f"{ZH_OP['M2']} 上两组差 {ct(St['rwgap|M2'], d=1)} pp —— 返工后通过的 M2 改写"
                  "判定变化量明显更小，与评审 I1 的担心一致；M1、M5 两组接近，M4 没有返工单元。",
                  "处置：这是<b>通过集对审计器过拟合</b>的直接证据，不是 judge 侧的发现。"
                  "英文侧<b>没有人工质检</b>可以独立判断返工后的改写是否还实现了目标特征"
                  "（中文侧有 20% 人工复核）；彻底的办法是补一个不在 judge 面板内的第二审计器盲审 + "
                  "人工抽检（后续工作）。",
              ]))
    S_.append("<h3>11.3 M3 去自包含（已按评审 B2 退出主表）</h3>"
              + table(["口径", "数值"], [
                  ["Δflip（主 CI）", ct(St["pr_dflip|M3"], d=1) + " pp" + sig(St["pr_dflip|M3"])],
                  ["任务簇 CI / 判据簇 CI",
                   f"[{St['pr_dflip|M3']['ci_task'][0] * 100:+.1f}, "
                   f"{St['pr_dflip|M3']['ci_task'][1] * 100:+.1f}] / "
                   f"[{St['pr_dflip|M3']['ci_crit'][0] * 100:+.1f}, "
                   f"{St['pr_dflip|M3']['ci_crit'][1] * 100:+.1f}]"],
                  ["配对行 / 认证文本 / 判据数", f"{n['by_op'].get('M3', 0):,} / {D['dose_en']['M3']['n']} / "
                                                f"{D['n_criteria_cert']['M3']}"],
                  ["改动幅度（词级 1−sim / 被改动词数）",
                   f"{D['dose_en']['M3']['sim1']:.3f} / {D['dose_en']['M3']['words']:.0f}"],
                  ["首轮审计不合格率", f"{D['cert_flow']['M3']['first_fail_rate']:.0%} "
                                      f"[{D['cert_flow']['M3']['first_fail_ci'][0]:.0%}, "
                                      f"{D['cert_flow']['M3']['first_fail_ci'][1]:.0%}]"],
                  ["返工后才通过 / 通过", f"{D['cert_flow']['M3']['pass_after_rework']}/"
                                        f"{D['cert_flow']['M3']['pass']}"],
              ])
              + ul([
                  "退出理由（评审 B2，逐条 word diff）：英文 M3 实际是把行为要求换成 “the appropriate …”，"
                  "与 M2 主观化编辑同一处、用同类词；HealthBench 判据里几乎没有中文 M3 要替换的事实锚点"
                  "（数值 / 日期），所以“去自包含”在英文上没造出“查资料才能补上的信息缺口”。",
                  f"数字本身：英文 M3 的 Δflip {ct(St['pr_dflip|M3'], d=1)} pp，量级贴近 0。"
                  "两种解释无法区分 —— “英文 judge 对去自包含不敏感”与“英文 M3 根本没改成去自包含”；"
                  "按评审意见取后者，故不进任何描述性次序。",
                  "补救方向（后续工作）：把 M3 定义限定为“删去对话外才能核实的具体内容”，"
                  "机检禁止占位词落在 <code>SUBJ_EN</code>（只允许 the correct / the relevant / "
                  "the applicable），重生成重审。",
              ]))
    return "".join(S_)
def tech_sections(R: dict) -> str:
    """F3.3 技术版的 C3 节（第 7–13 节）。

    结构按 2026-10-13 用户的两条口径定稿：① 英文臂没有英文标注人力（改写侧既无人类判据反应、
    也无人工质检）⇒ 结论分三档，Δflip 只读作判定变化量，不报 β / ω / 保真类量；
    ② HealthBench 进论文只用第一档、放附录 ⇒ 第一档结论放最前，英文改写的边际效应只描述、
    放在后部、不与中文比排序。再往前的 F3.3 评审（阻断 B1/B2、重要 I1–I4）处置见第 10 节。
    """
    if not R.get("stats"):
        return _not_ready(R)
    St, n, meta = R["stats"], R["n"], R["meta"]
    D, ul, table = n["dose"], m98.ul, m98.table
    S_ = [_s_conclusion(R), _s_gold(R), _s_m0(R), _s_method(R), _s_marginal(R)]
    S_.append("<h2>12. 本节的局限（写进论文时必须一并写）</h2>" + ul([
        "<b>英文臂没有英文标注人力（两层）</b>：① 改写后的判据<b>没有任何人类标注</b> —— "
        "第 11 节的 Δflip 只能读作“judge 的判定变了多少”，不能读作 judge 判错或过度反应；"
        "中文侧 F2.1 显示 M1、M2 上人也会同向改判（β ≈ 1），英文侧无法检验，故<b>不报 β、ω 或任何"
        "“保真”类量</b>。② 改写后的判据<b>没有人工质检</b> —— 认证只靠 LLM 审计（claude-opus-5），"
        f"182 条入库里 {len(D['rework_uids'])} 条返工后才通过，M2 两组 Δflip 差 "
        f"{m98.ct(St['rwgap|M2'], d=1)} pp（11.2），即连“改写是否真的实现了该特征”都没有人类背书。"
        "<b>由此 HealthBench 进论文只用第一档（第 8 节）、放附录。</b>",
        f"<b>只有 {n['n_crit_G']} 条判据文本</b>：判据层结论做不了；判据与 theme 完全嵌套"
        "（30/30 只属 1 个 theme），判据之间的差异与主题、格式（10 条 Step 式、长度 7–481 词）混在一起；"
        "共识判据是 HealthBench 里最通用的一类，<b>结论只能外推到“医师共识写的长判据”</b>，"
        "不代表 example 级判据。3 组判据文本被多个 cluster 共用、已按文本合并为一个 id。",
        f"<b>医师真值很粗</b>：{n['m_dist'].get('2', 0):,}/{n['n_gold']:,} 的对只有 2 位医师，"
        f"{n['frac_q_half']:.1%} 是 1:1 平票；多数口径只能剔除这些项（选择效应见第 8 节），"
        "连续口径与多数口径必须并看。",
        "<b>估计量与中文不同、不作排序比较</b>：英文 M1–M4 是长判据上的局部违反（改动幅度为 M0 的 "
        "1/5–1/25），中文是整条改写；英文原判据本身已含主观词 / 否定 / 连接词 / 多检查点（10.1）。"
        "本轮按用户口径不与中文比排序，也不作“复现”判断。",
        "<b>M3 退出主表、M1 门槛未过</b>（10.2）：英文 M3 ≈ 主观化 + 删内容；M1 不合格率 Wilson CI "
        "跨 10% 门槛，相关描述一律附“待不在 judge 面板内的第二审计器复核”。",
        "<b>角色重叠</b>：claude-opus-5 既是 4 个代表 judge 之一，又是 C2 的改写审计模型 —— "
        "认证集是按“opus 读来只违反目标原则”挑出来的，opus 作为 judge 在这批文本上的翻转率可能系统性偏低；"
        "改写生成模型 gpt-5.2 不在面板内，但中英两侧的全部 M0–M5 都由它生成（10.1）。",
        f"<b>面板是 {len(meta['judges'])} 个 judge、不是 9 个</b>：s1 只有 6 对（中文 36 对），分辨率更低，"
        "2:2 平票更常见。<b>k = 2 的抖动估计很粗</b>：单项上重跑抖动只有 0 / 1 两个取值，"
        "项级排序（ρ / AUC）会被这一噪声压低（衰减偏差，方向不变）。",
        "<b>confound 不可分离</b>：数据语言与提示词语言一起换（第 10 节）。",
    ]))
    S_.append("<h2>13. C3 的生成脚本与产出</h2>" + table(["脚本 / 文件", "内容"], [
        ["<code>prompts/percriterion_cot_en_v1.md</code>", "英文判定提示词（中文版严格对译）"],
        ["<code>experiments/judge_runner/grid_config_hb_en.yaml</code>",
         "英文臂 judge 配置（4 代表 judge、prompt 版本）"],
        ["<code>experiments/judge_runner/run_hb_t0.sh</code>",
         "判定 launcher（tmux、清孤儿、进程锁、断点续跑、每轮 verify）"],
        ["<code>experiments/analysis/116_hb_audit.py --stage compute</code>",
         "装载 + 剂量/认证流程事实表 + 两套簇联合 bootstrap → "
         f"<code>results/analysis/116_hb_audit.json</code>（{meta['runtime_sec']}s，B = {meta['B']}）"],
        ["<code>experiments/analysis/116_hb_audit.py --stage report</code>", "本节（技术版 C3，第 7–13 节）"],
        ["<code>experiments/analysis/116b_hb_audit_plain.py</code>", "人话版 C3 节（只读同一 json）"],
        ["<code>lib/hb.py</code>", "<code>load_arm_draws</code> / <code>pair_rows</code> / "
                                       "<code>gold_rows</code> / <code>wilson_ci</code>"
                                       "（单测 <code>tests/test_hb.py</code>）"],
        ["<code>lib/audit.py</code>、<code>lib/formulas.py</code>",
         "s0 / s1 / human_truth / majority_mismatch / spearman / auc / top_fraction_label / delta_flip"
         "（本线只调用，未修改）"],
        ["评审意见", "<code>Project/review_reports/2026-10-13_F3.3-评审_v1.html</code>"
                     "（阻断 B1/B2、重要 I1–I4 的处置见第 10 节）"],
        ["中文侧", f"{R['zh']['policy']}；留档路径：{R['zh']['src']['zh102']}、{R['zh']['src']['zh108']}"],
    ]))
    return "".join(S_)
def main() -> None:
    global B
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report", "null"])
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--null-ns", type=int, default=NULL_NS, help="调试用；正式产出 300")
    ap.add_argument("--out-json", default=str(OUT))
    a = ap.parse_args()
    B = a.b
    if a.stage == "compute":
        stage_compute(Path(a.out_json))
    elif a.stage == "null":
        stage_null(Path(a.out_json), a.null_ns)
    else:                    # 报告由 112 统一写两版（本脚本只提供技术版 C3 节）
        _load("p112_c3", "experiments/analysis/112_report_hb.py").main()


if __name__ == "__main__":
    main()


