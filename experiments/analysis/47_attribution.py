#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§4.4 归因分析：四象限 + 共识梯度 + 分布距离（TV）。

撰写者：develop agent　时间：2026-09-09 21:05

回答 RQ2：Judge 的误差里，多少来自 **criterion 本质歧义**（人类自己也不一致），
多少来自 **LLM 特有缺陷**（人类一致而 Judge 判错）。

三块分析
--------
(a) 四象限归因　人类一致性（5/5 一致 vs 4/5、3/5 分歧）× Judge 对/错 的 2×2；
    逐模型给出四格占比、条件错误率、错误归因份额、风险比 RR，均带 95% CI。
(b) 共识梯度　Judge–人类对齐率随人类共识强度（n_agree = 5/4/3）的曲线，逐模型 + 汇总，带 CI。
    消融：单标注员基线（= n_agree/5，构造上确定）、多数类平凡基线、balanced accuracy、
    仅 gold / 仅突变子集、11 模型面板多数票。
(c) 分布距离　Judge 判定分布 vs 人类 5 人标注分布的 total variation 距离。
    主口径用 noisefloor_t0 / _t1（同 item 5 次独立判定）与人工集的 56 条交集；
    对照口径用 11 模型 k=1 面板当作"5 人"的类比（776 条全量）。两者口径差异见输出说明。

统计口径
--------
* Judge 对/错一律对齐到人工 **5 人多数票**（final_label），非逐个标注员。
* CI 一律 cluster bootstrap，聚类单元 = task_id（776 条落在 234 个 task 上；
  同 task 共享 response，criterion 之间不独立。family_id 在这 776 条里一 item 一族，
  故 family 级聚类等价于 item 级，改用 task 级更保守）。B = 2000，seed 固定。
* 显著性判据：差值 CI 不含 0 / 比值 CI 不含 1。

输入
----
results/human/rubric_sensitivity_776_final.jsonl   人工终标（5 人逐个判定 + 多数票）
data/items.jsonl                                   item_id → task_id/family_id/variant_type
results/judge/<model>/results.jsonl                主网格 k=1，11 模型
results/judge/noisefloor_t{0,1}/<model>/results.jsonl   每 item 5 次判定，10 模型

输出（全部落 Project/develop/attribution/，png 落其 figs/ 子目录；不写  以避开 .gitignore）
----
attribution.json                   全部指标 + 汇总 + 消融
attribution_quadrants.csv          逐模型四象限
attribution_consensus_gradient.csv 逐模型 × 共识分档
attribution_tv.csv                 逐模型 × 臂 的 TV
figs/fig1_quadrant.png             四象限堆叠条
figs/fig2_consensus_gradient.png   共识梯度曲线（含平凡基线与单标注员基线）
figs/fig3_tv.png                   TV 距离（t0 vs t1、按共识分档）

数据源切换（2026-09-10 develop agent 加）
----
--human PATH  换人工终标文件（默认仍是 776 定版，行为不变）
--out   DIR   换输出目录（跑 876 时指向 attribution_876/，避免覆盖 776 基线）

迁移到 lib/（2026-09-10 develop agent）
----
原实现 → lib 函数（口径见 lib/DIVERGENCE.md，括号内为显式传参依据）：
  load() 里的 items.jsonl 装载      → io.load_items(add_strength=False)（第 7.3 组，本脚本不用 strength 列）
  load() 里的 judge 读取            → io.load_judge_verdicts(keep=human, label="zh",
                                       dedup="key", on_error="skip", drop_ca=True)（第 3 组：
                                       本脚本容忍坏行、映射为中文、并丢弃非 MET/UNMET）
  load_noisefloor()                 → io.draws_by_item(keep=human, label="zh",
                                       on_error="skip", drop_ca=True)（第 3 组）
  panel_majority()                  → labels.panel_majority(tie="sentinel", sentinel="平局")
                                       （第 6 组 / 裁决项 D4：本脚本把面板平票记为必错的第三类
                                       "平局"，**本轮不改口径**，按原样显式传参）
  cluster_boot()                    → stats.bootstrap_stat_ci(b=B, rng=RNG, nan_policy="omit")
                                       （第 1 组：nanpercentile 是本脚本的原口径）
  build_clusters()                  → stats.build_clusters(order="first_seen")（第 1 组第 2 条：
                                       本脚本的簇枚举序是 defaultdict 首次出现序，**不是**字典序）
  tv_2class()                       → formulas.tv_2class（原为未被任何调用点使用的死函数，已删）
  1 − n_agree/5 的内联地板          → formulas.tv_floor
  人类"满足"比例的内联算式          → formulas.human_met_rate
  k/5 单标注员基线的内联算式        → formulas.single_annotator_baseline
  5/5 − 3/5 的内联差值              → formulas.consensus_slope（裁决项 D5：该量的语义是
                                       consensus_gap_5_3，量纲 pp，**不是回归斜率**；
                                       json/csv 的字段名 slope_5minus3 系历史遗留，
                                       本轮保持不变，下一版随论文表格一并改名）
  四象限条件错误率/风险比的内联算式 → stats.conditional_error_rates（点估计；bootstrap CI 的
                                       lambda 仍在本地，因为它要在重抽下标上重算）
  错误归因份额的内联算式            → formulas.error_attribution_shares
未改：gradient() 里的 rec_满足/rec_不满足/balanced_acc 仍用本地数组掩码算法 ——
      lib 的 two_class_recall/balanced_accuracy 只接受 (human, judge) 配对列表表示，
      换过去等于重写取数逻辑而非替换实现，故保留（已记入迁移报告的 lib 缺口一节）。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, os.path.join(ROOT, "repo"))   # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import formulas, io as libio, labels as liblabels, stats as libstats   # noqa: E402

HUMAN_F = f"{ROOT}/repo/results/human/rubric_sensitivity_776_final.jsonl"
OUT = os.path.join(ROOT, "Project/develop/attribution")
FIGS = os.path.join(OUT, "figs")
B = 2000
RNG = np.random.default_rng(20260909)
BINS = list(liblabels.CONSENSUS_BINS)                # 原 [5, 4, 3]，人类共识强度（n_agree）
NF_ARMS = {"noisefloor_t0": "temp=0（主网格口径）", "noisefloor_t1": "temp=1.0（采样）"}


# ---------------------------------------------------------------- 数据装载
def load() -> tuple[dict, dict, dict]:
    human = libio.latest_by_key(libio.iter_jsonl(HUMAN_F), key="item_id")
    meta = {k: v for k, v in libio.load_items(f"{ROOT}/repo/data/items.jsonl",
                                              add_strength=False).items() if k in human}
    models: dict[str, dict[str, str]] = {}
    for p in sorted(glob.glob(f"{ROOT}/repo/results/judge/*/results.jsonl")):
        name = p.split("/")[-2]
        models[name] = libio.load_judge_verdicts(p, keep=human, label="zh", dedup="key",
                                                 on_error="skip", drop_ca=True)
    return human, meta, models


def load_noisefloor(human: dict) -> dict[tuple[str, str], dict[str, list[str]]]:
    """(臂, 模型) → {item_id: [5 次判定]}，只留人工集内的 item。"""
    out: dict[tuple[str, str], dict[str, list[str]]] = {}
    for arm in NF_ARMS:
        for p in sorted(glob.glob(f"{ROOT}/repo/results/judge/{arm}/*/results.jsonl")):
            name = p.split("/")[-2]
            d = libio.draws_by_item(p, keep=human, label="zh", on_error="skip", drop_ca=True)
            if d:
                out[(arm, name)] = d
    return out


def panel_majority(models: dict, item_ids: list[str]) -> dict[str, str]:
    """11 模型 k=1 的多数票；平局记 '平局'（计为判错）。"""
    return liblabels.panel_majority(models, item_ids, tie="sentinel", sentinel="平局")


# ---------------------------------------------------------------- cluster bootstrap
def cluster_boot(clusters: list[np.ndarray], stat, b: int = B) -> tuple[float, float]:
    """clusters: 每个 task 的行索引数组；stat: (idx_array) -> float。返回 95% CI。"""
    return libstats.bootstrap_stat_ci(clusters, stat, b=b, rng=RNG, nan_policy="omit")


def build_clusters(task_of: np.ndarray) -> list[np.ndarray]:
    return libstats.build_clusters(task_of, order="first_seen")


def r4(x) -> float | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# ---------------------------------------------------------------- (a) 四象限
def quadrants(human, meta, models, panel):
    rows, detail = [], {}
    preds = dict(models)
    preds["PANEL_MAJ11"] = panel
    for name, pred in preds.items():
        ids = sorted(pred)
        correct = np.array([pred[i] == human[i]["final_label"] for i in ids])
        consensus = np.array([human[i]["n_agree"] == 5 for i in ids])       # 一致 = 全票
        na = np.array([human[i]["n_agree"] for i in ids])
        task = np.array([meta[i]["task_id"] for i in ids])
        cl = build_clusters(task)
        n = len(ids)

        def cell(mask_c, mask_ok):
            return lambda idx: float(np.mean(mask_c[idx] & mask_ok[idx]))

        q = {}
        for cname, mc, mo in [("一致_对", consensus, correct),
                              ("一致_错", consensus, ~correct),
                              ("分歧_对", ~consensus, correct),
                              ("分歧_错", ~consensus, ~correct)]:
            v = float(np.mean(mc & mo))
            lo, hi = cluster_boot(cl, cell(mc, mo))
            q[cname] = dict(share=r4(v), n=int(np.sum(mc & mo)), ci=[r4(lo), r4(hi)])

        # 条件错误率与风险比（点估计原内联算式 → stats.conditional_error_rates；
        # bootstrap CI 仍用本地 lambda，因为它要在每次重抽的下标上重算）
        def err_given(mask):
            return lambda idx: (float(np.mean(~correct[idx][mask[idx]]))
                                if mask[idx].sum() else np.nan)

        cer = libstats.conditional_error_rates(correct, consensus)
        e_cons, e_diss = cer["err_in"], cer["err_out"]
        e_cons_ci = cluster_boot(cl, err_given(consensus))
        e_diss_ci = cluster_boot(cl, err_given(~consensus))
        rr_ci = cluster_boot(cl, lambda idx: (
            np.nan if not (consensus[idx].sum() and (~consensus)[idx].sum()
                           and np.mean(~correct[idx][consensus[idx]]) > 0)
            else float(np.mean(~correct[idx][(~consensus)[idx]]) / np.mean(~correct[idx][consensus[idx]]))))
        diff_ci = cluster_boot(cl, lambda idx: (
            np.nan if not (consensus[idx].sum() and (~consensus)[idx].sum())
            else float(np.mean(~correct[idx][(~consensus)[idx]]) - np.mean(~correct[idx][consensus[idx]]))))
        # 原内联的 n_err / share_llm / share_amb → formulas.error_attribution_shares
        att = formulas.error_attribution_shares(correct, consensus)
        n_err = att["n_err"]
        share_llm, share_amb = att["share_llm_specific"], att["share_intrinsic_ambiguity"]
        share_llm_ci = cluster_boot(cl, lambda idx: (
            np.nan if (~correct[idx]).sum() == 0
            else float((consensus[idx] & ~correct[idx]).sum() / (~correct[idx]).sum())))

        rec = dict(
            model=name, n=n, coverage=r4(n / len(human)),
            acc=r4(float(np.mean(correct))),
            **{f"q_{k}": v["share"] for k, v in q.items()},
            **{f"n_{k}": v["n"] for k, v in q.items()},
            err_given_consensus=r4(e_cons), err_given_consensus_ci=[r4(e_cons_ci[0]), r4(e_cons_ci[1])],
            err_given_dissent=r4(e_diss), err_given_dissent_ci=[r4(e_diss_ci[0]), r4(e_diss_ci[1])],
            err_diff=r4(cer["diff"]), err_diff_ci=[r4(diff_ci[0]), r4(diff_ci[1])],
            err_rr=r4(cer["rr"]), err_rr_ci=[r4(rr_ci[0]), r4(rr_ci[1])],
            err_share_llm_specific=r4(share_llm),
            err_share_llm_specific_ci=[r4(share_llm_ci[0]), r4(share_llm_ci[1])],
            err_share_intrinsic_ambiguity=r4(share_amb),
            n_err=n_err,
        )
        rows.append(rec)
        # 消融：三档（5/5, 4/5, 3/5）× 对/错
        detail[name] = {f"{k}/5": dict(
            n=int((na == k).sum()),
            err=r4(float(np.mean(~correct[na == k])) if (na == k).sum() else np.nan),
            share_of_all_err=r4(float(((na == k) & ~correct).sum() / n_err) if n_err else np.nan),
        ) for k in BINS}
        detail[name]["quadrant_ci"] = {k: v["ci"] for k, v in q.items()}
    return rows, detail


# ---------------------------------------------------------------- (b) 共识梯度
def gradient(human, meta, models, panel):
    rows = {}
    preds = dict(models)
    preds["PANEL_MAJ11"] = panel
    for name, pred in preds.items():
        ids = sorted(pred)
        correct = np.array([pred[i] == human[i]["final_label"] for i in ids])
        na = np.array([human[i]["n_agree"] for i in ids])
        lab = np.array([human[i]["final_label"] for i in ids])
        vt = np.array([human[i]["mutation"] for i in ids])
        task = np.array([meta[i]["task_id"] for i in ids])
        cl = build_clusters(task)
        out = {}
        for k in BINS:
            m = na == k
            acc = float(np.mean(correct[m]))
            lo, hi = cluster_boot(cl, lambda idx, m=m: (float(np.mean(correct[idx][m[idx]]))
                                                        if m[idx].sum() else np.nan))
            rec_pos = float(np.mean(correct[m & (lab == "满足")])) if (m & (lab == "满足")).sum() else np.nan
            rec_neg = float(np.mean(correct[m & (lab == "不满足")])) if (m & (lab == "不满足")).sum() else np.nan
            trivial = float(np.mean(lab[m] == "满足"))          # 恒判"满足"的平凡基线
            out[f"{k}/5"] = dict(
                n=int(m.sum()), agree=r4(acc), ci=[r4(lo), r4(hi)],
                recall_满足=r4(rec_pos), recall_不满足=r4(rec_neg),
                balanced_acc=r4(np.nanmean([rec_pos, rec_neg])),
                trivial_majority_baseline=r4(trivial),
                lift_over_trivial=r4(acc - trivial),
                # 原内联 k / 5 → formulas.single_annotator_baseline（构造上确定，无抽样误差）
                single_annotator_baseline=r4(formulas.single_annotator_baseline(k)),
                lift_over_single_annotator=r4(acc - formulas.single_annotator_baseline(k)),
                # 消融：仅 gold（base）/ 仅突变
                agree_gold_only=r4(float(np.mean(correct[m & (vt == "base")])) if (m & (vt == "base")).sum() else np.nan),
                n_gold=int((m & (vt == "base")).sum()),
                agree_mutated_only=r4(float(np.mean(correct[m & (vt != "base")])) if (m & (vt != "base")).sum() else np.nan),
                n_mutated=int((m & (vt != "base")).sum()),
            )
        # 原内联 out["5/5"]["agree"] - out["3/5"]["agree"] → formulas.consensus_slope
        # （裁决项 D5：语义为 consensus_gap_5_3、量纲 pp，字段名 slope_5minus3 保持历史遗留）
        slope = formulas.consensus_slope({b: out[b]["agree"] for b in ("5/5", "3/5")})
        m5, m3 = na == 5, na == 3
        s_lo, s_hi = cluster_boot(cl, lambda idx: (
            np.nan if not (m5[idx].sum() and m3[idx].sum())
            else float(np.mean(correct[idx][m5[idx]]) - np.mean(correct[idx][m3[idx]]))))
        out["slope_5minus3"] = r4(slope)
        out["slope_5minus3_ci"] = [r4(s_lo), r4(s_hi)]
        rows[name] = out
    # 汇总（micro：所有 (模型, item) 对；聚类仍按 task）
    pooled = {}
    pairs = [(i, m) for m, p in models.items() for i in sorted(p)]
    correct = np.array([models[m][i] == human[i]["final_label"] for i, m in pairs])
    na = np.array([human[i]["n_agree"] for i, m in pairs])
    lab = np.array([human[i]["final_label"] for i, m in pairs])
    cl = build_clusters(np.array([meta[i]["task_id"] for i, m in pairs]))
    for k in BINS:
        m = na == k
        acc = float(np.mean(correct[m]))
        lo, hi = cluster_boot(cl, lambda idx, m=m: (float(np.mean(correct[idx][m[idx]]))
                                                    if m[idx].sum() else np.nan))
        rec_pos = float(np.mean(correct[m & (lab == "满足")]))
        rec_neg = float(np.mean(correct[m & (lab == "不满足")]))
        pooled[f"{k}/5"] = dict(
            n_pairs=int(m.sum()), n_items=len({pairs[j][0] for j in np.flatnonzero(m)}),
            agree=r4(acc), ci=[r4(lo), r4(hi)],
            balanced_acc=r4((rec_pos + rec_neg) / 2),
            trivial_majority_baseline=r4(float(np.mean(lab[m] == "满足"))),
            single_annotator_baseline=r4(formulas.single_annotator_baseline(k)),
        )
    m5, m3 = na == 5, na == 3
    s_lo, s_hi = cluster_boot(cl, lambda idx: (
        np.nan if not (m5[idx].sum() and m3[idx].sum())
        else float(np.mean(correct[idx][m5[idx]]) - np.mean(correct[idx][m3[idx]]))))
    pooled["slope_5minus3"] = r4(formulas.consensus_slope(
        {b: pooled[b]["agree"] for b in ("5/5", "3/5")}))
    pooled["slope_5minus3_ci"] = [r4(s_lo), r4(s_hi)]
    return rows, pooled


# ---------------------------------------------------------------- (c) TV 距离
# 原本地 tv_2class()（未被任何调用点使用的死函数）→ formulas.tv_2class；
# 本节的 TV 一律按向量算 np.abs(p_h - q_j)，与标量版同定义。
def tv_analysis(human, meta, nf):
    rows, by_bin = [], {}
    for (arm, model), draws in sorted(nf.items()):
        ids = sorted(i for i, d in draws.items() if len(d) >= 2)
        if not ids:
            continue
        # 原内联 sum(...)/5 → formulas.human_met_rate（分母固定为 5 人，不是实际标注条数）
        p_h = np.array([formulas.human_met_rate(human[i]["annotations"]) for i in ids])
        q_j = np.array([sum(v == "满足" for v in draws[i]) / len(draws[i]) for i in ids])
        tv = np.abs(p_h - q_j)
        # 地板：任何"确定性且判对"的 judge 也有 TV = 1 - n_agree/5 → formulas.tv_floor
        floor = np.array([formulas.tv_floor(human[i]["n_agree"]) for i in ids])
        degen = np.array([len(set(draws[i])) == 1 for i in ids])
        cl = build_clusters(np.array([meta[i]["task_id"] for i in ids]))
        lo, hi = cluster_boot(cl, lambda idx: float(np.mean(tv[idx])))
        ex_lo, ex_hi = cluster_boot(cl, lambda idx: float(np.mean(tv[idx] - floor[idx])))
        rows.append(dict(
            arm=arm, arm_desc=NF_ARMS[arm], model=model, n_items=len(ids),
            draws_per_item=r4(float(np.mean([len(draws[i]) for i in ids]))),
            tv_mean=r4(float(tv.mean())), tv_ci=[r4(lo), r4(hi)],
            tv_floor_mean=r4(float(floor.mean())),
            tv_excess=r4(float(np.mean(tv - floor))), tv_excess_ci=[r4(ex_lo), r4(ex_hi)],
            judge_degenerate_share=r4(float(degen.mean())),
            human_degenerate_share=r4(float(np.mean(floor == 0))),
        ))
        b = {}
        for k in BINS:
            m = np.array([human[i]["n_agree"] == k for i in ids])
            if m.sum():
                b[f"{k}/5"] = dict(n=int(m.sum()), tv=r4(float(tv[m].mean())),
                                   floor=r4(float(floor[m].mean())),
                                   excess=r4(float(np.mean(tv[m] - floor[m]))))
        by_bin[f"{arm}|{model}"] = b
    return rows, by_bin


def tv_panel_proxy(human, meta, models):
    """对照口径：11 模型 k=1 面板当作 judge 侧分布（跨模型分歧），人工 5 人为人类侧。

    item 集合 = **11 个模型都给出可用判定**的交集（不是人工终标全量）：
    776 口径下 730 条、876 口径下 830 条，两边缺口都是 46 条 =
    Kimi_K3 43 + MiniMax-M3 3（已实测）。**与面板平票无关**——11 模型 + 二值标签，
    平票结构上不可能，实测 0/776 与 0/876。
    """
    ids = sorted(set.intersection(*[set(p) for p in models.values()]))
    p_h = np.array([formulas.human_met_rate(human[i]["annotations"]) for i in ids])
    q_j = np.array([np.mean([models[m][i] == "满足" for m in models]) for i in ids])
    tv = np.abs(p_h - q_j)
    floor = np.array([formulas.tv_floor(human[i]["n_agree"]) for i in ids])
    cl = build_clusters(np.array([meta[i]["task_id"] for i in ids]))
    lo, hi = cluster_boot(cl, lambda idx: float(np.mean(tv[idx])))
    ex_lo, ex_hi = cluster_boot(cl, lambda idx: float(np.mean(tv[idx] - floor[idx])))
    out = dict(arm="panel11_k1(对照口径)",
               arm_desc="11 模型各 1 次判定构成 judge 侧分布：捕捉跨模型分歧，不含单模型采样噪声",
               model="PANEL11", n_items=len(ids), draws_per_item=float(len(models)),
               tv_mean=r4(float(tv.mean())), tv_ci=[r4(lo), r4(hi)],
               tv_floor_mean=r4(float(floor.mean())),
               tv_excess=r4(float(np.mean(tv - floor))), tv_excess_ci=[r4(ex_lo), r4(ex_hi)],
               judge_degenerate_share=r4(float(np.mean([len({models[m][i] for m in models}) == 1 for i in ids]))),
               human_degenerate_share=r4(float(np.mean(floor == 0))))
    by_bin = {}
    for k in BINS:
        m = np.array([human[i]["n_agree"] == k for i in ids])
        by_bin[f"{k}/5"] = dict(n=int(m.sum()), tv=r4(float(tv[m].mean())),
                                floor=r4(float(floor[m].mean())),
                                excess=r4(float(np.mean(tv[m] - floor[m]))))
    return out, by_bin


def tv_arm_paired(human, meta, nf):
    """消融：同模型同 item 下 temp=1.0 与 temp=0 的 TV 配对差（正 = 采样反而更远离人类分布）。"""
    ms = sorted({m for a, m in nf if a == "noisefloor_t0"} & {m for a, m in nf if a == "noisefloor_t1"})
    d0, d1, tasks = [], [], []
    for m in ms:
        a0, a1 = nf[("noisefloor_t0", m)], nf[("noisefloor_t1", m)]
        for i in sorted(set(a0) & set(a1)):
            p = formulas.human_met_rate(human[i]["annotations"])
            d0.append(abs(p - sum(v == "满足" for v in a0[i]) / len(a0[i])))
            d1.append(abs(p - sum(v == "满足" for v in a1[i]) / len(a1[i])))
            tasks.append(meta[i]["task_id"])
    d0, d1 = np.array(d0), np.array(d1)
    cl = build_clusters(np.array(tasks))
    lo, hi = cluster_boot(cl, lambda idx: float(np.mean(d1[idx] - d0[idx])))
    return dict(n_models=len(ms), n_pairs=len(d0),
                tv_t0=r4(float(d0.mean())), tv_t1=r4(float(d1.mean())),
                diff_t1_minus_t0=r4(float(np.mean(d1 - d0))), diff_ci=[r4(lo), r4(hi)],
                note="CI 不含 0 才算显著；不含 0 说明温度设置系统性改变了 judge 分布与人类分布的距离")


# ---------------------------------------------------------------- 出图（英文标签，正文为英文论文）
def figures(quad_rows, grad_rows, pooled, tv_rows, n_human: int = 776):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIGS, exist_ok=True)
    short = lambda s: s.replace("claude-haiku-4-5-20251001", "claude-haiku-4.5") \
                       .replace("-20251001", "").replace("_", " ")

    # fig1 四象限堆叠条
    rows = sorted(quad_rows, key=lambda r: r["q_一致_错"] + r["q_分歧_错"])
    y = np.arange(len(rows))
    keys = ["q_一致_对", "q_分歧_对", "q_分歧_错", "q_一致_错"]
    labs = ["Human unanimous & judge correct", "Human split & judge correct",
            "Human split & judge WRONG (intrinsic ambiguity)",
            "Human unanimous & judge WRONG (LLM-specific)"]
    cols = ["#c9d9e8", "#f2e0b5", "#e8a33d", "#c0392b"]
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    left = np.zeros(len(rows))
    for k, lb, c in zip(keys, labs, cols):
        v = np.array([r[k] for r in rows])
        ax.barh(y, v, left=left, color=c, label=lb, height=0.72)
        left += v
    for j, r in enumerate(rows):
        ax.text(1.005, j, f'err {1 - r["acc"]:.3f}', va="center", fontsize=8)
    ax.set_yticks(y, [short(r["model"]) + ("" if r["coverage"] >= 1 else f' (n={r["n"]})')
                      for r in rows], fontsize=9)
    ax.set_xlim(0, 1.09)
    ax.set_xlabel(f"Share of each judge's covered items ({n_human} unless noted)")
    ax.set_title("§4.4(a) Error attribution quadrants (human consensus × judge correctness), "
                 f"n={n_human}")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, framealpha=0.95)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig1_quadrant.png", dpi=170)
    plt.close(fig)

    # fig2 共识梯度
    x = [3, 4, 5]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axs[0]
    for name, o in grad_rows.items():
        if name == "PANEL_MAJ11":
            continue
        ax.plot(x, [o[f"{k}/5"]["agree"] for k in (3, 4, 5)], color="0.65", lw=1, marker="o", ms=3)
    ax.plot(x, [pooled[f"{k}/5"]["agree"] for k in (3, 4, 5)], color="#1f4e79", lw=2.6,
            marker="s", label="Pooled (11 judges)")
    ax.fill_between(x, [pooled[f"{k}/5"]["ci"][0] for k in (3, 4, 5)],
                    [pooled[f"{k}/5"]["ci"][1] for k in (3, 4, 5)], color="#1f4e79", alpha=0.16,
                    label="Pooled 95% CI (task cluster bootstrap)")
    o = grad_rows["PANEL_MAJ11"]
    ax.plot(x, [o[f"{k}/5"]["agree"] for k in (3, 4, 5)], color="#2e7d32", lw=2.2,
            marker="^", label="Majority of 11 judges")
    ax.plot(x, [k / 5 for k in (3, 4, 5)], "k--", lw=1.4, label="Single human annotator (exact)")
    ax.plot(x, [pooled[f"{k}/5"]["trivial_majority_baseline"] for k in (3, 4, 5)], ":",
            color="#8e44ad", lw=1.6, label="Trivial always-MET baseline")
    ax.set_xticks(x, ["3/5", "4/5", "5/5"])
    ax.set_xlabel("Human consensus (annotators agreeing with majority)")
    ax.set_ylabel("Judge–human agreement")
    ax.set_title("Consensus gradient (grey = individual judges)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axs[1]
    w = 0.38
    xi = np.arange(3)
    ax.bar(xi - w / 2, [pooled[f"{k}/5"]["agree"] for k in (3, 4, 5)], w,
           label="Raw agreement", color="#1f4e79")
    ax.bar(xi + w / 2, [pooled[f"{k}/5"]["balanced_acc"] for k in (3, 4, 5)], w,
           label="Balanced accuracy", color="#e8a33d")
    ax.plot(xi, [pooled[f"{k}/5"]["trivial_majority_baseline"] for k in (3, 4, 5)], "o:",
            color="#8e44ad", label="Trivial always-MET baseline")
    for j, k in enumerate((3, 4, 5)):
        ax.text(j, 1.02, f'n={pooled[f"{k}/5"]["n_items"]}', ha="center", fontsize=8)
    ax.set_xticks(xi, ["3/5", "4/5", "5/5"])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Human consensus")
    ax.set_title("Ablation: class-prior shift across consensus bins")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("§4.4(b) Judge–human alignment vs human consensus strength "
                 f"(n={n_human})", y=1.0)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig2_consensus_gradient.png", dpi=170)
    plt.close(fig)

    # fig3 TV
    t0 = {r["model"]: r for r in tv_rows if r["arm"] == "noisefloor_t0"}
    t1 = {r["model"]: r for r in tv_rows if r["arm"] == "noisefloor_t1"}
    ms = sorted(t0, key=lambda m: t0[m]["tv_mean"])
    xi = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for d, off, c, lb in [(t0, -0.2, "#1f4e79", "temp=0 (main-grid setting)"),
                          (t1, 0.2, "#e8a33d", "temp=1.0 (sampling)")]:
        v = np.array([d[m]["tv_mean"] for m in ms])
        lo = v - np.array([d[m]["tv_ci"][0] for m in ms])
        hi = np.array([d[m]["tv_ci"][1] for m in ms]) - v
        ax.bar(xi + off, v, 0.38, yerr=[lo, hi], capsize=2.5, color=c, label=lb)
    fl = np.mean([t0[m]["tv_floor_mean"] for m in ms])
    ax.axhline(fl, ls="--", color="k", lw=1.4,
               label=f"TV floor for a deterministic-and-correct judge = {fl:.3f}")
    ax.set_xticks(xi, [short(m) for m in ms], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean total variation distance")
    ax.set_title("§4.4(c) TV distance: judge 5-draw distribution vs human 5-annotator distribution "
                 f"(n={t0[ms[0]]['n_items']} items, 2-class label space)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig3_tv.png", dpi=170)
    plt.close(fig)
    return [f"{FIGS}/fig1_quadrant.png", f"{FIGS}/fig2_consensus_gradient.png", f"{FIGS}/fig3_tv.png"]


# ---------------------------------------------------------------- 主流程
def main():
    global HUMAN_F, OUT, FIGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN_F,
                    help="人工终标 jsonl（默认 776 定版；传 876 合并版可复跑同一分析）")
    ap.add_argument("--out", default=OUT,
                    help="输出目录（默认 Project/develop/attribution；换目录以免覆盖 776 基线）")
    args = ap.parse_args()
    HUMAN_F = args.human
    OUT, FIGS = args.out, os.path.join(args.out, "figs")
    os.makedirs(OUT, exist_ok=True)
    human, meta, models = load()
    print(f"人工终标 {len(human)} 条；items 元数据命中 {len(meta)}；judge 模型 {len(models)} 个")
    print("人类共识分布：" + "，".join(
        f"{k}/5={sum(1 for r in human.values() if r['n_agree'] == k)}" for k in BINS))
    nf = load_noisefloor(human)
    panel = panel_majority(models, sorted(human))
    print(f"面板多数票覆盖 {len(panel)} 条，平局 {sum(1 for v in panel.values() if v == '平局')} 条")

    quad_rows, quad_detail = quadrants(human, meta, models, panel)
    grad_rows, pooled = gradient(human, meta, models, panel)
    tv_rows, tv_bin = tv_analysis(human, meta, nf)
    pp_row, pp_bin = tv_panel_proxy(human, meta, models)
    tv_paired = tv_arm_paired(human, meta, nf)
    tv_rows_all = tv_rows + [pp_row]
    tv_bin["panel11_k1|PANEL11"] = pp_bin

    figs = []
    try:
        figs = figures(quad_rows, grad_rows, pooled, tv_rows, len(human))
    except Exception as e:                                   # 无 matplotlib 时退化为仅 csv
        print(f"[warn] 出图失败（{type(e).__name__}: {e}），仅输出 json/csv")

    # ---- 落盘（原三处 csv.DictWriter(第一行的键) → io.write_csv；本脚本三张表的行键齐整，
    #      lib 默认的"键并集"与"第一行的键"结果相同，见 DIVERGENCE 第 7.2 组）
    libio.write_csv(f"{OUT}/attribution_quadrants.csv", quad_rows)
    grad_csv = []
    for name, o in list(grad_rows.items()) + [("POOLED_11", pooled)]:
        for k in BINS:
            d = o[f"{k}/5"]
            grad_csv.append(dict(model=name, human_consensus=f"{k}/5",
                                 n=d.get("n", d.get("n_pairs")), agree=d["agree"],
                                 ci_lo=d["ci"][0], ci_hi=d["ci"][1],
                                 balanced_acc=d["balanced_acc"],
                                 trivial_majority_baseline=d["trivial_majority_baseline"],
                                 single_annotator_baseline=d["single_annotator_baseline"],
                                 agree_gold_only=d.get("agree_gold_only"),
                                 agree_mutated_only=d.get("agree_mutated_only"),
                                 slope_5minus3=o["slope_5minus3"],
                                 slope_ci_lo=o["slope_5minus3_ci"][0],
                                 slope_ci_hi=o["slope_5minus3_ci"][1]))
    libio.write_csv(f"{OUT}/attribution_consensus_gradient.csv", grad_csv)
    libio.write_csv(f"{OUT}/attribution_tv.csv", tv_rows_all)

    # 口径说明里的三个 n 从当次数据算，不写死（776→876 换口径时旧值会变成假话）
    _n_nf = max([r["n_items"] for r in tv_rows_all if r["arm"].startswith("noisefloor")],
                default=0)
    _n_pp = pp_row["n_items"]

    payload = dict(
        meta=dict(script="experiments/analysis/47_attribution.py",
                  author="develop agent", ts=time.strftime("%Y-%m-%d %H:%M"),
                  n_human_items=len(human), n_models=len(models), B=B,
                  human_file=HUMAN_F,
                  ci=("cluster bootstrap，聚类单元 task_id（"
                      f"{len({meta[i]['task_id'] for i in human if i in meta})} 个真 task）"),
                  judge_correct_def="对齐到人工 5 人多数票 final_label（非逐标注员）",
                  consensus_def="一致 = 5/5 全票；分歧 = 4/5 或 3/5",
                  label_space="满足 / 不满足（本子集无 CANNOT_ASSESS）",
                  human_consensus_dist={f"{k}/5": sum(1 for r in human.values() if r["n_agree"] == k)
                                        for k in BINS}),
        quadrants=quad_rows, quadrants_detail=quad_detail,
        consensus_gradient=grad_rows, consensus_gradient_pooled=pooled,
        tv=tv_rows_all, tv_by_consensus=tv_bin, tv_arm_ablation=tv_paired,
        tv_caliber_note=(
            f"主口径：noisefloor_t0/_t1 同 item 5 次独立判定 vs 人工 5 人标注，交集 {_n_nf} 条。"
            "口径差异有三：(1) judge 的 5 次是同一模型的重复采样（within-model 随机性），"
            "人工的 5 票是 5 个不同标注员（between-annotator 个体差异），前者天然更集中，"
            f"temp=0 下近乎退化为点分布，TV 因此被抬高；(2) 样本量 {_n_nf} vs {len(human)}，CI 更宽；"
            "(3) 任何'确定性且判对'的 judge 也有 TV = 1 − n_agree/5 > 0，故必须与该地板对照，"
            "excess TV = TV − floor 才是模型自身分布形状造成的偏离。"
            "对照口径 panel11_k1：把 11 个模型各 1 次判定当作 judge 侧分布，捕捉的是跨模型分歧"
            f"（与'5 个不同标注员'更同构），覆盖 {_n_pp} 条 = 11 个模型都给出可用判定的交集"
            f"（人工终标 {len(human)} 条，缺口 {len(human) - _n_pp} 条来自个别模型的 error/invalid，"
            "**与面板平票无关**：11 模型 + 二值标签平票结构上不可能，实测 0 条），"
            "但不含单模型采样噪声。"),
        figures=figs,
    )
    # 原 json.dump(..., indent=2) → io.atomic_write_json（同 indent，字节一致）
    libio.atomic_write_json(f"{OUT}/attribution.json", payload, indent=2)

    # ---- stdout 摘要
    print(f"\n=== (a) 四象限（n={len(human)}，一致=5/5，对=对齐多数票）===")
    print(f'{"模型":26s} {"一致·对":>8} {"一致·错":>8} {"分歧·对":>8} {"分歧·错":>8} '
          f'{"err|一致":>9} {"err|分歧":>9} {"RR":>6} {"RR 95%CI":>16} {"LLM特有占错误":>12}')
    for r in sorted(quad_rows, key=lambda r: -r["acc"]):
        print(f'{r["model"]:26s} {r["q_一致_对"]:8.3f} {r["q_一致_错"]:8.3f} {r["q_分歧_对"]:8.3f} '
              f'{r["q_分歧_错"]:8.3f} {r["err_given_consensus"]:9.3f} {r["err_given_dissent"]:9.3f} '
              f'{(r["err_rr"] or float("nan")):6.2f} '
              f'[{r["err_rr_ci"][0]:.2f},{r["err_rr_ci"][1]:.2f}]'.rjust(16) +
              f' {r["err_share_llm_specific"]:12.3f}')

    print("\n=== (b) 共识梯度（对齐率）===")
    print(f'{"模型":26s} {"5/5":>16} {"4/5":>16} {"3/5":>16} {"slope(5-3)":>11} {"slope 95%CI":>16}')
    for name in [n for n, _ in sorted(grad_rows.items(), key=lambda x: -x[1]["5/5"]["agree"])]:
        o = grad_rows[name]
        cells = " ".join(f'{o[f"{k}/5"]["agree"]:.3f}[{o[f"{k}/5"]["ci"][0]:.2f},{o[f"{k}/5"]["ci"][1]:.2f}]'.rjust(16)
                         for k in BINS)
        print(f'{name:26s} {cells} {o["slope_5minus3"]:11.3f} '
              f'[{o["slope_5minus3_ci"][0]:.3f},{o["slope_5minus3_ci"][1]:.3f}]'.rjust(16))
    print(f'{"POOLED_11":26s} ' + " ".join(
        f'{pooled[f"{k}/5"]["agree"]:.3f}[{pooled[f"{k}/5"]["ci"][0]:.2f},{pooled[f"{k}/5"]["ci"][1]:.2f}]'.rjust(16)
        for k in BINS) + f' {pooled["slope_5minus3"]:11.3f} '
        f'[{pooled["slope_5minus3_ci"][0]:.3f},{pooled["slope_5minus3_ci"][1]:.3f}]')
    print("消融（POOLED_11 逐档）：")
    for k in BINS:
        d = pooled[f"{k}/5"]
        print(f'  {k}/5  n_items={d["n_items"]:4d}  raw={d["agree"]:.3f}  bal_acc={d["balanced_acc"]:.3f}  '
              f'平凡基线={d["trivial_majority_baseline"]:.3f}  单标注员基线={d["single_annotator_baseline"]:.3f}')

    print("\n=== (c) TV 距离（2 类标签空间）===")
    print(f'{"臂":22s} {"模型":26s} {"n":>4} {"TV":>7} {"TV 95%CI":>16} {"地板":>6} {"excess":>8} {"excess CI":>16} {"judge退化占比":>11}')
    for r in sorted(tv_rows_all, key=lambda r: (r["arm"], r["tv_mean"])):
        print(f'{r["arm"]:22s} {r["model"]:26s} {r["n_items"]:4d} {r["tv_mean"]:7.3f} '
              f'[{r["tv_ci"][0]:.3f},{r["tv_ci"][1]:.3f}]'.rjust(16) +
              f' {r["tv_floor_mean"]:6.3f} {r["tv_excess"]:8.3f} '
              f'[{r["tv_excess_ci"][0]:.3f},{r["tv_excess_ci"][1]:.3f}]'.rjust(16) +
              f' {r["judge_degenerate_share"]:11.3f}')
    print(f'\n消融（臂间配对，{tv_paired["n_models"]} 模型 × {tv_paired["n_pairs"] // max(tv_paired["n_models"], 1)} item）：'
          f'TV(t0)={tv_paired["tv_t0"]:.3f}，TV(t1)={tv_paired["tv_t1"]:.3f}，'
          f'差={tv_paired["diff_t1_minus_t0"]:+.3f} '
          f'CI[{tv_paired["diff_ci"][0]:+.3f},{tv_paired["diff_ci"][1]:+.3f}]')
    print("\n输出：" + ", ".join([f"{OUT}/attribution.json", f"{OUT}/attribution_quadrants.csv",
                                 f"{OUT}/attribution_consensus_gradient.csv", f"{OUT}/attribution_tv.csv"] + figs))


if __name__ == "__main__":
    main()
