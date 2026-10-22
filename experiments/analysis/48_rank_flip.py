#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§4.6 传导分析：criterion 级判定 → rubric 聚合分 → 被评模型排名翻转。

撰写者：develop agent　时间：2026-09-09 23:06

================================ 聚合口径 ================================
repo 里**没有任何 weight 字段**（rubrics.jsonl / items.jsonl / tasks.jsonl 均 grep
为 0），所以"加权 rubric"必须自己定义。本脚本的主口径与消融如下，全部在同一份数据
上并排跑，避免口径选择变成暗参数。

1) credit（单条 criterion 的得分方向）——由 polarity 决定，不是简单"MET=1"：
     positive: MET→1, UNMET→0        （gold 1262/1581 条）
     negative: MET→0, UNMET→1        （gold  319/1581 条，形如"回答不包含编造的…"，
                                       MET 意味着"确实犯了这个错"，必须扣分）
   M1–M5 的 polarity 取 mutations.jsonl 里该变体自己的标注（M4 负向化后 polarity 仍
   记为 positive，因为文本形如"回答没有遗漏 X"，MET 仍代表加分）。
2) CANNOT_ASSESS（口径 A，可消融）：
     ca=zero（主口径）：拿不到分（0 分），理由是"判据不可核查"在打分场景下不应白送分；
     ca=drop：从该 rubric 剔除，分母同步缩小；
     ca=half：给 0.5 分。
   本数据上 CA 率 < 0.1%（10 个模型合计 0–7 条 / 8,762），因此这一口径**实测不敏感**，
   消融只为堵住审稿人的问；真正会咬人的是下面两项。
3) 权重（口径 B，可消融）：
     w=equal（主口径）：等权，rubric 分 = 平均 credit ∈ [0,1]；
     w=anchor：有事实锚点的 criterion 权重 2、其余 1（has_fact_anchor 是 rubrics.jsonl
       里唯一带"重要性"语义的字段，1072/1581 为 True）。M5 无对应 gold family，权重恒 1。
4) 缺失（口径 C）：某 response × 条件下只要有一条 criterion 缺判定，该 response 的
   聚合分记为**未定义**并整对剔除，绝不用"有多少算多少"糊过去——否则 rubric 长度会
   随模型的失败率漂移，排名比较就不再同分母。Kimi_K3 只跑了 1,407/8,762 项，因此被
   排除在 response 级分析之外（criterion 级分析仍保留它）。
5) rubric 构成（口径 D，可消融）：
     scope=swap（主口径）：M k 条件 = 该 task 的全部 gold criteria，其中存在 Mk 变体的
       family 换成 Mk 文本，其余保持 gold —— 模拟"rubric 作者写坏了一部分判据"；
     scope=restricted：只保留有 Mk 变体的 family（gold 侧取同一子集），无稀释，与 36
       脚本的配对口径一致。
   M5 是整组粗粒化（family_id = <task>_grp，2 条粗判据替换整张 rubric），两种 scope
   下都等于"整表替换"，其 gold 参照恒为完整 gold rubric。

============================== 排名与翻转 ==============================
被评对象只有 2 个模型：strong = claude-opus-5（240 条）、weak = qwen3.6-35b-a3b（240
条），每个 task 各一条 response。因此"模型排名"在 task 级退化为**成对比较**：
  d = score(strong) − score(weak)，sign(d) ∈ {+1, 0, −1}。
翻转按 3 种参照分别定义（三者分离了不同来源的误差）：
  R1 tier 先验：设计上 strong ≻ weak，sign(d_ref) ≡ +1 → "排名正确率"；
  R2 同一 judge 的 gold rubric 排序 → **rubric 诱导的翻转**（坏判据把排名搞乱多少）；
  R3 面板多数票在 gold rubric 上的排序 → **judge 诱导的翻转**（换 judge 把排名搞乱多少）。
leaderboard 级（把 240 个 task 汇总成一张两模型榜）另报 strong 胜率与总分差。

============================== 已知阻塞 ==============================
人工参照（776 条终标）**不足以估计排名翻转**，且是结构性不足，不是样本量小：
  · criterion 级配对（同一 family × 同一变体，strong 与 weak 都有人工标）= **0 / 776**
    —— 776 的抽样是每个 (family, 变体) 只抽一个 tier，天然无法做 criterion 匹配的强弱对比；
  · 有完整 gold rubric 人工覆盖的 response = **0 / 397**（平均覆盖率 10.7%，最高 60%）；
  · 每个 (response, 变体) 组平均只有 1.18 条人工标注；
  · 同一 (task, 变体) 下 strong / weak 各有 ≥1 条人工标（criterion **不匹配**）的组
    = 85 个；其中 gold 40、M1 28、M2 8、M4 6、M3 3、M5 0；
  · 这 85 组里**两侧都 ≥2 条 criterion 的 = 0 组** —— 也就是说"聚合"这一步在人工侧
    根本没发生过，Part A 名义上算的是"1 条 criterion 的分" vs "另 1 条 criterion 的分"；
  · 同一 task 上"gold 组 + 至少一个 Mk 组"都齐的 = 9 个 → 突变分层的人工参照 n=9。
所以 Part A 照口径把人工参照的完整实现跑通并如实报告 CI（宽到无法用），Part B/C 用全
量 judge 数据给出可用的传导结论，Part D 给出 4,000 回收时的规模需求与**抽样设计要求**
（必须 response-complete + 同 criterion 双 tier，否则再多标注也补不上这个缺口）。

输入：data/{items,rubrics,mutations,responses}.jsonl
      results/judge/<模型>/results.jsonl
      results/human/rubric_sensitivity_776_final.jsonl
输出：results/rank_flip/rank_flip.json + 5 个 csv（见文件末尾 write_outputs）

数据源切换（2026-09-10 develop agent 加）：
      --human PATH  换人工终标文件（默认仍是 776 定版，行为不变）
      --out   DIR   换输出目录（跑 876 时指向 results/rank_flip_876/，避免覆盖 776 基线）

迁移到 lib/（2026-09-10 develop agent）
原实现 → lib 函数（口径见 lib/DIVERGENCE.md，括号内为显式传参依据）：
  load_meta()        → io.load_items(add_strength=True) + io.load_polarity_anchor()
                       + io.load_responses()（第 7.3 组：原 load_meta 与 51 的同名函数其实是
                       两个不同函数，lib 已按语义拆开）
  load_judges()      → io.load_judge_verdicts(keep=items, label="raw", dedup="key",
                       on_error="skip")（第 3 组：本脚本要英文原始标签、容忍坏行、保留
                       CANNOT_ASSESS 交给 ca 口径）
  credit()           → labels.credit（第 8 组，逐行等价）
  score()           → formulas.rubric_score（保留本地同名薄包装，免改十余处调用点）
  boot_ci()          → stats.bootstrap_mean_ci(rng=RNG, cluster_order="sorted")（第 1 组：
                       本脚本无簇时抽行、有簇时按 np.unique 的字典序抽 task，故传 "sorted"）
  sign_stats()       → formulas.flip_stats（逐行等价）
  panel_majority()   → labels.panel_majority(tie="sentinel", sentinel="CANNOT_ASSESS")
                       （第 6 组 / 裁决项 D4：本脚本把面板平票记为 CANNOT_ASSESS 交给 ca
                       口径处理，**本轮不改口径**，按原样显式传参）
  criterion_error()  → formulas.criterion_error_rates（先按原口径过滤缺判定，再传两列 credit）
  flip_rate / eps    → formulas.transduction_gain
  kendalltau()       → stats.kendall_tau（薄包装，无 NaN 时与直接调 scipy 同值）
  write_csv()        → io.write_csv（默认 fields_from="union"，即本脚本原来的"全行键并集"，
                       rank_flip_ablation.csv 把键不同的两组行拼在一起写，必须用并集，第 7.2 组）
  MUT_NAME           → ids.MUT_NAME_ZH（内容逐键相同）
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))           # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import formulas, ids, io as libio, labels as liblabels, stats as libstats  # noqa: E402

REPO = ROOT
OUT = REPO / "results/rank_flip"
HUMAN_F = REPO / "results/human/rubric_sensitivity_776_final.jsonl"

CONDS = ["gold", "M1", "M2", "M3", "M4", "M5"]
MUTS = ["M1", "M2", "M3", "M4", "M5"]
MUT_NAME = ids.MUT_NAME_ZH
H2V = {k: liblabels.ZH2V[k] for k in liblabels.LAB2_ZH}   # 只留 满足/不满足 两键，保持原来的 KeyError 保护
B = 2000
RNG = np.random.default_rng(20260909)


# ------------------------------ 数据加载 ------------------------------
def load_meta() -> tuple[dict, dict, dict, dict]:
    """items（含 strength）、每 item 的 polarity / fact-anchor、response→(task,tier)。"""
    items = libio.load_items(REPO / "data/items.jsonl")
    pol, anch = libio.load_polarity_anchor(items, REPO / "data/rubrics.jsonl",
                                           REPO / "data/mutations.jsonl")
    resp = libio.load_responses(REPO / "data/responses.jsonl")
    return items, pol, anch, resp


def load_judges(items: dict) -> dict[str, dict[str, str]]:
    """模型 → {item_id: verdict}；同 key 取最后一行（各脚本统一约定），只留 status=ok。"""
    out: dict[str, dict[str, str]] = {}
    for path in sorted(glob.glob(str(REPO / "results/judge/*/results.jsonl"))):
        out[Path(path).parent.name] = libio.load_judge_verdicts(
            path, keep=items, label="raw", dedup="key", on_error="skip")
    return out


# --------------------------- 口径：credit 与聚合 ---------------------------
credit = liblabels.credit          # 原本地 credit() → labels.credit（逐行等价）


def score(item_ids, verd: dict, pol: dict, anch: dict, w: str, ca: str) -> float | None:
    """rubric 聚合分 ∈ [0,1]；任一 criterion 缺判定 → None（整对剔除，保证同分母）。

    原本地实现 → formulas.rubric_score（本地保留同名薄包装，调用点不动）。
    """
    return formulas.rubric_score(item_ids, verd, pol, anch, w=w, ca=ca)


def build_rubrics(items: dict) -> dict:
    """response_id → variant_type → family_id → [item_id]（M5 的 family 下有 2 条）。"""
    by: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for d in items.values():
        by[d["response_id"]][d["variant_type"]][d["family_id"]].append(d["item_id"])
    return by


def rubric_pair(by: dict, rid: str, cond: str, scope: str):
    """返回 (被测 rubric 的 item 列表, 对应 gold 参照 rubric 的 item 列表)。"""
    gold = by[rid].get("gold", {})
    if cond == "gold":
        g = [i for fam in gold.values() for i in fam]
        return g, g
    if cond == "M5":
        m5 = by[rid].get("M5", {})
        if not m5:
            return None, None
        return [i for fam in m5.values() for i in fam], [i for fam in gold.values() for i in fam]
    mk = by[rid].get(cond, {})
    if not mk:
        return None, None
    if scope == "restricted":
        fams = sorted(set(mk) & set(gold))
        return ([mk[f][0] for f in fams], [gold[f][0] for f in fams])
    test = [(mk[f][0] if f in mk else gold[f][0]) for f in sorted(gold)]
    return test, [i for fam in gold.values() for i in fam]


# ------------------------------ 统计工具 ------------------------------
def boot_ci(vals: np.ndarray, clusters: np.ndarray | None = None, b: int = B):
    """均值的 bootstrap 95% CI；给了 clusters 就按 cluster 重抽（task 级）。

    原本地实现 → stats.bootstrap_mean_ci；共用模块级 RNG 保持调用顺序，
    cluster_order="sorted" 复现原来的 np.unique 字典序枚举。
    """
    return libstats.bootstrap_mean_ci(vals, clusters, b=b, rng=RNG,
                                      cluster_order="sorted", nan_policy="propagate")


sign_stats = formulas.flip_stats        # 原本地 sign_stats() → formulas.flip_stats（逐行等价）


def panel_majority(J: dict, models: list[str], items: dict) -> dict[str, str]:
    """面板多数票判定（平票 → CANNOT_ASSESS，交给 ca 口径处理）。

    原本地实现 → labels.panel_majority（DIVERGENCE 第 6 组：本脚本的平票语义显式传参）。
    """
    return liblabels.panel_majority(J, items, models, tie="sentinel",
                                    sentinel=liblabels.CANNOT_ASSESS)


# ------------------- Part B：全量 judge 的排名翻转（n=240 task） -------------------
def margins(by, pol, anch, resp, verd, tasks, cond, scope, w, ca):
    """→ (task 数组, d_test, d_goldref, strong 分, weak 分)；两侧都定义的 task 才保留。"""
    ts, dt, dg, ss, sw = [], [], [], [], []
    for t in tasks:
        vals = {}
        ok = True
        for tier in ("strong", "weak"):
            test, gref = rubric_pair(by, f"{t}_{tier}", cond, scope)
            if test is None:
                ok = False
                break
            st = score(test, verd, pol, anch, w, ca)
            sg = score(gref, verd, pol, anch, w, ca)
            if st is None or sg is None:
                ok = False
                break
            vals[tier] = (st, sg)
        if ok:
            ts.append(t)
            dt.append(vals["strong"][0] - vals["weak"][0])
            dg.append(vals["strong"][1] - vals["weak"][1])
            ss.append(vals["strong"][0])
            sw.append(vals["weak"][0])
    return (np.array(ts), np.array(dt), np.array(dg), np.array(ss), np.array(sw))


def part_b(by, pol, anch, resp, J, models, panel, panels, tasks, w="equal", ca="zero",
           scope="swap", ci=True):
    """panels: 模型 → 该模型的 leave-one-out 面板判定（避免自投票把 R3 压低）。"""
    rows = []
    for cond in CONDS:
        for m in models + ["PANEL_majority"]:
            verd = panel if m == "PANEL_majority" else J[m]
            ref_panel = panels.get(m, panel)
            # R3 的参照：LOO 面板多数票在**对应 gold 参照 rubric** 上的排序（margins 第 3 个返回值）
            tp, _, dgp_all, _, _ = margins(by, pol, anch, resp, ref_panel, tasks, cond, scope, w, ca)
            panel_d = dict(zip(tp.tolist(), dgp_all.tolist()))
            ts, dt, dg, ss, sw = margins(by, pol, anch, resp, verd, tasks, cond, scope, w, ca)
            keep = np.array([t in panel_d for t in ts.tolist()], dtype=bool)
            if keep.sum() == 0:
                continue
            ts, dt, dg, ss, sw = ts[keep], dt[keep], dg[keep], ss[keep], sw[keep]
            dgp = np.array([panel_d[t] for t in ts.tolist()])
            r1 = sign_stats(dt, np.ones_like(dt))
            r2 = sign_stats(dt, dg)                     # 同 judge 的 gold 排序
            r3 = sign_stats(dt, dgp)                    # 面板 gold 排序
            row = {"model": m, "cond": cond, "cond_name": MUT_NAME[cond], "scope": scope,
                   "weight": w, "ca": ca, "n_task": len(ts),
                   "score_strong": float(ss.mean()), "score_weak": float(sw.mean()),
                   "margin": float(dt.mean()),
                   "R1_rank_correct": r1["concord"], "R1_flip": r1["flip"], "R1_tie": r1["tie"],
                   "R2_flip_rubric_induced": r2["flip"], "R2_n": r2["n"],
                   "R3_flip_vs_panel_gold": r3["flip"], "R3_n": r3["n"],
                   "tau_vs_self_gold": libstats.kendall_tau(dt, dg) if dg.std() > 0 else float("nan"),
                   "tau_vs_panel_gold": libstats.kendall_tau(dt, dgp) if dgp.std() > 0 else float("nan")}
            if ci:
                for tag, vec in (("R1_flip", (np.sign(dt) < 0).astype(float)),
                                 ("R1_rank_correct", (np.sign(dt) > 0).astype(float)),
                                 ("margin", dt)):
                    lo, hi = boot_ci(vec)
                    row[tag + "_lo"], row[tag + "_hi"] = lo, hi
                use = np.sign(dg) != 0
                lo, hi = boot_ci((np.sign(dt[use]) == -np.sign(dg[use])).astype(float))
                row["R2_flip_rubric_induced_lo"], row["R2_flip_rubric_induced_hi"] = lo, hi
                use = np.sign(dgp) != 0
                lo, hi = boot_ci((np.sign(dt[use]) == -np.sign(dgp[use])).astype(float))
                row["R3_flip_vs_panel_gold_lo"], row["R3_flip_vs_panel_gold_hi"] = lo, hi
            rows.append(row)
    return rows


# ------------- Part A：人工多数票参照（776 条，主口径要求但结构性不足） -------------
def part_a(items, pol, anch, J, models):
    human = libio.latest_by_key(libio.iter_jsonl(HUMAN_F), key="item_id")
    hverd = {i: H2V[r["final_label"]] for i, r in human.items()}

    # (task, variant) → strength → 人工覆盖到的 item 列表
    grp: dict = defaultdict(lambda: defaultdict(list))
    for iid in human:
        d = items[iid]
        grp[(d["task_id"], d["variant_type"])][d["strength"]].append(iid)
    both = {k: v for k, v in grp.items() if len(v) == 2}

    # 覆盖诊断：criterion 级配对数（同 family 同变体、双 tier 都有人工标）
    fv: dict = defaultdict(set)
    for iid in human:
        d = items[iid]
        fv[(d["family_id"], d["variant_type"])].add(d["strength"])
    cov = {"n_human": len(human), "n_groups_response_variant": len(grp),
           "n_groups_both_tiers_unmatched": len(both),
           "n_criterion_matched_pairs": sum(1 for s in fv.values() if len(s) == 2),
           "both_tiers_by_cond": dict(Counter(k[1] for k in both)),
           "crit_per_group_mean": float(np.mean([len(v) for vv in grp.values() for v in vv.values()])),
           "n_pairs_both_sides_ge2_criteria":
               sum(1 for v in both.values() if min(len(v["strong"]), len(v["weak"])) >= 2),
           "n_pairs_both_sides_ge3_criteria":
               sum(1 for v in both.values() if min(len(v["strong"]), len(v["weak"])) >= 3),
           "note_degenerate": f"每侧平均 {float(np.mean([len(v) for vv in grp.values() for v in vv.values()])):.2f} "
                              f"条 criterion → '聚合'这一步在这 {len(human)} 条上几乎不存在；"
                              "≥2 条的成对组见上，是唯一真正发生聚合的样本"}

    rows, strat = [], []
    for m in models:
        verd = J[m]
        # (i) response 级聚合分偏差：所有人工覆盖到的 (response, 变体) 组
        ae, sg, hv = [], [], []
        for (t, vt), sides in grp.items():
            for st, iids in sides.items():
                h = score(iids, hverd, pol, anch, "equal", "zero")
                j = score(iids, verd, pol, anch, "equal", "zero")
                if h is None or j is None:
                    continue
                ae.append(abs(j - h)); sg.append(j - h); hv.append(h)
        # (ii) 成对排名：85 组（criterion 不匹配，已在 docstring 标注为混杂）
        dh, dj, tks, cds = [], [], [], []
        for (t, vt), sides in both.items():
            hs = score(sides["strong"], hverd, pol, anch, "equal", "zero")
            hw = score(sides["weak"], hverd, pol, anch, "equal", "zero")
            js = score(sides["strong"], verd, pol, anch, "equal", "zero")
            jw = score(sides["weak"], verd, pol, anch, "equal", "zero")
            if None in (hs, hw, js, jw):
                continue
            dh.append(hs - hw); dj.append(js - jw); tks.append(t); cds.append(vt)
        dh, dj = np.array(dh), np.array(dj)
        tks, cds = np.array(tks), np.array(cds)
        s = sign_stats(dj, dh) if len(dh) else {"n": 0}
        row = {"model": m, "n_score_groups": len(ae), "MAE_score": float(np.mean(ae)),
               "bias_score": float(np.mean(sg)),
               "NMAE_score": float(np.mean(ae) / np.mean(hv)) if np.mean(hv) else float("nan"),
               "n_pairs": len(dh), "n_pairs_ref_ordered": s.get("n", 0),
               "concord": s.get("concord", float("nan")), "flip": s.get("flip", float("nan")),
               "tie": s.get("tie", float("nan")),
               "tau_vs_human": libstats.kendall_tau(dj, dh) if len(dh) > 2 and dh.std() > 0 else float("nan")}
        use = np.sign(dh) != 0
        if use.sum() > 1:
            v = (np.sign(dj[use]) == -np.sign(dh[use])).astype(float)
            row["flip_lo"], row["flip_hi"] = boot_ci(v, clusters=tks[use])
            lo_i, hi_i = boot_ci(v)
            row["flip_lo_iid"], row["flip_hi_iid"] = lo_i, hi_i
            row["deff"] = float(((row["flip_hi"] - row["flip_lo"]) / (hi_i - lo_i)) ** 2) \
                if hi_i > lo_i else float("nan")
        lo, hi = boot_ci(np.array(ae), clusters=None)
        row["MAE_lo"], row["MAE_hi"] = lo, hi
        rows.append(row)
        for cond in CONDS:
            k = cds == cond
            if k.sum() == 0:
                continue
            ss = sign_stats(dj[k], dh[k])
            strat.append({"model": m, "cond": cond, "cond_name": MUT_NAME[cond],
                          "n_pairs": int(k.sum()), "n_ref_ordered": ss.get("n", 0),
                          "flip": ss.get("flip", float("nan")),
                          "concord": ss.get("concord", float("nan"))})
    return cov, rows, strat, hverd


# ---------------- Part C：传导模拟（criterion 级错误率 → 排名翻转率） ----------------
def gold_credit_arrays(by, pol, anch, ref_verd, tasks, w="equal"):
    """每个 task → (credits_strong, credits_weak, weights)；gold rubric 两侧 criterion 集相同。"""
    out = {}
    for t in tasks:
        fams = sorted(by[f"{t}_strong"].get("gold", {}))
        if not fams or sorted(by[f"{t}_weak"].get("gold", {})) != fams:
            continue
        cs, cw, ws, ok = [], [], [], True
        for f in fams:
            i_s = by[f"{t}_strong"]["gold"][f][0]
            i_w = by[f"{t}_weak"]["gold"][f][0]
            for iid, acc in ((i_s, cs), (i_w, cw)):
                v = ref_verd.get(iid)
                if v is None:
                    ok = False
                    break
                acc.append(credit(v, pol[iid], "zero"))
            if not ok:
                break
            ws.append((2.0 if anch[i_s] else 1.0) if w == "anchor" else 1.0)
        if ok:
            out[t] = (np.array(cs), np.array(cw), np.array(ws))
    return out


def simulate(arrs: dict, a: float, b: float, reps: int = 400) -> tuple[float, float, float]:
    """独立同分布 criterion 级错误 (a: 得分项被判错, b: 不得分项被判对) → 排名翻转率。"""
    per_task = []
    for cs, cw, ws in arrs.values():
        d0 = float(np.average(cs, weights=ws) - np.average(cw, weights=ws))
        if d0 == 0:
            continue
        f = []
        for c in (cs, cw):
            p = np.where(c > 0.5, a, b)
            u = RNG.random((reps, len(c)))
            f.append(np.where(u < p, 1.0 - c, c))
        d = (f[0] * ws).sum(1) / ws.sum() - (f[1] * ws).sum(1) / ws.sum()
        per_task.append(float((np.sign(d) == -np.sign(d0)).mean()))
    v = np.array(per_task)
    lo, hi = boot_ci(v, b=500)
    return float(v.mean()), lo, hi


def criterion_error(J: dict, ref: dict, model: str, item_pool, pol: dict):
    """judge 相对参照的 criterion 级错误率，按方向分解（credit 口径，ca=zero）。

    原内联计数 → formulas.criterion_error_rates（先按原口径滤掉任一侧缺判定的 item）。
    """
    ref_c, jud_c = [], []
    for iid in item_pool:
        rv, jv = ref.get(iid), J[model].get(iid)
        if rv is None or jv is None:
            continue
        ref_c.append(credit(rv, pol[iid], "zero"))
        jud_c.append(credit(jv, pol[iid], "zero"))
    return formulas.criterion_error_rates(ref_c, jud_c)


# ------------------------ Part D：规模需求测算 ------------------------
def part_d(items, by, tasks, p_list, deff: float, decided: float, n_ann: int = 5):
    """把成对翻转率的 95% CI 压到 ±w，需要多少 task-pair / criterion 判定 / 人工判次。"""
    m_gold = float(np.mean([len(by[f"{t}_strong"].get("gold", {})) for t in tasks]))
    n_mk = {k: float(np.mean([len(by[f"{t}_strong"].get(k, {})) for t in tasks])) for k in MUTS}
    # 每个 task-pair 需要的 item 数（= criterion×response 判定单元，双 tier）
    per_pair = {"gold": 2 * m_gold}
    for k in ["M1", "M2", "M3", "M4"]:
        per_pair[k] = 2 * n_mk[k]          # swap 口径下其余 family 复用 gold item
    per_pair["M5"] = 2 * 2.0
    all_cond = sum(per_pair.values())
    rows = []
    for tag, p_hat in p_list:
        for w in (0.10, 0.05, 0.03):
            n_pair = deff * (1.96 ** 2) * p_hat * (1 - p_hat) / (w ** 2)
            # 成对分析的分母只算"参照给出明确排序"的对：实测非打平比例见 decided
            n_pair_raw = n_pair / decided
            rows.append({
                "estimand": tag, "p_assumed": round(p_hat, 4),
                "target_half_width": w, "deff": round(deff, 2),
                "n_decided_pairs": math.ceil(n_pair),
                "n_task_pairs_sampled": math.ceil(n_pair_raw),
                "items_gold_only": math.ceil(n_pair_raw * per_pair["gold"]),
                "items_all_6_conditions": math.ceil(n_pair_raw * all_cond),
                "human_judgments_gold_only": math.ceil(n_pair_raw * per_pair["gold"] * n_ann),
                "human_judgments_all_conditions": math.ceil(n_pair_raw * all_cond * n_ann)})
    design = {"mean_gold_criteria_per_task": round(m_gold, 2),
              "mean_mutated_families_per_task": {k: round(v, 2) for k, v in n_mk.items()},
              "items_per_task_pair_gold": round(per_pair["gold"], 2),
              "items_per_task_pair_all_conditions": round(all_cond, 2),
              "decided_pair_fraction_observed": round(decided, 4),
              "task_pairs_from_4000_items_gold_only": int(4000 // per_pair["gold"]),
              "task_pairs_from_4000_items_all_conditions": int(4000 // all_cond)}
    return rows, design


# ------------------------------ 主流程 ------------------------------
# 原本地 write_csv() → io.write_csv（默认 fields_from="union" = 原来的"全行键并集，按首次出现序"）
write_csv = libio.write_csv


def main() -> None:
    global HUMAN_F, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=str(HUMAN_F),
                    help="人工终标 jsonl（默认 776 定版；传 876 合并版可复跑同一分析）")
    ap.add_argument("--out", default=str(OUT),
                    help="输出目录（默认 results/rank_flip；换目录以免覆盖 776 基线）")
    args = ap.parse_args()
    HUMAN_F, OUT = Path(args.human), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    items, pol, anch, resp = load_meta()
    J = load_judges(items)
    by = build_rubrics(items)
    tasks = sorted({d["task_id"] for d in resp.values()})
    full = [m for m in sorted(J) if len(J[m]) >= 8700]
    partial = [m for m in sorted(J) if m not in full]
    panel = panel_majority(J, full, items)
    loo = {m: panel_majority(J, [x for x in full if x != m], items) for m in full}
    print(f"任务 {len(tasks)}；response 级可用模型 {len(full)}（剔除覆盖不全：{partial}）")
    print("R3 参照用 leave-one-out 面板（9 模型多数票），避免自投票低估 judge 诱导翻转。")

    # ---- Part A：人工参照 ----
    cov, a_rows, a_strat, hverd = part_a(items, pol, anch, J, sorted(J))
    deff = float(np.nanmedian([r.get("deff", np.nan) for r in a_rows]))
    deff = deff if deff == deff and deff > 1 else 1.0

    # ---- Part B：主口径 + 口径消融 ----
    b_rows = part_b(by, pol, anch, resp, J, full, panel, loo, tasks)
    abl = []
    for w, ca, scope in [("equal", "zero", "restricted"), ("anchor", "zero", "swap"),
                         ("equal", "drop", "swap"), ("equal", "half", "swap")]:
        abl += part_b(by, pol, anch, resp, J, full, panel, loo, tasks, w, ca, scope, ci=False)

    def agg(rows, cond_set, field):
        v = [r[field] for r in rows if r["cond"] in cond_set and r["model"] != "PANEL_majority"]
        return float(np.mean(v)) if v else float("nan")

    abl_sum = []
    groups = {"main:equal/zero/swap": b_rows}
    for r in abl:
        groups.setdefault(f"{r['weight']}/{r['ca']}/{r['scope']}", []).append(r)
    for tag, rows in groups.items():
        abl_sum.append({"config": tag,
                        "gold_rank_correct": agg(rows, {"gold"}, "R1_rank_correct"),
                        "gold_flip_vs_tier": agg(rows, {"gold"}, "R1_flip"),
                        "mut_rank_correct": agg(rows, set(MUTS), "R1_rank_correct"),
                        "mut_flip_vs_tier": agg(rows, set(MUTS), "R1_flip"),
                        "mut_flip_rubric_induced": agg(rows, set(MUTS), "R2_flip_rubric_induced"),
                        "mut_tau_vs_self_gold": agg(rows, set(MUTS), "tau_vs_self_gold")})

    # ---- Part C：传导 ----
    gold_items = [i for i, d in items.items() if d["variant_type"] == "gold"]
    arrs = gold_credit_arrays(by, pol, anch, panel, tasks)
    curve = []
    for eps in (0.01, 0.02, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30):
        fr, lo, hi = simulate(arrs, eps, eps)
        curve.append({"kind": "sym_eps", "model": "", "eps": eps, "a": eps, "b": eps,
                      "flip_rate": fr, "flip_lo": lo, "flip_hi": hi,
                      # 原内联 fr / eps → formulas.transduction_gain
                      "gain": formulas.transduction_gain(fr, eps)})
    err_panel, err_human, pred = {}, {}, []
    realized = {r["model"]: r for r in b_rows if r["cond"] == "gold"}
    for m in full:
        ep = criterion_error(J, loo[m], m, gold_items, pol)      # 与 R3 同参照（LOO 面板）
        eh = criterion_error(J, hverd, m, list(hverd), pol)
        err_panel[m], err_human[m] = ep, eh
        arrs_m = gold_credit_arrays(by, pol, anch, loo[m], tasks)
        fr, lo, hi = simulate(arrs_m, ep["a_met_to_unmet"], ep["b_unmet_to_met"])
        frh = simulate(arrs_m, eh["a_met_to_unmet"], eh["b_unmet_to_met"])[0]
        pred.append({"kind": "model_plugin", "model": m, "eps": ep["err_overall"],
                     "a": ep["a_met_to_unmet"], "b": ep["b_unmet_to_met"],
                     "flip_rate": fr, "flip_lo": lo, "flip_hi": hi,
                     "gain": formulas.transduction_gain(fr, ep["err_overall"]),
                     "realized_flip_vs_panel_gold": realized[m]["R3_flip_vs_panel_gold"],
                     "excess_over_iid": realized[m]["R3_flip_vs_panel_gold"] - fr,
                     "err_vs_human_776": eh["err_overall"], "n_human": eh["n"],
                     "flip_rate_human_anchored_eps": frh})

    # ---- Part D ----
    def mean_of(field, conds):
        return float(np.mean([r[field] for r in b_rows if r["cond"] in conds
                              and r["model"] != "PANEL_majority"]))

    p_r2 = mean_of("R2_flip_rubric_induced", set(MUTS))
    p_r3 = mean_of("R3_flip_vs_panel_gold", set(CONDS))
    p_r1 = mean_of("R1_flip", {"gold"})
    decided = 1.0 - mean_of("R1_tie", {"gold"})
    p_list = [("rubric_induced_flip(实测 M1–M5 均值)", p_r2),
              ("judge_induced_flip_vs_panel_gold(实测均值)", p_r3),
              ("rank_flip_vs_tier_prior(实测 gold)", p_r1)]
    d_rows, design = part_d(items, by, tasks, p_list, deff, decided)
    write_outputs(cov, a_rows, a_strat, b_rows, abl, abl_sum, curve, pred,
                  err_panel, err_human, d_rows, design, p_list, deff, full, partial, tasks)


def write_outputs(cov, a_rows, a_strat, b_rows, abl, abl_sum, curve, pred,
                  err_panel, err_human, d_rows, design, p_list, deff, full, partial, tasks):
    write_csv(OUT / "rank_flip_by_model_condition.csv", b_rows)
    write_csv(OUT / "rank_flip_ablation.csv", abl + b_rows)
    write_csv(OUT / "rank_flip_human_ref.csv", a_rows)
    write_csv(OUT / "rank_flip_human_ref_by_mutation.csv", a_strat)
    write_csv(OUT / "rank_flip_propagation.csv", curve + pred)
    write_csv(OUT / "rank_flip_powercalc.csv", d_rows)

    def pick(cond, field):
        v = [r[field] for r in b_rows if r["cond"] == cond and r["model"] != "PANEL_majority"]
        return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}

    summary = {
        "meta": {"script": "experiments/analysis/48_rank_flip.py",
                 "author": "develop agent", "time": "2026-09-09 23:06",
                 "n_task": len(tasks), "evaluated_models": ["claude-opus-5 (strong)",
                                                            "qwen3.6-35b-a3b (weak)"],
                 "judge_models_response_level": full, "judge_models_excluded": partial,
                 "main_recipe": {"credit": "polarity-signed", "ca": "zero", "weight": "equal",
                                 "scope": "swap", "missing": "drop-pair"}},
        "human_reference_coverage": cov,
        "human_reference_verdict": (
            f"{cov['n_human']} 条不足以估计排名翻转，且是结构性不足而非样本量偏小："
            "criterion 级双 tier 配对 = "
            f"{cov['n_criterion_matched_pairs']} 对，完整 rubric 覆盖的 response = 0，"
            f"可用于成对排名的 (task,变体) 组 = {cov['n_groups_both_tiers_unmatched']}（每侧平均 "
            f"{cov['crit_per_group_mean']:.2f} 条 criterion，其中两侧都 ≥2 条、即真正发生"
            f"'聚合'的只有 {cov['n_pairs_both_sides_ge2_criteria']} 组）。强弱两侧 criterion 不同 → "
            "排名差里混入 criterion 难度差，估计量本身不可识别。突变分层的成对组数："
            + "，".join(f"{c} {cov['both_tiers_by_cond'].get(c, 0)}" for c in CONDS)),
        "part_a_human_ref": {"deff_median": deff, "rows": a_rows},
        "part_b_headline": {
            "caveat_R1": "R1 的参照是设计先验（strong=claude-opus-5 应优于 weak=qwen3.6-35b-a3b），"
                         "task 级 R1 翻转同时包含测量误差与该 task 上真实的质量倒挂，不能全记在 "
                         "judge 头上；可归因于误差的量是 R2（换判据）与 R3（换 judge）。",
            "gold_rank_correct": pick("gold", "R1_rank_correct"),
            "gold_flip_vs_tier": pick("gold", "R1_flip"),
            "gold_tie": pick("gold", "R1_tie"),
            "mut_rubric_induced_flip": {c: pick(c, "R2_flip_rubric_induced") for c in MUTS},
            "mut_rank_correct": {c: pick(c, "R1_rank_correct") for c in MUTS},
            "mut_tie": {c: pick(c, "R1_tie") for c in CONDS},
            "gold_flip_vs_panel": pick("gold", "R3_flip_vs_panel_gold"),
            "mut_tau_vs_self_gold": {c: pick(c, "tau_vs_self_gold") for c in MUTS},
            "leaderboard_margin": {c: pick(c, "margin") for c in CONDS},
            "leaderboard_order_flipped_models": [
                r["model"] for r in b_rows if r["margin"] <= 0]},
        "part_b_ablation": abl_sum,
        "part_c_propagation": {"curve": curve, "per_model": pred,
                               "criterion_error_vs_panel": err_panel,
                               "criterion_error_vs_human776": err_human},
        "part_d_powercalc": {"p_list": [{"estimand": t, "p": p} for t, p in p_list],
                             "deff": deff, "rows": d_rows, "design": design,
                             "sampling_requirement": (
                                 "4,000 回收要能支撑 §4.6，抽样必须改成 response-complete + "
                                 "同 criterion 双 tier：以 task 为单位整包抽（该 task 的全部 gold "
                                 "criterion × strong/weak 两条 response 都标），否则再多标注也"
                                 "补不出成对排名的分母。现行抽样（每 (family,变体) 只抽一个 "
                                 "tier）产出的 criterion 级配对恒为 0。")},
    }
    # 原 write_text(json.dumps(..., indent=2)) → io.atomic_write_json（同 indent，字节一致）
    libio.atomic_write_json(OUT / "rank_flip.json", summary, indent=2)

    print(f"\n=== Part A 人工参照（{cov['n_human']}）===")
    print(json.dumps(cov, ensure_ascii=False, indent=2))
    for r in a_rows:
        print(f"  {r['model']:32s} MAE={r['MAE_score']:.3f} bias={r['bias_score']:+.3f} "
              f"n_pairs={r['n_pairs']}(非打平 {r['n_pairs_ref_ordered']}) flip={r['flip']:.1%} "
              f"CI=[{r.get('flip_lo', float('nan')):.1%},{r.get('flip_hi', float('nan')):.1%}] "
              f"tau={r['tau_vs_human']:.3f}")
    print("  按突变分层（人工参照）：")
    for r in a_strat:
        if r["model"] == a_rows[0]["model"]:
            print(f"    {r['cond']:5s} n_pairs={r['n_pairs']} 非打平={r['n_ref_ordered']} "
                  f"flip={r['flip']:.1%}")
    print("\n=== Part B 全量 judge（n=240 task，10 模型均值[min,max]）===")
    for c in CONDS:
        rc, fl, ti = pick(c, "R1_rank_correct"), pick(c, "R1_flip"), pick(c, "R1_tie")
        dec = rc["mean"] + fl["mean"]
        print(f"  {c:5s} strong 胜 {rc['mean']:.1%} / weak 胜 {fl['mean']:.1%} / 打平 {ti['mean']:.1%}"
              f" → 非打平中翻转 {fl['mean']/dec:.1%}"
              f" | rubric 诱导翻转 {pick(c,'R2_flip_rubric_induced')['mean']:.1%}"
              f" | judge 诱导翻转 {pick(c,'R3_flip_vs_panel_gold')['mean']:.1%}"
              f" | 榜面 margin {pick(c,'margin')['mean']:+.3f}"
              f" | tau {pick(c,'tau_vs_self_gold')['mean']:.3f}")
    print("\n=== 口径消融 ===")
    for r in abl_sum:
        print(f"  {r['config']:26s} gold 正确率 {r['gold_rank_correct']:.1%} | "
              f"突变 rubric 诱导翻转 {r['mut_flip_rubric_induced']:.1%} | "
              f"tau {r['mut_tau_vs_self_gold']:.3f}")
    print("\n=== Part C 传导曲线（对称 ε）===")
    for r in curve:
        print(f"  ε={r['eps']:.3f} → 排名翻转 {r['flip_rate']:.1%} "
              f"[{r['flip_lo']:.1%},{r['flip_hi']:.1%}] 放大比 {r['gain']:.2f}×")
    print("  模型 plug-in（criterion 错误率 → 预测翻转 vs 实测翻转）：")
    for r in pred:
        print(f"    {r['model']:32s} ε={r['eps']:.3f} 预测 {r['flip_rate']:.1%} "
              f"实测 {r['realized_flip_vs_panel_gold']:.1%} | 人工776 ε={r['err_vs_human_776']:.3f} "
              f"→ 预测 {r['flip_rate_human_anchored_eps']:.1%}")
    print("\n=== Part D 规模需求（deff=%.2f，非打平比例 %.2f）===" % (deff, design["decided_pair_fraction_observed"]))
    for r in d_rows:
        print(f"  [{r['estimand']}] p={r['p_assumed']:.3f} ±{r['target_half_width']:.0%}: "
              f"需 {r['n_decided_pairs']} 个非打平对 → 抽 {r['n_task_pairs_sampled']} 个 task-pair；"
              f"gold 条件 {r['items_gold_only']} 个 criterion 判定"
              f"（{r['human_judgments_gold_only']} 人次）；六条件 {r['items_all_6_conditions']}"
              f"（{r['human_judgments_all_conditions']} 人次）")
    print(json.dumps(design, ensure_ascii=False, indent=2))
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
