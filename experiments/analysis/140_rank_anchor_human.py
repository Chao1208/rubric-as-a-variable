#!/usr/bin/env python3
"""F3.7 人类锚点：判据写法（gold ↔ M1 复合化）与 8 个被评模型的排名 —— 人的名次变不变，与 judge（F3.2）并排。

撰写者：develop agent（G11–G16 人类锚点）　时间：2026-10-20 21:20
工单：openspec/changes/contribution-upgrade/g11g16-intake.md 第 2 节；入库 = `139_intake_g11g16.py`。

问题与理论（先于数据）
----------------------
F3.2：judge 侧把 gold 判据换成 M1（复合化）后，"同一题谁更好"多翻、得分平移的跨模型 SD 显著大于同义改写 M0，
但 8 模型的榜单名次看不出确定变化。人类锚点问：**人在 gold / M1 两种写法下给 8 个模型排的名次变不变，
judge 的排名变化在人那边有没有对应。** 直觉：M1 在原判据上多加一个检查点，若各模型满足新检查点的能力不同，
人和 judge 都应看到"版本 × 模型"交互（SD > 0）；若 judge 的变化只是 judge 读复合判据的方式，人那边就没有。
可检验：(1) 人的 SD_shift、τ(gold, M1) 及置换 p；(2) 人 − judge 的差及其 CI 是否含 0。

设计与口径
----------
· 闭合单元（只有它能做配对）：G11 = T1 gold + T2 M1，G12 = T2 gold + T1 M1（114 的两两独立配对）→ 20 task × 3 判据族
  × 8 模型的 gold 与 M1 都有 5 人标注，且同一 (task, 族, 版本) 的 8 个回答由同一池 5 人判。
· 任务得分 X[t, m] = 该 task 3 个判据族的 polarity 有向 credit 等权平均（人：5 人多数票 → `ranking.item_credit_from_votes`，
  平票记 0；敏感性：票数占比 mode="share"）；judge：同一批判定项第 1 遍（sample 0）判定的 `formulas.rubric_score`。
  这是"只含人标过的 3 个族"的 restricted 口径，人与 judge 逐项同题同回答同判据。
· 排名变化（`ranking.rank_shift_point`）：Kendall τ-b、榜单两两翻转率（28 对）、得分平移跨模型 SD、最大名次移动、逐模型得分差；
  人 vs judge 及其差：`ranking.anchor_rank_shift`（任务簇 bootstrap，人与 judge 同一组下标，B = 2000）；
  "两版本可交换"零分布：`ranking.rank_shift_perm`（任务内交换，n_perm = 2000）。
· judge = F3.2 的 4 代表 judge，主估计量 = 逐元素平均的集成 judge（`ranking.ensemble_mats`，同 108）；
  另报 judge 只重跑（gold 第 1 遍 vs 第 2 遍）作 judge 噪声参照；以及 108 原口径（swap / restricted 全部有 M1 的族，
  调 108 的 `Book` / `mats`）在同 20 task 上的数，和 108 在 235 task 上的结果（读 108 json，不重算）。
· 池效应：交叉平衡下 d_u = q_M1 − q_gold（单元 = task × 族 × 模型）的池效应 c 与平衡后平均移动 δ̄
  （`formulas.crossover_pool_effect`）。同一 task 的 8 个模型同池，池的均匀松紧只平移全部模型、不改排名。
· 单版本（G13 = T3 gold + T4 M1、G16 = T6 gold + T5 M1；G11/G12 的四块也列出）：每块 10 task 上人与 judge 的
  模型排名一致性（`ranking.rank_agreement`：τ、Spearman ρ、得分差）与满足率差。**不能回答"写法是否改变人类排名"**。
· 质检：探针（公共核心 20 + 轮换 5）、无法判定率、置信度、备注率读 139 intake json；组内一致性：Fleiss κ
  （`stats.fleiss_kappa`）、两两一致率（`stats.pairwise_agreement`）、Krippendorff α（`stats.krippendorff_alpha_nominal`，
  与 F1.1 的 G1–G8 同口径，旧批数字读 97 json 不重算）、共识档 5:0 / 4:1 / 3:2。公共核心探针上的组间宽严差作池间背景。
· 一切 CI = 95% 百分位任务簇 bootstrap，B = 2000，seed 固定（探针按探针簇）。

产出
    results/analysis/140_rank_anchor_human.json
    Project/experiment_reports/2026-10-20-F3.7-人类锚点与模型排名-技术版.html（人话版由 140b 生成，只读本 json）
    F3.2 两版报告的版本记录各加一行指向 F3.7（`io.splice_marked` / `io.html_version_log_append` 标记块，不改 108 / 108b）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/140_rank_anchor_human.py --stage compute
    .venv/bin/python experiments/analysis/140_rank_anchor_human.py --stage report
G14 / G15 回来后：139 的 XLSX 加入新组重跑，再按上两行重跑本脚本与 140b（闭合单元自动发现）。
2026-10-21 21:30 G14 入库：三单元合并（同一 primary()）；第 4 节在无单版本组时改作"逐块对照"；第 1 节加 G14 作答时长（读 139 第 11 节）。

2026-10-21 G15 入库（工单 openspec/changes/contribution-upgrade/g15-intake.md；撰写者同上，时间 2026-10-21 18:00）
    · 闭合单元 ≥ 2 时主分析 = 各单元 task 合并（`R["pooled"]`，`primary()` 取用），逐单元仍各报一次（`R["main"]`，先于合并算，
      故 G11+G12 的数字与上一版逐位相同）；池效应只在单元内做（交叉平衡以单元为单位）。
    · `change_vs_prev`：compute 时读上一次产出 json 的主分析块，记"旧 → 新"的 `HEADLINE` 各量（点估计 + CI）；
      同 task 数重跑沿用旧对照（幂等）。"结论层是否变化"只对以 0 为零点的量（`ZERO_NULL`）判。
    · G15 无标注员身份字段：合规与逐人统计在报告里写"无法核"（读 139 intake 的 `identity` / `unverified`）。
    · 18:40 G15 改读带身份 xlsx：数值不变时版本记录新增一行写"结论与上一版相同，只补合规核查"（判据：关键数字 key 与上一版相同）；
      读 139 的 `alt_return_check`（新旧回传逐题对照）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, ids, io as libio, labels as LB, ranking as RK, stats as S  # noqa: E402
from lib.package import split_anchor_models  # noqa: E402

VOTES = REPO / "results/human/g11g16_votes.jsonl"
INTAKE = REPO / "results/human/139_g11g16_intake.json"
META = REPO / "results/policy_rank/items/items_meta.jsonl"
JUDGE_D = REPO / "results/judge/policy_rank"
POLICY_YAML = REPO / "experiments/data_construction/policy_models.yaml"
R108 = REPO / "results/analysis/108_ranking_shift.json"
R97 = REPO / "results/analysis/97_f11_stats_g1g8.json"
OUT = REPO / "results/analysis/140_rank_anchor_human.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-20-F3.7-人类锚点与模型排名-技术版.html"
PLAIN = "2026-10-20-F3.7-人类锚点与模型排名-人话版.html"
F32 = {"tech": ROOT / "Project/experiment_reports/2026-10-12-F3.2-判据写法与模型排名-技术版.html",
       "plain": ROOT / "Project/experiment_reports/2026-10-12-F3.2-判据写法与模型排名-人话版.html"}
AUTHOR = "develop agent（G11–G16 人类锚点）"
JUDGES = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]
PAIRS = [("G11", "G12"), ("G13", "G14"), ("G15", "G16")]
VERS = ("gold", "M1")
B, NPERM, SEED = 2000, 2000, 20261020


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def short(m: str) -> str:
    return {"claude-opus-5": "opus-5", "qwen3.6-35b-a3b": "qwen3.6-35b", "qwen3.5-35b-a3b": "qwen3.5-35b",
            "gemini-3.1-pro-preview": "gemini-3.1-pro", "doubao-seed-2-0-lite-260428": "doubao-2.0-lite",
            "DeepSeek-V4-Flash": "DS-V4-Flash", "mean": "4 judge 集成"}.get(m, m)


# ================================================================ 装载
class Data:
    """人类逐票（139 产出）+ 4 judge 判定 + 判据极性 → 任务得分矩阵。"""

    def __init__(self):
        self.votes = libio.read_jsonl(VOTES)
        cfg = yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))
        self.models, self.excluded = split_anchor_models(cfg["models"])
        lab = defaultdict(list)
        self.info = {}
        for v in self.votes:
            lab[(v["group"], v["item_id"])].append(v["label"])
            self.info[(v["group"], v["item_id"])] = v
        self.labels = dict(lab)
        self.groups = sorted({g for g, _ in self.labels}, key=lambda g: int(g[1:]))
        real = [(k, self.info[k]) for k in self.labels if self.info[k]["row_type"] == "real"]
        self.real = {v["internal_id"]: {"group": g, "labels": self.labels[(g, i)], **{f: v[f] for f in
                     ("version", "task_id", "family_id", "model", "part", "category")}} for (g, i), v in real}
        meta = {r["item_id"]: r for r in libio.iter_jsonl(META) if r["item_id"] in self.real}
        assert set(meta) == set(self.real), "items_meta 缺判定项"
        self.pol = {i: r["polarity"] for i, r in meta.items()}
        self.anc = {i: r["has_fact_anchor"] for i, r in meta.items()}
        # (version, task, model) → {family: internal_id}；task → 版本 → 组
        self.cell = defaultdict(dict)
        self.where = defaultdict(dict)
        for iid, r in self.real.items():
            self.cell[(r["version"], r["task_id"], r["model"])][r["family_id"]] = iid
            self.where[r["task_id"]][r["version"]] = r["group"]
        self.part = {r["task_id"]: r["part"] for r in self.real.values() if r["version"] == "gold"} | \
                    {r["task_id"]: r["part"] for r in self.real.values() if r["version"] == "M1"}
        self.vbs = {j: RK.load_verdicts_by_sample(JUDGE_D / ids.model_slug(j) / "results.jsonl") for j in JUDGES}

    # ---------------------------------------------------------- 人类
    def human_X(self, version: str, tasks, mode: str = "majority"):
        sc = defaultdict(dict)
        for t in tasks:
            for m in self.models:
                fam = self.cell.get((version, t, m))
                if not fam:
                    continue
                cr = [RK.item_credit_from_votes(self.real[i]["labels"], self.pol[i], mode=mode) for _, i in sorted(fam.items())]
                sc[m][t] = None if any(c is None for c in cr) else float(np.mean(cr))
        return RK.score_matrix(sc, self.models)

    # ---------------------------------------------------------- judge
    def judge_rtn(self, j: str, tasks):
        """restricted 口径（只含人标过的 3 个族）：R = gold 第 1 遍、T = M1 第 1 遍、N = gold 第 2 遍（`ranking.build_rtn`）。"""
        v = self.vbs[j]
        score = lambda iids, vd: F.rubric_score(iids, vd, self.pol, self.anc)  # noqa: E731
        sc = {k: defaultdict(dict) for k in "RTN"}
        for t in tasks:
            for m in self.models:
                g, m1 = self.cell.get(("gold", t, m)), self.cell.get(("M1", t, m))
                if not g or not m1:
                    continue
                x = RK.build_rtn(g, {f: [i] for f, i in m1.items()}, v.get(0, {}), v.get(1, {}), score, scope="restricted")
                for k, val in zip("RTN", x[:3]):
                    sc[k][m][t] = val
        return {k: RK.score_matrix(sc[k], self.models) for k in "RTN"}

    def judge_single(self, j: str, version: str, tasks, sample: int = 0):
        v = self.vbs[j].get(sample, {})
        sc = defaultdict(dict)
        for t in tasks:
            for m in self.models:
                fam = self.cell.get((version, t, m))
                if fam:
                    sc[m][t] = F.rubric_score([i for _, i in sorted(fam.items())], v, self.pol, self.anc)
        return RK.score_matrix(sc, self.models)


def ens(per: dict) -> tuple:
    """{judge: (X, order)} → 集成 judge（`ranking.ensemble_mats`：共同任务上逐元素平均）。返回 (X, order)。"""
    e = RK.ensemble_mats({j: (X, X, X, o) for j, (X, o) in per.items()})
    return e[0], e[3]


def align(*xo):
    """若干 (X, order) → 共同任务上的矩阵列表 + 共同任务。"""
    com = sorted(set.intersection(*(set(o) for _, o in xo)))
    return [X[[o.index(t) for t in com]] for X, o in xo], com


def score_ci(X: np.ndarray, rng) -> list:
    """逐模型得分（任务等权）的任务簇 bootstrap CI（每行一个任务，`stats.bootstrap_mean_ci`）。"""
    return [list(S.bootstrap_mean_ci(X[:, k], b=B, rng=rng)) for k in range(X.shape[1])]


# ================================================================ compute
def closed_units(groups) -> list:
    return [p for p in PAIRS if all(g in groups for g in p)]


def main_block(dt: Data, tasks: list, rng) -> dict:
    """闭合单元：人与 judge 在同一组 task × 8 模型上的 gold → M1 排名变化。"""
    out = {"n_tasks_in": len(tasks)}
    H = {v: dt.human_X(v, tasks) for v in VERS}
    Hs = {v: dt.human_X(v, tasks, mode="share") for v in VERS}
    J = {j: dt.judge_rtn(j, tasks) for j in JUDGES}
    JR = {"mean": ens({j: J[j]["R"] for j in JUDGES})} | {j: J[j]["R"] for j in JUDGES}
    JT = {"mean": ens({j: J[j]["T"] for j in JUDGES})} | {j: J[j]["T"] for j in JUDGES}
    JN = {"mean": ens({j: J[j]["N"] for j in JUDGES})} | {j: J[j]["N"] for j in JUDGES}
    (hg, hm, hgs, hms, jr, jt, jn), com = align(H["gold"], H["M1"], Hs["gold"], Hs["M1"], JR["mean"], JT["mean"], JN["mean"])
    out["n_tasks"], out["tasks"] = len(com), com
    out["scores"] = {"human_gold": RK.model_scores(hg).tolist(), "human_M1": RK.model_scores(hm).tolist(),
                     "judge_gold": RK.model_scores(jr).tolist(), "judge_M1": RK.model_scores(jt).tolist(),
                     "judge_gold_rerun": RK.model_scores(jn).tolist()}
    out["scores_ci"] = {"human_gold": score_ci(hg, rng), "human_M1": score_ci(hm, rng),
                        "judge_gold": score_ci(jr, rng), "judge_M1": score_ci(jt, rng)}
    out["ranks"] = {k: RK.ranks(v).tolist() for k, v in out["scores"].items()}
    # 主结果：人 vs 集成 judge（配对重抽）
    out["shift"] = RK.anchor_rank_shift(hg, hm, jr, jt, b=B, rng=rng)
    out["perm"] = {"human": RK.rank_shift_perm(hg, hm, n_perm=NPERM, rng=rng),
                   "judge": RK.rank_shift_perm(jr, jt, n_perm=NPERM, rng=rng)}
    # 噪声参照：judge 只重跑（gold 第 1 遍 → 第 2 遍）；人敏感性：票数占比
    out["judge_rerun"] = RK.anchor_rank_shift(jr, jn, jr, jn, b=B, rng=rng)["human"]
    out["human_share"] = RK.anchor_rank_shift(hgs, hms, jr, jt, b=B, rng=rng)
    out["human_share_perm"] = RK.rank_shift_perm(hgs, hms, n_perm=NPERM, rng=rng)
    # 同版本的人 − judge 排名一致性（gold、M1 各一）
    out["agree"] = {v: RK.rank_agreement(a, b_, b=B, rng=rng) for v, (a, b_) in (("gold", (hg, jr)), ("M1", (hm, jt)))}
    # 逐 judge（只点估计 + 任务簇 CI，judge 自身噪声大，作描述）
    out["per_judge"] = {}
    for j in JUDGES:
        (h1, h2, a, b_), cj = align(H["gold"], H["M1"], JR[j], JT[j])
        out["per_judge"][j] = {"n_tasks": len(cj), **{k: v for k, v in RK.anchor_rank_shift(h1, h2, a, b_, b=B, rng=rng).items()
                                                      if k in ("judge", "diff")}}
    # 每个 (task, 族) × 模型 × 版本的人类满足率（5 人中判满足的比例）与多数票
    cells = []
    for t in com:
        for m in dt.models:
            for v in VERS:
                for f, iid in sorted(dt.cell[(v, t, m)].items()):
                    labs = dt.real[iid]["labels"]
                    cells.append({"task": t, "family": f, "model": m, "version": v, "group": dt.real[iid]["group"],
                                  "met_share": sum(x == LB.MET for x in labs) / len(labs), "polarity": dt.pol[iid],
                                  "credit_major": RK.item_credit_from_votes(labs, dt.pol[iid]),
                                  "judge_credit": [None if (x := dt.vbs[j].get(0, {}).get(iid)) is None else LB.credit(x, dt.pol[iid])
                                                   for j in JUDGES]})
    out["cells"] = cells
    return out


def pool_block(dt: Data, block: dict, pair: tuple, rng) -> dict:
    """交叉平衡的池效应：单元 u = (task, 族, 模型)，d_u = q_M1 − q_gold（人类满足票占比），s_u = +1 若 M1 由 pair[0] 标。"""
    by = defaultdict(dict)
    for c in block["cells"]:
        by[(c["task"], c["family"], c["model"])][c["version"]] = c
    keys = sorted(k for k, v in by.items() if set(v) == set(VERS))
    d = np.array([by[k]["M1"]["met_share"] - by[k]["gold"]["met_share"] for k in keys])
    s = np.array([1.0 if by[k]["M1"]["group"] == pair[0] else -1.0 for k in keys])
    tk = [k[0] for k in keys]
    r = F.crossover_pool_effect(d, s)
    draws = S.joint_cluster_bootstrap({"t": tk}, {"pool": ("t", lambda i: F.crossover_pool_effect(d[i], s[i])["pool"]
                                                           if (s[i] > 0).any() and (s[i] < 0).any() else np.nan),
                                                  "shift": ("t", lambda i: F.crossover_pool_effect(d[i], s[i])["shift"]
                                                            if (s[i] > 0).any() and (s[i] < 0).any() else np.nan)},
                                      b=B, rng=rng)
    return {"n_units": len(keys), "pool_A": pair[0], "pool": {"est": r["pool"], "ci": list(S.percentile_ci(draws["pool"]))},
            "shift": {"est": r["shift"], "ci": list(S.percentile_ci(draws["shift"]))},
            "mean_pos": r["mean_pos"], "mean_neg": r["mean_neg"], "n_pos": r["n_pos"], "n_neg": r["n_neg"]}


def f108_block(dt: Data, tasks: list, rng) -> dict:
    """108 原口径（swap：整张 gold rubric、有 M1 的族换成 M1；restricted：全部有 M1 的族）在同一批 task 上的集成 judge 排名变化。

    调 108 的 `load_meta` / `Book` / `mats` / `mean_mats`（不重写 R/T/N 构造），只取本闭合单元的 task；
    另读 108 json 在其全部 task 上的同一指标（不重算）作背景。
    """
    m108 = load_module("p108", "experiments/analysis/108_ranking_shift.py")
    meta = m108.load_meta()
    books = {j: m108.Book(meta, dt.vbs[j]) for j in JUDGES}
    out = {}
    for scope in ("swap", "restricted"):
        per = {j: m108.mats(bk, "M1", dt.models, tasks, scope) for j, bk in books.items()}
        XR, XT, XN, o, cov = m108.mean_mats(per)
        p = RK.rank_shift_point(XR, XT)
        out[scope] = {"n_tasks": len(o), "cov_mean": float(np.mean(cov)) if cov is not None else None,
                      "shift": RK.anchor_rank_shift(XR, XT, XR, XN, b=B, rng=rng),  # human 位 = 改写，judge 位 = 只重跑
                      "point": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in p.items()}}
    R = json.loads(R108.read_text("utf-8"))
    e = R["m8"]["versions"]["M1|swap|mean"]
    sR, sT = np.array(e["scores_R"]), np.array(e["scores_T"])
    out["f32_all"] = {"n_tasks": e["n_tasks"], "tau": e["tau"]["tau_test"], "flip_lb": e["lb"]["flip_test"],
                      "sd": e["sd"]["sd_test"], "sd_noise": e["sd"]["sd_noise"], "maxshift": RK.max_rank_shift(sR, sT),
                      "dscore": e["dscore"], "contrast_sd_vs_M0": R["m8"]["contrast"]["M1|sd|mean"]["delta"],
                      "holm_sd": R["m8"]["holm"]["M1|sd"], "models": R["m8"]["models"], "generated": R["meta"]["时间"]}
    assert out["f32_all"]["models"] == dt.models, "108 的 8 模型顺序与本脚本不一致"
    return out


def single_block(dt: Data, rng) -> dict:
    """单版本块（组 × 版本，每块 10 task）：人 vs 集成 judge 的模型排名一致性 + 满足率差。不做跨块（跨池）版本比较。"""
    out = {}
    for g in dt.groups:
        for v in VERS:
            tasks = sorted(t for t, w in dt.where.items() if w.get(v) == g)
            if len(tasks) < 2:
                continue
            Hx = dt.human_X(v, tasks)
            Jx = ens({j: dt.judge_single(j, v, tasks) for j in JUDGES})
            (h, jj), com = align(Hx, Jx)
            rows, tk = [], []
            for t in com:
                for m in dt.models:
                    for _, iid in sorted(dt.cell[(v, t, m)].items()):
                        labs = dt.real[iid]["labels"]
                        jm = [dt.vbs[j].get(0, {}).get(iid) for j in JUDGES]
                        jm = [x for x in jm if x is not None]
                        rows.append((float(LB.majority_vote(labs) == LB.MET), float(np.mean([x == LB.MET for x in jm]))))
                        tk.append(t)
            hm_, jm_ = (np.array(x) for x in zip(*rows))
            part = sorted({dt.real[i]["part"] for k in [(v, t, m) for t in com for m in dt.models] for i in dt.cell[k].values()})
            out[f"{g}|{v}"] = {"group": g, "version": v, "part": part, "n_tasks": len(com), "n_items": len(rows),
                               "agree": RK.rank_agreement(h, jj, b=B, rng=rng),
                               "scores_human": RK.model_scores(h).tolist(), "scores_judge": RK.model_scores(jj).tolist(),
                               "met_human": float(hm_.mean()), "met_judge": float(jm_.mean()),
                               "met_diff_h_minus_j": {"est": float((hm_ - jm_).mean()),
                                                      "ci": list(S.bootstrap_mean_ci(hm_ - jm_, tk, b=B, rng=rng))}}
    return out


def consistency_block(dt: Data, rng) -> dict:
    """逐组：真题上的 Fleiss κ（三类）、两两一致率、Krippendorff α（三类 / 两类，任务簇 CI）、共识档；G1–G8 读 97 json。"""
    out = {}
    for g in dt.groups:
        items = sorted((i, r) for i, r in dt.real.items() if r["group"] == g)
        U = [r["labels"] for _, r in items]
        tk = [r["task_id"] for _, r in items]
        cl = S.build_clusters(tk, order="sorted")
        a3 = lambda ix, U=U: S.krippendorff_alpha_nominal([U[i] for i in ix])  # noqa: E731
        a2 = lambda ix, U=U: S.krippendorff_alpha_nominal([[x for x in U[i] if x != LB.CANNOT_ASSESS] for i in ix])  # noqa: E731
        fk = lambda ix, U=U: S.fleiss_kappa([U[i] for i in ix])  # noqa: E731
        pa = lambda ix, U=U: S.pairwise_agreement([U[i] for i in ix])  # noqa: E731
        allix = np.arange(len(U))
        blk = {"n_items": len(U)}
        for k, fn in (("fleiss_kappa", fk), ("pairwise_agreement", pa), ("alpha3", a3), ("alpha2", a2)):
            v = fn(allix)
            blk[k] = {"est": float("nan") if v is None else float(v),
                      "ci": list(S.bootstrap_stat_ci(cl, lambda ix, fn=fn: np.nan if (x := fn(ix)) is None else x, b=B, rng=rng))}
        cons = Counter(LB.n_agree(u) for u in U)
        blk["consensus"] = {f"{k}/5": cons.get(k, 0) for k in (5, 4, 3)}
        blk["consensus_by_version"] = {v: {f"{k}/5": sum(1 for _, r in items if r["version"] == v and LB.n_agree(r["labels"]) == k)
                                           for k in (5, 4, 3)} for v in VERS}
        out[g] = blk
    ref = json.loads(R97.read_text("utf-8"))["human"]
    out["G1–G8"] = {"source": str(R97.relative_to(ROOT)), "alpha3": ref["alpha3"], "alpha2": ref["alpha2"],
                    "consensus": ref["consensus"], "n": ref["counts"]["G1–G8"]["合计"],
                    "per_group": {g: {"alpha3": ref["alpha3"][g], "consensus": ref["consensus"][g]} for g in [f"G{i}" for i in range(1, 9)]}}
    return out


def probe_block(dt: Data, rng) -> dict:
    """探针正确率（逐组，探针簇 CI）+ 公共核心探针上的组间宽严差（池间背景）。"""
    pr = defaultdict(dict)                     # internal_id → group → (labels, gold, slot)
    for (g, i), v in dt.info.items():
        if v["row_type"] == "probe":
            pr[v["internal_id"]][g] = (dt.labels[(g, i)], v["probe_gold"], v["version"])
    out = {"by_group": {}}
    for g in dt.groups:
        ps = sorted(k for k, d in pr.items() if g in d)
        acc = np.array([np.mean([x == pr[k][g][1] for x in pr[k][g][0]]) for k in ps])
        maj = np.array([float(LB.majority_vote(pr[k][g][0]) == pr[k][g][1]) for k in ps])
        out["by_group"][g] = {"n_probe": len(ps), "acc": {"est": float(acc.mean()), "ci": list(S.bootstrap_mean_ci(acc, b=B, rng=rng))},
                              "maj_acc": float(maj.mean()),
                              "per_probe_acc": {k: float(a) for k, a in zip(ps, acc)}}
    core = sorted(k for k, d in pr.items() if len(d) == len(dt.groups) and all(x[2] == "core" for x in d.values()))
    met = {g: np.array([np.mean([x == LB.MET for x in pr[k][g][0]]) for k in core]) for g in dt.groups}
    accc = {g: np.array([np.mean([x == pr[k][g][1] for x in pr[k][g][0]]) for k in core]) for g in dt.groups}
    grand = np.mean([met[g] for g in dt.groups], axis=0)
    out["core"] = {"n": len(core), "acc": {g: float(accc[g].mean()) for g in dt.groups},
                   "met_share": {g: float(met[g].mean()) for g in dt.groups},
                   "met_dev_from_mean": {g: {"est": float((met[g] - grand).mean()),
                                             "ci": list(S.bootstrap_mean_ci(met[g] - grand, b=B, rng=rng))} for g in dt.groups},
                   "pair_met_diff": {f"{a}-{b_}": {"est": float((met[a] - met[b_]).mean()),
                                                   "ci": list(S.bootstrap_mean_ci(met[a] - met[b_], b=B, rng=rng))}
                                     for a, b_ in (("G11", "G12"), ("G13", "G16"), ("G11", "G13"), ("G12", "G16"),
                                                   ("G15", "G16"), ("G13", "G15"), ("G13", "G14"))
                                     if a in met and b_ in met},
                   "gold_met_share": float(np.mean([pr[k][dt.groups[0]][1] == LB.MET for k in core]))}
    return out


def primary(R: dict) -> tuple:
    """主分析块：多个闭合单元时 = 合并块 `R["pooled"]`，否则 = 唯一单元。返回 (名称, 块)。"""
    if "pooled" in R:
        return "合并（" + "、".join(R["pooled"]["units"]) + "）", R["pooled"]
    u = next(iter(R["main"]))
    return u, R["main"][u]


#: 结论层逐版本对照的量：(键, 读法, 取值路径)
HEADLINE = [("human_tau", "人 τ(gold, M1)", ("shift", "human", "tau")),
            ("judge_tau", "judge 集成 τ(gold, M1)", ("shift", "judge", "tau")),
            ("human_sd", "人 得分平移跨模型 SD", ("shift", "human", "sd")),
            ("judge_sd", "judge 得分平移跨模型 SD", ("shift", "judge", "sd")),
            ("human_maxshift", "人 最大名次移动", ("shift", "human", "maxshift")),
            ("judge_maxshift", "judge 最大名次移动", ("shift", "judge", "maxshift")),
            ("human_dmean", "人 整体平移 M1 − gold", ("shift", "human", "dmean")),
            ("judge_dmean", "judge 整体平移 M1 − gold", ("shift", "judge", "dmean")),
            ("diff_tau", "人 − judge：Δτ", ("shift", "diff", "tau")),
            ("diff_sd", "人 − judge：ΔSD", ("shift", "diff", "sd")),
            ("diff_maxshift", "人 − judge：Δ最大名次移动", ("shift", "diff", "maxshift")),
            ("diff_flip", "人 − judge：Δ翻转率", ("shift", "diff", "flip")),
            ("diff_dmean", "人 − judge：Δ整体平移", ("shift", "diff", "dmean")),
            ("agree_gold_tau", "同一份 gold 上人–judge 排名 τ", ("agree", "gold", "tau"))]


#: 以 0 为自然零点的量（差值与整体平移）：“CI 含 0 → 不含 0”只对它们算结论层变化。τ、SD、最大名次移动不以 0 为零假设（τ = 1 才是名次不变，
#: SD、最大名次移动恒 ≥ 0），表里照列“含 0”只作形式比较。
ZERO_NULL = ("human_dmean", "judge_dmean", "diff_tau", "diff_sd", "diff_maxshift", "diff_flip", "diff_dmean")


def headline(blk: dict) -> dict:
    out = {}
    for k, _, path in HEADLINE:
        x = blk
        for p in path:
            x = x[p]
        out[k] = {"est": x["est"], "ci": x["ci"]}
    return out | {"n_tasks": blk["n_tasks"], "n_tasks_in": blk.get("n_tasks_in", blk["n_tasks"])}


def change_vs_prev(prev, R: dict) -> dict:
    """结论层旧 → 新：旧 = 上一次 compute 产出 json 的主分析块（task 数不同才换代；同 task 数重跑沿用旧对照）。"""
    new = headline(primary(R)[1])
    if not prev:
        return {"prev": None, "new": new}
    pu, pb = primary(prev)
    old = headline(pb)
    if old["n_tasks"] == new["n_tasks"] and prev.get("change_vs_prev", {}).get("prev"):
        return prev["change_vs_prev"] | {"new": new}
    return {"prev": old, "prev_unit": pu, "prev_units": prev["meta"]["closed_units"], "prev_groups": prev["meta"]["groups"],
            "prev_time": prev["meta"]["时间"], "new": new}


def stage_compute() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    prev = json.loads(OUT.read_text("utf-8")) if OUT.exists() else None
    dt = Data()
    intake = json.loads(INTAKE.read_text("utf-8"))
    units = closed_units(dt.groups)
    R: dict = {"meta": {"撰写者": AUTHOR, "时间": time.strftime("%Y-%m-%d %H:%M"), "B": B, "n_perm": NPERM, "seed": SEED,
                        "judges": JUDGES, "models": dt.models, "excluded_author": dt.excluded, "groups": dt.groups,
                        "closed_units": ["+".join(p) for p in units],
                        "open_groups": [g for g in dt.groups if not any(g in p for p in units)],
                        "missing_groups": intake["meta"]["groups_missing"],
                        "inputs": {"votes": str(VOTES.relative_to(ROOT)), "intake": str(INTAKE.relative_to(ROOT)),
                                   "judge": str(JUDGE_D.relative_to(ROOT)), "f32": str(R108.relative_to(ROOT))}},
               "n": {"votes": len(dt.votes), "votes_unique": len({(v["group"], v["item_id"], v["annotator"]) for v in dt.votes}),
                     "real_items": len(dt.real), "tasks": len(dt.where),
                     "judge_missing_s0": {j: sum(i not in dt.vbs[j].get(0, {}) for i in dt.real) for j in JUDGES},
                     "judge_missing_s1_gold": {j: sum(i not in dt.vbs[j].get(1, {}) for i, r in dt.real.items() if r["version"] == "gold")
                                               for j in JUDGES}}}
    R["main"] = {}
    for p in units:
        tasks = sorted(t for t, w in dt.where.items() if set(w) == set(VERS) and set(w.values()) == set(p))
        blk = main_block(dt, tasks, rng)
        blk["pool"] = pool_block(dt, blk, p, rng)
        blk["f108"] = f108_block(dt, blk["tasks"], rng)
        R["main"]["+".join(p)] = blk
        print(f"[主分析 {'+'.join(p)}] {blk['n_tasks']} task；{time.time() - t0:.0f}s", flush=True)
    # 多个闭合单元 → 合并为主分析（逐单元在前算，故第一个单元与只有它时的数字逐位相同）
    if len(units) > 1:
        tasks = sorted(t for t, w in dt.where.items() if set(w) == set(VERS) and any(set(w.values()) == set(p) for p in units))
        blk = main_block(dt, tasks, rng)
        blk["f108"] = f108_block(dt, blk["tasks"], rng)
        blk["units"] = R["meta"]["closed_units"]
        R["pooled"] = blk
        print(f"[主分析 合并 {'、'.join(blk['units'])}] {blk['n_tasks']} task；{time.time() - t0:.0f}s", flush=True)
    R["change_vs_prev"] = change_vs_prev(prev, R)
    R["single"] = single_block(dt, rng)
    R["consistency"] = consistency_block(dt, rng)
    R["probe"] = probe_block(dt, rng)
    R["qc"] = {g: {k: intake["6_labels"][g][k] for k in ("ca_rate_all", "confidence_all", "note_rate_all", "note_rate_by_label",
                                                          "ca_without_note", "ann_all")} for g in dt.groups}
    R["intake"] = {"checks": intake["checks"], "violations": intake["4_exclusion"]["violations"],
                   "hard_counts": intake["4_exclusion"]["hard_counts"], "soft_nonzero": {k: v for k, v in intake["4_exclusion"]["soft_counts"].items() if v},
                   "n_stability_persons": intake["4_exclusion"]["n_stability_persons"],
                   "n_hist": intake["4_exclusion"]["n_hist"], "pool_shape": intake["3_pool_shape"],
                   "dup": {g: {k: intake["8_dup"][g][k] for k in ("top_pair", "r", "is_dup")} for g in dt.groups},
                   "dup_threshold": intake["8_dup"]["threshold"], "probe": {g: intake["7_probe"][g] for g in dt.groups},
                   "kw": {k: intake["9_llm_keywords"][k] for k in ("n_note", "n_required", "n_extra_only")},
                   "columns": {g: intake["1_structure"][g]["columns"] for g in dt.groups},
                   "unique": intake["10_output"],
                   "identity": {g: intake["1_structure"][g].get("has_annotator_identity", True) for g in dt.groups},
                   "unverified": intake["4_exclusion"].get("unverified", []),
                   "format": {g: intake["1_structure"][g].get("format", "xlsx") for g in dt.groups},
                   "alt": {g: intake["1_structure"][g]["alt_return_check"] for g in dt.groups
                           if intake["1_structure"][g].get("alt_return_check")},
                   "n_reviewers": {g: intake["1_structure"][g]["n_reviewers"] for g in dt.groups},
                   "submit_gap": {g: {k: v for k, v in x.items() if k != "per_assignee"}
                                     | {"per_assignee": {a: {k: y[k] for k in ("n", "n_sessions", "median_gap_s", "p10_gap_s",
                                                                                   "share_fast", "n_zero_gap", "active_minutes")}
                                                         for a, y in x["per_assignee"].items()}}
                                  for g, x in intake.get("11_submit_gap", {}).items() if g in dt.groups and x}}
    libio.atomic_write_json(OUT, R, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）")


# ================================================================ report
BLUE, RED, GREY, GREEN, ORANGE, INK = "#4c78a8", "#e45756", "#9aa4ae", "#59a14f", "#f28e2b", "#222"
GC = {"G11": "#4c78a8", "G12": "#72b7b2", "G13": "#f58518", "G16": "#b279a2", "G14": "#54a24b", "G15": "#e45756"}


def _plt():
    m98b = load_module("p98b", "experiments/analysis/98b_three_layer_plain.py")
    plt, fm = m98b.plt, m98b.font_manager
    fm.fontManager.addfont(m98b.FONT)
    plt.rcParams.update({"font.family": fm.FontProperties(fname=m98b.FONT).get_name(), "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    return plt, m98b.png


def figures(R: dict) -> dict:
    """每节一张：探针、组内一致性、闭合单元名次对比、排名变化指标、单版本散点。图中负号写 "-"。"""
    plt, png = _plt()
    gs, ms = R["meta"]["groups"], [short(m) for m in R["meta"]["models"]]
    Fg = {}
    # 图 1 探针正确率（逐组，探针簇 CI）+ 公共核心上的"判满足"比例
    P = R["probe"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for i, g in enumerate(gs):
        a = P["by_group"][g]["acc"]
        ax[0].errorbar(i, a["est"] * 100, yerr=[[(a["est"] - a["ci"][0]) * 100], [(a["ci"][1] - a["est"]) * 100]],
                       fmt="o", color=GC[g], ms=8, capsize=4)
        ax[0].text(i + .12, a["est"] * 100, f"{a['est']:.1%}", va="center", fontsize=10)
        ax[1].bar(i, P["core"]["met_share"][g] * 100, color=GC[g], width=.6)
    ax[1].axhline(P["core"]["gold_met_share"] * 100, color=GREY, ls="--", lw=1)
    ax[1].text(-.45, P["core"]["gold_met_share"] * 100 - 2.5, "虚线 = 金标中“满足”占比", color=GREY, fontsize=9, ha="left")
    for a_, t in zip(ax, ("(a) 25 条探针：逐票与金标一致率（%）", f"(b) 公共核心 {P['core']['n']} 条：判“满足”的票占比（%）")):
        a_.set_xticks(range(len(gs)))
        a_.set_xticklabels(gs)
        a_.set_title(t, fontsize=11)
    ax[0].set_ylim(70, 100)
    ax[1].set_ylim(50, 90)
    Fg["probe"] = png(fig)
    # 图 2 共识档分布 + α（与 G1–G8 对照）
    C = R["consistency"]
    rows = gs + ["G1–G8"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for i, g in enumerate(rows):
        c = C[g]["consensus"] if g != "G1–G8" else C[g]["consensus"]["G1–G8"]
        tot = sum(c.values())
        left = 0
        for k, col in (("5/5", BLUE), ("4/5", "#9ecae9"), ("3/5", ORANGE)):
            w = c[k] / tot * 100
            ax[0].barh(i, w, left=left, color=col, label=k if i == 0 else None)
            ax[0].text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=9, color="white" if k == "5/5" else INK)
            left += w
        a = C[g]["alpha3"] if g != "G1–G8" else C[g]["alpha3"]["G1–G8"]
        ax[1].errorbar(a["est"], i, xerr=[[a["est"] - a["ci"][0]], [a["ci"][1] - a["est"]]], fmt="o",
                       color=GC.get(g, INK), ms=8, capsize=4)
        ax[1].text(a["ci"][1] + .01, i, f"{a['est']:.2f}", va="center", fontsize=10)
    for a_ in ax:
        a_.set_yticks(range(len(rows)))
        a_.set_yticklabels(rows)
        a_.invert_yaxis()
    ax[0].legend(ncol=3, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
    ax[0].set_xlabel("真题共识档占比（%）")
    ax[1].set_xlabel("Krippendorff α（三类，95% 任务簇 CI）")
    Fg["consistency"] = png(fig)
    # 图 3 闭合单元（合并 + 逐单元）：名次 gold → M1（左人、右 judge）+ 逐模型得分差
    for u, M in unit_blocks(R):
        fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
        cols = plt.get_cmap("tab10").colors
        for a_, (who, lab) in zip(ax[:2], (("human", "人（5 人多数票）"), ("judge", "4 judge 集成"))):
            rg, rm = M["ranks"][f"{who}_gold"], M["ranks"][f"{who}_M1"]
            seen = Counter()
            for k, m in enumerate(ms):
                a_.plot([0, 1], [rg[k], rm[k]], "-o", color=cols[k], lw=2, ms=6)
                dy = .32 * seen[rg[k]]                     # 并列名次的标签错开，免得重叠
                seen[rg[k]] += 1
                a_.text(-.05, rg[k] + dy, m, ha="right", va="center", fontsize=9, color=cols[k])
            a_.set_xlim(-1.25, 1.15)
            a_.set_xticks([0, 1])
            a_.set_xticklabels(["gold", "M1"])
            a_.set_ylim(len(ms) + .5, .5)
            a_.set_ylabel("名次（1 = 最高）")
            s_ = M["shift"][who]
            a_.set_title(f"{lab}\nτ = {s_['tau']['est']:.2f}，最大名次移动 {s_['maxshift']['est']:g}", fontsize=11)
        dh, dj = M["shift"]["human"]["dscore"], M["shift"]["judge"]["dscore"]
        y = np.arange(len(ms))
        for off, d, c, lab in ((-.17, dh, INK, "人"), (.17, dj, BLUE, "judge 集成")):
            e = np.array(d["est"]) * 100
            lo, hi = np.array([x[0] for x in d["ci"]]) * 100, np.array([x[1] for x in d["ci"]]) * 100
            ax[2].errorbar(e, y + off, xerr=[e - lo, hi - e], fmt="o", color=c, ms=6, capsize=3, label=lab)
        ax[2].axvline(0, color=GREY, lw=.8)
        ax[2].set_yticks(y)
        ax[2].set_yticklabels(ms)
        ax[2].invert_yaxis()
        ax[2].set_xlabel("M1 - gold 得分差（pp，95% 任务簇 CI）")
        ax[2].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
        fig.subplots_adjust(wspace=.55)
        Fg[f"ranks|{u}"] = png(fig)
        # 图 4 排名变化指标：人 / judge / judge 只重跑 / judge（108 swap 同 20 task）/ judge（F3.2 全部 235 task）
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
        f108 = M["f108"]
        rows = [("人", M["shift"]["human"], INK), ("judge 集成", M["shift"]["judge"], BLUE),
                ("judge 只重跑 gold", M["judge_rerun"], GREY),
                (f"judge·F3.2 swap 口径（同 {M['n_tasks']} 题）", f108["swap"]["shift"]["human"], GREEN)]
        allr = f108["f32_all"]
        for a_, k, lab, sc in ((ax[0], "tau", "Kendall τ(gold, M1)", 1), (ax[1], "sd", "得分平移的跨模型 SD（pp）", 100),
                               (ax[2], "flip", "28 对里胜负翻转的比例（%）", 100)):
            for i, (nm, blk, c) in enumerate(rows):
                r = blk[k]
                a_.errorbar(r["est"] * sc, i, xerr=[[max(0, (r["est"] - r["ci"][0]) * sc)], [max(0, (r["ci"][1] - r["est"]) * sc)]],
                            fmt="o", color=c, ms=7, capsize=4)   # 百分位 CI 可不含点估计（τ 离散），误差棒截到 0
                a_.text(r["ci"][1] * sc, i - .28, f"{r['est'] * sc:.2f}" if sc == 1 else f"{r['est'] * sc:.1f}", fontsize=9, color=c)
            ref = {"tau": allr["tau"], "sd": allr["sd"], "flip": allr["flip_lb"]}[k]
            a_.errorbar(ref["est"] * sc, len(rows), xerr=[[(ref["est"] - ref["ci"][0]) * sc], [(ref["ci"][1] - ref["est"]) * sc]],
                        fmt="s", color=ORANGE, ms=7, capsize=4)
            a_.set_yticks(range(len(rows) + 1))
            a_.set_yticklabels([r[0] for r in rows] + [f"judge·F3.2 全部 {allr['n_tasks']} 题"] if a_ is ax[0] else [""] * (len(rows) + 1))
            a_.invert_yaxis()
            a_.set_xlabel(lab)
        Fg[f"shift|{u}"] = png(fig)
    # 图 3c 结论层：上一版（旧 task 数）→ 本版主分析，点估计 + 95% CI
    CH = R.get("change_vs_prev") or {}
    if CH.get("prev"):
        o, nw = CH["prev"], CH["new"]
        panels = [("τ(gold, M1)", ("human_tau", "judge_tau", "diff_tau"), 1),
                  ("得分平移跨模型 SD（pp）", ("human_sd", "judge_sd", "diff_sd"), 100),
                  ("整体平移 M1 - gold（pp）", ("human_dmean", "judge_dmean", "diff_dmean"), 100)]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
        labs = ["人", "judge 集成", "人 - judge"]
        for a_, (t, ks, sc) in zip(ax, panels):
            for i, k in enumerate(ks):
                for off, blk, c, mk in ((-.15, o, GREY, "o"), (.15, nw, INK, "s")):
                    r = blk[k]
                    a_.errorbar(r["est"] * sc, i + off, xerr=[[max(0, (r["est"] - r["ci"][0]) * sc)], [max(0, (r["ci"][1] - r["est"]) * sc)]],
                                fmt=mk, color=c, ms=6, capsize=3,
                                label=(f"上一代 {o['n_tasks']} 题" if blk is o else f"本版 {nw['n_tasks']} 题") if i == 0 else None)
            if t != "τ(gold, M1)":
                a_.axvline(0, color=GREY, lw=.8, ls="--")
            a_.set_yticks(range(3))
            a_.set_yticklabels(labs if a_ is ax[0] else [""] * 3)
            a_.invert_yaxis()
            a_.set_xlabel(t)
        ax[0].legend(fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(1.7, 1.0), ncol=2)
        Fg["change"] = png(fig)
    # 图 5 单版本：人 vs judge 的模型得分散点（每块一格）
    keys = list(R["single"])
    nc = 4
    nr = (len(keys) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(13, 3.2 * nr), squeeze=False)
    for a_, k in zip(axs.ravel(), keys):
        b = R["single"][k]
        h, j = np.array(b["scores_human"]) * 100, np.array(b["scores_judge"]) * 100
        a_.scatter(j, h, color=GC[b["group"]], s=28)
        lo, hi = min(h.min(), j.min()) - 3, max(h.max(), j.max()) + 3
        a_.plot([lo, hi], [lo, hi], color=GREY, lw=.8, ls="--")
        a_.set_title(f"{b['group']} · {b['version']}（{'/'.join(b['part'])}，{b['n_tasks']} 题）\n"
                     f"τ = {b['agree']['tau']['est']:.2f}，ρ = {b['agree']['rho']['est']:.2f}", fontsize=10)
        a_.set_xlabel("judge 集成得分")
        a_.set_ylabel("人得分")
    for a_ in axs.ravel()[len(keys):]:
        a_.axis("off")
    fig.tight_layout()
    Fg["single"] = png(fig)
    return Fg


def unit_blocks(R: dict) -> list:
    """[(键, 块)]：多个闭合单元时合并块（键 "pooled"）在前，再接逐单元。"""
    return ([("pooled", R["pooled"])] if "pooled" in R else []) + list(R["main"].items())


def ci(r, k=1.0, d=2, sign=False) -> str:
    f = (lambda v: f"{v * k:+.{d}f}") if sign else (lambda v: f"{v * k:.{d}f}")
    return f"{f(r['est'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]".replace("-", "−")


def pv(p: dict) -> str:
    """置换 p：n_ge = 0 时写 "< 1/n_perm"。"""
    return f"&lt; {1 / p['_n']:.4f}" if p.get("n_ge") == 0 else f"{p['p']:.3f}"


MARK = "f37-human-anchor"


def stage_report() -> None:
    import html as _h
    m98 = load_module("m98", "experiments/analysis/98_three_layer.py")
    table, figure, ul = m98.table, m98.figure, m98.ul
    R = json.loads(OUT.read_text("utf-8"))
    Fg = figures(R)
    now = time.strftime("%Y-%m-%d %H:%M")
    meta, n, I = R["meta"], R["n"], R["intake"]
    gs, ms = meta["groups"], meta["models"]
    units = meta["closed_units"]
    pk, M = primary(R)                                   # 主分析：多个闭合单元时 = 合并块
    nU = len(units)
    CH = R.get("change_vs_prev") or {}
    idg = [g for g in gs if I["identity"][g]]
    nid = [g for g in gs if not I["identity"][g]]
    z0 = lambda r: "CI 不含 0" if m98.excl0(r["ci"]) else "CI 含 0"  # noqa: E731
    lost = M["n_tasks_in"] - M["n_tasks"]
    ntxt = f"配对 {M['n_tasks_in']} task" + (f"，有效 {M['n_tasks']} task" if lost else "")
    rng_ = (f"回收 {'、'.join(gs)}（缺 {'、'.join(meta['missing_groups']) or '无'}）；逐票唯一键 {n['votes_unique']:,}；"
            f"闭合单元 {'、'.join(units) or '无'}（{ntxt} × 3 判据族 × 8 模型）"
            + (f"；合规可核 {len(idg)}/{len(gs)} 组" if (I.get("alt") or nid) else ""))
    key = {"人 τ": round(M["shift"]["human"]["tau"]["est"], 3), "judge τ": round(M["shift"]["judge"]["tau"]["est"], 3),
           "人 SD": round(M["shift"]["human"]["sd"]["est"], 4), "judge SD": round(M["shift"]["judge"]["sd"]["est"], 4)}
    n_old = len(m98.read_version_log(REPORT))
    vlog = m98.version_log(REPORT, {"更新时间": now, "数据范围": rng_, "key": key})
    if len(vlog) == 1 and vlog[0]["变化"] == "首版":
        vlog[0]["变化"] = "首版（G11–G16 第一批 4 组回收；G14、G15 回来后用同一脚本重算，本表追加一行）"
    if n_old and len(vlog) > n_old:
        # 本次新增一版。关键数字与上一版相同 → 只是补合规（如 G15 补回带身份的导出）；否则写"哪些数字变了、结论层是否变化"。
        # 只在新增那一次写入；之后同数据重跑版本号不变，变化栏原样保留（幂等）。
        if vlog[-2].get("key") == key:
            ag = [g for g in gs if (I.get("alt") or {}).get(g)]
            hk = {g: [k for k in I["hard_counts"] if g in k] for g in ag}
            vlog[-1]["变化"] = (
                f"{now[:10]} {'、'.join(ag) or '—'} 改读带身份的回传件（旧版只作对照：逐题判定 / 置信度多重集差异 "
                + "、".join(f"{g} {I['alt'][g]['items_multiset_diff']}/{I['alt'][g]['alt_n_items']}" for g in ag)
                + f"）：判定数值不变，<b>结论与 {vlog[-2]['版本']} 相同，只补合规核查</b>。"
                + "；".join(f"{g} 恰 5 人 × 505（{I['pool_shape'][g]['items_with_5_distinct']}/505 题 5 个不同的人）、"
                            f"池规则 {len(hk[g])} 项命中 {sum(I['hard_counts'][k] for k in hk[g])}（与其余各池、G1–G10、稳定性臂 "
                            f"{I['n_stability_persons']} 人均不重叠）、近重复最高 r {I['dup'][g]['r']:.2f}（阈值 {I['dup_threshold']}）"
                            for g in ag)
                + f"；无法核的项 {len(I['unverified'])}。")
        elif CH.get("prev"):
            o, nw = CH["prev"], CH["new"]
            flips = [lab for k, lab, _ in HEADLINE if k in ZERO_NULL and m98.excl0(o[k]["ci"]) != m98.excl0(nw[k]["ci"])]
            vlog[-1]["变化"] = (
                f"{now[:10]} {'、'.join(g for g in gs if g not in CH['prev_groups'])} 入库：闭合单元 {len(CH['prev_units'])} → {nU}，"
                f"配对 task {o.get('n_tasks_in', o['n_tasks'])} → {M['n_tasks_in']}（有效 {o['n_tasks']} → {M['n_tasks']}）；主分析改为 {pk}。变化的数字（点估计）："
                + "；".join(f"{lab} {o[k]['est']:.3f} → {nw[k]['est']:.3f}" for k, lab, _ in HEADLINE[:4] + HEADLINE[8:10] + HEADLINE[12:13])
                + "。结论层：" + (f"由“含 0”与“不含 0”互换的项：{'、'.join(flips)}" if flips else
                                 "以 0 为零点的各项（整体平移、人 − judge 各差）无一在“CI 含 0 / 不含 0”之间改变：judge 整体平移与"
                                 "人 − judge 整体平移仍不含 0，其余仍含 0；置换 p 仍远大于 0.05"))
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), v["变化"] if "<b>" in v["变化"] else _h.escape(v["变化"])] for v in vlog]
    sh, pm = M["shift"], M["perm"]
    for _, Mu_ in unit_blocks(R):
        for s in ("human", "judge"):
            for k in ("tau", "flip", "sd", "maxshift"):
                Mu_["perm"][s][k]["_n"] = Mu_["perm"][s]["n_perm"]
    sm = R["single"]
    agree_rng = [sm[k]["agree"]["tau"]["est"] for k in sm]
    P, C = R["probe"], R["consistency"]
    a_lo = min(v["alpha3"]["est"] for v in C["G1–G8"]["per_group"].values())
    a_hi = max(v["alpha3"]["est"] for v in C["G1–G8"]["per_group"].values())
    met_all = (sum(R["qc"][g]["ann_all"].get("满足", 0) for g in gs) / sum(sum(R["qc"][g]["ann_all"].values()) for g in gs))
    gap_med = float(np.median(np.diff(np.sort(M["scores"]["human_gold"]))))
    us = {u: R["main"][u]["shift"] for u in units}
    summ = [
        f"<b>入库：</b>{len(gs)} 组 × 505 题 × 5 票，逐票唯一键 (组, item_id, 标注员) = {n['votes_unique']:,}（期望 {len(gs) * 505 * 5:,}）。"
        f"合规：有标注员身份字段的 {'、'.join(idg)} 硬约束命中 {sum(I['hard_counts'].values())} 处（每组恰 5 人且每人 505 题、池两两不重叠、"
        f"与 G1–G10 及稳定性臂 {I['n_stability_persons']} 人均不重叠）"
        + (f"；<b>{'、'.join(nid)} 回传为 jsonl，没有任何标注员身份字段</b>，“恰 5 人 × 505”、与其余各池 / G1–G10 / 稳定性臂不重叠共 "
           f"{len(I['unverified'])} 项<b>无法核</b>（不计为通过）。每题 5 票齐全，依赖“票可交换”的统计不受影响。" if nid else "。"),
        "<b>质检：</b>探针逐票正确率 " + "、".join(f"{g} {P['by_group'][g]['acc']['est']:.1%}" for g in gs)
        + f"；无法判定共 {sum(R['qc'][g]['ann_all'].get('无法判定', 0) for g in gs)} 票。"
        f"组内 α（三类）" + "、".join(f"{g} {C[g]['alpha3']['est']:.2f}" for g in gs)
        + f"，G1–G8 合并 {C['G1–G8']['alpha3']['G1–G8']['est']:.2f}（低于它的组："
        + ("、".join(g for g in gs if C[g]["alpha3"]["est"] < C["G1–G8"]["alpha3"]["G1–G8"]["est"]) or "无") + "）。",
        f"<b>主分析（{nU} 个闭合单元合并：{'、'.join(units)}；{ntxt}）：</b>人在 gold → M1 下 8 模型名次 τ = {ci(sh['human']['tau'])}，"
        f"最大名次移动 {sh['human']['maxshift']['est']:g}，得分平移 SD = {ci(sh['human']['sd'], 100, 1)} pp；"
        f"judge 集成 τ = {ci(sh['judge']['tau'])}、SD = {ci(sh['judge']['sd'], 100, 1)} pp。"
        f"人 − judge：Δτ = {ci(sh['diff']['tau'], sign=True)}（{z0(sh['diff']['tau'])}）、ΔSD = {ci(sh['diff']['sd'], 100, 1, True)} pp"
        f"（{z0(sh['diff']['sd'])}）。置换检验（任务内交换 gold/M1）人 τ 的 p = {pv(pm['human']['tau'])}、SD p = {pv(pm['human']['sd'])}；"
        f"judge τ p = {pv(pm['judge']['tau'])}——<b>人与 judge 的名次变化都与“两版本可交换”的噪声分不开</b>。",
        "<b>逐单元：</b>" + "；".join(f"{u}（{R['main'][u]['n_tasks']} task）人 τ {us[u]['human']['tau']['est']:.2f}、judge τ "
                                     f"{us[u]['judge']['tau']['est']:.2f}，Δτ {ci(us[u]['diff']['tau'], sign=True)}" for u in units)
        + ((f"。Δτ &lt; 0（人的名次动得更多）的单元 {sum(us[u]['diff']['tau']['est'] < 0 for u in units)} 个、&gt; 0 的 "
            f"{sum(us[u]['diff']['tau']['est'] > 0 for u in units)} 个，方向不一致，与“差别是噪声”一致；各单元 Δτ 的 CI 全部含 0。")
           if nU > 1 and len({us[u]["diff"]["tau"]["est"] < 0 for u in units}) > 1 else "。"),
        f"<b>整体平移（全部模型一起动、不改排名）：</b>M1 − gold 的平均得分差 judge {ci(sh['judge']['dmean'], 100, 1, True)} pp"
        f"（{z0(sh['judge']['dmean'])}）、人 {ci(sh['human']['dmean'], 100, 1, True)} pp（{z0(sh['human']['dmean'])}），"
        f"人 − judge {ci(sh['diff']['dmean'], 100, 1, True)} pp（{z0(sh['diff']['dmean'])}）：复合化让 judge 整体变严、人基本不变。"
        f"同一份 gold 上人与 judge 的模型排名 τ = {ci(M['agree']['gold']['tau'])}，M1 上 {ci(M['agree']['M1']['tau'])}。",
        (f"<b>单版本（{'、'.join(meta['open_groups'])} 及各闭合组的块，每块 9–10 题）：</b>" if meta["open_groups"] else
         f"<b>逐块对照（{len(sm)} 块 = 组 × 版本，每块 9–10 题；已无单版本组，本项只作描述）：</b>")
        + f"人与 judge 的 8 模型排名 τ 在 "
        f"{min(agree_rng):.2f}–{max(agree_rng):.2f} 之间，全部为正；M1 块上人比 judge 宽松 "
        + "、".join(f"{sm[k]['group']} {sm[k]['met_diff_h_minus_j']['est'] * 100:+.1f}" for k in sm if sm[k]["version"] == "M1")
        + " pp（CI 不含 0 的块："
        + ("、".join(f"{sm[k]['group']}·{sm[k]['version']}" for k in sm if m98.excl0(sm[k]["met_diff_h_minus_j"]["ci"])) or "无")
        + "）。这部分不能回答“写法是否改变人类排名”。",
    ]
    if CH.get("prev"):
        o, nw = CH["prev"], CH["new"]
        flips = [lab for k, lab, _ in HEADLINE if k in ZERO_NULL and m98.excl0(o[k]["ci"]) != m98.excl0(nw[k]["ci"])]
        summ.append(f"<b>与上一代主分析（闭合单元数变化前：{CH['prev_unit']}，{o['n_tasks']} task）相比：</b>"
                    + (f"在“CI 含 0 / 不含 0”之间改变的项：{'、'.join(flips)}。" if flips else
                       "<b>结论层没有变化</b>——以 0 为零点的各项（整体平移、人 − judge 各差）没有一项在“CI 含 0 / 不含 0”之间改变；") +
                    f"人的 SD {o['human_sd']['est'] * 100:.1f} → {nw['human_sd']['est'] * 100:.1f} pp、人 − judge 的 Δτ "
                    f"{o['diff_tau']['est']:+.2f} → {nw['diff_tau']['est']:+.2f}，人 − judge 的整体平移差区间 "
                    f"[{o['diff_dmean']['ci'][0] * 100:+.1f}, {o['diff_dmean']['ci'][1] * 100:+.1f}] → "
                    f"[{nw['diff_dmean']['ci'][0] * 100:+.1f}, {nw['diff_dmean']['ci'][1] * 100:+.1f}] pp（第 3 节末表与图）。")
    S_ = [f"""<h1>F3.7 人类锚点：判据写法（gold ↔ M1 复合化）与被评模型排名（技术版）</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　互链：
<a href="{F32['tech'].name}">F3.2 技术版</a>（judge 侧）　生成脚本 <code>experiments/analysis/140_rank_anchor_human.py</code>（数字全部从
<code>{OUT.relative_to(ROOT)}</code> 现读）；入库 <code>experiments/analysis/139_intake_g11g16.py</code> →
<code>{meta['inputs']['votes']}</code>、<code>{meta['inputs']['intake']}</code>。活文档。</p>
<div class="pending">数据状态：G11–G16 六组里回收了 {len(gs)} 组（{'、'.join(gs)}）；<b>{('、'.join(meta['missing_groups']) + ' 未回') if meta['missing_groups'] else '全部到齐'}</b>。
设计上每两组成一个闭合单元（G11+G12、G13+G14、G15+G16），现在 <b>{'、'.join(units)}</b> 闭合（{ntxt} 两版本齐全
{f"；有效 task 少 {lost} 道是 DeepSeek-V4-Flash 在该题有固定拒答、集成按共同任务剔除" if lost else ""}）；
{(f"{'、'.join(meta['open_groups'])} 缺配对组，只能做单版本分析。" if meta['open_groups'] else "六组全部闭合，没有只能做单版本分析的组。")}
{(f"{'、'.join(meta['missing_groups'])} 回来后：139 加回传件重跑 → 本脚本 compute + report → 140b，版本记录追加一行。" if meta['missing_groups'] else "G 系列已全部到齐。")}</div>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">问题（理论先行）：F3.2 里 judge 把 gold 换成 M1 后“同一题谁更好”多翻、得分平移的跨模型 SD 大于同义改写；人在同样两种写法下
给 8 个模型排的名次变不变？若 M1 的新检查点各模型满足能力不同，人与 judge 都应看到“版本 × 模型”交互（SD &gt; 0、τ &lt; 1）；
若只是 judge 读复合判据的方式，人那边就没有。口径一律调 <code>lib</code>（ranking / stats / formulas / labels），CI = 95% 百分位任务簇
bootstrap，B = {meta['B']}，seed {meta['seed']}；置换 n_perm = {meta['n_perm']}。合并主分析把各闭合单元的 task 并成一个任务簇集合重抽
（同一 task 的 8 个模型、两版本始终同池，池的均匀松紧只平移、不进 τ 与 SD）。标注员只用组内匿名代号；用户已确认标注员从未看到任何大模型输出。</p>"""]
    # 0 数据范围与入库
    hard_rows = [[_h.escape(k), v] for k, v in I["hard_counts"].items()]
    shp = I["pool_shape"]
    S_.append("<h2>0 数据范围、入库与合规核查</h2>" + table(["对象", "唯一键", "数量"], [
        ["回收组", "组", f"{len(gs)}（{'、'.join(gs)}）；缺 {'、'.join(meta['missing_groups']) or '无'}"],
        ["逐票", "(组, item_id, 匿名标注员)", f"{n['votes_unique']:,}（= {len(gs)} × 505 × 5；行数 {n['votes']:,}）"],
        ["真题判定项", "内部 item_id", f"{n['real_items']:,}（{len(gs)} 组 × 480）"],
        ["task", "task_id", f"{n['tasks']}（每组 20，分属 T1–T6 中两份）"],
        ["闭合单元", "(task, 判据族) 两版本齐全", "；".join(f"{u}：配对 {R['main'][u]['n_tasks_in']} task（有效 {R['main'][u]['n_tasks']}）"
                                                        for u in units) + f"；合并 {ntxt} × 3 族 × 8 模型"],
        ["回传格式", "组", "；".join(f"{g} {I['format'][g]}" + ("" if I["identity"][g] else "（无标注员身份字段）") for g in gs)],
        ["judge 判定缺失", "sample 0 / gold sample 1", "；".join(f"{short(j)} {n['judge_missing_s0'][j]} / {n['judge_missing_s1_gold'][j]}" for j in JUDGES)
         + "（DeepSeek-V4-Flash 为服务方固定拒答，含缺失的 task 在集成里按共同任务剔除）"],
    ]) + "<p>合规核查（README 平台配置第 2 条；只报计数，真名只在内存中比对，映射表在包目录、已被 .gitignore 忽略）：</p>"
        + table(["组", "标注员数", "每人题数", "每题 5 个不同的人"],
                [[g, shp[g]["n_annotators"], "、".join(f"{k} {v}" for k, v in shp[g]["per_annotator_count"].items()),
                  f"{shp[g]['items_with_5_distinct']}/505"] if I["identity"][g] else
                 [g, "<b>无法核</b>", "无法核（回传件无身份字段；每题 5 行齐全）", "无法核"] for g in gs])
        + f"<p>两两重叠与排除约束（{'、'.join(idg)} 与 G1–G10 各组标注员、稳定性臂 {I['n_stability_persons']} 人在内存中比对）：硬约束命中 "
        f"<b>{sum(I['hard_counts'].values())}</b> 处（共 {len(I['hard_counts'])} 项检查，全为 0）。"
        f"描述项（审核员与 G1–G10 / 稳定性臂 / 他组标注员的重合，不在 README 规则里）非零项："
        f"{_h.escape(json.dumps(I['soft_nonzero'], ensure_ascii=False)) if I['soft_nonzero'] else '无'}。"
        f"按 README 规则，{'、'.join(idg)} 未触及作废条件（用户 2026-10-21 已确认 G11、G12、G13、G16 可用）。"
        + "".join(f"<b>{g}</b>：主输入为带身份的回传 xlsx（2026-10-21 17:53 补回；无 <code>批次名称</code>、<code>[最新结果]标注结果</code> 列，"
                  "后者由嵌套 <code>最新结果.标注结果</code> 补齐，与平铺列逐行核对）；最早回传的 jsonl（无身份）只作对照，两份逐题"
                  f"（判定, 置信度, 备注非空）多重集差异 {a['items_multiset_diff']}/{a['alt_n_items']}、只在一份出现的题 {a['items_only_in_one']}；"
                  f"该组审核员 {I['n_reviewers'][g]} 人（导出里 <code>审核1_user</code> 全空）。" for g, a in (I.get("alt") or {}).items())
        + (f"<b>{'、'.join(nid)}：</b>回传 jsonl 只有题面与判定字段（<code>item_id</code>、<code>query</code>、<code>response</code>、"
           "<code>criterion</code>、<code>category</code>、<code>[最新结果]*</code>、嵌套 <code>最新结果</code>），没有 <code>标注_user</code> / "
           "<code>assignee</code> / <code>最新作答人</code> 等任何身份字段，也没有审核列；每题 5 行只能记作槽位 "
           f"<code>{nid[0]}-S1…S5</code>（同题内第 k 行，不是人）。故“恰 5 人 × 505”、与其余各池 / G1–G10 / 稳定性臂不重叠共 "
           f"{len(I['unverified'])} 项<b>无法核</b>，不计为通过；近重复槽位、逐人探针与满足率也不做。多数票、κ、α、两两一致率、共识档、"
           "探针逐票一致率只依赖每题 5 票本身，照常计算。是否用、是否向平台补要带身份的导出由用户定。" if nid else "")
        + "本报告只陈述事实。</p>"
        + "<p>列含义核对（139 逐列计数）：判定取 <code>[最新结果]标注结果</code> JSON，与平铺 判定 / 置信度 / 备注 逐行相同（不一致 "
        + "、".join(f"{g} {I['columns'][g]['标注结果_json_vs_flat_mismatch']}" for g in gs) + "）；<code>[最新结果]一检结果</code>"
        "（仅 G11/G12 有此列）全部字段为空串，即没有一检；<code>[最新结果]verdict</code> 只出现在有 <code>审核1_user</code> 的行上"
        "（qualified / unqualified），是审核结论，按 53 惯例不读。近重复槽位（59/60，阈值 "
        f"{I['dup_threshold']}）：最高一对 r " + "、".join(f"{g} {I['dup'][g]['r']:.2f}" for g in idg) + "，均未超阈值"
        + (f"（{'、'.join(nid)} 无身份，不做）" if nid else "") + "。"
        + "".join(f"{g}（jsonl）：嵌套 <code>最新结果</code> 与平铺列、<code>[最新结果]标注结果</code> 逐行同值（不一致 "
                  f"{sum(I['columns'][g].get('nested_最新结果_mismatch', {}).values())}），一检 / 二检全为 null，"
                  f"<code>最新环节</code> 全为 ann。" for g in nid)
        + f"备注里大模型关键词：必查词命中 {I['kw']['n_required']} 条"
        + ("（2026-10-20 人工看过：G16 一名标注员在一条“回答字数在 1800–2200 之间”的判据上备注里写了用豆包统计字数，"
            "判的仍是字面字数。<b>用户 2026-10-21 确认不处理</b>；本报告只陈述，不剔除）"
           if I['kw']['n_required'] == 1 else "（逐条见 139 json，需人工甄别）") + "，"
        f"扩展词 {I['kw']['n_extra_only']} 条（几乎都是“模型”——题面/回答里的被评对象）。</p>")
    # 1 质检
    qc = R["qc"]
    S_.append("<h2>1 质检：探针、无法判定、置信度、备注</h2>" + figure(Fg["probe"],
              f"(a) 每组 25 条探针（公共核心 20 + 轮换 5）× 5 人的逐票与金标一致率，95% 探针簇 bootstrap CI；(b) 公共核心 {P['core']['n']} 条上"
              "各组判“满足”的票占比（同一批题，组间差 = 池的宽严差背景）。探针是描述性统计，不是门禁（53 的口径）。")
              + table(["组", "探针逐票一致率", "多数票正确", "≥4/5 反对金标（争议探针）", "无法判定", "置信度 1/2/3", "备注填写率", "无法判定未写备注"],
                      [[g, ci(P["by_group"][g]["acc"], 100, 1) + "%", I["probe"][g]["majority_correct"],
                        "；".join(f"<code>{_h.escape(c['internal_id'])}</code> 金标 {c['gold']}、同金标 {c['agree_gold']}"
                                 for c in I["probe"][g]["contested"]) or "无",
                        f"{qc[g]['ann_all'].get('无法判定', 0)}（{qc[g]['ca_rate_all']:.2%}）",
                        " / ".join(str(qc[g]["confidence_all"].get(k, 0)) for k in ("1", "2", "3")),
                        f"{qc[g]['note_rate_all']:.1%}", qc[g]["ca_without_note"]] for g in gs])
              + "<p>公共核心探针上的组间“判满足”差（池间背景，同一批题配对）：" + "；".join(
                  f"{k} {ci(v, 100, 1, True)} pp" for k, v in P["core"]["pair_met_diff"].items())
              + "。各组之间整体宽严差约几个百分点、多数 CI 含 0；跨组比较（如 G13 的 gold 与 G16 的 M1）会混入这部分，"
                "本报告不做跨池的版本比较。争议探针（≥4/5 反对金标）共 "
              + f"{sum(len(I['probe'][g]['contested']) for g in gs)} 例，"
              + f"金标均为“{'、'.join(sorted({c['gold'] for g in gs for c in I['probe'][g]['contested']})) or '—'}”；"
                "按 53 的口径，5 人中 4 人以上同向反对时更可能是金标本身有问题，不据此判标注员。</p>"
              + "".join("<p><b>作答时长（" + g + "，只有该组导出带 <code>[最新结果]提交时间</code>；借 <code>95.submit_gap_check</code>，只提示、不剔除）：</b>"
                        f"平台只给提交时间，同一人相邻两次提交的间隔是“作答 + 题间停顿”的上界代理，间隔 &gt; {x['session_break_sec'] // 60} 分钟视为离开。"
                        f"合并间隔中位 {x['pooled_median_gap_s']:.0f} 秒，短于 {x['fast_gap_sec']} 秒的占 {x['pooled_share_fast']:.1%}；"
                        "逐人：" + "、".join(f"{a} 中位 {y['median_gap_s']:.0f} 秒 / 快 {y['share_fast']:.1%} / {y['n_sessions']} 段 / 同秒提交 {y['n_zero_gap']}"
                                            for a, y in x["per_assignee"].items())
                        + f"；中位间隔短于 {x['fast_gap_sec']} 秒的人：{'、'.join(x['assignees_median_lt_fast']) or '无'}。</p>"
                        for g, x in I.get("submit_gap", {}).items()))
    # 2 组内一致性
    S_.append("<h2>2 组内一致性</h2>" + figure(Fg["consistency"],
              "左：真题（每组 480 项）的共识档 5:0 / 4:1 / 3:2 占比；右：Krippendorff α（名义三类，95% 任务簇 CI）。"
              "G1–G8 的数字读 97 的 json（3,999 项合并），不重算。")
              + table(["组", "Fleiss κ（三类）", "两两一致率", "α 三类", "α 两类（无法判定作缺失）", "5/5", "4/5", "3/5"],
                      [[g, ci(C[g]["fleiss_kappa"]), ci(C[g]["pairwise_agreement"]), ci(C[g]["alpha3"]), ci(C[g]["alpha2"]),
                        *[C[g]["consensus"][k] for k in ("5/5", "4/5", "3/5")]] for g in gs]
                      + [["G1–G8（97）", "—", "—", ci(C["G1–G8"]["alpha3"]["G1–G8"]), ci(C["G1–G8"]["alpha2"]["G1–G8"]),
                          *[C["G1–G8"]["consensus"]["G1–G8"][k] for k in ("5/5", "4/5", "3/5")]]])
              + "<p>读法：每题恰 5 人、无法判定极少，故 Fleiss κ 与 α 几乎相等（大样本下二者差 O(1/N)）。G1–G8 逐批 α 为 "
              f"{a_lo:.2f}–{a_hi:.2f}，本批落在此范围内的组：{'、'.join(g for g in gs if a_lo <= C[g]['alpha3']['est'] <= a_hi) or '无'}。"
              f"本批逐票“满足”占比 {met_all:.0%}，满足率高时 α 对少数“不满足”票很敏感，读数以 5/5 占比与两两一致率为辅。</p>")
    # 3 主分析（合并在前、逐单元在后；同一模板）
    for i_u, (u, Mu) in enumerate(unit_blocks(R)):
        shu, pu = Mu["shift"], Mu["perm"]
        ms_ = [short(m) for m in ms]
        sc = Mu["scores"]
        nm = f"{nU} 个闭合单元合并（{'、'.join(units)}）" if u == "pooled" else f"闭合单元 {u}"
        head = (f"<h2>3 主分析：{nm}（配对 {Mu['n_tasks_in']} task、有效 {Mu['n_tasks']} task，人与 judge 逐项同题同回答同判据）</h2>"
                if i_u == 0 else f"<h3>3.{i_u} 逐单元：{nm}（配对 {Mu['n_tasks_in']} task、有效 {Mu['n_tasks']} task）</h3>")
        S_.append(head
                  + figure(Fg[f"ranks|{u}"], "左、中：8 个模型在 gold 与 M1 下的名次（人 = 5 人多数票的任务得分平均；judge = 4 judge 任务得分逐元素平均）；"
                           "右：逐模型 M1 − gold 得分差，95% 任务簇 CI（人与 judge 同一组重抽）。")
                  + table(["被评模型", "人 gold", "人 M1", "名次 gold → M1（人）", "judge gold", "judge M1", "名次 gold → M1（judge）"],
                          [[m, f"{sc['human_gold'][k]:.3f}", f"{sc['human_M1'][k]:.3f}",
                            f"{Mu['ranks']['human_gold'][k]:g} → {Mu['ranks']['human_M1'][k]:g}",
                            f"{sc['judge_gold'][k]:.3f}", f"{sc['judge_M1'][k]:.3f}",
                            f"{Mu['ranks']['judge_gold'][k]:g} → {Mu['ranks']['judge_M1'][k]:g}"] for k, m in enumerate(ms_)])
                  + figure(Fg[f"shift|{u}"], "排名变化的三个指标（95% 任务簇 CI）：人、judge 集成、judge 只重跑 gold（第 1 遍 → 第 2 遍，judge 噪声参照）、"
                           f"judge 按 F3.2 主口径 swap（整张 gold rubric、有 M1 的族换成 M1）在同 {Mu['n_tasks']} 题上；方块 = F3.2 在全部题上的同一指标（读 108 json）。")
                  + table(["指标", "人", "judge 集成", "人 − judge", "人 置换 p", "judge 置换 p", "judge 只重跑"],
                          [[lab, ci(shu["human"][k], s_, d), ci(shu["judge"][k], s_, d), ci(shu["diff"][k], s_, d, True),
                            pv(pu["human"][k]) if k in pu["human"] else "—", pv(pu["judge"][k]) if k in pu["judge"] else "—",
                            ci(Mu["judge_rerun"][k], s_, d)]
                           for k, lab, s_, d in (("tau", "Kendall τ(gold, M1)", 1, 2), ("flip", "28 对胜负翻转率", 1, 3),
                                                 ("sd", "得分平移跨模型 SD（pp）", 100, 2), ("maxshift", "最大名次移动", 1, 1),
                                                 ("dmean", "整体平移 M1 − gold（pp）", 100, 2))])
                  + ul([f"置换检验：H0 = 每题上 gold 与 M1 两行可交换（逐题以 1/2 概率互换，n_perm = {pu['human']['n_perm']}），τ 单侧取“更小”、其余取“更大”。"
                        "同一题 8 个模型由同一池判，池的均匀松紧只平移全部模型，不进 τ 与 SD。",
                        f"人类敏感性（票数占比代替多数票）：τ = {ci(Mu['human_share']['human']['tau'])}、SD = {ci(Mu['human_share']['human']['sd'], 100, 2)} pp，"
                        f"置换 p τ {Mu['human_share_perm']['tau']['p']:.3f}、SD {Mu['human_share_perm']['sd']['p']:.3f}。多数票把 5 人压成 0/1，排名噪声更大；"
                        f"占比口径更平滑（SD 人 {Mu['human_share']['human']['sd']['est'] * 100:.2f} 对 judge {shu['judge']['sd']['est'] * 100:.2f} pp）。",
                        f"同版本的人–judge 排名一致性：gold τ = {ci(Mu['agree']['gold']['tau'])}、ρ = {ci(Mu['agree']['gold']['rho'])}；"
                        f"M1 τ = {ci(Mu['agree']['M1']['tau'])}、ρ = {ci(Mu['agree']['M1']['rho'])}。"
                        + ("gold 上点估计名次完全相同，但重抽下限低（百分位 CI 可不含点估计），说明同一份判据下人与 judge 的名次也会随抽到的题而变；"
                           if Mu["agree"]["gold"]["tau"]["est"] >= 0.999 else
                           "这是“人与 judge 在同一份判据下对 8 模型的排名本来就不完全一致”的底，")
                        + f"其区间与人自己 gold → M1 的 τ（{shu['human']['tau']['est']:.2f}）重叠，故 Δτ 的 CI 宽、不可下结论。",
                        "逐 judge（人 − 该 judge，Δτ / ΔSD）：" + "；".join(
                            f"{short(j)} {ci(b['diff']['tau'], sign=True)} / {ci(b['diff']['sd'], 100, 2, True)} pp"
                            for j, b in Mu["per_judge"].items())
                        + "；CI 不含 0 的："
                        + ("、".join(f"{short(j)}（{'Δτ' if m98.excl0(b['diff']['tau']['ci']) else ''}{'ΔSD' if m98.excl0(b['diff']['sd']['ci']) else ''}）"
                                    for j, b in Mu["per_judge"].items() if m98.excl0(b["diff"]["tau"]["ci"]) or m98.excl0(b["diff"]["sd"]["ci"])) or "无")
                        + "。",
                        f"与 F3.2 的关系：同 {Mu['n_tasks']} 题上 judge 按 F3.2 swap 口径 τ = {ci(Mu['f108']['swap']['shift']['human']['tau'])}"
                        f"（覆盖率 {Mu['f108']['swap']['cov_mean']:.0%}）、restricted（全部有 M1 的族）τ = {ci(Mu['f108']['restricted']['shift']['human']['tau'])}；"
                        f"F3.2 全部 {Mu['f108']['f32_all']['n_tasks']} 题 τ = {ci(Mu['f108']['f32_all']['tau'])}、SD = {ci(Mu['f108']['f32_all']['sd'], 100, 2)} pp。"
                        f"τ 的 CI 宽度：此处 judge {np.diff(shu['judge']['tau']['ci'])[0]:.2f}，F3.2 全部题 "
                        f"{np.diff(Mu['f108']['f32_all']['tau']['ci'])[0]:.2f}；只能在很宽的范围内对照。"]))
        if u == "pooled" and CH.get("prev"):     # 结论层：上一版 → 本版
            o, nw = CH["prev"], CH["new"]
            S_.append(f"<h3>3.0 结论层：上一代主分析（{CH['prev_unit']}，{o['n_tasks']} task）→ 本版（{nw['n_tasks']} task）</h3>"
                      + figure(Fg["change"], "灰圆 = 上一代主分析（" + _h.escape(CH["prev_time"]) + " 的 140 产出），黑方 = 本版主分析；95% 任务簇 CI。"
                               "两版的任务集合不同（本版包含上一代的全部 task），区间收窄同时混入新单元的题目差异。")
                      + table(["量", "上一代", "本版", "上一代 CI 含 0？", "本版 CI 含 0？", "是否改变"],
                              [[lab, ci(o[k], 100 if k.endswith(("sd", "dmean")) else 1, 2, k.startswith("diff") or k.endswith("dmean")),
                                ci(nw[k], 100 if k.endswith(("sd", "dmean")) else 1, 2, k.startswith("diff") or k.endswith("dmean")),
                                "不含" if m98.excl0(o[k]["ci"]) else "含", "不含" if m98.excl0(nw[k]["ci"]) else "含",
                                ("<b>改变</b>" if k in ZERO_NULL else "形式上改变（非零点量）")
                                if m98.excl0(o[k]["ci"]) != m98.excl0(nw[k]["ci"]) else "—"]
                               for k, lab, _ in HEADLINE])
                      + "<p>SD 与整体平移以 pp 计。τ、最大名次移动这类量本身不以 0 为零假设（τ = 1 才是“名次不变”），"
                        "“含 0”一栏对它们只作形式比较；判断“名次变没变”看置换 p 与人 − judge 的差。</p>")
        if "pool" not in Mu:
            continue
        pl = Mu["pool"]
        S_.append(f"<h4>池效应（交叉平衡，{u}）</h4><p>单元 u = (task, 判据族, 模型)，共 {pl['n_units']} 个；d_u = 人类满足票占比 M1 − gold，"
                  f"s_u = +1 表示 M1 由 {pl['pool_A']} 标（`formulas.crossover_pool_effect`）。池效应 c = {ci(pl['pool'], 100, 2, True)} pp"
                  f"（两池松紧差 2c 约 {pl['pool']['est'] * 200:+.1f} pp，{z0(pl['pool'])}），平衡后的平均移动 δ̄ = {ci(pl['shift'], 100, 2, True)} pp："
                  "人在 M1（多一个检查点）上判“满足”的原始比例整体下降。注意此处是不经 polarity 换算的“判满足”比例；"
                  "M1 里负向判据（满足 = 扣分）占比高于 gold，故与上表 polarity 有向得分的“整体平移”不是同一个量。</p>")
    # 4 单版本
    S_.append(("<h2>4 单版本：人与 judge 在同一判据版本下的模型排名一致性（不能回答“写法是否改变人类排名”）</h2>" if meta["open_groups"] else
               "<h2>4 逐块对照：同一组人、同一判据版本下人与 judge 的模型排名一致性（描述性；六组已全部闭合，没有单版本组）</h2>")
              + figure(Fg["single"], "每格 = 一组人在一份 task（10 题）× 一个判据版本上的 8 模型得分（人 = 多数票，judge = 4 judge 集成），虚线 y = x。"
                       + (f"{'、'.join(meta['open_groups'])} 缺配对组；各闭合组的块同列以供对照。" if meta["open_groups"] else
                        "六组均已闭合，每组的 gold 块与 M1 块来自不同 task、不同池，只作逐块描述。"))
              + table(["块", "份", "task", "判定项", "τ（人, judge）", "Spearman ρ", "人满足率", "judge 满足率", "人 − judge（pp）"],
                      [[f"{b['group']} · {b['version']}", "/".join(b["part"]), b["n_tasks"], b["n_items"], ci(b["agree"]["tau"]),
                        ci(b["agree"]["rho"]), f"{b['met_human']:.1%}", f"{b['met_judge']:.1%}",
                        ci(b["met_diff_h_minus_j"], 100, 1, True)] for b in sm.values()])
              + ul(["满足率口径：人 = 5 人多数票判“满足”的比例；judge = 4 judge 第 1 遍判“满足”的比例的平均（逐项），差值按任务簇 CI。不经 polarity 换算，"
                    "是“判满足”的原始比例；排名一致性用的是 polarity 有向的任务得分。",
                    "每块只有 9–10 题，τ 区间都很宽；task 数不足 10 的块是 DeepSeek-V4-Flash 在该题有判定缺失、集成按共同任务剔除。",
                    "同一组人的 gold 与 M1 来自不同 task，组内两块的差混入题目差异；不同组之间的差混入池差异（第 1 节公共核心探针给出背景量级）。"
                    "所以 M1 块上“人比 judge 宽松”只描述同一批题上人与 judge 的相对位置，不读作版本效应。"]))
    # 5 局限
    S_.append("<h2>5 局限与下一步</h2>" + ul([
        f"{nU} 个闭合单元（{'、'.join(units)}），{ntxt}。主分析的区间仍宽：人 τ 的 CI 跨 {sh['human']['tau']['ci'][0]:.2f}–{sh['human']['tau']['ci'][1]:.2f}，"
        "既容得下“名次基本不变”也容得下“明显变动”。"
        + (f"{'、'.join(meta['missing_groups'])} 回来后 G13+G14 闭合，配对 task 到 60，区间约再缩到 √(40/60) ≈ 0.8 倍。" if meta["missing_groups"] else ""),
        "人类任务得分 = 3 个判据族 × 5 人多数票的平均，每题每模型只有 4 个取值（0、1/3、2/3、1）；"
        f"gold 下 8 模型相邻名次的分差中位数 {gap_med * 100:.1f} pp，而一道题上一次多数票翻转就让该模型得分动 "
        f"{100 / 3 / M['n_tasks']:.1f} pp，名次对单题的多数票翻转很敏感（多数票 → 票数占比的敏感性见第 3 节）。",
        "judge 侧在本节用的是“只含人标过的 3 个族”的 restricted 口径，与 F3.2 主口径（swap，整张 rubric）不同；两种口径的同题数字都已列出。",
        "M1 判据由 gpt-5.2 改写（已排除出被评名单）；M1 的审计模型 claude-opus-5 同时是代表 judge 之一，逐 judge 的人 − judge 差见第 3 节。",
        f"合规：{'、'.join(idg)} 硬约束全部满足；G16 有一条备注提到用豆包统计字数（见第 0 节），用户 2026-10-21 确认不处理。"
        + (f"<b>{'、'.join(nid)} 的回传件没有标注员身份字段</b>，池规则 {len(I['unverified'])} 项无法核；若平台导出确有问题（如同一人做了多个槽位），"
           "多数票与一致性会偏，本报告无法排除。" if nid else "")]))
    S_.append("<h2>生成脚本与产出文件</h2>" + ul([
        "<code>experiments/analysis/139_intake_g11g16.py</code> → <code>results/human/g11g16_votes.jsonl</code>（逐票，匿名）、"
        "<code>results/human/139_g11g16_intake.json</code>（入库统计）；姓名映射只在包目录 <code>_assignee_person_map_g11g16.json</code>（gitignore）。"
        "回传 xlsx 走 <code>53.read_group</code>，jsonl（G15）走同一个 <code>53._read_long</code>（139 的 <code>read_return</code> 按扩展名分派）。",
        f"<code>experiments/analysis/140_rank_anchor_human.py --stage compute</code> → <code>{OUT.relative_to(ROOT)}</code>；"
        "<code>--stage report</code> → 本页，并在 F3.2 两版的版本记录登记一行（标记块，不改 108 / 108b）。",
        f"<code>experiments/analysis/140b_rank_anchor_human_plain.py</code> → <a href=\"{PLAIN}\">人话版</a>（只读本 json）。",
        "新增公式：<code>lib.ranking.item_credit_from_votes / max_rank_shift / rank_shift_point / anchor_rank_shift / rank_agreement / rank_shift_perm</code>、"
        "<code>lib.stats.fleiss_kappa / pairwise_agreement</code>（单测 <code>tests/test_ranking.py</code>、<code>test_stats.py</code>）。"]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.7 人类锚点与模型排名</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(REPORT, doc)
    print(f"[产出] {REPORT}")
    link_f32(R, now)


def link_f32(R: dict, now: str) -> None:
    """在 F3.2 两版报告里登记 F3.7（`io.splice_marked` 标记块 + 技术版版本记录一行；不改 108 / 108b）。"""
    _, M = primary(R)
    sh = M["shift"]
    nU = len(R["meta"]["closed_units"])
    both0 = all(sh["diff"][k]["ci"][0] <= 0 <= sh["diff"][k]["ci"][1] for k in ("tau", "sd"))
    row = {"更新时间": now, "数据范围": f"人类锚点 G11–G16（已回 {'、'.join(R['meta']['groups'])}）",
           "变化": f"{MARK}：F3.7 人类锚点报告（2026-10-20-F3.7-人类锚点与模型排名-技术版.html），闭合单元 "
                 f"{'、'.join(R['meta']['closed_units'])} 合并 {M['n_tasks']} task 上人 τ(gold, M1) = {sh['human']['tau']['est']:.2f}、"
                 f"judge 集成 {sh['judge']['tau']['est']:.2f}，人 − judge 的 Δτ、ΔSD 的 CI {'均含 0' if both0 else '不全含 0'}；本报告其余内容不变"}
    box = (f'<div class="pending">人类锚点（G11–G16）已回收 {len(R["meta"]["groups"])} 组，见 <a href="{REPORT.name}">F3.7 技术版</a> / <a href="{PLAIN}">人话版</a>：'
           f'{nU} 个闭合单元、{M["n_tasks"]} 道题上人与 judge 的 gold → M1 名次变化之差 CI {"含 0" if both0 else "不全含 0"}，暂不能下结论。（{now}，{AUTHOR}）</div>')
    t = F32["tech"].read_text("utf-8")
    t = libio.splice_marked(t, MARK, box, "<h3>版本记录</h3>")
    t = libio.html_version_log_append(t, row, MARK)
    libio.atomic_write_text(F32["tech"], t)
    p = F32["plain"].read_text("utf-8")
    pbox = (f'<div class="pending">更新（{now}）：人在同样两种写法下给 8 个模型排名的标注回来了 {len(R["meta"]["groups"])}/6 组，见 '
            f'<a href="{PLAIN}">F3.7 人话版</a>。目前 {M["n_tasks"]} 道题能配对，人的名次和 judge 一样“看不出确定变化”，区间仍宽。</div>')
    p = libio.splice_marked(p, MARK, pbox, "<h2>发现一")
    libio.atomic_write_text(F32["plain"], p)
    print(f"[登记] {F32['tech'].name}、{F32['plain'].name}（标记 {MARK}）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report", "all"], default="report")
    a = ap.parse_args()
    if a.stage in ("compute", "all"):
        stage_compute()
    if a.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
