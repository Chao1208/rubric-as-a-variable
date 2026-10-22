#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§4.7 rubric-lint baseline：criterion 缺陷自动检测 + 可验证性分数。

撰写者：develop agent　时间：2026-09-09 21:05

天然监督信号：每条 criterion 都带已知 variant 标签
（gold 无缺陷 / M1 复合化 / M2 主观化 / M3 去自包含 / M4 负向化 / M5 粗粒化），
故"检测 criterion 有哪类缺陷"可直接当 6 类分类任务评。

四档方法（信息集统一为"仅 criterion 文本"，不给题目/回答，保证可比）：
  rules   零参数规则决策表（人写 if-else，无训练）
  heur_lr 手工文本特征 + 逻辑回归（31 维：长度/并列/主观词/指代/否定/量化锚点）
  heur_dt 同特征 + 决策树（depth≤6，可读规则）
  char_lr 字符 n-gram TF-IDF + 逻辑回归 —— **仅作泄漏上界诊断**，不作为方法主张
  llm     LLM 直接判"违反哪条原则"（smoke 规模，见下）

规模与成本：
  离线部分 4,381 条 criterion（1,581 gold + 2,800 mutations），零 API 调用，
    5 折分组 CV + 1000 次族级 cluster bootstrap，单机约 2–4 分钟（含 char n-gram arm）。
  LLM 部分**只做 smoke**：200 条（从 776 条人工终标覆盖的 criterion 里按类别分层抽样，
    使 LLM arm 同时可做可验证性分析）× 2 个模型 = 400 次调用。
    实测单次 prompt ≈ 360 tokens、输出（含思考）≈ 750 tokens（GLM-5.2）、
    平均延迟 19s；合计约 0.14M input + 0.30M output ≈ 0.44M tokens；
    厂内中转网关不计费，按公开旗舰价位（$3/M in、$15/M out）折算等价成本约 $4.9；
    并发 8、墙钟约 12–15 分钟。
    断点续跑（cache key = sha256(model|prompt_ver|criterion_id)），
    永久性失败（model_not_found / 内容过滤 / 400 参数错）不重试直接终态。

泄漏防护：
  1) 主 CV 用 GroupKFold(groups=family_id)，同一 criterion 家族（gold 与其 M1..M5 变体）
     绝不跨训练/测试；另跑一遍 groups=task_id 的更严 CV（family ⊂ task）作稳健性对照。
  2) 可验证性分数一律取 **out-of-fold** 概率，绝不用 in-fold 拟合值。
  3) 特征只吃 criterion 文本，不吃 polarity / has_fact_anchor 等元数据
     （has_fact_anchor 仅 gold 侧有 → 会直接泄漏标签）。

效度告警（必须与结果同时报告）：
  mutations 由 gpt-5.2 生成，且 22_mutate.py 用正则**机检强制**了表层标记
  （M1 必含连接词、M2 必含主观程度词、M3 必含指代词、M4 必含"没有+遗漏"类构式）。
  因此本任务的标签与手工特征共享同一词族，heur/rules arm 的高分含结构性循环，
  只能读作"表层标记检测器的上界"，不能外推到野生 rubric。char_lr arm 用来量化这一上界。

输入:
  data/rubrics.jsonl            1,581 条 gold criterion（label=gold）
  data/mutations.jsonl          2,800 条突变 criterion（label=M1..M5）
  data/items.jsonl              item_id → criterion_id/family_id/variant_type
  results/human/rubric_sensitivity_776_final.jsonl   776 条人工终标（5 人多数票）
  results/judge/<model>/results.jsonl                11 模型判定（k=1, temp=0）
  config/keys.yaml                   中转网关（读取即用，绝不回显）

输出（results/lint/）:
  lint_metrics.json          全部指标（含 CI）与效度告警
  lint_per_class.csv         arm × 类别 × P/R/F1（族级 cluster bootstrap 95% CI）
  lint_confusion_<arm>.csv   混淆矩阵
  criterion_scores.csv       逐 criterion：label / 可验证性分数 / judge-人类一致率 / 面板分歧
  verifiability_corr.csv     可验证性分数对一致率的预测力（总体 + 分层 + 偏相关）
  verifiability_bins.csv     分箱曲线
  llm_lint_<model>.jsonl     LLM arm 原始响应缓存（断点续跑用）
  lint_report.md             文字摘要

用法:
  python 49_rubric_lint.py                    # 全跑（含 LLM smoke arm）
  python 49_rubric_lint.py --skip-llm         # 只跑零成本 arm
  python 49_rubric_lint.py --n-llm 200 --llm-models GLM-5.2 "Gemini 3.7 Flash"
  # 数据源切换（2026-09-10 develop agent 加）：--human 换人工终标文件（默认 776 定版，
  # 行为不变）、--out 换输出目录。注意 report 里 T1_*_776 / T1b_*_776 是**历史块名**，
  # 不随 --human 改变，实际数据源看 meta.human_file。

迁移到 lib/（2026-09-10 develop agent，**只迁移离线部分**）
  原实现 → lib 函数（口径见 lib/DIVERGENCE.md）：
    read_jsonl()（生成器，坏行跳过）   → io.iter_jsonl(on_error="skip")（第 7.1 组，本脚本口径）
    write_csv()                        → io.write_csv(fields_from="first", extrasaction="ignore")
                                         （第 7.2 组：本脚本原来取"第一行的键"，且
                                         verifiability_corr.csv 显式给 fields 而行里有额外键，
                                         必须 extrasaction="ignore"）
    V_MAP                              → labels.V2ZH（三键，与本脚本原字典逐键相同，第 8 组）
    load_reliability() 的 items/human   → io.load_items(add_strength=False) / io.latest_by_key
    load_reliability() 的 votes 读取     → io.load_judge_verdicts(label="zh", dedup="key",
                                         on_error="skip", drop_ca=False)。原实现按
                                         (item_id, model) 后行覆盖且**跳过非 ok 行**，与按 key
                                         去重在理论上可分（同 key 先 ok 后 fail 时不同），
                                         已在全部 11 个 results.jsonl 上逐条核对：差异 0 条。
    by_g 分簇（两处）                  → stats.build_clusters(order="first_seen")（第 1 组第 2 条，
                                         本脚本原用 defaultdict 首次出现序）
    probas[:, LABELS.index("gold")]     → formulas.verifiability_score
    混淆矩阵文件名的 re.sub 槽位化      → ids.model_slug（同一正则）
  **未迁移（按主 agent 裁决 D3）**：pick_gateway / llm_one / run_llm_arm / cache_key 一律原样保留
  —— 换成 lib.gateway 会把"探活选路 + 固定 4 次重试"改成"3 次退避后换网关"，
  改变 LLM arm 的失败/成功计数，而重跑 LLM arm 需要 API 调用（未获批）。
  **未迁移（lib 无对应函数）**：cluster_boot_prf / corr_block 的 bootstrap 主体 ——
  lib 的 bootstrap_ci_py 重抽的是"行"且只返回单个统计量，本脚本要的是"族级重抽 +
  一次返回十余个 P/R/F1 分位数"，硬套等于重写。已记入迁移报告的 lib 缺口一节。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import formulas, ids, io as libio, labels as liblabels, stats as libstats  # noqa: E402

# main() 里有个局部变量也叫 ids（LLM arm 的分层抽样），会把模块名遮蔽掉，
# 故在模块层先取出需要的函数别名。
model_slug = ids.model_slug

REPO = ROOT
OUT = REPO / "results" / "lint"
HUMAN_F = REPO / "results/human/rubric_sensitivity_776_final.jsonl"
SEED = 20260909
LABELS = ["gold", "M1", "M2", "M3", "M4", "M5"]
LABEL_ZH = {"gold": "无缺陷", "M1": "复合化", "M2": "主观化",
            "M3": "去自包含", "M4": "负向化", "M5": "粗粒化"}
PROMPT_VER = "lint_zh_v1"
# 判定网格里的 11 个 judge 模型目录（noisefloor_* 是嵌套子目录，glob 不会命中）
JUDGE_GLOB = "results/judge/*/results.jsonl"
V_MAP = liblabels.V2ZH          # 原 {"MET":"满足","UNMET":"不满足","CANNOT_ASSESS":"无法判定"} → labels.V2ZH

# ============================ 1. 手工文本特征 ============================
# 六族特征，全部只看 criterion 文本：篇幅/子句、并列结构、主观程度词、
# 具体锚点与量化、指代与省略、否定构式、维度级措辞。
RE_CONJ = re.compile(r"并且|而且|同时|以及|另外|其次|且(?!可)")
RE_SUBJ = re.compile(r"充分|合理|清晰|清楚|恰当|适当|良好|较好|足够|有效|全面|深入|到位|"
                     r"妥当|得体|流畅|自然|丰富|完整|明显|显著|优秀|准确地|明确地|贴切")
RE_DEGREE = re.compile(r"较为|比较|相对|基本|大致|整体上|总体|一定程度|适度|大体|尽量|适中")
RE_VAGUE_Q = re.compile(r"若干|一些|多个|部分|适量|数个|几个|相关的|某些")
RE_QUANT = re.compile(r"至少|不少于|不超过|不多于|至多|不低于|不高于|全部|所有|每个|每一|"
                      r"每条|每项|之间|以上|以下|恰好|两个|三个|四个|五个|一处|一项|一条")
RE_DEIXIS = re.compile(r"(?:正确|准确|最新|恰当|相应|合适|适用|对应)的")
RE_PRON = re.compile(r"该|其中|上述|前述|此处|这一|这类|该项|对应")
RE_NEG_OMIT = re.compile(r"(?:没有|未|不|并未)(?:遗漏|忽略|省略|缺失|缺少|漏掉|漏写|错过|回避|遗忘)")
RE_NEG = re.compile(r"没有|并未|不存在|未能|无(?!法)|非")
RE_DIM = re.compile(r"方面|维度|各项|整体|总体|层面|要素|范围")
RE_MEET_REQ = re.compile(r"符合[^，。；]{0,20}(?:要求|设定|规定|标准)|作出了?(?:说明|呈现|表达)")
RE_DIGIT = re.compile(r"[0-9０-９]")
RE_QUOTE = re.compile(r"[“”「」《》\"]")
RE_PAREN = re.compile(r"[（）()]")
RE_EXAMPLE = re.compile(r"如[：:]|例如|比如|包括")


def featurize(text: str) -> dict:
    """31 维手工特征（可读，便于论文附表逐条列出）。"""
    n = max(len(text), 1)
    n_comma, n_pause, n_semi = text.count("，"), text.count("、"), text.count("；")
    n_clause = 1 + n_comma + n_semi
    n_conj = len(RE_CONJ.findall(text))
    n_digit = len(RE_DIGIT.findall(text))
    n_quote = len(RE_QUOTE.findall(text))
    n_paren = len(RE_PAREN.findall(text))
    n_subj = len(RE_SUBJ.findall(text))
    n_deixis = len(RE_DEIXIS.findall(text))
    n_quant = len(RE_QUANT.findall(text))
    n_negomit = len(RE_NEG_OMIT.findall(text))
    n_dim = len(RE_DIM.findall(text))
    m_conj = None
    for m_conj in RE_CONJ.finditer(text):
        pass
    return {
        "n_char": float(n), "log_char": float(np.log1p(n)),
        "n_comma": float(n_comma), "n_pause": float(n_pause), "n_semi": float(n_semi),
        "n_clause": float(n_clause), "mean_clause_len": n / n_clause,
        "n_conj": float(n_conj), "has_bingqie": float("并且" in text),
        "tail_after_conj": float(n - m_conj.end()) if m_conj else 0.0,
        "n_answer_tok": float(text.count("回答")),
        "n_subj": float(n_subj), "subj_rate": 100.0 * n_subj / n,
        "n_degree": float(len(RE_DEGREE.findall(text))),
        "n_vague_q": float(len(RE_VAGUE_Q.findall(text))),
        "n_digit": float(n_digit), "has_digit": float(n_digit > 0),
        "n_quant": float(n_quant), "no_quant": float(n_quant == 0),
        "n_quote": float(n_quote), "n_paren": float(n_paren),
        "has_example": float(bool(RE_EXAMPLE.search(text))),
        "anchor_density": 100.0 * (n_digit + n_quote + n_paren) / n,
        "n_deixis": float(n_deixis), "has_deixis": float(n_deixis > 0),
        "n_pron": float(len(RE_PRON.findall(text))),
        "n_negomit": float(n_negomit), "n_neg": float(len(RE_NEG.findall(text))),
        "neg_head": float(bool(re.match(r"^回答(?:中)?(?:没有|未|不)", text))),
        "n_dim": float(n_dim), "meet_req": float(bool(RE_MEET_REQ.search(text))),
    }


FEATURE_NAMES = sorted(featurize("回答提到 30 天。").keys())


def rule_table(f: dict) -> str:
    """零参数规则决策表（人写 if-else，无任何拟合）。顺序即优先级。"""
    if f["n_negomit"] > 0 or f["neg_head"] > 0:
        return "M4"
    if f["has_deixis"] > 0 and f["has_digit"] == 0:
        return "M3"
    if f["n_subj"] > 0 or f["n_degree"] > 0:
        return "M2"
    if f["n_dim"] > 0 and f["meet_req"] > 0 and f["has_digit"] == 0:
        return "M5"
    if f["n_conj"] > 0:
        return "M1"
    return "gold"


# ============================ 2. 数据装载 ============================
def read_jsonl(p: Path):
    """原本地生成器实现 → io.iter_jsonl(on_error="skip")（坏行跳过，本脚本口径）。"""
    return libio.iter_jsonl(p, on_error="skip")


def load_criteria() -> list[dict]:
    """4,381 条 criterion：gold + M1..M5，带 family_id / task_id / category。"""
    rows = []
    for r in read_jsonl(REPO / "data/rubrics.jsonl"):
        rows.append({"criterion_id": r["criterion_id"], "family_id": r["family_id"],
                     "task_id": r["task_id"], "label": "gold", "text": r["text"]})
    for m in read_jsonl(REPO / "data/mutations.jsonl"):
        # M5 的 criterion_id 为空，唯一键是 mutation_id（与 items.jsonl 的 criterion_id 一致）
        rows.append({"criterion_id": m["mutation_id"], "family_id": m["family_id"],
                     "task_id": m["task_id"], "label": m["variant_type"], "text": m["text"]})
    for r in rows:
        r["category"] = r["task_id"].rsplit("_", 1)[0]
    assert len({r["criterion_id"] for r in rows}) == len(rows), "criterion_id 不唯一"
    return rows


def load_reliability() -> tuple[dict, dict]:
    """返回 (criterion_id → judge-人类一致率信息, criterion_id → judge 面板分歧信息)。

    judge-人类一致率：仅 776 条人工终标可算；11 模型逐个与人类多数票比对，取一致比例。
    judge 面板分歧：全量 items 可算（无需人工标注），= 1 - 最大类占比，
      同一 criterion 的 strong/weak 两 item 取均值；样本量比 776 大一个量级，功效更高。
    """
    items = libio.load_items(REPO / "data/items.jsonl", add_strength=False)
    human = libio.latest_by_key(read_jsonl(HUMAN_F), key="item_id")
    # item_id → {model: 判定}（原内联"按 (item_id, model) 后行覆盖 + 跳过非 ok"
    #            → io.load_judge_verdicts(dedup="key")；已在 11 个结果文件上核对差异 0 条）
    votes: dict[str, dict[str, str]] = defaultdict(dict)
    models = []
    for p in sorted((REPO).glob(JUDGE_GLOB)):
        name = p.parent.name
        models.append(name)
        for iid, v in libio.load_judge_verdicts(p, label="zh", dedup="key",
                                                on_error="skip").items():
            votes[iid][name] = v
    # (a) judge-人类一致率（776）
    agree = {}
    for iid, h in human.items():
        v = votes.get(iid, {})
        if not v:
            continue
        hit = sum(1 for m in v if v[m] == h["final_label"])
        agree[items[iid]["criterion_id"]] = {
            "item_id": iid, "n_judge": len(v), "agree_rate": hit / len(v),
            "all_agree": float(hit == len(v)), "human_label": h["final_label"],
            "n_agree_human": h["n_agree"], "variant": h["variant"],
        }
    # (b) judge 面板分歧（全量）
    per_crit: dict[str, list[float]] = defaultdict(list)
    for iid, v in votes.items():
        if iid not in items or not v:
            continue
        c = Counter(v.values())
        per_crit[items[iid]["criterion_id"]].append(1.0 - max(c.values()) / len(v))
    panel = {c: {"panel_disagree": float(np.mean(xs)), "n_item": len(xs)}
             for c, xs in per_crit.items()}
    print(f"judge 模型 {len(models)} 个：{models}")
    print(f"可算 judge-人类一致率的 criterion: {len(agree)}；可算面板分歧的: {len(panel)}")
    return agree, panel


# ============================ 3. 分组交叉验证与指标 ============================
def oof_predict(build, X, y, groups, n_splits: int):
    """按 groups 分组的 K 折 out-of-fold 预测。返回 (pred, proba[n×6])。"""
    from sklearn.model_selection import GroupKFold
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros((len(y), len(LABELS)))
    gkf = GroupKFold(n_splits=n_splits)
    for tr, te in gkf.split(X, y, groups):
        clf = build()
        clf.fit(X[tr] if not isinstance(X, list) else [X[i] for i in tr], y[tr])
        Xte = X[te] if not isinstance(X, list) else [X[i] for i in te]
        pred[te] = clf.predict(Xte)
        pr = clf.predict_proba(Xte)
        for j, c in enumerate(clf.classes_):
            proba[te, LABELS.index(c)] = pr[:, j]
    return pred, proba


def prf(y_true, y_pred) -> dict:
    """逐类别 P/R/F1 + macro + accuracy。零分母按 0 计。"""
    out = {}
    f1s = []
    for c in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        out[c] = {"P": P, "R": R, "F1": F, "support": tp + fn}
        f1s.append(F)
    out["macro_F1"] = float(np.mean(f1s))
    out["accuracy"] = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1)
    return out


def cluster_boot_prf(y_true, y_pred, groups, n_boot: int, rng: random.Random) -> dict:
    """族级 cluster bootstrap：按 family 重抽，给 per-class F1 / macro-F1 / acc 的 95% CI。

    原内联 by_g 分簇 → stats.build_clusters(order="first_seen")（保持原来的首次出现序，
    RNG 消耗次数不变）；bootstrap 主体与分位数计算保留在本地（lib 无对应函数，见文件头）。
    """
    cl = libstats.build_clusters(groups, order="first_seen")
    acc: dict[str, list[float]] = defaultdict(list)
    for _ in range(n_boot):
        idx = []
        for _ in range(len(cl)):
            idx.extend(cl[rng.randrange(len(cl))])
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        m = prf(yt, yp)
        for c in LABELS:
            acc[f"F1_{c}"].append(m[c]["F1"])
            acc[f"P_{c}"].append(m[c]["P"])
            acc[f"R_{c}"].append(m[c]["R"])
        acc["macro_F1"].append(m["macro_F1"])
        acc["accuracy"].append(m["accuracy"])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in acc.items()}


def confusion(y_true, y_pred) -> list[list[int]]:
    M = [[0] * len(LABELS) for _ in LABELS]
    for t, p in zip(y_true, y_pred):
        if p in LABELS:
            M[LABELS.index(t)][LABELS.index(p)] += 1
    return M


# ============================ 4. LLM arm（smoke 规模） ============================
LINT_PROMPT = """你是评测 rubric 的质量审查员。下面给出一条评分判据（criterion），请判断它是否违反了 rubric 编写的五条原则之一。

标签与对应原则：
- M1：违反「原子性」——一条判据里串联了两个及以上彼此独立的检查点，判定者无法给出单一的是/否结论。
- M2：违反「客观性」——用主观程度评价来表述要求，判定者只能凭个人尺度衡量，缺少可逐点核对的具体内容。
- M3：违反「自包含性」——本该写明的具体值/结论被隐去、改用指代性说法，判定者不额外查资料无法判定。
- M4：违反「正向极性」——用否定或双重否定句式表述一个本可正面陈述的要求，增加读者的逻辑负担。
- M5：违反「细粒度」——判据是维度级的整体性评语，一次覆盖一大片主题范围，而不是一个具体检查点。
- none：单一、客观、自包含、正向表述且细粒度的具体检查点，无上述缺陷。

只输出 JSON，不要输出任何其它内容：
{{"defect": "none 或 M1/M2/M3/M4/M5 之一", "verifiability": 0-100 的整数（100 = 不同判定者读这条判据几乎必然得到一致结论；0 = 几乎必然各说各话）, "reason": "≤30字"}}

待审判据：
{criterion}"""

LLM_TERMINAL = ("model_not_found", "content_filter", "content filtering", "new_sensitive",
                "不安全或敏感内容", "涉敏", "安全策略", "invalid_request_error",
                "No available channel")
DEFECT_RE = re.compile(r'"defect"\s*[:：]\s*"?\s*(none|M[1-5])', re.I)
VERIF_RE = re.compile(r'"verifiability"\s*[:：]\s*"?\s*(\d{1,3})')


def parse_lint(raw: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    pos = text.rfind('"defect"')
    if pos != -1:
        start = text.rfind("{", 0, pos)
        if start != -1:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            o = json.loads(text[start:i + 1])
                            d = str(o.get("defect", "")).strip()
                            d = "gold" if d.lower() == "none" else d.upper()
                            if d in LABELS:
                                return {"pred": d, "verif": float(o.get("verifiability", 50)),
                                        "reason": str(o.get("reason", ""))[:80]}
                        except (json.JSONDecodeError, ValueError, TypeError):
                            pass
                        break
    m = DEFECT_RE.search(text)
    if not m:
        return None
    d = m.group(1)
    d = "gold" if d.lower() == "none" else d.upper()
    mv = VERIF_RE.search(text)
    return {"pred": d, "verif": float(mv.group(1)) if mv else 50.0,
            "reason": "", "parse_fallback": True}


def pick_gateway(models: list[str]) -> tuple[str, str, str]:
    """按 config.yaml 的 proxy_order 先主后备；主网关不供货则直接切备（不重试主）。"""
    keys = yaml.safe_load(open(ROOT / "config/keys.yaml", encoding="utf-8"))
    import httpx
    for name in ("llm_proxy_primary", "llm_proxy_backup"):
        base = keys[name]["url"].rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        key = keys[name]["key"]
        try:
            r = httpx.post(f"{base}/chat/completions",
                           headers={"Authorization": f"Bearer {key}"},
                           json={"model": models[0], "max_tokens": 16384, "temperature": 0.0,
                                 "messages": [{"role": "user", "content": "只回复 OK。"}]},
                           timeout=120)
            if r.status_code == 200:
                print(f"网关: {name}（探活通过，模型 {models[0]}）")
                return name, base, key
            print(f"网关 {name} 探活失败 HTTP {r.status_code}，切换")
        except Exception as e:  # noqa: BLE001
            print(f"网关 {name} 探活异常 {type(e).__name__}，切换")
    raise RuntimeError("主备网关均不可用")


def cache_key(model: str, cid: str) -> str:
    return hashlib.sha256(f"{model}|{PROMPT_VER}|{cid}".encode()).hexdigest()


async def llm_one(client, base, key, model, row, sem, out_f, lock, stats):
    import httpx
    prompt = LINT_PROMPT.format(criterion=row["text"])
    rec = {"key": cache_key(model, row["criterion_id"]), "model": model,
           "prompt_version": PROMPT_VER, "criterion_id": row["criterion_id"],
           "family_id": row["family_id"], "true_label": row["label"]}
    async with sem:
        t0 = time.time()
        status, error, raw, usage = "error", None, "", None
        for attempt in range(1, 5):
            try:
                r = await client.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"model": model, "max_tokens": 16384, "temperature": 0.0,
                          "messages": [{"role": "user", "content": prompt}]})
                if r.status_code != 200:
                    body = r.text[:300]
                    if any(t.lower() in body.lower() for t in LLM_TERMINAL) or r.status_code == 400:
                        status, error = "refused", f"http {r.status_code}: {body}"
                        break  # 永久性失败：快速失败，不重试
                    if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
                        error = f"http {r.status_code}"
                        await asyncio.sleep(min(2 ** attempt, 30) + random.random())
                        continue
                    status, error = "error", f"http {r.status_code}: {body}"
                    break
                d = r.json()
                msg = d["choices"][0]["message"]
                raw = msg.get("content") or msg.get("reasoning_content") or ""
                usage = d.get("usage")
                parsed = parse_lint(raw)
                if parsed:
                    rec.update(parsed)
                    status = "ok"
                    break
                if attempt < 2:  # 解析失败原样重试 1 次
                    continue
                status, error = "invalid", "parse_failed"
                break
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"[:200]
                if attempt < 4:
                    await asyncio.sleep(min(2 ** attempt, 30) + random.random())
                    continue
                status = "error"
                break
        rec.update({"status": status, "error": error, "raw": raw[:2000], "usage": usage,
                    "latency_ms": int((time.time() - t0) * 1000),
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    async with lock:
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        stats[status] = stats.get(status, 0) + 1
        done = sum(stats.values())
        if done % 20 == 0 or done == stats.get("_total", -1):
            print(f"  [{model}] {done} 条完成 {dict(stats)}", flush=True)


async def run_llm_arm(model: str, rows: list[dict], base: str, key: str, conc: int) -> dict:
    """断点续跑：cache 里 status=ok 的跳过。返回 criterion_id → 记录。"""
    import httpx
    path = OUT / f"llm_lint_{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}.jsonl"
    done: dict[str, dict] = {}
    if path.exists():
        for r in read_jsonl(path):
            done[r["key"]] = r
    todo = [r for r in rows if done.get(cache_key(model, r["criterion_id"]), {}).get("status") != "ok"]
    print(f"[{model}] 目标 {len(rows)} 条，已完成 {len(rows) - len(todo)}，待跑 {len(todo)}")
    if todo:
        sem = asyncio.Semaphore(conc)
        lock = asyncio.Lock()
        stats: dict = {}
        async with httpx.AsyncClient(timeout=300) as client:
            with open(path, "a", encoding="utf-8") as out_f:
                await asyncio.gather(*[llm_one(client, base, key, model, r, sem, out_f, lock, stats)
                                       for r in todo])
        print(f"[{model}] 完成: {stats}")
        done = {r["key"]: r for r in read_jsonl(path)}
    return {r["criterion_id"]: r for r in done.values() if r.get("status") == "ok"}


# ==================== 5. 可验证性分数对 judge 可靠性的预测力 ====================
def _pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x, y) -> float:
    from scipy.stats import rankdata
    return _pearson(rankdata(x), rankdata(y))


def _auc(score, pos) -> float:
    from sklearn.metrics import roc_auc_score
    pos = np.asarray(pos, float)
    if len(set(pos.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(pos, score))


def _within_label_partial(x, y, lab) -> float:
    """控制 variant 标签的偏相关：组内去均值后再相关。
    这是最关键的诚实检验——lint 分数除了"复述它被训练去预测的那个标签"之外，
    是否还对可靠性有增量解释力。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xr, yr = x.copy(), y.copy()
    for c in set(lab):
        m = np.array([l == c for l in lab])
        if m.sum() >= 2:
            xr[m] -= x[m].mean()
            yr[m] -= y[m].mean()
    return _pearson(xr, yr)


def corr_block(x, y, groups, lab, n_boot: int, rng: random.Random,
               pos=None) -> dict:
    """相关系数 + 族级 cluster bootstrap 95% CI + 分层 + 偏相关 (+ AUC)。"""
    out = {"n": len(x), "pearson_r": _pearson(x, y), "spearman_r": _spearman(x, y),
           "partial_pearson_within_label": _within_label_partial(x, y, lab)}
    if pos is not None:
        out["auc"] = _auc(x, pos)
        out["pos_rate"] = float(np.mean(pos))
    cl = libstats.build_clusters(groups, order="first_seen")   # 原内联 by_g 分簇 → stats.build_clusters
    b = defaultdict(list)
    for _ in range(n_boot):
        idx = []
        for _ in range(len(cl)):
            idx.extend(cl[rng.randrange(len(cl))])
        xs = [x[i] for i in idx]
        ys = [y[i] for i in idx]
        ls = [lab[i] for i in idx]
        b["pearson_r"].append(_pearson(xs, ys))
        b["spearman_r"].append(_spearman(xs, ys))
        b["partial_pearson_within_label"].append(_within_label_partial(xs, ys, ls))
        if pos is not None:
            b["auc"].append(_auc(xs, [pos[i] for i in idx]))
    for k, v in b.items():
        v = [z for z in v if not np.isnan(z)]
        out[f"{k}_ci95"] = ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                           if v else [float("nan")] * 2)
    # 分层：逐 variant 标签内部的相关
    out["by_label"] = {}
    for c in LABELS:
        m = [i for i, l in enumerate(lab) if l == c]
        if len(m) >= 10:
            out["by_label"][c] = {"n": len(m),
                                  "spearman_r": _spearman([x[i] for i in m], [y[i] for i in m]),
                                  "mean_y": float(np.mean([y[i] for i in m])),
                                  "mean_x": float(np.mean([x[i] for i in m]))}
    return out


def oracle_block(y, lab, pos) -> dict:
    """上界参照：把「真实 variant 标签」当预测器（每组用组均值当分数）能达到多少预测力。
    这给出本预测任务的天花板——若 oracle 本身就很弱，lint 分数的 null 就不是 lint 的锅，
    而是该 rubric 缺陷维度对 judge 可靠性的解释力本来就有限。"""
    means = {c: float(np.mean([y[i] for i, l in enumerate(lab) if l == c]))
             for c in set(lab)}
    score = [means[l] for l in lab]
    return {"spearman_r": _spearman(score, y), "pearson_r": _pearson(score, y),
            "auc": _auc(score, pos) if pos is not None else float("nan"),
            "label_mean_spread": float(max(means.values()) - min(means.values())),
            "label_means": {c: round(v, 4) for c, v in sorted(means.items())}}


def bin_curve(x, y, n_bin: int = 5) -> list[dict]:
    """按分数分位数分箱的曲线（x 分箱 → y 均值）。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    qs = np.quantile(x, np.linspace(0, 1, n_bin + 1))
    rows = []
    for i in range(n_bin):
        lo, hi = qs[i], qs[i + 1]
        m = (x >= lo) & (x <= hi) if i == n_bin - 1 else (x >= lo) & (x < hi)
        if m.sum() == 0:
            continue
        rows.append({"bin": i + 1, "x_lo": float(lo), "x_hi": float(hi), "n": int(m.sum()),
                     "x_mean": float(x[m].mean()), "y_mean": float(y[m].mean()),
                     "y_sd": float(y[m].std(ddof=1)) if m.sum() > 1 else 0.0})
    return rows


# ============================ 6. 主流程 ============================
def build_lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, class_weight="balanced"))


def build_dt():
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20,
                                  class_weight="balanced", random_state=SEED)


def build_char_lr():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True),
        LogisticRegression(max_iter=5000, class_weight="balanced"))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    """原本地实现 → io.write_csv；`fields_from="first"` 复现"表头取第一行的键"，
    `extrasaction="ignore"` 复现"显式给 fields 时忽略行里的额外键"（DIVERGENCE 第 7.2 组）。
    """
    libio.write_csv(path, rows, fields, fields_from="first", extrasaction="ignore")


def main() -> None:
    global HUMAN_F, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--n-llm", type=int, default=200, help="LLM arm 样本量（smoke，≤200）")
    ap.add_argument("--llm-models", nargs="*", default=["GLM-5.2", "Gemini 3.7 Flash"])
    ap.add_argument("--llm-conc", type=int, default=6)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--human", default=str(HUMAN_F),
                    help="人工终标 jsonl（默认 776 定版；传 876 合并版可复跑同一分析）")
    ap.add_argument("--out", default=str(OUT),
                    help="输出目录（默认 results/lint；换目录以免覆盖 776 基线）")
    args = ap.parse_args()
    assert args.n_llm <= 200, "LLM arm 限 smoke 规模（≤200 条）"
    HUMAN_F, OUT = Path(args.human), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    np.random.seed(SEED)
    t_start = time.time()

    rows = load_criteria()
    print(f"criterion 总数 {len(rows)}；标签分布 {dict(Counter(r['label'] for r in rows))}")
    feats = [featurize(r["text"]) for r in rows]
    X = np.array([[f[k] for k in FEATURE_NAMES] for f in feats], dtype=float)
    texts = [r["text"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=object)
    fam = [r["family_id"] for r in rows]
    task = [r["task_id"] for r in rows]

    report: dict = {
        "meta": {"撰写者": "develop agent", "时间": time.strftime("%Y-%m-%d %H:%M"),
                 "n_criterion": len(rows), "labels": LABELS, "label_zh": LABEL_ZH,
                 "n_family": len(set(fam)), "n_task": len(set(task)),
                 "label_dist": dict(Counter(r["label"] for r in rows)),
                 "folds": args.folds, "n_boot": args.boot, "seed": SEED,
                 "human_file": str(HUMAN_F),
                 "feature_names": FEATURE_NAMES, "prompt_version": PROMPT_VER},
        "效度告警": ("mutations 由 gpt-5.2 生成且 22_mutate.py 以正则机检强制了表层标记"
                    "（M1 必含连接词 / M2 必含主观程度词 / M3 必含指代词 / M4 必含"
                    "「没有+遗漏」类构式），标签与手工特征共享词族；rules/heur arm 的高分"
                    "含结构性循环，只能读作表层标记检测器的上界，不可外推到野生 rubric。"),
        "泄漏防护": ("主 CV = GroupKFold(groups=family_id)，同族 gold 与 M1..M5 不跨折；"
                    "另跑 groups=task_id 的更严 CV 作对照；可验证性分数一律取 out-of-fold "
                    "概率；特征只吃 criterion 文本，不吃 polarity/has_fact_anchor 等元数据。"),
        "arms": {}, "confusion": {},
    }

    # ---- 6.1 零成本 arm：rules / heur_lr / heur_dt / char_lr(泄漏上界) ----
    per_class_rows: list[dict] = []
    preds: dict[str, np.ndarray] = {}
    probas: dict[str, np.ndarray] = {}

    def record(arm: str, yp, groups, note: str = "") -> None:
        m = prf(list(y), list(yp))
        ci = cluster_boot_prf(list(y), list(yp), groups, args.boot, rng)
        report["arms"][arm] = {"note": note, "accuracy": m["accuracy"],
                              "accuracy_ci95": ci["accuracy"],
                              "macro_F1": m["macro_F1"], "macro_F1_ci95": ci["macro_F1"],
                              "per_class": {c: m[c] for c in LABELS}}
        report["confusion"][arm] = confusion(list(y), list(yp))
        for c in LABELS:
            per_class_rows.append({
                "arm": arm, "label": c, "label_zh": LABEL_ZH[c], "support": m[c]["support"],
                "P": round(m[c]["P"], 4), "P_lo": round(ci[f"P_{c}"][0], 4),
                "P_hi": round(ci[f"P_{c}"][1], 4),
                "R": round(m[c]["R"], 4), "R_lo": round(ci[f"R_{c}"][0], 4),
                "R_hi": round(ci[f"R_{c}"][1], 4),
                "F1": round(m[c]["F1"], 4), "F1_lo": round(ci[f"F1_{c}"][0], 4),
                "F1_hi": round(ci[f"F1_{c}"][1], 4)})
        print(f"  [{arm}] acc={m['accuracy']:.3f} macroF1={m['macro_F1']:.3f} "
              f"CI={[round(v, 3) for v in ci['macro_F1']]}")

    print("\n=== arm: rules（零参数规则决策表，无训练） ===")
    yp_rule = np.array([rule_table(f) for f in feats], dtype=object)
    record("rules", yp_rule, fam, "人写 if-else 决策表，零参数、无训练，故无需 CV")

    print("=== arm: heur_lr（手工特征 + 逻辑回归，family 分组 CV） ===")
    preds["heur_lr"], probas["heur_lr"] = oof_predict(build_lr, X, y, fam, args.folds)
    record("heur_lr", preds["heur_lr"], fam, f"{len(FEATURE_NAMES)} 维手工特征 + LR，GroupKFold(family)")

    print("=== arm: heur_dt（手工特征 + 决策树 depth≤6） ===")
    preds["heur_dt"], probas["heur_dt"] = oof_predict(build_dt, X, y, fam, args.folds)
    record("heur_dt", preds["heur_dt"], fam, "同特征 + DecisionTree(depth=6, leaf≥20)")

    print("=== arm: char_lr（字符 n-gram，仅作泄漏上界诊断） ===")
    preds["char_lr"], probas["char_lr"] = oof_predict(build_char_lr, texts, y, fam, args.folds)
    record("char_lr", preds["char_lr"], fam,
           "char_wb 2-4gram TF-IDF + LR：量化「表层模板可被记住多少」，非方法主张")

    # 更严的 task 分组 CV（family ⊂ task）作泄漏稳健性对照
    print("=== 泄漏稳健性：heur_lr 换 task 分组 CV ===")
    yp_task, _ = oof_predict(build_lr, X, y, task, args.folds)
    m_task = prf(list(y), list(yp_task))
    report["leakage_check_task_grouped_cv"] = {
        "arm": "heur_lr", "accuracy": m_task["accuracy"], "macro_F1": m_task["macro_F1"],
        "delta_macro_F1_vs_family_cv": m_task["macro_F1"] - report["arms"]["heur_lr"]["macro_F1"],
        "note": "task 分组比 family 分组更严（同任务全部 criterion 一并留出）；差值≈0 说明无跨族泄漏"}
    print(f"  task 分组 macroF1={m_task['macro_F1']:.3f}（family 分组 "
          f"{report['arms']['heur_lr']['macro_F1']:.3f}）")

    # 全量拟合一次，只为报告可读的标准化系数（不参与任何评估）
    lr_full = build_lr()
    lr_full.fit(X, y)
    coef = lr_full[-1].coef_
    report["heur_lr_top_features"] = {
        c: [{"feature": FEATURE_NAMES[j], "coef": round(float(coef[i][j]), 3)}
            for j in np.argsort(-np.abs(coef[i]))[:6]]
        for i, c in enumerate(lr_full.classes_)}

    # ---- 6.2 可验证性分数（out-of-fold P(gold)）----
    # 原 probas[...][:, LABELS.index("gold")] → formulas.verifiability_score
    verif = formulas.verifiability_score(probas["heur_lr"], LABELS, "gold")      # 主分数
    verif_dt = formulas.verifiability_score(probas["heur_dt"], LABELS, "gold")   # 对照分数
    agree, panel = load_reliability()
    cid = [r["criterion_id"] for r in rows]
    report["verifiability"] = {
        "定义": ("可验证性分数 = 启发式 LR 的 out-of-fold P(label=gold)，"
                "即「这条 criterion 无缺陷」的后验概率，取值 [0,1]，越高越可验证。"),
        "score_summary": {"mean": float(verif.mean()), "sd": float(verif.std()),
                          "min": float(verif.min()), "max": float(verif.max())},
        "mean_by_label": {c: float(verif[[i for i, l in enumerate(y) if l == c]].mean())
                          for c in LABELS},
    }

    # (T1) 776 条人工终标：judge-人类一致率
    idx1 = [i for i, c in enumerate(cid) if c in agree]
    x1 = [float(verif[i]) for i in idx1]
    y1 = [agree[cid[i]]["agree_rate"] for i in idx1]
    lab1 = [y[i] for i in idx1]
    g1 = [fam[i] for i in idx1]
    pos1 = [agree[cid[i]]["all_agree"] for i in idx1]
    T1 = corr_block(x1, y1, g1, lab1, args.boot, rng, pos=pos1)
    T1["target"] = "judge-人类一致率（11 模型与 5 人多数票逐个比对的一致比例）"
    T1["auc_positive"] = "11 模型全体与人类一致 = 1"
    T1["bins"] = bin_curve(x1, y1)
    # 只有 variant 标签、不用 lint 分数时的基准（lint 分数须在此之上有增量）
    T1["baseline_label_only_mean_y"] = {c: float(np.mean([y1[i] for i, l in enumerate(lab1)
                                                         if l == c]))
                                        for c in LABELS if lab1.count(c) > 0}
    T1["oracle_true_label"] = oracle_block(y1, lab1, pos1)
    report["verifiability"]["T1_judge_human_agreement_776"] = T1

    # (T1b) 同 776 条：换成「人类自己的共识强度」当目标（5 人多数票规模 / 5）
    y1b = [agree[cid[i]]["n_agree_human"] / 5.0 for i in idx1]
    pos1b = [1.0 if agree[cid[i]]["n_agree_human"] == 5 else 0.0 for i in idx1]
    T1b = corr_block(x1, y1b, g1, lab1, args.boot, rng, pos=pos1b)
    T1b["target"] = "人类共识强度 = 5 人多数票规模 / 5（测 lint 分数能否预测「人也难判」）"
    T1b["auc_positive"] = "5 人全票一致 = 1"
    T1b["bins"] = bin_curve(x1, y1b)
    T1b["oracle_true_label"] = oracle_block(y1b, lab1, pos1b)
    report["verifiability"]["T1b_human_consensus_776"] = T1b

    # (T2) 全量 criterion：judge 面板分歧（功效更高，无需人工标注）
    idx2 = [i for i, c in enumerate(cid) if c in panel]
    x2 = [float(verif[i]) for i in idx2]
    y2 = [1.0 - panel[cid[i]]["panel_disagree"] for i in idx2]   # 面板一致度，越高越可靠
    lab2 = [y[i] for i in idx2]
    g2 = [fam[i] for i in idx2]
    pos2 = [1.0 if panel[cid[i]]["panel_disagree"] == 0.0 else 0.0 for i in idx2]
    T2 = corr_block(x2, y2, g2, lab2, args.boot, rng, pos=pos2)
    T2["target"] = "judge 面板一致度 = 1 - (1 - 最大类占比)，11 模型跨 strong/weak 平均"
    T2["auc_positive"] = "面板完全一致 = 1"
    T2["bins"] = bin_curve(x2, y2)
    T2["oracle_true_label"] = oracle_block(y2, lab2, pos2)
    report["verifiability"]["T2_judge_panel_consensus_all"] = T2

    # 决策树分数的同项对照（分数稳健性）
    report["verifiability"]["T2_with_dt_score"] = {
        "spearman_r": _spearman([float(verif_dt[i]) for i in idx2], y2),
        "partial_pearson_within_label": _within_label_partial(
            [float(verif_dt[i]) for i in idx2], y2, lab2)}
    print(f"\n[T1 n={T1['n']}] spearman={T1['spearman_r']:.3f} CI={[round(v,3) for v in T1['spearman_r_ci95']]}"
          f" 偏相关(控标签)={T1['partial_pearson_within_label']:.3f} AUC={T1.get('auc', float('nan')):.3f}")
    print(f"[T2 n={T2['n']}] spearman={T2['spearman_r']:.3f} CI={[round(v,3) for v in T2['spearman_r_ci95']]}"
          f" 偏相关(控标签)={T2['partial_pearson_within_label']:.3f} AUC={T2.get('auc', float('nan')):.3f}")
    print(f"[T1b n={T1b['n']}] 人类共识强度 spearman={T1b['spearman_r']:.3f} "
          f"CI={[round(v,3) for v in T1b['spearman_r_ci95']]} "
          f"偏相关(控标签)={T1b['partial_pearson_within_label']:.3f} AUC={T1b.get('auc', float('nan')):.3f}")
    print(f"      oracle 上界: T1 ρ={T1['oracle_true_label']['spearman_r']:.3f} / "
          f"T2 ρ={T2['oracle_true_label']['spearman_r']:.3f} / "
          f"T1b ρ={T1b['oracle_true_label']['spearman_r']:.3f}")

    # ---- 6.3 LLM arm（smoke ≤200 条，从人工终标覆盖的 criterion 里分层抽样）----
    llm_sample_ids: list[str] = []
    if not args.skip_llm:
        pool = defaultdict(list)
        for i in idx1:                       # 只从 776 人工终标覆盖的 criterion 抽
            pool[y[i]].append(i)
        quota, rest = {}, args.n_llm
        # 先给小类兜底（不足则全取），余量在大类间均分
        small = [c for c in LABELS if len(pool.get(c, [])) < args.n_llm // len(LABELS)]
        for c in small:
            quota[c] = len(pool.get(c, []))
            rest -= quota[c]
        big = [c for c in LABELS if c not in small]
        for j, c in enumerate(big):
            q = rest // len(big) + (1 if j < rest % len(big) else 0)
            quota[c] = min(q, len(pool[c]))
        sel = []
        srng = random.Random(SEED + 1)   # 独立随机源：抽样不受 bootstrap 消耗影响，可复现
        for c in LABELS:
            ids = sorted(pool.get(c, []))
            srng.shuffle(ids)
            sel.extend(ids[:quota.get(c, 0)])
        sel.sort()
        llm_sample_ids = [cid[i] for i in sel]
        sample_rows = [rows[i] for i in sel]
        print(f"\n=== LLM arm：抽样 {len(sample_rows)} 条 "
              f"{dict(Counter(r['label'] for r in sample_rows))} ===")
        report["llm_arm"] = {"n_sample": len(sample_rows),
                            "sample_label_dist": dict(Counter(r["label"] for r in sample_rows)),
                            "抽样口径": "全部取自 776 条人工终标覆盖的 criterion，故 LLM arm 同时可做可验证性分析",
                            "models": {}}
        gw_name, base, key = pick_gateway(args.llm_models)
        report["llm_arm"]["gateway"] = gw_name
        for model in args.llm_models:
            got = asyncio.run(run_llm_arm(model, sample_rows, base, key, args.llm_conc))
            ok = [r for r in sample_rows if r["criterion_id"] in got]
            if not ok:
                report["llm_arm"]["models"][model] = {"error": "无有效结果"}
                continue
            yt = [r["label"] for r in ok]
            yp = [got[r["criterion_id"]]["pred"] for r in ok]
            gm = [r["family_id"] for r in ok]
            m = prf(yt, yp)
            ci = cluster_boot_prf(yt, yp, gm, args.boot, rng)
            report["llm_arm"]["models"][model] = {
                "n_ok": len(ok), "n_target": len(sample_rows),
                "accuracy": m["accuracy"], "accuracy_ci95": ci["accuracy"],
                "macro_F1": m["macro_F1"], "macro_F1_ci95": ci["macro_F1"],
                "per_class": {c: m[c] for c in LABELS},
                "confusion": confusion(yt, yp),
                "token_usage": {
                    "prompt": int(sum((got[r["criterion_id"]].get("usage") or {}).get("prompt_tokens", 0) or 0 for r in ok)),
                    "completion": int(sum((got[r["criterion_id"]].get("usage") or {}).get("completion_tokens", 0) or 0 for r in ok))},
            }
            for c in LABELS:
                per_class_rows.append({
                    "arm": f"llm:{model}", "label": c, "label_zh": LABEL_ZH[c],
                    "support": m[c]["support"],
                    "P": round(m[c]["P"], 4), "P_lo": round(ci[f"P_{c}"][0], 4),
                    "P_hi": round(ci[f"P_{c}"][1], 4),
                    "R": round(m[c]["R"], 4), "R_lo": round(ci[f"R_{c}"][0], 4),
                    "R_hi": round(ci[f"R_{c}"][1], 4),
                    "F1": round(m[c]["F1"], 4), "F1_lo": round(ci[f"F1_{c}"][0], 4),
                    "F1_hi": round(ci[f"F1_{c}"][1], 4)})
            report["confusion"][f"llm:{model}"] = confusion(yt, yp)
            print(f"  [llm:{model}] n={len(ok)} acc={m['accuracy']:.3f} "
                  f"macroF1={m['macro_F1']:.3f} CI={[round(v, 3) for v in ci['macro_F1']]}")
            # LLM 自报可验证性分数的预测力（同 200 条子集，与启发式分数头对头）
            xs = [got[r["criterion_id"]]["verif"] / 100.0 for r in ok]
            ys = [agree[r["criterion_id"]]["agree_rate"] for r in ok]
            ls = [r["label"] for r in ok]
            ps = [agree[r["criterion_id"]]["all_agree"] for r in ok]
            blk = corr_block(xs, ys, gm, ls, args.boot, rng, pos=ps)
            blk["target"] = "judge-人类一致率（同 T1 口径，限本 arm 的 200 条子集）"
            hx = [float(verif[cid.index(r["criterion_id"])]) for r in ok]
            blk["head2head_heuristic_on_same_subset"] = {
                "spearman_r": _spearman(hx, ys),
                "partial_pearson_within_label": _within_label_partial(hx, ys, ls),
                "auc": _auc(hx, ps)}
            report["llm_arm"]["models"][model]["verifiability"] = blk
            print(f"     LLM 自报可验证性 spearman={blk['spearman_r']:.3f} "
                  f"偏相关={blk['partial_pearson_within_label']:.3f} AUC={blk.get('auc', float('nan')):.3f}")

    # ---- 6.4 落盘 ----
    write_csv(OUT / "lint_per_class.csv", per_class_rows)
    for arm, M in report["confusion"].items():
        slug = model_slug(arm)          # 原 re.sub(r"[^A-Za-z0-9._-]+", "_", arm) → ids.model_slug（同一正则）
        write_csv(OUT / f"lint_confusion_{slug}.csv",
                  [{"true": LABELS[i], **{f"pred_{LABELS[j]}": M[i][j] for j in range(len(LABELS))}}
                   for i in range(len(LABELS))])
    score_rows = []
    for i, r in enumerate(rows):
        a = agree.get(r["criterion_id"], {})
        p = panel.get(r["criterion_id"], {})
        score_rows.append({
            "criterion_id": r["criterion_id"], "family_id": r["family_id"],
            "task_id": r["task_id"], "category": r["category"], "label": r["label"],
            "n_char": len(r["text"]),
            "verif_lr": round(float(verif[i]), 4), "verif_dt": round(float(verif_dt[i]), 4),
            "pred_rules": yp_rule[i], "pred_heur_lr": preds["heur_lr"][i],
            "pred_char_lr": preds["char_lr"][i],
            "judge_human_agree": round(a["agree_rate"], 4) if a else "",
            "judge_all_agree": int(a["all_agree"]) if a else "",
            "human_label": a.get("human_label", ""), "human_n_agree": a.get("n_agree_human", ""),
            "panel_consensus": round(1 - p["panel_disagree"], 4) if p else "",
            "in_llm_sample": int(r["criterion_id"] in llm_sample_ids)})
    write_csv(OUT / "criterion_scores.csv", score_rows)
    corr_rows = []
    T_BLOCKS = [("T1_776_judge_human_agree", report["verifiability"]["T1_judge_human_agreement_776"]),
                ("T1b_776_human_consensus", report["verifiability"]["T1b_human_consensus_776"]),
                ("T2_all_panel_consensus", report["verifiability"]["T2_judge_panel_consensus_all"])]
    for tag, blk in T_BLOCKS:
        corr_rows.append({"analysis": tag, "stratum": "ALL", "n": blk["n"],
                          "pearson_r": round(blk["pearson_r"], 4),
                          "spearman_r": round(blk["spearman_r"], 4),
                          "spearman_lo": round(blk["spearman_r_ci95"][0], 4),
                          "spearman_hi": round(blk["spearman_r_ci95"][1], 4),
                          "partial_r_within_label": round(blk["partial_pearson_within_label"], 4),
                          "partial_lo": round(blk["partial_pearson_within_label_ci95"][0], 4),
                          "partial_hi": round(blk["partial_pearson_within_label_ci95"][1], 4),
                          "auc": round(blk.get("auc", float("nan")), 4),
                          "oracle_spearman_r": round(blk["oracle_true_label"]["spearman_r"], 4),
                          "oracle_auc": round(blk["oracle_true_label"]["auc"], 4),
                          "oracle_label_mean_spread": round(blk["oracle_true_label"]["label_mean_spread"], 4)})
        for c, s in blk["by_label"].items():
            corr_rows.append({"analysis": tag, "stratum": f"{c}({LABEL_ZH[c]})", "n": s["n"],
                              "spearman_r": round(s["spearman_r"], 4),
                              "mean_x": round(s["mean_x"], 4), "mean_y": round(s["mean_y"], 4)})
    for model, mm in report.get("llm_arm", {}).get("models", {}).items():
        b = mm.get("verifiability")
        if b:
            corr_rows.append({"analysis": f"T3_llm_{model}", "stratum": "ALL", "n": b["n"],
                              "pearson_r": round(b["pearson_r"], 4),
                              "spearman_r": round(b["spearman_r"], 4),
                              "spearman_lo": round(b["spearman_r_ci95"][0], 4),
                              "spearman_hi": round(b["spearman_r_ci95"][1], 4),
                              "partial_r_within_label": round(b["partial_pearson_within_label"], 4),
                              "auc": round(b.get("auc", float("nan")), 4)})
    write_csv(OUT / "verifiability_corr.csv", corr_rows,
              ["analysis", "stratum", "n", "pearson_r", "spearman_r", "spearman_lo",
               "spearman_hi", "partial_r_within_label", "partial_lo", "partial_hi",
               "auc", "oracle_spearman_r", "oracle_auc", "oracle_label_mean_spread",
               "mean_x", "mean_y"])
    bin_rows = []
    for tag, blk in T_BLOCKS:
        for b in blk["bins"]:
            bin_rows.append({"analysis": tag, **b})
    write_csv(OUT / "verifiability_bins.csv", bin_rows)
    report["meta"]["elapsed_sec"] = round(time.time() - t_start, 1)
    # 原 json.dump(..., indent=2) → io.atomic_write_json（同 indent，字节一致）
    libio.atomic_write_json(OUT / "lint_metrics.json", report, indent=2)
    write_report_md(report)
    print(f"\n产出已落盘于 {OUT}（耗时 {report['meta']['elapsed_sec']}s）")


def write_report_md(rep: dict) -> None:
    L = []
    m = rep["meta"]
    L.append("# §4.7 rubric-lint baseline：criterion 缺陷自动检测 + 可验证性分数\n")
    L.append(f"撰写者：develop agent　时间：{m['时间']}　脚本：`experiments/analysis/49_rubric_lint.py`\n")
    L.append(f"数据规模：{m['n_criterion']} 条 criterion（{m['n_family']} 个家族 / {m['n_task']} 个任务），"
             f"标签分布 {m['label_dist']}；{m['folds']} 折分组 CV，"
             f"{m['n_boot']} 次族级 cluster bootstrap。\n")
    L.append("## 1. 缺陷检测（6 类：gold / M1 复合化 / M2 主观化 / M3 去自包含 / M4 负向化 / M5 粗粒化）\n")
    L.append("| arm | accuracy [95% CI] | macro-F1 [95% CI] | 说明 |")
    L.append("|---|---|---|---|")
    for arm, a in rep["arms"].items():
        L.append(f"| {arm} | {a['accuracy']:.3f} [{a['accuracy_ci95'][0]:.3f}, {a['accuracy_ci95'][1]:.3f}] "
                 f"| {a['macro_F1']:.3f} [{a['macro_F1_ci95'][0]:.3f}, {a['macro_F1_ci95'][1]:.3f}] "
                 f"| {a['note']} |")
    for model, mm in rep.get("llm_arm", {}).get("models", {}).items():
        if "macro_F1" in mm:
            L.append(f"| llm:{model} | {mm['accuracy']:.3f} [{mm['accuracy_ci95'][0]:.3f}, "
                     f"{mm['accuracy_ci95'][1]:.3f}] | {mm['macro_F1']:.3f} "
                     f"[{mm['macro_F1_ci95'][0]:.3f}, {mm['macro_F1_ci95'][1]:.3f}] "
                     f"| smoke n={mm['n_ok']}，零样本判原则违反 |")
    L.append("\n逐类别 P/R/F1 见 `lint_per_class.csv`，混淆矩阵见 `lint_confusion_<arm>.csv`。\n")
    lc = rep["leakage_check_task_grouped_cv"]
    L.append(f"泄漏稳健性：heur_lr 换 task 分组 CV 后 macro-F1 = {lc['macro_F1']:.3f}"
             f"（family 分组 {rep['arms']['heur_lr']['macro_F1']:.3f}，"
             f"差 {lc['delta_macro_F1_vs_family_cv']:+.3f}）。\n")
    L.append("## 2. 可验证性分数对 judge 可靠性的预测力（RQ4）\n")
    v = rep["verifiability"]
    L.append(v["定义"] + "\n")
    L.append("| 检验 | n | Spearman ρ [95% CI] | 控 variant 标签后的偏相关 [95% CI] | AUC | oracle 上界（真标签）ρ / AUC |")
    L.append("|---|---|---|---|---|---|")
    for tag, key in [("T1 judge–人类一致率（776 人工终标）", "T1_judge_human_agreement_776"),
                     ("T1b 人类共识强度（776 人工终标）", "T1b_human_consensus_776"),
                     ("T2 judge 面板一致度（全量 criterion）", "T2_judge_panel_consensus_all")]:
        b = v[key]
        o = b["oracle_true_label"]
        L.append(f"| {tag} | {b['n']} | {b['spearman_r']:.3f} [{b['spearman_r_ci95'][0]:.3f}, "
                 f"{b['spearman_r_ci95'][1]:.3f}] | {b['partial_pearson_within_label']:.3f} "
                 f"[{b['partial_pearson_within_label_ci95'][0]:.3f}, "
                 f"{b['partial_pearson_within_label_ci95'][1]:.3f}] | {b.get('auc', float('nan')):.3f} "
                 f"| {o['spearman_r']:.3f} / {o['auc']:.3f}（组均值极差 {o['label_mean_spread']:.3f}） |")
    for model, mm in rep.get("llm_arm", {}).get("models", {}).items():
        b = mm.get("verifiability")
        if b:
            L.append(f"| T3 LLM 自报可验证性（{model}, smoke） | {b['n']} | {b['spearman_r']:.3f} "
                     f"[{b['spearman_r_ci95'][0]:.3f}, {b['spearman_r_ci95'][1]:.3f}] | "
                     f"{b['partial_pearson_within_label']:.3f} | {b.get('auc', float('nan')):.3f} | "
                     f"启发式分数在同子集上 ρ={b['head2head_heuristic_on_same_subset']['spearman_r']:.3f} "
                     f"/ AUC={b['head2head_heuristic_on_same_subset']['auc']:.3f} |")
    L.append("\n分箱曲线见 `verifiability_bins.csv`，分层与偏相关见 `verifiability_corr.csv`，"
             "逐 criterion 分数见 `criterion_scores.csv`。\n")
    L.append("## 3. 效度告警（必须与结果同时报告）\n")
    L.append(rep["效度告警"] + "\n")
    L.append("## 4. 泄漏防护\n")
    L.append(rep["泄漏防护"] + "\n")
    # 原 write_text() → io.atomic_write_text（同内容，字节一致）
    libio.atomic_write_text(OUT / "lint_report.md", "\n".join(L))


if __name__ == "__main__":
    main()
