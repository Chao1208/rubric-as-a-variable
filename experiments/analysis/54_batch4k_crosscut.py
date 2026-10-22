#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""正式批 G1+G2（1,001 题）与试点批 776/876 的横切对照 —— 论文 §4.3 的样本外复现。

撰写者：主 session（Ducc）　时间：2026-09-15 20:40
承 `53_parse_batch4k.py`（解析 + 质检门禁），产出 46 可直接消费的人工终标文件。

**为什么这批数据值钱**：G1+G2 的 1,001 题与 776 定版**零重叠**（已实测），
且主网格 10 个模型对这 1,001 题的判定**覆盖率 100%**（Kimi_K3 只有 6.8%，
它已因吞吐移出主网格，本脚本一律排除）。因此这是对试点批结论的
**真正样本外复现**，不是同一批数据换个算法。

三部分：
1. 人工侧：共识分布 / MET 率 / 置信度，按 variant_type 分组，与 776 并排
2. judge 侧：judge–人工多数票一致率，按 variant_type × 模型，
   gold−Mk 的**原始一致率差**（task 级 cluster bootstrap 95% CI）
3. 共识梯度复现：5/5 · 4/5 · 3/5 三档的一致率

⚠ 本脚本报的是**原始配对一致率差**，不是 GEE 的 AME —— 两者估计量不同
（AME 控住了 variant/模型并按 GEE 的工作相关结构加权）。要拿到与
"M1 −5.68pp / M5 −8.15pp" 逐位可比的数字，须用本脚本落盘的
`batch4k_g1g2_final.jsonl` 去跑：
    python3 experiments/analysis/46_mixed_effects.py \
        --human data/human_labels/batch4k_g1g2_final.jsonl --tag _b4k
本脚本只做描述性横切与方向性核对，**正文数字仍以 46 的输出为准**。

62 条 4 人题的处置：**主口径剔除**（保证每题恰好 5 份、与 776 逐位可比），
消融口径纳入（4 人多数票，2-2 平票丢弃）。两者并排报，差异写进产出。

2026-09-23 重跑（develop agent（数字冻结））：G2 换成 09-16 补齐版（`53` 的
`batch4k_g2_20260916.jsonl`，62 份补齐、零改判），4 人题归零，主口径由 939 → **1,001**，
`_incl4` 消融文件因此与主口径逐条相同（仍照常落盘，保持下游路径不变）。
另：1,001 题里有 2 题 5 份标注**无严格多数**（满足 2 / 不满足 2 / 无法判定 1，
`majority_vote` 落 CANNOT_ASSESS），终标文件照录（`tied=True`、final_label=无法判定），
但本脚本的 judge 侧一致率一律**只用二值终标的题**（旧版把这 2 题算成所有模型都判错）。
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import io as libio, labels as lib, stats as libstats  # noqa: E402

HUM = REPO / "data/human_labels"
OUT_FINAL = HUM / "batch4k_g1g2_final.jsonl"
OUT_ABL = HUM / "batch4k_g1g2_final_incl4.jsonl"
PILOT = REPO / "results/human/rubric_sensitivity_776_final.jsonl"
ITEMS = REPO / "data/items.jsonl"
RES = REPO / "results/judge"
OUT = REPO / "results/human/batch4k_g1g2_crosscut.md"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6",
          "MiniMax-M3", "Gemini_3.7_Flash"]          # Kimi_K3 覆盖仅 6.8%，排除
MUT_ORDER = ["base", "M1", "M2", "M3", "M4", "M5"]
MUT_NAME = {"base": "原始判据", "M1": "复合化", "M2": "主观化", "M3": "去自包含",
            "M4": "负向化", "M5": "粗粒化"}
RNG = np.random.default_rng(20260915)
B = 2000


def load53():
    """importlib 加载 53（数字开头不能 import；其 main() 有 __main__ 守卫，不会写盘）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "p53", REPO / "experiments/analysis/53_parse_batch4k.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_batch() -> list[dict]:
    """读 53 落盘的 G1 / G2（路径一律取 53 的 out_path）→ 补 mutation/variant，按 item_id 排序。"""
    m53 = load53()
    rows = []
    for g in ("G1", "G2"):
        rows += libio.read_jsonl(m53.out_path(g))
    for r in rows:
        vt = r["variant_type"]
        r["mutation"] = "base" if vt == "gold" else vt      # 46 的键名是 base 不是 gold
        r["variant"] = r["strength"]
        r["final_label"] = lib.V2ZH[r["majority_label"]]
        r["n_agree"] = r["majority_size"]
    rows.sort(key=lambda r: r["item_id"])
    return rows


def agreement_by(rows: list[dict], verdicts: dict) -> tuple:
    """→ (逐 mutation 的一致率, 逐 mutation 的 (一致 0/1, task 簇) 列表)。"""
    per = defaultdict(list)
    for r in rows:
        v = verdicts.get(r["item_id"])
        if v is None or v not in ("MET", "UNMET"):          # CA 不参与一致率
            continue
        per[r["mutation"]].append((int(lib.agreement(v, r["final_label"])),
                                   r["item_task_id"]))
    return {k: float(np.mean([a for a, _ in v])) for k, v in per.items() if v}, per


def ame_section() -> list[str]:
    """46 的 AME 并排（876 基线 vs 本批 _b4k）。两个 json 都在才输出，否则给提示。"""
    A = REPO / "results/analysis/46_mixed_effects_876.json"
    B4 = REPO / "results/analysis/46_mixed_effects_b4k.json"
    if not (A.is_file() and B4.is_file()):
        return ["## 5. 与 876 的 AME 并排", "",
                "（尚缺 `46_mixed_effects_b4k.json`，先跑上面那条命令。）", ""]
    import json
    d = {t: json.loads(p.read_text(encoding="utf-8")) for t, p in (("876", A), ("b4k", B4))}
    me = {t: {x["mutation"]: x for x in d[t]["primary"]["mutation_effects"]} for t in d}
    L = ["## 5. 与 876 的 AME 并排（46 的 GEE 总体平均边际效应，逐位可比）", "",
         "两批**样本不重叠**，故这是独立复现而非同一数据的再分析。"
         "CI 为 task 级 cluster bootstrap 百分位。", "",
         "| 突变 | 876 AME | 876 CI | b4k AME | b4k CI | n_item 876→b4k | OR_GEE 876→b4k | p_GEE b4k |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MUT_ORDER[1:]:
        a, b = me["876"][m], me["b4k"][m]
        L.append(f"| {m} {MUT_NAME[m]} | {a['ame_pp']:+.2f} | "
                 f"[{a['ame_ci_pp'][0]:+.2f}, {a['ame_ci_pp'][1]:+.2f}] | "
                 f"**{b['ame_pp']:+.2f}** | [{b['ame_ci_pp'][0]:+.2f}, {b['ame_ci_pp'][1]:+.2f}] | "
                 f"{a['n_items']}→{b['n_items']} | {a['or_gee']:.3f}→{b['or_gee']:.3f} | "
                 f"{b['p_gee']:.4f} |")
    L += ["", "### 5.1 A2 消融（只留人工全票 item）—— 效应活在哪里", "",
          "| 突变 | 876 A2 AME | b4k A2 AME | 主口径 b4k AME |", "|---|---|---|---|"]
    a2 = {t: {x["mutation"]: x for x in d[t]["ablations"]["A2_unanimous_only"]["mutation_effects"]}
          for t in d}
    for m in MUT_ORDER[1:]:
        L.append(f"| {m} {MUT_NAME[m]} | {a2['876'][m]['ame_pp']:+.2f} | "
                 f"**{a2['b4k'][m]['ame_pp']:+.2f}** | {me['b4k'][m]['ame_pp']:+.2f} |")
    n_nan = sum(1 for m in MUT_ORDER[1:]
                if not np.isfinite(a2["b4k"][m].get("or_gee") or np.nan))
    if n_nan:
        L += ["", f"⚠ **b4k 的 A2 有 {n_nan}/5 格 GEE 不收敛**（`or_gee` 为 NaN，"
              "全票子集里 base 格接近完全分离），该消融**只能读 AME 与 bootstrap CI，不得引用其 OR/p**。", ""]
    L += ["", f"（b4k 的人工文件：`{d['b4k']['meta']['human_file']}`，"
          f"生成于 {d['b4k']['meta']['generated_at']}。）", ""]
    return L


def main() -> None:
    rows_all = load_batch()
    five = [r for r in rows_all if r["n_annotations"] == 5]
    four = [r for r in rows_all if r["n_annotations"] == 4]
    five_bin = [r for r in five if r["final_label"] in ("满足", "不满足")]   # judge 侧只用二值终标
    pilot = libio.read_jsonl(PILOT)
    n_grp = Counter(r["group"] for r in rows_all)

    L = ["# 正式批 G1+G2 横切：对试点批 776 的样本外复现", "",
         f"生成：`54_batch4k_crosscut.py`　首版 2026-09-15 20:40；2026-09-23 重跑"
         f"（G2 换 09-16 补齐版；develop agent（数字冻结））　"
         f"数据：G1 {n_grp['G1']} + G2 {n_grp['G2']} = {len(rows_all)} 题真题，"
         f"与 776 定版**零重叠**（实测）", ""]

    # ------------------------------------------------- 0. 样本与口径
    ties = [r for r in four if r["tied"]]
    L += ["## 0. 样本与口径", "",
          f"- **主口径**：{len(five)} 题（每题恰好 5 份标注），与 776 逐位可比。",
          f"- **剔除**：{len(four)} 题只有 4 份，其中 2-2 平票 **{len(ties)}** 题。"
          "（09-15 首版此处为 62 题 4 份、5 题平票；G2 于 09-16 补齐后归零。）"
          "消融口径把 4 人题纳入见第 4 节。",
          f"- **无严格多数**：主口径里 {len(five) - len(five_bin)} 题 5 份标注三向分裂"
          f"（{'、'.join('`' + r['item_id'] + '`' for r in five if r not in five_bin)}），"
          "终标文件照录为无法判定，第 2–4 节的 judge 侧一致率**不计入**这些题"
          f"（judge 侧分母 {len(five_bin)} 题）。",
          f"- **judge 侧**：{len(MODELS)} 个模型（主网格 10 个），对本批判定记录覆盖率 100%"
          "（个别 status≠ok 或判 CANNOT_ASSESS 的记录按缺失处理，不补跑）；"
          "**Kimi_K3 排除**（ok 判定仅 68/1001 = 6.8%，已因吞吐移出主网格）。", ""]

    # ------------------------------------------------- 1. 人工侧
    L += ["## 1. 人工侧：共识分布与 MET 率（主口径 vs 试点 776）", "",
          "| 口径 | n | 5/5 | 4/5 | 3/5 | 满足率 | 平均置信度 |",
          "|---|---|---|---|---|---|---|"]
    for name, rs, getn in (("正式批 G1+G2", five, lambda r: r["majority_size"]),
                           ("试点批 776", pilot, lambda r: int(r["n_agree"]))):
        d = Counter(getn(r) for r in rs)
        met = sum(r["final_label"] == "满足" for r in rs) / len(rs)
        confs = [a["置信度"] if "置信度" in a else a["confidence"]
                 for r in rs for a in r["annotations"]]
        confs = [c for c in confs if c is not None]
        L.append(f"| {name} | {len(rs)} | {d[5]} ({d[5]/len(rs):.1%}) | "
                 f"{d[4]} ({d[4]/len(rs):.1%}) | {d[3]} ({d[3]/len(rs):.1%}) | "
                 f"{met:.1%} | {np.mean(confs):.2f} |")
    L.append("")

    L += ["### 1.1 按突变类型（正式批主口径）", "",
          "| 突变 | n | 全票一致率 | 满足率 | 平均置信度 | 776 的 n |",
          "|---|---|---|---|---|---|"]
    pil_n = Counter(r["mutation"] for r in pilot)
    for m in MUT_ORDER:
        rs = [r for r in five if r["mutation"] == m]
        if not rs:
            L.append(f"| {m} {MUT_NAME[m]} | 0 | — | — | — | {pil_n.get(m,0)} |")
            continue
        una = sum(r["unanimous"] for r in rs) / len(rs)
        met = sum(r["final_label"] == "满足" for r in rs) / len(rs)
        cf = [a["confidence"] for r in rs for a in r["annotations"]
              if a["confidence"] is not None]
        L.append(f"| {m} {MUT_NAME[m]} | {len(rs)} | **{una:.1%}** | {met:.1%} | "
                 f"{np.mean(cf):.2f} | {pil_n.get(m,0)} |")
    L.append("")

    # ------------------------------------------------- 2. judge 侧
    V = {m: libio.load_judge_verdicts(RES / m / "results.jsonl", on_error="skip")
         for m in MODELS}
    L += ["## 2. judge–人工一致率：gold 与各 Mk 的**原始配对差**", "",
          "括号为 task 级 cluster bootstrap 95% CI（B=2,000，seed 20260915）；"
          "`*` = CI 不含 0。**这不是 GEE 的 AME**（见脚本 docstring），只作方向性核对。", "",
          "| 模型 | base 一致率 | " + " | ".join(f"{m} Δ(pp)" for m in MUT_ORDER[1:]) + " |",
          "|---|---|" + "---|" * 5]
    pooled = defaultdict(list)
    for mdl in MODELS:
        rate, per = agreement_by(five_bin, V[mdl])
        cells = [f"{rate.get('base', float('nan')):.1%}"]
        for m in MUT_ORDER[1:]:
            if m not in rate or "base" not in rate:
                cells.append("—")
                continue
            diff = (rate[m] - rate["base"]) * 100
            # 差值的 CI：把两组行拼起来、按 task 簇重抽，簇内整取后重算差
            vals = [(a, t, 1) for a, t in per[m]] + [(a, t, 0) for a, t in per["base"]]
            cl = libstats.build_clusters([t for _, t, _ in vals], order="sorted")
            arr = np.array([[a, g] for a, _, g in vals], dtype=float)
            bs = []
            for _ in range(B):
                pick = RNG.integers(0, len(cl), len(cl))
                idx = np.concatenate([cl[i] for i in pick])
                s = arr[idx]
                mk, bk = s[s[:, 1] == 1][:, 0], s[s[:, 1] == 0][:, 0]
                bs.append((mk.mean() - bk.mean()) * 100 if mk.size and bk.size else np.nan)
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            star = "" if lo <= 0 <= hi else "*"
            cells.append(f"**{diff:+.2f}**{star} [{lo:+.2f}, {hi:+.2f}]")
            pooled[m].append(diff)
        L.append(f"| {mdl} | " + " | ".join(cells) + " |")
    L += ["", "**逐模型方向一致性**（10 个模型里有几个为负）：",
          "、".join(f"{m} {sum(1 for x in pooled[m] if x < 0)}/10（均值 {np.mean(pooled[m]):+.2f}pp）"
                    for m in MUT_ORDER[1:] if pooled[m]), ""]

    # ------------------------------------------------- 3. 共识梯度
    L += ["## 3. 共识梯度复现（judge 一致率按人工共识档）", "",
          "| 共识档 | n item | 池化一致率（10 模型） | 776 对照 |", "|---|---|---|---|"]
    ref = {"5/5": 0.968, "4/5": 0.838, "3/5": 0.676}       # 876 口径，见 outline §4.4
    for k in ("5/5", "4/5", "3/5"):
        rs = [r for r in five_bin if r["consensus"] == k]
        hits = [int(lib.agreement(V[m][r["item_id"]], r["final_label"]))
                for r in rs for m in MODELS
                if V[m].get(r["item_id"]) in ("MET", "UNMET")]
        L.append(f"| {k} | {len(rs)} | **{np.mean(hits):.3f}** "
                 f"（n={len(hits):,}） | {ref[k]:.3f} |" if hits else
                 f"| {k} | {len(rs)} | — | {ref[k]:.3f} |")
    gap = [k for k in ("5/5", "3/5")]
    r5 = [int(lib.agreement(V[m][r["item_id"]], r["final_label"]))
          for r in five_bin if r["consensus"] == "5/5" for m in MODELS
          if V[m].get(r["item_id"]) in ("MET", "UNMET")]
    r3 = [int(lib.agreement(V[m][r["item_id"]], r["final_label"]))
          for r in five_bin if r["consensus"] == "3/5" for m in MODELS
          if V[m].get(r["item_id"]) in ("MET", "UNMET")]
    L += ["", f"共识落差（5/5 − 3/5）= **{np.mean(r5) - np.mean(r3):.3f}**"
          f"（876 口径 0.292）。", ""]

    # ------------------------------------------------- 4. 消融：纳入 4 人题
    L += [f"## 4. 消融：把 {len(four)} 条 4 人题纳入（09-15 首版为 62 条；补齐后两行应相同）", "",
          "| 口径 | n item | 5/5 或 4/4 全票率 | 池化 judge 一致率 |", "|---|---|---|---|"]
    for name, rs in (("主口径（仅 5 人题）", five_bin),
                     ("纳入 4 人题（丢弃 2-2 平票）",
                      five_bin + [r for r in four if not r["tied"]])):
        hits = [int(lib.agreement(V[m][r["item_id"]], r["final_label"]))
                for r in rs for m in MODELS
                if V[m].get(r["item_id"]) in ("MET", "UNMET")]
        L.append(f"| {name} | {len(rs)} | {sum(r['unanimous'] for r in rs)/len(rs):.1%} | "
                 f"{np.mean(hits):.4f} |")
    L.append("")

    # ------------------------------------------------- 落盘 46 可消费的文件
    keys = ("item_id", "category", "criterion", "mutation", "variant", "final_label",
            "n_agree", "unanimous", "annotations", "task_id", "group", "sub_batch",
            "family_id", "variant_type", "n_annotations", "tied")
    for path, rs in ((OUT_FINAL, five), (OUT_ABL, five + [r for r in four if not r["tied"]])):
        out = [{**{k: r.get(k) for k in keys}, "task_id": r["item_task_id"],
                "qc_verdict": None} for r in sorted(rs, key=lambda r: r["item_id"])]
        libio.write_jsonl(path, out, atomic=True)
        L.append(f"- 落盘 `{path.relative_to(REPO)}`：{len(out)} 题（46 可直接 `--human` 消费）。")
    L += ["", "下一步（本脚本不做，避免与 46 的估计量混淆）：", "",
          "```", "python3 experiments/analysis/46_mixed_effects.py \\",
          f"    --human {OUT_FINAL.relative_to(REPO)} --tag _b4k", "```", ""]

    L += ame_section()
    libio.atomic_write_text(OUT, "\n".join(L))
    print("\n".join(L))
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
