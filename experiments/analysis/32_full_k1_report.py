#!/usr/bin/env python3
"""全量 k=1 报告：10 模型 × 8,762 项（grid v1.1, temp=0）。

三部分：
1. 完成度与状态分布（ok/refused）
2. 判别力（核心）：每模型 × variant_type 的 strong/weak MET 率与差值（gap）
   —— gap 越大判据越"可验证"；对比 gold vs M1–M5 即 RQ1 主信号
3. judge vs 人工多数票（仅 trial-100 有人工标注的交集）

输出 results/judge/full_k1_report.md 并打印到 stdout。
"""
import json
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
HUMAN = REPO / "data/human_labels/trial100.jsonl"
ITEMS_META = REPO / "data/items.jsonl"
OUT = RES / "full_k1_report.md"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
          "Gemini 3.7 Flash"]
VT_ORDER = ["gold", "M1", "M2", "M3", "M4", "M5"]
SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def load_latest(model_id: str) -> dict[str, dict]:
    """key → 最新记录（重跑覆盖旧记录）。"""
    recs: dict[str, dict] = {}
    p = RES / SLUG.sub("_", model_id) / "results.jsonl"
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        recs[r["key"]] = r
    return recs


def main() -> None:
    vt_map, resp_map = {}, {}
    for l in open(ITEMS_META, encoding="utf-8"):
        d = json.loads(l)
        vt_map[d["item_id"]] = d["variant_type"]
        resp_map[d["item_id"]] = d["item_id"].rsplit("__", 1)[1]  # strong / weak

    human = {json.loads(l)["item_id"]: json.loads(l)["majority_label"] for l in open(HUMAN, encoding="utf-8")}

    lines = ["# 全量 k=1 报告（grid v1.1 · 10 模型 × 8,762 项 · temp=0 · percriterion_cot_zh_v1）", ""]

    # —— 1. 状态分布 ——
    lines += ["## 1. 完成度", "", "| 模型 | ok | refused | MET% | UNMET% | CA% |", "|---|---|---|---|---|---|"]
    model_verdicts: dict[str, dict[str, str]] = {}  # model → item_id → verdict
    for m in MODELS:
        latest = list(load_latest(m).values())
        ok = [r for r in latest if r["status"] == "ok"]
        refused = sum(1 for r in latest if r["status"] == "refused")
        vd = defaultdict(int)
        for r in ok:
            vd[r["verdict"]] += 1
        n = len(ok) or 1
        model_verdicts[m] = {r["item_id"]: r["verdict"] for r in ok}
        lines.append(f"| {m} | {len(ok)} | {refused} | {vd['MET']/n:.1%} | {vd['UNMET']/n:.1%} | "
                     f"{vd['CANNOT_ASSESS']/n:.1%} |")

    # —— 2. strong/weak 判别力 ——
    lines += ["", "## 2. 判别力：MET 率（strong / weak / gap），按 variant_type", "",
              "gap = MET%(strong) − MET%(weak)，越大说明该判据形式越能区分回答质量。", ""]
    header = "| 模型 | " + " | ".join(VT_ORDER) + " |"
    lines += [header, "|---|" + "---|" * len(VT_ORDER)]
    for m in MODELS:
        cells = []
        verd = model_verdicts[m]
        for vt in VT_ORDER:
            met = defaultdict(lambda: [0, 0])  # strength → [met, total]
            for iid, v in verd.items():
                if vt_map.get(iid) != vt:
                    continue
                s = resp_map[iid]
                met[s][1] += 1
                if v == "MET":
                    met[s][0] += 1
            if met["strong"][1] and met["weak"][1]:
                ms = met["strong"][0] / met["strong"][1]
                mw = met["weak"][0] / met["weak"][1]
                cells.append(f"{ms:.0%}/{mw:.0%}/**{ms-mw:+.0%}**")
            else:
                cells.append("—")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    # —— 3. judge vs human（trial-100 交集） ——
    lines += ["", "## 3. judge vs 人工多数票（trial-100，n=100）", "",
              "| 模型 | 覆盖 | 一致率(100) | 一致率(78 全票题) |", "|---|---|---|---|"]
    unan = {json.loads(l)["item_id"] for l in open(HUMAN, encoding="utf-8") if json.loads(l)["unanimous"]}
    for m in MODELS:
        verd = model_verdicts[m]
        both = [iid for iid in human if iid in verd]
        agree = sum(1 for iid in both if verd[iid] == human[iid])
        both_u = [iid for iid in both if iid in unan]
        agree_u = sum(1 for iid in both_u if verd[iid] == human[iid])
        lines.append(f"| {m} | {len(both)}/100 | {agree/len(both):.1%} | {agree_u/len(both_u):.1%} |")

    report = "\n".join(lines) + "\n"
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
