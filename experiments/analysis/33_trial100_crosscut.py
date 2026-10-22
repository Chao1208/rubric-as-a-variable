#!/usr/bin/env python3
"""trial-100 交叉分析：这 100 题是目前唯一同时有人工(5人)与 judge(全网格)标注的集合。

四部分：
1. 覆盖：各模型在这 100 题上的完成情况
2. 人工侧：Krippendorff α（整体 + 按 variant_type）、多数派规模分布、判定偏斜
3. judge 侧：与人类多数票一致率（全 100 / 78 全票题 / 22 非全票题）、judge 之间的 α
4. 交叉（RQ2 前身）：人类分歧程度 × judge 分歧程度，看两者是否落在同一批题上

输出 results/judge/trial100_crosscut.md 并打印到 stdout。
"""
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
HUMAN = REPO / "data/human_labels/trial100.jsonl"
ITEMS_META = REPO / "data/items.jsonl"
OUT = RES / "trial100_crosscut.md"

GRID = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
        "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
        "Gemini 3.7 Flash"]
OFF_GRID = ["Kimi K3"]  # 已从网格移除，但这 100 题跑全了，附录参考
VT_ORDER = ["gold", "M1", "M2", "M3", "M4", "M5"]
SLUG = re.compile(r"[^A-Za-z0-9._-]+")


def alpha_nominal(units: list[list[str]]) -> float | None:
    """Krippendorff α（名义尺度，允许每单元评分者数不同）。units = 每题的标签列表。"""
    o: dict[tuple[str, str], float] = defaultdict(float)
    for labels in units:
        m = len(labels)
        if m < 2:
            continue
        cnt = Counter(labels)
        for c, nc in cnt.items():
            o[(c, c)] += nc * (nc - 1) / (m - 1)
            for k, nk in cnt.items():
                if c != k:
                    o[(c, k)] += nc * nk / (m - 1)
    if not o:
        return None
    cats = sorted({c for c, _ in o})
    n_c = {c: sum(o[(c, k)] for k in cats) for c in cats}
    n = sum(n_c.values())
    if n < 2:
        return None
    do = sum(v for (c, k), v in o.items() if c != k)
    de = sum(n_c[c] * n_c[k] / (n - 1) for c in cats for k in cats if c != k)
    return None if de == 0 else 1 - do / de


def judge_labels(model_id: str, item_ids: set[str]) -> dict[str, str]:
    p = RES / SLUG.sub("_", model_id) / "results.jsonl"
    latest: dict[str, dict] = {}
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        if r["item_id"] in item_ids:
            latest[r["key"]] = r
    return {r["item_id"]: r["verdict"] for r in latest.values() if r["status"] == "ok"}


def main() -> None:
    human = {json.loads(l)["item_id"]: json.loads(l) for l in HUMAN.open(encoding="utf-8")}
    ids = set(human)
    vt = {json.loads(l)["item_id"]: json.loads(l)["variant_type"]
          for l in ITEMS_META.open(encoding="utf-8")}

    L = [f"# trial-100 交叉分析（n={len(ids)}：唯一同时有人工 5 人与 judge 全网格标注的集合）", ""]

    # ---- 1. 覆盖 ----
    jl = {m: judge_labels(m, ids) for m in GRID + OFF_GRID}
    L += ["## 1. 覆盖", "",
          f"- 网格模型 {len(GRID)} 个（grid v1.1 / 7 家族），均覆盖全部 {len(ids)} 题："
          + "；".join(f"{m} {len(jl[m])}" for m in GRID),
          f"- 网格外参考：" + "；".join(f"{m} {len(jl[m])}" for m in OFF_GRID)
          + "（Kimi K3 已因吞吐移出网格，这 100 题跑全了，仅附录用）",
          f"- 人工：每题 5 份标注，共 {5 * len(ids)} 条判定", ""]

    # ---- 2. 人工侧 ----
    L += ["## 2. 人工侧一致性", ""]
    a_all = alpha_nominal([h["labels"] for h in human.values()])
    L += [f"整体 Krippendorff α = **{a_all:.3f}**（名义尺度，5 评分者）", "",
          "| variant | n | α | 多数票 MET 占比 |", "|---|---|---|---|"]
    for v in VT_ORDER:
        sub = [h for i, h in human.items() if vt[i] == v]
        if not sub:
            continue
        a = alpha_nominal([h["labels"] for h in sub])
        met = sum(1 for h in sub if h["majority_label"] == "MET") / len(sub)
        L.append(f"| {v} | {len(sub)} | {a:.3f} |" if a is not None else f"| {v} | {len(sub)} | — |")
        L[-1] += f" {met:.0%} |"
    dist = Counter(h["majority_size"] for h in human.values())
    lab = Counter(l for h in human.values() for l in h["labels"])
    L += ["", f"多数派规模分布：" + "，".join(f"{k}/5 → {dist[k]} 题" for k in sorted(dist, reverse=True)),
          f"500 条判定的标签分布：" + "，".join(f"{k} {v}" for k, v in lab.most_common()), ""]

    # ---- 3. judge 侧 ----
    unan = {i for i, h in human.items() if h["unanimous"]}
    split = ids - unan
    L += ["## 3. judge vs 人类多数票", "",
          f"| 模型 | 全 {len(ids)} 题 | {len(unan)} 全票题 | {len(split)} 非全票题 | judge MET 占比 |",
          "|---|---|---|---|---|"]

    def agree(m: str, subset: set[str]) -> tuple[int, int]:
        v = jl[m]
        both = [i for i in subset if i in v]
        return sum(1 for i in both if v[i] == human[i]["majority_label"]), len(both)

    rows = []
    for m in GRID + OFF_GRID:
        a_all_n, n_all = agree(m, ids)
        a_u, n_u = agree(m, unan)
        a_s, n_s = agree(m, split)
        met = sum(1 for x in jl[m].values() if x == "MET") / max(len(jl[m]), 1)
        rows.append((m, a_all_n / n_all if n_all else 0, a_all_n, n_all,
                     a_u / n_u if n_u else 0, a_s / n_s if n_s else 0, n_s, met))
    for m, r, a, n, ru, rs, ns, met in sorted(rows, key=lambda x: -x[1]):
        tag = "" if m in GRID else " *(网格外)*"
        L.append(f"| {m}{tag} | {r:.0%} ({a}/{n}) | {ru:.0%} | {rs:.0%} ({ns} 题) | {met:.0%} |")

    hmet = sum(1 for h in human.values() if h["majority_label"] == "MET") / len(ids)
    L += ["", f"人类多数票 MET 占比 = {hmet:.0%}（对照上表末列：judge 的偏斜与人类同向）", ""]

    # judge 之间的 α + 集成多数票
    ja = alpha_nominal([[jl[m][i] for m in GRID if i in jl[m]] for i in ids])
    ens: dict[str, str] = {}
    for i in ids:
        votes = Counter(jl[m][i] for m in GRID if i in jl[m])
        ens[i] = votes.most_common(1)[0][0]
    ens_all = sum(1 for i in ids if ens[i] == human[i]["majority_label"]) / len(ids)
    ens_u = sum(1 for i in unan if ens[i] == human[i]["majority_label"]) / len(unan)
    ens_s = sum(1 for i in split if ens[i] == human[i]["majority_label"]) / len(split)
    best = max(rows, key=lambda x: x[1])
    L += [f"- **judge 之间** α = **{ja:.3f}**（{len(GRID)} 模型互评）vs 人工 α = {a_all:.3f}"
          f"：模型彼此比人类彼此{'更一致' if ja > a_all else '更不一致'}",
          f"- **10 模型集成多数票** vs 人类多数票：全 {len(ids)} 题 {ens_all:.0%}、"
          f"全票题 {ens_u:.0%}、非全票题 {ens_s:.0%}"
          f"（最佳单模型 {best[0]} {best[1]:.0%}）", ""]

    # ---- 4. 交叉 ----
    L += ["## 4. 人类分歧 × judge 分歧（RQ2 四象限前身）", "",
          "judge 分歧 = 10 个模型里少数派的占比；按人类多数派规模分层：", "",
          "| 人类多数派 | 题数 | judge 全体一致 | judge 有分歧 | judge 平均少数派 | judge-人类 一致率 |",
          "|---|---|---|---|---|---|"]
    for size in sorted({h["majority_size"] for h in human.values()}, reverse=True):
        sub = [i for i in ids if human[i]["majority_size"] == size]
        unanimity, minority, agr = 0, [], 0
        for i in sub:
            votes = Counter(jl[m][i] for m in GRID if i in jl[m])
            tot = sum(votes.values())
            top = votes.most_common(1)[0][1]
            if top == tot:
                unanimity += 1
            minority.append((tot - top) / tot)
            agr += ens[i] == human[i]["majority_label"]
        L.append(f"| {size}/5 | {len(sub)} | {unanimity} | {len(sub)-unanimity} | "
                 f"{sum(minority)/len(minority):.1%} | {agr/len(sub):.0%} |")

    L += ["", "读法：人类越分歧的题，judge 也越分歧、且 judge 与人类多数票越不一致——"
          "两侧的\"难\"落在同一批题上，支持把\"人类分歧\"当作判据可验证性的代理指标（RQ2 主设计）。", "",
          f"> 注：n={len(ids)}，按 variant 分层后每格仅 4–36 题，以上仅看方向；"
          "正式结论待 pilot 776 与全量批回收。", ""]

    report = "\n".join(L)
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
