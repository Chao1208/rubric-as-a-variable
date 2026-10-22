#!/usr/bin/env python3
"""试点批阶段性交叉分析：trial-100 + pilot_remaining 已回 4 子批（516 题）= 616 题。

结构沿用 33_trial100_crosscut.py，n 从 100 → 616，新增：
- Krippendorff α 的 item 级 bootstrap CI（整体 + 按 variant）
- 人工侧 gold−突变 MET 差（人类版敏感性预览）与 judge 侧同题对照
- 置信度分析（按 variant / 按多数派规模）

输出 results/human/pilot616_crosscut.md 并打印到 stdout。
"""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
RES_J = REPO / "results/judge"
HUMAN_SRC = [REPO / "data/human_labels/trial100.jsonl",
             REPO / "data/human_labels/pilot_partial_20260907.jsonl"]
ITEMS_META = REPO / "data/items.jsonl"
OUT = REPO / "results/human/pilot616_crosscut.md"

GRID = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
        "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
        "Gemini 3.7 Flash"]
VT_ORDER = ["gold", "M1", "M2", "M3", "M4", "M5"]
SLUG = re.compile(r"[^A-Za-z0-9._-]+")
N_BOOT = 2000


def alpha_nominal(units: list[list[str]]) -> float | None:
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


def alpha_ci(units: list[list[str]], rng: random.Random) -> tuple[float, float]:
    vals = []
    for _ in range(N_BOOT):
        samp = [units[rng.randrange(len(units))] for _ in range(len(units))]
        a = alpha_nominal(samp)
        if a is not None:
            vals.append(a)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def judge_labels(model_id: str, item_ids: set[str]) -> dict[str, str]:
    p = RES_J / SLUG.sub("_", model_id) / "results.jsonl"
    latest: dict[str, dict] = {}
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        if r["item_id"] in item_ids:
            latest[r["key"]] = r
    return {r["item_id"]: r["verdict"] for r in latest.values() if r["status"] == "ok"}


def main() -> None:
    human: dict[str, dict] = {}
    for p in HUMAN_SRC:
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            assert r["item_id"] not in human
            human[r["item_id"]] = r
    ids = set(human)
    vt = {json.loads(l)["item_id"]: json.loads(l)["variant_type"]
          for l in ITEMS_META.open(encoding="utf-8")}
    rng = random.Random(20260907)

    L = [f"# 试点批阶段性交叉分析（n={len(ids)} = trial-100 + 试点已回 4 子批 516；"
         f"试点批余 260 题在途）", ""]

    # ---- 1. 覆盖 ----
    jl = {m: judge_labels(m, ids) for m in GRID}
    n_vt = Counter(vt[i] for i in ids)
    L += ["## 1. 覆盖", "",
          "- variant 构成：" + "，".join(f"{v} {n_vt[v]}" for v in VT_ORDER),
          f"- 人工 5 人/题，共 {5 * len(ids):,} 条判定；"
          f"judge 网格 10 模型覆盖：" + "；".join(f"{m} {len(jl[m])}" for m in GRID), ""]

    # ---- 2. 人工侧 ----
    a_all = alpha_nominal([h["labels"] for h in human.values()])
    lo, hi = alpha_ci([h["labels"] for h in human.values()], rng)
    L += ["## 2. 人工侧一致性与敏感性", "",
          f"整体 Krippendorff α = **{a_all:.3f}** [{lo:.3f}, {hi:.3f}]"
          f"（名义尺度，5 评分者，item 级 bootstrap ×{N_BOOT}）", "",
          "| variant | n | α [95% CI] | 多数票 MET | Δ vs gold | 平均置信度 |",
          "|---|---|---|---|---|---|"]
    met_rate = {}
    for v in VT_ORDER:
        sub = [h for i, h in human.items() if vt[i] == v]
        if not sub:
            continue
        units = [h["labels"] for h in sub]
        a = alpha_nominal(units)
        alo, ahi = alpha_ci(units, rng)
        met = sum(1 for h in sub if h["majority_label"] == "MET") / len(sub)
        met_rate[v] = met
        conf = [a2["confidence"] for h in sub for a2 in h["annotations"]
                if a2.get("confidence") is not None]
        mc = sum(conf) / len(conf) if conf else float("nan")
        d = "—" if v == "gold" else f"{met - met_rate['gold']:+.0%}"
        L.append(f"| {v} | {len(sub)} | {a:.3f} [{alo:.3f}, {ahi:.3f}] | "
                 f"{met:.0%} | {d} | {mc:.2f} |")
    dist = Counter(h["majority_size"] for h in human.values())
    lab = Counter(l for h in human.values() for l in h["labels"])
    ca = lab.get("CANNOT_ASSESS", 0)
    L += ["", "多数派规模分布：" + "，".join(f"{k}/5 → {dist[k]} 题（{dist[k]/len(ids):.0%}）"
                                    for k in sorted(dist, reverse=True)),
          f"{5*len(ids):,} 条判定：" + "，".join(f"{k} {v}" for k, v in lab.most_common())
          + f"；CANNOT_ASSESS 占比 {ca/(5*len(ids)):.1%}", ""]

    # 置信度 × 一致性
    L += ["置信度（1–3）按多数派规模：",]
    for size in sorted(dist, reverse=True):
        conf = [a2["confidence"] for i, h in human.items()
                if h["majority_size"] == size
                for a2 in h["annotations"] if a2.get("confidence") is not None]
        L.append(f"- {size}/5 题：均值 {sum(conf)/len(conf):.2f}（{len(conf)} 条）")
    L.append("")

    # ---- 3. judge vs 人类多数票 ----
    unan = {i for i, h in human.items() if h["unanimous"]}
    split = ids - unan
    L += ["## 3. judge vs 人类多数票", "",
          f"| 模型 | 全 {len(ids)} 题 | {len(unan)} 全票题 | {len(split)} 非全票题 | judge MET |",
          "|---|---|---|---|---|"]

    def agree(m: str, subset: set[str]) -> tuple[int, int]:
        v = jl[m]
        both = [i for i in subset if i in v]
        return sum(1 for i in both if v[i] == human[i]["majority_label"]), len(both)

    rows = []
    for m in GRID:
        a_n, n_all = agree(m, ids)
        u_n, nu = agree(m, unan)
        s_n, ns = agree(m, split)
        met = sum(1 for x in jl[m].values() if x == "MET") / max(len(jl[m]), 1)
        rows.append((m, a_n / n_all, u_n / nu, s_n / ns, met))
    for m, r, ru, rs, met in sorted(rows, key=lambda x: -x[1]):
        L.append(f"| {m} | {r:.1%} | {ru:.1%} | {rs:.1%} | {met:.0%} |")

    ja = alpha_nominal([[jl[m][i] for m in GRID if i in jl[m]] for i in ids])
    ens = {i: Counter(jl[m][i] for m in GRID if i in jl[m]).most_common(1)[0][0]
           for i in ids}
    e_all = sum(1 for i in ids if ens[i] == human[i]["majority_label"]) / len(ids)
    e_u = sum(1 for i in unan if ens[i] == human[i]["majority_label"]) / len(unan)
    e_s = sum(1 for i in split if ens[i] == human[i]["majority_label"]) / len(split)
    hmet = sum(1 for h in human.values() if h["majority_label"] == "MET") / len(ids)
    best = max(rows, key=lambda x: x[1])
    L += ["", f"- 人类多数票 MET = {hmet:.0%}；judge 之间 α = {ja:.3f} vs 人工 α = {a_all:.3f}",
          f"- 10 模型集成多数票：全体 {e_all:.1%} / 全票题 {e_u:.1%} / 非全票题 {e_s:.1%}"
          f"（最佳单模型 {best[0]} {best[1]:.1%}）", ""]

    # judge 侧同题 MET（与人工侧 Δ 对照）
    L += ["judge 侧同 616 题的 MET 率（10 模型平均）按 variant：", "",
          "| variant | 人类多数票 MET | judge 平均 MET | 人类 Δ vs gold | judge Δ vs gold |",
          "|---|---|---|---|---|"]
    jmet = {}
    for v in VT_ORDER:
        sub = [i for i in ids if vt[i] == v]
        if not sub:
            continue
        per_m = [sum(1 for i in sub if jl[m].get(i) == "MET") /
                 max(sum(1 for i in sub if i in jl[m]), 1) for m in GRID]
        jmet[v] = sum(per_m) / len(per_m)
        hd = "—" if v == "gold" else f"{met_rate[v] - met_rate['gold']:+.1%}"
        jd = "—" if v == "gold" else f"{jmet[v] - jmet['gold']:+.1%}"
        L.append(f"| {v} | {met_rate[v]:.0%} | {jmet[v]:.0%} | {hd} | {jd} |")
    L.append("")

    # ---- 4. 交叉 ----
    L += ["## 4. 人类分歧 × judge 分歧", "",
          "| 人类多数派 | 题数 | judge 全体一致 | judge 平均少数派占比 | 集成-人类一致率 |",
          "|---|---|---|---|---|"]
    for size in sorted(dist, reverse=True):
        sub = [i for i in ids if human[i]["majority_size"] == size]
        unanimity, minority, agr = 0, [], 0
        for i in sub:
            votes = Counter(jl[m][i] for m in GRID if i in jl[m])
            tot = sum(votes.values())
            top = votes.most_common(1)[0][1]
            unanimity += top == tot
            minority.append((tot - top) / tot)
            agr += ens[i] == human[i]["majority_label"]
        L.append(f"| {size}/5 | {len(sub)} | {unanimity}（{unanimity/len(sub):.0%}） | "
                 f"{sum(minority)/len(minority):.1%} | {agr/len(sub):.0%} |")
    L += ["", f"> 注：n={len(ids)}（试点 876 的 70%），子批平台随机切分、无设计混淆；"
          "M3 仅少量进入试点。正式口径待试点余 260 题 + batch4k 回收。", ""]

    report = "\n".join(L)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
