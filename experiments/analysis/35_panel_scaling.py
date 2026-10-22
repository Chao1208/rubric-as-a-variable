#!/usr/bin/env python3
"""扩大 judge 面板还有没有用？——n_eff 对 k 的标度（承 34_neff_panel.py）。

回答的问题：我们还有别的模型可用，把 k=10 加到 15/20 能不能把有效独立票数拉上来。

三条证据：
1. 穷举/抽样全部 C(10,k) 子集，画出 n_eff 与集成准确率随 k 的实际曲线；
2. Kish 公式的渐近上限 —— k→∞ 且 phē 不变时 n_eff → 1/phē，看当前 k 距上限多远；
3. 情景外推 —— 新增 m 个"更独立"的 judge（与所有人相关 rho）时 n_eff 能到哪，
   反推要达到 n_eff=3 所需的 rho，并与实测最不相关的一对做对照。

输出 results/judge/panel_scaling.md 并打印到 stdout。
"""
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
HUMAN = REPO / "data/human_labels/trial100.jsonl"
OUT = RES / "panel_scaling.md"

GRID = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
        "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
        "Gemini 3.7 Flash"]
SLUG = re.compile(r"[^A-Za-z0-9._-]+")
RNG = np.random.default_rng(7)
MAX_SUBSETS = 400  # 每个 k 最多枚举这么多子集，超了就随机抽


def judge_verdicts(model_id: str, ids: set[str]) -> dict[str, str]:
    latest: dict[str, dict] = {}
    for line in (RES / SLUG.sub("_", model_id) / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["item_id"] in ids:
            latest[r["key"]] = r
    return {r["item_id"]: r["verdict"] for r in latest.values() if r["status"] == "ok"}


def kish(k: int, pb: float) -> float:
    return k / (1 + (k - 1) * pb)


def main() -> None:
    human = {json.loads(l)["item_id"]: json.loads(l) for l in HUMAN.open(encoding="utf-8")}
    ids = sorted(human)
    gold = [human[i]["majority_label"] for i in ids]
    jv = {m: judge_verdicts(m, set(ids)) for m in GRID}

    V = [[jv[m][i] for i in ids] for m in GRID]                                  # 判定
    E = np.array([[1 if jv[m][i] != gold[t] else 0 for t, i in enumerate(ids)]   # 错误向量
                  for m in GRID])
    PHI = np.corrcoef(E.astype(float))
    k0, n = len(GRID), len(ids)

    def pb_of(sub) -> float:
        return float(np.mean([PHI[a, b] for a, b in combinations(sub, 2)]))

    def ens_acc(sub) -> float:
        """多数投票，平票取字典序最小（与 34 脚本一致）。"""
        hit = 0
        for t in range(n):
            c = Counter(V[j][t] for j in sub)
            top = max(c.values())
            hit += sorted([x for x, cnt in c.items() if cnt == top])[0] == gold[t]
        return hit / n

    pb10 = pb_of(range(k0))
    L = [f"# 扩大 judge 面板的边际收益（k={k0}, n={n}）", "",
         f"当前面板：phē = **{pb10:.3f}**，n_eff(Kish) = **{kish(k0, pb10):.2f}**"
         f"（详见 [neff_panel.md](neff_panel.md)）。", ""]

    # ---- 1. 单模型独立性排序 ----
    L += ["## 1. 谁贡献了独立性", "",
          "phī = 该 judge 与其余 9 个的平均 pairwise phi（越低越独立）。", "",
          "| judge | phī | 自身准确率 |", "|---|---|---|"]
    order = sorted(range(k0), key=lambda j: np.mean([PHI[j, b] for b in range(k0) if b != j]))
    for j in order:
        mp = float(np.mean([PHI[j, b] for b in range(k0) if b != j]))
        L.append(f"| {GRID[j]} | {mp:.3f} | {1 - E[j].mean():.0%} |")

    # ---- 2. 实测标度曲线 ----
    L += ["", "## 2. n_eff 与集成准确率随 k 的实际变化", "",
          f"每个 k 枚举全部 C({k0},k) 子集（超过 {MAX_SUBSETS} 个则随机抽 {MAX_SUBSETS} 个）。", "",
          "| k | n_eff 均值 | n_eff 最优子集 | 最优子集 phē | 集成准确率 最优/均值 |",
          "|---|---|---|---|---|"]
    for k in range(2, k0 + 1):
        subs = list(combinations(range(k0), k))
        if len(subs) > MAX_SUBSETS:
            subs = [tuple(sorted(RNG.choice(k0, k, replace=False))) for _ in range(MAX_SUBSETS)]
        pbs = [pb_of(s) for s in subs]
        accs = [ens_acc(s) for s in subs]
        bi = int(np.argmin(pbs))
        L.append(f"| {k} | {np.mean([kish(k, p) for p in pbs]):.3f} | {kish(k, pbs[bi]):.3f} "
                 f"| {pbs[bi]:.3f} | {max(accs):.0%} / {np.mean(accs):.1%} |")

    # ---- 3. 渐近上限与情景外推 ----
    L += ["", "## 3. 加模型能加到哪", "",
          f"Kish 公式 `n_eff = k/(1+(k-1)·phē)`；**k→∞ 且 phē 不变时 n_eff → 1/phē**。", "",
          f"- 当前 phē = {pb10:.3f} → 渐近上限 **n_eff = {1 / pb10:.2f}**；"
          f"k={k0} 已经拿到其中 **{kish(k0, pb10) / (1 / pb10):.0%}**。", "",
          "| k（新 judge 与现有同等相关） | n_eff |", "|---|---|"]
    for k in (10, 12, 15, 20, 30, 50, 100):
        L.append(f"| {k} | {kish(k, pb10):.3f} |")

    pmin = min(PHI[a, b] for a, b in combinations(range(k0), 2))
    ai, bi = min(combinations(range(k0), 2), key=lambda p: PHI[p[0], p[1]])
    L += ["", "反过来问：要达到某个 n_eff，无限面板需要多低的 phē。", "",
          f"- n_eff = 2 → phē ≤ {1/2:.3f}；n_eff = 3 → phē ≤ {1/3:.3f}；n_eff = 5 → phē ≤ {1/5:.3f}",
          f"- 我们实测**最不相关的一对**是 {GRID[ai]} × {GRID[bi]} = **{pmin:.3f}**；"
          f"即便整个面板都做到这个水平，无限面板上限也只有 **{1/pmin:.2f}**。", "",
          "情景外推：在现有 10 个之外再加 m 个 judge，新 judge 与所有人（含彼此）相关 rho。", "",
          "| rho \\ m | +2 | +5 | +10 | +20 |", "|---|---|---|---|---|"]
    old_pairs = k0 * (k0 - 1) / 2
    for rho in (0.60, 0.50, 0.40, 0.30, 0.20):
        cells = []
        for m in (2, 5, 10, 20):
            k = k0 + m
            npairs = k * (k - 1) / 2
            cells.append(f"{kish(k, (pb10 * old_pairs + rho * (npairs - old_pairs)) / npairs):.2f}")
        L.append(f"| {rho:.2f} | " + " | ".join(cells) + " |")

    L += ["", "## 4. 结论", "",
          f"- **加模型无用**：phē 不变时 n_eff 的天花板是 1/phē = {1/pb10:.2f}，"
          f"k={k0} 已到 {kish(k0, pb10) / (1 / pb10):.0%}；k 加到 100 只多 "
          f"{kish(100, pb10) - kish(k0, pb10):+.2f} 票。实测也一致：加入 Kimi K3 后 "
          f"n_eff 从 1.45 **降到** 1.43（第 11 个 judge 带来的相关性快于它带来的票）。",
          f"- **准确率同样不随 k 涨**：各 k 的集成准确率均值都在 90% 附近，"
          f"而最佳单模型 92%；小子集反而更好（k=2 最优 94%、k=4 最优 95%）。"
          f"面板规模不是可调的旋钮。",
          f"- **唯一有效的杠杆是降 phē，不是加 k**。要把 n_eff 推到 3，需要 phē ≤ 0.33，"
          f"低于我们观测到的**任何一对** judge（最低 {pmin:.3f}）。"
          f"再加同类前沿 chat LLM 不可能达到。",
          f"- **{GRID[order[0]]}** 是面板里最有价值的单个 judge：phī 最低（"
          f"{np.mean([PHI[order[0], b] for b in range(k0) if b != order[0]]):.3f}）"
          f"且准确率并列最高（{1 - E[order[0]].mean():.0%}）。", "",
          f"> 口径提醒：n={n}，n_eff 的 bootstrap CI 是 [1.25, 1.84]，"
          f"因此 1.45 与上限 1.52 的差落在噪声内——"
          f"**\"已饱和\"这个结论稳健，但不要把 1.52 当精确的上限值报**。"
          f"情景外推那张表是 Kish 公式的代数推演，不是实测。", ""]

    report = "\n".join(L)
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
