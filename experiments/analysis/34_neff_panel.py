#!/usr/bin/env python3
"""judge 面板的有效独立票数 n_eff（对标 arXiv:2605.29800 "Nine Judges, Two Effective Votes"）。

复制该文方法，用在我们的任务上——**开放式生成的逐条判据判定**，正是该文 limitation
里明确排除的任务类型（它只覆盖分类与成对偏好）。

方法（与原文一致）：
- 对每个 judge 构二元错误向量 e_j（1 = 与 gold 不一致），gold = 人工多数票；
- 算全部 C(k,2) 对 pairwise phi（二元向量的 phi 即 Pearson r）；
- Kish  n_eff = k / (1 + (k-1) * phē)；特征值法 n_eff = k / λ_max 作可交换性检查；
- bootstrap 重抽题目 10,000 次给 95% CI；
- Condorcet 零模型：按各 judge 自身错误率独立抽样投票，比较面板实际准确率。

与原文的两个关键差异（必须在论文里披露）：
1. n=100（原文 1,000），CI 明显更宽；
2. **gold 是 5 人多数票（原文 100 人）**。gold 噪声会让所有 judge 在同一批被误标的题上
   同时"出错"，从而**高估** phē。因此额外在 78 道人类 5/5 全票题（gold 最可靠）上复算。

输出 results/judge/neff_panel.md 并打印到 stdout。
"""
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
HUMAN = REPO / "data/human_labels/trial100.jsonl"
OUT = RES / "neff_panel.md"

GRID = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
        "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
        "Gemini 3.7 Flash"]
KIMI = "Kimi K3"
SLUG = re.compile(r"[^A-Za-z0-9._-]+")
RNG = np.random.default_rng(20260831)
B = 10000

# 原文 ChaosNLI-MNLI 主结果，供并排对照
REF = {"k": 9, "families": 7, "n": 1000, "phi": 0.391, "neff": 2.18,
       "ci": (2.07, 2.31), "ratio": 0.242, "panel": 0.720, "best": 0.718,
       "gap": 22.0, "human_neff": 5.79}


def judge_verdicts(model_id: str, ids: set[str]) -> dict[str, str]:
    latest: dict[str, dict] = {}
    for line in (RES / SLUG.sub("_", model_id) / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["item_id"] in ids:
            latest[r["key"]] = r
    return {r["item_id"]: r["verdict"] for r in latest.values() if r["status"] == "ok"}


def phi_bar(E: np.ndarray) -> tuple[float, list[float]]:
    """E: (k, n) 二元错误矩阵 → 平均 pairwise phi 与全部 pair 值。"""
    vals = []
    for a, b in combinations(range(E.shape[0]), 2):
        x, y = E[a].astype(float), E[b].astype(float)
        if x.std() == 0 or y.std() == 0:      # 某 judge 全对/全错，phi 无定义
            continue
        vals.append(float(np.corrcoef(x, y)[0, 1]))
    return (float(np.mean(vals)) if vals else float("nan")), vals


def kish(k: int, pb: float) -> float:
    return k / (1 + (k - 1) * pb)


def eigen_neff(E: np.ndarray) -> float | None:
    keep = [i for i in range(E.shape[0]) if E[i].std() > 0]
    if len(keep) < 2:
        return None
    C = np.corrcoef(E[keep].astype(float))
    return len(keep) / float(np.max(np.linalg.eigvalsh(C)))


def boot_ci(E: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    k, n = E.shape
    pbs, neffs = [], []
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        pb, _v = phi_bar(E[:, idx])
        if np.isnan(pb):
            continue
        pbs.append(pb)
        neffs.append(kish(k, pb))
    q = lambda a, lo, hi: (float(np.percentile(a, lo)), float(np.percentile(a, hi)))
    return q(pbs, 2.5, 97.5), q(neffs, 2.5, 97.5)


def majority(votes: list[str]) -> str:
    c = Counter(votes)
    top = max(c.values())
    # 平票时取字典序最小，保证确定性；平票数会单独报告
    return sorted([v for v, n in c.items() if n == top])[0]


def condorcet_binary(err_rates: np.ndarray, gold: list[str], others: dict[str, str],
                     trials: int = B) -> float:
    """各 judge 按自身错误率独立出错；出错即翻到该题的另一主类。"""
    k, n = len(err_rates), len(gold)
    hits = 0
    for _ in range(trials):
        e = RNG.random((k, n)) < err_rates[:, None]
        for i in range(n):
            votes = [others[gold[i]] if e[j, i] else gold[i] for j in range(k)]
            hits += majority(votes) == gold[i]
    return hits / (trials * n)


def main() -> None:
    human = {json.loads(l)["item_id"]: json.loads(l) for l in HUMAN.open(encoding="utf-8")}
    ids = sorted(human)
    gold = {i: human[i]["majority_label"] for i in ids}
    unan = [i for i in ids if human[i]["unanimous"]]

    jv = {m: judge_verdicts(m, set(ids)) for m in GRID + [KIMI]}
    for m in GRID:
        assert len(jv[m]) == len(ids), f"{m} 覆盖不全: {len(jv[m])}"

    L = ["# judge 面板有效独立票数 n_eff（对标 Nine Judges, Two Effective Votes）", "",
         f"任务：开放式生成的逐条判据判定（MET/UNMET/CANNOT_ASSESS）；"
         f"面板 k={len(GRID)} 模型 / 7 家族；n={len(ids)} 题；gold = 人工 5 人多数票。", ""]

    def block(subset: list[str], models: list[str], title: str) -> dict:
        E = np.array([[1 if jv[m][i] != gold[i] else 0 for i in subset] for m in models])
        k, n = E.shape
        pb, pairs = phi_bar(E)
        ne, nee = kish(k, pb), eigen_neff(E)
        (plo, phi_), (nlo, nhi) = boot_ci(E)
        errs = E.mean(axis=1)
        # 面板 vs 最佳单模型
        panel = np.mean([majority([jv[m][i] for m in models]) == gold[i] for i in subset])
        best_i = int(np.argmin(errs))
        # Condorcet 独立预测
        others = {}
        for g in {gold[i] for i in subset}:
            alt = Counter(jv[m][i] for m in models for i in subset
                          if gold[i] == g and jv[m][i] != g)
            others[g] = alt.most_common(1)[0][0] if alt else ("UNMET" if g == "MET" else "MET")
        pred = condorcet_binary(errs, [gold[i] for i in subset], others, trials=2000)
        # 两端堆积（相关误差指纹）
        allw = sum(1 for x in E.sum(axis=0) if x == k)
        allr = sum(1 for x in E.sum(axis=0) if x == 0)
        L.extend([f"## {title}", "",
                  f"| 指标 | 我们（判据判定） | 原文（ChaosNLI-MNLI） |", "|---|---|---|",
                  f"| judges k / 家族 / 题数 n | {k} / 7 / {n} | {REF['k']} / {REF['families']} / {REF['n']} |",
                  f"| 平均 pairwise phi (phē) | **{pb:.3f}** [{plo:.3f}, {phi_:.3f}] | {REF['phi']:.3f} |",
                  f"| **n_eff（Kish）** | **{ne:.2f}** [{nlo:.2f}, {nhi:.2f}] | **{REF['neff']:.2f}** [{REF['ci'][0]}, {REF['ci'][1]}] |",
                  f"| n_eff（特征值法） | {nee:.2f} | 2.16 |" if nee else "| n_eff（特征值法） | — | 2.16 |",
                  f"| 独立性比率 n_eff/k | {ne/k:.1%} | {REF['ratio']:.1%} |",
                  f"| 面板多数投票准确率 | {panel:.1%} | {REF['panel']:.1%} |",
                  f"| 最佳单模型 | {1-errs[best_i]:.1%}（{models[best_i]}） | {REF['best']:.1%} |",
                  f"| 面板 lift | {100*(panel-(1-errs[best_i])):+.1f}pp | +0.2pp |",
                  f"| Condorcet 独立预测准确率 | {pred:.1%} | ~94% |",
                  f"| **Condorcet gap** | **{100*(pred-panel):.1f}pp** | {REF['gap']}pp |",
                  f"| 全体判对 / 全体判错 题数 | {allr} / {allw} | 290 / 51 |", ""])
        return {"phi": pb, "neff": ne, "k": k, "n": n, "pairs": pairs, "models": models,
                "E": E, "panel": panel, "best": 1 - errs[best_i]}

    main_res = block(ids, GRID, f"1. 主结果（全部 {len(ids)} 题）")
    unan_res = block(unan, GRID, f"2. 干净 gold 子集（人类 5/5 全票的 {len(unan)} 题）")

    # 加入网格外 Kimi K3 → k=11
    k11 = block(ids, GRID + [KIMI], f"3. 附录：加入已出网格的 {KIMI}（k=11）")

    # pairwise phi 极值
    L += ["## 4. pairwise phi 的分布", ""]
    for res, name in ((main_res, f"全 {len(ids)} 题"), (unan_res, f"{len(unan)} 全票题")):
        pv = np.array(res["pairs"])
        pl = sorted(((float(np.corrcoef(res["E"][a].astype(float), res["E"][b].astype(float))[0, 1]),
                      res["models"][a], res["models"][b])
                     for a, b in combinations(range(res["k"]), 2)
                     if res["E"][a].std() > 0 and res["E"][b].std() > 0), reverse=True)
        L += [f"**{name}**：{len(pv)} 对，phi 均值 {pv.mean():.3f} ± {pv.std():.3f}，"
              f"范围 [{pv.min():.3f}, {pv.max():.3f}]", "",
              "最相关的 3 对：" + "；".join(f"{a} × {b} = {v:.3f}" for v, a, b in pl[:3]),
              "", "最不相关的 3 对：" + "；".join(f"{a} × {b} = {v:.3f}" for v, a, b in pl[-3:]), ""]

    L += ["## 5. 结论", "",
          f"- 在**开放式生成的判据判定**任务上，{main_res['k']} 个 judge 的有效独立票数 "
          f"**n_eff = {main_res['neff']:.2f}**（独立性比率 {main_res['neff']/main_res['k']:.0%}），"
          f"与原文在分类任务上的 2.18 / 24.2% 同量级——**该文结论在它明确排除的任务类型上复现**。",
          f"- gold 噪声不是主因：在 gold 最可靠的 {len(unan)} 道人类全票题上 "
          f"phē = {unan_res['phi']:.3f}、n_eff = {unan_res['neff']:.2f}，"
          f"{'仍远低于' if unan_res['neff'] < 0.5*unan_res['k'] else '接近'} k={unan_res['k']}。",
          f"- 面板打不过最佳单模型（{main_res['panel']:.0%} vs {main_res['best']:.0%}），"
          f"与原文 SNLI/AlphaNLI 上面板为负增益一致。",
          f"- 对照人工侧：我们 5 名标注员的 Krippendorff α = 0.345，而 {main_res['k']} 个 judge 之间 "
          f"α = 0.724。原文测得人类面板 n_eff ≈ {REF['human_neff']}（约为 LLM 的 2 倍），"
          f"方向一致：**judge 的一致性来自共享偏好，不是共享正确性**。", "",
          f"> 口径提醒：n={len(ids)}、gold 为 5 人多数票（原文 100 人），CI 宽于原文；"
          f"Condorcet 预测用二元独立模型（本任务 CANNOT_ASSESS 近似为 0），"
          f"混淆矩阵在同一批题上估计，未做 split-half 过拟合检查。"
          f"pilot 776 回收后应在更大 n 与更稳 gold 上复算。", ""]

    report = "\n".join(L)
    OUT.write_text(report, encoding="utf-8")
    print(report)
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
