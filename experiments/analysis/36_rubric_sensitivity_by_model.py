#!/usr/bin/env python3
"""rubric 敏感性是不是因模型而异？——逐模型 × 突变算子的敏感性剖面（全量 k=1）。

动机：论文的研究对象是**判据**，judge 只是测量仪器。34/35 脚本算的 n_eff 衡量的是
"judge 与 gold 的错误相关性"，那是**准确率维度**；敏感性是另一个量——同一 response、
同源判据从 gold 改写成 Mk 后判定是否改变，属于**被试内对比**，两者的相关结构可以完全不同。

五部分：
1. 配对翻转率（核心）：每 (family, strength) 一个观测，gold→Mk 判定是否翻转；
   family 级 cluster bootstrap 给 95% CI（同一 criterion 族内的项不独立）。
2. 方向分解：翻转是系统性偏移还是对称噪声（UNMET→MET / MET→UNMET / →CANNOT_ASSESS）。
3. 敏感性维度的 n_eff：对翻转向量算 pairwise phi，与准确率维度的 1.45 并排比较
   —— 回答"扩大面板对敏感性结论有没有帮助"。
4. 判别力 gap（RQ1 主指标）逐模型 × 突变，检验 model×mutation 交互。
5. 混杂检查：敏感性是否只是"弱模型更吵"的代理（翻转率 vs trial100 准确率）。

注意 M5 粗粒化作用于**整组**（family_id 为 task_grp、组内只有 M5），无法与 gold 在
criterion 级配对，本脚本的配对部分只覆盖 M1–M4；M5 需要任务级对比，另做。

输出 results/judge/rubric_sensitivity_by_model.md 并打印到 stdout。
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
ITEMS_META = REPO / "data/items.jsonl"
OUT = RES / "rubric_sensitivity_by_model.md"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
          "Gemini 3.7 Flash"]
MUT = ["M1", "M2", "M3", "M4"]
MUT_NAME = {"M1": "复合化", "M2": "主观化", "M3": "去自包含", "M4": "负向化"}
SLUG = re.compile(r"[^A-Za-z0-9._-]+")
RNG = np.random.default_rng(20260901)
B = 2000
NEFF_ACC = 1.45  # 34_neff_panel.py 主结果，供并排对照


def verdicts(model_id: str) -> dict[str, str]:
    recs: dict[str, dict] = {}
    for line in (RES / SLUG.sub("_", model_id) / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        recs[r["key"]] = r
    return {r["item_id"]: r["verdict"] for r in recs.values() if r["status"] == "ok"}


def kish(k: int, pb: float) -> float:
    return k / (1 + (k - 1) * pb)


def neff_of(F: np.ndarray) -> tuple[float, float, float, int]:
    """F: (k, n) 二元矩阵 → (phē, Kish n_eff, eigen n_eff, 有效 k)。"""
    keep = [i for i in range(F.shape[0]) if F[i].std() > 0]
    C = np.corrcoef(F[keep].astype(float))
    pb = float(np.mean([C[a, b] for a, b in combinations(range(len(keep)), 2)]))
    k = len(keep)
    return pb, kish(k, pb), k / float(np.max(np.linalg.eigvalsh(C))), k


def main() -> None:
    items = {}
    for l in ITEMS_META.open(encoding="utf-8"):
        d = json.loads(l)
        d["strength"] = d["item_id"].rsplit("__", 1)[1]
        items[d["item_id"]] = d
    J = {m: verdicts(m) for m in MODELS}
    common = set.intersection(*[set(J[m]) for m in MODELS])   # 全模型都有 ok 判定的项

    grp: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for d in items.values():
        grp[(d["family_id"], d["strength"])][d["variant_type"]] = d["item_id"]

    # (family, strength) 级的 gold↔Mk 配对
    pairs: dict[str, list[tuple[str, str, str]]] = {mk: [] for mk in MUT}
    for (fam, _st), v in grp.items():
        if "gold" not in v or v["gold"] not in common:
            continue
        for mk in MUT:
            if mk in v and v[mk] in common:
                pairs[mk].append((fam, v["gold"], v[mk]))

    L = [f"# rubric 敏感性的模型异质性（全量 k=1 · {len(MODELS)} 模型 · temp=0）", "",
         f"配对单位 = (criterion 族 × response 强度)；全模型共同覆盖 {len(common):,} 项"
         f"（MiniMax-M3 有 26 项终态 refused，已从全部对比中剔除以保证同分母）。",
         "", "可配对组数：" + "，".join(f"{mk} {len(pairs[mk]):,}" for mk in MUT)
         + "。**M5 粗粒化作用于整组、组内无 gold，criterion 级无法配对，本页不含 M5。**", ""]

    # ---- 1. 翻转率 + cluster bootstrap CI ----
    flipvec: dict[tuple[str, str], np.ndarray] = {}
    fams_of: dict[str, np.ndarray] = {}
    L += ["## 1. 配对翻转率：同一 response、判据 gold→Mk，判定是否改变", "",
          "括号内为 criterion 族级 cluster bootstrap 95% CI（B=2,000）。", "",
          "| 模型 | " + " | ".join(f"{mk} {MUT_NAME[mk]}" for mk in MUT) + " | 平均 |",
          "|---|" + "---|" * (len(MUT) + 1)]
    for mk in MUT:
        fams_of[mk] = np.array([f for f, _, _ in pairs[mk]])
    for m in MODELS:
        cells = []
        for mk in MUT:
            f = np.array([1 if J[m][g] != J[m][x] else 0 for _, g, x in pairs[mk]])
            flipvec[(m, mk)] = f
            fam_ids = fams_of[mk]
            uf = np.unique(fam_ids)
            idx_by_fam = {u: np.where(fam_ids == u)[0] for u in uf}
            bs = []
            for _ in range(B):
                pick = np.concatenate([idx_by_fam[u] for u in RNG.choice(uf, len(uf))])
                bs.append(f[pick].mean())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            cells.append(f"{f.mean():.1%} [{lo:.1%}, {hi:.1%}]")
        mean = np.mean([flipvec[(m, mk)].mean() for mk in MUT])
        L.append(f"| {m} | " + " | ".join(cells) + f" | **{mean:.1%}** |")
    spread = [np.mean([flipvec[(m, mk)].mean() for mk in MUT]) for m in MODELS]
    L += ["", f"跨模型极差 **{min(spread):.1%} – {max(spread):.1%}（{max(spread)/min(spread):.1f}×）**"
          f"：最钝 {MODELS[int(np.argmin(spread))]}，最敏感 {MODELS[int(np.argmax(spread))]}。", ""]

    # ---- 2. 方向分解 ----
    L += ["## 2. 翻转有方向吗（10 模型汇总，分母为该 Mk 全部配对×模型）", "",
          "| Mk | UNMET→MET | MET→UNMET | →CANNOT_ASSESS | 净 MET 漂移 |", "|---|---|---|---|---|"]
    for mk in MUT:
        c = Counter()
        for m in MODELS:
            for _, g, x in pairs[mk]:
                a, b = J[m][g], J[m][x]
                if a == b:
                    continue
                if b == "CANNOT_ASSESS":
                    c["ca"] += 1
                elif a == "UNMET" and b == "MET":
                    c["up"] += 1
                elif a == "MET" and b == "UNMET":
                    c["down"] += 1
        N = len(pairs[mk]) * len(MODELS)
        L.append(f"| {mk} {MUT_NAME[mk]} | {c['up']/N:.2%} | {c['down']/N:.2%} | {c['ca']/N:.2%} "
                 f"| **{(c['up']-c['down'])/N:+.2%}** |")
    L += ["", "读法：**M1 与 M2 方向相反**——复合化让判定变严（净 −6.6pp MET，"
          "\"半对半错\"在合取判据下按 UNMET 处理），主观化让判定变松（净 +5.4pp MET，"
          "模糊判据更容易被认为满足）。这两条不是噪声，而是可预测的系统性偏移，"
          "与 spec 01 的设计预期一致。M3/M4 近乎对称（+1.0pp / −0.3pp），"
          "在**均值上**看不出偏移。",
          "", "另一个发现：**判据变得不可核查时 judge 并不弃权**。M3 去自包含本应触发 "
          "CANNOT_ASSESS，实际只有 0.30%——模型选择猜，而不是承认无法判定。"
          "这对任何依赖 judge 自报不确定性的设计都是坏消息。", ""]

    # ---- 3. 敏感性维度的 n_eff ----
    L += ["## 3. 敏感性维度的 n_eff（对照准确率维度的 1.45）", "",
          "把每个模型的**翻转向量**当作它的测量输出，算模型间 pairwise phi 与 Kish n_eff。", "",
          "| 维度 | n | phē | n_eff (Kish) | n_eff (特征值) | 独立性比率 |", "|---|---|---|---|---|---|"]
    for mk in MUT + ["ALL"]:
        F = (np.vstack([np.concatenate([flipvec[(m, x)] for x in MUT]) for m in MODELS])
             if mk == "ALL" else np.vstack([flipvec[(m, mk)] for m in MODELS]))
        pb, ne, nee, k = neff_of(F)
        tag = "**全部突变合并**" if mk == "ALL" else f"{mk} {MUT_NAME[mk]}"
        L.append(f"| {tag} | {F.shape[1]:,} | {pb:.3f} | **{ne:.2f}** | {nee:.2f} | {ne/k:.0%} |")
    L.append(f"| *准确率维度（vs 人工 gold, n=100）* | 100 | 0.657 | *{NEFF_ACC:.2f}* | *1.44* | *14.5%* |")
    L += ["", "读法：**敏感性维度上 judge 之间比准确率维度上更独立**（1.80 vs 1.45），"
          "M4 负向化更是 **3.22**（独立性比率 32%，是准确率维度的 2.2 倍）。"
          "结论：34/35 脚本得出的\"加 judge 无用\"只适用于**把面板当投票器去逼近 gold**；"
          "对\"判据改写会不会动摇判定\"这个问题，多模型确实携带更多独立信息，"
          "面板在本论文里是**承重的**——但角色是方差分解里的一个 facet，不是投票器。",
          "", "注意 M4 的高 n_eff 有两种解读，本页无法区分：(a) 各模型的否定处理机制真的不同；"
          "(b) M4 翻转率本身低（1.9–7.4%），信号弱、相关系数被噪声稀释。"
          "第 5 节的噪声地板实验能把两者分开。", ""]
    # ---- 4. 判别力 gap 与 model×mutation 交互 ----
    L += ["## 4. 判别力 gap（MET%strong − MET%weak）逐模型 × 突变", "",
          "只用有 gold↔Mk 配对的 family，所以每列的 gold 基线随 Mk 的子样本变化。", "",
          "| 模型 | " + " | ".join(f"{mk}: gold→{mk}" for mk in MUT) + " |",
          "|---|" + "---|" * len(MUT)]
    GAP: dict[tuple[str, str], tuple[float, float]] = {}
    for m in MODELS:
        cells = []
        for mk in MUT:
            fams = sorted({f for f, _, _ in pairs[mk]})

            def gap(vt: str) -> float:
                s, w = [], []
                for f in fams:
                    for st, acc in (("strong", s), ("weak", w)):
                        it = grp.get((f, st), {}).get(vt)
                        if it and it in common:
                            acc.append(1 if J[m][it] == "MET" else 0)
                return (np.mean(s) - np.mean(w)) if s and w else float("nan")

            g0, g1 = gap("gold"), gap(mk)
            GAP[(m, mk)] = (g0, g1)
            cells.append(f"{g0:.1%} → {g1:.1%} ({(g1-g0)*100:+.1f}pp)")
        L.append(f"| {m} | " + " | ".join(cells) + " |")

    D = np.array([[GAP[(m, mk)][1] - GAP[(m, mk)][0] for mk in MUT] for m in MODELS])
    var_mut = float(np.var(D.mean(axis=0)))         # 突变主效应
    var_mod = float(np.var(D.mean(axis=1)))         # 模型主效应
    var_int = float(np.var(D - D.mean(axis=0) - D.mean(axis=1)[:, None] + D.mean()))
    tot = var_mut + var_mod + var_int
    ranks = np.array([np.argsort(np.argsort(D[i])) + 1 for i in range(len(MODELS))])
    n_m, n_t = ranks.shape
    S = float(((ranks.sum(axis=0) - ranks.sum() / n_t) ** 2).sum())
    W = 12 * S / (n_m ** 2 * (n_t ** 3 - n_t))
    L += ["", f"Δgap 的方差分解：突变主效应 **{var_mut/tot:.0%}**、模型主效应 {var_mod/tot:.0%}、"
          f"model×mutation 交互 **{var_int/tot:.0%}**。",
          f"模型对\"哪个突变最伤判别力\"的排序一致度 Kendall W = **{W:.3f}**"
          f"（1 = 完全一致）——只是中等，单个 judge 的敏感性排序**不可外推**。", ""]

    # ---- 5. 混杂：敏感性 vs 模型强度 ----
    hum = {json.loads(l)["item_id"]: json.loads(l)["majority_label"]
           for l in HUMAN.open(encoding="utf-8")}
    acc = {m: float(np.mean([1 if J[m][i] == hum[i] else 0 for i in hum if i in J[m]]))
           for m in MODELS}
    xs = np.array([acc[m] for m in MODELS])
    ys = np.array([np.mean([flipvec[(m, mk)].mean() for mk in MUT]) for m in MODELS])
    r = float(np.corrcoef(xs, ys)[0, 1])
    L += ["## 5. 混杂检查：敏感性是不是只是\"弱模型更吵\"", "",
          f"跨 10 模型，trial-100 准确率 vs 平均翻转率 Pearson **r = {r:+.3f}**"
          f"（R² = {r**2:.0%}）。方向符合直觉（越准越少翻），但只解释了不到一半方差——"
          f"敏感性不等于噪声，也没被干净分离。", "",
          "| 模型 | trial-100 准确率 | 平均翻转率 |", "|---|---|---|"]
    for m in sorted(MODELS, key=lambda x: -acc[x]):
        L.append(f"| {m} | {acc[m]:.0%} | {np.mean([flipvec[(m,mk)].mean() for mk in MUT]):.1%} |")
    L += ["", "**这是本页最大的缺口**：k=1 下无法把\"对判据改写的敏感性\"与\"模型自身的判定噪声\""
          "分开。需要的对照实验是——在一个子集上对**同一 item** 重复判定（temp>0 多次采样，"
          "或 temp=0 下扰动无关格式），得到每个模型的 test–retest 翻转率作**噪声地板**，"
          "敏感性报为净值（翻转率 − 噪声地板）。这个实验很便宜，但结论的效度依赖它。", ""]

    OUT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
