#!/usr/bin/env python3
"""噪声地板与净敏感性（Spec 04 分析端，承 36_rubric_sensitivity_by_model.py）。

数据来自 results/judge/noisefloor_t0（temp=0，与主网格同口径）与 _t1（temp=1.0），
每 item 5 次独立判定。

估计量：对同一 (criterion 族 × 强度) 单元，
    D_cross = P(V(gold) != V(Mk))        跨变体，25 个 (i,j) 组合
    D_self  = [P(V(gold) != V'(gold)) + P(V(Mk) != V'(Mk))] / 2   各 C(5,2)=10 对
    净敏感性 = D_cross − D_self
这与 RSA 里的 noise-ceiling 校正同构：把"任何两次判定都会不一致"的基线扣掉，
剩下的才是判据改写本身造成的判定改变。

四部分：
1. 噪声地板：每 (模型, 臂) 的 within-item 重测不一致率；temp=0 vs temp=1.0 对照
2. 按 variant_type 分组的地板 —— 模糊判据本身是否让判定更不稳
3. 净敏感性：逐模型 × 逐 Mk，family 级 cluster bootstrap 95% CI
4. 与 36 脚本的 k=1 原始翻转率并排，看哪些模型的敏感性是被噪声撑起来的

输出 results/judge/noise_floor.md 并打印到 stdout。数据未跑完时按已有样本报并标注覆盖率。

迁移到 lib/（2026-09-10 develop agent）
    原实现 → lib 函数（口径见 lib/DIVERGENCE.md）：
      draws()（同 key 去重 + status=ok + 按 item 聚 list）→ io.draws_by_item(on_error="raise")（第 3 组）
      SLUG.sub("_", model_id)                            → ids.model_slug()
      items.jsonl 装载（补 strength 列）                 → io.load_items(add_strength=True)（第 7.3 组）
      disc()                                             → stats.discordance（逐行等价）
      cross()                                            → stats.cross_discordance（逐行等价）
      boot()（family 级 cluster bootstrap）              → stats.bootstrap_mean_ci(clusters=fams,
                                                            b=2000, rng=RNG, cluster_order="sorted")（第 1 组：
                                                            本脚本的簇枚举序是 np.unique 的字典序，必须显式传 "sorted"）
      D_cross − D_self 的内联算式                        → formulas.net_sensitivity（同一算式）
    未改：MUT_NAME 仍保留本地副本（去掉 ids.MUT_NAME_ZH 里的 gold 项），
          否则第 2 节表头的 `MUT_NAME.get(v, '金标准')` 兜底会变成 "原判据"，产出会变。
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))                   # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import formulas, ids, io as libio, stats as libstats        # noqa: E402

RES = REPO / "results/judge"
ITEMS_META = REPO / "data/items.jsonl"
SUBSET = REPO / "data/noisefloor_items.jsonl"
OUT = RES / "noise_floor.md"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
          "Gemini 3.7 Flash"]
ARMS = {"noisefloor_t0": "temp=0（主网格口径）", "noisefloor_t1": "temp=1.0（采样）"}
MUT = ["M1", "M2", "M3", "M4"]
MUT_NAME = {k: v for k, v in ids.MUT_NAME_ZH.items() if k != "gold"}   # 保留原字典（无 gold 键）
VT_ORDER = list(ids.VARIANT_TYPES)
RNG = np.random.default_rng(20260901)
B = 2000
R = 5


def draws(arm: str, model_id: str) -> dict[str, list[str]]:
    """item_id → 该模型在该臂下的全部 ok 判定（同键取最新记录）。

    原本地实现 → io.draws_by_item（keep=None 即不过滤 item，on_error 用默认的 raise）。
    """
    p = RES / arm / ids.model_slug(model_id) / "results.jsonl"
    if not p.is_file():
        return {}
    return libio.draws_by_item(p)


disc = libstats.discordance        # 原本地 disc() → stats.discordance
# 原本地 cross() → stats.cross_discordance；本脚本只在净敏感性里用它，
# 已由 formulas.net_sensitivity 内部调用，故不再单独保留别名。


def boot(vals: list[float], fams: list[str]) -> tuple[float, float]:
    """family 级 cluster bootstrap 的 95% CI。

    原本地实现 → stats.bootstrap_mean_ci；`cluster_order="sorted"` 复现原来的
    `np.unique(fams)` 字典序枚举，共用模块级 RNG 保持调用顺序不变。
    """
    return libstats.bootstrap_mean_ci(vals, fams, b=B, rng=RNG,
                                      cluster_order="sorted", nan_policy="propagate")


def main() -> None:
    meta = libio.load_items(ITEMS_META)          # 原逐行装载 + 补 strength → io.load_items
    subset = [r["item_id"] for r in libio.iter_jsonl(SUBSET)]
    grp: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for i in subset:
        d = meta[i]
        grp[(d["family_id"], d["strength"])][d["variant_type"]] = i

    D = {arm: {m: draws(arm, m) for m in MODELS} for arm in ARMS}
    L = [f"# 判定噪声地板与净敏感性（Spec 04 · {len(subset)} item × {R} 次 × 2 臂 × 10 模型）", ""]

    # ---- 覆盖率 ----
    L += ["## 0. 覆盖率", "", f"每 (模型, 臂) 应有 {len(subset)} × {R} = {len(subset)*R:,} 条。", "",
          "| 模型 | " + " | ".join(ARMS.values()) + " |", "|---|---|---|"]
    for m in MODELS:
        cells = []
        for arm in ARMS:
            got = sum(len(v) for v in D[arm][m].values())
            cells.append(f"{got:,} ({got/(len(subset)*R):.0%})")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 1. 噪声地板 ----
    L += ["## 1. 噪声地板：同一 item 重复判定的两两不一致率", "",
          "| 模型 | " + " | ".join(ARMS.values()) + " | t1 − t0 |", "|---|---|---|---|"]
    floor: dict[tuple[str, str], float] = {}
    for m in MODELS:
        cells, vals = [], []
        for arm in ARMS:
            per = [(disc(v), meta[i]["family_id"]) for i, v in D[arm][m].items() if len(v) >= 2]
            per = [(x, f) for x, f in per if x is not None]
            if per:
                mu = float(np.mean([x for x, _ in per]))
                lo, hi = boot([x for x, _ in per], [f for _, f in per])
                floor[(m, arm)] = mu
                vals.append(mu)
                cells.append(f"**{mu:.2%}** [{lo:.2%}, {hi:.2%}]")
            else:
                cells.append("—")
        d = f"{(vals[1]-vals[0])*100:+.2f}pp" if len(vals) == 2 else "—"
        L.append(f"| {m} | " + " | ".join(cells) + f" | {d} |")
    L.append("")

    # ---- 2. 按 variant_type 的地板 ----
    L += ["## 2. 地板按 variant_type（判据本身越模糊，判定是否越不稳）", "",
          "10 模型汇总，每臂一行。", "",
          "| 臂 | " + " | ".join(f"{v} {MUT_NAME.get(v,'金标准')}" for v in VT_ORDER) + " |",
          "|---|" + "---|" * len(VT_ORDER)]
    for arm, label in ARMS.items():
        cells = []
        for vt in VT_ORDER:
            xs = [disc(v) for m in MODELS for i, v in D[arm][m].items()
                  if meta[i]["variant_type"] == vt and len(v) >= 2]
            xs = [x for x in xs if x is not None]
            cells.append(f"{np.mean(xs):.2%}" if xs else "—")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 3. 净敏感性 ----
    for arm, label in ARMS.items():
        L += [f"## 3{'ab'[list(ARMS).index(arm)]}. 净敏感性（{label}）", "",
              "净 = D_cross − D_self；括号为 family 级 cluster bootstrap 95% CI。", "",
              "| 模型 | " + " | ".join(f"{mk} {MUT_NAME[mk]}" for mk in MUT) + " |",
              "|---|" + "---|" * len(MUT)]
        for m in MODELS:
            cells = []
            for mk in MUT:
                nets, fams = [], []
                for (fam, _st), v in grp.items():
                    if "gold" not in v or mk not in v:
                        continue
                    a, b = D[arm][m].get(v["gold"], []), D[arm][m].get(v[mk], [])
                    # 原内联 dc - (dg + db) / 2 → formulas.net_sensitivity（同一算式）
                    net = formulas.net_sensitivity(a, b)
                    if net is None:
                        continue
                    nets.append(net)
                    fams.append(fam)
                if nets:
                    lo, hi = boot(nets, fams)
                    star = "" if lo <= 0 <= hi else "*"
                    cells.append(f"**{np.mean(nets):.1%}**{star} [{lo:.1%}, {hi:.1%}]")
                else:
                    cells.append("—")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L += ["", "`*` = 95% CI 不含 0。", ""]

    # 缺口成因由数据算出（原先写死"终态 refused"，实测两臂 refused 均为 0，见 io.status_counts）
    _st: dict[str, int] = {}
    for arm in ARMS:
        for m in MODELS:
            p = RES / arm / ids.model_slug(m) / "results.jsonl"
            if p.is_file():
                for k, v in libio.status_counts(p).items():
                    _st[k] = _st.get(k, 0) + v
    _status_note = "、".join(f"{k} {v:,}" for k, v in sorted(_st.items(), key=lambda kv: -kv[1]))

    L += ["## 4. 口径与局限", "",
          "- **`D_self` 本身部分是信号，不纯是噪声**。两臂对照显示 temp=1.0 的地板与 temp=0"
          "几乎相同（最大差 0.64pp，CI 全重叠）——不稳定不是解码采样噪声，而是逐 item 的"
          "判据歧义：多数 item 即使 temp=1 五次也全一致，少数近乎抛硬币且升温无用。"
          "地板按变体类型的分布佐证同一点（M3 去自包含最高、M4 最低）。"
          "因此用 `D_self` 作地板去减是**偏保守的**，净敏感性应读作下界。",
          "- 净敏感性是相对**重测**地板，不是相对**同义改写**地板。最强对照是 M0"
          "（不违反任何原则的同义改写），需新造数据，见 specs/04-noise-floor.md。",
          f"- 每 (模型, 变体, 臂) 约 {len(subset)//6} 个 item × C({R},2)=10 对，"
          f"地板在 p≈0.03 附近 SE 约 0.6pp；逐模型比较可用，细格谨慎。",
          f"- 覆盖率不足 100% 的缺口成因（按 key 去重后实测，非手写）：{_status_note}。"
          "本页只统计 status=ok。", ""]

    OUT.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"已写入 {OUT}")


if __name__ == "__main__":
    main()
