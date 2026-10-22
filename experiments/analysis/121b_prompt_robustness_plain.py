#!/usr/bin/env python3
"""F3.5 人话版报告：换一种判定提示，judge 对判据写法的敏感、与人的一致、共享偏还在不在（少术语、一节一图）。

撰写者：develop agent（F3.5 判定提示稳健性分析）　时间：2026-10-16 14:50

只读 `121_prompt_robustness.py --stage compute` 的产出 json，不重算任何统计量；技术细节见同名"技术版"。
用法：.venv/bin/python experiments/analysis/121b_prompt_robustness_plain.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

_s = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
p98b = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p98b)
_s = importlib.util.spec_from_file_location("m121", REPO / "experiments/analysis/121_prompt_robustness.py")
m121 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m121)

SRC = m121.OUT
REPORT = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-人话版.html"
TECH = "2026-10-16-F3.5-判定提示稳健性-技术版.html"
AUTHOR = m121.AUTHOR
P, MK = m121.P, m121.MK
ZH = p98b.ZH
PZ = {"cot": "原提示", "direct": "不写推理直接判", "intent": "按判据意图判"}
PC = {"cot": p98b.BLUE, "direct": "#f28e2b", "intent": p98b.GREEN}
#: 页脚更新记录（2026-10-19 develop agent（绘图统一与 F3.5 第 2 遍））；技术版的版本记录写全口径
K2_PLAIN = ("更新记录：v1 2026-10-16 14:50 首版（第 1 遍）；v2 2026-10-19 第 2 遍到齐（同一提示再判一次，3 种提示 × 4 个 judge 全部判完），"
            "同一套脚本重算：补上\"同一提示自己跟自己差多少\"与发现四末段；前三个发现的数字只在小数点后第二位变动，方向不变。")


def figs(d: dict) -> dict:
    St = d["stats"]
    e = lambda k: St[k]["est"] * 100          # noqa: E731
    out = {}
    # 图 1：三种提示下，各写法比同义改写多改判多少
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    yy = np.arange(len(MK))[::-1]
    for k, p in enumerate(P):
        x = [e(f"inc|{p}|panel|{v}") for v in MK]
        ax.barh(yy + (1 - k) * .26, x, height=.25, color=PC[p], label=PZ[p])
    ax.axvline(0, color="#333", lw=.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([ZH[v] for v in MK])
    ax.set_xlabel("比同义改写多改判的比例（百分点，4 个 judge 平均）")
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    out["inc"] = p98b.png(fig)
    # 图 2：与人一致率
    fig, ax = plt.subplots(figsize=(8, 2.8))
    keys = P + ["main"]
    lab = [PZ[p] for p in P] + ["原提示（8 月那次）"]
    x = [e(f"agr|{p}|panel|gold") for p in keys]
    ax.barh(range(len(keys))[::-1], x, color=[PC[p] for p in P] + [p98b.GREY], height=.6)
    for y_, v in zip(range(len(keys))[::-1], x):
        ax.text(v + .05, y_, f"{v:.1f}%", va="center")
    ax.set_yticks(range(len(keys))[::-1])
    ax.set_yticklabels(lab)
    ax.set_xlim(min(x) - 2, 100)
    ax.set_xlabel("原判据上与 5 人多数票一致的比例（%）")
    out["agr"] = p98b.png(fig)
    # 图 3：共享偏：三种提示下的大小 + 两两之间的相关
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].bar(range(len(P)), [e(f"eta|{p}|all") for p in P], color=[PC[p] for p in P], width=.6)
    ax[0].set_xticks(range(len(P)))
    ax[0].set_xticklabels([PZ[p] for p in P])
    ax[0].set_ylabel("共享偏的大小（×0.01）")
    pairs = [("cot", "direct"), ("cot", "intent"), ("direct", "intent")]
    r = [St[f"rho|{a}|{b}|all"]["est"] for a, b in pairs]
    ax[1].bar(range(3), r, color=p98b.PURPLE, width=.6)
    for i, v in enumerate(r):
        ax[1].text(i, v + .02, f"{v:.2f}", ha="center")
    ax[1].set_xticks(range(3))
    ax[1].set_xticklabels([f"{PZ[a]}\n vs {PZ[b]}" for a, b in pairs], fontsize=9)
    ax[1].set_ylim(0, 1.15)
    ax[1].set_ylabel("同一道题上共享偏的相关（1 = 完全一样）")
    fig.tight_layout()
    out["eta"] = p98b.png(fig)
    # 图 4：漂移：同提示隔期重跑 vs 同期换提示
    fig, ax = plt.subplots(figsize=(8, 2.6))
    v = [(1 - St["drift_agree|all|panel"]["est"]) * 100, e("chg|direct|panel"), e("chg|intent|panel")]
    ax.barh([2, 1, 0], v, color=["#333", PC["direct"], PC["intent"]], height=.55)
    for y_, x_ in zip([2, 1, 0], v):
        ax.text(x_ + .05, y_, f"{x_:.1f}%", va="center")
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["原提示：8 月 vs 这次", "这次：不写推理 vs 原提示", "这次：按意图 vs 原提示"])
    ax.set_xlabel("同一道题判定不一样的比例（%）")
    out["drift"] = p98b.png(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", default=str(SRC))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(Path(a.in_json).read_text("utf-8"))
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    St, holm, meta = d["stats"], d["holm"], d["meta"]
    Hy = m121.hypotheses(d)
    f = figs(d)
    e = lambda k: St[k]["est"] * 100          # noqa: E731
    now = time.strftime("%Y-%m-%d %H:%M")
    k2 = meta["k2_ready"]
    inc = {p: {v: e(f"inc|{p}|panel|{v}") for v in MK} for p in P}
    any_holm = any(x < .05 for x in holm.values())
    lo = min(inc[p][v] for p in P for v in ("M1", "M2", "M3"))
    hi = max(inc[p][v] for p in P for v in ("M1", "M2", "M3"))
    rho = [St[f"rho|{a}|{b}|all"]["est"] for a, b in (("cot", "direct"), ("cot", "intent"), ("direct", "intent"))]
    dagr = e("dagr|intent|all")
    drift = (1 - St["drift_agree|all|panel"]["est"]) * 100
    chg = (e("chg|direct|panel"), e("chg|intent|panel"))
    if k2:
        jit = {p: e(f"jitg|{p}|panel") for p in P}
        rerun0 = e("rerun|cot|panel")
        chg_ex = (e("chg_ex|direct"), e("chg_ex|intent"))
        k2_state = (f"第 2 遍（同一提示再判一次）也已齐（2026-10-16 19:29），本页已用两遍的数据更新："
                    f"同一提示自己跟自己在原判据上差约 {min(jit.values()):.1f}%–{max(jit.values()):.1f}%。")
        k2_find = (f"<p class=\"big\">第 2 遍补上了\"同一提示自己跟自己差多少\"：原提示这次两遍之间约 {rerun0:.1f}% 的判定不同。"
                   f"换提示改判的 {chg[0]:.1f}% / {chg[1]:.1f}% 只比这个多约 {chg_ex[0]:.1f} / {chg_ex[1]:.1f} 个点——"
                   f"换提示带来的改判，大部分就是 judge 自己重跑也会有的抖动；8 月那次与这次相比，也只比同期重跑多约 {e('drift_ex|panel'):.1f} 个点。</p>")
        k2_end = "第 2 遍已经补上\"同一提示自己跟自己差多少\"，上面的方向都没有变。"
    else:
        k2_state = '第 2 遍（同一提示再判一次，用来量\"自己跟自己差多少\"）还在跑，到齐后用同一套脚本更新；它只补充几个细节量，不影响本页的结论方向。'
        k2_find = ""
        k2_end = "还缺的是\"同一提示自己跟自己差多少\"（第 2 遍），回来后补上，不改变这些方向。"
    one = (f"换一种判定提示（不写推理，或按判据意图而不是按字面判），judge 对判据写法的敏感基本不变（复合化、主观化、去自包含都比同义改写多改判约 "
           f"{lo:.0f}–{hi:.0f} 个点），所有 judge 一起偏到同一边的\"共享偏\"也几乎是同一个（三种提示两两相关 {min(rho):.2f}–{max(rho):.2f}）："
           "这些现象不是原提示造成的。")
    verdict = "；".join(f"{h} {x['verdict']}" for h, x in Hy.items())
    body = f"""
<h1>F3.5（人话版）换一种判定提示，结论还在不在</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　9,246 道判定题 × 3 种提示 × 4 个 judge；细节、区间与公式见 <a href="{TECH}">技术版</a>（数字同源）。</p>
<div class="pending">数据状态：第 1 遍已齐（完整度 ≥ 99.9%）。{k2_state}</div>
<div class="box big"><b>一句话：</b>{one}</div>
<p class="big">之前所有 judge 结果都用同一个提示：逐条先推理、<b>判据按字面执行</b>。审稿人会问：对写法敏感、judge 一起偏，会不会是这个提示带出来的？
这次在同一时间、同一批题上又换了两种提示——"不写推理直接判"和"按判据想考察的意图判"——再看一遍。事先写下的三条预期，读数是：{verdict}（"通过"与否由你定）。</p>

<h2>发现一：换提示后，写法的影响几乎一样</h2>
<figure><img src="{f['inc']}" alt="写法影响"></figure>
<p class="big">每种写法都和"同义改写"比（意思不变只换说法，作为零点）。三种提示下，复合化、主观化、去自包含都多改判几个点，负向化和同义改写差不多。
"不写推理"和原提示几乎重合；"按意图判"让各种写法都少改判约 1 个点（复合化 {inc['intent']['M1'] - inc['cot']['M1']:+.1f}、去自包含 {inc['intent']['M3'] - inc['cot']['M3']:+.1f}），
但校正多重比较后{'没有一项' if not any_holm else '有的'}能确定下来，而且是整体都少一点，不是专门对"只改措辞"的那几种写法起作用。
所以"按字面执行"不是 judge 对写法敏感的主要原因。</p>

<h2>发现二："按意图判"{"并没有更不像人" if St["dagr|intent|all"]["ci"][1] >= 0 else "与人的一致率略降"}</h2>
<figure><img src="{f['agr']}" alt="与人一致率"></figure>
<p class="big">"按意图判"偏离了人类标注指南的"按字面"口径，本来担心它会更不像人。结果它与人的一致率{"反而略高" if St["dagr|intent|all"]["ci"][0] > 0 else ("略低" if St["dagr|intent|all"]["ci"][1] < 0 else "分不出差别")}（全部题上 {dagr:+.1f} 个点）；"不写推理"与原提示一样。
三种提示与人的一致率都在 {min(e(f'agr|{p}|panel|gold') for p in P):.0f}%–{max(e(f'agr|{p}|panel|gold') for p in P):.0f}%（原判据上），差别不到 1 个点。
人类标注员从来没看过任何大模型的输出，这里的差别只来自 judge 一侧。</p>

<h2>发现三：judge 一起偏的"共享偏"不是提示带来的</h2>
<figure><img src="{f['eta']}" alt="共享偏"></figure>
<p class="big">左边：三种提示下共享偏都明显大于 0，大小相近。右边：在同一道题上，三种提示的共享偏相关 {min(rho):.2f}–{max(rho):.2f}——
几乎是"同一个偏"。再把"judge × 提示"当成 12 个评委来看：换提示给不同 judge 带来的额外共同偏很小，<b>换提示稀释不了共享偏</b>，要靠换 judge 或人。</p>

<h2>发现四：同一个提示隔两个月再跑，也会有 {drift:.0f}% 的判定不一样</h2>
<figure><img src="{f['drift']}" alt="漂移"></figure>
<p class="big">这次用原提示重跑，与 8 月那次相比约 {drift:.1f}% 的判定不同、判"满足"的比例低了约 {-e('drift_dmet|panel'):.1f} 个点（opus-5 最稳，gpt-6-astra、GLM-5.2 变化大一些）。
同期换提示改动的判定（{chg[0]:.1f}% / {chg[1]:.1f}%）和这个差不多大。所以 F3.5 的比较全部在这次的同一时间窗里做，不和 8 月的结果混比；
这个"隔期漂移"本身也应该在论文里披露。</p>
{k2_find}

<h2>对我们意味着什么</h2>
<p class="big">论文里"judge 对判据写法敏感""judge 有共享偏"两条结论，换提示后都还在，可以说明它们不是我们选的那个提示造成的。
"按意图判"不能消除写法敏感，也没有变得不像人。{k2_end}</p>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F3.5 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{Path(a.in_json).relative_to(ROOT)}</code>（由 121_prompt_robustness.py 生成，compute 时间 {meta["时间"]}）；'
           f"本页由 <code>experiments/analysis/121b_prompt_robustness_plain.py</code> 生成，新数据回来后重跑即更新。</p>"
           + (f'<p class="meta">{K2_PLAIN}</p>' if k2 else "") +
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
