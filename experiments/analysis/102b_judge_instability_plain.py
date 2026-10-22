#!/usr/bin/env python3
"""F2.2 人话版报告：9 个 judge 自己有多不稳定（不看人；少术语、一节一图）。

撰写者：主 session（Ducc）　时间：2026-10-11 11:40

只读 `102_judge_instability.py --stage compute` 的产出 json（人类对照只读 F2.1 的 json），不重算任何统计量；技术细节见同名"技术版"。
用法：.venv/bin/python experiments/analysis/102b_judge_instability_plain.py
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
import pandas as pd                      # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

spec = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
p98b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p98b)

SRC = REPO / "results/analysis/102_judge_instability.json"
F93 = REPO / "results/analysis/93_invariance_v12.json"          # 技术版第 8 节同源
F21 = REPO / "results/analysis/101_human_instability.json"
F126 = REPO / "results/analysis/126_review_invariance_jitter.json"   # 技术版第 9 节同源（2026-10-19 评审复算 R5/R6）
_sp98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(_sp98)
_sp98.loader.exec_module(m98)                # 只用 m98.cheng（“X 成”读法，与技术版同一函数）
REPORT = ROOT / "Project/experiment_reports/2026-10-11-F2.2-judge不稳定性-人话版.html"
TECH = "2026-10-11-F2.2-judge不稳定性-技术版.html"
F21_PLAIN = "2026-10-10-F2.1-人类不稳定性-人话版.html"
AUTHOR = "主 session（Ducc）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
PV = ["M0", "M1", "M2", "M3", "M4"]
ZH, BLUE, GREEN, RED, GREY = p98b.ZH, p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY
ZH = ZH | {"gold": "原判据"}
ORANGE = "#f28e2b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(SRC.read_text("utf-8"))
    S, N = d["stats"], d["n"]
    H = json.loads(F21.read_text("utf-8"))["stats"]
    e = lambda k: S[k]["est"] * 100
    h = lambda k: H[k]["est"] * 100
    nj, sh = len(N["models"]), N["short"]
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    font_manager.fontManager.addfont(p98b.FONT)

    # ---------------- 图 1：同一个自己 vs 两个之间：judge 与人并排
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    rows = [("人：同一个人隔几天重标", h("bt_within"), BLUE), ("人：两个不同的人", h("bt_between"), RED),
            ("judge：同一个 judge 重跑", e("rp_within|all"), BLUE), ("judge：两个不同的 judge", e("rp_between|all"), RED)]
    yy = [3.3, 2.5, 1, .2]
    for y_, (lab, x, c) in zip(yy, rows):
        ax.barh(y_, x, color=c, height=.6)
        ax.text(x + .3, y_, f"{x:.0f} 道" if x >= 5 else f"{x:.1f} 道", va="center")
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 18)
    ax.set_xlabel("每 100 道题里，两次判定不一样的题数")
    f1 = p98b.png(fig)

    # ---------------- 图 2：9 个 judge 的松紧（点）与重跑抖动（条）
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    yj = np.arange(nj)[::-1]
    lean = np.array([e(f"lean|{j}|gold") for j in range(nj)])
    axs[0].scatter(lean, yj, s=70, color=BLUE)
    axs[0].axvline(0, color=GREY, lw=1)
    axs[0].set_yticks(yj); axs[0].set_yticklabels(sh)
    axs[0].set_xlabel("比其他 judge 更爱判“满足”（每 100 道）\n← 偏严 ｜ 偏松 →")
    jit = np.array([e(f"jit|{j}") for j in range(nj)])
    axs[1].barh(yj, jit, color=ORANGE, height=.6)
    for y_, x in zip(yj, jit):
        axs[1].text(x + .1, y_, f"{x:.1f}", va="center", fontsize=10)
    axs[1].set_yticks(yj); axs[1].set_yticklabels(sh)
    axs[1].set_xlabel("同一道题重跑，每 100 次里变了几次")
    fig.tight_layout()
    f2 = p98b.png(fig)

    # ---------------- 图 3：9 个 judge 的票型（原判据 vs 复合化 vs 粗粒化），100% 堆叠
    fig, ax = plt.subplots(figsize=(9, 2.6))
    cols = [GREEN, "#a0cbe8", "#f1ce63", ORANGE, RED]
    labs = ["9 个全一样", "8:1", "7:2", "6:3", "5:4"]
    vs = ["gold", "M1", "M5"]
    for i, v in enumerate(vs[::-1]):
        left = 0
        for (k, c, lab) in zip(("sp90", "sp81", "sp72", "sp63", "sp54"), cols, labs):
            x = e(f"{k}|{v}")
            ax.barh(i, x, left=left, color=c, label=lab if i == 0 else None)
            if x > 5:
                ax.text(left + x / 2, i, f"{x:.0f}", ha="center", va="center", fontsize=10)
            left += x
    ax.set_yticks(range(len(vs))); ax.set_yticklabels([ZH[v] for v in vs[::-1]])
    ax.set_xlim(0, 100); ax.set_xlabel("每 100 道题里")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.35), ncol=5, frameon=False, fontsize=10)
    f3 = p98b.png(fig)

    # ---------------- 图 4：改写前后，单个 judge 多翻了多少（扣掉重跑抖动）
    fig, ax = plt.subplots(figsize=(8, 3.2))
    xs = [e(f"pr_dflip|{v}") for v in PV]
    lo = [S[f"pr_dflip|{v}"]["ci"][0] * 100 for v in PV]
    hi = [S[f"pr_dflip|{v}"]["ci"][1] * 100 for v in PV]
    cs = [GREY, RED, "#b07aa1", "#76b7b2", BLUE]
    yp = np.arange(len(PV))[::-1]
    ax.barh(yp, xs, color=cs, height=.6, xerr=[np.array(xs) - lo, np.array(hi) - xs], error_kw=dict(lw=1, capsize=3, ecolor="#555"))
    for y_, x, u in zip(yp, xs, hi):
        ax.text(u + .2, y_, f"{x:.1f} 道", va="center")
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(yp); ax.set_yticklabels([ZH[v] for v in PV])
    ax.set_xlim(min(-.5, min(lo) - .3), max(hi) + 2)
    ax.set_xlabel("同一道题只改写法，比单纯重跑多翻的题数（每 100 道）")
    f4 = p98b.png(fig)

    # ---------------- 图 5：只改写法，judge 的倾向挪了多少（读 93 的 json，与技术版第 8 节同源；2026-10-16 develop agent（论文缺出处补报告））
    inv = ""
    if F93.exists():
        V = json.loads(F93.read_text("utf-8"))["by_mut"]
        ks = ["M2", "M3", "M4"]
        xs = [V[k]["diff"]["mean"] * 100 for k in ks]
        lo = [V[k]["diff"]["ci_lo"] * 100 for k in ks]
        hi = [V[k]["diff"]["ci_hi"] * 100 for k in ks]
        fig, ax = plt.subplots(figsize=(8, 2.4))
        yk = np.arange(len(ks))[::-1]
        ax.barh(yk, xs, color=["#b07aa1", "#76b7b2", BLUE], height=.6,
                xerr=[np.array(xs) - lo, np.array(hi) - xs], error_kw=dict(lw=1, capsize=3, ecolor="#555"))
        ax.axvline(0, color=GREY, lw=1)
        ax.set_yticks(yk); ax.set_yticklabels([ZH[k] for k in ks])
        ax.set_xlabel("比同义改写多挪的量（越大 = 越不是“只换说法”）")
        f5 = p98b.png(fig)
        v0 = V["M0"]["v"]["mean"] * 100
        inv = f"""
<h2>发现五：换个角度量——judge 的“倾向”被写法挪了多少</h2>
<figure><img src="{f5}" alt="不变性"></figure>
<p class="big">发现四数的是“翻没翻”，这里量的是同一个 judge 对同一道题“判满足的把握”被挪了多少（扣掉重跑本身的晃动）。
以同义改写为零点：主观化多挪得最多，去自包含次之，<b>负向化和同义改写分不出来</b>——和发现四是同一个结论。
同义改写自己也不是零（约 {v0:.1f}，单位同图），说明“只换说法”也会让 judge 轻轻挪一点。</p>"""
    rv = ""
    if F126.exists():
        X = json.loads(F126.read_text("utf-8"))["stats"]
        n6 = json.loads(F126.read_text("utf-8"))["n"]["r6"]["n_items"]      # 同一批重测项数（2026-10-21 第 4 波起不写死 232）
        ks = ["M1", "M2", "M3", "M4"]
        xs = [X[f"r5c_two|{k}"]["est"] * 100 for k in ks]
        lo = [X[f"r5c_two|{k}"]["ci"][0] * 100 for k in ks]
        hi = [X[f"r5c_two|{k}"]["ci"][1] * 100 for k in ks]
        fig, ax = plt.subplots(figsize=(8, 2.6))
        yk = np.arange(len(ks))[::-1]
        ax.barh(yk, xs, color=[RED, "#b07aa1", "#76b7b2", BLUE], height=.6,
                xerr=[np.array(xs) - lo, np.array(hi) - xs], error_kw=dict(lw=1, capsize=3, ecolor="#555"))
        for y_, x, u in zip(yk, xs, hi):
            ax.text(u + .2, y_, f"{x:.0f} 道", va="center")
        ax.axvline(0, color=GREY, lw=1)
        ax.set_yticks(yk); ax.set_yticklabels([ZH[k] for k in ks])
        ax.set_xlabel("同一批题上，比同义改写多翻的题数（每 100 道；两边各自的重跑晃动都扣掉）")
        f6 = p98b.png(fig)
        r9, r4 = X["ratio_item_p9"], X["ratio_item_p4"]
        rv = f"""
<h2>发现六（2026-10-19 评审复算）：把“比同义改写多翻多少”算得更严，结论不变；“人比 judge 抖三倍”在同一批题上仍成立</h2>
<figure><img src="{f6}" alt="同一批题、两边都扣晃动"></figure>
<p class="big">评审指出两处不严：一是发现四里“比同义改写多翻”两边扣的是同一份晃动，等于没扣；二是改写、同义改写和扣晃动用的不是同一批题。
这次只用三者都有的题、两边各扣各的晃动重算：复合化约多翻 {xs[0]:.0f} 道、主观化 {xs[1]:.0f} 道、去自包含 {xs[2]:.0f} 道，负向化仍和同义改写分不开。
<b>结论没变</b>（原先的算法：复合化 {e('pr_j1flip_vs0|M1'):.0f}、主观化 {e('pr_j1flip_vs0|M2'):.0f}、去自包含 {e('pr_j1flip_vs0|M3'):.0f} 道）；
去自包含这次的区间下沿约 {lo[2]:.1f} 道，{"贴近 0，只算勉强显著" if lo[2] < 1 else "仍明显大于 0"}。</p>
<p class="big">另一处是“人重标同一道题的翻转约是 judge 重跑的三倍”：原先两边用的不是同一批题。改到同一批 {n6} 道金标准题上，
9 个 judge 约 {r9['est']:.1f} 倍（大致 {r9['ci'][0]:.0f}–{r9['ci'][1]:.0f} 倍），4 个代表 judge 约 {r4['est']:.1f} 倍。人隔至少 5 天重标，judge 是同期重跑；
拿 judge 隔几周的两次判定比，倍数也还在 2 倍以上。<b>“人明显比 judge 抖”成立，“约三倍”宜写成约 {r9['est']:.1f}–{r4['est']:.1f} 倍</b>。</p>"""
    P = pd.DataFrame(d["profiles"])
    now = time.strftime("%Y-%m-%d %H:%M")
    hi_j, lo_j = sh[int(np.argmax(lean))], sh[int(np.argmin(lean))]
    js = np.argsort(jit)
    body = f"""
<h1>F2.2（人话版）judge 自己有多不稳定</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数据：9 个 judge 在 {N['W']:,} 道题上的判定（<b>不用任何人类标注</b>）；
其中 {N['R']:,} 道每个 judge 重跑约 5 次；{N['P']:,} 对"同一道题、只改判据写法"。细节见 <a href="{TECH}">技术版</a>；对称篇 <a href="{F21_PLAIN}">F2.1 人自己有多不稳定</a></p>

<div class="box big"><b>一句话：</b>两个 judge 看法不同的题只有两个人之间的一半左右，而且其中约一半是 judge 自己重跑也会变的"手抖"。
judge 之间稳定的松紧差别和人一样很小。改写判据时，judge 对复合化、主观化、去自包含都会明显多翻，
对负向化几乎不动；连"意思完全不变"的同义改写也会让它们多翻一点。</div>

<h2>发现一：judge 比人稳，但"手抖"在分歧里占一半</h2>
<figure><img src="{f1}" alt="同一个 vs 两个"></figure>
<p class="big">同一批题上，同一个 judge 重跑两次，每 100 道约 {e('rp_within|all'):.1f} 道不一样；两个不同的 judge 约 {e('rp_between|all'):.0f} 道。
人分别是约 {h('bt_within'):.0f} 道和 {h('bt_between'):.0f} 道。所以 judge 整体比人稳得多；
但 judge 之间的分歧里只有约一半是"手抖"，另一半是<b>不同模型对同一道题有各自稳定的看法</b>——人这边"手抖"占约{m98.cheng(H['bt_share']['est'])}。</p>

<h2>发现二：9 个 judge 各有脾气，但都很小</h2>
<figure><img src="{f2}" alt="9 个 judge"></figure>
<p class="big">最松的 {hi_j} 比平均多判约 {lean.max():.0f} 道"满足"，最严的 {lo_j} 少约 {-lean.min():.0f} 道；这种松紧在原判据和改写上几乎一模一样（相关 {d['lean_r']:.2f}），
是每个模型稳定的"性格"，但只占 judge 之间分歧的约 {e('rshare|all'):.0f}%。
重跑抖动差别更大：{sh[js[0]]} 最稳（每 100 次约 {jit[js[0]]:.0f} 次变），{sh[js[-1]]} 最抖（约 {jit[js[-1]]:.0f} 次）——
看"改写后翻了多少"时必须先扣掉各自的抖动，否则会把最抖的模型误判成"对写法最敏感"。</p>

<h2>发现三：判据写坏，judge 之间也更分歧</h2>
<figure><img src="{f3}" alt="票型"></figure>
<p class="big">原判据上每 100 道有约 {e('sp90|gold'):.0f} 道 9 个 judge 全票一致，复合化降到 {e('sp90|M1'):.0f}，粗粒化降到 {e('sp90|M5'):.0f}。
两个 judge 看法不同的比例，复合化、去自包含、粗粒化都上升，主观化、负向化不变——<b>和人那边完全同一个模式</b>（F2.1）。
涨出来的是"各 judge 在具体题上的看法分开了"，不是某个 judge 整体变严。</p>

<h2>发现四：只改写法，judge 会多翻多少</h2>
<figure><img src="{f4}" alt="多翻"></figure>
<p class="big">同一个回答、同一条要求，只换判据写法，单个 judge 比"自己重跑"多翻的题数（每 100 道）：</p>
<ul class="big">
<li><b>复合化、主观化、去自包含</b>：都多翻约 {min(e(f'pr_dflip|{v}') for v in ('M1', 'M2', 'M3')):.1f}–{max(e(f'pr_dflip|{v}') for v in ('M1', 'M2', 'M3')):.1f} 道，量级一样。主观化让 judge 更宽松（判满足的比例升约 {e('pr_dp|M2'):.0f} 道），
复合化让它更严（降约 {-e('pr_dp|M1'):.0f} 道），去自包含整体不挪但每道题各翻各的。<b>这三种改写都不是"只换说法"</b>，人那边也一样会改判。</li>
<li><b>负向化</b>：多翻约 {e('pr_dflip|M4'):.1f} 道，和重跑分不出来——judge 把"没有缺少"读成了"包含"。</li>
<li><b>同义改写</b>（意思经过认证完全不变）：多翻约 {e('pr_dflip|M0'):.1f} 道，很小但确实存在。单看一个 judge 看不出来，9 个合起来才看得出：效应小、但每家都有一点。</li>
</ul>
<p class="big">9 个 judge 逐个看，模式都一样，没有哪个模型对写法"免疫"。这一节的做法和我们复现的 Weng et al.（2026）相同，
只是不用人类标注就能测。</p>

{inv}
{rv}
<h2>还没搞清楚的</h2>
<ul class="big">
<li>发现四扣掉的"重跑抖动"来自另一批题，和改写配对的题不是同一批（发现六已在同一批题上重算，结论不变）。</li>
<li>judge 之间"彼此一致"不等于"对"：F1.1.2 显示 judge 会一起往同一边偏，judge 越一致，这种一起偏越看不出来。</li>
</ul>

<h2>对论文意味着什么</h2>
<p class="big">把 F2.1 和 F2.2 放在一起：<b>人很手抖、个人差别小；judge 手抖少，但不同模型对具体题有各自的稳定看法</b>，两边稳定的松紧差别都只占分歧的 1%–2%。
判据写坏时，人和 judge 的分歧<b>按同一个模式</b>一起变大。改写的效应可以完全在 judge 这边测出来，按"同义改写 ≈ 一点点、负向化 ≈ 不动、
复合化/主观化/去自包含 ≈ 明显"排序——主观化和去自包含不该和同义改写、负向化归为一类。要不要写进论文、怎么算验证通过，等你看完再定。</p>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F2.2 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{SRC.relative_to(ROOT)}</code>（由 102_judge_instability.py 生成）、人类对照 <code>{F21.relative_to(ROOT)}</code>；'
           f"本页由 <code>experiments/analysis/102b_judge_instability_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{p98b.GAPFILL_PLAIN['stab']}{p98b.WAVE3_PLAIN}{p98b.wave4_plain()}本页 judge 的数字不变，只有人的对照数字跟着更新。"
           + (f"更新记录：2026-10-16 新增“发现五”（数字来自 <code>{F93.relative_to(ROOT)}</code>，与技术版第 8 节同源），其余各节不变。" if inv else "")
           + (f"2026-10-19 新增“发现六”（develop agent（评审复算 R1–R7），数字来自 <code>{F126.relative_to(ROOT)}</code>，与技术版第 9 节同源）。" if rv else "")
           + "</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
