#!/usr/bin/env python3
"""F2.3 人话版：同义改写（M0）的人类对照，讲给人听（少术语、一节一个发现一张图）。

撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 19:05
修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:15（发现四补充：选题不对称，只读 123 json）

只读 `118_m0_human.py --stage compute` 的产出 json，不重算任何统计量；样式复用 98b 的 load_css / png / FONT。
图里不用 U+2212 与上标（Hiragino 缺字形），负号一律写 "-"。

用法：.venv/bin/python experiments/analysis/118b_m0_human_plain.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

spec = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
m98b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m98b)
plt, font_manager = m98b.plt, m98b.font_manager

SRC = REPO / "results/analysis/118_m0_human.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-14-F2.3-同义改写的人类对照-人话版.html"
TECH = "2026-10-14-F2.3-同义改写的人类对照-技术版.html"
AUTHOR = "develop agent（G9/G10 入库与 M0 分析）"
BLUE, GREEN, RED, ORANGE, GREY = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9aa4ae"


def bars(ax, rows, unit="pp", k=100, fmt="{:+.1f}"):
    """横向点 + 区间；rows = [(标签, {est, ci}, 颜色)]。"""
    ys = list(range(len(rows)))[::-1]
    for y, (lab, r, c) in zip(ys, rows):
        e, lo, hi = r["est"] * k, r["ci"][0] * k, r["ci"][1] * k
        ax.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="round")
        ax.plot(e, y, "o", color=c, ms=8)
        ax.text(hi + .15, y, fmt.format(e).replace("−", "-"), va="center", color=c, fontsize=11)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.axvline(0, color=GREY, lw=.8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(SRC.read_text("utf-8"))
    S, n = d["stats"], d["n"]
    font_manager.fontManager.addfont(m98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=m98b.FONT).get_name(),
                         "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    e = lambda k, s=100: S[k]["est"] * s  # noqa: E731

    # 图 1：人在 M0 上改判比“换一组人”多不多
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bars(ax, [("同义改写（意思不变）", S["h_pexcess|main"], "#222"),
              ("判据不动、只换一组人", S["x_n13_excess|x3"], GREY),
              ("复合化（多一个检查点）", S["pp_pexcess|M1"], RED),
              ("负向化", S["pp_pexcess|M4"], BLUE)])
    ax.set_xlabel("比“换一个人”多出的改判（每 100 次判定）")
    f1 = m98b.png(fig)

    # 图 2：judge 多翻 vs 人多翻
    fig, ax = plt.subplots(figsize=(9, 2.9))
    bars(ax, [("9 个 judge 平均", S["p_excess|main"], BLUE), ("人（同一批题）", S["h_pexcess|main"], "#222"),
              ("judge 减 人", S["x_excess|panel|main"], ORANGE)])
    ax.set_xlabel("同义改写后比“原样重跑 / 换一个人”多出的改判（每 100 次判定）")
    f2 = m98b.png(fig)

    # 图 3：三组人当参照
    fig, ax = plt.subplots(figsize=(9, 2.9))
    bars(ax, [("第一组人（正式批 G1-G8）", S["x_eta1|x3"], BLUE), ("第三组人（G9/G10）", S["x_eta3|x3"], GREEN),
              ("第二组人（稳定性臂）", S["x_eta2|x3"], RED)], fmt="{:.1f}")
    ax.set_xlabel("judge 一起看偏的程度（同一批 232 道题，x100）")
    f3 = m98b.png(fig)

    pp = lambda k: f"{e(k):+.1f}".replace("−", "-")  # noqa: E731
    now = time.strftime("%Y-%m-%d %H:%M")
    _sp = importlib.util.spec_from_file_location("m123", ROOT / "experiments/analysis/123_review_select_pools.py")
    m123 = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(m123)                       # 评审复算 R3（只读其 json，不重算）
    R123 = m123.load_json()
    r3_plain = m123.plain_section(R123) if R123 else ""
    body = f"""<h1>F2.3 意思不变的改写，人会不会改判？（人话版）</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数字全部来自 <code>{SRC.relative_to(ROOT)}</code>（与 <a href="{TECH}">技术版</a> 同源）。</p>
<div class="box big"><b>一句话：</b>意思不变的改写，人基本不改判（和换一组人差不多）；judge 会多翻约 1 个百分点，但人这边的测量精度不足以判断这 1 个点是不是 judge 独有的。
另外，换三组人当参照，judge“一起看偏”的大小不一样，而且是在同一批题上比出来的，所以不是挑题造成的。</div>

<h2>发现一：同义改写，人几乎不改判</h2>
<p class="big">同一道题，一组 5 人看原判据、另一组 5 人看同义改写。满足的比例只变了 {pp('h_shift|main')} 个百分点（不显著）。
比“换一个人”多出的改判 {pp('h_pexcess|main')}，而判据一字不动、只是换一组人也有 {pp('x_n13_excess|x3')}——两者一样大。对照：复合化多出 {pp('pp_pexcess|M1')}。</p>
<figure><img src="{f1}" alt=""></figure>
<p><b>这对我们意味着：</b>同义改写确实是“意思没变”的对照组，人这一侧站得住。顺带发现 G9 这组人整体比 G10 宽松约 {e('h_pool|main') * 2:.0f} 个百分点；设计上两组轮换标，平均值里抵消了。</p>

<h2>发现二：judge 多翻的 1 个点，人这边分辨不出来</h2>
<p class="big">9 个 judge 在同义改写上比原样重跑多翻 {pp('p_excess|main')} 个百分点，这是真的（区间不含 0）。
但同一批题上人也多翻 {pp('h_pexcess|main')}，judge 减人是 {pp('x_excess|panel|main')}，区间含 0。人这边每题只有 5 个人，误差有正负 3 个点，比 judge 的 1 个点还大。</p>
<figure><img src="{f2}" alt=""></figure>
<p><b>这对我们意味着：</b>论文里只能写“judge 对同义改写有约 1 个点的多余改判，未超出人类对照”，不能写“judge 独有的过度反应”。</p>

<h2>发现三：同义改写上算不出“跟随系数”</h2>
<p class="big">人和 judge 在同义改写上都几乎不动，没有可跟的东西，跟随系数 β 算不出来（按规则判“不可识别”，不报数）。
能报的是：judge 在复合化上整体移动 {pp('o_dj_diff|M1')}、主观化 {pp('o_dj_diff|M2')} 个百分点，都在同义改写之上。</p>

<h2>发现四：换三组人当参照，judge“一起看偏”的大小不同，不是挑题造成的</h2>
<p class="big">在同一批 {n['pools']['n_X3']} 道题上：以第一组人为参照 {e('x_eta1|x3'):.1f}，以第三组 {e('x_eta3|x3'):.1f}，以第二组 {e('x_eta2|x3'):.1f}（×100）。
第二组比第一组高 {e('x_d21|x3'):.1f}（区间不含 0），第三组比第一组高 {e('x_d31|x3'):.1f}（区间下限刚好在 0），第三组与第二组差不多。
题目一样、差异还在，所以“稳定性臂挑的题本来就难”解释不了；更像是不同人群的判读风格不同。</p>
<figure><img src="{f3}" alt=""></figure>
<p><b>这对我们意味着：</b>“judge 一起看偏多少”要说清楚是相对哪群人；用正式批的人当参照给出的是三者里最小的数。至于哪群人更接近“所有标注员”，这三组数据定不了。</p>

{r3_plain}
<h2>还没搞清楚的</h2><ul class="read">
<li>人这一侧要分辨 1 个点的差别，需要每题更多人或更多题。</li>
<li>第二组人为什么与 judge 的相关性偏低：它的设计（同一人连着标原判据和改写、按共识强度选题、每题 2 到 5 人）与另两组都不同，目前分不开。</li></ul>"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F2.3 同义改写人类对照</title><style>{m98b.load_css()}</style></head><body><main>{body}'
           f'<p class="meta">{m98b.GAPFILL_PLAIN["stab"]}{m98b.WAVE3_PLAIN}{m98b.wave4_plain()}本页“复合化/主观化与同义改写对比”和“第二组人”两处随之更新。</p></main></body></html>')
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}")


if __name__ == "__main__":
    main()
