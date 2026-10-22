#!/usr/bin/env python3
"""F3.1 人话版报告：只看 judge，能不能找出有问题的判据（少术语、一节一图）。

撰写者：develop agent（线 A）　时间：2026-10-12 12:40

只读 `103_rubric_audit.py --stage compute` 的产出 json，不重算任何统计量；A3 调用量用 103 的 `a3_plan`（只做乘法，同源）。
技术细节见同名"技术版"。图注不用 U+2212 与上标字符（Hiragino 缺字）。
用法：.venv/bin/python experiments/analysis/103b_rubric_audit_plain.py

修订（develop agent（F3.1/F3.2 评审修正），2026-10-14 17:55）：按 F3.1 评审改写——一句话结论改为"没发现……，与理论判断相容"并写明检验力；
删去 tot 的 90 / 88 分与"一起偏的程度五档平"；删去"一起偏集中在人一致、judge 一致站另一边"，换成 judge 完全一致却与人相反的案例；
已知组改为"整体排序检验没通过，只在复合化、粗粒化上同向"。仍只读技术版 json。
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


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p98b = _load("p98b", "experiments/analysis/98b_three_layer_plain.py")
m103 = _load("m103", "experiments/analysis/103_rubric_audit.py")

SRC = m103.OUT
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.1-零人工判据体检-人话版.html"
TECH = "2026-10-12-F3.1-零人工判据体检-技术版.html"
AUTHOR = "develop agent（线 A）；评审修正：develop agent（F3.1/F3.2 评审修正）"
ZH = p98b.ZH
BLUE, GREEN, RED, GREY = p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY
ORANGE, PURPLE = "#f28e2b", "#b07aa1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(SRC.read_text("utf-8"))
    S, N = d["stats"], d["n"]
    e = lambda k: S[k]["est"]
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})

    # ---------------- 图 1：judge 拿不准 ↔ 人也拿不准（只留干净的两项：人与人分歧、多数票不一致）
    sigs = [("s0", "judge 自己重跑会变", GREY), ("s1", "judge 之间意见不一", BLUE), ("s2a", "换个同义说法就改判", ORANGE)]
    trs = [("hdis", "人和人也意见不一"), ("mism", "judge 多数票和人多数票相反")]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(trs))
    for c, (s_, lab, col) in enumerate(sigs):
        v = [e(f"auc|{s_}|{t}") * 100 for t, _ in trs]
        ax.bar(x + (c - 1) * .26, v, .24, color=col, label=lab)
        for xx, vv in zip(x + (c - 1) * .26, v):
            ax.text(xx, vv + 1, f"{vv:.0f}", ha="center", fontsize=10)
    ax.axhline(50, color="#555", lw=1, ls="--")
    ax.text(len(trs) - .5, 51, "瞎猜 = 50", ha="right", fontsize=9, color="#555")
    ax.set_xticks(x); ax.set_xticklabels([t[1] for t in trs])
    ax.set_ylim(40, 100); ax.set_ylabel("命中分（满分 100）")
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
    f1 = p98b.png(fig)

    # ---------------- 图 2：同义改写在"抖动 + 分歧"之外多带来的信息：实际 vs "judge 完全看不见一起偏"时也会有的
    N0 = d["null"]["null0"]
    ks = [("x|pr2|s2a|bias_cf", "换说法就改判"), ("x|pr2|s2b|bias_cf", "大家一起挪了多少")]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for y_, (k, lab) in enumerate(ks[::-1]):
        nl, nh = N0[k]["q"]
        ax.plot([nl * 100, nh * 100], [y_, y_], color=GREY, lw=8, solid_capstyle="butt", alpha=.6)
        r = S[k]
        ax.plot(r["est"] * 100, y_, "o", color=RED, ms=8)
        ax.plot([r["ci"][0] * 100, r["ci"][1] * 100], [y_, y_], color=RED, lw=1.5)
    ax.axvline(0, color="#555", lw=.8)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels([k[1] for k in ks[::-1]])
    ax.set_xlabel("扣掉抖动和分歧后，和\"一起偏\"的相关（×100；红 = 实际，灰 = 假如完全没有一起偏时也会看到的范围）")
    f2 = p98b.png(fig)

    # ---------------- 图 3：只改写法后，judge 之间更分歧了吗（与人对照）
    MK = ["M1", "M2", "M3", "M4", "M5"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(MK))
    j = [e(f"d_s1s|{k}") * 100 for k in MK]
    h = [e(f"d_hdis|{k}") * 100 for k in MK]
    ax.bar(x - .2, j, .38, color=BLUE, label="judge 之间多分歧（每 100 道）")
    ax.bar(x + .2, h, .38, color=GREEN, label="人和人多分歧（每 100 对）")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xticks(x); ax.set_xticklabels([ZH[k] for k in MK])
    ax.set_ylabel("比原判据多（每 100）")
    ax.legend(frameon=False, fontsize=10)
    f3 = p98b.png(fig)

    now = time.strftime("%Y-%m-%d %H:%M")
    au = lambda s_, t: f"{e(f'auc|{s_}|{t}') * 100:.0f}"
    cs = d["cases"]["bias_cf"]
    pw = d["power"]["x|pr2|s2a|bias_cf"]
    cases = d["cases"]["cases"]
    hm = lambda c: (int(c["human"].split("/")[0]), int(c["human"].split("/")[1]))
    opp = lambda c: (hm(c)[0] / hm(c)[1] > .5) != (c["rep_p"] > .5)
    n_opp = sum(opp(c) for c in cases)
    case_li = "".join(f"<li>人：{hm(c)[1]} 个标注员里 {hm(c)[0]} 个判\"满足\"；9 个 judge 重复判了约 5 遍，"
                      f"{'全部判满足' if c['rep_p'] == 1 else '全部判不满足' if c['rep_p'] == 0 else '结果不一'}"
                      f"{'——和多数人方向相反' if opp(c) else '——方向和多数人一样，但人自己有分歧，judge 却一边倒'}。</li>" for c in cases)
    body = f"""
<h1>F3.1（人话版）只看 judge，能不能找出有问题的判据</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数据：{N['C']} 条判据（{N['C_task']} 个任务），既有 9 个 judge 在原判据和"同义改写"上各重跑约 5 次，
又有 5 名标注员的标注。细节、置信区间与公式见 <a href="{TECH}">技术版</a>（数字同源）。本页 2026-10-14 按评审意见重写。</p>

<div class="box big"><b>一句话：</b>只看 judge 自己，能找出"judge 拿不准、人也拿不准"的判据；但"换个同义说法看 judge 改不改判"
<b>没有发现</b>比"重跑看抖不抖"更多的、关于"所有 judge 一起偏离人"的信息——这和"一起偏只靠 judge 看不出来"的理论判断相容。
不过这次的数据量偏小，信号很弱时我们也看不出来，所以这只是"没发现"，不是"证明没有"。</div>

<h2>发现一："judge 拿不准"的判据，人也拿不准</h2>
<figure><img src="{f1}" alt="命中分"></figure>
<p class="big">我们让每个信号去挑"人和人也意见不一"的判据，满分 100、瞎猜 50："重跑会变"拿 {au('s0', 'hdis')} 分、"judge 之间意见不一"拿 {au('s1', 'hdis')} 分；
挑"judge 多数票和人多数票相反"的，分别拿 {au('s0', 'mism')}、{au('s1', 'mism')} 分。<b>不用任何人工，就能把含糊的判据大致挑出来。</b></p>
<p class="big">之前这里还写了"单个 judge 和人差得远"的命中分（约 90 分），已删掉：那个指标本身就包含 judge 自己的抖动和分歧，分数高是算法自带的，不算证据。</p>

<h2>发现二："换个同义说法就改判"没有带来看得出的新信息</h2>
<figure><img src="{f2}" alt="增量与零假设"></figure>
<p class="big">原来的设想是：如果写法会把所有 judge 一起带偏，换一个意思相同的说法，它们应该会一起挪回来，于是"换说法就改判"能暴露"一起偏"。
把"重跑会变"和"judge 之间分歧"的信息扣掉之后，它和"一起偏"的相关只有约 {S['x|pr2|s2a|bias_cf']['est'] * 100:.0f}–{S['x|pr2|s2b|bias_cf']['est'] * 100:.0f}（×100），
落在"假如 judge 对一起偏完全没有信息"时也会看到的范围里（灰条）。</p>
<p class="big">注意两点：一是之前的版本说"一起偏在五档里几乎是平的、零人工信号完全看不见"，这个说法<b>撤回</b>——当时"一起偏"的算法里混进了一项和"重跑会变"同源的修正，
会把相关压向负数；修正后 judge 拿不准的判据确实也更容易一起偏离人，但这能用"每个 judge 自己的小偏差没完全抵消"来解释，不能算看见了"一起偏"。
二是检验力有限："换说法就改判"本身不稳（两半 judge 的一致度只有约 {e('rel|s2a') * 100:.0f} 分），按现在的规模，相关要到约 {pw['mde_latent'] * 100:.0f}（×100）才大概率看得出来。</p>

<h2>发现三：有一类判据，judge 全体一致地、稳定地和人相反</h2>
<p class="big">"一起偏离人"比较大的判据有 {cs['n_big']} 条，其中 {cs['q_mid']} 条人和人自己也有分歧；但另有 <b>{cs['n_zero']} 条</b>，9 个 judge 每一遍都给出同一个答案、
没有任何抖动和分歧，却明显偏离人的判断（其中 {n_opp} 条连多数方向都相反）：</p>
<ul class="big">{case_li}</ul>
<p class="big">对这类判据，任何"只看 judge 自己"的检查都会给它打"最放心"——这是"人类对照省不掉"最直接的证据，而且不依赖样本大小。
（之前说"一起偏主要集中在人很一致、judge 也很一致却站到另一边的题上"，数据不支持：大部分一起偏的判据人自己也有分歧。）</p>

<h2>发现四：判据写坏时，judge 之间的分歧只在两种写法上和人同向</h2>
<figure><img src="{f3}" alt="已知组"></figure>
<p class="big">事先设定的检查是"人那边升高的三种写法，judge 分歧也应该比另外两种升得多"——<b>这个整体排序检查没有通过</b>。
逐种看，只有复合化、粗粒化两种写法上，judge 之间和人与人之间都明显更分歧；其余几种分不清。这一节只作参考。</p>

<h2>对我们意味着什么</h2>
<ul class="big">
<li><b>能说的</b>：只靠 judge 重跑和 judge 之间是否一致，就能低成本地筛出含糊判据（人也会争的那种）。这一步不需要同义改写。</li>
<li><b>能说的</b>：存在 judge 全体稳定一致却和人相反的判据，只看 judge 永远发现不了——所以人类对照不可省。</li>
<li><b>要小心说的</b>："同义改写敏感度在现有设计下没有带来关于一起偏的新信息"，要带上"样本有限、弱相关看不出"。不能说"judge 完全看不见一起偏"。</li>
<li>线 A 后续（A2–A4）已于 10-12 停止，本次修正不改变这个决定。</li>
</ul>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F3.1 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{SRC.relative_to(ROOT)}</code>（由 103_rubric_audit.py 生成）；'
           f"本页由 <code>experiments/analysis/103b_rubric_audit_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{p98b.GAPFILL_PLAIN['stab']}</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
