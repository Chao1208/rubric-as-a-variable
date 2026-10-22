#!/usr/bin/env python3
"""F3.4 人话版报告：四层分解哪些量“算得准”、哪些量“没有人就算不出来”、β 为什么报不出数。

撰写者：develop agent（线 D）　时间：2026-10-12 15:50
修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:40（补充一节：偏离设定下的覆盖率，只读 127 json）
修订：develop agent（F3.4 评审修正）　时间：2026-10-14 21:30（发现一覆盖率改报合并值；发现二主反例改“参照变平”；
      发现三撤回“正常波动 / 第二组更严 / 偷看大模型”，加第三组人；发现四 Frisch 改全部单元、撤回“照抄自己”、加 Fieller ∩ 符号）

只读 `104_identifiability_sim.py --stage compute` 的产出 json，不重算任何统计量；技术细节见同名“技术版”。
样式复用 98b 的 load_css / png / FONT；图中不用 U+2212 与上标字符（mathtext 写法）。
用法：.venv/bin/python experiments/analysis/104b_identifiability_plain.py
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
from lib import identifiability as I, io as libio  # noqa: E402

spec = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
p98b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p98b)

SRC = REPO / "results/analysis/104_identifiability.json"
F94 = libio.latest_fidelity_json(REPO / "results/analysis")   # 2026-10-16 起不写死 _w12
F118 = REPO / "results/analysis/118_m0_human.json"
F23P = "2026-10-14-F2.3-同义改写的人类对照-人话版.html"
REVTAG = "develop agent（F3.4 评审修正）"
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.4-四层分解可识别性-人话版.html"
TECH = "2026-10-12-F3.4-四层分解可识别性-技术版.html"
AUTHOR = "develop agent（线 D）"
BLUE, GREEN, RED, GREY = p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY
ORANGE, DARK = "#f28e2b", "#333333"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    R = json.loads(Path(a.src).read_text("utf-8"))
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    G, T = R["sim"]["grid"], R["sim"]["truth"]
    g0 = G["n240"]
    S1, C, r94 = R["real100"]["stats"], R["cex"], R["real94"]
    M1, M2 = r94["M1"]["stats"], r94["M2"]["stats"]
    XN = R["xnull"]["基线：第一组人无自身偏离"]
    f94 = json.loads(F94.read_text("utf-8"))["by_mut"]
    j118 = json.loads(F118.read_text("utf-8")) if F118.exists() else {"stats": {}, "n": {}}
    X3 = j118["stats"]
    n3 = j118.get("n", {}).get("pools", {}).get("n_X3", "—")

    # ---------------- 图 1：真值 vs 估出来的（基线），条 = 真值，点 = 200 份数据的平均
    keys = [("Jev1", "手抖"), ("etaJ", "共享偏"), ("Jxi", "独有偏"), ("tot", "总误差")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (k, lab) in enumerate(keys):
        t, b = 100 * g0[k]["truth"], 100 * g0[k]["bias"]
        ax.barh(i, t, color=GREY, height=.55)
        ax.plot(t + b, i, "D", color=RED, ms=8)
        ax.text(t + .15, i, f"偏 {abs(100 * b / t):.0f}%，区间罩住真值 {g0[k]['cover']:.0%}", va="center", fontsize=10)
    ax.set_yticks(range(len(keys)), [l for _, l in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 100 * g0["tot"]["truth"] * 1.75)
    ax.set_xlabel("judge 与人的差距（均方差 ×100）：灰条 = 真值，红点 = 估出来的（200 份模拟数据的平均）")
    f1 = p98b.png(fig)

    # ---------------- 图 2：同一份 judge 数据，换人类参照
    w = np.array(C["w"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.plot(w, 100 * np.array(C["true_eta"]), "-", color=RED, lw=2.5, label="真实的共享偏")
    ax.plot(w, 100 * np.array(C["K"]), "-", color=BLUE, lw=2, label="只看 judge 能算出的“大家一致的程度”")
    ax.plot(w, 100 * np.array(C["true_xi"]), "--", color=ORANGE, lw=2, label="独有偏")
    ax.axhline(0, color=GREY, lw=.8)
    wi0 = C["w"].index(0.0)
    ax.plot([-1, 0], [100 * C["true_eta"][0], 100 * C["true_eta"][wi0]], "D", color=DARK, ms=8, label="主要的例子：左端 vs 中间")
    if C.get("w_star") is not None:
        ax.axvspan(C["w_star"] - .05, 1.05, color="#eeeeee", zorder=0)
        ax.text(1.0, 100 * max(C["true_eta"]) * .6, "灰色：共享偏变负，\n已不是正常的模型", ha="right", fontsize=9, color="#777")
    ax.set_xticks([-1, 0, 1], ["人类参照更“平”", "原来的人", "人类参照更像 judge"])
    ax.set_ylabel("×100")
    ax.legend(frameon=False, fontsize=10)
    f2 = p98b.png(fig)

    # ---------------- 图 3：K 拆三块（实测）
    fig, ax = plt.subplots(figsize=(8, 2.6))
    labs = [("gold", "原判据"), ("M1", "复合化"), ("M5", "粗粒化")]
    for i, (v, lab) in enumerate(labs):
        vq, cpq, eta = (100 * S1[f"{k}|{v}"]["est"] for k in ("var_q", "cov_pq", "eta"))
        left = 0
        for x, col, nm in ((vq, GREY, "一起跟对了人"), (2 * (cpq - vq), "#76b7b2", "交叉项"), (eta, RED, "一起偏了")):
            ax.barh(i, x, left=left, color=col, label=nm if i == 0 else None)
            left += x
        ax.text(left + .1, i, f"一起偏了 {eta / (100 * S1[f'K|{v}']['est']):.0%}", va="center", fontsize=10)
    ax.set_yticks(range(3), [l for _, l in labs])
    ax.invert_yaxis()
    ax.set_xlim(0, 100 * max(S1[f"K|{v}"]["est"] for v, _ in labs) * 1.3)
    ax.set_xlabel("judge 之间“意见一致”的总量（×100），拆成三块（拆分要用到人）")
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    f3 = p98b.png(fig)

    # ---------------- 图 4：β 只能给范围
    fig, ax = plt.subplots(figsize=(8, 2.4))
    for i, (mk, lab) in enumerate((("M1", "复合化"), ("M2", "主观化"))):
        lo, hi = f94[mk]["frisch_lo_all"], f94[mk]["frisch_hi_all"]           # 全部单元（94 json）
        ax.plot([lo, hi], [i, i], "-", color=BLUE, lw=10, solid_capstyle="butt")
        ax.text(hi + .08, i, f"{lo:.1f} 到 {hi:.1f}", va="center", fontsize=11)
    ax.axvline(0, color=GREY, lw=1); ax.axvline(1, color=GREY, lw=1, ls="--")
    ax.text(0.03, 1.55, "0：judge 不跟人动", ha="left", fontsize=9.5, color="#555")
    ax.text(1.03, 1.55, "1：跟人动得一样多", ha="left", fontsize=9.5, color="#555")
    ax.set_yticks([0, 1], ["复合化", "主观化"]); ax.set_ylim(-.6, 1.9); ax.set_xlim(-.3, 3.6)
    ax.set_xlabel("人改主意时，judge 跟着动多少（跟随系数）：能确定的范围")
    f4 = p98b.png(fig)

    # ---------------- 图 5：逐个 judge 的共享占比，两种算法
    rep = R["real100"]["rep"]
    fig, ax = plt.subplots(figsize=(8, 3.0))
    for r, md in enumerate(rep):
        a_, b_ = 100 * S1[f"shpanel|{r}"]["est"], 100 * S1[f"shown|{r}"]["est"]
        ax.annotate("", xy=(b_, r), xytext=(a_, r), arrowprops=dict(arrowstyle="->", color=DARK, lw=1.3))
        ax.plot(a_, r, "s", color=RED, ms=9, label="原来的算法" if r == 0 else None)
        ax.plot(b_, r, "o", color=BLUE, ms=9, label="按每个 judge 自己算" if r == 0 else None)
    ax.set_yticks(range(len(rep)), rep); ax.invert_yaxis()
    ax.set_xlabel("这个 judge 的误差里“大家一起偏”的比例（%，原判据）")
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
    f5 = p98b.png(fig)

    # ---------------- 文字（数字现读）
    pct = lambda k: abs(100 * g0[k]["bias"] / g0[k]["truth"])
    maxb = max(pct(k) for k in ("Jev1", "Jeps", "etaJ", "Jxi", "tot"))
    K5 = ("Jev1", "Jeps", "etaJ", "Jxi", "tot")
    pooled = [I.pooled_coverage([G[nm][k]["cover"] for nm in G], [G[nm][k]["n"] for nm in G])["cover"] for k in K5]
    fixc = [G[nm]["Jxi_fix"]["cover"] for nm in G]
    curc = [G[nm]["Jxi"]["cover"] for nm in G]
    kshare = S1["eta|gold"]["est"] / S1["K|gold"]["est"]
    nrho = I.null_percentile(S1["rho1"]["est"], XN["rho1"]["draws"]) if "draws" in XN["rho1"] else None
    wi0 = C["w"].index(0.0)
    e0, em1 = 100 * C["true_eta"][wi0], 100 * C["true_eta"][0]
    e3 = lambda k: 100 * X3[k]["est"] if k in X3 else float("nan")
    a1, a2 = f94["M1"], f94["M2"]
    fsg = a1["fieller_sign"]["unpooled"]["pieces"]
    m1_low = fsg[0][0] if fsg and fsg[0][0] is not None and fsg[0][1] is None else None
    idn = {mk: f94[mk]["identifiable"] for mk in ("M1", "M2")}             # 主口径可识别（94 json）
    zh = {"M1": "复合化", "M2": "主观化"}
    nwave = len(json.loads(F94.read_text("utf-8"))["meta"]["waves"])      # 已回收波次（2026-10-21 第 4 波起不写死“三波”）
    if idn["M1"] and idn["M2"]:
        def _say(mk):
            b_, fs_ = f94[mk]["by_mode"]["unpooled"]["beta"], f94[mk]["fieller"]["unpooled"]
            rel = ("整段大于 1，judge 跟得比人还多" if fs_["lo"] > 1 else "整段小于 1，judge 跟得比人少" if fs_["hi"] < 1
                   else "包含 1，judge 和人动得差不多多")
            return f"{zh[mk]}上 judge 跟着动约 {b_:.1f} 倍（把握较大的范围 {fs_['lo']:.1f} 到 {fs_['hi']:.1f} 倍，{rel}）"
        f4_head = "发现四：跟随系数两种改写上都能给出一个数"
        f4_why = (f"稳定性测试 {nwave} 波以后，每个单元都至少有 2 个人标过，两种改写上这个除数都已和 0 分得开：{_say('M1')}；{_say('M2')}。"
                  "这两个数经过“能不能算”的筛选，会略偏小，要和下图的范围一起看。")
    elif any(idn.values()):
        ok_, no_ = [m for m in idn if idn[m]][0], [m for m in idn if not idn[m]][0]
        b_ = f94[ok_]["by_mode"]["unpooled"]["beta"]; fs_ = f94[ok_]["fieller"]["unpooled"]
        f4_head = f"发现四：跟随系数在{zh[ok_]}上能给出一个数，{zh[no_]}上仍只能给范围"
        f4_why = (f"这个除数在{zh[no_]}上仍和 0 分不开，所以给不出一个数；{zh[ok_]}上稳定性测试第 3 波回来后，每个单元标过的人多了，"
                  f"除数已和 0 分得开：judge 跟着动约 {b_:.1f} 倍（把握较大的范围 {fs_['lo']:.1f} 到 {fs_['hi']:.1f} 倍，包含 1，"
                  f"也就是说 judge 和人动得差不多多；这个数经过“能不能算”的筛选，会略偏小，要和下图的范围一起看）。")
    else:
        f4_head, f4_why = "发现四：跟随系数只能给范围", "这个除数和 0 分不开，所以给不出一个数。"
    f4_paper = ("跟随系数在论文里" + ("两种改写都可报一个数（与范围同报）" if all(idn.values()) else
                ("只报范围" if not any(idn.values()) else f"{zh[[m for m in idn if idn[m]][0]]}报一个数并与范围同报、{zh[[m for m in idn if not idn[m]][0]]}只报范围"))
                + (f"（“judge 会跟，复合化上至少跟得和人一样多”）" if (m1_low and m1_low >= 1) or
                   (idn["M1"] and a1["fieller"]["unpooled"]["type"] == "bounded" and a1["fieller"]["unpooled"]["lo"] > 1) else "")
                + "，不报百分位区间。")
    now = time.strftime("%Y-%m-%d %H:%M")
    _m127 = importlib.util.spec_from_file_location("m127", REPO / "experiments/analysis/127_review_minor.py")
    m127 = importlib.util.module_from_spec(_m127)
    _m127.loader.exec_module(m127)                     # 评审复算 R7 RM-08（只读其 json）
    R127 = m127.load_json()
    rm08_plain = m127.plain_rm08(R127) if R127 else ""
    body = f"""
<h1>F3.4（人话版）四层分解：哪些数算得准，哪些数没有人就算不出来</h1>
<p class="meta">撰写者：{AUTHOR}　修订：{REVTAG}（2026-10-14，按评审意见自我纠错）　生成时间：{now}　数据：已知答案的模拟数据 + F1.1.2 / 94 的实测数据　细节与证明见 <a href="{TECH}">技术版</a></p>

<div class="box big"><b>一句话：</b>F1.1.2 里把 judge 误差拆成四块的算法，在模拟数据上都能把真值算回来（误差区间略窄一点）；
但其中最重要的“共享偏”（所有 judge 一起偏）<b>只看 judge 数据原理上算不出来</b>，必须有人来当参照，而且<b>换一群人当参照，这个数就会变</b>；
“judge 跟不跟得上人”的跟随系数，在现有数据上只能给一个范围。另外查出了几处之前的算法和解释需要改，这一版又纠正了上一版自己的几处说法。</div>

<h2>我们想验证什么</h2>
<p class="big">之前的报告把 judge 和人的差距拆成手抖、整体偏、共享偏、独有偏四块，每块都是一个公式算出来的。
这次要回答三个问题：这些公式算出来的数准不准？哪些数不靠人也能算？跟随系数为什么常常“报不出来”？
做法是造一批<b>答案事先知道</b>的模拟数据（规模和真实数据一样：9 个 judge、每题 5 个人、重跑 5 次、一千七百道题左右），看公式能不能把答案算回来。</p>

<h2>发现一：四块都算得准，误差区间略窄</h2>
<figure><img src="{f1}" alt="真值与估计"></figure>
<p class="big">每一块估出来的平均值都离真值不到 {maxb:.0f}%。“95% 区间罩住真值”的比例单看每种设定都正常，
但把 10 种设定合起来看只有 {min(pooled):.0%} 左右——<b>说是 95%，实际约 93%，区间系统性地略窄</b>。引用这些区间时要按“略窄”读。
人每题只有 2 票、judge 只重跑 2 次时也不偏，只是更晃。
之前算区间时把“手抖”当成固定数，独有偏的区间更窄，罩住真值的比例只有 {min(fixc):.0%}–{max(fixc):.0%}（改过以后 {min(curc):.0%}–{max(curc):.0%}）。
点估计本身不受影响。</p>

<h2>发现二：共享偏不靠人就算不出来</h2>
<figure><img src="{f2}" alt="反例"></figure>
<p class="big">这是一个“构造反例”：9 个 judge 的判定数据<b>一模一样</b>，只换掉“人是怎么想的”。
只看 judge 能算的东西（蓝线：judge 之间有多一致；橙线：每个 judge 自己的怪癖）完全不变，
但真正的共享偏（红线）会变：把人类参照换成“每道题都一样的平均水平”（最左端），共享偏是 {em1:.1f}，原来的人（中间）是 {e0:.1f}，差了 {em1 / e0:.0f} 倍多。
（上一版拿最右端当主要例子，但那一端共享偏变成负数，已经不是一个正常的模型，这一版只把它当补充。）
原因很简单：所有 judge 一起偏的那一块，在 judge 之间看起来就是“大家一致”，和“大家都对”长得一样。只有拿人来对照，才分得开。</p>
<figure><img src="{f3}" alt="一致的拆分"></figure>
<p class="big">实测数据也是这样：原判据上 judge 之间“意见一致”的总量里，大部分是一起跟对了人，<b>一起偏了的只占约 {kshare:.0%}</b>。
单看 judge 之间一致不一致，这两种完全不同的情况混在一起。<b>这对线 A（零人工体检）意味着</b>：它不可能直接测出共享偏，只能找共享偏的“代理信号”，并且必须用有人的数据验证代理是否靠谱。</p>

<h2>发现三：换一群人当参照，共享偏就变（这一版改正了上一版的说法）</h2>
<p class="big">F1.1.2 用稳定性测试的另一批标注员做了复核。用第二组人当参照时，共享偏更大（{100 * S1['eta2']['est']:.1f} 对 {100 * S1['eta1']['est']:.1f}）。
上一版说“那个为负的中间量属于正常波动”“因为第二组人整体更严”，<b>这两句都不对</b>：
那个负数在“两组人没有差别”的模拟里{f"只有约 {nrho['pct']:.0%} 的情况会这么低" if nrho else "很少这么低"}，是一个边缘信号，不是正常波动；
而两组人整体松紧不同，按我们的算法会被自动抵消，根本不会让共享偏变大。真正的差别是：<b>第二组人与 judge 的“同步程度”比第一组人低</b>。</p>
<p class="big">为了弄清是哪一组“不一样”，又拿第三组人（G9/G10，和前两组都不重叠）在同一批 {n3} 道题上核对：
以第一组（G1–G8）为参照共享偏 {e3('x_eta1|x3'):.1f}，第二组（稳定性臂）{e3('x_eta2|x3'):.1f}，第三组 {e3('x_eta3|x3'):.1f}。
同一批题上差别仍在，所以不是“选的题不一样”；第三组和第一组在与 judge 的同步程度上一样，不一样的是第二组。我们把它读作<b>不同人群的判读风格不同</b>。</p>
<p class="big">这对我们意味着：<b>“共享偏有多大”要注明是拿哪群人当参照</b>。以论文主用的 G1–G8 为参照时，这个数在三组里最小，可能偏低一些；
但上一版说的“这只是下界、真值只会更大”说过头了——哪一组更代表“标注员整体”，现有数据定不了。
结论的方向不变：换任何一组不同的人当参照，共享偏都不会变小，这块确实是 judge 的问题。</p>

<h2>{f4_head}</h2>
<figure><img src="{f4}" alt="beta 区间"></figure>
<p class="big">跟随系数要回答“人改主意时，judge 跟着动多少”。它要除以“人到底动了多少”，而稳定性测试里人动得很少、每个单元人又少。{f4_why}
不过不用除数也能确定一个范围（上图，用全部单元）：两种改写上 judge 都<b>确实跟着人的方向动</b>，复合化在 {a1['frisch_lo_all']:.1f} 到 {a1['frisch_hi_all']:.1f} 之间、主观化 {a2['frisch_lo_all']:.1f} 到 {a2['frisch_hi_all']:.1f}。
{f"另一种算法（只用至少 2 人标过的单元）给出更多信息：复合化上 judge 至少跟到 {m1_low:.1f} 倍左右，也就是<b>至少跟得和人一样多</b>（这个结论的把握比 95% 略低）。" if m1_low else ""}
94 之前那个“负的除数”（只有前两波时）：把“只有 1 个人标过”和“好几个人标过”的单元混在一起估噪声，结果多扣了；{"第 4 波以后每个单元都有 2 人以上，两种算法用的是同一批单元" if a1["pool_gap"]["n_one"] == 0 and a2["pool_gap"]["n_one"] == 0 else "第 3 波以后几乎每个单元都有 2 人以上，两种算法已基本一致"}。
上一版说“只有 1 个人的单元，这个人前后几乎照抄自己”，<b>这一版撤回</b>：查下来这些人前后一致的程度和他们平时重测的一致程度一样，没有照抄的迹象；
这些单元上人本来就几乎没动，原因还不清楚。</p>

<h2>发现五：逐个 judge 的“一起偏占比”要换算法</h2>
<figure><img src="{f5}" alt="逐 judge"></figure>
<p class="big">F1.1.2 给四个代表 judge 各算了“误差里一起偏占多少”，用的是整个面板的共享偏，相当于假设每个 judge 被带偏的程度一样。
按每个 judge 自己算（箭头终点），四家都在三到五成（这个范围只考虑了题目的随机性，judge 是固定这 9 个），但<b>排序变了</b>：之前“误差越小的 judge 一起偏的比例越高”这一条，不能再作为结论。</p>

{rm08_plain}
<h2>对论文意味着什么</h2>
<ul class="big">
<li>四层分解的数字本身可以用，模拟证明算法没问题；区间要把手抖的误差也算进去，并按“略窄”读。</li>
<li>“共享偏只能靠改判据去掉”这条主张更硬了：它不但换 judge、合议去不掉，连<b>看都看不出来</b>，除非有人。这也是线 A 存在的理由。</li>
<li>共享偏的大小要写明参照人群（论文用 G1–G8），不写“下界”。</li>
<li>{f4_paper}</li>
<li>相关的 F1.1.2 两版报告已按本报告同步改写（见 <a href="{F23P}">F2.3 人话版</a> 的第三组人结果）。</li>
</ul>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F3.4 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{Path(a.src).relative_to(ROOT)}</code>（由 104_identifiability_sim.py 生成）；'
           f"本页由 <code>experiments/analysis/104b_identifiability_plain.py</code> 生成，数据更新后重跑即可。"
           f"{p98b.GAPFILL_PLAIN['stab']}{p98b.WAVE3_PLAIN}{p98b.wave4_plain()}本页发现三、发现四随之更新。</p></main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
