#!/usr/bin/env python3
"""F2.1 人话版报告：人自己有多不稳定（少术语、一节一图）。

撰写者：主 session（Ducc）　时间：2026-10-10 23:50（2026-10-11 00:20 补改写前后人的票；00:50 补人 vs judge）

只读 `101_human_instability.py --stage compute` 的产出 json，不重算任何统计量；技术细节见同名"技术版"。
用法：.venv/bin/python experiments/analysis/101b_human_instability_plain.py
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

spec98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(spec98)
spec98.loader.exec_module(m98)

SRC = REPO / "results/analysis/101_human_instability.json"
F126 = REPO / "results/analysis/126_review_invariance_jitter.json"   # 技术版 1.1 小节同源（2026-10-19 评审复算 R6）
TAG = p98b.current_tag()                     # 与 98/100 同一批次 tag（2026-10-12 起不写死）
F98 = REPO / f"results/analysis/98_three_layer_{TAG}.json"
F100 = REPO / f"results/analysis/100_four_layer_{TAG}.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F2.1-人类不稳定性-人话版.html"
TECH = "2026-10-10-F2.1-人类不稳定性-技术版.html"
AUTHOR = "主 session（Ducc）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
ZH, BLUE, GREEN, RED, GREY, PURPLE = p98b.ZH, p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY, p98b.PURPLE
ORANGE = "#f28e2b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(SRC.read_text("utf-8"))
    S, N = d["stats"], d["n"]
    e = lambda k: S[k]["est"] * 100
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    font_manager.fontManager.addfont(p98b.FONT)
    jt = json.loads(F98.read_text("utf-8"))["stats"]["theta|gold"]["est"] * 100 if F98.exists() else None

    # ---------------- 图 1：同一个人 vs 两个人 vs judge（哑铃式横条）
    rows = [("同一个人，隔几天再标一次", e("bt_within"), BLUE), ("两个不同的人，同一批题", e("bt_between"), RED)]
    if jt:
        rows.append(("参照：同一个 judge 重跑", jt, GREY))
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for i, (lab, x, c) in enumerate(rows[::-1]):
        ax.barh(i, x, color=c, height=.55)
        ax.text(x + .3, i, f"{x:.0f} 道", va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlabel("每 100 道题里，两次判定不一样的题数")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    f1 = p98b.png(fig)

    # 2026-10-19 评审复算 R6：同一批题上的人 / judge 倍数（读 126 json，与技术版 1.1 小节同源）
    r6p = ""
    if F126.exists():
        X6 = json.loads(F126.read_text("utf-8"))["stats"]
        r9, r4 = X6["ratio_item_p9"], X6["ratio_item_p4"]
        r6p = (f'<p class="big">2026-10-19 复核：上面那条 judge 参照用的不是同一批题。改成<b>同一批 {N["stab"]["n_items_pairs"]} 道题</b>上比，'
               f"同一个 judge 重跑每 100 道约 {X6['j_p9']['est'] * 100:.0f} 道不一样，人约是它的 {r9['est']:.1f} 倍（大致 {r9['ci'][0]:.0f}–{r9['ci'][1]:.0f} 倍）；"
               f"只看 4 个代表 judge 约 {r4['est']:.1f} 倍。人是隔几天重标、judge 是同期重跑；拿 judge 隔几周的两次判定比，结论也一样。"
               f"<b>“人比 judge 更手抖”成立，倍数约 {r9['est']:.1f}–{r4['est']:.1f} 倍。</b></p>")

    # ---------------- 图 2：正式批全体标注员的松紧（一条线上的点）
    P = pd.DataFrame(d["profiles"]).sort_values("lean")
    fig, ax = plt.subplots(figsize=(8.5, 2.2))
    ax.scatter(P["lean"] * 100, np.random.default_rng(2).uniform(-.25, .25, len(P)), s=70, color=BLUE, alpha=.75, edgecolor="white")
    ax.axvline(0, color=GREY, lw=1)
    ax.set_ylim(-1, 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("比同一道题上的其他人更爱判“满足”多少（每 100 道）　← 偏严 ｜ 偏松 →")
    f2 = p98b.png(fig)

    # ---------------- 图 3：华夫——5 个人的票型（原判据 vs 复合化）
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4))
    waf = {}
    for a_, v in zip(axs, ("gold", "M1")):
        raw = np.array([e(f"sp50|{v}"), e(f"sp41|{v}"), e(f"sp32|{v}")])
        cnt = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - cnt))[: 100 - cnt.sum()]:
            cnt[i] += 1
        waf[v] = cnt
        for k, c in enumerate(np.repeat([GREEN, "#a0cbe8", RED], cnt)):
            a_.add_patch(plt.Rectangle((k % 10, 9 - k // 10), .88, .88, color=c))
        a_.set_xlim(-.2, 10); a_.set_ylim(-.2, 10); a_.set_aspect("equal"); a_.axis("off")
        a_.set_title(f"{ZH[v]}：{cnt[0]} 道全票、{cnt[1]} 道 4:1、{cnt[2]} 道 3:2", loc="left", fontsize=11)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREEN, "#a0cbe8", RED)],
               labels=["5 个人全都一样", "4 比 1", "3 比 2（勉强过半）"], loc="lower center", ncol=3, frameon=False)
    f3 = p98b.png(fig)

    # ---------------- 图 4：折线——几个人的多数票才够稳
    ks = d["meta"]["KS"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for v, c in (("gold", "#222"), ("M1", RED), ("M5", ORANGE)):
        ax.plot(ks, np.array(d["curves"][v]["maj"]) * 100, "-o", color=c, lw=2, label=ZH[v])
    ax.axvline(5, color=GREY, ls=":"); ax.text(5.2, ax.get_ylim()[0] + .5, "我们用 5 人", color=GREY, fontsize=10)
    ax.set_xticks(ks); ax.set_xlabel("找几个人投票（多数说了算）")
    ax.set_ylabel("每 100 道和“无数人投票”结果一样")
    ax.legend(frameon=False)
    f4 = p98b.png(fig)

    # ---------------- 图 5：换一组人，终标翻不翻（按第一组票型）
    fig, ax = plt.subplots(figsize=(7, 2.8))
    gs = [("5", "全票"), ("4", "4:1"), ("3", "3:2")]
    xs = [e(f"xp_obs|{g}") for g, _ in gs]
    ax.bar([lab for _, lab in gs], xs, color=[GREEN, "#a0cbe8", RED], width=.55)
    for i, x in enumerate(xs):
        ax.text(i, x + 1, f"{x:.0f} 道", ha="center")
    ax.set_ylabel("每 100 道里换一组人后\n多数票翻了的")
    ax.set_xlabel("第一组 5 个人的票型")
    f5 = p98b.png(fig)

    # ---------------- 图 6：自报置信度
    fig, ax = plt.subplots(figsize=(7, 2.8))
    xs = [e("cf_all|1"), e("cf_all|2"), e("cf_all|3")]
    ax.plot([0, 1, 2], xs, "-o", color=PURPLE, lw=2, ms=9)
    for i, x in enumerate(xs):
        ax.text(i, x + 3, f"{x:.0f} 条", ha="center")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["自己说“不确定”", "“一般”", "“确定”"])
    ax.set_ylabel("每 100 条里和\n其他人多数不一样")
    ax.set_ylim(0, max(xs) * 1.3)
    f6 = p98b.png(fig)

    # ---------------- 图 7：改写前后同一道题，人的票怎么挪（哑铃）+ 多数票改判 实测 vs 只换人
    PV = ["M1", "M2", "M3", "M4"]
    VC = {"M1": RED, "M2": "#b07aa1", "M3": "#76b7b2", "M4": BLUE}
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    yp = np.arange(len(PV))[::-1]
    for y_, v in zip(yp, PV):
        g_, k_ = e(f"pv_qg|{v}"), e(f"pv_qk|{v}")
        axs[0].annotate("", xy=(k_, y_), xytext=(g_, y_), arrowprops=dict(arrowstyle="->", color=VC[v], lw=2.5))
        axs[0].plot(g_, y_, "o", color="#222", ms=7)
        axs[0].text(max(g_, k_) + .5, y_, f"{e(f'pv_shift|{v}'):+.0f} 道", va="center", color=VC[v])
    axs[0].set_yticks(yp); axs[0].set_yticklabels([ZH[v] for v in PV])
    axs[0].set_xlim(80, 96)
    axs[0].set_xlabel("5 个人里判“满足”的比例（%）\n● 原判据 → 改写后")
    for y_, v in zip(yp, PV):
        axs[1].barh(y_ + .18, e(f"pv_flip|{v}"), height=.34, color=VC[v], label="改写后多数票变了" if v == "M1" else None)
        axs[1].barh(y_ - .18, e(f"pv_flip0|{v}"), height=.34, color="#cfcfcf", label="判据不变、只换一组人也会变" if v == "M1" else None)
        axs[1].text(e(f"pv_flip|{v}") + .3, y_ + .18, f"{e(f'pv_flip|{v}'):.0f}", va="center", fontsize=10)
        axs[1].text(e(f"pv_flip0|{v}") + .3, y_ - .18, f"{e(f'pv_flip0|{v}'):.0f}", va="center", fontsize=10, color=GREY)
    axs[1].set_yticks(yp); axs[1].set_yticklabels([ZH[v] for v in PV])
    axs[1].set_xlabel("每 100 道题里，多数票改判的题数")
    axs[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2)
    fig.tight_layout()
    f7 = p98b.png(fig)
    pvn = d["n"]["P"]

    # ---------------- 图 8：人 vs judge——判满足比例怎么挪（并排箭头）+ 人改了 judge 跟不跟
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for y_, v in zip(yp, PV):
        for dy, key, c, lab in ((.15, "dh", "#222", "人"), (-.15, "dj", RED, "judge")):
            x = e(f"jv_{key}|{v}")
            axs[0].annotate("", xy=(x, y_ + dy), xytext=(0, y_ + dy), arrowprops=dict(arrowstyle="->", color=c, lw=2.5))
            axs[0].text(x + (.3 if x >= 0 else -.3), y_ + dy, f"{lab} {x:+.0f}", va="center", ha="left" if x >= 0 else "right", fontsize=10, color=c)
    axs[0].axvline(0, color=GREY, lw=1)
    axs[0].set_xlim(-11, 9)
    axs[0].set_ylim(-.6, len(PV) - .4)
    axs[0].set_yticks(yp); axs[0].set_yticklabels([ZH[v] for v in PV])
    axs[0].set_xlabel("改写后判“满足”的比例变了多少（每 100 道）")
    left = np.zeros(len(PV))
    for key, c, lab in (("follow", GREEN, "judge 也跟着改"), ("nonfollow", "#cfcfcf", "judge 没改"), ("reverse", RED, "judge 反着改")):
        x = np.array([e(f"jv_{key}|{v}") for v in PV])
        axs[1].barh(yp, x, left=left, color=c, label=lab, height=.55)
        for y_, xx, l_ in zip(yp, x, left):
            if xx > 8:
                axs[1].text(l_ + xx / 2, y_, f"{xx:.0f}", ha="center", va="center", fontsize=10)
        left += x
    axs[1].set_yticks(yp); axs[1].set_yticklabels([ZH[v] for v in PV])
    axs[1].set_xlim(0, 100)
    axs[1].set_xlabel("人的多数票改了的题里，每 100 道")
    axs[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3)
    fig.tight_layout()
    f8 = p98b.png(fig)
    fl = json.loads(F100.read_text("utf-8"))["flows"]["M1"]
    fl_red, fl_g = sum(r[2] for r in fl), fl[0][2]
    mj = d["curves"]["gold"]["maj"]
    lr = d["lean_r"]["est"]
    now = time.strftime("%Y-%m-%d %H:%M")
    body = f"""
<h1>F2.1（人话版）人自己有多不稳定</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数据：正式批 {len(N['main']['groups'])} 批共 {N['main']['n_raters']} 名标注员、{N['main']['n_items']:,} 道题（当作一个整体）；
稳定性测试另 {N['stab']['n_raters']} 人、{N['stab']['n_pairs']} 次"同一人隔几天重标"。细节见 <a href="{TECH}">技术版</a></p>

<div class="box big"><b>一句话：</b>两个人对同一道题看法不同，主要不是因为"这个人和那个人标准不一样"，
而是<b>同一个人自己就拿不准</b>——隔几天让他再标一次，也会有约 {e('bt_within'):.0f}% 的题改主意。
人和人之间稳定的松紧差别很小。把判据写坏（复合化、去自包含、粗粒化），每个人都更拿不准了。</div>

<h2>发现一：人和人的分歧，约{m98.cheng(S['bt_share']['est'])}同一个人自己也会有</h2>
<figure><img src="{f1}" alt="同一个人 vs 两个人"></figure>
<p class="big">在同一批题上：同一个人隔几天再标，每 100 道有约 {e('bt_within'):.0f} 道和上次不一样；两个不同的人，约 {e('bt_between'):.0f} 道不一样。
{"两个人之间确实比同一个人两次多一些（多出约 " + f"{e('bt_between') - e('bt_within'):.0f}" + " 道，这个差别不是偶然），但" if S['bt_share']['ci'][1] < 1 else "两者差得不多——"}两个人之间的分歧里，大部分换成同一个人也会出现。作为对比，同一个 judge 重跑只有约 {jt:.0f} 道不一样：
<b>人比 judge 更"手抖"</b>。（这批题只有 {N['stab']['n_items_pairs']} 道，"{m98.cheng(S['bt_share']['est'])}"只看量级。）</p>{r6p}

<h2>发现二：有人偏松、有人偏严，但差别很小</h2>
<figure><img src="{f2}" alt="{N['main']['n_raters']} 人松紧"></figure>
<p class="big">{N['main']['n_raters']} 个人里最松和最严的差约 {(P['lean'].max() - P['lean'].min()) * 100:.0f} 道（每 100 道），而且这是个人的稳定习惯：
一个人在原判据上偏严，在改写的判据上也偏严（相关 {lr:.2f}）。但放到全部分歧里，这种"个人松紧"只占约 {e('rshare|all'):.0f}%，
不是分歧的主要来源。</p>

<h2>发现三：判据写坏，人也更拿不准</h2>
<figure><img src="{f3}" alt="票型华夫"></figure>
<p class="big">原判据上每 100 道有 {waf['gold'][0]} 道 5 个人全票一致，复合化降到 {waf['M1'][0]} 道，"3 比 2 勉强过半"从 {waf['gold'][2]} 道涨到 {waf['M1'][2]} 道。
两个人看法不同的比例，复合化、去自包含、粗粒化都比原判据多约 3–4 道（每 100 道）。涨的几乎全是"每个人在每道题上更拿不准"，
不是某些人突然变严了。也就是说，坏写法不只把 judge 带偏（F1.1.2），人自己也更难判断。</p>

<h3>同一道题，只改判据写法，人的票怎么变</h3>
<p class="big">把同一个回答、同一条要求的原写法和改写配成一对（共 {pvn['n']} 对；两边是不同的 5 个人标的），看人判"满足"的比例往哪挪、多数票有没有变。
光是换一组人，多数票本来就会变一些（灰条），比灰条多出来的才是写法造成的。负向化以外的三种改写都比灰条多。</p>
<figure><img src="{f7}" alt="改写前后人的票"></figure>
<ul class="big">
<li><b>复合化</b>（多加一个检查点）：判满足的比例降了约 {-e('pv_shift|M1'):.0f} 道，多数票改判 {e('pv_flip|M1'):.0f} 道，比只换人多出约 {e('pv_xflip|M1'):.0f} 道，
改判里约 {e('pv_down|M1'):.0f}% 是"满足→不满足"——人确实按"要求变多了"从严判，方向和改写的设计一致。</li>
<li><b>主观化</b>（写得更模糊）：判满足的比例反而<b>升了</b>约 {e('pv_shift|M2'):.0f} 道，写得含糊，人就更宽松。</li>
<li><b>去自包含</b>：整体没挪，但每道题往不同方向变，多出约 {e('pv_xflip|M3'):.0f} 道改判。</li>
<li><b>负向化</b>（"包含"改成"没有缺少"）：几乎不动，改判 {e('pv_flip|M4'):.0f} 道，和只换一组人一样——<b>人把负向写法读成了同一个意思</b>。
这和 judge 那边负向化单题偏最小（F1.1.1、F1.1.2）正好对上。</li>
</ul>
<p class="big">注意：这一节两边是不同的 5 个人，批与批之间整体的松紧会混进来一点；灰条假设标注员互相可替换，是偏低的估计。</p>

<h3>同一道题改写后，人变了，judge 怎么变</h3>
<p class="big">还是这些配对，再看 9 个 judge 在两种写法下的判定（{d['n']['Q']['n']} 对）。左图：人和 judge 判"满足"的比例各挪了多少；
右图：人的多数票改了的那些题里，9 个 judge 的多数票有没有跟着改。</p>
<figure><img src="{f8}" alt="人 vs judge"></figure>
<ul class="big">
<li><b>方向和幅度，judge 跟着人走。</b>复合化：人降 {-e('jv_dh|M1'):.0f} 道、judge 降 {-e('jv_dj|M1'):.0f} 道；主观化：人升 {e('jv_dh|M2'):.0f} 道、judge 升 {e('jv_dj|M2'):.0f} 道；
去自包含、负向化两边都几乎不动。一道题一道题地看也一样：人在哪道题上挪多少，judge 平均也挪差不多多少（技术版里跟随系数在复合化、主观化、去自包含上都接近 1）。</li>
<li><b>judge 几乎从不反着人改。</b>复合化上 judge 改判的题里 {e('jv_dj_down|M1'):.0f}% 是"满足→不满足"，和人一个方向。</li>
<li><b>"人改了、judge 没改"不全是 judge 的错。</b>右图灰色看着不少，但人的改判里本来就有一大块只是"换了一组人"造成的（复合化约 {e('jv_s_chance|M1'):.0f}%，负向化几乎全是）。
这些题上 judge 不改反而是对的。负向化上人的改判（每 100 道约 {e('jv_hflip|M4'):.0f} 道）基本都是这种情况，judge 几乎不动，是正确的。</li>
<li><b>人没改、judge 却改了的很少</b>：每 100 道约 {min(e(f'jv_extra|{v}') for v in PV):.0f}–{max(e(f'jv_extra|{v}') for v in PV):.0f} 道。</li>
</ul>
<p class="big">合起来看：<b>改写写法时，judge 平均而言和人"同进同退"</b>，问题不在"跟不上人"。F1.1.2 里说的"大家一起偏"是另一回事——
在平均跟随之外，有一部分题被写法把所有 judge 一起带到了人的对面（复合化上 {fl_red} 道"一起错"里有 {fl_g} 道原写法下是对的）。</p>

<h2>发现四：5 个人投票够不够</h2>
<figure><img src="{f4}" alt="几个人够稳"></figure>
<p class="big">按模型估计，原判据上 5 个人的多数票和"找无数人来投"的结果，每 100 道里约 {mj[ks.index(5)] * 100:.0f} 道一样；
加到 9 个人也只多 {(mj[ks.index(9)] - mj[ks.index(5)]) * 100:.0f} 道左右。5 人是合理的性价比点。</p>
<figure><img src="{f5}" alt="换一组人"></figure>
<p class="big">我们还直接核对了：{N['X']['n']} 道题请了另一组完全不同的人来标。第一组全票的题，换一组人几乎不翻（约 {e('xp_obs|5'):.0f} 道）；
第一组 3 比 2 的题，换一组人<b>约 {e('xp_obs|3'):.0f}% 会翻</b>（这类题只有 {N['X']['by_margin'].get('3', 0)} 道，只看量级）。也就是说，3 比 2 的"人类终标"很不牢靠，拿它去评判 judge 要小心。</p>

<h2>发现五：标注员说"不确定"的时候，确实不太靠谱</h2>
<figure><img src="{f6}" alt="置信度"></figure>
<p class="big">标注员自己勾"确定"的标注，每 100 条只有约 {e('cf_all|3'):.0f} 条和其他人多数不一样；勾"一般"的约 {e('cf_all|2'):.0f} 条；
勾"不确定"的约 {e('cf_all|1'):.0f} 条（这一档只有 {N['L_conf'].get('1', 0)} 条，数字只能看大概）。自报的把握是有用的信号，可以拿来加权。</p>

<h2>还没搞清楚的</h2>
<ul class="big">
<li>"同一个人重标"只在原判据的 {N['stab']['n_items_pairs']} 道题上做过，改写后的判据上同一个人会不会更反复，还没有数据。</li>
<li>先后两次重标之间，整体判"满足"的比例{"涨" if e('rt_met2') >= e('rt_met1') else "降"}了约 {abs(e('rt_met2') - e('rt_met1')):.0f} 道，{"可能是隔几天人会整体变松一点（差别在误差范围内，还不能确定），这块混在“手抖”里没分开" if S['rt_dmet']['ci'][0] <= 0 <= S['rt_dmet']['ci'][1] else "隔几天人整体变了，这块混在“手抖”里没分开"}。</li>
</ul>

<h2>对论文意味着什么</h2>
<p class="big">人和 judge 的毛病几乎相反：<b>人很"手抖"、个人之间稳定的松紧差别很小；judge 几乎不手抖、但会一起偏</b>（F1.1.2）。
所以用 5 个人"判满足的比例"当参照（而不是只看多数票），是合理的；而判据写坏会同时伤到人和 judge 两边。
这条对照要不要写进论文、怎么算验证通过，等你看完再定。</p>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F2.1 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{SRC.relative_to(ROOT)}</code>（由 101_human_instability.py 生成）；'
           f"本页由 <code>experiments/analysis/101b_human_instability_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{p98b.GAPFILL_PLAIN['stab']}（本页人的数字不变，只有“同一个 judge 重跑”这条参照跟着更新）。"
           f"{p98b.WAVE3_PLAIN}{p98b.wave4_plain()}本页“同一个人重标”和“换一组人”两处数字随之更新。"
           + (f"2026-10-19 发现一补“同一批题上的人 / judge 倍数”（develop agent（评审复算 R1–R7），数字来自 <code>{F126.relative_to(ROOT)}</code>，与技术版 1.1 小节同源）。" if r6p else "")
           + "</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
