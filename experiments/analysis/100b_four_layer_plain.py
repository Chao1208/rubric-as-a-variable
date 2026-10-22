#!/usr/bin/env python3
"""F1.1.2 人话版报告：把四层模型的结果讲给人听（少术语、一节一图）。

撰写者：主 session（Ducc）　时间：2026-10-10 20:40（21:05 改用单次判定为主估计，补负向化排查；21:40 加气泡、折线、散点图；21:55 加瀑布、华夫、冲积图；2026-10-11 加代表 judge 逐个）
修订：develop agent（D3 口径修正）　时间：2026-10-13 17:10（按 F3.4：发现五改写成"换一群人当参照，这个数就变 → 我们报的是下界"；
      发现六改用每个 judge 自己的共享偏，撤下"越准的 judge 红色占比越高"）
修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 14:30（加发现七：二值化地板，只读 122 json）
修订：develop agent（F3.4 评审修正）　时间：2026-10-14 21:35（按 F3.4 评审 + F2.3 第三组人：头条改用不含"手抖"借用的比例；
      发现五撤回"下界、真值只会更大"与"两组人松紧不同"，改为"依赖参照人群、以主批次为参照时可能偏低"，加第三组人；散点读法改正）

只读 `100_four_layer.py --stage compute` 的产出 json，不重算任何统计量；技术细节见同名"技术版"。
用法：.venv/bin/python experiments/analysis/100b_four_layer_plain.py [--tag <tag>]（缺省按 96.tag_of 自动发现当前批次）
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
spec100 = importlib.util.spec_from_file_location("m100", REPO / "experiments/analysis/100_four_layer.py")
m100 = importlib.util.module_from_spec(spec100)
spec100.loader.exec_module(m100)               # 只借用画法（瀑布、冲积），不重算

OUT_D = REPO / "results/analysis"
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-人话版.html"
TECH = "2026-10-10-F1.1.2-四层模型-技术版.html"
PREV = "2026-10-10-F1.1.1-三层模型-人话版.html"
F34P = "2026-10-12-F3.4-四层分解可识别性-人话版.html"
F23P = "2026-10-14-F2.3-同义改写的人类对照-人话版.html"
F118 = REPO / "results/analysis/118_m0_human.json"
REVTAG = "develop agent（F3.4 评审修正）"
AUTHOR = "主 session（Ducc）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
ZH, BLUE, GREEN, RED, GREY = p98b.ZH, p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY
ORANGE = "#f28e2b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="缺省 = 98b.current_tag() 自动发现")
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    src = OUT_D / f"100_four_layer_{a.tag or p98b.current_tag()}.json"
    d = json.loads(src.read_text("utf-8"))
    S, N = d["stats"], d["n"]
    e = lambda k: S[k]["est"] * 100
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(),
                         "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})
    font_manager.fontManager.addfont(p98b.FONT)

    # ---------------- 图 1：四块（每种判据一条）
    keys = [("Jev1", BLUE, "手抖"), ("Jmu2", GREEN, "整体偏"), ("etaJ", RED, "大家一起偏"), ("Jxi", ORANGE, "各偏各的")]
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    for i, v in enumerate(HV[::-1]):
        parts = [max(e(f"{k}|{v}"), 0) for k, _, _ in keys]
        left = 0
        for x, (_, c, lab) in zip(parts, keys):
            ax.barh(i, x, left=left, color=c, label=lab if i == 0 else None)
            if x > 0.6:
                ax.text(left + x / 2, i, f"{x / sum(parts) * 100:.0f}%", ha="center", va="center", color="white", fontsize=10)
            left += x
    ax.set_yticks(range(len(HV)))
    ax.set_yticklabels([f"{ZH[v]}（{N['J_items'][v]} 道）" for v in HV[::-1]])
    ax.set_xlabel("judge 与人的差距（均方差 ×100），按来源拆分")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    f1 = p98b.png(fig)

    # ---------------- 图 2：气泡 + 箭头（横 = 大家一起偏，纵 = 各偏各的）
    VC = {"gold": "#222222", "M1": RED, "M2": "#b07aa1", "M3": "#76b7b2", "M4": BLUE, "M5": ORANGE}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xg, yg = e("etaJ|gold"), e("Jxi|gold")
    for v in HV:
        x_, y_ = e(f"etaJ|{v}"), e(f"Jxi|{v}")
        ax.scatter(x_, y_, s=N["J_items"][v] * .7, color=VC[v], alpha=.75, edgecolor="white", zorder=3)
        ax.annotate(ZH[v], (x_, y_), xytext=(10, -16) if v == "gold" else (10, 6), textcoords="offset points", color=VC[v])
        if v != "gold":
            ax.annotate("", xy=(x_, y_), xytext=(xg, yg), arrowprops=dict(arrowstyle="->", color=VC[v], alpha=.6), zorder=2)
    lim = max(e(f"etaJ|{v}") for v in HV) * 1.3
    ax.plot([0, lim], [0, lim], "--", color=GREY, lw=.8)
    ax.text(lim * .74, lim * .76, "两块一样大", color=GREY, ha="right", va="bottom", fontsize=10)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim * .8)
    ax.set_xlabel("大家一起偏（越往右越大）"); ax.set_ylabel("各偏各的（越往上越大）")
    ax.set_title("箭头：从原判据出发，每种写法把误差推到了哪里（气泡越大题越多）", loc="left", fontsize=10)
    f2 = p98b.png(fig)

    # ---------------- 图 2b：项级气泡（人几票满足 × judge 几个满足）
    G = pd.DataFrame(d["grid_counts"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    redp = {}
    for a_, v in zip(axs, ("gold", "M1")):
        g = G[G["version"] == v]
        maj = g["qr"] > .5
        red = (maj & (g["nmet"] <= 2)) | (~maj & (g["nmet"] >= 7))
        ok = (maj & (g["nmet"] >= 7)) | (~maj & (g["nmet"] <= 2))
        a_.scatter(g["qr"] * 5, g["nmet"], s=np.sqrt(g["n"]) * 20, c=np.where(red, RED, np.where(ok, GREEN, GREY)), alpha=.75, edgecolor="white")
        redp[v] = g.loc[red, "n"].sum() / g["n"].sum() * 100
        a_.set_title(f"{ZH[v]}：红色占 {redp[v]:.0f}%（每 100 道）", loc="left", fontsize=11)
        a_.set_xticks(range(6)); a_.set_xlabel("5 个人里判“满足”的人数")
    axs[0].set_ylabel("9 个 judge 里判“满足”的个数"); axs[0].set_yticks(range(0, 10, 3))
    f2b = p98b.png(fig)

    # ---------------- 图 2c：折线——多找几个 judge 投票
    fig, ax = plt.subplots(figsize=(8, 3.6))
    KO = [1, 3, 5, 7, 9]
    for v in ("gold", "M1", "M5"):
        ax.plot(KO, [e(f"ensA|{v}|{k}") for k in KO], "-o", color=VC[v], lw=2, label=ZH[v])
    ax.set_xticks(KO); ax.set_xlabel("找几个 judge 投票（多数说了算）")
    ax.set_ylabel("每 100 道和人一致的题数")
    ax.legend(frameon=False)
    f2c = p98b.png(fig)

    # ---------------- 图 3：逐对 judge
    P = np.array(d["pair_gold"], float) * 100
    off = P[~np.eye(len(P), dtype=bool)]
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.hist(off[: len(off)], bins=12, color=RED)
    ax.axvline(0, color=GREY)
    ax.set_xlabel("每两家 judge 之间“一起偏”的程度（36 对，原判据）")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    f3 = p98b.png(fig)

    # ---------------- 图 5：华夫（每 100 道）
    G = pd.DataFrame(d["grid_counts"])
    G["cat"] = np.where(((G["qr"] > .5) & (G["nmet"] >= 7)) | ((G["qr"] < .5) & (G["nmet"] <= 2)), 0,
                        np.where(((G["qr"] > .5) & (G["nmet"] <= 2)) | ((G["qr"] < .5) & (G["nmet"] >= 7)), 2, 1))
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6))
    waf = {}
    for a_, v in zip(axs, ("gold", "M1")):
        sh = G[G["version"] == v].groupby("cat")["n"].sum().reindex([0, 1, 2], fill_value=0)
        raw = sh / sh.sum() * 100
        cnt = np.floor(raw).astype(int)
        for i in np.argsort(-(raw - cnt).to_numpy())[: 100 - cnt.sum()]:
            cnt.iloc[i] += 1                                   # 最大余数法凑满 100
        waf[v] = cnt.to_list()
        cols = np.repeat(m100.CAT_COL, cnt.to_numpy())
        for k, c in enumerate(cols):
            a_.add_patch(plt.Rectangle((k % 10, 9 - k // 10), .88, .88, color=c))
        a_.set_xlim(-.2, 10); a_.set_ylim(-.2, 10); a_.set_aspect("equal"); a_.axis("off")
        a_.set_title(f"{ZH[v]}：{cnt[0]} 道一起对、{cnt[1]} 道自己分裂、{cnt[2]} 道一起错", loc="left", fontsize=11)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in m100.CAT_COL],
               labels=["至少 7 个 judge 和人站一边", "judge 自己分裂", "至少 7 个 judge 站到人对面"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.02))
    f5 = p98b.png(fig)

    # ---------------- 图 6：瀑布（原判据 / 复合化）
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    tot_ = {}
    for a_, v in zip(axs, ("gold", "M1")):
        parts = [max(e(f"{k}|{v}"), 0) for k in ("Jev1", "Jmu2", "Jxi", "etaJ")]
        tot_[v] = sum(parts)
        m100.draw_waterfall(a_, parts, ["多跑几次", "减掉\n整体偏", "多找几个\njudge 投票"], [BLUE, GREEN, ORANGE, RED],
                            "一个 judge\n的总误差", "怎么都\n去不掉的", fmt="{:.1f}")
        a_.set_title(ZH[v], loc="left")
    axs[0].set_ylim(0, max(tot_.values()) * 1.15)
    axs[0].set_ylabel("judge 与人的差距")
    f6 = p98b.png(fig)

    # ---------------- 图 7：冲积（同一回答、同一要求，原判据 → 复合化）
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    m100.draw_alluvial(ax, d["flows"]["M1"], "原判据", "复合化", names=("一起对", "分裂", "一起错"))
    f7 = p98b.png(fig)
    fl = d["flows"]["M1"]

    # ---------------- 图 4：第二组人散点
    Xp = pd.DataFrame(d["xpool_points"])
    rg = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(Xp["gap1"] + rg.normal(0, .006, len(Xp)), Xp["q2"] - Xp["q"] + rg.normal(0, .015, len(Xp)), s=12, color=GREY, alpha=.5)
    mx, my = Xp["gap1"].mean(), (Xp["q2"] - Xp["q"]).mean()
    xx = np.linspace(Xp["gap1"].min(), Xp["gap1"].max(), 10)
    s0 = S["xp_slope_null|all"]["est"]
    s1 = s0 + S["etaJov|all"]["est"] / S["xp_var_gap|all"]["est"]
    for sl, c, lab, ls in ((s1, RED, "如果是这 5 个人看错了", "--"), (S["xp_slope|all"]["est"], "#111", "实际", "-")):
        ax.plot(xx, my + sl * (xx - mx), ls, color=c, lw=2, label=lab)
    ax.axhline(0, color=GREY, lw=.6); ax.axvline(0, color=GREY, lw=.6)
    ax.set_xlabel("judge 比主批次的人更偏“满足”多少 →"); ax.set_ylabel("换一组人后，人往同一方向挪了多少 →")
    ax.legend(frameon=False, loc="upper left")
    f4 = p98b.png(fig)

    # ---------------- 图 8：代表 judge 逐个——总误差里"去不掉的那块"（每家用自己的共享偏，单因子口径）
    RS = ["gpt-6-astra", "opus-5", "DS-V4-Flash", "GLM-5.2"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    w, x = .2, np.arange(2)
    for r, nm in enumerate(RS):
        for i, v in enumerate(("gold", "M1")):
            tot, sh = e(f"rep_tot|{r}|{v}"), max(e(f"rep_own|{r}|{v}"), 0)
            xx = x[i] + (r - 1.5) * w
            ax.bar(xx, tot - sh, w * .92, color="#cfcfcf", label="重跑、多 judge 投票、校准能去掉" if r == i == 0 else None)
            ax.bar(xx, sh, w * .92, bottom=tot - sh, color=RED, label="大家一起偏（去不掉）" if r == i == 0 else None)
            ax.text(xx, tot + .08, nm, ha="center", fontsize=8, rotation=90, va="bottom")
    ax.set_xticks(x, [ZH["gold"], ZH["M1"]])
    ax.set_ylim(0, max(e(f"rep_tot|{r}|M1") for r in range(4)) * 1.35)
    ax.set_ylabel("单个 judge 与人的差距（×100）")
    ax.legend(frameon=False, loc="upper left")
    f8 = p98b.png(fig)
    rt = lambda r, v: e(f"rep_tot|{r}|{v}")
    rsh = lambda r, v: S[f"rep_shown|{r}|{v}"]["est"] * 100      # 该 judge 自己的共享偏占它总误差的比例（%）

    g = lambda k, v: max(e(f"{k}|{v}"), 0)
    ex = lambda k: S[k]["est"] * 100
    tot = lambda v: sum(g(k, v) for k, _, _ in keys)
    shr = lambda v: S[f"Jshare|{v}"]["est"] * 100
    shv = lambda v: S[f"Jshev|{v}"]["est"] * 100                 # 共享偏占全部误差（不含整体偏），头条
    shlo, shhi = min(shv(v) for v in HV), max(shv(v) for v in HV)
    j118 = json.loads(F118.read_text("utf-8")) if F118.exists() else {"stats": {}, "n": {}}
    X3 = j118["stats"]
    n3 = j118.get("n", {}).get("pools", {}).get("n_X3", "—")
    e3 = lambda k: 100 * X3[k]["est"] if k in X3 else float("nan")
    dg = N["diag"]["M4"]
    now = time.strftime("%Y-%m-%d %H:%M")
    m122 = m100.m98.load_module("m122", "experiments/analysis/122_binarization_floor.py")     # 评审复算 R1（只读其 json）
    R122 = m122.load_json()
    r1_plain = m122.plain_section(R122, ZH, p98b.png) if R122 else ""
    body = f"""
<h1>F1.1.2（人话版）judge 的错，有多少是"大家一起错"</h1>
<p class="meta">撰写者：{AUTHOR}　修订：develop agent（D3 口径修正，2026-10-13）；{REVTAG}（2026-10-14）　生成时间：{now}　数据：{N['H']['n']:,} 道有 5 人标注的题、9 个 judge；另有 {N['X_items']['all']} 道题由第二组人复标
细节与统计口径见 <a href="{TECH}">技术版</a>；上一篇 <a href="{PREV}">F1.1.1 人话版</a></p>

<div class="box big"><b>一句话：</b>上一篇说 judge 和人的分歧主要是"单题偏"。这一篇把单题偏再拆开：
六种写法上，judge 的全部误差里<b>约 {shlo:.0f}%–{shhi:.0f}% 是 9 个 judge 一起偏</b>（在同一道题上都往同一边错），这块换 judge、多 judge 投票都去不掉。
复合化、粗粒化让它和各家自己的偏一起变大。换另外两组完全不同的人来当参照，这块都不会变小——问题在 judge，不在标注员；
不过它具体有多大，要注明拿哪群人当参照。</div>

<h2>我们想验证什么</h2>
<p class="big">上一篇的"单题偏"是：重跑也不变、每道题方向不同的偏。但它可能有两种来源：</p>
<ul class="big">
<li><b>大家一起偏</b>：这道题上 9 个 judge 都往同一边偏，比如判据写法把所有模型都带偏了。</li>
<li><b>各偏各的</b>：A 在这道题上偏松，B 偏严，互不相干。</li>
</ul>
<p class="big">分辨的办法很直接：看两个不同的 judge 在同一道题上"偏的方向是不是一致"。各偏各的，两两一比会互相抵消；
大家一起偏，两两一比方向总是相同。人的那 5 票本身也有随机出入，它对所有 judge 一样，看上去像"大家一起偏"，这部分已经扣掉了。</p>

<h2>发现一：每种写法上，judge 的误差里都有约 {shlo:.0f}%–{shhi:.0f}% 是"大家一起偏"</h2>
<figure><img src="{f1}" alt="四块占比"></figure>
<p class="big">judge 全部误差（不算整体偏）里"大家一起偏"的比例：原判据约 {shv('gold'):.0f}%、复合化 {shv('M1'):.0f}%、主观化 {shv('M2'):.0f}%、
去自包含 {shv('M3'):.0f}%、负向化 {shv('M4'):.0f}%、粗粒化 {shv('M5'):.0f}%。负向化最低，但和其他写法差得不远。</p>
<div class="box big"><b>更正（2026-10-14）：</b>上一版这里的头条是"单题偏里有四到六成是大家一起偏"（原判据 {shr('gold'):.0f}%）。
那个比例的分母要先减掉"手抖"，而"手抖"是从另一批有重跑的题上借来的，那批题不是随机挑的，借过来会有偏差。
这一版的头条换成不需要借"手抖"的比例（上面的数），原来的比例只作参考。数字变小了，结论"一起偏是去不掉的一大块"不变。</div>
<div class="box big"><b>更正：</b>上一版这里写负向化"没有大家一起偏"（0%），那是算错了地方。
上一版只用了有重复判定的题，负向化只有 {dg['n_RH']} 道，其中人有分歧的只有十来道——"大家一起偏"只能从人有分歧的题上看出来，
十来道题里碰巧几道 judge 之间意见分裂，就把结果拉成了负数。换成负向化的全部 {dg['n_all']} 道题，份额是 {shr('M4'):.0f}%（上一版的"占单题偏"口径；按这一版的头条口径是 {shv('M4'):.0f}%），正常。
这一版所有写法都改用题目多的那套数据。</div>
<p class="big">先用 100 个小方块看最极端的情况——9 个 judge 里至少 7 个站到人的对面：</p>
<figure><img src="{f5}" alt="华夫图"></figure>
<p class="big">原判据上每 100 道题有 {waf['gold'][2]} 道"一起错"，复合化上 {waf['M1'][2]} 道。数量不多，但这是投票救不回来的那一类。</p>
<p class="big">"大家一起偏"在一道道题上长什么样？下图每个气泡是一组题：横轴是 5 个人里几个判"满足"，纵轴是 9 个 judge 里几个判"满足"。
绿色是 judge 和人的多数站在同一边，<b>红色是至少 7 个 judge 站在人的对面</b>。</p>
<figure><img src="{f2b}" alt="项级气泡"></figure>
<p class="big">原判据上红色约每 100 道 {redp['gold']:.0f} 道，大多是人自己 3:2 分裂的题，judge 整体倒向了少数一方；
复合化上升到约 {redp['M1']:.0f} 道，而且多出来的红色在"人几乎都说满足、judge 却集体说不满足"的那几格。</p>
<p class="big">这对评测的含义：</p>
<ul class="big">
<li><b>手抖</b>——多跑几次就能平均掉；</li>
<li><b>整体偏</b>——算出来减掉一个常数就行；</li>
<li><b>各偏各的</b>——多找几个 judge 投票就能互相抵消；</li>
<li><b>大家一起偏</b>——重跑、校准、多 judge 投票<b>都去不掉</b>。换更多、更强的 judge 也没用，因为它们一起错。</li>
</ul>

<h2>发现二：判据写坏，"大家一起偏"变大</h2>
<figure><img src="{f2}" alt="改写前后"></figure>
<p class="big">复合化、粗粒化的箭头往右上走："大家一起偏"和"各偏各的"一起变大，所以份额本身变化不大。负向化往左下走，两块都变小。
上一版说"只涨大家一起偏、各偏各的不变"，是小样本下的读法，这一版撤回。
能放心说的是：坏写法放大的那部分误差里，<b>有相当一块是所有 judge 一起犯的</b>（复合化上光这一块就是原判据的 {e('etaJ|M1') / e('etaJ|gold'):.1f} 倍）。负向化反而比原判据略小，和上一篇里负向化单题偏最小一致。</p>

<h3>同一道题，只改写法，judge 会一起倒戈</h3>
<figure><img src="{f7}" alt="冲积图"></figure>
<p class="big">把同一个回答、同一条要求的原写法和复合写法配成对，看每道题从左边的哪一类流到右边的哪一类（{fl[0][0]} 道两边都"一起对"的没画）。
复合化后"一起错"的 {sum(r[2] for r in fl)} 道里，有 {fl[0][2]} 道在原写法下是 judge 和人站在一边的——<b>回答没变、要求没变，只换了写法，judge 就集体倒向了另一边</b>。
反过来，原写法下"一起错"的 {sum(fl[2])} 道，改写后有 {fl[2][0]} 道又对了：一起错不是某些题天生难，而是"这道题 × 这种写法"的问题。</p>

<h2>发现三：多找几个 judge 投票，救不回来</h2>
<figure><img src="{f2c}" alt="多 judge 投票"></figure>
<p class="big">把 9 个 judge 的多数票当作判定：原判据从 {e('ensA|gold|1'):.0f} 道（单个 judge）只涨到 {e('ensA|gold|9'):.0f} 道（每 100 道）；
复合化从 {e('ensA|M1|1'):.0f} 涨到 {e('ensA|M1|9'):.0f}，<b>9 个 judge 一起投票，还不如原判据上随便一个 judge</b>。
曲线很快就平了，因为投票只能抵消"各偏各的"，"大家一起偏"原样留着。坏写法造成的损失，靠堆 judge 补不回来。</p>
<p class="big">把所有补救办法都用到极限（无限次重跑、减掉整体偏、无限个 judge 投票），看还剩多少：</p>
<figure><img src="{f6}" alt="瀑布图"></figure>
<p class="big">原判据最后剩 {e('etaJ|gold'):.1f}，复合化剩 {e('etaJ|M1'):.1f}——<b>复合化上把所有办法都用尽，剩下的误差仍是原判据的 {e('etaJ|M1') / e('etaJ|gold'):.1f} 倍</b>。
剩下的那块就是"大家一起偏"，只能靠把判据写好来解决。</p>

<h2>发现四：不是某几家抱团，是全体都有</h2>
<figure><img src="{f3}" alt="逐对 judge"></figure>
<p class="big">把 9 个 judge 两两配对（36 对），每一对都有"一起偏"，没有哪一对是 0，也没有明显的"同一家公司的模型才一起错"。
最弱的一对（含 claude-haiku）也有，最强的几对在 gpt / DeepSeek / Grok 之间。</p>

<h2>发现五：换一组人来标，还是 judge 的问题（但这个数要注明拿哪群人当参照）</h2>
<p class="big">"大家一起偏"是相对主批次那 5 个标注员而言的——会不会其实是这 5 个人看错了？
稳定性测试的标注员和主批次<b>完全不是同一批人</b>，在 {N['XE_items']['all']} 道两边都标过的题上核对：
judge 和主批次的人对不上的题，换一组人来，人的判断基本没往 judge 那边挪。所以这一块记在 judge 头上是对的。
（这项核对只覆盖原判据、复合化、主观化三种写法。）</p>
<figure><img src="{f4}" alt="第二组人散点"></figure>
<p class="big">每个点是一道题。如果是主批次那 5 个人看错了，点应该沿红虚线往右上走（judge 偏到哪边，换一组人后人也跟到哪边）；
实际的走向（黑线）离红线很远，所以不是主批次那 5 个人的错。
不过黑线比"完全是 judge 的错"时该有的斜率还要平一点——上一版把这当成好消息，其实它说明两组人本身有点不一样（见下面的更正）。</p>
<div class="box big"><b>更正（2026-10-13，2026-10-14 再更正）：</b>更早一版把一个为负的中间量解释成"标注员宽严不一导致多扣了噪声"，
推导和仿真都说明<b>这个解释不成立</b>。那个量其实等于"用第一组人当参照算出的一起偏"减"两组人交叉算出的一起偏"——
<b>换第二组人当参照，算出来的"大家一起偏"更大</b>：第一组人 {ex('xe_eta1|all'):.1f}、两组交叉 {ex('xe_etax|all'):.1f}、第二组人 {ex('xe_eta2|all'):.1f}（×100）。
2026-10-13 那一版接着说"因为两组人本身松紧不同""所以这个数是下界、真值只会更大"，<b>这两句这一版都撤回</b>：
两组人整体松紧不同，在我们的算法里会被自动抵消，不会让这个数变；真正不同的是第二组人与 judge 的"同步程度"更低。</div>
<p class="big">为了弄清哪一组"不一样"，又拿第三组人（G9/G10，和前两组都不重叠，见 <a href="{F23P}">F2.3</a>）在同一批 {n3} 道题上当参照：
第一组（主批次）{e3('x_eta1|x3'):.1f}、第二组（稳定性臂）{e3('x_eta2|x3'):.1f}、第三组 {e3('x_eta3|x3'):.1f}。同一批题上差别仍在，不是"选的题不一样"；
第三组与第一组和 judge 的同步程度一样，不一样的是第二组。我们读作<b>不同人群的判读风格不同</b>。</p>
<p class="big">所以：<b>"大家一起偏"有多大，要写明拿哪群人当参照</b>。以论文主用的主批次（G1–G8）为参照时，这个数在三组里最小，可能偏低；
但哪一组更代表"标注员整体"，现有数据定不了，不能说"真值只会更大"。方向不变：换哪一组人当参照，这块都不会变小。
（标注员在标注时看不到任何大模型的输出，所以这里不存在"人跟着 judge 走"的可能。）</p>

<h2>发现六：换成最强的单个 judge 也一样</h2>
<p class="big">实际评测一般只用一个 judge。我们按厂商各挑一个最准的（OpenAI gpt-6-astra、Anthropic opus-5、DeepSeek V4-Flash、智谱 GLM-5.2；Gemini 先不放），
把每家自己和人的差距拆成两块：灰色是多跑几次、多找几个 judge 投票、减掉一个常数能去掉的；红色是"大家一起偏"，怎么都去不掉。</p>
<figure><img src="{f8}" alt="代表 judge"></figure>
<p class="big">原判据上，四家的红色都占三到五成：gpt-6-astra {rsh(0, 'gold'):.0f}%、opus-5 {rsh(1, 'gold'):.0f}%、
DeepSeek V4-Flash {rsh(2, 'gold'):.0f}%、GLM-5.2 {rsh(3, 'gold'):.0f}%。复合化后四家的差距都约翻一倍，
<b>光红色那一块就和 opus-5 在原判据上的全部差距（{rt(1, 'gold'):.1f}）差不多</b>。也就是说，换成最强的模型，坏写法的代价一点没少。</p>
<div class="box big"><b>更正（2026-10-13）：</b>上一版说"越准的 judge，红色占的比例越高"，并给每家都套用同一个红色块。
那等于假设"每个 judge 被判据带偏的程度一样"。改成逐个估计每家自己被带偏的程度后，四家都在三到五成之间、
<b>和准不准没有单调关系</b>（最不准的 gpt-6-astra 反而最高）。这条"越准占比越高"予以撤下；能说的是四家都有三到五成去不掉
（这个范围只考虑了题目的随机性，judge 固定是这几家）。</div>

{r1_plain}
<h2>还没搞清楚的</h2>
<ul class="big">
<li><b>"大家一起偏"具体偏在哪类题上。</b>下一步可以把一起偏得最厉害的几十道题拿出来看，是判据里的哪种写法、回答里的哪种内容把所有 judge 带偏了。</li>
<li>去自包含题少（{N['J_items']['M3']} 道），CI 较宽。四层里"手抖"那块要借用重复判定的数据，其余三块都来自全部题目。</li>
<li><b>"大家一起偏"有多大，取决于拿哪群人当参照</b>（发现五）：三组人给出的数不一样，以主批次为参照时最小；哪组更代表"标注员整体"，现在定不了。</li>
</ul>

<h2>对论文意味着什么</h2>
<p class="big">这可能是"判据写法是一个变量"最有力的落点：<b>坏写法放大的错误里，有相当一块是所有 judge 一起犯的</b>（占全部误差约 {shlo:.0f}%–{shhi:.0f}%），
所以靠换更强的模型、多模型投票都救不回来，只能改判据本身。三层模型因此扩成四层（手抖 / 整体偏 / 大家一起偏 / 各偏各的）。
写进论文时要带两条限定（2026-10-13 按 <a href="{F34P}">F3.4</a> 补，2026-10-14 修订）：一是这个数<b>要注明参照人群</b>（论文用主批次 G1–G8，三组人里它给出的最小），不写"下界"；
二是<b>不能说"越准的 judge 越吃判据的亏"</b>——那条看起来漂亮的单调关系是算法假设造成的，已撤下。
这条要不要作为论文主张、用什么标准算"验证通过"，等你看完再定。
<b>2026-10-19 评审复算后补一条限定</b>（发现七）：上面"约 {shlo:.0f}%–{shhi:.0f}%"里有一块是"人给比例、judge 只给对错"带来的定义性部分，
论文的主证据要改成"人全票的题上 judge 一起错"。</p>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F1.1.2 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{src.relative_to(ROOT)}</code>（由 100_four_layer.py 生成）；'
           f"本页由 <code>experiments/analysis/100b_four_layer_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{p98b.GAPFILL_PLAIN['stab']}{p98b.WAVE3_PLAIN}{p98b.wave4_plain()}本页“换一组人当参照”一节随之更新。</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
