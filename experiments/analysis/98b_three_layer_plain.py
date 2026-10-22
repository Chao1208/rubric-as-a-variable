#!/usr/bin/env python3
"""F1.1.1 人话版报告：把 98 的结果讲给人听（少术语、少数字、一节一张图）。

撰写者：主 session（Ducc）　时间：2026-10-10 18:20（20:10 发现二改为逐判据作图并加细分）

只读 `98_three_layer.py --stage compute` 的产出 json，不重算任何统计量；
数字全部从 json 现读。技术细节与完整口径见同名"技术版"报告。

用法：.venv/bin/python experiments/analysis/98b_three_layer_plain.py [--tag <tag>]（缺省按 96.tag_of 自动发现当前批次）
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

OUT_D = REPO / "results/analysis"
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F1.1.1-三层模型-人话版.html"
TECH = "2026-10-10-F1.1.1-三层模型-技术版.html"
AUTHOR = "主 session（Ducc）"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
VERS = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]
ZH = {"gold": "原判据", "M0": "同义改写", "M1": "复合化", "M2": "主观化",
      "M3": "去自包含", "M4": "负向化", "M5": "粗粒化"}
BLUE, GREEN, RED, PURPLE, GREY = "#4c78a8", "#59a14f", "#e15759", "#b07aa1", "#9aa4ae"
#: 人话版页脚的更新记录（2026-10-15 判定缺口补齐后重算，develop agent（缺口补齐后重算））；技术版的版本记录写全口径
GAPFILL_PLAIN = {
    "stab": ("更新记录：2026-10-15 补齐了保真臂里 gpt-5.5 漏掉的 432 次判定（其中同义改写 259 次）和 gpt-6-astra 的 12 次，"
             "现在 9 个 judge 的判定全部齐全；用同一套脚本重算，算法不变。"),
    "policy": ("更新记录：2026-10-15 补跑了 gpt-6-astra 的 245 次、GLM-5.2 的 8 次失败判定；DeepSeek-V4-Flash 的 240 次"
               "是服务方固定拒答，补不回来，按永久缺失处理；用同一套脚本重算，算法不变。")}


#: 人话版页脚的更新记录（2026-10-16 稳定性臂第 3 波入库，develop agent（稳定性臂第 3 波））
WAVE3_PLAIN = ("更新记录：2026-10-16 稳定性测试第 3 波回来了（同一批 25 人，又各标了约 50 道），"
               "“同一个人隔几天重标”从 212 次增加到 592 次，同一个人在改写前后各标一次的配对从约 380 次增加到约 870 次；"
               "用同一套脚本重算，算法不变。")


def wave4_plain() -> str:
    """人话版页脚的更新记录（2026-10-21 稳定性臂第 4 波入库，develop agent（稳定性臂第 4 波））。
    次数从 101 / 104 的产出 json 现读（与技术版同源），不重算；json 缺失时只写文字。"""
    try:
        s101 = json.loads((OUT_D / "101_human_instability.json").read_text("utf-8"))["n"]["stab"]
        r94 = json.loads((OUT_D / "104_identifiability.json").read_text("utf-8"))["real94"]
        npair = sum(int(k) * c for mk in ("M1", "M2") for k, c in r94[mk]["nu"].items())
        nums = (f"“同一个人隔几天重标”从 592 次增加到 {s101['n_pairs']:,} 次，同一个人在改写前后各标一次的配对"
                f"从约 870 次增加到约 {round(npair / 2, -1):,.0f} 次（复合化、主观化各算）；")
    except (OSError, KeyError, ValueError):
        nums = ""
    return ("更新记录：2026-10-21 稳定性测试第 4 波（最后一波）回来了（同一批 25 人，又各标了约 50 道），"
            f"{nums}用同一套脚本重算，算法不变。")


def current_tag() -> str:
    """当前正式批 tag，与 98/100 同一口径：96.tag_of(libio.latest_batch_files(...))（2026-10-12 G7 入库，替代写死的 g1-6_8）。"""
    sp = importlib.util.spec_from_file_location("p96", REPO / "experiments/analysis/96_merge_g1g6.py")
    m96 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m96)
    return m96.tag_of(list(libio.latest_batch_files(REPO / "data/human_labels")))


def load_css() -> str:
    """沿用技术版的样式（含深色模式），保持两份报告观感一致。"""
    spec = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.CSS + ".big{font-size:17px;line-height:1.8}.box{background:var(--card);border-radius:8px;padding:14px 20px;margin:14px 0}"


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="缺省 = current_tag() 自动发现")
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    a.tag = a.tag or current_tag()
    src = OUT_D / f"98_three_layer_{a.tag}.json"
    d = json.loads(src.read_text("utf-8"))
    S, N = d["stats"], d["n"]
    e = lambda k: S[k]["est"] * 100                     # 百分点 / ×100
    ci = lambda k: [x * 100 for x in S[k]["ci"]]
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                         "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    font_manager.fontManager.addfont(FONT)

    # ---------------- 图 1：手抖有多大
    vals = [e(f"nondeg|{v}") for v in VERS]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.barh([ZH[v] for v in VERS][::-1], vals[::-1], color=BLUE)
    for i, x in enumerate(vals[::-1]):
        ax.text(x + 0.2, i, f"{x:.0f} 道", va="center")
    ax.set_xlabel("每 100 道题里，同一 judge 重跑 5 次答案不一样的题数")
    ax.set_xlim(0, max(vals) * 1.3)
    f1 = png(fig)

    # ---------------- 图 2：差距切成三块（每种判据各一条；整体偏 = 每个 judge 在每种判据上各算一个）
    HVS = ["gold", "M1", "M2", "M3", "M4", "M5"]
    RHn = N["RH_items_by_version"]
    fig, ax = plt.subplots(figsize=(9, 3.9))
    for i, v in enumerate(HVS[::-1]):
        parts = [max(e(f"{k}|panel|{v}"), 0) for k in ("ev1", "mu2", "s2eps")]
        left = 0
        for x, c, lab in zip(parts, (BLUE, GREEN, RED), ("手抖", "整体偏", "单题偏")):
            ax.barh(i, x, left=left, color=c, label=lab if i == 0 else None)
            if x > 0.7:
                ax.text(left + x / 2, i, f"{x / sum(parts) * 100:.0f}%", ha="center", va="center", color="white", fontsize=10)
            left += x
        ax.text(left + 0.1, i, f"整体偏 {parts[1] / sum(parts) * 100:.0f}%", va="center", fontsize=9.5, color=GREEN)
    ax.set_yticks(range(len(HVS)))
    ax.set_yticklabels([f"{ZH[v]}（{RHn[v]} 道）" for v in HVS[::-1]])
    ax.set_xlabel("judge 与人的差距（均方差 ×100），按来源拆分；条越长差距越大")
    ax.set_xlim(0, max(sum(max(e(f"{k}|panel|{v}"), 0) for k in ("ev1", "mu2", "s2eps")) for v in HVS) * 1.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    f2 = png(fig)
    p1, p2, p3 = e("ev1|panel|gold"), e("mu2|panel|gold"), e("s2eps|panel|gold")
    tot = p1 + p2 + p3
    sh = lambda g, v: S[f"share_RH|{g}|{v}"]["est"] * 100

    # ---------------- 图 2b：整体偏按"一个数"算 vs 按任务域/档位/批次细分
    fig, ax = plt.subplots(figsize=(8, 2.8))
    gl = [("tier", "按好/差回答分开"), ("domain", "按任务类型分开"), ("batch", "按标注批次分开")]
    xs = range(len(HVS))
    for j, (g, lab) in enumerate(gl):
        ax.bar([x + (j - 1) * 0.25 for x in xs], [sh(g, v) for v in HVS], width=0.25, color=(BLUE, GREEN, PURPLE)[j], label=lab)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(list(xs)); ax.set_xticklabels([ZH[v] for v in HVS])
    ax.set_ylabel("单题偏里挪到整体偏的 %")
    ax.legend(frameon=False, fontsize=10, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    f2b = png(fig)

    # ---------------- 图 3：坏写法的代价算到谁头上
    rows = []
    for m in ("M1", "M5"):
        for sfx, lab in (("", "全部数据"), ("_b4k", "只用新批")):
            hum = e(f"dclarity{sfx}|{m}") + e(f"dhnoise{sfx}|{m}")
            rows.append((f"{ZH[m]}（{lab}）", -hum, -e(f"down{sfx}|{m}"), -e(f"dA{sfx}|{m}")))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    for i, (lab, h, j, t) in enumerate(rows[::-1]):
        ax.barh(i, h, color=PURPLE)
        ax.barh(i, j, left=h, color=RED)
        ax.text(t + 0.1, i, f"共 {t:.1f} 道", va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_xlabel("每 100 道题里，judge 与人多数票的一致题数减少了几道")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PURPLE), plt.Rectangle((0, 0), 1, 1, color=RED)],
              labels=["人自己更拿不准了", "judge 自己偏了"], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.set_xlim(0, max(r[3] for r in rows) * 1.25)
    f3 = png(fig)

    # ---------------- 附：循环性（读 87 的产出 json，与技术版附节 8 同源，不重算；2026-10-16 develop agent（论文缺出处补报告））
    circ = ""
    f87 = OUT_D / f"87_circularity_bound_{a.tag}.json"
    if f87.exists():
        C87 = json.loads(f87.read_text("utf-8"))
        C, M87 = C87["strata"], C87["meta"]
        ex = {k: s["excess_pp"][s["suspect"]] for k, s in C.items()}
        hit = any(x["ci"][0] > 0 for x in ex.values())
        circ = (f"""<h2>附：自己出的题自己判，会不会偏袒自己</h2>
<p class="big"><b>一句话：</b>{"有一处看得出偏袒，见技术版第 8 节。" if hit else "看不出偏袒。"}claude-opus-5 写了全部"好回答"、也把关了改写；GLM-5.2 参与了挑判据。
拿它们和其余 8 个 judge 比，在"自己参与过"的那部分题上，和人对得上的比例多出 {ex['variant']['mean']:+.1f}（自己写的回答）、
{ex['arm']['mean']:+.1f}（自己把关的改写）、{ex['origin']['mean']:+.1f}（自己参与挑的判据）个点，按 95% 区间最多也不超过 {max(x['ci'][1] for x in ex.values()):.1f} 个点（见技术版第 8 节）。</p>
<p class="big">这一节用的是全部 8 批人类标注：9 个 judge 都判过的 {M87['n_items_common']:,} 道题里，"好回答"有 {C['variant']['n_items_hi']:,} 道（约 {C['variant']['n_items_hi'] / M87['n_items_common']:.0%}），
涉及"挑判据"的原判据题 {C['origin']['n_items_lo'] + C['origin']['n_items_hi']:,} 道；论文附录里还留着只有前 4 批时的旧计数，要按这里改（2026-10-19 评审复算）。</p>""")

    # ---------------- 发现四：换一组人（读 F1.1.2 的产出，不重算）
    xpool = ""
    f112 = OUT_D / f"100_four_layer_{a.tag}.json"
    if f112.exists():
        T, xn = json.loads(f112.read_text("utf-8"))["stats"], json.loads(f112.read_text("utf-8"))["n"]
        sl, s0 = T["xp_slope|all"]["est"], T["xp_slope_null|all"]["est"]
        s1 = s0 + T["etaJov|all"]["est"] / T["xp_var_gap|all"]["est"]
        r = (sl - s0) / (s1 - s0)                      # 0 = 全是 judge 的错，1 = 全是这 5 个人的错
        fig, ax = plt.subplots(figsize=(8, 1.7))
        ax.axhline(0, color=GREY, lw=1)
        for x, c, lab in ((0, BLUE, "全是 judge 的错"), (1, RED, "全是这 5 个人的错")):
            ax.plot([x], [0], "|", color=c, ms=28, mew=3)
            ax.text(x, 0.45, lab, ha="center", color=c, fontsize=11)
        ax.plot([max(r, -0.45)], [0], "D", color="#333", ms=9)
        ax.text(max(r, -0.45), -0.6, "实测", ha="center", fontsize=11)
        ax.set_ylim(-1, 1); ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlim(-0.6, 1.2)
        ax.set_xlabel("换一组人以后，人的判断有没有往 judge 那边挪（越靠右越像是标注员的错）")
        fx = png(fig)
        xpool = f"""
<h2>发现四：judge 一起和人对不上的题，换一组人来标，还是对不上</h2>
<figure><img src="{fx}" alt="第二组人复核"></figure>
<p class="big">单题偏里有一块是<b>所有 judge 都偏向同一边</b>。这会不会是主批次那 5 个标注员自己看错了？
我们用稳定性测试的标注员当"第二组人"——他们和主批次的人<b>完全不是同一批</b>——在 {xn['X_items']['all']} 道两边都标过的题上核对：</p>
<ul class="big">
<li>两组人的判断，除了人数少带来的随机出入，几乎没有额外差别：主批次那组人<b>没有整组看偏</b>。</li>
<li>如果是主批次的人看错了，换一组人后，人的判断应该明显往 judge 那边挪；实际上几乎没挪（上图实测点落在"全是 judge 的错"那一侧）。</li>
</ul>
<p class="big">所以 judge 一起和人对不上的地方，问题在 judge 一侧，不是这批标注员的错。这一块怎么再细拆，见
<a href="2026-10-10-F1.1.2-四层模型-人话版.html">F1.1.2 人话版</a>。</p>"""

    # ---------------- 文字（数字全部现读）
    n_all = N["H"]["n"]
    m1, m5 = e("dA|M1"), e("dA|M5")
    hum1 = -(e("dclarity|M1") + e("dhnoise|M1")) / -m1 * 100
    hum5 = -(e("dclarity|M5") + e("dhnoise|M5")) / -m5 * 100
    now = time.strftime("%Y-%m-%d %H:%M")
    css = load_css()
    body = f"""
<h1>F1.1.1（人话版）judge 和人到底差在哪</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数据：{n_all:,} 道有 5 人标注的题、9 个 judge
细节与统计口径见 <a href="{TECH}">技术版</a></p>

<div class="box big"><b>一句话：</b>judge 和人的分歧，大部分既不是 judge "手抖"，也不是 judge 整体偏向一边，
而是在一道道具体的题上各有各的看法（其中掺了一小块"这批标注员"自己的松紧）。把判据写坏（复合化、粗粒化）会让 judge 和人的一致少 {-m1:.0f}–{-m5:.0f} 道（每 100 道），
但其中大约一半是因为<b>人自己也更拿不准了</b>，不能全算到 judge 头上。</div>

<h2>我们想验证什么</h2>
<p class="big">把 judge 每次判"满足"想成掷一枚偏了的硬币。硬币偏向哪边，由三样东西叠出来：
人在这道题上的倾向，加上 judge 在这一类判据上<b>整体偏</b>多少，再加上 judge 在<b>这一道题</b>上额外偏多少。
硬币掷出来的结果还会随机抖一下，这是<b>手抖</b>。所以 judge 和人的差距有三种来源：</p>
<ul class="big">
<li><b>手抖</b>：同一道题重跑一次答案就变。重跑能把它平均掉。</li>
<li><b>整体偏</b>：某一类判据上，judge 一律比人更松（或更严）。</li>
<li><b>单题偏</b>：重跑也不变，但每道题偏的方向不一样，有的偏松有的偏严。</li>
</ul>
<p class="big">这三样分别怎么样，就是这次实验要看的。</p>

<h2>发现一：手抖很小</h2>
<figure><img src="{f1}" alt="手抖比例"></figure>
<p class="big">温度设成 0 以后，原判据上 100 道题里只有约 {e('nondeg|gold'):.0f} 道重跑 5 次会出现不同答案，
改写过的判据上也只有 {min(vals[1:]):.0f}–{max(vals[1:]):.0f} 道。各种判据的手抖程度差不多，说明手抖是 judge 本身的性质，
不是哪种写法造成的。一个小插曲：同一个 judge 隔一段时间再跑，结果会有轻微挪动，量很小，但不完全是随机手抖。</p>

<h2>发现二：差距主要来自"单题偏"，"整体偏"很小——每种判据都是这样</h2>
<figure><img src="{f2}" alt="各判据三块占比"></figure>
<p class="big"><b>"整体偏"怎么算的：</b>每个 judge、每种判据<b>各算一个</b>。比如 judge A 在复合化判据上，
把它和人在每道题上的差（judge 判"满足"的比例 − 人判"满足"的比例）取平均，这个平均就是 A 在复合化上的整体偏；
每道题偏离这个平均的部分是单题偏；同一道题重跑 5 次的来回变化是手抖。9 个 judge 各自拆完再取平均，画出来就是上图。</p>
<p class="big">原判据上手抖约占 {p1 / tot * 100:.0f}%，单题偏约占 {p3 / tot * 100:.0f}%，整体偏只有约 {p2 / tot * 100:.0f}%。
五种改写也一样：单题偏都是最大的一块（负向化例外，那里手抖和单题偏差不多），整体偏在粗粒化上最大，也只占约
{max(e('mu2|panel|M5'), 0) / (e('ev1|panel|M5') + max(e('mu2|panel|M5'), 0) + e('s2eps|panel|M5')) * 100:.0f}%。
改写后的判据题目少（{min(RHn[v] for v in HVS[1:])}–{max(RHn[v] for v in HVS[1:])} 道），每条的数字只能看大概。</p>

<h3>换个分法，整体偏会不会变大？</h3>
<figure><img src="{f2b}" alt="细分整体偏"></figure>
<p class="big">"每种判据一个整体偏"可能分得太粗：也许 judge 在推理题上整体偏严、在创意写作上整体偏松，平均下来抵消了，
这些就被算进了单题偏。于是我们让整体偏按更细的分组各算一个，看单题偏里有多少会挪过去：</p>
<ul class="big">
<li><b>按好/差回答、按任务类型分开：</b>几乎挪不动（原判据上 {sh('tier', 'gold'):.0f}%、{sh('domain', 'gold'):.0f}%）。
judge 没有"某类题一律偏严"这种成块的偏。</li>
<li><b>按标注批次分开：</b>原判据上也几乎不动，但复合化挪走约 {sh('batch', 'M1'):.0f}%、粗粒化约 {sh('batch', 'M5'):.0f}%。
judge 是同一个，不同批次差得不一样，只能是<b>各批标注员自己松紧不同</b>。所以单题偏里有一小块其实是"这批人"的偏，不是 judge 的。</li>
<li>就算给每个任务单独算一个整体偏（分得最细），原判据上也只挪走约 {sh('task', 'gold'):.0f}%。</li>
</ul>
<p class="big">这对评测的含义是：靠多跑几次求平均，只能去掉手抖那一块；剩下的单题偏，只能靠更好的判据或更多题目来稀释。</p>
<p class="big">需要说明的一点：上面的百分比是"差距的平方"里的占比。整体偏单看一道题很小（复合化上约
{abs(e('mu|panel|M1')):.0f} 个百分点），平方后更小；但把很多道题加起来算总分、排名时，单题偏会正负抵消，整体偏不会。
所以"整体偏占比小"不等于"整体偏不重要"——复合化、粗粒化上 judge 整体偏严这件事，对总分是有影响的。</p>

<h2>发现三：坏写法的代价，约一半在人这边</h2>
<figure><img src="{f3}" alt="代价拆分"></figure>
<p class="big">复合化让一致的题少了约 {-m1:.1f} 道（每 100 道），粗粒化少了约 {-m5:.1f} 道。拆开看，
紫色那段（复合化约 {hum1:.0f}%、粗粒化约 {hum5:.0f}%）是因为<b>人自己在这些判据上分歧变多了</b>：
人都拿不准的题，judge 跟谁都对不齐；红色那段才是 judge 自己偏离了人。</p>
<p class="big">需要小心的一点：如果只用新的几批数据（去掉最早的 876 道），紫色那段还在，红色那段就小到说不准了。
所以目前能放心说的是"两边都有份"，不宜说"一半对一半"这样精确的比例。</p>
{xpool}
<h2>还没搞清楚的</h2>
<ul class="big">
<li><b>改写之后 judge 是不是整体变严了。</b>用普通标注数据看，复合化后 judge 整体往"不满足"偏了约 {-e('dmu|panel|M1'):.1f} 个点；
但用同一批人前后对照的数据看，方向反而相反。普通标注数据里改写前后是不同的人标的，人群差异可能混了进来。
等稳定性测试四批齐了再下结论。</li>
<li><b>改写会不会让"单题偏"变得更乱。</b>粗粒化看起来是更乱了，但每种改写只有几十道题有重复判定，还说不准。</li>
</ul>

<h2>对论文意味着什么</h2>
<p class="big">原来打算的核心说法是"坏写法让 judge 的一致率下降"。这次实验提示要改一下：
<b>坏写法让 judge 和人的一致率下降，其中一部分是因为坏写法也让人更难判断</b>。
这其实更有意思：判据写得不好，伤的不只是 judge，连当作参照的人也跟着不可靠了。怎么定这条主张，等你看完再商量。</p>
{circ}
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F1.1.1 人话版</title><style>{css}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{src.relative_to(ROOT)}</code>（由 98_three_layer.py 生成）；'
           f"本页由 <code>experiments/analysis/98b_three_layer_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{GAPFILL_PLAIN['stab']}"
           + ("更新记录：2026-10-16 新增末尾“自己出的题自己判”一节（数字来自 "
              f"<code>{f87.relative_to(ROOT)}</code>，按全部 8 批人类标注重算），其余各节不变。"
              "2026-10-19（develop agent（评审复算 R1–R7））：该节补一句题数口径（全部 8 批），与技术版第 8 节末的论文附录 A.4 对账同源；数字不变。" if circ else "")
           + "</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
