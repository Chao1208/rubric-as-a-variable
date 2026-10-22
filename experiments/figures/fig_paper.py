#!/usr/bin/env python3
"""论文的全部图（paper/main_zh.html；v0.10 起正文图 1–6、附图 B1、C1–C4、D1，v0.4 起为图 1–8、附图 B1、C1）。

撰写者：develop agent（论文图表）　时间：2026-10-16 16:56
工单：openspec/changes/paper-rewrite/figures.md

原则
----
- 只读 results/analysis/*.json（与实验报告同源），不做新分析；统计量一律取 compute 阶段已落盘的键。
- 取数键与各实验报告 report 阶段的同名图一致（见每个函数 docstring 的"复用自"），误差棒复用
  98_three_layer.errbar，K-judge 预测曲线复用 formulas.ensemble_mse_pred，仿真覆盖率合并复用
  identifiability.pooled_coverage；报告脚本本身不改。
- 唯一新增的中间量导出：94_fidelity.py --export-points（逐单元 δ̂_H / δ̂_J，口径与主产出相同）。

用法
----
    .venv/bin/python experiments/figures/fig_paper.py --all                       # → figures/
    .venv/bin/python experiments/figures/fig_paper.py --all --out paper/figures   # 工作区论文用（inject_figures.py 读这里）
    .venv/bin/python experiments/figures/fig_paper.py --fig 3 --lang en
输出 <out>/fig<N>.svg 与 .pdf（--lang en 时加后缀 _en）；缺省 <out> = 仓库内 figures/（2026-10-22 develop agent（公开仓库导出）
由 paper/figures 改为仓库内相对路径，公开仓库可独立运行）；工作区论文仍用 `--out paper/figures` 后接 inject_figures.py 注入 html。

论文 v1.1.4（develop agent（论文 v1.1.4），2026-10-22 22:10）：论文新增附录 A（记号与术语表），原附录 A–D 顺延为 B–E，
附图号随之顺延；本脚本的函数名、--fig 键与输出文件名不变（与公开仓库 figures/ 一致），对应关系为
figB1 → 论文图 C1，figC1–figC4 → 论文图 D1–D4，figD1 → 论文图 E1。
同轮改图：图 1（删"单元内各项只差判据文本"、judge 面板写 J 个、重复判定写 R 次、末列删节号，组名与"属性代价"同步论文）；
图 2 纵轴写 E[(y_j − q)²]，零模型图例同步论文（`_relabel`，面板函数不改）；图 4 纵轴 δ̂_J → δ̂_P（J 只表示面板 judge 数）；
figB1 横轴的任务数不再记 n（n 在论文中为项数）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402  （先 import：把 repo 根加入 sys.path，panels 才能 import lib）
import panels as P  # noqa: E402
from style import T, vname  # noqa: E402
from lib.io import latest_fidelity_json  # noqa: E402


AN = S.REPO / "results/analysis"
OUT = S.REPO / "figures"          # 仓库内相对路径（工作区论文用 --out paper/figures）
_CACHE: dict = {}


def J(name: str) -> dict:
    if name not in _CACHE:
        _CACHE[name] = json.loads((AN / name).read_text("utf-8"))
    return _CACHE[name]


def plt():
    return S.plt


def hline_ref(ax, x, **kw):
    ax.axvline(x, color=S.REF, lw=.7, zorder=0, **kw)


# ---------------------------------------------------------------- 图 1 研究设计（示意，无数据）
def fig1():
    """研究设计示意：金标准判据 → 改写 → 同一回答上的 judge 与人 → 四层分解与两个因变量。新画（报告中无对应图）。"""
    from matplotlib.patches import FancyBboxPatch
    p = plt()
    fig = p.figure(figsize=(S.FULL_W, 2.35))
    ax = fig.add_axes([0, 0, 1, 1])                # 不留默认边距：数据坐标 1 单位 = 0.069 in，框宽按字数算
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
    fs = S.BASE_PT - .3

    def box(x, y, w, h, txt, fc="#ffffff", ec="#333333", lw=.7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.4)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=.7, color="#333333", mutation_scale=7,
                                    shrinkA=0, shrinkB=0))

    # 第 1 列：判据与改写
    box(0.6, 25, 15.5, 7.5, T("金标准判据\n按五项属性撰写", "Gold criterion\n(five properties)"), bold=True)
    box(0.6, 1.2, 15.5, 20.5, "")
    ax.text(8.35, 19.6, T("改写算子", "Rewrite operators"), ha="center", va="center", fontweight="bold", fontsize=fs)
    for i, v in enumerate(["M0", "M1", "M2", "M3", "M4", "M5"]):
        y = 16.6 - i * 2.75
        ax.plot(2.8, y, S.VM[v], color=S.VC[v], ms=4.2, mec="#333333" if v == "M0" else S.VC[v], mew=.4)
        ax.text(4.3, y, f"{v} {vname(v)}", va="center", fontsize=fs)
    arrow(8.35, 25, 8.35, 22.0)
    # 第 2 列：判定项
    box(20, 11.5, 18.5, 11, T("判定项\n= 同一回答 × 判据版本", "Item\n= response × version"))   # v1.1.4：删第三行
    arrow(16.4, 28.7, 19.7, 21.0); arrow(16.4, 11.5, 19.7, 13.5)
    # 第 3 列：两类判定者
    box(43, 21.5, 19, 11, T("judge 面板（$J$ 个）\n主网格每项 1 次\n重复判定 $R$ 次", "Judge panel ($J$)\n1 call per item\n$R$ repeats"),   # v1.1.4
        fc="#f2f2f2")
    box(43, 1.2, 19, 17.5, T("人类判定\n主标注组\n重测组\n同义对照组\n排名锚点组",
                             "Human labels\nmain group\nretest group\nparaphrase group\nranking-anchor group"),
        fc="#eef3fa")                              # v1.1：加排名锚点组（G11–G16，F3.7）；v1.1.3 起按用途命名
    arrow(38.8, 19.5, 42.7, 25.5); arrow(38.8, 14.5, 42.7, 11)
    # 第 4 列：倾向
    box(66, 22.5, 8.5, 9, T("judge 倾向\n$p_j$", "judge\n$p_j$"))
    box(66, 5.5, 8.5, 9, T("人类倾向\n$q$", "human\n$q$"))
    arrow(62.3, 27, 65.7, 27); arrow(62.3, 10, 65.7, 10)
    # 第 5 列：分析与各自的参照（v0.5：敏感性、价目表、排名的参照各不相同，分框写清）
    bw, bx = 21, 78.5
    # v1.1.4：末列删"（3.x 节）"；"价目表" → "属性代价"（v1.1.2 起论文用语）
    box(bx, 27.2, bw, 5.8, T("四层分解\n参照：人类倾向 $q$", "Four layers\nref: human $q$"), fc="#fafafa")
    box(bx, 20.4, bw, 5.8, T("惰性 $V_k$\n参照：同一 judge 的金标准", "Inertia $V_k$\nref: same judge on gold"), fc="#fafafa")
    box(bx, 13.6, bw, 5.8, T("敏感性 $\\beta$\n参照：人类倾向的变化", "Sensitivity $\\beta$\nref: human shift"), fc="#fafafa")
    box(bx, 6.8, bw, 5.8, T("属性代价\n参照：人类多数票", "Attribute cost\nref: human majority"), fc="#fafafa")
    box(bx, 0.4, bw, 5.4, T("下游排名\n参照：原样重判与人类排名", "Ranking\nref: re-judge, human ranks"), fc="#fafafa")
    arrow(74.8, 29.5, 78.2, 30.1); arrow(74.8, 26.5, 78.2, 23.3); arrow(74.8, 24, 78.2, 3.1)
    arrow(74.8, 12, 78.2, 29); arrow(74.8, 10, 78.2, 16.5); arrow(74.8, 8, 78.2, 9.7)
    arrow(74.8, 6.5, 78.2, 3.6)                    # v1.1：人类倾向 → 下游排名（人类锚点）
    return fig


# ---------------------------------------------------------------- 图 2 四层分解 + 全票项多数票与 K 曲线（v0.10：地板分解与合议拆到附图 C1）
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]


def _relabel(fig, pairs):
    """把图中全部文字（含图例、轴标签、标题）按 (旧, 新) 依次做子串替换；面板函数不改（实验报告仍用原措辞）。
    v1.1.4：论文正文只叫"零模型"，零点 I / II / III 只在附录（v1.1.3 起论文 SVG 曾手改，此处回写到源码）。"""
    from matplotlib.text import Text
    hit = {o: 0 for o, _ in pairs}
    for tx in fig.findobj(Text):
        s = tx.get_text()
        for o, n in pairs:
            if o in s:
                s = s.replace(o, n); hit[o] += 1
        tx.set_text(s)
    miss = [o for o, k in hit.items() if not k]
    assert not miss, f"_relabel 未命中：{miss}"


def fig2():
    """(a) 四层分解堆叠条 + 共享占比 s_η（`panels.four_layers`，键 Jev1rs/Jmu2/etaJ/Jxirs，条上 Jshev）；
    (b) 全部项 σ̂²_η 的地板分解：样本多数地板 + 相对多数的同错协方差 + 交叉项（`panels.floor_decomp`，135；v0.7，复审 NM1）；
    (c) v0.8（第三轮复审 TB1 / TM2）：人类全票项上 9 个 judge 多数票的消除比例，实测 vs 零点 III（单 judge 一致率校准）预期
        （`panels.majority_elimination3`，137 elim_obs / elim_n3 |unan|·）；全票项两两同错 / 零点 III 与零点 I
        （`panels.coerror_null3`，137 ratio_n3 / ratio_q）；v0.7 的全部项栏与 134 keep_* 撤下（全部项读数见表 E1e）；
    (d) K 个 judge 平均的 MSE 与式 (5)（`panels.ensemble_floor`）。数据 100_four_layer_g1g8.json、135、137；
    (e) v0.9（第四轮复审 UM1）：人类全票项（合并）的 K 曲线 D_K，实测 vs 零点 III，另两族同 D_1 的点估计（`panels.kcurve`，138）；
        (b) 并画零点 III 竖线（138 cov0_n3，u7）；(c) 改读 138（收敛求积，u1）。
    报告侧 100_four_layer 图"四层总览"(a)、"合议"(a) 调用同一函数；(b)(c) 为 F1.1.2 第 12 节图 (c)(d)(a) 的论文版。
    v0.10：上述 (b)(d) 移到附图 C1（figC1），本图依次为 (a) 四层、(b) 原 (c)、(c) 原 (e)。"""
    St = J("100_four_layer_g1g8.json")["stats"]
    D138 = J("138_majority_kcurve_null3.json")
    S137 = D138["stats"]          # v0.9：138 与 137 同表、同一组重抽，只把零点 III 的求积换成收敛版本（u1）
    # v0.10（正文压缩工单 v010-condense）：原 (b) 地板分解与 (d) 合议拆到附录图 C1（figC1），正文图 2 只留原 (a)(c)(e)，
    # 依次改标 (a)(b)(c)；面板函数与取数不变。
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 7.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1.3, 1.05], hspace=1.2, wspace=.16)
    a0 = fig.add_subplot(gs[0, :])
    P.four_layers(a0, St, HV, ps, names={"ev1": T("重跑抖动 $e_1$", "jitter $e_1$")})   # v0.6 记号 e_v1 → e_1（审阅 m19）
    a0.set_ylabel(T("$E[(y_j-q)^2]$（×10$^{-2}$）", "$E[(y_j-q)^2]$ (×10$^{-2}$)"))   # v1.1.4：算子后加方括号
    S.legend_below(a0, ncol=4, dy=-.2, fontsize=S.BASE_PT - 1, columnspacing=.6, handlelength=.9)
    S.panel_label(a0, T("(a) 单次判定的四层分解（条上数字为 $s_\\eta$）", "(a) Four layers ($s_\\eta$ on top)"))
    # v0.8（第三轮复审 TB1 / TM2）：只看人类全票项，零点改为单 judge 一致率校准的零点 III（137），同错并报零点 I
    rows = HV + ["all", "noM1"]
    sub = gs[1, :].subgridspec(1, 2, wspace=.1)
    a2 = [fig.add_subplot(sub[0, 0])]
    a2 += [fig.add_subplot(sub[0, 1], sharey=a2[0])]
    P.majority_elimination3(a2[0], S137, rows, ps, s="unan")
    a2[0].set_xticks([0, 25, 50, 75, 100])
    P.coerror_null3(a2[1], S137, rows, ps, ticks=(.5, 1, 2, 4, 8))
    for a in a2:
        a.axhline(1.5, color=S.REF, lw=.4, ls=":")
        a.tick_params(axis="x", labelsize=S.BASE_PT - 1)
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.3), ncol=1, fontsize=S.BASE_PT - 1, handlelength=.9,
                 handletextpad=.4, borderaxespad=0)
    p.setp(a2[1].get_yticklabels(), visible=False)
    a2[0].set_title(T("多数票消除比例", "majority-vote elimination"), loc="center", fontsize=S.BASE_PT - .5, pad=2)
    a2[1].set_title(T("两两同错倍数", "pairwise co-error ratio"), loc="center", fontsize=S.BASE_PT - .5, pad=2)
    fig.text(.0, a2[0].get_position().y1 + .045, T("(b) 人类全票项：9 个 judge 多数票的消除比例与两两同错",
                                                     "(b) Unanimous items: majority-vote elimination and co-errors"),
             fontsize=S.BASE_PT + .5, fontweight="bold", ha="left", va="bottom")
    a4 = fig.add_subplot(gs[2, :])
    P.kcurve(a4, S137, ps, s="unan", k="pool", fam=D138["families"]["kcurve"])
    a4.set_ylabel(T("与人类多数不一致（%）", "disagreement (%)"))
    S.legend_below(a4, ncol=3, dy=-.36, fontsize=S.BASE_PT - 1, handlelength=1.4, columnspacing=.7)
    S.panel_label(a4, T("(c) 人类全票项（合并）：剩余不一致 $D_K$ 随 $K$", "(c) Unanimous items (pooled): $D_K$ vs $K$"))
    if S.lang() == "zh":
        _relabel(fig, [("条件独立面板的预期（零点 III）", "零模型的预期"), ("同错 / 零点（倍）", "同错 / 参照（倍）"),
                       ("相对零点 III", "相对零模型"), ("相对零点 I", "相对另一参照"), ("零点 III", "零模型")])
    else:
        _relabel(fig, [("expected, cond.-indep. panel (null III)", "expected under the null model"), ("co-error / null (×)", "co-error / reference (×)"),
                       ("vs null III", "vs null model"), ("vs null I", "vs other reference"), ("null III", "null model")])
    return fig


def figC1():
    """v0.10 附录图 C1（由原图 2 拆出，面板函数与取数不变）：(a) 全部项 σ̂²_η 的地板分解（`panels.floor_decomp`，135；
    零点 III 竖线 138 cov0_n3）；(b) K 个 judge 平均的 MSE 与式 (5)（`panels.ensemble_floor`，100_four_layer_g1g8.json）。"""
    St = J("100_four_layer_g1g8.json")["stats"]
    D135 = J("135_floor_decomp.json")["stats"]
    S137 = J("138_majority_kcurve_null3.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.05], hspace=.55)
    a1 = fig.add_subplot(gs[0, 0].subgridspec(2, 1, height_ratios=[1.15, .35], hspace=0)[0, 0])   # 下方留给 5 项图例
    P.floor_decomp(a1, D135, HV, ps, st3=S137)
    S.legend_below(a1, ncol=2, dy=-.4, fontsize=S.BASE_PT - 1, handlelength=.9, columnspacing=.6)
    S.panel_label(a1, T("(a) 全部项 $\\hat\\sigma^2_\\eta$ 的地板分解", "(a) Decomposing $\\hat\\sigma^2_\\eta$ (all items)"))
    a3 = fig.add_subplot(gs[1, 0])
    P.ensemble_floor(a3, St, ("gold", "M1", "M5"), ps)
    a3.legend(loc="upper right", handlelength=1)
    S.panel_label(a3, T("(b) 合议：点为子集平均，线为式 (5)，点线为 $\\hat\\sigma^2_\\eta$",
                        "(b) Ensemble: dots subset means, lines Eq. (5)"))
    return fig


# ---------------------------------------------------------------- 图 3 惰性：改判增量与 V̂_k − V̂₀
PV = ["M0", "M1", "M2", "M3", "M4"]


def fig3():
    """(a) 单个 judge 的净翻转 Δflip（`panels.dflip_strip`，102 pr_dflip / dflip|j|v）；(b) V̂_k − V̂₀
    （`panels.invariance_excess`，93_invariance_v12.json slices.all；报告侧 102 第 8 节图 (a) 调用同一函数）。"""
    St = J("102_judge_instability.json")["stats"]
    nj = len(J("102_judge_instability.json")["n"]["models"])
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(S.COL_W, 3.6), gridspec_kw={"height_ratios": [5, 3.3], "hspace": .95})
    P.dflip_strip(ax[0], St, nj, PV, ps)
    S.legend_below(ax[0], ncol=2, dy=-.36)
    S.panel_label(ax[0], T("(a) 同一单元改写前后单个 judge 的改判", "(a) Flips of a single judge"))
    V93 = J("93_invariance_v12.json")
    P.invariance_excess(ax[1], V93["slices"]["all"], V93["meta"]["models"], ["M2", "M3", "M4"], ps)
    S.panel_label(ax[1], T("(b) 惰性违反：相对同义改写的增量", "(b) Excess inertia violation"))
    return fig


# ---------------------------------------------------------------- 图 4 敏感性：δ̂_J 对 δ̂_H
def fig4():
    """(a)(b) 同人配对单元上 δ̂_J 对 δ̂_H 的散点（`panels.fidelity_scatter`，94 --export-points）；
    (c) β 的 Frisch 区间、Fieller ∩ 符号与 β̂（`panels.beta_intervals`，94 主产出 by_mut，经 `panels.beta_rows`）。
    报告中 F3.4 第 4 节的区间图（104 r94）口径不同（含合并 / 不合并两种噪声），不共用。"""
    f94 = latest_fidelity_json(AN)                 # v1.1：不写死波次，取覆盖波次最多的一份（第 4 波后 = w1234）
    Pt = json.loads(f94.with_name(f94.stem + "_points.json").read_text("utf-8"))["by_mut"]
    B = P.beta_rows(J(f94.name)["by_mut"])
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 3.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], hspace=.55, wspace=.12)
    axs = [fig.add_subplot(gs[0, 0]), None]
    axs[1] = fig.add_subplot(gs[0, 1], sharey=axs[0])
    for a, mk, lab in zip(axs, ("M1", "M2"), ("(a)", "(b)")):
        P.fidelity_scatter(a, Pt[mk], B[mk], mk, ps)
        S.panel_label(a, f"{lab} {vname(mk)}（{Pt[mk]['n_unit']}）" if S.lang() == "zh" else f"{lab} {vname(mk)} ({Pt[mk]['n_unit']})")
    axs[0].set_ylabel(T("judge 面板移动 $\\hat\\delta_P$", "panel shift $\\hat\\delta_P$"))   # v1.1.4：J 只表示面板 judge 数
    p.setp(axs[1].get_yticklabels(), visible=False)
    axs[1].text(.62, .9, "$y=x$", fontsize=S.BASE_PT - 1, color="#666", ha="center")
    ax = fig.add_subplot(gs[1, :])
    P.beta_intervals(ax, B, ps)
    S.legend_below(ax, ncol=3, dy=-.5)
    S.panel_label(ax, T("(c) $\\beta$ 的区间", "(c) Intervals for $\\beta$"))
    return fig


# ---------------------------------------------------------------- 图 5 价目表
MK = ["M1", "M2", "M3", "M4", "M5"]


def fig5():
    """(a) 一致率代价 AME 与人类 5/5 全票占比之差（`panels.agreement_cost`，46 primary.mutation_effects、97 human.unan_diff_vs_gold）；
    (b) 原始一致率之差的三项分解（`panels.agreement_decomp`，98 dclarity/dhnoise/down/dA；报告侧 98 图"分解"(b) 调用同一函数）。"""
    E46 = {e["mutation"]: e for e in J("46_mixed_effects_g1g8.json")["primary"]["mutation_effects"]}
    U = J("97_f11_stats_g1g8.json")["human"]["unan_diff_vs_gold"]
    St = J("98_three_layer_g1g8.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(S.COL_W, 4.1), gridspec_kw={"hspace": .85, "height_ratios": [1, 1.05]})
    P.agreement_cost(ax[0], E46, U, MK, ps)
    S.legend_below(ax[0], ncol=2, dy=-.36)
    S.panel_label(ax[0], T("(a) 一致率代价与人类全票占比的变化", "(a) Agreement cost and human unanimity"))
    P.agreement_decomp(ax[1], St, MK, ps)
    S.legend_below(ax[1], ncol=2, dy=-.2, fontsize=S.BASE_PT - 1)
    ax[1].set_ylim(-7.2, 2.2)
    S.panel_label(ax[1], T("(b) 一致率之差的分解", "(b) Decomposing the agreement change"))
    return fig


# ---------------------------------------------------------------- 附图 C2 下游排名（v0.10 由图 6 移附录）
def figC2():
    """(a) 题内翻转增量、(b) 得分平移 SD 增量（`panels.ranking_contrast`，4 judge 集成；实心 = Holm 校正后显著）；
    (c) 榜单层面 28 对中胜负改变的对数（`panels.leaderboard_flips`）。数据 108_ranking_shift.json m8；
    v1.1 加 (d)(e) 人类锚点（`panels.anchor_diff` / `anchor_shift`，140_rank_anchor_human.json pooled / main[u] 的 shift；
    F3.7 技术版第 3 节同一批字段）：(d) 复合化下人 − judge 集成的 Kendall τ(gold, M1) 之差，(e) 合并后的整体平移；
    报告侧 108 图"主检验"调用同一 `ranking_contrast`（逐 judge + 集成）。"""
    X = J("108_ranking_shift.json")["m8"]
    A = J("140_rank_anchor_human.json")            # v1.1：人类锚点（F3.7，G11–G16 三个闭合单元）
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 4.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, .9], hspace=.8, wspace=.18, width_ratios=[1.1, 1, .95])
    ax = [fig.add_subplot(gs[0, 0])]
    ax += [fig.add_subplot(gs[0, k], sharey=ax[0]) for k in (1, 2)]
    for a in ax[1:]:
        p.setp(a.get_yticklabels(), visible=False)
    for a, st, lab in ((ax[0], "flip_task", T("(a) 题内翻转", "(a) flips")),
                       (ax[1], "sd", T("(b) 平移 SD", "(b) shift SD"))):
        P.ranking_contrast(a, X, st, MK, ps)
        S.panel_label(a, lab)
    P.leaderboard_flips(ax[2], X, MK, ps)
    S.panel_label(ax[2], T("(c) 榜单", "(c) leaderboard"))
    S.legend_below(ax[2], ncol=2, dy=-.3, fontsize=S.BASE_PT - 1, handlelength=.8)
    # (d) 人 − judge 的 Kendall τ 差（合并 + 逐闭合单元）；(e) 合并后的整体平移
    gs2 = gs[1, :].subgridspec(1, 2, wspace=1.05, width_ratios=[1, 1])
    ad, ae = fig.add_subplot(gs2[0, 0]), fig.add_subplot(gs2[0, 1])
    units = A["meta"]["closed_units"]
    blocks = [(T(f"合并（{A['pooled']['n_tasks']}）", f"pooled ({A['pooled']['n_tasks']})"), A["pooled"]["shift"], True)]
    blocks += [(T(f"单元 {i}（{A['main'][u]['n_tasks']}）", f"unit {i} ({A['main'][u]['n_tasks']})"), A["main"][u]["shift"], False)
               for i, u in enumerate(units, 1)]
    P.anchor_diff(ad, blocks, ps, key="tau")
    ad.set_xlabel(T("$\\Delta\\tau$（人 $-$ judge）", "$\\Delta\\tau$ (human $-$ judge)"))
    S.panel_label(ad, T("(d) 名次变化之差", "(d) rank change gap"))
    P.anchor_shift(ae, A["pooled"]["shift"], ps, key="dmean")
    ae.set_xlabel(T("整体平移（pp）", "overall shift (pp)"))
    S.panel_label(ae, T("(e) 整体平移", "(e) overall shift"))
    return fig


# ---------------------------------------------------------------- 图 6 人类参照的不确定性（v0.10 由图 7 改号）
def fig6():
    """(a) 同一判定者重复 vs 两个不同判定者的不一致率（`panels.self_vs_other`，101 bt_* 与 102 rp_*|all）；
    (b) 同一批 232 个金标准判定项上以三组人为参照的 σ̂²_η（`panels.reference_groups_eta`，118 x_eta1/2/3|x3）。
    报告侧 102 图 1(b)、118 图"三组人"(a) 调用同一函数。"""
    H = J("101_human_instability.json")["stats"]
    Jd = J("102_judge_instability.json")["stats"]
    X = J("118_m0_human.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(S.COL_W, 2.2), gridspec_kw={"wspace": .55, "width_ratios": [1, 1]})
    P.self_vs_other(ax[0], H, Jd, ps)
    ax[0].set_ylim(0, 22)
    S.legend_below(ax[0], ncol=1, dy=-.2, fontsize=S.BASE_PT - 1, handlelength=.8)
    S.panel_label(ax[0], T("(a) 判定者自身的不确定", "(a) Rater self-inconsistency"))
    P.reference_groups_eta(ax[1], X, ps, labels={"1": T("第一组", "G1"), "2": T("第二组", "G2"), "3": T("第三组", "G3")})
    ax[1].set_xlabel(T("参照人群", "reference group"))
    S.panel_label(ax[1], T("(b) 换参照人群", "(b) By reference group"))
    return fig


# ---------------------------------------------------------------- 附图 C3 判定提示稳健性（v0.10 由图 8 移附录）
PR = ["cot", "direct", "intent"]


def figC3():
    """(a) 相对同义改写的改判增量在 P0 / P1 / P2 下，两侧扣抖动、各版本自己的单元（`panels.prompt_increment`
    kind="own_two"，133 own_two|p|panel|Mk；v0.6，数学家审阅 M2）；
    (b) 各版本 σ̂²_η 在三个提示下（`panels.prompt_eta`，121 eta|p|v；v0.7 取 136_n8 的 universe240 版本，点估计不变）。报告侧 121 图 1(b)、图 5(a) 调用同一函数。"""
    St = J("136_n8/121_prompt_robustness__universe240.json")["stats"]   # v0.7：簇全集固定为 240 个任务（复审 n8）
    S133 = J("133_prompt_inc_dejitter.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(S.COL_W, 3.8), gridspec_kw={"hspace": .85, "height_ratios": [1, 1.2]})
    P.prompt_increment(ax[0], S133, ps, kind="own_two")
    S.legend_below(ax[0], ncol=3, dy=-.4)
    S.panel_label(ax[0], T("(a) 写法效应", "(a) Wording effect"))
    P.prompt_eta(ax[1], St, ps, HV + ["all"])
    S.panel_label(ax[1], T("(b) 共享偏差", "(b) Shared bias"))
    return fig


# ---------------------------------------------------------------- 附图 B1 仿真覆盖率
GRID = ["n60", "n120", "n240", "n480", "R2", "R3", "R10", "m2", "m3", "m9"]


def figB1():
    """已知真值仿真：10 个配置上任务簇 bootstrap 名义 95% 区间的实际覆盖率（`panels.sim_coverage`，104 sim.grid）。"""
    G = J("104_identifiability.json")["sim"]["grid"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(figsize=(S.COL_W, 2.0))
    P.sim_coverage(ax, G, GRID, ps, colors={"etaJ": "#000000", "Jxi": "#E69F00", "Jev1": "#56B4E9", "tot": "#009E73"},
                   markers={"etaJ": "o", "Jxi": "s", "Jev1": "^", "tot": "D"},
                   ticks=[T("任务 60", "tasks 60"), "120", "240", "480", "R=2", "3", "10", "m=2", "3", "9"])   # v1.1.4：任务数不记 n
    ax.set_ylim(84, 100); ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel(T("仿真配置：任务数／重复次数 $R$／每项人数 $m$（其余同基线）", "configuration: tasks / repeats $R$ / raters $m$"))
    S.legend_below(ax, ncol=2, dy=-.3, fontsize=S.BASE_PT - 1, handlelength=.8,
                   title=T("数字为 10 个配置合并的覆盖率", "pooled coverage over 10 configs"), title_fontsize=S.BASE_PT - 1)
    return fig


# ---------------------------------------------------------------- 附图 D1 HealthBench（v0.10 由附图 C1 改号）
def figD1():
    """（v0.6：信号记号 s0/s1 → w0/w1，避免与共享占比 s_η 撞字母，审阅 m20；json 键不变）
    HealthBench 原判据：只看 judge 的三类信号与 judge–医师分歧的 Spearman ρ（两种真值）与 AUC（`panels.hb_signals`，
    116 rho|sig|gap、rho|sig|bias、auc|sig|mism；区间为任务簇与判据簇 bootstrap 中较宽者）。报告侧 116 图"零人工信号"调用同一函数。"""
    St = J("116_hb_audit.json")["stats"]
    sig = ["s0", "s1", "pdis"]
    lab = {"s0": "$w_0$", "s1": "$w_1$", "pdis": T("原始分歧", "raw dis."),
           "gap": T("真值 = 满足率之差", "target: rate gap"), "bias": T("真值 = 共享偏差", "target: shared bias")}
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(S.COL_W, 1.85), gridspec_kw={"wspace": .5, "width_ratios": [1.25, 1]})
    P.hb_signals(ax[0], St, sig, ["gap", "bias"], "rho", ps, colors={"gap": "#000000", "bias": "#0072B2"},
                 markers={"gap": "o", "bias": "s"}, labels=lab, hollow=("bias",))
    ax[0].set_ylim(-.1, .62)
    ax[0].set_ylabel("Spearman $\\rho$")
    S.legend_below(ax[0], ncol=1, dy=-.2, fontsize=S.BASE_PT - 1, handlelength=.8)
    S.panel_label(ax[0], T("(a) 与分歧的相关", "(a) Correlation"))
    P.hb_signals(ax[1], St, sig, ["mism"], "auc", ps, colors={"mism": "#000000"}, markers={"mism": "o"},
                 labels={**lab, "mism": None})
    ax[1].set_ylim(.45, .72)
    ax[1].set_ylabel(T("AUC（多数不一致）", "AUC (majority mismatch)"))
    S.panel_label(ax[1], T("(b) 排序能力", "(b) Ranking"))
    return fig


# ---------------------------------------------------------------- 附图 C4 算子 × 因变量汇总（v0.5 新增；v0.10 由图 9 移附录）
def figC4():
    """每个算子在五个因变量上的读数（`panels.summary_cells` / `operator_summary`）：
    judge 改判增量（126 r5c_two，两侧扣抖动、同单元；v0.7 取簇全集 240 的 136_n8 版本，复审 n8）、人类多数票改判多出（101 pv_xflip）、
    人类全票项上 σ̂²_η 超出零点 III 的部分（v0.9 起 138 exu_n3|v，收敛求积，第四轮复审 u1；v0.8 为 137 exu_n3|v；v0.7 为 134 eta_ex|v，零点 I）、一致率代价 AME（46）、
    题内翻转增量（108 m8，未归一）。区间不含 0 为实心。"""
    src = {"j126": J("136_n8/126_review_invariance_jitter__universe240.json")["stats"],
           "h101": J("101_human_instability.json")["stats"],
           "c138": J("138_majority_kcurve_null3.json")["stats"],
           "e46": {e["mutation"]: e for e in J("46_mixed_effects_g1g8.json")["primary"]["mutation_effects"]},
           "r108": J("108_ranking_shift.json")["m8"]}
    cells = P.summary_cells(src, MK)
    titles = {"flip": T("judge 改判\n增量（pp）", "judge flip\nincr. (pp)"), "human": T("人类改判\n多出（pp）", "human flip\nexcess (pp)"),
              "eta": T("全票项共享偏差\n超出零点（×10$^{-2}$）", "shared bias\nabove null (unan.)"), "ame": T("一致率\n代价（pp）", "agreement\ncost (pp)"),
              "rank": T("题内翻转\n增量（pp）", "within-task\nflips (pp)")}
    ps = S.paper_ps()
    p = plt()
    fig, axs = p.subplots(1, 5, figsize=(S.FULL_W, 1.9), sharey=True, gridspec_kw={"wspace": .25})
    P.operator_summary(axs, cells, MK, ps, titles=titles)
    for a in axs:
        a.tick_params(axis="x", labelsize=S.BASE_PT - 1)
    return fig


# v0.10（正文压缩）：正文图 1–6；附图 B1、C1（原图 2(b)(d)）、C2（原图 6）、C3（原图 8）、C4（原图 9）、D1（原附图 C1）
FIGS = {"1": ("fig1", fig1), "2": ("fig2", fig2), "3": ("fig3", fig3), "4": ("fig4", fig4), "5": ("fig5", fig5),
        "6": ("fig6", fig6), "B1": ("figB1", figB1), "C1": ("figC1", figC1), "C2": ("figC2", figC2),
        "C3": ("figC3", figC3), "C4": ("figC4", figC4), "D1": ("figD1", figD1)}


def _show(p: Path) -> str:
    """打印用路径：能相对当前目录就相对，否则原样（不因 --out 在仓库外而报错）。"""
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", action="append", default=[], help="图号，可重复：1–6、B1、C1–C4、D1")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--lang", default="zh", choices=("zh", "en"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    S.set_lang(a.lang)
    todo = list(FIGS) if a.all or not a.fig else a.fig
    for k in todo:
        name, fn = FIGS[k]
        S.apply(name)
        for pth in S.save(fn(), Path(a.out), name):
            print(f"[产出] {_show(pth)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
