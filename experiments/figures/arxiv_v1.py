"""Render figures for arXiv 2612.22475v1 and the 1.1 correction."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arxiv_v1_style as S
import arxiv_v1_panels as P
from arxiv_v1_style import T, vname
from fig_paper import AN, GRID, HV, J, MK, PV, _relabel, latest_fidelity_json, plt


def fig1(*, revised=False):
    from matplotlib.patches import FancyBboxPatch
    p = plt()
    fig = p.figure(figsize=(S.FULL_W, 2.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
    fs = S.BASE_PT - .3
    INK, GREY = "#333333", "#666666"
    CH, ER = "#0072B2", "#D55E00"
    CH_BG, ER_BG = "#eef5fb", "#fdf1ea"

    def box(x, y, w, h, txt="", fc="#ffffff", ec=INK, lw=.7, bold=False, color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
        if txt:
            ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color,
                    fontweight="bold" if bold else "normal", linespacing=1.4)

    def arrow(x0, y0, x1, y1, color=INK, style="-|>", lw=.7):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, lw=lw, color=color, mutation_scale=7, shrinkA=0, shrinkB=0))

    zh = S.lang() == "zh"
    c1w, mk_x, tx_x = (15.5, 2.8, 4.3) if zh else (18.5, 2.4, 3.7)
    c1c, c1r = 0.6 + c1w / 2, 0.6 + c1w + .3
    box(0.6, 25, c1w, 7.5, T("金标准判据\n按五项属性撰写", "Gold criterion\n(five properties)"), bold=True)
    box(0.6, 1.2, c1w, 20.5)
    ax.text(c1c, 19.6, T("改写算子", "Rewrite operators"), ha="center", va="center", fontweight="bold", fontsize=fs)
    for i, v in enumerate(["M0", "M1", "M2", "M3", "M4", "M5"]):
        y = 16.6 - i * 2.75
        ax.plot(mk_x, y, S.VM[v], color=S.VC[v], ms=4.2, mec=INK if v == "M0" else S.VC[v], mew=.4)
        ax.text(tx_x, y, f"{v} {vname(v)}", va="center", fontsize=fs)
    arrow(c1c, 25, c1c, 22.0)

    gx = 22.0 if zh else 24.0
    jx, hx, cw = gx + 7.5, gx + 26.5, 12.0
    ty, by, chh = 19.5, 3.4, 7.6
    ax.text(jx + cw / 2, 30.6, T("$J$ 个 judge", "$J$ judges"), ha="center", va="center", fontsize=fs, fontweight="bold")
    human_label = T("人类（子样本）", "Humans (subset)") if revised else T("人类：5 票", "Humans: 5 votes")
    ax.text(hx + cw / 2, 30.6, human_label, ha="center", va="center", fontsize=fs, fontweight="bold")
    ax.text(gx + 3.0, ty + chh / 2, T("金标准\n版", "gold\nitem"), ha="center", va="center", fontsize=fs, linespacing=1.3)
    ax.text(gx + 3.0, by + chh / 2, T("改写版\nM$k$", "rewritten\nitem (M$k$)"), ha="center", va="center", fontsize=fs, linespacing=1.3)
    box(jx, ty, cw, chh, r"$p_j(u_{\mathrm{gold}})$", fc="#f2f2f2")
    box(hx, ty, cw, chh, r"$q(u_{\mathrm{gold}})$", fc="#f2f2f2")
    box(jx, by, cw, chh, r"$p_j(u_{\mathrm{M}k})$", fc="#f2f2f2")
    box(hx, by, cw, chh, r"$q(u_{\mathrm{M}k})$", fc="#f2f2f2")
    for x0, lab in ((jx, r"$\delta_j$"), (hx, r"$\delta_{\mathrm{H}}$")):
        arrow(x0 + cw / 2, ty - .45, x0 + cw / 2, by + chh + .45, color=CH, lw=1.0)
        ax.text(x0 + cw / 2 + .9, (ty + by + chh) / 2, lab, ha="left", va="center", fontsize=fs, color=CH)
    ax.text(jx + cw / 2 - .9, (ty + by + chh) / 2, T("变化", "change"), ha="right", va="center", fontsize=fs, color=CH)
    for y0 in (ty, by):
        arrow(jx + cw + .45, y0 + chh / 2, hx - .45, y0 + chh / 2, color=ER, style="<|-|>", lw=1.0)
        ax.text((jx + cw + hx) / 2, y0 + chh / 2 + 1.0, T("误差", "error"), ha="center", va="bottom", fontsize=fs, color=ER)
    ax.text((jx + hx + cw) / 2, 1.3, T("两行是同一回答", "same response in both rows"), ha="center", va="center",
            fontsize=fs, color=GREY, style="italic")
    arrow(c1r, 28.7, gx - .3, ty + chh / 2 + .6); arrow(c1r, 9.0, gx - .3, by + chh / 2)

    px = hx + cw + 3.0
    pw = 99.4 - px

    def panel(y, h, color, bg, title, rows):
        box(px, y, pw, h, fc=bg, ec=color, lw=.9)
        yy = y + h - 1.55
        ax.text(px + 1.0, yy, title, ha="left", va="center", fontsize=fs, fontweight="bold", color=color)
        for name, note in rows:
            yy -= 2.25
            ax.text(px + 1.0, yy, name, ha="left", va="center", fontsize=fs, color=INK)
            yy -= 1.95
            ax.text(px + 2.2, yy, note, ha="left", va="center", fontsize=fs, color=GREY)

    panel(16.4, 16.4, CH, CH_BG, T(r"$\downarrow$ 变化：同一单元，金标准 → 改写", r"$\downarrow$ Change within a unit: gold $\rightarrow$ rewrite"), [
        (T(r"超出同义改写的翻转  $V_k - V_0$", r"Excess flips over paraphrase  $V_k - V_0$"),
         T("零点：重跑、同义改写", "zero points: rerun, paraphrase")),
        (T(r"跟随系数  $\beta$", r"Following coefficient  $\beta$"),
         T(r"参照：人类的变化 $\delta_{\mathrm{H}}$", r"reference: human change $\delta_{\mathrm{H}}$")),
        (T(r"系统性偏移  $s_{\mathrm{sys}}$", r"Systematic shift  $s_{\mathrm{sys}}$"),
         T("落在被评模型的得分上", "in the scores of evaluated models")),
    ])
    panel(1.0, 12.4, ER, ER_BG, T(r"$\leftrightarrow$ 误差：同一判定项，judge 对人", r"$\leftrightarrow$ Error on an item: judges vs. humans"), [
        (T("四层分解", "Four-layer decomposition"),
         T(r"重跑抖动、整体偏差、共有偏差 $\sigma^2_\eta$、各自偏差", r"run-to-run, bias, shared $\sigma^2_\eta$, judge-specific")),
        (T("少票零模型", "Few-vote null model"),
         T("多数票消除比例、共错比", "fraction removed by majority, co-error ratio")),
    ])
    return fig


def _retick(fig, mapping):
    fig.canvas.draw()
    hit = {o: 0 for o in mapping}
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            labs = [x.get_text() for x in axis.get_ticklabels()]
            if any(x in mapping for x in labs):
                for x in labs:
                    if x in mapping:
                        hit[x] += 1
                axis.set_ticks(axis.get_ticklocs(), [mapping.get(x, x) for x in labs])
    miss = [o for o, k in hit.items() if not k]
    assert not miss, f"_retick 未命中：{miss}"


def fig2():
    St = J("100_four_layer_g1g8.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W * 1.25, 2.2))
    a0 = fig.add_subplot(1, 1, 1)
    P.four_layers(a0, St, HV, ps, names={"ev1": T("重跑抖动 $e_1$", "run-to-run $e_1$")})
    a0.set_ylabel(T("$E[(y_j-q)^2]$（×10$^{-2}$）", "$E[(y_j-q)^2]$ (×10$^{-2}$)"))
    S.legend_below(a0, ncol=4, dy=-.2 if S.lang() == "zh" else -.42, fontsize=S.BASE_PT - 1, columnspacing=.6, handlelength=.9)
    S.panel_label(a0, T("单次判定的四层分解（条上数字为 $s_\\eta$）", "Four layers ($s_\\eta$ on top)"))
    return fig


def fig2co():
    D138 = J("138_majority_kcurve_null3.json")
    S137 = D138["stats"]
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 2.75))
    rows = HV + ["all", "noM1"]
    gs = fig.add_gridspec(1, 2, wspace=.1)
    a2 = [fig.add_subplot(gs[0, 0])]
    a2 += [fig.add_subplot(gs[0, 1], sharey=a2[0])]
    oc = {"gold": "#0072B2", "all": "#882255", "noM1": "#882255"}
    P.majority_elimination3(a2[0], S137, rows, ps, s="unan", obs_col=oc)
    a2[0].set_xticks([0, 25, 50, 75, 100])
    P.coerror_null3(a2[1], S137, rows, ps, ticks=(.5, 1, 2, 4, 8), obs_col=oc, ref_col="#000000")
    for a in a2:
        a.axhline(1.5, color=S.REF, lw=.4, ls=":")
        a.tick_params(axis="x", labelsize=S.BASE_PT - 1)
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=1, fontsize=S.BASE_PT - 1, handlelength=.9,
                 handletextpad=.4, borderaxespad=0)
    p.setp(a2[1].get_yticklabels(), visible=False)
    S.panel_label(a2[0], T("(a) 多数票消除比例", "(a) Removed"))
    S.panel_label(a2[1], T("(b) 两两同错倍数", "(b) Co-error ratio"))
    if S.lang() == "zh":
        _relabel(fig, [("条件独立面板的预期（零点 III）", "零模型的预期"), ("同错 / 零点（倍）", "同错 / 参照（倍）"),
                       ("相对零点 III", "相对零模型"), ("相对零点 I", "相对随机标注员参照")])
        _retick(fig, {"去复合化合并": "合并（不含复合化）"})
    else:
        _relabel(fig, [("expected, cond.-indep. panel (null III)", "null model"), ("co-error / null (×)", "co-error / reference (×)"),
                       ("vs null III", "vs null model"), ("vs null I", "vs random annotator")])
    return fig


def fig2k():
    D138 = J("138_majority_kcurve_null3.json")
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 2.3))
    a4 = fig.add_subplot(1, 1, 1)

    P.kcurve(a4, D138["stats"], ps, s="unan", k="pool", fam=D138["families"]["kcurve"], fams=("lapse",))
    a4.set_ylabel(T("$D_K$：与人类多数票不一致（%）", "$D_K$: disagreement (%)"))
    S.legend_below(a4, ncol=4, dy=-.3, fontsize=S.BASE_PT - 1, handlelength=1.4, columnspacing=.7)
    if S.lang() == "zh":
        _relabel(fig, [("零点 III", "零模型")])
    else:
        _relabel(fig, [("null III", "null model")])
    return fig


def figC1(*, revised=False):
    St = J("100_four_layer_g1g8.json")["stats"]
    D135 = J("135_floor_decomp.json")["stats"]
    S137 = J("138_majority_kcurve_null3.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 5.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1.05], hspace=.55)
    a1 = fig.add_subplot(gs[0, 0].subgridspec(2, 1, height_ratios=[1.15, .35], hspace=0)[0, 0])
    P.floor_decomp(a1, D135, HV, ps, st3=S137)
    S.legend_below(a1, ncol=2, dy=-.4, fontsize=S.BASE_PT - 1, handlelength=.9, columnspacing=.6)
    S.panel_label(a1, T("(a) 全部项 $\\hat\\sigma^2_\\eta$ 的地板分解", "(a) Decomposing $\\hat\\sigma^2_\\eta$ (all items)"))
    a3 = fig.add_subplot(gs[1, 0])
    P.ensemble_floor(a3, St, ("gold", "M1", "M5"), ps)
    a3.legend(loc="upper right", handlelength=1)
    S.panel_label(a3, T("(b) 合议：点为子集平均，线为式 (3)，点线为 $\\hat\\sigma^2_\\eta$",
                        "(b) Ensemble MSE by panel size" if revised else "(b) Ensemble: dots subset means, lines Eq. (3)"))
    if S.lang() == "zh":
        _relabel(fig, [("零点 III", "零模型"), ("零点 I", "随机标注员参照"), ("为式 (5) 外推", "为式 (3) 外推"), ("地板", "下限")])
    else:
        _relabel(fig, [("null-III", "null-model"), ("null-I", "random-annotator ref.")])
    return fig


def fig3():
    St = J("102_judge_instability.json")["stats"]
    nj = len(J("102_judge_instability.json")["n"]["models"])
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(S.COL_W, 3.6), gridspec_kw={"height_ratios": [5, 3.3], "hspace": .95})
    P.dflip_strip(ax[0], St, nj, PV, ps)
    ax[0].set_xlabel(T("净翻转率 = 改判率 $-$ 重跑不一致率（百分点）", "net flip rate (pp)"))
    S.legend_below(ax[0], ncol=2, dy=-.36)
    S.panel_label(ax[0], T("(a) 同一单元改写前后单个 judge 的改判", "(a) Flips of a single judge"))
    V93 = J("93_invariance_v12.json")
    P.invariance_excess(ax[1], V93["slices"]["all"], V93["meta"]["models"], ["M2", "M3", "M4"], ps)
    S.panel_label(ax[1], T("(b) 惰性违反：相对同义改写的增量", "(b) Excess invariance violation"))
    return fig


def fig4():
    f94 = latest_fidelity_json(AN)
    Pt = json.loads(f94.with_name(f94.stem + "_points.json").read_text("utf-8"))["by_mut"]
    B = P.beta_rows(J(f94.name)["by_mut"])
    ps = S.paper_ps()
    p = plt()

    fig = p.figure(figsize=(S.COL_W * 1.13, 2.25))
    gs = fig.add_gridspec(1, 2, wspace=.12)
    axs = [fig.add_subplot(gs[0, 0]), None]
    axs[1] = fig.add_subplot(gs[0, 1], sharey=axs[0])
    for a, mk, lab in zip(axs, ("M1", "M2"), ("(a)", "(b)")):
        P.fidelity_scatter(a, Pt[mk], B[mk], mk, ps)
        S.panel_label(a, f"{lab} {vname(mk)}（{Pt[mk]['n_unit']}）" if S.lang() == "zh" else f"{lab} {vname(mk)}")
        if B[mk]["ident"]:
            a.text(.96, .06, f"$\\hat\\beta={B[mk]['beta']:.2f}$", transform=a.transAxes, ha="right", va="bottom",
                   fontsize=S.BASE_PT - 1, color="#000", zorder=5,
                   bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.8))
    axs[0].set_ylabel(T("judge 面板移动 $\\hat\\delta_L$", "panel shift $\\hat\\delta_L$"))
    p.setp(axs[1].get_yticklabels(), visible=False)
    axs[1].text(.62, .9, "$y=x$", fontsize=S.BASE_PT - 1, color="#666", ha="center")
    return fig


def fig5():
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
    S.legend_below(ax[1], ncol=2, dy=-.2 if S.lang() == "zh" else -.42, fontsize=S.BASE_PT - 1)
    ax[1].set_ylim(-7.2, 2.2)
    S.panel_label(ax[1], T("(b) 一致率之差的分解", "(b) Decomposing the agreement change"))
    return fig


def figC2(*, revised=False):
    X = J("108_ranking_shift.json")["m8"]
    A = J("140_rank_anchor_human.json")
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

    gs2 = gs[1, :].subgridspec(1, 2, wspace=1.05, width_ratios=[1, 1])
    ad, ae = fig.add_subplot(gs2[0, 0]), fig.add_subplot(gs2[0, 1])
    units = A["meta"]["closed_units"]
    blocks = [(T(f"合并（{A['pooled']['n_tasks']}）", f"pooled ({A['pooled']['n_tasks']})"), A["pooled"]["shift"], True)]
    blocks += [(T(f"单元 {i}（{A['main'][u]['n_tasks']}）", f"unit {i} ({A['main'][u]['n_tasks']})"), A["main"][u]["shift"], False)
               for i, u in enumerate(units, 1)]
    if not revised:
        historical = J("arxiv-v1/d2_panel_d.json")["tau_diff"]
        blocks = [(lab, {"diff": {"tau": historical[key]}}, pooled)
                  for (lab, _, pooled), key in zip(blocks, ("pooled", *units), strict=True)]
    P.anchor_diff(ad, blocks, ps, key="tau")
    ad.set_xlabel(T("$\\Delta\\tau$（人 $-$ judge）", "$\\Delta\\tau$ (human $-$ judge)"))
    S.panel_label(ad, T("(d) 名次变化之差", "(d) rank change gap"))
    P.anchor_shift(ae, A["pooled"]["shift"], ps, key="dmean")
    ae.set_xlabel(T("整体平移（pp）", "overall shift (pp)"))
    S.panel_label(ae, T("(e) 整体平移", "(e) overall shift"))
    if S.lang() == "zh":
        _relabel(fig, [("（pp）", "（百分点）"), ("(c) 榜单", "(c) 排名"), ("整体平移", "平均得分平移"), ("（人 $-$ judge）", "（人类 $-$ judge）")])
        _retick(fig, {"人": "人类", "judge 集成": "judge 面板", "人 $-$ judge": "人类 $-$ judge"})
    return fig


def figC3(*, revised=False):
    St = J("136_n8/121_prompt_robustness__universe240.json")["stats"]
    S133 = J("133_prompt_inc_dejitter.json")["stats"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(2, 1, figsize=(S.COL_W, 3.8), gridspec_kw={"hspace": .85, "height_ratios": [1, 1.2]})
    P.prompt_increment(ax[0], S133, ps, kind="own_two")
    S.legend_below(ax[0], ncol=3, dy=-.4)
    S.panel_label(ax[0], T("(a) 写法效应", "(a) Wording effect"))
    P.prompt_eta(ax[1], St, ps, HV + ["all"])
    S.panel_label(ax[1], T("(b) 共享偏差", "(b) Shared deviation" if revised else "(b) Shared bias"))
    return fig


def figB1():
    G = J("104_identifiability.json")["sim"]["grid"]
    ps = S.paper_ps()
    p = plt()
    fig, ax = p.subplots(figsize=(S.COL_W, 2.0))
    P.sim_coverage(ax, G, GRID, ps, colors={"etaJ": "#000000", "Jxi": "#E69F00", "Jev1": "#56B4E9", "tot": "#009E73"},
                   markers={"etaJ": "o", "Jxi": "s", "Jev1": "^", "tot": "D"},
                   ticks=["60", "120", "240", "480", "R=2", "3", "10", "m=2", "3", "9"])
    ax.set_ylim(84, 100); ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel(T("仿真配置：任务数／重复次数 $R$／每项人数 $m$（其余同基线）", "configuration: tasks / repeats $R$ / raters $m$"))
    S.legend_below(ax, ncol=2, dy=-.3, fontsize=S.BASE_PT - 1, handlelength=.8,
                   title=T("数字为 10 个配置合并的覆盖率", "pooled coverage over 10 configs"), title_fontsize=S.BASE_PT - 1)
    return fig


def figVP():
    js = J("97_f11_stats_g1g8.json")["judge"]
    ap = js["attr_pooled"]
    ps = S.paper_ps()
    p = plt()
    fig = p.figure(figsize=(S.COL_W, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=.55, bottom=.3)
    a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    P.vote_pattern_agreement(a0, js, ps)
    a0.set_ylim(50, 102)
    h, l = a0.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, .07), ncol=3, frameon=False, fontsize=S.BASE_PT - 1,
               handlelength=1.4, columnspacing=.8, handletextpad=.4)
    P.vote_pattern_error(a1, ap, ps)
    S.panel_label(a0, T("(a) judge 一致率", "(a) Judge agreement"))
    S.panel_label(a1, T(f"(b) 错误率，比值 {ap['cond_rr']:.2f}", f"(b) Error rate, ratio {ap['cond_rr']:.2f}"))
    return fig


# Printed number, file stem, generator, normalized PDF SHA-256.
FIGURES = (
    ("1", "fig1", fig1, "b522775f24b8637783e19f9c92a44b8025935d6364ed769e3455cc57265a2af4"),
    ("2", "fig4", fig4, "85a1b5a9ae7c25a16242eee6010cb416a3f51f3ba1e483ebd08443cc60ad4b96"),
    ("3", "fig2", fig2, "1d38ab53bc263e162a559900a0987a66ed22b084ef7a14652e128a55d0354657"),
    ("C1", "figB1", figB1, "bd625b0225f182f1096ef15333ff034c6cd926f2c01238aae4150b8cddfa0c27"),
    ("D1", "fig3", fig3, "4ca5f3d39a6a99aafa4c0a2bc1fa271b3d5105f409db59ff4f7a267666e2bffc"),
    ("D2", "figC2", figC2, "f5496450c70d08cbade0584764664849bc07aab90a98d89ef5d61b834e74c266"),
    ("D3", "figC1", figC1, "2173d2467da14c862d436b22932430b863a10dab3645a4c5d0455157d4cde519"),
    ("D4", "fig5", fig5, "4cf9daa48fdc3f92477eb81ec909f0dee6e55d9c4768ca894a2c9e6824c78f75"),
    ("D5", "figVP", figVP, "7c60a9b7b4c37ca65a41d4386c5003587af6194edcbbb948fb2f8c553a181ae4"),
    ("D6", "fig2co", fig2co, "08363bbfb7cc9893d538c023992bf54eaf008bd925f3ef45c11d75dba9e4d5f4"),
    ("D7", "fig2k", fig2k, "79414139c4edd3698df73abecbc41076798b4f705ea7b8a85019130eb8930c0e"),
    ("D8", "figC3", figC3, "a377c9a3a975c70a68a2ef648a41909d9a0e9479b8435a89f4c14f93cdd6ef4c"),
)


REVISED_PDFS = {
    "fig1": "f69641a9d20e85689b88754fca5b92cec44677985a37a77a7d6cd266af813ff0",
    "figC1": "e994d25d9d40b7df02751eac9c7433e0c4d338b46769ca27efc539dcb6b995cc",
    "figC2": "e6d0d50739f5874ee465d24b2af13c1c86e246c88b2369d89c2591b119377120",
    "figC3": "97779d7a78b66e876d72813bdec45db785d2c06af2c3c9feb8d618d9c8472777",
}


def normalized(path):
    raw, count = re.subn(rb"/CreationDate \(D:[^)]*\)", b"/CreationDate", path.read_bytes())
    if count != 1:
        raise ValueError("PDF creation date missing or duplicated")
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v1", "1.1"), default="v1", help="select the paper's figure set")
    parser.add_argument("--list", action="store_true", help="show the printed number and file name")
    parser.add_argument("--verify", action="store_true", help="require matches after masking PDF CreationDate")
    args = parser.parse_args()
    revised = args.version == "1.1"
    if args.list:
        for number, stem, _, _ in FIGURES:
            print(f"{number:4} {stem}_en.pdf")
        return 0
    out = S.REPO / "checks" / f"arxiv-{args.version}"
    print(f"Rendering paper figures for {args.version} into checks/{out.name}/.")
    S.set_lang("en")
    failures = []
    for number, stem, fn, expected in FIGURES:
        S.apply(stem)
        if revised and stem in REVISED_PDFS:
            fig = fn(revised=True)
            expected = REVISED_PDFS[stem]
        else:
            fig = fn()
        _, pdf = S.save(fig, out, stem)
        match = normalized(pdf) == expected
        print(f"{number:4} {pdf.name:20} {'match' if match else 'differs'}")
        if not match:
            failures.append(number)
    if failures:
        print("Different PDF hashes for", ", ".join(failures))
        print("Check input versions, fonts, Matplotlib and timezone. Hashes are specific to the reference layout.")
        return 1 if args.verify else 0
    print(f"{len(FIGURES)} normalized matches in checks/{out.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
