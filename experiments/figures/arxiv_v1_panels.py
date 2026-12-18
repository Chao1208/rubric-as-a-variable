"""2612.22475v1 英文图。Codex /root · 2026-12-17 03:08 上海。仅用于历史版本重现。"""
from __future__ import annotations

from typing import Optional
import numpy as np
from panels import (COERR_Z13_KEYS, DECOMP3_KEYS, DECOMP_COL, DECOMP_KEYS, ELIM3_KEYS, ELIM_SUFFIX,
                    FLOOR_NULL3_KEY, I, KCURVE_FAM_KEYS, KCURVE_KEYS, LAYER_KEYS, PROMPTS, PROMPT_INC_KEYS,
                    PanelStyle, SHARE_KEY, SIM_KEYS, _POFF, _ref_v, _stack, _vsty, agreement_cost, anchor_diff,
                    anchor_shift, beta_rows, dflip_strip, ensemble_floor, fidelity_scatter, invariance_excess,
                    leaderboard_flips, prompt_eta, ranking_contrast)


def four_layers(ax, st: dict, versions: list, ps: PanelStyle, *, share_label: bool = True, width: float = .62,
                names: Optional[dict] = None, hatches: Optional[dict] = None, headroom: bool = True) -> None:
    names = {"ev1": ps.T("重跑抖动 $e_{v1}$", "run-to-run $e_{v1}$"), "mu2": ps.T("整体偏差 $\\mu^2$", "global $\\mu^2$"),
             "eta": ps.T("共享偏差 $\\sigma^2_\\eta$", "shared $\\sigma^2_\\eta$"),
             "xi": ps.T("特有偏差 $\\sigma^2_\\xi$", "own $\\sigma^2_\\xi$"), **(names or {})}
    hatches = {"xi": "////"} if hatches is None else hatches
    x = np.arange(len(versions))
    parts = [(np.array([st[f"{k}|{v}"]["est"] for v in versions]) * 100, ps.lc[c], names[c], hatches.get(c, ""))
             for k, c in LAYER_KEYS]
    bp, bn = _stack(ax, x, parts, ps, width)
    if share_label:
        for i, v in enumerate(versions):
            ax.text(i, bp[i] + .12, f"{st[f'{SHARE_KEY}|{v}']['est']:.0%}", ha="center", va="bottom", fontsize=ps.fs)
    if ps.T("zh", "en") == "en":
        ax.set_xticks(x, [ps.lab(v) for v in versions], rotation=25, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(x, [ps.lab(v) for v in versions])
    ax.set_ylabel(ps.T("$E(y_j-q)^2$（×10$^{-2}$）", "$E(y_j-q)^2$ (×10$^{-2}$)"))
    if headroom:
        ax.set_ylim(min(0, bn.min() * 1.15), max(bp) * 1.15)


def agreement_decomp(ax, st: dict, versions: list, ps: PanelStyle, *, colors: Optional[dict] = None,
                     hatches: Optional[dict] = None, names: Optional[dict] = None, total_ci: bool = True, width: float = .58) -> None:
    names = {"dclarity": ps.T("人类清晰度", "human clarity"), "dhnoise": ps.T("人类多数票抽样", "human-majority sampling"),
             "down": ps.T("judge 自身偏差", "judge's own bias"), "dA": ps.T("合计（原始一致率之差）", "total"), **(names or {})}
    colors = colors or {"dclarity": "#2171b5", "dhnoise": "#9ecae1", "down": "#882255"}
    hatches = hatches if hatches is not None else {"dhnoise": "////"}
    xs = np.arange(len(versions))
    parts = [(np.array([st[f"{k}|{v}"]["est"] for v in versions]) * 100, colors[k], names[k], hatches.get(k, ""))
             for k in DECOMP_KEYS]
    _stack(ax, xs, parts, ps, width)
    lab = names["dA"]
    if total_ci:
        ps.errbar(ax, xs + .38, [st[f"dA|{v}"] for v in versions], 100, "#000", "D", lab, ps.ms * .8, horiz=False)
    else:
        ax.plot(xs, [st[f"dA|{v}"]["est"] * 100 for v in versions], "D", color="#111", label=lab)
    ax.axhline(0, color=ps.ref, lw=.6)
    if ps.T("zh", "en") == "en":
        ax.set_xticks(xs, [ps.lab(v) for v in versions], rotation=25, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(xs, [ps.lab(v) for v in versions])
    ax.set_ylabel(ps.T("百分点", "pp"))


def prompt_increment(ax, st: dict, ps: PanelStyle, versions=("M1", "M2", "M3", "M4"), *, off: Optional[dict] = None,
                     kind: str = "naive") -> None:
    off = off or _POFF
    key = PROMPT_INC_KEYS[kind]
    yy = np.arange(len(versions))[::-1]
    for p in PROMPTS:
        ps.errbar(ax, yy + off[p], [st[key.format(p=p, k=k)] for k in versions], 100, ps.pc[p], ps.pm[p], ps.lab(p), ps.ms)
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(k) for k in versions])
    ax.set_xlabel(ps.T("改判增量（相对同义改写，两侧扣抖动，百分点）", "excess flips over paraphrase (pp)")
                  if kind == "own_two" else ps.T("改判率相对同义改写的增量（百分点）", "flip increment vs. paraphrase (pp)"))


def sim_coverage(ax, grid: dict, configs: list, ps: PanelStyle, *, colors: dict, markers: dict, ticks: list,
                 seps=(3.5, 6.5)) -> None:
    names = {"etaJ": ps.T("共享偏差 $\\sigma^2_\\eta$", "shared $\\sigma^2_\\eta$"), "Jxi": ps.T("特有偏差 $\\sigma^2_\\xi$", "own $\\sigma^2_\\xi$"),
             "Jev1": ps.T("重跑抖动 $e_1$", "run-to-run $e_1$"), "tot": ps.T("总误差", "total error")}
    xs = np.arange(len(configs))
    nmc = grid[configs[0]]["etaJ"]["n"]
    se = np.sqrt(.95 * .05 / nmc) * 100
    ax.axhspan(95 - 1.96 * se, 95 + 1.96 * se, color="#eeeeee", lw=0, zorder=0)
    ax.axhline(95, color=ps.ref, lw=ps.lw, ls="--", zorder=1)
    for j, k in enumerate(SIM_KEYS):
        cv = [grid[nm][k]["cover"] * 100 for nm in configs]
        pc = I.pooled_coverage([grid[nm][k]["cover"] for nm in configs], [grid[nm][k]["n"] for nm in configs])
        ax.plot(xs + (j - 1.5) * .1, cv, markers[k], color=colors[k], ms=ps.ms * .85, label=f"{names[k]}  {pc['cover']:.1%}")
    ax.set_xticks(xs, ticks)
    for b in seps:
        ax.axvline(b, color=ps.ref, lw=.4, ls=":")
    ax.set_ylabel(ps.T("实际覆盖率（%）", "coverage (%)"))


def floor_decomp(ax, st: dict, versions: list, ps: PanelStyle, *, s: str = "all", height: float = .58,
                 st3: Optional[dict] = None) -> None:
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        g = {k: st[t.format(s=s, v=v)] for k, t in DECOMP3_KEYS.items()}
        f, c, x = g["floor"]["est"] * 100, g["cov"]["est"] * 100, g["cross"]["est"] * 100
        first = i == 0
        ax.barh(yy[i], f, height=height, color=DECOMP_COL["floor"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("样本多数地板", "sample-majority floor") if first else None)
        ax.barh(yy[i], c, left=f, height=height, color=DECOMP_COL["cov"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("同错协方差（相对多数）", "error cov.") if first else None)
        ax.barh(yy[i], x, height=height, color=DECOMP_COL["cross"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("交叉项", "cross term") if first else None)
        ax.plot((g["floor"]["est"] + g["cov0"]["est"]) * 100, yy[i], "|", color="#000", ms=9, mew=1.4, zorder=5,
                label=ps.T("地板 + 零点 I 下的同错协方差", "floor + null-I error cov.") if first else None)
        if st3 is not None:
            if s != "all":
                raise ValueError("FLOOR_NULL3_KEY 只对全部项")
            ax.plot((g["floor"]["est"] + st3[FLOOR_NULL3_KEY.format(v=v)]["est"]) * 100, yy[i], "|", color="#CC3311",
                    ms=9, mew=1.4, zorder=5,
                    label=ps.T("地板 + 零点 III 下的同错协方差", "floor + null-III error cov.") if first else None)
        col, mk = _vsty(ps, v)
        ps.errbar(ax, [yy[i]], [g["eta"]], 100, col, mk, ps.T("$\\hat\\sigma^2_\\eta$（三项之和）", "$\\hat\\sigma^2_\\eta$ (sum)")
                  if first else None, ps.ms, mfc="white")
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("×10$^{-2}$", "×10$^{-2}$"))


def majority_elimination3(ax, st: dict, versions: list, ps: PanelStyle, *, s: str = "unan", gap: float = .17,
                          obs_col: Optional[dict] = None) -> None:
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        k = ELIM_SUFFIX.get(v, v)
        col, mk = _vsty(ps, v)
        col = (obs_col or {}).get(v, col)
        first = i == 0
        ps.errbar(ax, [yy[i] + gap], [st[ELIM3_KEYS["obs"].format(s=s, k=k)]], 100, col, mk,
                  ps.T("实测", "observed") if first else None, ps.ms)
        ps.errbar(ax, [yy[i] - gap], [st[ELIM3_KEYS["n3"].format(s=s, k=k)]], 100, "#000000", "o",
                  ps.T("条件独立面板的预期（零点 III）", "expected, cond.-indep. panel (null III)") if first else None,
                  ps.ms * .9, mfc="white")
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlim(-5, 105)
    ax.set_xlabel(ps.T("消除比例（%）", "eliminated (%)"))


def coerror_null3(ax, st: dict, versions: list, ps: PanelStyle, *, ticks=(.3, 1, 3, 10), gap: float = .17,
                  obs_col: Optional[dict] = None, ref_col: str = "#7f7f7f") -> None:
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        col, mk = _vsty(ps, v)
        col = (obs_col or {}).get(v, col)
        first = i == 0
        ps.errbar(ax, [yy[i] + gap], [st[COERR_Z13_KEYS["n3"].format(v=v)]], 1, col, mk,
                  ps.T("相对零点 III", "vs null III") if first else None, ps.ms)
        ps.errbar(ax, [yy[i] - gap], [st[COERR_Z13_KEYS["n1"].format(v=v)]], 1, ref_col, "s",
                  ps.T("相对零点 I", "vs null I") if first else None, ps.ms * .85, mfc="white")
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * .6, max(ticks) * 1.2)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("同错 / 零点（倍）", "co-error / null (×)"))


def kcurve(ax, st: dict, ps: PanelStyle, *, s: str = "unan", k: str = "pool", Ks=(1, 3, 5, 7, 9),
           fam: Optional[dict] = None, off: float = .12, fams=("lapse", "coin")) -> None:
    xs = np.asarray(Ks, float)
    for t, col, mk, dx, mfc, lab in (("obs", "#882255", "o", -off, None, ps.T("实测", "observed")),
                                     ("n3", "#000000", "D", off, "white", ps.T("零点 III", "null III"))):
        rs = [st[KCURVE_KEYS[t].format(s=s, k=k, K=K)] for K in Ks]
        ax.plot(xs + dx, [r["est"] * 100 for r in rs], "-", color=col, lw=.6, zorder=1)
        ps.errbar(ax, list(xs + dx), rs, 100, col, mk, lab, ps.ms * (1 if t == "obs" else .85), horiz=False, mfc=mfc)
    if fam is not None:
        for f, col, ls, lab in (("lapse", "#EE7733", "--", ps.T("独立失误族", "lapse family")),
                                ("coin", "#9d9d9d", ":", ps.T("硬币带族", "coin-band family"))):
            if f not in fams:
                continue
            ax.plot(xs, [fam[KCURVE_FAM_KEYS[f].format(s=s, k=k, K=K)] * 100 for K in Ks], ls, color=col, lw=.9, label=lab)
    ax.axhline(st[KCURVE_KEYS["dinf"].format(s=s, k=k)]["est"] * 100, color="#333333", lw=.6, ls="-.",
               label="$D_\\infty$", zorder=0)
    ax.set_xticks(list(Ks))
    ax.set_xlim(min(Ks) - .6, max(Ks) + .6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(ps.T("多数票的 judge 数 $K$", "judges in the majority vote $K$"))


VOTE_KEYS = [("5/5", "5:0"), ("4/5", "4:1"), ("3/5", "3:2")]


def vote_pattern_agreement(ax, js: dict, ps: PanelStyle, *, judge_lines: bool = True) -> None:
    x = np.arange(len(VOTE_KEYS))
    if judge_lines:
        for md, d in js["by_consensus_judge"].items():
            ax.plot(x, [d[k] * 100 for k, _ in VOTE_KEYS], color="#bdbdbd", lw=.5, zorder=1)
        ax.plot([], [], color="#bdbdbd", lw=.5, label=ps.T("逐 judge", "each judge"))
    ax.plot(x, [js["single_baseline"][k] * 100 for k, _ in VOTE_KEYS], ls="--", color=ps.ref, marker="s",
            ms=ps.ms * .8, mfc="white", lw=ps.lw, label=ps.T("随机一名标注员", "one random annotator"), zorder=2)
    rs = [js["by_consensus"][k] for k, _ in VOTE_KEYS]
    ps.errbar(ax, x, rs, 100, "#000000", "o", ps.T("9 个 judge 合并", "9 judges pooled"), ps.ms, horiz=False)
    for i, r_ in enumerate(rs):
        ax.annotate(f"{r_['est'] * 100:.1f}", (x[i], r_["est"] * 100), xytext=(5, 2), textcoords="offset points",
                    fontsize=ps.fs, va="bottom")
    ax.set_xticks(x, [lab for _, lab in VOTE_KEYS])
    ax.set_xlim(-.4, len(VOTE_KEYS) - .6)
    ax.set_xlabel(ps.T("人类票型", "human vote pattern"))
    ax.set_ylabel(ps.T("与人类多数票一致（%）", "agreement with majority (%)"))


def vote_pattern_error(ax, ap: dict, ps: PanelStyle) -> None:
    est = np.array([ap["cond_err_in"], ap["cond_err_out"]]) * 100
    ci = np.array([ap["ci_err_in"], ap["ci_err_out"]]) * 100
    arm = np.clip([est - ci[:, 0], ci[:, 1] - est], 0, None)
    ax.bar([0, 1], est, width=.55, color=["#d9d9d9", "#6f6f6f"], edgecolor=ps.bar_ec, lw=.4,
           yerr=arm, capsize=2, error_kw={"lw": .9})
    for i in range(2):
        ax.text(i, ci[i, 1] + .6, f"{est[i]:.2f}", ha="center", fontsize=ps.fs)
    ax.set_xticks([0, 1], ["5:0", ps.T("4:1、3:2", "4:1, 3:2")])
    ax.set_xlabel(ps.T("人类票型", "human vote pattern"))
    ax.set_xlim(-.6, 1.6)
    ax.set_ylim(0, max(ci[:, 1]) * 1.18)
    ax.set_ylabel(ps.T("judge 错误率（%）", "judge error rate (%)"))
