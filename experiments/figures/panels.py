"""论文图与实验报告图共用的面板函数（同一问题只有一个绘图实现）。

撰写者：develop agent（绘图统一与 F3.5 第 2 遍）　时间：2026-10-19 12:05
工单：openspec/changes/paper-rewrite/figures-unify-and-f35-pass2.md（B）

约定
----
- 每个面板一个纯函数 `f(ax, <json 字典>, ps, ...) -> None`：只按键读 compute 阶段已落盘的统计量，不重算；
  取哪个键由函数决定（调用方不能换键——图 2 曾把共享占比误取成 Jshtot，统一后键只在这里出现一次）。
- 样式（配色、标记、字号、显示名、语言）全部由 `ps`（`PanelStyle`）给出：论文用 `style.paper_ps()`，
  实验报告用 `style.report_ps()`；面板标题、图例位置、坐标范围由调用方决定。
- 误差棒一律 `ps.errbar`（= 98_three_layer.errbar 的同一实现）。
- 图上数值标注的格式写在函数里（如共享占比 `f"{x:.0%}"`），单测 `tests/test_figures_panels.py` 断言其与输入字段一致。

面板 → 调用方
    four_layers / ensemble_floor      论文图 2(a)(b)；100_four_layer 图"四层总览"(a)、"合议"(a)
    dflip_strip                       论文图 3(a)
    invariance_excess                 论文图 3(b)；102_judge_instability 第 8 节图 (a)
    fidelity_scatter / beta_intervals 论文图 4
    agreement_cost                    论文图 5(a)
    agreement_decomp                  论文图 5(b)；98_three_layer 图"分解"(b)
    ranking_contrast                  论文图 6(a)(b)；108_ranking_shift 图"主检验"
    leaderboard_flips                 论文图 6(c)
    anchor_diff / anchor_shift        论文 v1.1 附图 C2(d)(e)（140 人类锚点：人 − judge 的 Δτ 合并与逐闭合单元、合并后的整体平移）
    self_vs_other                     论文图 7(a)；102_judge_instability 图 1(b)
    reference_groups_eta              论文图 7(b)；118_m0_human 图"三组人"(a)
    prompt_increment / prompt_eta     论文图 8(a)(b)；121_prompt_robustness 图 1(b)、图 5(a)（v0.6 论文图 8(a) 用 kind="own_two"，读 133）
    sim_coverage                      论文附图 B1
    hb_signals                        论文附图 C1；116_hb_audit 图"零人工信号"(a)(b)
    binarization_floor / coerror_ratio 论文 v0.5 图 2(b)(c)（122_binarization_floor）
    floor_three / coerror_ratio3      论文 v0.6 图 2(b)(c)（132 三种地板、131 三种零模型；数学家审阅 B1 / M1）
    floor_decomp / majority_elimination / coerror_null
                                      论文 v0.7 图 2(b)(c)（135 地板分解、134 多数票消除比例与 N1 零点；数学家复审 NB1 / NM1）；
                                      v0.8 起图 2(b) 仍用 floor_decomp，(c) 改用下一行
    majority_elimination3 / coerror_null3
                                      论文 v0.8 图 2(c)（137：全票项消除比例 实测 vs 零点 III；同错倍数 零点 I 与 III 并报；
                                      第三轮复审 TB1 / TM2；F1.1.2 技术版第 13 节图 (c)(d) 的论文版）
    kcurve                            论文 v0.9 图 2(e)（138 K 曲线：D_K 实测 vs 零点 III，K = 1–9，另两族点估计；第四轮复审 UM1）；
                                      v0.9 floor_decomp 加 st3 参数，图 2(b) 并画零点 III 竖线（138 cov0_n3，u7）
    summary_cells / operator_summary  论文图 9（算子 × 因变量汇总；v0.5 新增，v0.6 第 3 栏改为全票项扣 EB 地板，
                                      v0.7 改为全票项超出 σ²_η = 0 零点，v0.8 改为超出零点 III：137 exu_n3）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from lib import formulas as F  # noqa: E402
from lib import identifiability as I  # noqa: E402


@dataclass
class PanelStyle:
    """面板样式。lab(v) 为版本 / 提示的显示名，lab_code(v) 带 M 编号；T(zh, en) 选语言。"""
    errbar: Callable
    lab: Callable[[str], str]
    lab_code: Callable[[str], str]
    T: Callable[[str, str], str]
    vc: dict
    vm: dict
    pc: dict
    pm: dict
    lc: dict
    hc: dict
    jc: dict = field(default_factory=dict)        # 逐 judge 配色（缺省灰）
    jl: dict = field(default_factory=dict)        # 逐 judge 显示名（图例）
    ref: str = "#9d9d9d"
    ms: float = 3.5                               # 标记大小
    fs: float = 6.7                               # 图内数值标注字号
    lw: float = .7                                # 参照线线宽
    bar_ec: str = "#333333"                       # 条形描边

    def jcol(self, j: str) -> str:
        return self.jc.get(j, "#7f7f7f")


def _ref_v(ax, ps: PanelStyle, x, **kw):
    ax.axvline(x, color=ps.ref, lw=ps.lw, zorder=0, **kw)


def _ref_h(ax, ps: PanelStyle, y, **kw):
    ax.axhline(y, color=ps.ref, lw=ps.lw, zorder=0, **kw)


def _stack(ax, xs, parts, ps: PanelStyle, width: float):
    """正负分开堆叠；parts = [(值数组 ×100, 颜色, 图例, 斜线)] → 返回 (正向顶, 负向底)。"""
    bp, bn = np.zeros(len(xs)), np.zeros(len(xs))
    for v_, col, lab, h in parts:
        pos, neg = np.clip(v_, 0, None), np.clip(v_, None, 0)
        ax.bar(xs, pos, bottom=bp, color=col, width=width, label=lab, edgecolor=ps.bar_ec, lw=.4, hatch=h)
        ax.bar(xs, neg, bottom=bn, color=col, width=width, edgecolor=ps.bar_ec, lw=.4, hatch=h)
        bp, bn = bp + pos, bn + neg
    return bp, bn


# ---------------------------------------------------------------- 图 2 四层分解（100_four_layer）
#: 四层的键：主估计（ev1、σ²_ξ 在重抽中现估；点估计与固定口径 Jev1 / Jxi 相同）
LAYER_KEYS = [("Jev1rs", "ev1"), ("Jmu2", "mu2"), ("etaJ", "eta"), ("Jxirs", "xi")]
#: 条上的共享占比 = 式 (4) s_η = σ²_η / (Var(d) − h̄)，不含 μ²（Jshtot 的分母含 μ²，不是 s_η）
SHARE_KEY = "Jshev"


def four_layers(ax, st: dict, versions: list, ps: PanelStyle, *, share_label: bool = True, width: float = .62,
                names: Optional[dict] = None, hatches: Optional[dict] = None, headroom: bool = True) -> None:
    """单次判定 E(y − q)² 的四层堆叠条（×10⁻²）；share_label 时条上写 s_η（键 `Jshev`）；headroom 时纵轴上留 15% 给标注。
    names / hatches 按层（ev1 / mu2 / eta / xi）覆盖图例文字与斜线（缺省特有偏差加斜线，灰度下与抖动区分）。"""
    names = {"ev1": ps.T("重跑抖动 $e_{v1}$", "jitter $e_{v1}$"), "mu2": ps.T("整体偏差 $\\mu^2$", "global $\\mu^2$"),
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
    ax.set_xticks(x, [ps.lab(v) for v in versions])
    ax.set_ylabel(ps.T("$E(y_j-q)^2$（×10$^{-2}$）", "$E(y_j-q)^2$ (×10$^{-2}$)"))
    if headroom:
        ax.set_ylim(min(0, bn.min() * 1.15), max(bp) * 1.15)


def ensemble_floor(ax, st: dict, versions: list, ps: PanelStyle, *, ks=range(1, 10), kmax: float = 30, kk=None,
                   hollow: bool = True) -> None:
    """K 个 judge 平均的 MSE：点 = 实测（`ensM`），线 = 式 (5) 预测（`formulas.ensemble_mse_pred`，
    实线 ≤ 实测最大 K、虚线外推），点线 = 地板 σ²_η（`etaJ`）。kk 为预测曲线的取样点（缺省 1..kmax 对数等距）。"""
    ks = np.asarray(list(ks))
    kk = np.geomspace(1, kmax, 200) if kk is None else np.asarray(kk, float)
    k9 = ks.max()
    for v in versions:
        y_ = np.array([st[f"ensM|{v}|{k}"]["est"] for k in ks]) * 100
        pred = F.ensemble_mse_pred(st[f"etaJ|{v}"]["est"], st[f"Jxirs|{v}"]["est"], st[f"Jev1rs|{v}"]["est"], kk) * 100
        ax.plot(kk[kk <= k9], pred[kk <= k9], "-", color=ps.vc[v], lw=.9)
        ax.plot(kk[kk >= k9], pred[kk >= k9], "--", color=ps.vc[v], lw=.8)
        ax.axhline(st[f"etaJ|{v}"]["est"] * 100, color=ps.vc[v], lw=.6, ls=":")
        ax.plot(ks, y_, ps.vm[v], color=ps.vc[v], ms=ps.ms * .85, mfc="white" if hollow else ps.vc[v], mew=.8,
                label=ps.lab(v), zorder=3)
    ax.set_xscale("log")
    tk = [t for t in (1, 2, 3, 5, 9, 15, 30) if t <= kmax]
    ax.set_xticks(tk, [str(t) for t in tk])
    ax.minorticks_off()
    ax.set_xlabel(ps.T(f"参与平均的 judge 数 $K$（{k9} 以上为式 (5) 外推）", f"number of judges $K$ (beyond {k9}: extrapolation)"))
    ax.set_ylabel(ps.T("面板 MSE（×10$^{-2}$）", "panel MSE (×10$^{-2}$)"))
    ax.set_ylim(0, None)
# ---------------------------------------------------------------- 图 3 惰性（102 / 93）
def dflip_strip(ax, st: dict, nj: int, versions: list, ps: PanelStyle) -> None:
    """单个 judge 的净翻转 Δflip（102：面板 `pr_dflip|v` 点 + CI，逐 judge `dflip|j|v` 竖线），同义改写处画虚线。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        pts = np.array([st[f"dflip|{j}|{v}"]["est"] for j in range(nj)]) * 100
        ax.plot(pts, np.full(nj, yy[i] - .22), "|", color="#7f7f7f", ms=4, mew=.7,
                label=ps.T("单个 judge", "each judge") if i == 0 else None)
        ps.errbar(ax, [yy[i] + .08], [st[f"pr_dflip|{v}"]], 100, ps.vc[v] if v != "M0" else "#000000",
                  ps.vm[v], ps.T(f"{nj} 个 judge 平均", f"{nj}-judge mean") if i == 0 else None, ps.ms)
    _ref_v(ax, ps, 0)
    if "M0" in versions:
        m0 = st["pr_dflip|M0"]["est"] * 100
        ax.axvline(m0, color="#000000", lw=.6, ls="--", zorder=0)
        ax.text(m0 + .15, yy[0] + .5, ps.T("同义改写", "paraphrase"), fontsize=ps.fs, va="center")
    ax.set_yticks(yy, [ps.lab_code(v) for v in versions])
    ax.set_ylim(-.7, len(versions) - .3)
    ax.set_xlabel(ps.T("净翻转 $\\Delta$flip = 改判率 $-$ 重跑不一致率（百分点）", "net flip $\\Delta$flip (pp)"))


def _r93(a: dict) -> dict:
    """93 的 agg（mean / ci_lo / ci_hi）→ {est, ci}。"""
    return {"est": a["mean"], "ci": [a["ci_lo"], a["ci_hi"]]}


def invariance_excess(ax, slice_: dict, models: list, kv: list, ps: PanelStyle, *, judge_ticks: bool = True,
                      v0_row: bool = False) -> None:
    """V̂_k − V̂₀（93 `slices.all`：面板 `by_mut[k].diff`，逐 judge `by_model[m][k].diff` 竖线）。
    v0_row 时另画 V̂_k 本身（`by_mut[k].v`，含 M0 行 = V̂₀），即 102 第 8 节图 (a) 的口径。"""
    rows = (["M0"] + kv) if v0_row else kv
    yy = np.arange(len(rows))[::-1]
    pos = {k: yy[i] for i, k in enumerate(rows)}
    if v0_row:
        ps.errbar(ax, yy + .12, [_r93(slice_["by_mut"][k]["v"]) for k in rows], 100, "#333333", "D",
                  ps.T("$\\hat V_k$（M0 行 = $\\hat V_0$）", "$\\hat V_k$ (row M0 = $\\hat V_0$)"), ps.ms)
    for i, k in enumerate(kv):
        if judge_ticks:
            pts = np.array([slice_["by_model"][m][k]["diff"]["mean"] for m in models]) * 100
            ax.plot(pts, np.full(len(pts), pos[k] - .22), "|", color="#7f7f7f", ms=4, mew=.7)
        ps.errbar(ax, [pos[k] + (-.12 if v0_row else .08)], [_r93(slice_["by_mut"][k]["diff"])], 100, ps.vc[k], ps.vm[k],
                  (ps.T("$\\hat V_k-\\hat V_0$（同一 judge × 单元逐条相减）", "$\\hat V_k-\\hat V_0$") if v0_row and i == 0 else None), ps.ms)
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab_code(v) for v in rows])
    ax.set_ylim(-.7, len(rows) - .3)
    ax.set_xlabel(ps.T("$\\hat V_k-\\hat V_0$（×10$^{-2}$）", "$\\hat V_k-\\hat V_0$ (×10$^{-2}$)"))


# ---------------------------------------------------------------- 图 4 敏感性（94）
def beta_rows(by_mut: dict, mks=("M1", "M2")) -> dict:
    """β 的区间读数，取自 94 主产出 `by_mut`：Frisch（全部单元）、Fieller ∩ C 的符号（unpooled）、β̂、ω̄、可识别性。"""
    out = {}
    for mk in mks:
        e = by_mut[mk]
        out[mk] = {"frisch": (e["frisch_lo_all"], e["frisch_hi_all"]), "beta": e["beta"],
                   "fs": e["fieller_sign"]["unpooled"]["pieces"], "omega": e["omega_mean"],
                   "ident": e["identifiable"], "n": e["n_unit"]}
    return out


def fidelity_scatter(ax, pts: dict, br: dict, mk: str, ps: PanelStyle, *, lim: float = 1.05) -> None:
    """同人配对单元的 δ̂_J 对 δ̂_H（94 --export-points：dh / dj / n / mean_dh / mean_dj），y = x 参照；
    可识别时叠 β̂ 线（ω̄ + β̂ x，取自 `beta_rows`）。"""
    dh, dj, n = (np.array(pts[k]) for k in ("dh", "dj", "n"))
    ax.scatter(dh, dj, s=2 + 1.6 * n, color=ps.vc[mk], alpha=.35, lw=0, zorder=2)
    ax.plot([-lim, lim], [-lim, lim], color=ps.ref, lw=ps.lw, zorder=1)
    ax.axhline(0, color=ps.ref, lw=.4, zorder=0); ax.axvline(0, color=ps.ref, lw=.4, zorder=0)
    ax.plot(pts["mean_dh"], pts["mean_dj"], "X", color="#000", ms=5, mew=.4, mec="white", zorder=4)
    if br["ident"]:
        xx = np.array([-lim, lim])
        ax.plot(xx, br["omega"] + br["beta"] * xx, "-", color="#000", lw=.9, zorder=3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel(ps.T("人类移动 $\\hat\\delta_H$", "human shift $\\hat\\delta_H$"))


def beta_intervals(ax, br: dict, ps: PanelStyle, mks=("M1", "M2"), *, hi_cap: float = 3.2) -> None:
    """β 的 Frisch 区间（彩色粗条）、Fieller ∩ C 的符号（黑细线，无界端画箭头）、β̂（空心圆），β = 1 参照。"""
    lab_b = True                                             # v1.1：两个算子都可识别时 β̂ 图例只标一次
    for i, mk in enumerate(mks):
        y = len(mks) - 1 - i
        lo, hi = br[mk]["frisch"]
        ax.plot([lo, hi], [y + .15, y + .15], "-", color=ps.vc[mk], lw=3.2, solid_capstyle="butt")
        if i == 0:                                           # 图例用灰色代表"彩色粗条"，不暗示只属于 M1
            ax.plot([], [], "-", color="#9d9d9d", lw=3.2, solid_capstyle="butt", label=ps.T("Frisch 区间", "Frisch interval"))
        for a_, b_ in br[mk]["fs"]:
            b2 = hi_cap if b_ is None else b_
            ax.plot([a_, b2], [y - .15, y - .15], "-", color="#000", lw=1.1,
                    label=ps.T("Fieller 集 ∩ $C$ 的符号", "Fieller ∩ sign of $C$") if i == 0 else None)
            if b_ is None:
                ax.annotate("", xy=(hi_cap + .12, y - .15), xytext=(hi_cap - .05, y - .15),
                            arrowprops=dict(arrowstyle="-|>", lw=.8, color="#000", mutation_scale=6))
        if br[mk]["beta"] is not None:
            ax.plot(br[mk]["beta"], y - .15, "o", color="#000", mfc="white", ms=4, zorder=3, label="$\\hat\\beta$" if lab_b else None)
            lab_b = False
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_yticks(list(range(len(mks)))[::-1], [ps.lab(m) for m in mks])
    ax.set_ylim(-.55, len(mks) - .45); ax.set_xlim(0, hi_cap + .3)
    ax.set_xlabel(ps.T("跟随系数 $\\beta$（$\\beta=1$：与人类等幅）", "following coefficient $\\beta$"))
# ---------------------------------------------------------------- 图 5 价目表（46 / 97 / 98）
def agreement_cost(ax, e46: dict, unan: dict, versions: list, ps: PanelStyle) -> None:
    """一致率代价 AME（46 `primary.mutation_effects` 的 ame_pp / ame_ci_pp，按 mutation 索引）与人类 5/5 全票占比之差
    （97 `human.unan_diff_vs_gold`）。"""
    yy = np.arange(len(versions))[::-1]
    for i, k in enumerate(versions):
        ame = {"est": e46[k]["ame_pp"] / 100, "ci": [c / 100 for c in e46[k]["ame_ci_pp"]]}
        ps.errbar(ax, [yy[i] + .13], [ame], 100, ps.vc[k], ps.vm[k], ps.T("一致率代价 AME", "AME") if i == 0 else None, ps.ms)
        ps.errbar(ax, [yy[i] - .17], [unan[k]], 100, "#7f7f7f", "o",
                  ps.T("人类全票占比之差", "Δ human 5/5 share") if i == 0 else None, ps.ms * .8, mfc="white")
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab_code(k) for k in versions])
    ax.set_xlabel(ps.T("相对金标准（百分点）", "vs. gold (pp)"))


#: 一致率之差 ΔA_k = 人类清晰度 + 人类多数票抽样 + judge 自身偏差（98 的三项，和 = dA）
DECOMP_KEYS = ["dclarity", "dhnoise", "down"]


def agreement_decomp(ax, st: dict, versions: list, ps: PanelStyle, *, colors: Optional[dict] = None,
                     hatches: Optional[dict] = None, names: Optional[dict] = None, total_ci: bool = True, width: float = .58) -> None:
    """ΔA_k 的三项分解堆叠条（98 `dclarity|k` / `dhnoise|k` / `down|k`）+ 合计 `dA|k`（菱形；total_ci 时带 95% CI）。
    names 可覆盖三项与合计（键 "dA"）的图例文字。"""
    names = {"dclarity": ps.T("人类清晰度", "human clarity"), "dhnoise": ps.T("人类多数票抽样", "human-majority sampling"),
             "down": ps.T("judge 自身偏差", "judge's own bias"), "dA": ps.T("合计（原始一致率之差）", "total"), **(names or {})}
    colors = colors or {"dclarity": "#2171b5", "dhnoise": "#9ecae1", "down": "#882255"}   # = style.DC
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
    ax.set_xticks(xs, [ps.lab(v) for v in versions])
    ax.set_ylabel(ps.T("百分点", "pp"))


# ---------------------------------------------------------------- 图 6 下游排名（108 m8）
def ranking_contrast(ax, x: dict, stat: str, versions: list, ps: PanelStyle, *, judges=("mean",), holm_fill: bool = True,
                     spread: float = .14) -> None:
    """相对同义改写的增量 E(Mk) − E(M0)（108 `m8.contrast[v|stat|j].delta`；j = "mean" 为 4 judge 集成）。
    holm_fill：集成点按 `m8.holm[v|stat]` < .05 实心、否则空心。多个 judge 时纵向错开 spread。"""
    yy = np.arange(len(versions))[::-1]
    nj = len(judges)
    for c, j in enumerate(judges):
        mean = j == "mean"
        dy = (c - (nj - 1) / 2) * spread if nj > 1 else 0
        first = True
        for i, v in enumerate(versions):
            r = x["contrast"].get(f"{v}|{stat}|{j}")
            if not r:
                continue
            if nj == 1:                                       # 只画集成：颜色 / 标记随版本
                col, mk = ps.vc[v], ps.vm[v]
            else:                                             # 逐 judge + 集成：颜色随 judge
                col, mk = ps.jcol(j), ("s" if mean else "o")
            sig = x["holm"][f"{v}|{stat}"] < .05
            hollow = holm_fill and mean and not sig
            ps.errbar(ax, [yy[i] + dy], [r["delta"]], 100, col, mk, ps.jl.get(j) if (first and nj > 1) else None,
                      ps.ms * (1 if mean else .65), mfc="white" if hollow else None)
            first = False
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_xlabel(ps.T("增量（pp）", "increment (pp)"))


def leaderboard_flips(ax, x: dict, versions: list, ps: PanelStyle, *, n_pairs: int = 28) -> None:
    """榜单层面 28 对中胜负改变的对数：改写（`versions[v|swap|mean].lb.flip_test`）vs 原样重判（`flip_noise`）；
    灰带 = 金标准下换一个 judge 的范围（`cross_judge[*].flip`）。"""
    yy = np.arange(len(versions))[::-1]
    cj = [round(v["flip"] * n_pairs) for v in x["cross_judge"].values()]
    ax.axvspan(min(cj) - .15, max(cj) + .15, color="#e6e6e6", zorder=0, lw=0)
    ax.text((min(cj) + max(cj)) / 2, len(versions) - .45, ps.T("换 judge", "other judge"), ha="center", fontsize=ps.fs, color="#555")
    for i, k in enumerate(versions):
        lb = x["versions"][f"{k}|swap|mean"]["lb"]
        t_, n_ = round(lb["flip_test"]["est"] * n_pairs), round(lb["flip_noise"]["est"] * n_pairs)
        ax.plot(n_, yy[i] - .14, "o", color="#7f7f7f", mfc="white", ms=ps.ms * .9, label=ps.T("原样重判", "re-judge") if i == 0 else None)
        ax.plot(t_, yy[i] + .14, ps.vm[k], color=ps.vc[k], ms=ps.ms, label=ps.T("改写", "rewrite") if i == 0 else None)
    ax.set_xlim(-.6, 3.6); ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel(ps.T(f"改变对数／{n_pairs}", f"pairs / {n_pairs}"))
    ax.set_ylim(-.6, len(versions) - .1)


# ---------------------------------------------------------------- 附图 C2(d)(e) 人类锚点（140，F3.7）
# 撰写者：develop agent（论文 v1.1）　时间：2026-10-21 22:05
#: 人类锚点的排名统计量（140 `pooled/main[u].shift[who][key]`，`ranking.anchor_rank_shift` 的产出）
ANCHOR_KEYS = ("tau", "sd", "dmean")


def anchor_diff(ax, blocks: list, ps: PanelStyle, *, key: str = "tau", scale: float = 1.0) -> None:
    """人 − judge 之差（140 `shift.diff[key]`，est / ci），每个块一行、自上而下；参照线 0。
    blocks = [(标签, shift 字典, 是否合并)]；合并块实心方块，逐单元空心圆。"""
    if key not in ANCHOR_KEYS:
        raise ValueError(f"key 只能是 {ANCHOR_KEYS}")
    yy = np.arange(len(blocks))[::-1]
    for y, (_, sh, pooled) in zip(yy, blocks):
        ps.errbar(ax, [y], [sh["diff"][key]], scale, "#000000", "s" if pooled else "o", None, ps.ms,
                  mfc=None if pooled else "white")
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [b[0] for b in blocks])


def anchor_shift(ax, sh: dict, ps: PanelStyle, *, key: str = "dmean", scale: float = 100) -> None:
    """一个块上人、judge 集成与人 − judge 的同一统计量（140 `shift.human/judge/diff[key]`），自上而下；参照线 0。"""
    if key not in ANCHOR_KEYS:
        raise ValueError(f"key 只能是 {ANCHOR_KEYS}")
    rows = [("human", ps.T("人", "human"), ps.hc["h1"], "o"), ("judge", ps.T("judge 集成", "judge ens."), ps.hc["judge"], "D"),
            ("diff", ps.T("人 $-$ judge", "human $-$ judge"), "#000000", "s")]
    yy = np.arange(len(rows))[::-1]
    for y, (who, _, col, mk) in zip(yy, rows):
        ps.errbar(ax, [y], [sh[who][key]], scale, col, mk, None, ps.ms)
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [r[1] for r in rows])


# ---------------------------------------------------------------- 图 7 人类参照（101 / 102 / 118）
def self_vs_other(ax, hum: dict, jud: dict, ps: PanelStyle, *, ratio_label: bool = True) -> None:
    """同一判定者重复 vs 两个不同判定者的不一致率：人（101 `bt_within` / `bt_between` / `bt_share`）、
    judge（102 `rp_within|all` / `rp_between|all` / `rp_share|all`）；ratio_label 时在上方写"之比"（取 *_share 键）。"""
    rows = [(ps.T("人", "human"), hum["bt_within"], hum["bt_between"], hum["bt_share"], ps.hc["h1"]),
            ("judge", jud["rp_within|all"], jud["rp_between|all"], jud["rp_share|all"], ps.hc["judge"])]
    for i, (_, w, b, sh, col) in enumerate(rows):
        ps.errbar(ax, [i - .17], [w], 100, col, "o", ps.T("同一判定者重复", "same rater, repeat") if i == 0 else None,
                  ps.ms, horiz=False, mfc="white")
        ps.errbar(ax, [i + .17], [b], 100, col, "s", ps.T("两个不同判定者", "two raters") if i == 0 else None, ps.ms, horiz=False)
        if ratio_label:
            ax.text(i, b["ci"][1] * 100 + .8, ps.T(f"之比 {sh['est']:.0%}", f"ratio {sh['est']:.0%}"), ha="center", fontsize=ps.fs)
    ax.set_xticks([0, 1], [r[0] for r in rows]); ax.set_xlim(-.6, 1.6)
    ax.set_ylabel(ps.T("不一致率（%）", "disagreement (%)"))


#: 同一批 gold 项上以三组人为参照的 σ̂²_η（118，x3 子集）；cross 为两组之间不扣二项噪声的交叉项
REF_ETA = {"1": "x_eta1|x3", "2": "x_eta2|x3", "3": "x_eta3|x3"}
REF_CROSS = {"13": "x_x13|x3", "12": "x_x12|x3", "23": "x_x23|x3"}


def reference_groups_eta(ax, st: dict, ps: PanelStyle, *, groups=("1", "2", "3"), cross=(), labels: Optional[dict] = None,
                         colors: Optional[dict] = None, horiz: bool = False, value_label: bool = False) -> None:
    """以第一 / 二 / 三组人为参照的 σ̂²_η（键 `REF_ETA`），可加交叉项（`REF_CROSS`）；horiz=False 为竖排（论文），
    True 为横排（118 报告，自上而下）。value_label 时在 CI 右端写 ×10⁻² 数值。"""
    mk = {"1": "o", "2": "s", "3": "^"}
    col = {"1": ps.hc["h1"], "2": ps.hc["h2"], "3": ps.hc["h3"], **(colors or {})}
    lab = {"1": ps.T("一", "G1"), "2": ps.T("二", "G2"), "3": ps.T("三", "G3"), **(labels or {})}
    rows = [(REF_ETA[g], lab[g], col[g], mk[g]) for g in groups] + [(REF_CROSS[c], lab.get(c, c), col.get(c, "#7f7f7f"), "o") for c in cross]
    pos = np.arange(len(rows))[::-1] if horiz else np.arange(len(rows))
    for p_, (k, _, c, m) in zip(pos, rows):
        ps.errbar(ax, [p_], [st[k]], 100, c, m, None, ps.ms, horiz=horiz)
        if value_label:
            r = st[k]
            ax.text(r["ci"][1] * 100 + .1, p_, f"{r['est'] * 100:.2f}", va="center", fontsize=ps.fs, color=c)
    if horiz:
        ax.set_yticks(pos, [r[1] for r in rows])
        ax.set_xlabel(ps.T("$\\hat\\sigma^2_\\eta$（×10$^{-2}$）", "$\\hat\\sigma^2_\\eta$ (×10$^{-2}$)"))
    else:
        ax.axhline(0, color=ps.ref, lw=.6)
        ax.set_xticks(pos, [r[1] for r in rows]); ax.set_xlim(-.6, len(rows) - .4)
        ax.set_ylim(0, None)
        ax.set_ylabel(ps.T("$\\hat\\sigma^2_\\eta$（×10$^{-2}$）", "$\\hat\\sigma^2_\\eta$ (×10$^{-2}$)"))


# ---------------------------------------------------------------- 图 8 判定提示稳健性（121）
PROMPTS = ["cot", "direct", "intent"]
_POFF = {"cot": .22, "direct": 0, "intent": -.22}        # 自上而下 P0 / P1 / P2


#: 增量的键：naive = 121 的朴素增量 inc（期望含改写侧抖动差）；own_two = 133 的两侧扣抖动、各版本自己的单元（v0.6 论文图 8）
PROMPT_INC_KEYS = {"naive": "inc|{p}|panel|{k}", "own_two": "own_two|{p}|panel|{k}"}


def prompt_increment(ax, st: dict, ps: PanelStyle, versions=("M1", "M2", "M3", "M4"), *, off: Optional[dict] = None,
                     kind: str = "naive") -> None:
    """改判率相对同义改写的增量（4 judge 面板），三个提示按 off 错开（缺省自上而下 P0 / P1 / P2）。
    kind 选 `PROMPT_INC_KEYS` 中的口径：naive 读 121 json，own_two 读 133 json。"""
    off = off or _POFF
    key = PROMPT_INC_KEYS[kind]
    yy = np.arange(len(versions))[::-1]
    for p in PROMPTS:
        ps.errbar(ax, yy + off[p], [st[key.format(p=p, k=k)] for k in versions], 100, ps.pc[p], ps.pm[p], ps.lab(p), ps.ms)
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(k) for k in versions])
    ax.set_xlabel(ps.T("改判增量（相对同义改写，两侧扣抖动，百分点）", "flip increment vs. paraphrase, de-jittered (pp)")
                  if kind == "own_two" else ps.T("改判率相对同义改写的增量（百分点）", "flip increment vs. paraphrase (pp)"))


def prompt_eta(ax, st: dict, ps: PanelStyle, versions=("gold", "M1", "M2", "M3", "M4", "M5", "all"), *, horiz: bool = False,
               off: Optional[dict] = None, sep: bool = True) -> None:
    """各版本与全部版本合并（"all"）的 σ̂²_η（121 `eta|p|v`，4 judge 面板），三个提示按 off 错开；sep 时合并列前画分隔点线。"""
    pos = np.arange(len(versions))[::-1] if horiz else np.arange(len(versions))
    off_ = off or {p: (_POFF[p] if horiz else -_POFF[p]) for p in PROMPTS}
    for p in PROMPTS:
        ps.errbar(ax, pos + off_[p], [st[f"eta|{p}|{v}"] for v in versions], 100, ps.pc[p], ps.pm[p], ps.lab(p), ps.ms, horiz=horiz)
    labs = [ps.lab(v) for v in versions]
    unit = ps.T("$\\hat\\sigma^2_\\eta$（×10$^{-2}$）", "$\\hat\\sigma^2_\\eta$ (×10$^{-2}$)")
    if horiz:
        _ref_v(ax, ps, 0)
        if sep and "all" in versions:
            ax.axhline(.5, color=ps.ref, lw=.4, ls=":")
        ax.set_yticks(pos, labs); ax.set_xlabel(unit)
    else:
        ax.axhline(0, color=ps.ref, lw=.6)
        if sep and "all" in versions:
            ax.axvline(len(versions) - 1.5, color=ps.ref, lw=.4, ls=":")
        ax.set_xticks(pos, labs, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylabel(unit); ax.set_ylim(0, None)
# ---------------------------------------------------------------- 附图 B1 仿真覆盖率（104）
SIM_KEYS = ["etaJ", "Jxi", "Jev1", "tot"]


def sim_coverage(ax, grid: dict, configs: list, ps: PanelStyle, *, colors: dict, markers: dict, ticks: list,
                 seps=(3.5, 6.5)) -> None:
    """已知真值仿真：各配置上名义 95% 区间的实际覆盖率（104 `sim.grid[cfg][k].cover`，每格 n 份）；
    图例数字为配置合并覆盖率（`identifiability.pooled_coverage`）；灰带为 95 ± 1.96·MC 标准误。"""
    names = {"etaJ": ps.T("共享偏差 $\\sigma^2_\\eta$", "shared $\\sigma^2_\\eta$"), "Jxi": ps.T("特有偏差 $\\sigma^2_\\xi$", "own $\\sigma^2_\\xi$"),
             "Jev1": ps.T("重跑抖动 $e_1$", "jitter $e_1$"), "tot": ps.T("总误差", "total error")}   # v0.6 记号 e_v1 → e_1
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


# ---------------------------------------------------------------- 附图 C1 HealthBench（116）
def hb_signals(ax, st: dict, signals: list, targets: list, kind: str, ps: PanelStyle, *, colors: dict, markers: dict,
               labels: dict, horiz: bool = False, hollow=(), spread: float = .28) -> None:
    """只看 judge 的信号与 judge–医师分歧：kind = "rho"（Spearman，`rho|s|t`）或 "auc"（`auc|s|t`）。
    horiz=False：x = 信号、每个目标一种标记（论文）；horiz=True：y = 目标、每个信号一种颜色（116 报告）。"""
    if horiz:
        yy = np.arange(len(targets))[::-1]
        for i, s in enumerate(signals):
            ps.errbar(ax, yy + spread * ((len(signals) - 1) / 2 - i), [st[f"{kind}|{s}|{t}"] for t in targets], 1,
                      colors[s], markers.get(s, "o"), labels[s], ps.ms)
        ax.set_yticks(yy, [labels[t] for t in targets])
        (ax.axvline(0, color=ps.ref, lw=.8) if kind == "rho" else ax.axvline(.5, color=ps.ref, lw=.8, ls="--"))
    else:
        xs = np.arange(len(signals))
        for i, t in enumerate(targets):
            ps.errbar(ax, xs + spread * (i - (len(targets) - 1) / 2), [st[f"{kind}|{s}|{t}"] for s in signals], 1, colors[t],
                      markers.get(t, "o"), labels.get(t), ps.ms, horiz=False, mfc="white" if t in hollow else None)
        ax.set_xticks(xs, [labels[s] for s in signals])
        (ax.axhline(0, color=ps.ref, lw=.6) if kind == "rho" else ax.axhline(.5, color=ps.ref, lw=ps.lw, ls="--"))


# ---------------------------------------------------------------- 图 2(b)(c) 二值化地板与全票项同错（122；v0.5 新增）
#: 122_binarization_floor.json `stats` 的键：全部项实测 σ̂²_η / 多数票 oracle 地板 / 人类 5:0 全票项上的实测 σ̂²_η
FLOOR_KEYS = {"real": "real|all|{v}|eta", "oracle": "oracle|all|{v}|eta", "unan": "real|unan|{v}|eta"}
#: 人类全票项上 judge 两两同时判错的频率 / 独立出错预期（不是全部项的 ce_ratio）
COERR_KEY = "ceu_ratio|{v}"


def binarization_floor(ax, st: dict, versions: list, ps: PanelStyle, *, gap: float = .17) -> None:
    """σ̂²_η（×10⁻²）：全部项实测（实心 + 95% CI）与其多数票 oracle 地板（黑短竖线，定义性），
    人类全票项上的实测（空心 + 95% CI；这些项上样本多数 oracle 的地板为 0）。键见 `FLOOR_KEYS`。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        first = i == 0
        ps.errbar(ax, [yy[i] + gap], [st[FLOOR_KEYS["real"].format(v=v)]], 100, ps.vc[v], ps.vm[v],
                  ps.T("全部项", "all items") if first else None, ps.ms)
        ax.plot(st[FLOOR_KEYS["oracle"].format(v=v)]["est"] * 100, yy[i] + gap, "|", color="#000", ms=8, mew=1.5, zorder=4,
                label=ps.T("全部项的多数票 oracle 地板", "majority-oracle floor") if first else None)
        ps.errbar(ax, [yy[i] - gap], [st[FLOOR_KEYS["unan"].format(v=v)]], 100, ps.vc[v], ps.vm[v],
                  ps.T("人类全票项（地板为 0）", "unanimous items (floor 0)") if first else None, ps.ms, mfc="white")
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("$\\hat\\sigma^2_\\eta$（×10$^{-2}$）", "$\\hat\\sigma^2_\\eta$ (×10$^{-2}$)"))


def coerror_ratio(ax, st: dict, versions: list, ps: PanelStyle, *, ticks=(1, 3, 10, 30)) -> None:
    """人类全票项上 judge 两两同错频率与独立预期之比（122 `ceu_ratio|v`，点 + 95% CI），对数横轴，虚线 1 = 独立出错。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        ps.errbar(ax, [yy[i]], [st[COERR_KEY.format(v=v)]], 1, ps.vc[v], ps.vm[v], None, ps.ms)
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(.8, max(ticks) * 1.3)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("同错 / 独立预期（倍）", "co-error / independent (×)"))


# ---------------------------------------------------------------- 图 2(b)(c) v0.6：三种地板、三种零模型（数学家审阅 B1 / M1）
# 撰写者：develop agent（论文 v0.6 改稿）　时间：2026-10-19 21:40
#: 132_floor_reference_compare.json `stats` 的键（s = all / unan）：实测 σ̂²_η、样本多数地板、EB 真多数地板；
#: LP 地板识别区间不在 stats，在 `lp["floor"][s][v]`（[lo, hi]，不重抽）
FLOOR3_KEYS = {"real": "eta|{s}|{v}", "sample": "Fs|{s}|{v}", "eb": "Fe|{s}|{v}"}
#: 131_coerror_reference_adjust.json `stats`：全票项同错倍数在三种零模型下（原比值 = 默认全票即真值；
#: EB = 给定真多数时独立、参照错误率取 EB 后验；LP = 参照错误率取与票数分布相容的上确界）
COERR3_KEYS = {"indep": "ratio_indep|{v}", "eb": "ratio_eb|{v}", "lp": "ratio_lp|{v}"}


def floor_three(ax, st: dict, lp: dict, versions: list, ps: PanelStyle, *, gap: float = .17) -> None:
    """σ̂²_η（×10⁻²）与三种地板，每个版本两行：上行全部项、下行人类全票项。
    实测 = 版本色标记 + 95% CI（全部项实心、全票项空心）；样本多数地板 = 黑短竖线（全票项上为 0，不画）；
    EB 真多数地板 = 黑色 x + 细 CI；LP 识别区间 = 浅灰粗条。键见 `FLOOR3_KEYS`，LP 取 `lp["floor"][s][v]`。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        first = i == 0
        for s, dy, hollow in (("all", gap, False), ("unan", -gap, True)):
            y = yy[i] + dy
            lo, hi = lp["floor"][s][v]
            ax.plot([lo * 100, hi * 100], [y, y], "-", color="#d9d9d9", lw=4.2, solid_capstyle="butt", zorder=1,
                    label=ps.T("地板：LP 识别区间", "floor: LP bounds") if first and s == "all" else None)
            if s == "all":
                ax.plot(st[FLOOR3_KEYS["sample"].format(s=s, v=v)]["est"] * 100, y, "|", color="#000", ms=8, mew=1.5, zorder=4,
                        label=ps.T("地板：样本多数", "floor: sample majority") if first else None)
            e = st[FLOOR3_KEYS["eb"].format(s=s, v=v)]
            ax.plot([e["ci"][0] * 100, e["ci"][1] * 100], [y, y], "-", color="#000", lw=.6, zorder=4)
            ax.plot(e["est"] * 100, y, "x", color="#000", ms=4.2, mew=1.0, zorder=5,
                    label=ps.T("地板：EB 真多数", "floor: EB true majority") if first and s == "all" else None)
            ps.errbar(ax, [y], [st[FLOOR3_KEYS["real"].format(s=s, v=v)]], 100, ps.vc[v], ps.vm[v],
                      (ps.T("实测：全部项", "observed: all items") if s == "all" else ps.T("实测：人类全票项", "observed: unanimous"))
                      if first else None, ps.ms, mfc="white" if hollow else None)
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("$\\hat\\sigma^2_\\eta$（×10$^{-2}$）", "$\\hat\\sigma^2_\\eta$ (×10$^{-2}$)"))


def coerror_ratio3(ax, st: dict, versions: list, ps: PanelStyle, *, ticks=(.3, 1, 3, 10, 30), gap: float = .25) -> None:
    """人类全票项上 judge 两两同错 / 零模型预期（131，键见 `COERR3_KEYS`），每个版本三点 + 95% CI：
    原比值（灰实心）、EB 调整（黑实心）、LP 最坏情形（黑空心）。对数横轴，虚线 1 = 给定参照时独立出错。
    versions 可含 "all"（全部版本合并）。"""
    yy = np.arange(len(versions))[::-1]
    sty = (("indep", gap, "#9d9d9d", None, ps.T("原比值（全票即真值）", "raw (unanimous = truth)")),
           ("eb", 0, "#000000", None, ps.T("EB 调整", "EB-adjusted")),
           ("lp", -gap, "#000000", "white", ps.T("LP 最坏情形", "LP worst case")))
    for kind, dy, col, mfc, lab in sty:
        ps.errbar(ax, yy + dy, [st[COERR3_KEYS[kind].format(v=v)] for v in versions], 1, col, "o", lab, ps.ms * .9, mfc=mfc)
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * .45, max(ticks) * 1.3)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("同错 / 零模型预期（倍）", "co-error / null (×)"))


# ---------------------------------------------------------------- 图 2(b)(c) v0.7：地板分解、多数票消除比例、无共享偏差零点（数学家复审 NB1 / NM1）
# 撰写者：develop agent（论文 v0.7 改稿）　时间：2026-10-20 11:30
#: 135_floor_decomp.json `stats`：σ̂²_η = 样本多数地板 + 交叉项 + 相对多数的同错协方差（逐位恒等，
#: identifiability.eta_floor_decomposition）；cov0 = σ²_η = 0 面板（p_j = q）下同错协方差的期望。不是 132 的 Fs / Fe。
DECOMP3_KEYS = {"eta": "eta|{s}|{v}", "floor": "floor|{s}|{v}", "cross": "cross|{s}|{v}", "cov": "cov|{s}|{v}",
                "cov0": "cov0|{s}|{v}"}
#: 134_coerror_null_sigma0.json `stats`：9 个 judge 多数票的剩余错误份额 keep = (1 − A₉)/(1 − A₁)，
#: 实测 keep_obs 与 N1 预期 keep_n1（σ²_η = 0：p_j = q、给定判定项条件独立）；画消除比例 1 − keep。合并的后缀是 pool。
KEEP_KEYS = {"obs": "keep_obs|{s}|{k}", "n1": "keep_n1|{s}|{k}"}
#: 134 `stats`：人类全票项上 judge 两两同错 / N1 零点 E[u² | 全票]（ratio_q）。不是 131 / 134 的 ratio_eb、ratio_lp（g 恒定零点），
#: 也不是原比值 ratio_indep（全票即真值）。
COERR_N1_KEY = "ratio_q|{v}"
#: 合并行的样式（不在 VC / VM 中）
POOL_STY = {"all": ("#444444", "X"), "noM1": ("#444444", "h")}
DECOMP_COL = {"floor": "#bdbdbd", "cov": "#332288", "cross": "#88CCEE"}


def _vsty(ps: PanelStyle, v: str):
    return POOL_STY[v] if v in POOL_STY else (ps.vc[v], ps.vm[v])


#: v0.9（第四轮复审 u7）：138_majority_kcurve_null3.json `stats` 中全部项、零点 III（条件独立面板，单 judge 一致率校准、
#: 收敛求积）下同错协方差的期望 cov0_n3|v。不是 cov0_n1（零点 I，= 135 cov0）、cov0_n3c（共用斜率）或 dcov_n3（超出量）。
FLOOR_NULL3_KEY = "cov0_n3|{v}"


def floor_decomp(ax, st: dict, versions: list, ps: PanelStyle, *, s: str = "all", height: float = .58,
                 st3: Optional[dict] = None) -> None:
    """σ̂²_η（×10⁻²）的地板分解，每个版本一行（135，键见 `DECOMP3_KEYS`）：
    正向堆叠 样本多数地板（灰）+ 相对多数的同错协方差（靛蓝），负向 交叉项（浅蓝）；
    版本色标记 + 95% CI 为 σ̂²_η（= 三项之和）；黑短竖线为 地板 + 零点 I（σ²_η = 0 面板）下的同错协方差期望（cov0）；
    给 st3（138 stats）时另画红色短竖线 地板 + 零点 III 下的同错协方差期望（`FLOOR_NULL3_KEY`，只用于全部项 s="all"）。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        g = {k: st[t.format(s=s, v=v)] for k, t in DECOMP3_KEYS.items()}
        f, c, x = g["floor"]["est"] * 100, g["cov"]["est"] * 100, g["cross"]["est"] * 100
        first = i == 0
        ax.barh(yy[i], f, height=height, color=DECOMP_COL["floor"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("样本多数地板", "sample-majority floor") if first else None)
        ax.barh(yy[i], c, left=f, height=height, color=DECOMP_COL["cov"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("同错协方差（相对多数）", "co-error cov.") if first else None)
        ax.barh(yy[i], x, height=height, color=DECOMP_COL["cross"], edgecolor=ps.bar_ec, lw=.4,
                label=ps.T("交叉项", "cross term") if first else None)
        ax.plot((g["floor"]["est"] + g["cov0"]["est"]) * 100, yy[i], "|", color="#000", ms=9, mew=1.4, zorder=5,
                label=ps.T("地板 + 零点 I 下的同错协方差", "floor + null-I co-error cov.") if first else None)
        if st3 is not None:
            if s != "all":
                raise ValueError("FLOOR_NULL3_KEY 只对全部项")
            ax.plot((g["floor"]["est"] + st3[FLOOR_NULL3_KEY.format(v=v)]["est"]) * 100, yy[i], "|", color="#CC3311",
                    ms=9, mew=1.4, zorder=5,
                    label=ps.T("地板 + 零点 III 下的同错协方差", "floor + null-III co-error cov.") if first else None)
        col, mk = _vsty(ps, v)
        ps.errbar(ax, [yy[i]], [g["eta"]], 100, col, mk, ps.T("$\\hat\\sigma^2_\\eta$（三项之和）", "$\\hat\\sigma^2_\\eta$ (sum)")
                  if first else None, ps.ms, mfc="white")
    _ref_v(ax, ps, 0)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("×10$^{-2}$", "×10$^{-2}$"))


def _elim(r: dict) -> dict:
    """keep → 消除比例 1 − keep（百分数；区间端点随之对调）。"""
    return {"est": (1 - r["est"]) * 100, "ci": [(1 - r["ci"][1]) * 100, (1 - r["ci"][0]) * 100]}


def majority_elimination(ax, st: dict, versions: list, ps: PanelStyle, *, s: str = "all", gap: float = .17,
                         na_text: str = "—") -> None:
    """9 个 judge 多数票相对单个 judge 消掉的不一致比例 1 − keep（%）：实测（版本色实心，上）与
    σ²_η = 0 面板 N1 的预期（黑色空心，下），键见 `KEEP_KEYS`；versions 可含 "all"（键后缀 pool），json 无该行时写 na_text。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        k = "pool" if v == "all" else v
        ko, kn = KEEP_KEYS["obs"].format(s=s, k=k), KEEP_KEYS["n1"].format(s=s, k=k)
        if ko not in st:
            ax.text(50, yy[i], na_text, ha="center", va="center", fontsize=ps.fs, color="#7f7f7f")
            continue
        col, mk = _vsty(ps, v)
        first = i == 0
        ps.errbar(ax, [yy[i] + gap], [_elim(st[ko])], 1, col, mk, ps.T("实测", "observed") if first else None, ps.ms)
        ps.errbar(ax, [yy[i] - gap], [_elim(st[kn])], 1, "#000000", "o",
                  ps.T("无共享偏差时的预期", "expected, no shared bias") if first else None, ps.ms * .9, mfc="white")
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlim(-5, 100)
    ax.set_xlabel(ps.T("消除比例（%）", "eliminated (%)"))


def coerror_null(ax, st: dict, versions: list, ps: PanelStyle, *, ticks=(.3, 1, 3, 10)) -> None:
    """人类全票项上 judge 两两同错 / 无共享偏差零点 N1（134 `ratio_q|v`，点 + 95% CI），对数横轴，虚线 1。
    versions 可含 "all"（全部版本合并）与 "noM1"（去掉复合化的合并）。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        col, mk = _vsty(ps, v)
        ps.errbar(ax, [yy[i]], [st[COERR_N1_KEY.format(v=v)]], 1, col, mk, None, ps.ms)
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * .6, max(ticks) * 1.2)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("同错 / 零点（倍）", "co-error / null (×)"))


# ---------------------------------------------------------------- 图 2(c) v0.8：全票项为主、单 judge 层校准的零点 III（数学家第三轮复审 TB1 / TM2）
# 撰写者：develop agent（论文 v0.8 改稿）　时间：2026-10-20 14:40
#: 137_majority_calibrated_null.json `stats`：消除比例 elim = (D₁ − D₉)/D₁（已是比例，不是 134 的 keep），
#: 实测 elim_obs 与零点 III（各 judge 给定 q 条件独立、单 judge 一致率校准到实测：p_j = expit(a_j·logit q)）的预期 elim_n3。
#: 合并后缀 pool，去掉复合化的合并后缀 noM1。不是 elim_n1（零点 I，未校准）、elim_n3c（共用一个 a）或 red_*（可消部分）。
ELIM3_KEYS = {"obs": "elim_obs|{s}|{k}", "n3": "elim_n3|{s}|{k}"}
#: 137 `stats`：人类全票项上 judge 两两同错 / 零点 I（ratio_q）与 / 零点 III（ratio_n3）；合并后缀 all、noM1。
#: 不是 ratio_mu（零点 II）、ratio_n3c（共用 a）或 134 的 ratio_indep（全票即真值）。
COERR_Z13_KEYS = {"n1": "ratio_q|{v}", "n3": "ratio_n3|{v}"}
ELIM_SUFFIX = {"all": "pool", "noM1": "noM1"}


def majority_elimination3(ax, st: dict, versions: list, ps: PanelStyle, *, s: str = "unan", gap: float = .17) -> None:
    """9 个 judge 多数票的消除比例（%）：实测（版本色实心，上）与零点 III 的预期（黑色空心，下），键见 `ELIM3_KEYS`。
    versions 可含 "all"（键后缀 pool）与 "noM1"。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        k = ELIM_SUFFIX.get(v, v)
        col, mk = _vsty(ps, v)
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


def coerror_null3(ax, st: dict, versions: list, ps: PanelStyle, *, ticks=(.3, 1, 3, 10), gap: float = .17) -> None:
    """人类全票项上 judge 两两同错相对两种零点的倍数（点 + 95% CI，对数横轴，虚线 1），键见 `COERR_Z13_KEYS`：
    零点 III（版本色实心，上）与零点 I（灰色空心方块，下）。versions 可含 "all"、"noM1"。"""
    yy = np.arange(len(versions))[::-1]
    for i, v in enumerate(versions):
        col, mk = _vsty(ps, v)
        first = i == 0
        ps.errbar(ax, [yy[i] + gap], [st[COERR_Z13_KEYS["n3"].format(v=v)]], 1, col, mk,
                  ps.T("相对零点 III", "vs null III") if first else None, ps.ms)
        ps.errbar(ax, [yy[i] - gap], [st[COERR_Z13_KEYS["n1"].format(v=v)]], 1, "#7f7f7f", "s",
                  ps.T("相对零点 I", "vs null I") if first else None, ps.ms * .85, mfc="white")
    ax.axvline(1, color=ps.ref, lw=ps.lw, ls="--", zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(ticks) * .6, max(ticks) * 1.2)
    ax.set_yticks(yy, [ps.lab(v) for v in versions])
    ax.set_ylim(-.6, len(versions) - .4)
    ax.set_xlabel(ps.T("同错 / 零点（倍）", "co-error / null (×)"))


# ---------------------------------------------------------------- 图 2(e) v0.9：K 曲线（数学家第四轮复审 UM1）
# 撰写者：develop agent（论文 v0.9 改稿）　时间：2026-10-20 18:20
#: 138_majority_kcurve_null3.json `stats`：K 个 judge 多数票与人类样本多数不一致的比例 D_K（子集同图 2(d)：组合数 ≤ 36 全取，
#: 否则固定种子抽 36），实测 dk_obs 与零点 III（逐 judge 校准、收敛求积）dk_n3；D∞ = dinf。
#: 不是 dk_n3c（共用斜率）、ddk_n3（差值）、rk_n3（比值）或 138 `kfull`（全部 C(9, K) 子集，点估计）。
KCURVE_KEYS = {"obs": "dk_obs|{s}|{k}|{K}", "n3": "dk_n3|{s}|{k}|{K}", "dinf": "dinf|{s}|{k}"}
#: 138 `families.kcurve`：同一 D_1 下另两族响应曲线的 D_K（点估计）：独立失误族 lapse、硬币带族 coin。不是 logit（共用斜率）。
KCURVE_FAM_KEYS = {"lapse": "lapse|{s}|{k}|{K}", "coin": "coin|{s}|{k}|{K}"}


def kcurve(ax, st: dict, ps: PanelStyle, *, s: str = "unan", k: str = "pool", Ks=(1, 3, 5, 7, 9),
           fam: Optional[dict] = None, off: float = .12) -> None:
    """D_K（%）随 K：实测（深红实心，左偏）与零点 III（黑色空心，右偏），点 + 95% 任务簇 CI，细线连点；
    点划线为 D∞；给 fam（138 families.kcurve）时另画独立失误族（橙虚线）与硬币带族（灰点线），均为点估计。"""
    xs = np.asarray(Ks, float)
    for t, col, mk, dx, mfc, lab in (("obs", "#882255", "o", -off, None, ps.T("实测", "observed")),
                                     ("n3", "#000000", "D", off, "white", ps.T("零点 III", "null III"))):
        rs = [st[KCURVE_KEYS[t].format(s=s, k=k, K=K)] for K in Ks]
        ax.plot(xs + dx, [r["est"] * 100 for r in rs], "-", color=col, lw=.6, zorder=1)
        ps.errbar(ax, list(xs + dx), rs, 100, col, mk, lab, ps.ms * (1 if t == "obs" else .85), horiz=False, mfc=mfc)
    if fam is not None:
        for f, col, ls, lab in (("lapse", "#EE7733", "--", ps.T("独立失误族", "lapse family")),
                                ("coin", "#9d9d9d", ":", ps.T("硬币带族", "coin-band family"))):
            ax.plot(xs, [fam[KCURVE_FAM_KEYS[f].format(s=s, k=k, K=K)] * 100 for K in Ks], ls, color=col, lw=.9, label=lab)
    ax.axhline(st[KCURVE_KEYS["dinf"].format(s=s, k=k)]["est"] * 100, color="#333333", lw=.6, ls="-.",
               label="$D_\\infty$", zorder=0)
    ax.set_xticks(list(Ks))
    ax.set_xlim(min(Ks) - .6, max(Ks) + .6)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(ps.T("多数票的 judge 数 $K$", "judges in the majority vote $K$"))


# ---------------------------------------------------------------- 图 9 算子 × 因变量汇总（v0.5 新增）
#: 列 → (数据源, 键模板, 显示倍率)。数据源由调用方按名字传入：
#:   j126 = 126_review_invariance_jitter.json stats（两侧扣抖动、同单元的改判增量，不是单侧 r5c_one）
#:   h101 = 101_human_instability.json stats（人类多数票改判比"只换一组人"多出的部分）
#:   c134 = 134_coerror_null_sigma0.json stats（v0.7：人类全票项上 σ̂²_η 超出 σ²_η = 0 面板零点 E[r² | 全票] 的部分 eta_ex|v，
#:          各版本自身的水平；不是 eta|v / eta0|v，也不是 v0.6 的 132 dexe|unan（相对 EB 真多数地板之差，零点有误，复审 NB1）。
#:          v0.5 曾用 100 的全部项原始 detaJ，含地板本身的变化）
#:   e46  = {算子: 46_mixed_effects_g1g8.json primary.mutation_effects 条目}（AME，已是 pp）
#:   r108 = 108_ranking_shift.json m8（4 judge 集成、未归一的题内翻转增量）
#:   j126 在论文 v0.7 起取 136_n8/126_review_invariance_jitter__universe240.json（簇全集固定为 240 个任务，复审 n8）
#:   c137 = 137_majority_calibrated_null.json stats（v0.8 起替代 c134，第三轮复审 TB1 / TM2）：人类全票项上 σ̂²_η 超出
#:          零点 III（单 judge 一致率校准）的部分 exu_n3|v；不是 exu_n1（零点 I，= 134 eta_ex）、exu_n3c（共用 a）或 eta_u|v。
#:   c138 = 138_majority_kcurve_null3.json stats（v0.9 起替代 c137，第四轮复审 u1：同表、同一组重抽，零点 III 改收敛求积）：
#:          同名键 exu_n3|v；近名同上。
SUMMARY_COLS = [("flip", "j126", "r5c_two|{v}", 100), ("human", "h101", "pv_xflip|{v}", 100),
                ("eta", "c138", "exu_n3|{v}", 100), ("ame", "e46", "{v}", 1), ("rank", "r108", "{v}|flip_task|mean", 100)]


def summary_cells(src: dict, versions: list) -> dict:
    """{列: {算子: {"est", "ci"}（显示单位）或 None（该算子不估计该量）}}，键只在 `SUMMARY_COLS` 出现一次。"""
    out = {}
    for col, s, key, k in SUMMARY_COLS:
        out[col] = {}
        for v in versions:
            kk = key.format(v=v)
            if s == "e46":
                e = src[s].get(kk)
                r = {"est": e["ame_pp"], "ci": list(e["ame_ci_pp"])} if e else None
            elif s == "r108":
                c = src[s]["contrast"].get(kk)
                r = {"est": c["delta"]["est"] * k, "ci": [x * k for x in c["delta"]["ci"]]} if c else None
            else:
                c = src[s].get(kk)
                r = {"est": c["est"] * k, "ci": [x * k for x in c["ci"]]} if c else None
            out[col][v] = r
    return out


def operator_summary(axs, cells: dict, versions: list, ps: PanelStyle, *, titles: dict, na_text: str = "—") -> None:
    """每列一个子图、每行一个算子：点 + 95% CI（区间不含 0 为实心，否则空心）；不估计的格写 na_text。"""
    yy = np.arange(len(versions))[::-1]
    for ax, (col, *_r) in zip(axs, SUMMARY_COLS):
        for i, v in enumerate(versions):
            r = cells[col][v]
            if r is None:
                ax.text(0, yy[i], na_text, ha="center", va="center", fontsize=ps.fs, color="#7f7f7f")
                continue
            sig = r["ci"][0] > 0 or r["ci"][1] < 0
            ps.errbar(ax, [yy[i]], [r], 1, ps.vc[v], ps.vm[v], None, ps.ms, mfc=None if sig else "white")
        _ref_v(ax, ps, 0)
        ax.set_title(titles[col], loc="left", fontsize=ps.fs + .5, fontweight="bold", pad=3)
        ax.set_ylim(-.6, len(versions) - .4)
    axs[0].set_yticks(yy, [ps.lab_code(v) for v in versions])
