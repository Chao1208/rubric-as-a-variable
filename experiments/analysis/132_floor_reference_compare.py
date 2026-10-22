#!/usr/bin/env python3
"""数学家审阅复算 R9（v0.5.1 审阅 M1）：σ̂²_η 超出哪一种地板，以及“写法只在复合化上显著放大”。

撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:15
工单：openspec/changes/paper-rewrite/math-review-recompute.md R9。只用已有数据，不新增判定。

同一批行（主网格单次判定、9 judge、m ≥ 2，与 122 / F1.1.2 第 1 节逐位相同）、同一估计量（`formulas.shared_item_var`），三种地板并列：
    样本多数地板 F_s   122 的 oracle 面板（判定换成这 5 票的多数）的 σ̂²_η——现口径，违反 A1（判定与人类票相关），是最低的一种
    EB 真多数地板 F_e  `identifiability.oracle_floor_eb`：面板 = 人类总体真多数 1{q > ½}、与这 5 票独立；Beta-二项先验
                       （`formulas.beta_binomial_fit`，同版本全部 m ≥ 2 项；每次重抽内现拟合，先验的抽样不确定性进区间）
    LP 区间 [F_lo, F_hi] 122 的 lp_*_z196（与观测票数分布相容（逐 k 容差 1.96·SE）的全部倾向分布上真多数地板的上下确界；不重抽）
两种项集：全部项（all）与人类全票项（unan：m = 5 且 5:0 / 0:5；样本多数地板 = 0）。
报：σ̂²_η、各地板、超出部分 ex = σ̂²_η − F 及其占比 ex / D（D = ev1 + σ²_ε，同 122 / F1.1.2 Jshev 的分母）；
    LP 下超出部分的外包区间 [CI_lo(σ̂²_η) − F_hi, CI_hi(σ̂²_η) − F_lo]（抽样 × 识别合并）与识别集 [σ̂²_η − F_hi, σ̂²_η − F_lo]。
写法放大（逐算子 Mk − gold）：Δσ̂²_η（原始，含地板本身的变化）、Δex_s、Δex_e（同一组重抽相减），全票项上的 Δσ̂²_η 与 Δex_e，
    LP 下 Δex 的外包区间 `identifiability.excess_diff_bounds`（两版本地板独立取最坏，偏保守）。
CI：任务簇 bootstrap B = 2000，种子与 122 相同（同一组重抽：样本多数地板下的 ex 与 122 的 ex_or 逐位相同，脚本里核对）。
产出：results/analysis/132_floor_reference_compare.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/132_floor_reference_compare.py [--b 2000]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, identifiability as I, io as libio, stats as S  # noqa: E402

_sp = importlib.util.spec_from_file_location("m122", REPO / "experiments/analysis/122_binarization_floor.py")
m122 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(m122)
m98 = m122.m98

OUT = REPO / "results/analysis/132_floor_reference_compare.json"
J122 = REPO / "results/analysis/122_binarization_floor.json"
J100 = REPO / "results/analysis/100_four_layer_g1g8.json"
AUTHOR = "develop agent（数学家审阅复算）"
HV, MK = m122.HV, m122.HV[1:]
B, SEED = m122.B, m122.SEED
SUBS = ("all", "unan")


def make_fn(J: pd.DataFrame, models: list):
    vi = J["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    y, q, k, m = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    hn = q * (1 - q) / (m - 1)
    maj = I.majority_oracle_votes(q)
    unan = I.unanimous_mask(k, m)
    smask = {"all": np.ones(len(J), bool), "unan": unan}
    cell = mi * len(HV) + vi
    per = ("eta", "D", "Fs", "Fe", "exs", "exe", "shs", "she", "sh", "alpha", "beta")
    names = [f"{x}|{s}|{v}" for x in per for s in SUBS for v in HV]
    names += [f"d{x}|{s}|{k_}" for x in ("eta", "exs", "exe", "Fs", "Fe") for s in SUBS for k_ in MK]

    def fn(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        o = {}
        for c, v in enumerate(HV):
            sv = vi[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            kk, mm = k[idx][sv][first], m[idx][sv][first]
            al, be = F.beta_binomial_fit(kk.astype(int), mm.astype(int))          # 122 同式：该版本全部 m ≥ 2 项
            uk = I.unanimous_mask(kk, mm)
            for s in SUBS:
                msk = sv & smask[s][idx]
                eta, D = m122.panel_stats(y[idx][msk] - q[idx][msk], it[msk], cell[idx][msk], hn[idx][msk], keep_cell=True)
                Fs, _ = m122.panel_stats(maj[idx][msk] - q[idx][msk], it[msk], cell[idx][msk], hn[idx][msk], keep_cell=False)
                sel = uk if s == "unan" else np.ones(len(kk), bool)
                Fe = I.oracle_floor_eb(kk[sel], mm[sel], al, be)
                fs, fe = I.floor_excess(eta, Fs, D), I.floor_excess(eta, Fe, D)
                o |= {f"eta|{s}|{v}": eta, f"D|{s}|{v}": D, f"Fs|{s}|{v}": Fs, f"Fe|{s}|{v}": Fe,
                      f"exs|{s}|{v}": fs["excess"], f"exe|{s}|{v}": fe["excess"], f"shs|{s}|{v}": fs["share_excess"],
                      f"she|{s}|{v}": fe["share_excess"], f"sh|{s}|{v}": fs["share"], f"alpha|{s}|{v}": al, f"beta|{s}|{v}": be}
        for x in ("eta", "exs", "exe", "Fs", "Fe"):
            for s in SUBS:
                for k_ in MK:
                    o[f"d{x}|{s}|{k_}"] = o[f"{x}|{s}|{k_}"] - o[f"{x}|{s}|gold"]
        return np.array([o[nm] for nm in names], float)
    return names, fn


def lp_block(res: dict, R122: dict) -> dict:
    """LP 区间下的超出部分与逐算子 Δ 的外包区间（不重抽：LP 区间本身已含 1.96·SE 的票数分布容差）。"""
    TM = R122["true_majority"]
    lp = {s: {v: TM[v][f"lp_{s}_z196"] for v in HV} for s in SUBS}
    out = {"floor": lp, "excess": {}, "dexcess": {}}
    for s in SUBS:
        out["excess"][s] = {}
        for v in HV:
            e, b = res[f"eta|{s}|{v}"], lp[s][v]
            if b is None:
                out["excess"][s][v] = None
                continue
            out["excess"][s][v] = {"ident_set": [e["est"] - b[1], e["est"] - b[0]],
                                   "outer_ci": [e["ci"][0] - b[1], e["ci"][1] - b[0]],
                                   "share_ident_set": [(e["est"] - b[1]) / res[f"D|{s}|{v}"]["est"],
                                                       (e["est"] - b[0]) / res[f"D|{s}|{v}"]["est"]]}
        out["dexcess"][s] = {}
        for k_ in MK:
            d = res[f"deta|{s}|{k_}"]
            pt = I.excess_diff_bounds(d["est"], d["est"], lp[s][k_], lp[s]["gold"])
            oc = I.excess_diff_bounds(d["ci"][0], d["ci"][1], lp[s][k_], lp[s]["gold"])
            out["dexcess"][s][k_] = {"ident_set": [pt["lo"], pt["hi"]], "outer_ci": [oc["lo"], oc["hi"]]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report"], default="compute")
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    if arg.stage == "report":
        return stage_report()
    t0 = time.time()
    J, models, hinfo = m122.load()
    names, fn = make_fn(J, models)
    point = dict(zip(names, fn(np.arange(len(J)))))
    print(f"[装载] {len(J)} 行、{J['item_id'].nunique()} 项；点估计 {time.time() - t0:.0f}s；bootstrap B = {arg.b}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"J": J["task"].tolist()}, {"x": ("J", fn)}, b=arg.b,
                                       rng=np.random.default_rng(SEED))["x"]
        res = {}
        for c, nm in enumerate(names):
            lo, hi = S.percentile_ci(dr[:, c])
            res[nm] = {"est": float(point[nm]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(dr[:, c]),
                       "n_valid": int(np.isfinite(dr[:, c]).sum())}
    R122 = json.loads(J122.read_text("utf-8"))
    St122, TM = R122["stats"], R122["true_majority"]
    St100 = json.loads(J100.read_text("utf-8"))["stats"]
    check = {v: {"eta_122": St122[f"real|all|{v}|eta"]["est"], "eta_132": res[f"eta|all|{v}"]["est"],
                 "ex_or_122": St122[f"ex_or|all|{v}"], "exs_132": res[f"exs|all|{v}"],
                 "eta_unan_122": St122[f"real|unan|{v}|eta"], "eta_unan_132": res[f"eta|unan|{v}"],
                 "eb_oracle_all_122": TM[v]["eb_oracle_all"], "Fe_all_132": res[f"Fe|all|{v}"]["est"],
                 "eb_oracle_unan_122": TM[v]["eb_oracle_unan"], "Fe_unan_132": res[f"Fe|unan|{v}"]["est"]} for v in HV}
    check_d = {k_: {"detaJ_100": St100[f"detaJ|{k_}"], "deta_132": res[f"deta|all|{k_}"]} for k_ in MK}
    out = {"meta": {"script": "experiments/analysis/132_floor_reference_compare.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "cluster": "task",
                    "work_order": "openspec/changes/paper-rewrite/math-review-recompute.md R9",
                    "review": "Project/review_reports/2026-10-19_论文v0.5.1-数学家-公式变量数字_v1.json M1",
                    "models": models, "human_tag": hinfo["tag"], "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "items_by_version": R122["n"]["items_by_version"], "unan_items_by_version": R122["n"]["unan_items_by_version"]},
           "check_vs_122": check, "check_vs_100_detaJ": check_d, "lp": lp_block(res, R122), "stats": res}
    libio.atomic_write_json(Path(arg.out), out, indent=1, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")
    f = lambda r: f"{r['est'] * 100:+.2f} [{r['ci'][0] * 100:+.2f}, {r['ci'][1] * 100:+.2f}]"
    for s in SUBS:
        for v in HV:
            print(s, v, "eta", f(res[f"eta|{s}|{v}"]), "Fs", f"{res[f'Fs|{s}|{v}']['est'] * 100:.2f}", "Fe", f(res[f"Fe|{s}|{v}"]),
                  "exs", f(res[f"exs|{s}|{v}"]), "exe", f(res[f"exe|{s}|{v}"]), "LP", out["lp"]["excess"][s][v])
        for k_ in MK:
            print(s, k_, "deta", f(res[f"deta|{s}|{k_}"]), "dexs", f(res[f"dexs|{s}|{k_}"]), "dexe", f(res[f"dexe|{s}|{k_}"]),
                  "LP", out["lp"]["dexcess"][s][k_])



# ================================================================ 报告节（F1.1.2 技术版第 11 节、人话版发现八；只读 131 / 132 的 json）
# 撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:30
# 追加到 100 / 100b 生成的报告里（`io.splice_marked`，有标记则原位替换）；100 或 100b 重新生成报告后须重跑本 stage。
J131 = REPO / "results/analysis/131_coerror_reference_adjust.json"
TECH = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-技术版.html"
PLAIN = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-人话版.html"
TAG = "2026-10-19 数学家审阅复算 R8/R9"
MARK = "math-review-r8r9"
RV = HV + ["all"]
RLAB = m98.VLAB | {"all": "全部版本合并"}


def _r(x: dict, d: int = 2) -> str:
    return f"{x['est']:.{d}f} [{x['ci'][0]:.{d}f}, {x['ci'][1]:.{d}f}]"


def _gt1(x: dict) -> str:
    return "<b>&gt; 1</b>" if x["ci"][0] > 1 else ("&lt; 1" if x["ci"][1] < 1 else "含 1")


def _iv(b, k: float = 100, d: int = 2, sign: bool = True) -> str:
    if b is None:
        return "不可行"
    f = (lambda v: f"{v * k:+.{d}f}") if sign else (lambda v: f"{v * k:.{d}f}")
    return f"[{f(b[0])}, {f(b[1])}]"


def fig_math(A: dict, C: dict, plt, fig_png) -> str:
    """(a) 同错倍数三种零模型；(b)(c) 全部项 / 全票项：σ̂²_η 与三种地板；(d) 逐算子 Δσ̂²_η 与 Δ(σ̂²_η − EB 地板)。"""
    S1, S2, L = A["stats"], C["stats"], C["lp"]
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))
    vv = RV + ["M0"]
    yv = np.arange(len(vv))[::-1]
    for o, (x, c, lab) in enumerate((("indep", "#9d9d9d", "原零模型（5 票 = 真值）"), ("eb", "#4c78a8", "EB：给定真多数时独立"),
                                     ("lp", "#e45756", "LP 最坏情形"))):
        rs = [S1[f"m0:ratio_{x}|M0" if v == "M0" else f"ratio_{x}|{v}"] for v in vv]
        m98.errbar(ax[0, 0], yv + (1 - o) * .22, rs, 1, c, "o", lab, 4)
    ax[0, 0].axvline(1, color="#333", lw=.8)
    ax[0, 0].set_xscale("log")
    ax[0, 0].set_yticks(yv, [RLAB.get(v, "M0 同义改写（G9/G10）") for v in vv], fontsize=8)
    ax[0, 0].set_xlabel("全票项上 judge 两两同错 / 零模型预期（对数轴；95% 任务簇 CI）")
    ax[0, 0].set_title("(a) 同错倍数：扣掉“全票 ≠ 真多数”后", loc="left")
    ax[0, 0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3)
    yh = np.arange(len(HV))[::-1]
    for a_, s in ((ax[0, 1], "all"), (ax[1, 0], "unan")):
        m98.errbar(a_, yh + .18, [S2[f"eta|{s}|{v}"] for v in HV], 100, "#7a1f22", "o", "实测 $\\hat\\sigma^2_\\eta$", 4)
        a_.plot([S2[f"Fs|{s}|{v}"]["est"] * 100 for v in HV], yh + .18, "|", color="#333", ms=12, mew=2, label="样本多数地板（现口径）")
        m98.errbar(a_, yh - .05, [S2[f"Fe|{s}|{v}"] for v in HV], 100, "#4c78a8", "s", "EB 真多数地板", 4)
        for i, v in enumerate(HV):
            b = L["floor"][s][v]
            if b:
                a_.plot([b[0] * 100, b[1] * 100], [yh[i] - .25] * 2, color="#bbb", lw=4, solid_capstyle="butt",
                        label="LP 真多数地板区间" if i == 0 else None)
        a_.set_yticks(yh, [m98.VLAB[v] for v in HV], fontsize=8)
        a_.axvline(0, color="#9d9d9d", lw=.8)
        a_.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4)
    ax[0, 1].set_xlabel("×100（全部项）")
    ax[0, 1].set_title("(b) 全部项：实测 vs 三种地板", loc="left")
    ax[1, 0].set_xlabel("×100（人类全票项）")
    ax[1, 0].set_title("(c) 人类全票项：实测 vs 三种地板", loc="left")
    yk = np.arange(len(MK))[::-1]
    for o, (k_, c, lab) in enumerate((("deta|all", "#9d9d9d", "全部项 $\\Delta\\hat\\sigma^2_\\eta$（原始）"), ("dexe|all", "#4c78a8", "全部项 $\\Delta(\\hat\\sigma^2_\\eta$ − EB 地板)"),
                                       ("deta|unan", "#7a1f22", "全票项 $\\Delta\\hat\\sigma^2_\\eta$"))):
        m98.errbar(ax[1, 1], yk + (1 - o) * .22, [S2[f"{k_}|{v}"] for v in MK], 100, c, "o", lab, 4)
    ax[1, 1].axvline(0, color="#333", lw=.8)
    ax[1, 1].set_yticks(yk, [m98.VLAB[v] for v in MK], fontsize=8)
    ax[1, 1].set_xlabel("Mk − 金标准（×100；95% 任务簇 CI）")
    ax[1, 1].set_title("(d) 写法放大：逐算子", loc="left")
    ax[1, 1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3)
    fig.tight_layout()
    return fig_png(plt, fig)


def tech_section(A: dict, C: dict) -> tuple[str, str]:
    """→ (第 11 节 html, 结论摘要后的指引框 html)。数字全部从 131 / 132 json 现读。"""
    S1, S2, L, n1 = A["stats"], C["stats"], C["lp"], A["n"]
    ct, table, ul, figure = m98.ct, m98.table, m98.ul, m98.figure
    img = fig_math(A, C, m98._plt(), m98.fig_png)
    r1 = lambda x, v: S1[f"m0:{x}|M0" if v == "M0" else f"{x}|{v}"]
    rows8 = []
    for v in RV + ["M0"]:
        nu = n1["m0_unan_items"] if v == "M0" else (sum(n1["unan_items"].values()) if v == "all" else n1["unan_items"][v])
        lp = A["meta"]["lp_unan_hi"].get(v)
        rows8.append([RLAB.get(v, "M0 同义改写（G9/G10 × stability_t0）"), nu, ct(r1("coerr", v), sign=False),
                      f"{_r(r1('ratio_indep', v), 1)}", f"{_r(r1('ratio_eb', v))}（{_gt1(r1('ratio_eb', v))}）",
                      f"{_r(r1('ratio_lp', v))}（{_gt1(r1('ratio_lp', v))}）",
                      f"{r1('infl_eb', v)['est']:.1f} / {r1('infl_lp', v)['est']:.1f}",
                      f"{r1('mis_eb', v)['est'] * 100:.2f} / {lp * 100:.2f}" if lp is not None else "—"])
    PV = A["pair_by_version"] | A["pair_by_version_m0"]
    rowsp = [[RLAB.get(v, "M0"), *(f"{PV[v][x]['min']:.1f} / {PV[v][x]['median']:.1f} / {PV[v][x]['max']:.1f}" for x in ("indep", "eb", "lp")),
              PV[v]["n_pairs_zero_coerr"]] for v in HV + ["M0"]]
    pr = lambda x: f"{S1[f'pairrng_{x}|min']['est']:.1f}–{S1[f'pairrng_{x}|max']['est']:.1f}"
    sig_eb = [m98.VLAB[v] for v in HV if S1[f"ratio_eb|{v}"]["ci"][0] > 1]
    sig_lp = [m98.VLAB[v] for v in HV if S1[f"ratio_lp|{v}"]["ci"][0] > 1]
    rows9 = []
    for s in SUBS:
        for v in HV:
            e = L["excess"][s][v]
            rows9.append([("全部项" if s == "all" else "全票项") if v == "gold" else "", m98.VLAB[v], ct(S2[f"eta|{s}|{v}"], sign=False),
                          f"{S2[f'Fs|{s}|{v}']['est'] * 100:.2f}", ct(S2[f"exs|{s}|{v}"]), ct(S2[f"Fe|{s}|{v}"], sign=False),
                          f"<b>{ct(S2[f'exe|{s}|{v}'])}</b>", _iv(L["floor"][s][v], sign=False),
                          _iv(e and e["ident_set"]), _iv(e and e["outer_ci"]),
                          f"{S2[f'shs|{s}|{v}']['est']:.0%} / {S2[f'she|{s}|{v}']['est']:.0%}"])
    rowsd = [[m98.VLAB[k_], ct(S2[f"deta|all|{k_}"]), ct(S2[f"dexs|all|{k_}"]), f"<b>{ct(S2[f'dexe|all|{k_}'])}</b>",
              _iv(L["dexcess"]["all"][k_]["ident_set"]), f"<b>{ct(S2[f'deta|unan|{k_}'])}</b>", ct(S2[f"dexe|unan|{k_}"]),
              _iv(L["dexcess"]["unan"][k_]["ident_set"]), _iv(L["dexcess"]["unan"][k_]["outer_ci"])] for k_ in MK]
    ex0 = lambda r: r["ci"][0] > 0
    above_e = [m98.VLAB[v] for v in HV if ex0(S2[f"exe|all|{v}"])]
    below_e = [m98.VLAB[v] for v in HV if S2[f"exe|all|{v}"]["ci"][1] < 0]
    fe_ge = [m98.VLAB[v] for v in HV if S2[f"Fe|all|{v}"]["est"] >= S2[f"eta|all|{v}"]["est"]]
    un_e = [m98.VLAB[v] for v in HV if ex0(S2[f"exe|unan|{v}"])]
    un_lp = [m98.VLAB[v] for v in HV if L["excess"]["unan"][v] and L["excess"]["unan"][v]["ident_set"][0] > 0]
    un_lpo = [m98.VLAB[v] for v in HV if L["excess"]["unan"][v] and L["excess"]["unan"][v]["outer_ci"][0] > 0]
    d_sig = lambda key: [m98.VLAB[k_] for k_ in MK if m98.excl0(S2[f"{key}|{k_}"]["ci"])]
    gold = lambda x: _r(S1[f"ratio_{x}|gold"], 1)
    S = [f"<h2>11 数学家审阅复算 R8 / R9（v0.5.1 审阅 B1、M1）：同错倍数与地板都依赖“5 票 = 真值”</h2>",
         "<p>问题（B1）：第 9 节的同错倍数 = 全票项上 judge 两两同时与 5 票相反的频率 / 两人边际错误率之积，默认 5 票全票就是真值。"
         "若全票与人类总体真多数相反（概率 mis），两个都判对真多数的 judge 会同时“与全票相反”——即使给定真多数时二者独立，"
         "同错频率也大于边际之积，比值混入了参照错误。问题（M1）：第 9 节扣的“地板”是看得到这 5 票的样本多数判定者，违反 A1，"
         "是 LP 识别区间的下端；“写法只在复合化上显著放大”用的是原始 Δσ̂²_η，其中含地板本身的变化。</p>"
         "<p>做法：同一批行（主网格单次判定、9 judge、m ≥ 2，与第 1、9 节逐位相同），只换零模型与地板。"
         "R8 零模型改为“给定真多数时 judge 独立”：P(两人同与样本多数相反) = mis·(1−g_a)(1−g_b) + (1−mis)·g_a g_b，"
         "g = judge 相对真多数的错误率，由格内（judge × 版本）边际错误率反解 g = (f − m̄)/(1 − 2m̄)（<code>identifiability.coerror_truth_null</code>）。"
         "mis 两种取法：EB = Beta-二项后验 P(样本多数 ≠ 真多数 | k)（<code>majority_mismatch_prob</code>，α、β 每次重抽内现拟合）；"
         "LP 最坏 = 第 9 节 lp_unan_z196 的上端点（与票数分布相容的任何先验下，全票项上真多数与全票相反比例的上确界）。"
         "零模型预期关于 mis 单调增（<code>truth_null_pair_prob</code>：dT/dmis = (1−2f_a)(1−2f_b)/(1−2mis)³ &gt; 0），且格内 g 固定时只依赖 mis 的均值，"
         "故上端点给出最小的比值——这是“最坏情形”的确切含义（另一个前提：judge 相对真多数的错误率在格内与 mis 无关）。"
         "R9 并列三种地板：样本多数（第 9 节现口径）、EB 真多数（<code>oracle_floor_eb</code>，与 5 票独立）、LP 区间（lp_*_z196，不重抽）；"
         "写法放大改以 Δ(σ̂²_η − 地板) 与全票项上的 Δσ̂²_η 检验，LP 下 Δ 的外包区间用 <code>excess_diff_bounds</code>（两版本地板独立取最坏，偏保守）。"
         f"CI：任务簇 bootstrap B = {A['meta']['B']}，种子与第 9 节相同（{A['meta']['seed']}）；原比值与第 9 节 ceu_ratio 点估计与 CI 逐位相同（json check_vs_122）。"
         "M0 一行为补充：G9/G10 的 M0 人类 5 票 × stability_t0 臂第 1 次判定（同 9 judge），同一套函数，LP 界按第 9 节同式现算。"
         f"产出 <code>results/analysis/131_coerror_reference_adjust.json</code>（{A['meta']['generated_at']}）、"
         f"<code>results/analysis/132_floor_reference_compare.json</code>（{C['meta']['generated_at']}）；脚本同名 .py，本节由 "
         "<code>132_floor_reference_compare.py --stage report</code> 追加。新函数单测 <code>tests/test_review_math.py</code>。</p>",
         figure(img, "(a) 三种零模型下的同错倍数（灰 = 原比值，蓝 = EB 调整，红 = LP 最坏情形；竖线 = 1）；"
                     "(b)(c) 实测 σ̂²_η 与三种地板（黑竖线 = 样本多数地板，蓝方块 = EB 真多数地板及其 CI，灰条 = LP 区间）；"
                     "(d) 逐算子 Mk − 金标准：全部项上原始 Δσ̂²_η、扣 EB 地板后的 Δ，与全票项上的 Δσ̂²_η。"),
         "<h3>11.1 R8：全票项同错倍数（×10⁻² 的为同错频率）</h3>",
         table(["版本", "全票项数", "两两同错频率", "原比值（第 9 节）", "EB 调整比值", "LP 最坏比值", "参照错误本身的倍数 EB / LP", "mis（%）EB / LP 上端"], rows8),
         ul([f"口径核对：论文“9–21 倍”是第 9 节<b>逐版本合并比值的版本间范围</b>（最小 {m98.VLAB['M5']} {S1['ratio_indep|M5']['est']:.1f}、"
             f"最大 {m98.VLAB['M2']} {S1['ratio_indep|M2']['est']:.1f}），不是 judge 逐对的范围；全部版本合并后 36 对的逐对原比值为 {pr('indep')}。",
             f"EB 调整后各版本为 {min(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f}–{max(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f} 倍"
             f"（全部版本合并 {_r(S1['ratio_eb|all'])}）；CI 下限 &gt; 1 的版本：{'、'.join(sig_eb) or '无'}，其余含 1。"
             f"金标准 {gold('indep')} → {gold('eb')}：参照错误本身就能造出 {S1['infl_eb|gold']['est']:.1f} 倍的“同错”（第 7 列）。",
             f"LP 最坏情形下只有 {'、'.join(sig_lp) or '无'} 的 CI 下限 &gt; 1（{_r(S1['ratio_lp|M1'])}）；全部版本合并 {_r(S1['ratio_lp|all'])}；"
             f"去自包含 {S1['ratio_lp|M3']['est']:.2f}、负向化 {S1['ratio_lp|M4']['est']:.2f} 点估计低于 1。"
             f"负向化在 LP 上端点下有 {int(S1['clip_lp|M4']['est'])} 个 judge 的边际错误率低于 mis 上端（零模型对它们不可行，g 截到 0，比值因此偏保守地小）。",
             f"逐对（全部版本合并、36 对）：原比值 {pr('indep')}、EB {pr('eb')}、LP {pr('lp')}；逐版本的逐对范围见下表（全票项上同错次数少，只作描述）。",
             f"M0（补充）：原比值 {_r(S1['m0:ratio_indep|M0'], 1)}、EB {_r(S1['m0:ratio_eb|M0'])}、LP {_r(S1['m0:ratio_lp|M0'])}，"
             f"只有 {n1['m0_unan_items']} 个全票项，区间宽。",
             "与审稿人点估计（EB 约 3.7、5.5、4.0、2.7、2.35、3.6；LP 约 1.41、2.7、1.11、0.79、0.68、1.68）一致到小数点后一位；本节补上了任务簇区间。"]),
         table(["版本", "逐对原比值 最小 / 中位 / 最大", "逐对 EB", "逐对 LP", "同错为 0 的对数"], rowsp),
         "<h3>11.2 R9：σ̂²_η 超出哪一种地板（×10⁻²）</h3>",
         table(["项集", "版本", "实测 σ̂²_η", "样本多数地板", "超出（样本多数）", "EB 真多数地板", "超出（EB）", "LP 地板区间",
                "超出（LP 识别集）", "超出（LP 外包 CI）", "超出占 D：样本 / EB"], rows9),
         ul([f"全部项：EB 真多数地板点估计不低于实测的版本：{'、'.join(fe_ge) or '无'}；超出 EB 地板显著 &gt; 0 的：{'、'.join(above_e) or '无'}，"
             f"显著 &lt; 0 的：{'、'.join(below_e) or '无'}。LP 识别集在六个版本上都跨过 0：全部项上的 σ̂²_η 是否超出地板取决于参照，"
             "“超出部分显著”“0%–25%”只对样本多数地板成立。",
             f"全票项：样本多数地板为 0、EB 地板 {min(S2[f'Fe|unan|{v}']['est'] for v in HV) * 100:.2f}–{max(S2[f'Fe|unan|{v}']['est'] for v in HV) * 100:.2f}；"
             f"超出 EB 地板显著 &gt; 0：{'、'.join(un_e) or '无'}；LP 识别集整体 &gt; 0：{'、'.join(un_lp) or '无'}；"
             f"连同抽样误差的外包 CI 仍 &gt; 0：{'、'.join(un_lpo) or '无'}。"]),
         "<h3>11.3 R9：写法放大，逐算子 Mk − 金标准（×10⁻²）</h3>",
         table(["算子", "全部项 Δσ̂²_η（原始）", "Δ 超出（样本多数）", "Δ 超出（EB）", "Δ 超出（LP 识别集）",
                "全票项 Δσ̂²_η", "全票项 Δ 超出（EB）", "全票项 LP 识别集", "全票项 LP 外包 CI"], rowsd),
         ul([f"全部项：原始 Δσ̂²_η 显著的算子 {'、'.join(d_sig('deta|all')) or '无'}；扣样本多数地板后 {'、'.join(d_sig('dexs|all')) or '无'}；"
             f"扣 EB 地板后 {'、'.join(d_sig('dexe|all')) or '无'}（复合化 {ct(S2['dexe|all|M1'])}）。LP 下 Δ 的识别集都跨过 0。",
             f"全票项：Δσ̂²_η 显著的算子 {'、'.join(d_sig('deta|unan')) or '无'}（复合化 {ct(S2['deta|unan|M1'])}），扣 EB 地板后不变"
             f"（{ct(S2['dexe|unan|M1'])}）；LP 识别集 {_iv(L['dexcess']['unan']['M1']['ident_set'])} 不含 0，加上抽样误差的外包区间"
             f" {_iv(L['dexcess']['unan']['M1']['outer_ci'])} 含 0（两版本地板独立取最坏，偏保守）。"]),
         "<h3>11.4 结论层变化</h3>",
         ul([f"<b>B1</b>：“9–21 倍”改为依赖参照的读数。扣掉参照错误（EB）后 {min(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f}–"
             f"{max(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f} 倍，{'、'.join(sig_eb)}仍显著 &gt; 1；最坏情形下显著 &gt; 1 的只有{'、'.join(sig_lp) or '无'}，"
             f"全部版本合并{'仍 &gt; 1' if S1['ratio_lp|all']['ci'][0] > 1 else '含 1'}。“不依赖比例参照”一句只对比例尺度成立，对“全票 = 总体多数”仍依赖。",
             "<b>M1</b>：全部项上“σ̂²_η 超出地板”只对样本多数地板成立；换成与 5 票独立的真多数地板（EB）后显著超出的版本："
             f"{'、'.join(above_e) or '无'}，LP 识别集{'都跨过 0（不可识别）' if all(L['excess']['all'][v] is None or L['excess']['all'][v]['ident_set'][0] <= 0 <= L['excess']['all'][v]['ident_set'][1] for v in HV) else '并非都跨过 0'}。"
             f"不依赖这一选择的证据只剩全票项：{'、'.join(un_e)}超出 EB 地板，{'、'.join(un_lpo) or '无'}在最保守的外包区间下仍超出。",
             f"<b>写法放大</b>：全票项上显著放大的算子——原始 Δ：{'、'.join(d_sig('deta|unan')) or '无'}；扣 EB 地板：{'、'.join(d_sig('dexe|unan')) or '无'}；"
             f"LP 识别集不含 0：{'、'.join(m98.VLAB[k_] for k_ in MK if L['dexcess']['unan'][k_]['ident_set'][0] > 0) or '无'}。"
             f"全部项上复合化的 Δ 在样本多数地板下{'显著' if m98.excl0(S2['dexs|all|M1']['ci']) else '含 0'}、EB 地板下{'显著' if m98.excl0(S2['dexe|all|M1']['ci']) else '含 0'}；"
             f"负向化在全部项上原始 / 样本多数 / EB 三种口径下{'都显著缩小' if all(S2[f'{x}|all|M4']['ci'][1] < 0 for x in ('deta', 'dexs', 'dexe')) else '并非都显著'}，"
             f"全票项上{'显著' if m98.excl0(S2['deta|unan|M4']['ci']) else '不显著'}。"])]
    box = (f'<div class="pending"><b>{TAG}（develop agent（数学家审阅复算），工单 math-review-recompute.md）</b>：'
           f"第 9 节的同错倍数默认“5 票全票 = 真值”；扣掉全票与总体真多数相反带来的同错后（EB），各版本为 "
           f"{min(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f}–{max(S1[f'ratio_eb|{v}']['est'] for v in HV):.1f} 倍（原 "
           f"{min(S1[f'ratio_indep|{v}']['est'] for v in HV):.0f}–{max(S1[f'ratio_indep|{v}']['est'] for v in HV):.0f} 倍），最坏情形下显著 &gt; 1 的只有{'、'.join(sig_lp) or '无'}；"
           f"全部项上 σ̂²_η 换成真多数地板后显著超出的版本：{'、'.join(above_e) or '无'}；全票项上的超出与“复合化放大”"
           f"{'不受影响' if S2['dexe|unan|M1']['ci'][0] > 0 else '也变了'}。详见第 11 节。</div>")
    return "".join(S), box


def plain_section(A: dict, C: dict) -> tuple[str, str]:
    """人话版发现八（只读 json）→ (节, 开头指引框)。"""
    ZH = {"gold": "原判据", "M1": "复合化", "M2": "主观化", "M3": "去自包含", "M4": "负向化", "M5": "粗粒化"}   # 同 98b.ZH
    S1, S2 = A["stats"], C["stats"]
    plt = m98._plt()
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    yv = np.arange(len(HV))[::-1]
    for o, (x, c, lab) in enumerate((("indep", "#bfbfbf", "原来的算法（把 5 人全票当真相）"), ("eb", "#4c78a8", "扣掉“5 人全票也会错”之后"),
                                     ("lp", "#e45756", "最悲观的算法"))):
        ax.plot([S1[f"ratio_{x}|{v}"]["est"] for v in HV], yv + (1 - o) * .22, "o", color=c, ms=8, label=lab)
    ax.axvline(1, color="#333", lw=1)
    ax.text(1.03, yv[0] + .45, "1 倍 = 各错各的", fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks(yv, [ZH[v] for v in HV])
    ax.set_xlabel("judge 两两一起错的次数是“各错各的”该有的几倍（对数轴）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    img = m98.fig_png(plt, fig)
    e = lambda x, v: S1[f"ratio_{x}|{v}"]["est"]
    rng = lambda x: f"{min(e(x, v) for v in HV):.0f}–{max(e(x, v) for v in HV):.0f}"
    sig_eb = [ZH[v] for v in HV if S1[f"ratio_eb|{v}"]["ci"][0] > 1]
    un_e = [ZH[v] for v in HV if S2[f"exe|unan|{v}"]["ci"][0] > 0]
    lt1 = [ZH[v] for v in HV if e("lp", v) < 1]
    sig_lp = [ZH[v] for v in HV if S1[f"ratio_lp|{v}"]["ci"][0] > 1]
    above_e = [ZH[v] for v in HV if S2[f"exe|all|{v}"]["ci"][0] > 0]
    sec = f"""
<h2>发现八（2026-10-19 数学家审阅复算）：“一起错十几倍”要打折，但复合化上的结论站得住</h2>
<figure><img src="{img}" alt="同错倍数三种算法"></figure>
<p class="big">发现七说：在 5 个人全都同意的题上，9 个 judge 两两一起站到 5 个人对面的次数，是“各错各的”时的 {rng('indep')} 倍。
数学家审阅指出这里默认了“5 个人全同意 = 真相”。可 5 个人全同意也有很小的概率和全体标注员的多数相反；
这种题上，两个都判对了的 judge 会一起被算成“错”——这部分“一起错”是参照带来的，不是 judge 串通。</p>
<p class="big">把这部分扣掉（蓝色）：倍数降到约 {min(e('eb', v) for v in HV):.1f}–{max(e('eb', v) for v in HV):.1f} 倍，
{'、'.join(sig_eb)}仍然明显大于 1；按最悲观的算法（红色，取数据允许的最坏情况），明显大于 1 的只剩{'、'.join(sig_lp) or '无'}（复合化约 {e('lp', 'M1'):.1f} 倍），
{'、'.join(lt1) or '没有一种写法'}掉到 1 以下。所以论文里“9–21 倍”要改成带前提的说法，可改为“扣掉参照错误后约 2–6 倍，最坏情况下复合化仍超出”（怎么写由你定）。</p>
<p class="big">同一个问题也出现在“扣地板”上：发现七扣掉的是“照抄这 5 个人多数票的完美 judge”，它偷看了人的票。
换成不偷看、只照抄全体标注员多数的完美 judge，在所有题上它的“一起偏”就和实测差不多大甚至更大，
“超出地板”在所有题上{'只剩' + '、'.join(above_e) + '成立' if above_e else '都不再成立'}。只看 5 人全票的题，{'、'.join(un_e)}仍超出，复合化把它放大这一条也不受影响。</p>
"""
    box = (f'<div class="box big"><b>2026-10-19 补充（发现八）：</b>“judge 一起错十几倍”默认了“5 人全票 = 真相”，扣掉这一假设带来的部分后约 '
           f"{min(e('eb', v) for v in HV):.1f}–{max(e('eb', v) for v in HV):.1f} 倍，最坏情况下明显超出的只剩{'、'.join(sig_lp) or '无'}；“扣地板后还剩一截”只在 5 人全票的题上成立。</div>")
    return sec, box


def stage_report() -> None:
    """把第 11 节 / 发现八追加进 F1.1.2 两版报告（有标记则原位替换），并在技术版版本记录登记一行。"""
    A, C = json.loads(J131.read_text("utf-8")), json.loads(OUT.read_text("utf-8"))
    now = time.strftime("%Y-%m-%d %H:%M")
    sec, box = tech_section(A, C)
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, '<p class="meta">模型（本文）')
    last = m98.read_version_log(TECH)[-1]
    S1 = A["stats"]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（develop agent（数学家审阅复算），工单 openspec/changes/paper-rewrite/math-review-recompute.md R8/R9，"
               "依据 v0.5.1 数学家审阅 B1、M1）：新增第 11 节与摘要后指引框：同错倍数改用“给定真多数时独立”的零模型（EB 与 LP 最坏情形，"
               "带任务簇区间）、σ̂²_η 并列样本多数 / EB 真多数 / LP 三种地板、写法放大改以 Δ(σ̂²_η − 地板) 与全票项 Δσ̂²_η 检验。"
               f"金标准同错倍数 {S1['ratio_indep|gold']['est']:.1f} → EB {S1['ratio_eb|gold']['est']:.1f} / LP {S1['ratio_lp|gold']['est']:.2f}。"
               "第 0–10 节数字不变（131/132 json 与第 9 节逐位核对）；本节由 132_floor_reference_compare.py --stage report 追加，"
               "100 重新生成本报告后须重跑")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(A, C)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现八由 <code>experiments/analysis/132_floor_reference_compare.py --stage report</code> 追加'
                            f"（develop agent（数学家审阅复算），{now}），数字读 131 / 132 的 json，与技术版第 11 节同源。</p>", "<h2>还没搞清楚的</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>我们想验证什么</h2>")
    libio.atomic_write_text(PLAIN, p)
    print(f"[报告] {TECH}\n[报告] {PLAIN}")


if __name__ == "__main__":
    main()
