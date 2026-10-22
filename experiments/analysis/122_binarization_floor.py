#!/usr/bin/env python3
"""评审复算 R1（v0.4 第 1 轮白队 M3）：共享偏差 σ̂²_η 的“二值化地板”。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 14:05
工单：openspec/changes/paper-rewrite/review-r1-recompute.md R1。

问题：σ²_η 以人类**比例** q 为参照；温度 0 的 judge 只输出 0/1。一个永远给出人类多数答案的 oracle 面板，
d = 1{q̂>½} − q̂ 在 judge 间完全相同，σ̂²_η > 0 纯属定义（`identifiability.binarization_floor`：
逐项 f = a(a−1)/(m(m−1))，a = 少数票数，只有 5 人 3:2 的项贡献 0.1）。
做法：F1.1.2 主估计的同一批行（主网格单次判定，9 judge，m ≥ 2）、同一估计量（`formulas.shared_item_var`，
按 judge × 版本 去均值、扣人类二项噪声），换成三种面板：
    real    真实面板
    oracle  每个 judge 的判定换成人类多数票（缺失结构与 real 相同）
    null    零模型：每行以多数票为中心，按该 judge × 版本 的“与人类多数不一致率”独立翻转（无超出各自准确率的共有误差）；
            另给按 judge × 版本 × 共识层（少数票数 a）校准的版本 null_s（judge 在分歧项上更常错这一点也给零模型）
报 σ̂²_η、超出量 real − oracle / real − null，与占比 s_η = σ̂²_η / D、(σ̂²_η − 地板) / D（D = 真实面板的
mean_j[Var(d) − 人类噪声] = ev1 + σ²_ε，F1.1.2 Jshev 的分母）；另报只在人类全票（5/5、0/5）项上的 σ̂²_η（地板为 0）。
CI：任务簇 bootstrap B = 2000（重抽内同一 task 的拷贝作不同项；零模型每次重抽现抽翻转并现估翻转率）。
产出：results/analysis/122_binarization_floor.json
用法：.venv/bin/python experiments/analysis/122_binarization_floor.py [--b 2000]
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
from lib import formulas as F, grid, identifiability as I, io as libio, stats as S  # noqa: E402

_sp = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(m98)

OUT = REPO / "results/analysis/122_binarization_floor.json"
AUTHOR = "develop agent（评审复算 R1–R7）"
HV, MIN_N = m98.HV, m98.MIN_N
B, SEED = 2000, 20261019
N_NULL = 200                        # 全样本上零模型的重复次数（点估计 = 均值，另报 95% 模拟范围）
PANELS = ["real", "oracle", "null"]
SUBS = ["all", "unan", "split"]     # 全部项 / 人类全票项（m = 5 且 5:0）/ 其余（有分歧或 m < 5）


def load() -> tuple[pd.DataFrame, list, dict]:
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    models = grid.panel(m98.PANEL)
    H, hinfo = m98.load_human(m96)
    J, _ = m98.load_single(H, models)
    J = J[J["m"] >= 2].reset_index(drop=True)                 # 与 100 spec_eta_single 的 base（ok_m）同口径
    return J, models, hinfo


def panel_stats(d, it, gi, hn, keep_cell) -> tuple[float, float]:
    """(σ̂²_η, D)：σ̂²_η 用 `formulas.shared_item_var`；D = 合格 judge × 版本 格的 Var(d) − 人类噪声 的均值
    （`formulas.single_shot_item_var(·, 0, ·)`，与 100 的 A[2] 同式），格内 < MIN_N 行不进 D（同 100）。"""
    if len(d) < 2:
        return np.nan, np.nan
    eta = F.shared_item_var(d, it, gi, hn)["sigma2_eta"]
    if not keep_cell:
        return eta, np.nan
    _, ci = np.unique(gi, return_inverse=True)
    o = np.argsort(ci, kind="stable")
    cuts = np.searchsorted(ci[o], np.arange(ci.max() + 2))
    raws = [F.single_shot_item_var(d[o[a:b]], 0.0, hn[o[a:b]]) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= max(MIN_N, 2)]
    return eta, (float(np.mean(raws)) if raws else np.nan)


def build(J: pd.DataFrame, models: list):
    """bootstrap 统计量：逐子集（全部 / 全票 / 其余）× 版本，三种面板的 σ̂²_η、超出量、占比；同错超额（`shared_error_excess`）。"""
    vi = J["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    y, q = J["y"].to_numpy(float), J["q"].to_numpy(float)
    k, m = J["k"].to_numpy(float), J["m"].to_numpy(float)
    hn = q * (1 - q) / (m - 1)
    maj = I.majority_oracle_votes(q)
    agree = F.majority_agreement(y, q)
    a = np.minimum(k, m - k).astype(int)
    unan = I.unanimous_mask(k, m)
    sub_mask = {"all": np.ones(len(J), bool), "unan": unan, "split": ~unan}
    cell = mi * len(HV) + vi
    cell_s = cell * 3 + np.minimum(a, 2)                       # judge × 版本 × 共识层（少数票 0 / 1 / ≥2）
    names = [f"{p}|{s}|{v}|{x}" for p in PANELS for s in SUBS for v in HV for x in ("eta", "D")]
    names += [f"{x}|{s}|{v}" for x in ("ex_or", "ex_nu", "sh", "sh_or", "sh_nu", "fl_or", "fl_nu") for s in SUBS for v in HV]
    names += [f"ce_{x}|{v}" for x in ("coerr", "null", "excess", "ratio") for v in HV]
    names += [f"ceu_{x}|{v}" for x in ("coerr", "null", "excess", "ratio") for v in HV]      # 只在人类全票项上

    def fn(idx, rng):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        ys = {"real": y[idx], "oracle": maj[idx],
              "null": I.independent_flip_votes(maj[idx], I.cell_flip_prob(agree[idx], cell[idx]), rng)}
        out = {}
        for b_, v in enumerate(HV):
            for s in SUBS:
                msk = (vi[idx] == b_) & sub_mask[s][idx]
                for p in PANELS:
                    dd = ys[p][msk] - q[idx][msk]
                    out[f"{p}|{s}|{v}|eta"], out[f"{p}|{s}|{v}|D"] = panel_stats(
                        dd, it[msk], cell[idx][msk], hn[idx][msk], keep_cell=(p == "real"))
                e, D = out[f"real|{s}|{v}|eta"], out[f"real|{s}|{v}|D"]
                for t, p in (("or", "oracle"), ("nu", "null")):
                    fe = I.floor_excess(e, out[f"{p}|{s}|{v}|eta"], D)
                    out[f"ex_{t}|{s}|{v}"], out[f"sh_{t}|{s}|{v}"] = fe["excess"], fe["share_excess"]
                    out[f"fl_{t}|{s}|{v}"] = out[f"{p}|{s}|{v}|eta"] / D
                out[f"sh|{s}|{v}"] = e / D
            mv = vi[idx] == b_
            ce = I.shared_error_excess(1 - agree[idx][mv], it[mv], cell_s[idx][mv])
            mu = mv & unan[idx]
            cu = I.shared_error_excess(1 - agree[idx][mu], it[mu], cell_s[idx][mu])
            for x in ("coerr", "null", "excess", "ratio"):
                out[f"ce_{x}|{v}"], out[f"ceu_{x}|{v}"] = ce[x], cu[x]
        return np.array([out[nm] for nm in names], float)
    return names, fn, dict(vi=vi, a=a, unan=unan, items=items, m=m, k=k, q=q, maj=maj, hn=hn, mi=mi, y=y)


def true_majority_floor(J: pd.DataFrame) -> dict:
    """“真多数”oracle（o = 1{q > ½}，q 为人类总体倾向）的地板：m = 5 项上的识别区间（`oracle_floor_bounds`，
    逐 k 容差 0 / 1.96·SE）与 Beta-二项模型口径的点值（`oracle_floor_eb`；f > 0 为以真多数为中心的独立翻转零模型）。"""
    H = J.drop_duplicates("item_id")
    H5 = H[H["m"] == 5]
    out = {}
    for v in HV:
        h, h5 = H[H["version"] == v], H5[H5["version"] == v]
        kk, mm = h["k"].to_numpy(float), h["m"].to_numpy(float)
        al, be = F.beta_binomial_fit(kk.astype(int), mm.astype(int))
        P, se = I.vote_dist_tol(h5["k"].to_numpy(int))      # se 已乘 1.96
        um = I.unanimous_mask(kk, mm)
        pi = I.true_majority_prob(kk, mm, al, be)
        e_mis = float(np.mean(np.abs(I.majority_oracle_votes(kk / mm) - pi)))      # 样本多数 ≠ 真多数 的期望占比
        dis = float(1 - F.majority_agreement(J.loc[J["version"] == v, "y"].to_numpy(float), J.loc[J["version"] == v, "q"].to_numpy(float)).mean())
        f = I.deconvolve_flip(dis, e_mis)
        r = {"alpha": al, "beta": be, "n_m5": int(len(h5)), "vote_dist": P.tolist(),
             "eb_oracle_all": I.oracle_floor_eb(kk, mm, al, be), "eb_oracle_unan": I.oracle_floor_eb(kk[um], mm[um], al, be),
             "eb_null_all": I.oracle_floor_eb(kk, mm, al, be, flip=f), "eb_null_unan": I.oracle_floor_eb(kk[um], mm[um], al, be, flip=f),
             "flip_true": f, "disagree_sample": dis, "e_sample_vs_true": e_mis,
             "eb_mis_unan": float(np.mean(np.abs(I.majority_oracle_votes(kk[um] / mm[um]) - pi[um]))),
             "eb_ce_oracle": I.oracle_coerror_eb(kk, mm, al, be), "eb_ce_null": I.oracle_coerror_eb(kk, mm, al, be, flip=f),
             "eb_ce_oracle_unan": I.oracle_coerror_eb(kk[um], mm[um], al, be)}
        for z, nm in ((0.0, "z0"), (1.959964, "z196")):
            for un, sn in ((False, "all"), (True, "unan")):
                b = I.oracle_floor_bounds(P, tol=se if z else 1e-4, unanimous=un)
                r[f"lp_{sn}_{nm}"] = [b["lo"], b["hi"]] if b["feasible"] else None
        out[v] = r
    return out


def descriptive(J: pd.DataFrame, models: list, X: dict) -> dict:
    """逐版本：项数、共识层构成、闭式地板（9 judge 齐全项上与 shared_item_var 逐位核对）、σ̂²_η 的逐项贡献按共识层拆分。"""
    out = {}
    for b_, v in enumerate(HV):
        r = np.flatnonzero(X["vi"] == b_)
        Hv = J.iloc[r].drop_duplicates("item_id")
        av, mv = np.minimum(Hv["k"], Hv["m"] - Hv["k"]).to_numpy(), Hv["m"].to_numpy()
        lay = {"5:0": int(((mv == 5) & (av == 0)).sum()), "4:1": int(((mv == 5) & (av == 1)).sum()),
               "3:2": int(((mv == 5) & (av == 2)).sum()), "m<5": int((mv < 5).sum())}
        # 9 judge 齐全项：闭式 vs 估计量
        cnt = J.iloc[r].groupby("item_id")["model"].transform("size").to_numpy()
        full = r[cnt == len(models)]
        Hf = J.iloc[full].drop_duplicates("item_id")
        cf = I.binarization_floor(Hf["k"].to_numpy(float), Hf["m"].to_numpy(float))
        ef = F.shared_item_var(X["maj"][full] - X["q"][full], X["items"][full], X["mi"][full], X["hn"][full])["sigma2_eta"]
        # 真实面板 σ̂²_η 的逐项贡献（项均 两两乘积 − 人类噪声）按共识层汇总：Σ_层 贡献 / n_items = σ̂²_η
        dc, _ = F._center_by_judge(X["y"][r] - X["q"][r], X["mi"][r])
        ii = pd.factorize(J["item_id"].iloc[r])[0]
        kk = np.bincount(ii).astype(float)
        s1, s2 = np.bincount(ii, dc), np.bincount(ii, dc * dc)
        hh = np.bincount(ii, X["hn"][r]) / kk
        ok = kk >= 2
        contrib = np.where(ok, (s1 ** 2 - s2) / np.maximum(kk * (kk - 1), 1) - hh, 0.0)
        first = pd.Series(np.arange(len(r))).groupby(ii).first().to_numpy()
        ai, mi_ = X["a"][r][first], X["m"][r][first]
        lab = np.where(mi_ < 5, "m<5", np.array(["5:0", "4:1", "3:2"])[np.minimum(ai, 2)])
        n_ok = int(ok.sum())
        out[v] = {"n_items": int(len(Hv)), "layers": lay, "share_32": lay["3:2"] / len(Hv),
                  "n_items_full9": int(len(Hf)), "floor_closed_full9": cf, "floor_estimator_full9": float(ef),
                  "eta_contrib_by_layer": {L: float(contrib[ok & (lab == L)].sum() / n_ok) for L in ("5:0", "4:1", "3:2", "m<5")},
                  "agree_by_layer": {L: float(F.majority_agreement(X["y"][r], X["q"][r])[np.isin(ii, np.flatnonzero(lab == L))].mean())
                                     for L in ("5:0", "4:1", "3:2", "m<5") if (lab == L).any()}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    t0 = time.time()
    J, models, hinfo = load()
    names, fn, X = build(J, models)
    print(f"[装载] {len(J)} 行（m ≥ 2）、{J['item_id'].nunique()} 项、{J['task'].nunique()} task（{time.time() - t0:.0f}s）", flush=True)
    full = np.arange(len(J))
    rng0 = np.random.default_rng(SEED)
    reps = np.array([fn(full, rng0) for _ in range(N_NULL)])           # real / oracle 每次相同，只有零模型在变
    point = reps.mean(0)
    sim_lo, sim_hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
    print(f"[点估计] 零模型 {N_NULL} 次（{time.time() - t0:.0f}s）；bootstrap B = {arg.b}", flush=True)
    rng = np.random.default_rng(SEED + 1)
    draws = S.joint_cluster_bootstrap({"J": J["task"].tolist()}, {"x": ("J", lambda idx: fn(idx, rng))}, b=arg.b,
                                      rng=np.random.default_rng(SEED))["x"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = {}
        for c, nm in enumerate(names):
            lo, hi = S.percentile_ci(draws[:, c])
            res[nm] = {"est": float(point[c]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(draws[:, c]),
                       "sim95": [float(sim_lo[c]), float(sim_hi[c])], "n_valid": int(np.isfinite(draws[:, c]).sum())}
    ref = json.loads((REPO / "results/analysis/100_four_layer_g1g8.json").read_text("utf-8"))["stats"]
    check = {v: {"etaJ_100": ref[f"etaJ|{v}"]["est"], "real_122": res[f"real|all|{v}|eta"]["est"],
                 "Jshev_100": ref[f"Jshev|{v}"]["est"], "sh_122": res[f"sh|all|{v}"]["est"]} for v in HV}
    out = {"meta": {"script": "experiments/analysis/122_binarization_floor.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "n_null": N_NULL,
                    "cluster": "task", "panel": m98.PANEL, "models": models, "human_tag": hinfo["tag"],
                    "work_order": "openspec/changes/paper-rewrite/review-r1-recompute.md R1",
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "items": int(J["item_id"].nunique()), "tasks": int(J["task"].nunique()),
                 "items_by_version": {v: int(J.loc[J["version"] == v, "item_id"].nunique()) for v in HV},
                 "unan_items_by_version": {v: int(J.loc[(J["version"] == v) & X["unan"], "item_id"].nunique()) for v in HV}},
           "check_vs_100": check, "desc": descriptive(J, models, X), "true_majority": true_majority_floor(J), "stats": res}
    libio.atomic_write_json(Path(arg.out), out, indent=1, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()


# ================================================================ 报告节（F1.1.2 技术版第 9 节 / 人话版发现七调用；只读本脚本的 json）
J122 = OUT
R1TAG = "2026-10-19 评审复算 R1（二值化地板）"


def load_json() -> dict | None:
    return json.loads(J122.read_text("utf-8")) if J122.exists() else None


def fig_floor(R: dict, plt, fig_png, errbar, vlab: dict, colors=("#7a1f22", "#9d9d9d", "#59a14f")) -> str:
    """(a) 全部项：真实面板 σ̂²_η（点 + CI）与两种地板（oracle、独立翻转零模型）；(b) 人类全票项：真实面板 σ̂²_η 与
    “真多数”oracle 地板的无模型上界（灰带 = 识别区间，逐 k 容差 0 / 1.96·SE）。"""
    St, TM = R["stats"], R["true_majority"]
    yv = np.arange(len(HV))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    errbar(ax[0], yv + .15, [St[f"real|all|{v}|eta"] for v in HV], 100, colors[0], "o", "真实面板 $\\hat\\sigma^2_\\eta$")
    ax[0].plot([St[f"oracle|all|{v}|eta"]["est"] * 100 for v in HV], yv, "|", color="#333", ms=14, mew=2.2, label="多数票 oracle 地板（定义性）")
    ax[0].plot([St[f"null|all|{v}|eta"]["est"] * 100 for v in HV], yv - .15, "|", color=colors[2], ms=12, mew=2, label="独立翻转零模型")
    for i, v in enumerate(HV):
        lo, hi = TM[v]["lp_all_z196"] or [np.nan, np.nan]
        ax[0].plot([lo * 100, hi * 100], [yv[i] - .32] * 2, color="#bbb", lw=4, solid_capstyle="butt",
                   label="“真多数”oracle 地板的识别区间（无模型）" if i == 0 else None)
    ax[0].axvline(0, color="#9d9d9d", lw=.8)
    ax[0].set_yticks(yv, [vlab[v] for v in HV])
    ax[0].set_xlabel("$\\hat\\sigma^2_\\eta$ ×100（全部项；95% 任务簇 CI）")
    ax[0].set_title("(a) 全部项：实测 vs 两种地板", loc="left")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    errbar(ax[1], yv, [St[f"real|unan|{v}|eta"] for v in HV], 100, colors[0], "o", "真实面板 $\\hat\\sigma^2_\\eta$（人类 5:0 项）")
    for i, v in enumerate(HV):
        b = TM[v]["lp_unan_z196"]
        if b:
            ax[1].plot([b[0] * 100, b[1] * 100], [yv[i] - .22] * 2, color="#bbb", lw=4, solid_capstyle="butt",
                       label="“真多数”oracle 在全票项上的地板（无模型上下界）" if i == 0 else None)
    ax[1].axvline(0, color="#9d9d9d", lw=.8)
    ax[1].set_yticks(yv, [f"{vlab[v]}\n(n={R['n']['unan_items_by_version'][v]})" for v in HV])
    ax[1].set_xlabel("$\\hat\\sigma^2_\\eta$ ×100（只用人类全票项；样本多数 oracle 地板 = 0）")
    ax[1].set_title("(b) 人类全票项：地板为 0 时的共享偏", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=1)
    fig.tight_layout()
    return fig_png(plt, fig)


def tech_section(R: dict, m98_, vlab: dict) -> tuple[str, str]:
    """→ (第 9 节 html, 结论摘要的一条)。"""
    St, TM, D, n = R["stats"], R["true_majority"], R["desc"], R["n"]
    ct, table, ul, figure, excl0 = m98_.ct, m98_.table, m98_.ul, m98_.figure, m98_.excl0
    pc = lambda r: f"{r['est']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}]"
    sg = lambda r: "显著" if excl0(r["ci"]) else "<b>含 0</b>"
    bnd = lambda b: f"[{b[0] * 100:.2f}, {b[1] * 100:.2f}]" if b else "不可行"
    img = fig_floor(R, m98_._plt(), m98_.fig_png, m98_.errbar, vlab)
    rows = [[vlab[v], ct(St[f"real|all|{v}|eta"], sign=False), f"{St[f'oracle|all|{v}|eta']['est'] * 100:.2f}",
             f"{ct(St[f'ex_or|all|{v}'])}（{sg(St[f'ex_or|all|{v}'])}）",
             f"{St[f'null|all|{v}|eta']['est'] * 100:.2f}", f"{ct(St[f'ex_nu|all|{v}'])}（{sg(St[f'ex_nu|all|{v}'])}）",
             pc(St[f"sh|all|{v}"]), f"{pc(St[f'sh_or|all|{v}'])}", pc(St[f"sh_nu|all|{v}"])] for v in HV]
    rows_u = [[vlab[v], n["unan_items_by_version"][v], ct(St[f"real|unan|{v}|eta"], sign=False),
               f"{TM[v]['eb_oracle_unan'] * 100:.2f}", bnd(TM[v]["lp_unan_z0"]), bnd(TM[v]["lp_unan_z196"]),
               ct(St[f"ceu_excess|{v}"], sign=False), f"{St[f'ceu_ratio|{v}']['est']:.1f} [{St[f'ceu_ratio|{v}']['ci'][0]:.1f}, {St[f'ceu_ratio|{v}']['ci'][1]:.1f}]",
               ct(St[f"real|split|{v}|eta"], sign=False), f"{St[f'oracle|split|{v}|eta']['est'] * 100:.2f}"] for v in HV]
    rows_t = [[vlab[v], f"{D[v]['layers']['5:0']} / {D[v]['layers']['4:1']} / {D[v]['layers']['3:2']} / {D[v]['layers']['m<5']}",
               f"{D[v]['floor_closed_full9'] * 100:.3f} = {D[v]['floor_estimator_full9'] * 100:.3f}",
               " / ".join(f"{D[v]['eta_contrib_by_layer'][L] * 100:+.2f}" for L in ("5:0", "4:1", "3:2")),
               f"{TM[v]['eb_oracle_all'] * 100:.2f}", bnd(TM[v]["lp_all_z0"]), bnd(TM[v]["lp_all_z196"]),
               ct(St[f"ce_excess|{v}"], sign=False)] for v in HV]
    sig_or = [v for v in HV if excl0(St[f"ex_or|all|{v}"]["ci"])]
    ns_or = [vlab[v] for v in HV if v not in sig_or]
    inside = [vlab[v] for v in HV if TM[v]["lp_all_z196"] and TM[v]["lp_all_z196"][0] <= St[f"real|all|{v}|eta"]["est"] <= TM[v]["lp_all_z196"][1]]
    above_u = [vlab[v] for v in HV if TM[v]["lp_unan_z0"] and St[f"real|unan|{v}|eta"]["est"] > TM[v]["lp_unan_z0"][1]]
    above_u196 = [vlab[v] for v in HV if TM[v]["lp_unan_z196"] and St[f"real|unan|{v}|eta"]["ci"][0] > TM[v]["lp_unan_z196"][1]]
    shr = lambda k: f"{max(min(St[f'{k}|all|{v}']['est'] for v in HV), 0):.0%}–{max(St[f'{k}|all|{v}']['est'] for v in HV):.0%}"
    summ = (f"<b>评审复算 R1（二值化地板，2026-10-19）</b>：σ²_η 以人类比例 q̂ 为参照，一个永远输出人类多数票、彼此没有任何独立误差的 "
            f"oracle 面板也有 σ̂²_η = 均值 a(a−1)/(m(m−1)) − d̄²（只有 3:2 项贡献），六个版本为 "
            f"{min(St[f'oracle|all|{v}|eta']['est'] for v in HV) * 100:.2f}–{max(St[f'oracle|all|{v}|eta']['est'] for v in HV) * 100:.2f} ×10⁻²，"
            f"占实测 σ̂²_η 的 {min(St[f'oracle|all|{v}|eta']['est'] / St[f'real|all|{v}|eta']['est'] for v in HV):.0%}–"
            f"{max(St[f'oracle|all|{v}|eta']['est'] / St[f'real|all|{v}|eta']['est'] for v in HV):.0%}。"
            f"扣掉它后超出量在{'、'.join(vlab[v] for v in sig_or)}上仍显著（原判据 {ct(St['ex_or|all|gold'])}），"
            f"{'、'.join(ns_or)}含 0；共享占比 {shr('sh')} → 超出地板的部分 {shr('sh_or')}（原判据 {pc(St['sh|all|gold'])} → {pc(St['sh_or|all|gold'])}）。"
            f"人类全票项上（样本多数地板为 0）σ̂²_η 六个版本都显著 &gt; 0，judge 在这些项上两两同错的频率是独立出错预期的 "
            f"{min(St[f'ceu_ratio|{v}']['est'] for v in HV):.0f}–{max(St[f'ceu_ratio|{v}']['est'] for v in HV):.0f} 倍；"
            f"相对“真多数”oracle 在全票项上的无模型上界，点估计在{'、'.join(above_u)}上更高，最保守读法（CI 下限 &gt; 1.96·SE 容差上界）只剩{'、'.join(above_u196) or '无'}。"
            f"<b>但</b>若以人类总体的真多数（而不是这 5 票）为 oracle，5 票数据只能把它的地板定在一个区间里，"
            f"{'、'.join(inside)}的实测 σ̂²_η 落在区间内：全部项上的 σ̂²_η 不能与“完美的多数判定者”区分，"
            f"只有全票项部分能（第 9 节）。")
    S = [f"<h2>9 评审复算 R1：σ̂²_η 的二值化地板（v0.4 第 1 轮白队 M3）</h2>",
         "<p>问题：σ²_η 以人类<b>比例</b> q 为参照，温度 0 的 judge 只输出 0/1。永远给出人类多数答案的面板，d = 1{q̂ &gt; ½} − q̂ 对所有 judge 相同，"
         "σ̂²_η &gt; 0 纯属定义。逐项看：oracle 的 d² 扣掉人类噪声 q̂(1−q̂)/(m−1) 恰为 f = a(a−1)/(m(m−1))（a = 少数票数；"
         "<code>identifiability.binarization_floor_item</code>），5 人时只有 3:2 项为 0.1，4:1、5:0 项为 0。"
         "做法：同一批行（主网格单次判定、9 judge、m ≥ 2，与第 1 节逐位相同）、同一估计量（<code>formulas.shared_item_var</code>），"
         "把判定换成 (i) 多数票 oracle（缺失结构不变）、(ii) 独立翻转零模型（以多数票为中心，按该 judge × 版本 的“与人类多数不一致率”独立翻转，"
         f"<code>identifiability.independent_flip_votes</code>；全样本取 {R['meta']['n_null']} 次均值）。"
         f"占比的分母 D = 真实面板 mean_j[Var(d) − 人类噪声] = ev1 + σ²_ε（第 1 节头条 σ²_η/(ev1 + σ²_ε) 的分母）。"
         f"CI：任务簇 bootstrap B = {R['meta']['B']}，零模型每次重抽现估翻转率、现抽翻转。"
         f"产出 <code>results/analysis/122_binarization_floor.json</code>（<code>122_binarization_floor.py</code>，{R['meta']['generated_at']}）。</p>",
         figure(img, "(a) 全部项：红点为真实面板（与第 1 节 σ²_η 逐位相同），黑竖线为多数票 oracle 地板，绿竖线为独立翻转零模型，灰条为“真多数”oracle 地板的识别区间（逐 k 容差 1.96·SE）；"
                     "(b) 只用人类 5:0 项：样本多数 oracle 地板为 0，灰条为真多数 oracle 在这些项上的无模型上下界。"),
         "<h3>9.1 全部项：实测 vs 两种地板（×10⁻²）</h3>",
         table(["版本", "实测 σ̂²_η", "oracle 地板", "超出 oracle", "零模型", "超出零模型", "共享占比（第 1 节头条）", "超出 oracle 的占比", "超出零模型的占比"], rows),
         ul([f"oracle 地板 {min(St[f'oracle|all|{v}|eta']['est'] for v in HV) * 100:.2f}–{max(St[f'oracle|all|{v}|eta']['est'] for v in HV) * 100:.2f} ×10⁻²，"
             f"占 D 的 {min(St[f'fl_or|all|{v}']['est'] for v in HV):.0%}–{max(St[f'fl_or|all|{v}']['est'] for v in HV):.0%}。"
             "9 judge 齐全项上闭式 <code>binarization_floor</code> 与估计量逐位相等（下表第 3 列），说明地板完全来自 3:2 项。",
             f"超出 oracle 地板：{'、'.join(vlab[v] for v in sig_or)}的 CI 不含 0；{'、'.join(ns_or)}含 0——"
             "这两个版本上，σ̂²_η 与“完美多数票面板”不可分辨。",
             "独立翻转零模型比 oracle 低：翻转把一部分 judge 推向少数方、在分歧项上反而更贴近 q̂。它代表“各自准确率不变、但没有共同出错”的面板；"
             "超出它的部分除负向化外都显著。零模型也有正的 σ̂²_η（所有成员以同一概率偏向少数方，方向对所有 judge 相同），同样是定义性的。",
             "论文头条“共享占全部误差的 20%–39%”改读：其中定义性地板占 D 的约一到两成；超出 oracle 地板的部分为 "
             f"{shr('sh_or')}，超出零模型为 {shr('sh_nu')}。"]),
         "<h3>9.2 人类全票项与分层（×10⁻²）</h3>",
         table(["版本", "全票项数", "全票项 σ̂²_η", "真多数 oracle 地板（Beta-二项）", "无模型界（容差 0）", "无模型界（1.96·SE）",
                "全票项上的同错超额", "同错 / 独立预期", "非全票项 σ̂²_η", "非全票项 oracle 地板"], rows_u),
         ul(["全票项（m = 5 且 5:0 / 0:5）上 q̂ ∈ {0, 1}、人类噪声扣除为 0，样本多数 oracle 的地板为 0（<code>unanimous_mask</code>）。"
             "六个版本的 σ̂²_η 都显著 &gt; 0；同一批项上 judge 两两同时与 5 人全票相反的频率（<code>shared_error_excess</code>，"
             "按 judge × 版本 × 共识层的错误率给独立预期）是独立预期的约十到二十倍——这一读数不依赖比例参照。",
             "但 5:0 不等于人类总体一致：真多数可能在另一侧。<code>oracle_floor_bounds</code> 在所有与观测票数分布相容的倾向分布上求真多数 oracle 在全票项上的地板，"
             f"实测点估计高于容差 0 的上界的版本：{'、'.join(above_u) or '无'}；CI 下限高于 1.96·SE 容差上界的：{'、'.join(above_u196) or '无'}。"
             "后者是最保守的读法（逐 k 容差、在全部先验里取最坏），Beta-二项口径的地板只有 0.1–0.2。",
             "非全票项（3:2、4:1、m &lt; 5）上 oracle 地板很大，实测超出它的部分 "
             + "、".join(f"{vlab[v]} {ct(St[f'ex_or|split|{v}'])}" for v in HV)
             + f"：{'、'.join(vlab[v] for v in HV if not excl0(St[f'ex_or|split|{v}']['ci']))}含 0，σ̂²_η 在分歧项上的那部分基本是定义性的。"]),
         "<h3>9.3 “真多数”oracle 与逐层构成（×10⁻²）</h3>",
         table(["版本", "项数 5:0 / 4:1 / 3:2 / m&lt;5", "oracle 地板：闭式 = 估计量（9 judge 齐全项）", "实测 σ̂²_η 的逐层贡献 5:0 / 4:1 / 3:2",
                "真多数 oracle 地板（Beta-二项）", "无模型识别区间（容差 0）", "（1.96·SE）", "全部项同错超额"], rows_t),
         ul(["样本多数 oracle 用的是同一组 5 票，4:1 项上它恰与 q̂ 同侧、地板为 0；但温度 0 的 judge 若完美复现<b>人类总体</b>的多数，"
             "在 4:1 项上也会以一定概率与这 5 票的多数相反。这个“真多数 oracle”的地板只依赖倾向 q 的分布，5 票只识别 q 分布的前 5 阶矩，"
             "故只能给区间（<code>oracle_floor_bounds</code>，二项混合的矩问题线性规划）；Beta-二项模型给点值（<code>oracle_floor_eb</code>）。",
             f"实测 σ̂²_η 落在识别区间内的版本：{'、'.join(inside) or '无'}——<b>全部项上的 σ̂²_η 与“完美多数判定者”不可区分</b>；"
             "Beta-二项点值甚至高于实测。全部项上的同错超额也与真多数面板的期望同量级（<code>oracle_coerror_eb</code>，Beta-二项；"
             + "、".join(f"{vlab[v]} 实测 {St[f'ce_excess|{v}']['est'] * 100:.2f} / 真多数 oracle {TM[v]['eb_ce_oracle']['excess'] * 100:.2f} / 以真多数为中心独立翻转 {TM[v]['eb_ce_null']['excess'] * 100:.2f}" for v in HV)
             + "）；只看全票项时真多数 oracle 的同错超额 ≤ "
             + f"{max(TM[v]['eb_ce_oracle_unan']['excess'] for v in HV) * 100:.2f}，实测为其十倍以上。",
             "实测 σ̂²_η 里全票项一层的贡献占比：" + "、".join(f"{vlab[v]} {D[v]['eta_contrib_by_layer']['5:0'] / St[f'real|all|{v}|eta']['est']:.0%}" for v in HV)
             + "。这一层是不能归于定义的部分。",
             "结论层：(1) “共享偏差显著 &gt; 0”在<b>扣掉样本多数 oracle 地板后</b>对原判据、复合化、主观化、粗粒化仍成立，去自包含、负向化不成立；"
             "(2) 以人类总体多数为参照时，全部项上的 σ̂²_η 不能作为“judge 一起偏”的证据；"
             "(3) 不依赖定义的证据只剩人类全票项：judge 在 5 人全票的项上一起站到反面，六个版本都显著，复合化最大。"
             "论文中“共享偏差占 20%–39%、投票消不掉”须改为以全票项（或超出地板的部分）为主读数，并说明 σ²_η 对比例参照的定义性地板。"])]
    return "".join(S), summ


def plain_section(R: dict, vlab: dict, png_fig) -> str:
    """人话版发现七（只读 json）。"""
    St = R["stats"]
    e = lambda k: St[k]["est"] * 100
    fig = None
    import matplotlib.pyplot as plt
    yv = np.arange(len(HV))[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.barh(yv, [e(f"real|all|{v}|eta") for v in HV], color="#e15759", label="实测的“大家一起偏”")
    ax.barh(yv, [e(f"oracle|all|{v}|eta") for v in HV], color="#9aa4ae", label="完美照抄人类多数票也会有的部分")
    ax.set_yticks(yv, [vlab[v] for v in HV])
    ax.set_xlabel("×100")
    ax.legend(frameon=False, loc="lower right")
    f1 = png_fig(fig)
    gu = St["real|unan|gold|eta"]
    return f"""
<h2>发现七（2026-10-19 评审复算）：“大家一起偏”里有一块是算法本身带来的</h2>
<figure><img src="{f1}" alt="二值化地板"></figure>
<p class="big">评审指出一个问题：人给的是“5 个人里几个说满足”的比例，judge 只能说“满足/不满足”。
就算有一个完美的 judge，永远照抄人的多数票，在人 3:2 分裂的题上它和人的比例也差 0.4，而且所有这种完美 judge 都差得一模一样——
我们的算法会把这当成“大家一起偏”。灰色就是这块：原判据上约 {e('oracle|all|gold|eta'):.1f}，占红色的 {St['oracle|all|gold|eta']['est'] / St['real|all|gold|eta']['est']:.0%}。</p>
<p class="big">扣掉灰色后：原判据、复合化、主观化、粗粒化上还剩一截，确实是 judge 的问题；去自包含、负向化上剩下的和 0 分不开。
原来说“judge 全部误差里约 {min(St[f'sh|all|{v}']['est'] for v in HV):.0%}–{max(St[f'sh|all|{v}']['est'] for v in HV):.0%} 是大家一起偏”，
扣掉灰色后是 {max(min(St[f'sh_or|all|{v}']['est'] for v in HV), 0):.0%}–{max(St[f'sh_or|all|{v}']['est'] for v in HV):.0%}。</p>
<p class="big">更干净的看法是只看 5 个人全都同意的题（这时完美 judge 不会有任何偏差）：原判据上仍有 {gu['est'] * 100:.1f}，六种写法都不是 0，
9 个 judge 在这些题上两两一起站到 5 个人对面的次数，是“各错各的”时该有的十几倍。这是最站得住的证据——
但 5 个人全同意也不等于所有人都同意；按最保守的算法（真多数可能在另一边、取最坏情况），能确定超出的只有复合化。</p>
<div class="box big"><b>要降调的地方：</b>如果“完美 judge”照抄的是全体标注员的多数（不是这 5 个人），它在 4:1 的题上也会和这 5 个人对不上。
这种完美 judge 会有多少“一起偏”，5 票的数据只能给出一个范围，而实测值就落在范围里。所以论文里“judge 一起偏占两到四成”不能再当主证据，
要改成以“人全票的题上 judge 一起错”为主，并交代这块定义性的部分。</div>
"""
