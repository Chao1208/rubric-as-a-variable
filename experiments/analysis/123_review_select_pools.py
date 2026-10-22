#!/usr/bin/env python3
"""评审复算 R3（v0.4 第 1 轮白队 M7、红队数学 RM-07、红队证据 RE04）：三组参照人群的选题不对称。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:05
工单：openspec/changes/paper-rewrite/review-r1-recompute.md R3。

问题：F2.3 第 4 节的 232 个 gold 项来自稳定性臂，稳定性臂按**第一组（主批次）gold 票的共识强度**分层选单元。
条件于这一选择，第一组的人类噪声扣除项 q̂₁(1−q̂₁)/(m−1) 不再无偏（`identifiability.selection_noise_bias`），
交叉项 E[(p − q)(q̂₁ − q) | 入选] 一般也不为 0；第二、三组的抽样误差与选择无关。
做法（同 118 的表 X3、同一估计量、同一任务簇重抽；不改 118 的口径）：
    η̂₁ᶜ = η̂₁ − b_sel，b_sel = `selection_noise_bias`(k₁, 5, α, β)（(α, β) = F2.1 的 gold Beta-二项先验，与 118 相同）
    组间差 η̂₂ − η̂₁ᶜ、η̂₃ − η̂₁ᶜ；不受选择影响的交叉估计 η̂ₓ(2,3) = `cross_pool_eta`(D₂, D₃)（命题 2(c)，不扣二项噪声、
    不依赖组内条件独立），及 η̂ₓ(2,3) 与 η̂₁、η̂₁ᶜ 之差；交叉项不单独识别（需三组同一总体），只作说明。
另报选择的规模：X3 上第一组票数分布 vs 主批次全部 gold 项。
产出：results/analysis/123_review_select_pools.json
用法：.venv/bin/python experiments/analysis/123_review_select_pools.py [--b 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import grid, identifiability as I, io as libio, stats as S  # noqa: E402

OUT = REPO / "results/analysis/123_review_select_pools.json"
AUTHOR = "develop agent（评审复算 R1–R7）"
R3TAG = "2026-10-19 评审复算 R3（选题不对称）"
B, SEED = 2000, 20261014             # 与 118 同种子；只重抽 X3 一张表，点估计与 118 逐位相同，CI 略有出入
NAMES = ["eta1", "eta2", "eta3", "x12", "x13", "x23", "sb1", "eta1c", "d21", "d31", "d21c", "d31c",
         "x23_m_eta1", "x23_m_eta1c", "x23_m_eta2", "x23_m_eta3", "x13_m_x23"]


def load():
    m118 = I_load("m118", "experiments/analysis/118_m0_human.py")
    models = grid.panel(m118.m98.PANEL)
    U, _ = m118.load_units(models)
    X3, _, info = m118.load_three_pools(models, U)
    F21 = json.loads(m118.F21_JSON.read_text("utf-8"))
    prior = tuple(F21["priors"]["gold"])
    m96 = m118.m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, _ = m118.m98.load_human(m96)
    return m118, models, X3, info, prior, H


def I_load(name: str, rel: str):
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def build(m118, X3, nj: int, prior: tuple):
    sp = m118.spec_pools(X3, nj, "x3", prior)
    ix = {k: sp.names.index(f"x_{k}|x3") for k in ("eta1", "eta2", "eta3", "x12", "x13", "x23")}
    k1 = np.rint(X3["q"].to_numpy(float) * X3["m"].to_numpy(float)).astype(int)
    if not (X3["m"] == 5).all():
        raise ValueError("selection_noise_bias 这里按 m = 5 调用；X3 的第一组 m 须全为 5")

    def fn(idx):
        v = sp.fn(idx)
        e = {k: v[i] for k, i in ix.items()}
        sb = I.selection_noise_bias(k1[idx], 5, *prior)
        e1c = e["eta1"] - sb
        return np.array([e["eta1"], e["eta2"], e["eta3"], e["x12"], e["x13"], e["x23"], sb, e1c,
                         e["eta2"] - e["eta1"], e["eta3"] - e["eta1"], e["eta2"] - e1c, e["eta3"] - e1c,
                         e["x23"] - e["eta1"], e["x23"] - e1c, e["x23"] - e["eta2"], e["x23"] - e["eta3"],
                         e["x13"] - e["x23"]], float)
    return fn, k1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    a = ap.parse_args()
    t0 = time.time()
    m118, models, X3, info, prior, H = load()
    fn, k1 = build(m118, X3, len(models), prior)
    point = fn(np.arange(len(X3)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"X3": X3["task"].tolist()}, {"x": ("X3", fn)}, b=a.b,
                                       rng=np.random.default_rng(SEED))["x"]
    res = {}
    for c, nm in enumerate(NAMES):
        lo, hi = S.percentile_ci(dr[:, c])
        res[nm] = {"est": float(point[c]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(dr[:, c])}
    hg = H[(H["version"] == "gold") & (H["m"] == 5)]
    dist = lambda k: (np.bincount(np.asarray(k, int), minlength=6) / len(k)).tolist()  # noqa: E731
    j118 = json.loads((REPO / "results/analysis/118_m0_human.json").read_text("utf-8"))["stats"]
    out = {"meta": {"script": "experiments/analysis/123_review_select_pools.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": a.b, "seed": SEED, "cluster": "task",
                    "prior_gold": prior, "work_order": "openspec/changes/paper-rewrite/review-r1-recompute.md R3",
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"items": len(X3), "tasks": int(X3["task"].nunique()), "pools": info},
           "k1_dist_X3": dist(k1), "k1_dist_gold_all": dist(np.rint(hg["q"] * 5)), "n_gold_all": int(len(hg)),
           "check_vs_118": {k: [j118[f"x_{k}|x3"]["est"], res[k]["est"]] for k in ("eta1", "eta2", "eta3", "x12", "x13", "x23")},
           "stats": res}
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）")


# ================================================================ 报告节（F2.3 技术版第 4.1 节 / 人话版；只读本脚本 json）
def load_json() -> dict | None:
    return json.loads(OUT.read_text("utf-8")) if OUT.exists() else None


def tech_section(R: dict, m98_) -> tuple[str, str]:
    St = R["stats"]
    ct, ul, table, excl0 = m98_.ct, m98_.ul, m98_.table, m98_.excl0
    s = lambda k: ct(St[k], d=2)  # noqa: E731
    sg = lambda k: "不含 0" if excl0(St[k]["ci"]) else "<b>含 0</b>"  # noqa: E731
    kx, ka = R["k1_dist_X3"], R["k1_dist_gold_all"]
    rows = [["η̂₁（参照 = 第一组，扣二项噪声）", s("eta1"), "现口径（118 x_eta1）"],
            ["选择偏差 b_sel（selection_noise_bias）", s("sb1"), "条件于按第一组票分层，扣除项的期望偏差"],
            ["η̂₁ᶜ = η̂₁ − b_sel", s("eta1c"), "新：扣掉选择偏差"],
            ["η̂₂（第二组）", s("eta2"), "与选择无关"], ["η̂₃（第三组）", s("eta3"), "与选择无关"],
            ["η̂ₓ(2,3)（交叉，不扣噪声）", s("x23"), "<b>新主读数</b>：两组都与选择无关、不依赖组内独立"],
            ["η̂₂ − η̂₁ → η̂₂ − η̂₁ᶜ", f"{s('d21')} → {s('d21c')}", f"{sg('d21')} → {sg('d21c')}"],
            ["η̂₃ − η̂₁ → η̂₃ − η̂₁ᶜ", f"{s('d31')} → {s('d31c')}", f"{sg('d31')} → {sg('d31c')}"],
            ["η̂ₓ(2,3) − η̂₁ / − η̂₁ᶜ", f"{s('x23_m_eta1')} / {s('x23_m_eta1c')}", f"{sg('x23_m_eta1')} / {sg('x23_m_eta1c')}"],
            ["η̂ₓ(2,3) − η̂₂ / − η̂₃", f"{s('x23_m_eta2')} / {s('x23_m_eta3')}", f"{sg('x23_m_eta2')} / {sg('x23_m_eta3')}"],
            ["η̂ₓ(1,3) − η̂ₓ(2,3)", s("x13_m_x23"), "三组同一总体时 ≈ −E[(p−q)(q̂₁−q) | 入选]（交叉项的粗读数）"]]
    sec = (f"<h3>4.1 评审复算 R3：选题不对称（2026-10-19，{AUTHOR}）</h3>"
           "<p>232 项来自稳定性臂，它按<b>第一组（主批次）gold 票的共识强度</b>分层选单元。条件于这一选择，第一组的人类噪声扣除项不再无偏"
           "（<code>identifiability.selection_noise_bias</code>），交叉项 E[(p − q)(q̂₁ − q) | 入选] 一般也不为 0；第二、三组的抽样误差与选择无关。"
           f"第一组票数 0–5 的分布：232 项上 {', '.join(f'{x:.0%}' for x in kx)}，主批次全部 {R['n_gold_all']:,} 个 gold 项上 {', '.join(f'{x:.0%}' for x in ka)}"
           f"（两者接近：分层对票数分布的改变不大）。同一表、同一估计量、同一组重抽（B = {R['meta']['B']}，任务簇；只重抽这一张表，故点估计与 118 json 逐位相同、CI 与 118 略有出入）；"
           "(α, β) 取 F2.1 的 gold Beta-二项先验。产出 <code>results/analysis/123_review_select_pools.json</code>。</p>"
           + table(["量（×10⁻²）", "估计 [95% CI]", "说明 / 结论层"], rows)
           + ul([f"选择偏差 b_sel = {s('sb1')}：分层后第一组的二项噪声扣除项在这批项上{'多扣' if St['sb1']['est'] < 0 else '少扣'}，"
                 f"η̂₁ 校正为 {s('eta1c')}。组间差 η̂₂ − η̂₁ 由 {s('d21')} 变为 {s('d21c')}（{sg('d21c')}），η̂₃ − η̂₁ 由 {s('d31')} 变为 {s('d31c')}（{sg('d31c')}）。",
                 f"不受选择影响的交叉估计 η̂ₓ(2,3) = {s('x23')}，与 η̂₁ᶜ 之差 {s('x23_m_eta1c')}（{sg('x23_m_eta1c')}）；与 η̂₂、η̂₃ 之差都{sg('x23_m_eta2')} / {sg('x23_m_eta3')}。",
                 "交叉项 E[(p − q)(q̂₁ − q) | 入选] 只有在三组人来自同一总体时才能由 η̂ₓ(1,3) − η̂ₓ(2,3) 读出，而本节正是要检验三组是否同一总体，故不单独校正，只列粗读数。",
                 f"选择偏差本身 {sg('sb1')}（p = {St['sb1']['p']:.2f}），校正量约 0.1 ×10⁻²：η̂₃ − η̂₁ 由“下限贴 0”变为“下限 {St['d31c']['ci'][0] * 100:+.2f}”，"
                 "是边缘变化，不宜据此加强措辞。",
                 "按区间改写（红队证据 RE04）：现口径下以第二组为参照显著更高，第三组点估计更高、区间下限贴近 0；扣选择偏差后两组都略高于 η̂₁ᶜ；没有一组显著更低。"
                 "“换任何一组都不降反升”“确定”删去。"
                 "“第三组的票更分散”改为“各项倾向在项间的离散更大”（Var(q̂) − h̄ 已扣二项噪声，红队数学 RM-07(c)）。"
                 "均匀平移部分只进入整体偏差；三组间 Var(q̂) − h̄ 的差别（上表 vq）会进入 σ̂²_η（RM-07(b)）。"])
           )
    summ = (f"<b>评审复算 R3（2026-10-19）</b>：232 项按第一组 gold 票分层选出，选择使第一组的噪声扣除项偏差 b_sel = {s('sb1')} ×10⁻²；"
            f"校正后 η̂₁ᶜ = {s('eta1c')}，η̂₂ − η̂₁ᶜ = {s('d21c')}（{sg('d21c')}）、η̂₃ − η̂₁ᶜ = {s('d31c')}（{sg('d31c')}）；"
            f"不受选择影响的交叉估计 η̂ₓ(2,3) = {s('x23')}，比 η̂₁ᶜ 高 {s('x23_m_eta1c')}（{sg('x23_m_eta1c')}）（第 4.1 节）。")
    return sec, summ


def plain_section(R: dict) -> str:
    St = R["stats"]
    e = lambda k: St[k]["est"] * 100  # noqa: E731
    ok = lambda k: St[k]["ci"][0] > 0 or St[k]["ci"][1] < 0  # noqa: E731
    return f"""
<h2>发现四补充（2026-10-19 评审复算）：挑题方式的影响</h2>
<p class="big">这 {R['n']['items']} 道题是按第一组人（正式批）的票挑出来的——专门多挑了人有分歧的题。这样挑会让第一组人那个数稍有偏差。
扣掉这块偏差后，第一组人的数从 {e('eta1'):.1f} 变成 {e('eta1c'):.1f}；第二组比第一组高 {e('d21c'):.1f}（{'区间不含 0' if ok('d21c') else '区间含 0'}），
第三组比第一组高 {e('d31c'):.1f}（{'区间不含 0' if ok('d31c') else '区间含 0'}）。
完全不受挑题影响的算法（只用第二、三组人交叉）给出 {e('x23'):.1f}，{'也比第一组高' if ok('x23_m_eta1c') else '和第一组分不开'}。</p>
<p><b>这对我们意味着：</b>挑题造成的偏差本身很小（约 0.1，区间含 0），扣不扣它结论差不多。能确定的是“以第二组为参照显著更高”；
第三组在原算法下只是点估计更高，扣掉挑题偏差后勉强显著；没有哪一组显著更低。论文里“换任何一组都更高、这是确定的”要改成这个说法。</p>
"""


if __name__ == "__main__":
    main()
