#!/usr/bin/env python3
"""F2.2 judge 不稳定性：不看人，只看 9 个 LLM judge（与 F2.1 对称）。

撰写者：主 session（Ducc）　时间：2026-10-11 11:00

模型（本文；与 F2.1 的人类侧对称，把"标注员"换成"judge"）
    y_ju ~ Bernoulli(p_ju)                         ① 同一 judge 重跑抖动
    p_ju = p(u) + α_j + γ_ju                       ② judge 松紧 α_j   ③ judge × 项交互 γ（某 judge 对某项稳定的看法）
    同一项上随机两个 judge 的不一致率 = 2·(E[p(1−p)] + σ²_α + σ²_γ)
识别
    ②③① 合计与 ②：主网格单次判定（percriterion_cot_zh_v1 / t=0 / k=1，9 个 judge 都有判定的项，**不限有无人类标注**），
        项 × judge 全交叉，G 理论 p × r（`formulas.gtheory_pxr`，单块）：σ²_r = judge 松紧，σ²_e = ③ + ①。
    ①：重复判定臂（noisefloor_t0 全版本、stability_t0 的 gold/M1/M2、m0_t0 的 M0，同 98.ARMS；每 judge × 项 5 次），
        同一批项上比较"同一 judge 两次"（`stats.discordance`）与"两个不同 judge"（`stats.cross_discordance`），苹果对苹果。
    改写前后：同一单元（判据族 × 回答档位）gold 与 Mk 配对（M1–M4 取主网格；M0 取 m0_t0 每 judge 随机一次判定），
        9 票多数改判、单个 judge 改判与 Δflip = 改判率 − 该 judge 在 gold 上的重跑抖动（`formulas.delta_flip`，复现 Weng et al. 2026 §3.4）；
        M0（语义等价改写）作为"判据意思没变"的对照。M5 由多条判据合并，无一一对应，不进此项。
    多数票可靠度：Beta-二项（`beta_binomial_fit`）拟合 9 票的 k，`majority_truth_agreement` 给 K 个 judge 多数票的曲线
        （假设 judge 可交换，实际 judge 固定、松紧不同，为近似）。
不用任何人类标注。M0 的 2 条认证失败判据（98.M0_CHECK）剔除。
CI：任务簇 bootstrap（簇 = task，B = 2000），各表联合重抽；派生量（Δflip、M0 对照差）在同一组重抽上相减。
产出
    results/analysis/102_judge_instability.json
    Project/experiment_reports/2026-10-11-F2.2-judge不稳定性-技术版.html（人话版由 102b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/102_judge_instability.py --stage compute
    .venv/bin/python experiments/analysis/102_judge_instability.py --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, grid, ids, io as libio, stats as S  # noqa: E402

spec98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(spec98)
spec98.loader.exec_module(m98)

OUT = REPO / "results/analysis/102_judge_instability.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-11-F2.2-judge不稳定性-技术版.html"
PLAIN = "2026-10-11-F2.2-judge不稳定性-人话版.html"
F21 = "2026-10-10-F2.1-人类不稳定性-技术版.html"
F21_JSON = REPO / "results/analysis/101_human_instability.json"
AUTHOR = "主 session（Ducc）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
MK = HV[1:]
VA = HV + ["all"]
RV = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]       # 重复判定臂覆盖的版本
PV = ["M0", "M1", "M2", "M3", "M4"]                     # 有 gold 一一对应单元的改写
KS = [1, 3, 5, 7, 9, 15, 21]
SPLITS = [(9, 0), (8, 1), (7, 2), (6, 3), (5, 4)]
B, SEED = 2000, 20261011
SHORT = {"claude-opus-5": "opus-5", "claude-haiku-4-5-20251001": "haiku-4.5", "gpt-5.5": "gpt-5.5",
         "gpt-6-astra": "gpt-6-astra", "doubao-seed-2-1-pro-260628": "doubao-2.1-pro", "DeepSeek-V4-Pro": "DS-V4-Pro",
         "DeepSeek-V4-Flash": "DS-V4-Flash", "GLM-5.2": "GLM-5.2", "Grok-4.6": "Grok-4.6"}


# ================================================================ 装载
def load_main(models: list) -> pd.DataFrame:
    """主网格单次判定 → 项 × judge 的 0/1 宽表（列 y0..y8；9 个 judge 都有判定的项；不读人类标注）。"""
    cols = {}
    for md in models:
        v = libio.load_judge_verdicts(m98.JUDGE_D / ids.model_slug(md) / "results.jsonl", drop_ca=True, on_error="skip")
        cols[md] = pd.Series({i: 1.0 if x == "MET" else 0.0 for i, x in v.items()})
    W = pd.DataFrame(cols)[models].dropna()
    W.columns = [f"y{j}" for j in range(len(models))]
    W = W[W.index.map(ids.variant_type_of).isin(HV)]
    W.insert(0, "version", W.index.map(ids.variant_type_of))
    W.insert(1, "task", W.index.map(ids.task_id_of))
    W.insert(2, "unit", W.index.map(lambda i: ids.family_id_of(i) + "__" + ids.variant_of(i)))
    return W.rename_axis("item_id").reset_index()


def load_repeated(models: list) -> tuple[dict, dict]:
    """重复判定臂（98.ARMS）→ {(judge 序号, item_id): [0/1 判定…]}；同一 judge × 项跨臂合并（同 98.load_repeated）。"""
    fails = {k for k, v in json.loads(m98.M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}
    per, info = {}, {}
    for arm, vs in m98.ARMS.items():
        for j, md in enumerate(models):
            p = m98.JUDGE_D / arm / ids.model_slug(md) / "results.jsonl"
            d = libio.draws_by_item(p, drop_ca=True, on_error="skip") if p.exists() else {}
            for i, dr in d.items():
                if ids.variant_type_of(i) in vs and ids.criterion_id_of(i) not in fails:
                    per.setdefault((j, i), []).extend(1.0 if x == "MET" else 0.0 for x in dr)
    info["n_judge_items"] = len(per)
    return per, info


def repeated_table(per: dict, nj: int) -> pd.DataFrame:
    """每项一行：9 个 judge 都有 ≥ 2 次判定的项。within = 同一 judge 两次不一致（judge 平均），
    between = 两个不同 judge 不一致（36 对平均，`cross_discordance`）；另给逐 judge 的 within（列 w0..w8）与 p̂（列 p0..p8）。"""
    items = sorted({i for _, i in per})
    rows = []
    for i in items:
        dr = [per.get((j, i)) for j in range(nj)]
        if any(d is None or len(d) < 2 for d in dr):
            continue
        w = [S.discordance(d) for d in dr]
        bt = np.mean([S.cross_discordance(dr[a], dr[b]) for a, b in combinations(range(nj), 2)])
        rows.append({"item_id": i, "version": ids.variant_type_of(i), "task": ids.task_id_of(i), "R": int(np.mean([len(d) for d in dr])),
                     "within": float(np.mean(w)), "between": float(bt),
                     **{f"w{j}": w[j] for j in range(nj)}, **{f"p{j}": float(np.mean(dr[j])) for j in range(nj)}})
    return pd.DataFrame(rows)


def pair_table(W: pd.DataFrame, per: dict, nj: int) -> pd.DataFrame:
    """同一单元 gold 项 × Mk 项（M1–M4：主网格单次；M0：m0_t0 每 judge 的第一次判定，gold 侧仍取主网格单次）。
    列 version、task、unit、g0..g8、k0..k8。"""
    ycols = [f"y{j}" for j in range(nj)]
    G = W[W["version"] == "gold"].set_index("unit")[ycols]
    G.columns = [f"g{j}" for j in range(nj)]
    K = W[W["version"].isin(PV)][["unit", "version", "task"] + ycols].rename(columns={f"y{j}": f"k{j}" for j in range(nj)})
    m0 = {}
    for (j, i), d in per.items():
        if ids.variant_type_of(i) == "M0":
            m0.setdefault(i, {})[f"k{j}"] = d[0]
    M0 = pd.DataFrame.from_dict(m0, orient="index").dropna()
    M0 = M0[[f"k{j}" for j in range(nj)]]
    M0.insert(0, "unit", M0.index.map(lambda i: ids.family_id_of(i) + "__" + ids.variant_of(i)))
    M0.insert(1, "version", "M0")
    M0.insert(2, "task", M0.index.map(ids.task_id_of))
    P = pd.concat([K, M0.reset_index(drop=True)], ignore_index=True)
    return P.join(G, on="unit", how="inner").reset_index(drop=True)


# ================================================================ 统计量
def spec_main(W: pd.DataFrame, nj: int) -> m98.Spec:
    """逐版本（与合并）：G 理论 σ²_p / σ²_r / σ²_e、松紧份额、两两不一致率、票型（9:0 … 5:4）、Φ₁ / Φ₉、逐 judge 松紧；Mk − gold。"""
    Y = W[[f"y{j}" for j in range(nj)]].to_numpy(float)
    vi = W["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    k = Y.sum(1)
    pdis = 2 * k * (nj - k) / (nj * (nj - 1))
    mg = np.maximum(k, nj - k)
    dev = (Y - Y.mean(1, keepdims=True)) * nj / (nj - 1)            # 相对同项其余 judge（去掉自己）
    keys = ["s2p", "s2r", "s2e", "rshare", "pdis", "phi1", "phi9"] + [f"sp{a}{b}" for a, b in SPLITS]
    names = ([f"{x}|{v}" for x in keys for v in VA] + [f"lean|{j}|{v}" for j in range(nj) for v in ("gold", "mut", "all")]
             + [f"d{x}|{mk}" for x in ("pdis", "s2r", "s2e", "sp90") for mk in MK])

    def fn(idx):
        out = np.full((len(keys), len(VA)), np.nan)
        for c, v in enumerate(VA):
            r = idx if v == "all" else idx[vi[idx] == c]
            if len(r) < 3:
                continue
            g = F.gtheory_pxr([Y[r]])
            tot = g["sigma2_r"] + g["sigma2_e"]
            out[:, c] = [g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], g["sigma2_r"] / tot, pdis[r].mean(),
                         float(F.rater_reliability(g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], 1)),
                         float(F.rater_reliability(g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], nj))] \
                + [(mg[r] == a).mean() for a, _ in SPLITS]
        isg = vi[idx] == 0
        ln = np.concatenate([[dev[idx[isg], j].mean(), dev[idx[~isg], j].mean(), dev[idx, j].mean()] for j in range(nj)])
        ix = {x: keys.index(x) for x in keys}
        d = [out[ix[x], 1:len(HV)] - out[ix[x], 0] for x in ("pdis", "s2r", "s2e", "sp90")]
        return np.concatenate([out.ravel(), ln, np.concatenate(d)])
    return m98.Spec(names, fn)


def spec_repeat(R: pd.DataFrame, nj: int) -> m98.Spec:
    """同一批重复判定项上：同一 judge 两次 vs 两个不同 judge（项等权）及其比值，逐版本与合并；逐 judge 的 gold 重跑抖动。"""
    vi = R["version"].map({v: k for k, v in enumerate(RV)}).to_numpy()
    w, b_ = R["within"].to_numpy(), R["between"].to_numpy()
    Wj = R[[f"w{j}" for j in range(nj)]].to_numpy()
    names = [f"rp_{x}|{v}" for x in ("within", "between", "share") for v in RV + ["all"]] + [f"jit|{j}" for j in range(nj)]

    def fn(idx):
        o = np.full((3, len(RV) + 1), np.nan)
        for c in range(len(RV) + 1):
            r = idx if c == len(RV) else idx[vi[idx] == c]
            if len(r):
                o[:, c] = [w[r].mean(), b_[r].mean(), w[r].mean() / b_[r].mean()]
        g = idx[vi[idx] == 0]
        return np.concatenate([o.ravel(), Wj[g].mean(0) if len(g) else np.full(nj, np.nan)])
    return m98.Spec(names, fn)


def spec_pair(P: pd.DataFrame, nj: int) -> m98.Spec:
    """改写前后同一单元：9 个 judge 判满足比例的移动、9 票多数改判率、单个 judge 改判率（平均与逐 judge）、
    9 票全一致率 gold / Mk；改判方向（满足 → 不满足 的占比）。"""
    vi = P["version"].map({v: k for k, v in enumerate(PV)}).to_numpy()
    Gm = P[[f"g{j}" for j in range(nj)]].to_numpy(float)
    Km = P[[f"k{j}" for j in range(nj)]].to_numpy(float)
    dp = Km.mean(1) - Gm.mean(1)
    jb, jm = Gm.sum(1) > nj / 2, Km.sum(1) > nj / 2
    mflip = (jb != jm).astype(float)
    down = (jb & ~jm).astype(float)
    one = (Gm != Km)
    ug, uk = np.isin(Gm.sum(1), [0, nj]), np.isin(Km.sum(1), [0, nj])
    keys = ["dp", "mflip", "j1flip", "down", "u90g", "u90k"]
    names = ([f"pr_{x}|{v}" for x in keys for v in PV] + [f"flip|{j}|{v}" for j in range(nj) for v in PV]
             + [f"dpj|{j}|{v}" for j in range(nj) for v in PV])

    def fn(idx):
        o = np.full((len(keys), len(PV)), np.nan)
        pj = np.full((nj, len(PV)), np.nan)
        dj = np.full((nj, len(PV)), np.nan)
        for c in range(len(PV)):
            r = idx[vi[idx] == c]
            if len(r) < 3:
                continue
            o[:, c] = [dp[r].mean(), mflip[r].mean(), one[r].mean(), down[r].sum() / mflip[r].sum() if mflip[r].sum() else np.nan,
                       ug[r].mean(), uk[r].mean()]
            pj[:, c] = one[r].mean(0)
            dj[:, c] = (Km[r] - Gm[r]).mean(0)
        return np.concatenate([o.ravel(), pj.ravel(), dj.ravel()])
    return m98.Spec(names, fn)


def judge_profiles(W: pd.DataFrame, nj: int) -> pd.DataFrame:
    """逐 judge 点估计：与其余 8 个多数不一致率（4:4 平票剔除），gold 与改写上分别的不一致率。"""
    Y = W[[f"y{j}" for j in range(nj)]].to_numpy(float)
    k = Y.sum(1)
    g = (W["version"] == "gold").to_numpy()
    rows = []
    for j in range(nj):
        oth = k - Y[:, j]
        ok = oth != (nj - 1) / 2
        loo = oth > (nj - 1) / 2
        dis = (Y[:, j] == 1) != loo
        rows.append({"j": j, "dis": float(dis[ok].mean()), "dis_gold": float(dis[ok & g].mean()), "dis_mut": float(dis[ok & ~g].mean()),
                     "met": float(Y[:, j].mean())})
    return pd.DataFrame(rows)


# ================================================================ 代表 judge
# 2026-10-11 用户定：OpenAI / Anthropic / DeepSeek / 智谱 各取一个，取该家原判据上与人多数一致率最高的型号。
# Gemini 先不纳入（唯一可用的 Gemini 3.7 Flash 因循环性退出 v1.2 面板）。
REP = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]
REP_SHORT = {"gpt-6-astra": "OpenAI gpt-6-astra", "claude-opus-5": "Anthropic opus-5",
             "DeepSeek-V4-Flash": "DeepSeek V4-Flash", "GLM-5.2": "智谱 GLM-5.2"}


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    models = grid.panel(m98.PANEL)
    nj = len(models)
    W = load_main(models)
    per, rinfo = load_repeated(models)
    R = repeated_table(per, nj)
    P = pair_table(W, per, nj)
    print(f"[装载] 主网格 {len(W)} 项（9 judge 齐）；重复判定 {len(R)} 项；改写配对 {len(P)} 对（{time.time() - t0:.0f}s）", flush=True)
    specs = {"main": ("W", spec_main(W, nj)), "rp": ("R", spec_repeat(R, nj)), "pr": ("P", spec_pair(P, nj))}
    tabs = {"W": W, "R": R, "P": P}
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    print(f"[点估计] {len(point)} 个；联合重抽 B={B}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                          {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                          b=B, rng=np.random.default_rng(SEED))
    col = {}
    for nm, (tb, sp) in specs.items():
        for c, name in enumerate(sp.names):
            col[name] = draws[nm][:, c]
    # 派生量（同一组重抽上相减）：逐 judge Δflip = 改判率 − gold 重跑抖动；改写 − M0
    for v in PV:
        for j in range(nj):
            point[f"dflip|{j}|{v}"] = point[f"flip|{j}|{v}"] - point[f"jit|{j}"]
            col[f"dflip|{j}|{v}"] = col[f"flip|{j}|{v}"] - col[f"jit|{j}"]
        jm = np.mean([point[f"jit|{j}"] for j in range(nj)])
        jcol = np.mean([col[f"jit|{j}"] for j in range(nj)], axis=0)
        point[f"pr_dflip|{v}"] = point[f"pr_j1flip|{v}"] - jm
        col[f"pr_dflip|{v}"] = col[f"pr_j1flip|{v}"] - jcol
        for x in ("mflip", "j1flip"):
            point[f"pr_{x}_vs0|{v}"] = point[f"pr_{x}|{v}"] - point[f"pr_{x}|M0"]
            col[f"pr_{x}_vs0|{v}"] = col[f"pr_{x}|{v}"] - col[f"pr_{x}|M0"]
    res = {}
    for name, c in col.items():
        lo, hi = S.percentile_ci(c)
        res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(c).sum())}
    ycols = [f"y{j}" for j in range(nj)]
    priors = {v: tuple(float(x) for x in F.beta_binomial_fit(W.loc[W["version"] == v, ycols].sum(axis=1).astype(int),
                                                             np.full(int((W["version"] == v).sum()), nj))) for v in HV}
    curves = {v: {"maj": F.majority_truth_agreement(*priors[v], KS).tolist(),
                  "phi": F.rater_reliability(res[f"s2p|{v}"]["est"], res[f"s2r|{v}"]["est"], res[f"s2e|{v}"]["est"], KS).tolist()}
              for v in HV}
    prof = judge_profiles(W, nj)
    # 跨运行地板：同一 gold 项、同一 judge，主网格单次 vs 重复臂第一次判定的翻转率（检查 M0 跨臂取数是否引入额外翻转）
    Wi = W.set_index("item_id")
    xr = [float(Wi.at[i, f"y{j}"] != d[0]) for (j, i), d in per.items() if ids.variant_type_of(i) == "gold" and i in Wi.index]
    lg = np.array([res[f"lean|{j}|gold"]["est"] for j in range(nj)])
    lm = np.array([res[f"lean|{j}|mut"]["est"] for j in range(nj)])
    lean_r = float(np.corrcoef(lg, lm)[0, 1])
    n = {"models": models, "short": [SHORT.get(m, m) for m in models], "W": len(W), "W_by_version": {v: int((W["version"] == v).sum()) for v in HV},
         "W_task": int(W["task"].nunique()), "R": len(R), "R_by_version": {v: int((R["version"] == v).sum()) for v in RV},
         "R_mean_draws": float(R["R"].mean()) if len(R) else None, "P": len(P), "P_by_version": {v: int((P["version"] == v).sum()) for v in PV},
         "rinfo": rinfo, "xrun_gold": {"flip": float(np.mean(xr)), "n": len(xr)}}
    out = {"meta": {"script": "experiments/analysis/102_judge_instability.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": B, "seed": SEED, "cluster": "task", "KS": KS,
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": n, "stats": res, "priors": priors, "curves": curves, "profiles": prof.to_dict("records"), "lean_r": lean_r,
           "split_by_version": {v: {str(int(a)): int(c) for a, c in np.maximum(W.loc[W["version"] == v, ycols].sum(axis=1), nj - W.loc[W["version"] == v, ycols].sum(axis=1)).value_counts().items()} for v in HV}}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")
# ================================================================ report
C1, C2, C3, C4, CG, CP = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9d9d9d", "#b07aa1"
VC = {"gold": "#222222", "M0": "#8c8c8c", "M1": C3, "M2": CP, "M3": "#76b7b2", "M4": C1, "M5": C4}


def human_ref() -> dict | None:
    """F2.1 的人类对照数字（只读其 json）。"""
    return json.loads(F21_JSON.read_text("utf-8"))["stats"] if F21_JSON.exists() else None


def figures(R: dict) -> dict:
    plt = m98._plt()
    St, n = R["stats"], R["n"]
    nj, sh = len(n["models"]), n["short"]
    Hs = human_ref()
    out = {}
    # ---- 1 分歧从哪来：同一 judge 两次 vs 两个 judge（逐版本），与人对照
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    yy = np.arange(len(RV))[::-1]
    m98.errbar(ax[0], yy + .12, [St[f"rp_within|{v}"] for v in RV], 100, C1, "o", "同一 judge 重跑两次", 6)
    m98.errbar(ax[0], yy - .12, [St[f"rp_between|{v}"] for v in RV], 100, C3, "D", "两个不同 judge", 6)
    ax[0].set_yticks(yy, [f"{m98.VLAB[v]}（{n['R_by_version'][v]}）" for v in RV])
    ax[0].set_xlabel("两次判定不一致的比例（%，同一批重复判定项，95% 任务簇 CI）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    ax[0].set_title("(a) judge：同一个自己 vs 两个之间", loc="left")
    if Hs:      # (b) 与论文图 7(a) 同一函数（panels.self_vs_other；人 bt_*、judge rp_*|all，之比取 *_share 键）
        PNL, PST = m98.panels()
        PNL.self_vs_other(ax[1], Hs, St, PST.report_ps(hc={"h1": C3, "judge": C1}, ms=6, fs=9))
        ax[1].set_xticks([0, 1], ["人（稳定性臂 140 项，F2.1）", "judge（9 个，重复判定项合并）"], fontsize=9)
        ax[1].set_ylim(0, 24)
        ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    ax[1].set_title("(b) 与人对照：空心 = 同一个评判者自己重复，实心方块 = 两个评判者之间（95% 任务簇 CI）", loc="left", fontsize=9.5)
    fig.tight_layout()
    out["layers"] = m98.fig_png(plt, fig)
    # ---- 2 9 个 judge 画像：松紧 gold vs 改写；重跑抖动；与其余多数不一致
    P = pd.DataFrame(R["profiles"])
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
    lg = [St[f"lean|{j}|gold"] for j in range(nj)]
    lm = [St[f"lean|{j}|mut"] for j in range(nj)]
    yj = np.arange(nj)[::-1]
    m98.errbar(ax[0], yj + .12, lg, 100, "#222", "o", "原判据", 5)
    m98.errbar(ax[0], yj - .12, lm, 100, C3, "s", "改写合并", 5)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yj, sh)
    ax[0].set_xlabel("比同项其余 judge 更爱判“满足”（pp）← 偏严 ｜ 偏松 →")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title(f"(a) 松紧（原判据 vs 改写 r = {R['lean_r']:.2f}）", loc="left", fontsize=10)
    m98.errbar(ax[1], yj, [St[f"jit|{j}"] for j in range(nj)], 100, C1, "o", None, 6)
    ax[1].set_yticks(yj, sh)
    ax[1].set_xlabel("原判据上温度 0 重跑两两不一致（%）")
    ax[1].set_title("(b) 重跑抖动", loc="left", fontsize=10)
    ax[2].barh(yj, P["dis"] * 100, color=C4, height=.6)
    for y_, x in zip(yj, P["dis"] * 100):
        ax[2].text(x + .1, y_, f"{x:.1f}", va="center", fontsize=9)
    ax[2].set_yticks(yj, sh)
    ax[2].set_xlabel("与其余 8 个 judge 多数不一致（%，主网格全部项，点估计）")
    ax[2].set_title("(c) 合群程度", loc="left", fontsize=10)
    fig.tight_layout()
    out["judges"] = m98.fig_png(plt, fig)
    # ---- 3 改写对 judge 一致性：票型堆叠 + 分量森林图
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
    yv = np.arange(len(HV))[::-1]
    cols = [C2, "#a0cbe8", "#f1ce63", C4, C3]
    for i, v in enumerate(HV):
        left = 0
        for (a, b_), c in zip(SPLITS, cols):
            x = St[f"sp{a}{b_}|{v}"]["est"] * 100
            ax[0].barh(yv[i], x, left=left, color=c, label=f"{a}:{b_}" if i == 0 else None)
            if x > 4:
                ax[0].text(left + x / 2, yv[i], f"{x:.0f}", ha="center", va="center", fontsize=8)
            left += x
    ax[0].set_yticks(yv, [f"{m98.VLAB[v]}（{n['W_by_version'][v]}）" for v in HV])
    ax[0].set_xlim(0, 100); ax[0].set_xlabel("9 个 judge 的票型（%）")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=5, frameon=False, fontsize=8)
    yk = np.arange(len(MK))[::-1]
    m98.errbar(ax[1], yk + .15, [St[f"dpdis|{k}"] for k in MK], 100, "#333", "D", "两两不一致率的变化（pp）")
    m98.errbar(ax[1], yk - .05, [St[f"ds2e|{k}"] for k in MK], 200, C4, "o", "其中 ①+③（×2）")
    m98.errbar(ax[1], yk - .25, [St[f"ds2r|{k}"] for k in MK], 200, C2, "s", "其中 ② judge 松紧（×2）")
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yk, [m98.VLAB[k] for k in MK])
    ax[1].set_xlabel("Mk - 原判据（pp，95% 任务簇 CI）")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    ax[1].set_title("(b) 改写让 judge 更分歧，涨在哪一层", loc="left")
    fig.tight_layout()
    out["versions"] = m98.fig_png(plt, fig)
    # ---- 4 改写前后同一单元：满足率移动 / 改判率 vs 抖动 / 逐 judge Δflip 热图
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.0), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    yp = np.arange(len(PV))[::-1]
    m98.errbar(ax[0], yp, [St[f"pr_dp|{v}"] for v in PV], 100, "#333", "D", None, 6)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yp, [f"{m98.VLAB[v]}（{n['P_by_version'][v]}）" for v in PV])
    ax[0].set_xlabel("9 个 judge 判满足比例：改写 - 原判据（pp）")
    ax[0].set_title("(a) 判满足的比例往哪挪", loc="left", fontsize=10)
    m98.errbar(ax[1], yp + .15, [St[f"pr_j1flip|{v}"] for v in PV], 100, C3, "o", "单个 judge 改判（平均）", 6)
    m98.errbar(ax[1], yp - .15, [St[f"pr_mflip|{v}"] for v in PV], 100, "#333", "D", "9 票多数改判", 6)
    jm = np.mean([St[f"jit|{j}"]["est"] for j in range(nj)]) * 100
    ax[1].axvline(jm, color=C1, ls="--", lw=1)
    ax[1].text(jm + .2, -.45, f"重跑抖动 {jm:.1f}%", color=C1, fontsize=8)
    ax[1].set_yticks(yp, [m98.VLAB[v] for v in PV])
    ax[1].set_xlim(0, None)
    ax[1].set_xlabel("同一单元改写前后判定变了的比例（%）")
    ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    ax[1].set_title("(b) 改判 vs 自己的重跑抖动", loc="left", fontsize=10)
    D = np.array([[St[f"dflip|{j}|{v}"]["est"] * 100 for v in PV] for j in range(nj)])
    im = ax[2].imshow(D, cmap="Reds", vmin=0, vmax=max(10, D.max()), aspect="auto")
    for j in range(nj):
        for c, v in enumerate(PV):
            r = St[f"dflip|{j}|{v}"]
            ax[2].text(c, j, f"{D[j, c]:.1f}" + ("" if m98.excl0(r["ci"]) else "·"), ha="center", va="center", fontsize=8,
                       color="white" if D[j, c] > 6 else "#333")
    ax[2].set_xticks(range(len(PV)), [m98.VLAB[v] for v in PV], fontsize=8)
    ax[2].set_yticks(range(nj), sh, fontsize=8)
    fig.colorbar(im, ax=ax[2], label="Δflip（pp）", shrink=.85)
    ax[2].set_title("(c) 逐 judge 净翻转 Δflip = 改判 - 重跑抖动（· = CI 含 0）", loc="left", fontsize=9)
    fig.tight_layout()
    out["pair"] = m98.fig_png(plt, fig)
    # ---- 5 K 个 judge 多数票 vs 人
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ks = R["meta"]["KS"]
    for v in ("gold", "M1", "M5"):
        ax.plot(ks, np.array(R["curves"][v]["maj"]) * 100, "-o", color=VC[v], ms=4, lw=1.5, label=f"judge {m98.VLAB[v]}")
    if F21_JSON.exists():
        hc = json.loads(F21_JSON.read_text("utf-8"))["curves"]["gold"]["maj"]
        hk = json.loads(F21_JSON.read_text("utf-8"))["meta"]["KS"]
        ax.plot(hk, np.array(hc) * 100, "--", color=CG, lw=1.4, label="人 原判据（F2.1）")
    ax.axvline(9, color=CG, ls=":", lw=.8)
    ax.set_xticks(ks); ax.set_xlabel("参与多数票的 judge 数 K")
    ax.set_ylabel("与“无穷多 judge 多数票”一致（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    out["curves"] = m98.fig_png(plt, fig)
    return out


F118_JSON = REPO / "results/analysis/118_m0_human.json"
F23 = "2026-10-14-F2.3-同义改写的人类对照-技术版.html"


def f23_note() -> str:
    """第 4 节的 F2.3 交叉引用（2026-10-14 首次手工加入；2026-10-15 改由脚本从 118 json 现读，重算不再丢失）。"""
    if not F118_JSON.exists():
        return ""
    T, nu = (lambda d: (d["stats"], d["n"]))(json.loads(F118_JSON.read_text("utf-8")))
    c = lambda k: m98.ct(T[k], d=2)  # noqa: E731
    return (f'<p class="pending">2026-10-14 补充（develop agent（G9/G10 入库与 M0 分析））：本节 M0 的 Δflip 有了人类对照，见 '
            f'<a href="{F23}">F2.3</a> 第 2 节。同一批 {nu["n_main"]} 个单元、两侧都取 stability_t0 的 5 次判定时，'
            f"9 judge 平均 Δflip {c('p_excess|main')} pp（与本节量级一致）；人（G9/G10，同一函数）{c('h_pexcess|main')} pp，"
            f"judge − 人 {c('x_excess|panel|main')} pp。<b>judge 的 M0 多翻真实存在，但未超出人类对照</b>；"
            "人这一侧分辨率约 ±3 pp，不足以判定它是否 judge 独有。（数字从 <code>results/analysis/118_m0_human.json</code> 现读）</p>")


F93_JSON = REPO / "results/analysis/93_invariance_v12.json"
BACKFILL_TXT = (f"{m98.BACKFILL_TAG}（{m98.BACKFILL_AUTHOR}，工单 evidence-backfill.md 第 1 节）：新增第 8 节不变性 V̂_k、V̂₀、V̂_k − V̂₀"
                "（93_invariance.py 用判定缺口补齐后的 noisefloor_t0 / stability_t0 / m0_t0 重跑，读其 json）；第 0–7 节数字不变")


def _r(a: dict) -> dict:
    """93 的 agg（mean / ci_lo / ci_hi）→ {est, ci}，供 m98.ct / errbar 使用。"""
    return {"est": a["mean"], "ci": [a["ci_lo"], a["ci_hi"]]}


def invariance_figure(V: dict, sh: list) -> str:
    """第 8 节图：(a) 主切片 V̂_k（M0 与 M2–M4）与 V̂_k − V̂₀ 的面板值；(b) 逐 judge 的 V̂_k − V̂₀。"""
    plt = m98._plt()
    A, BM, models = V["by_mut"], V["by_model"], V["meta"]["models"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1, 1.2]})
    # (a) 与论文图 3(b) 同一函数（panels.invariance_excess，v0_row：另画 V̂_k 本身，M0 行 = V̂₀；本图不画逐 judge 竖线，逐 judge 见 (b)）
    PNL, PST = m98.panels()
    PNL.invariance_excess(ax[0], V, models, ["M2", "M3", "M4"],
                          PST.report_ps(vc={k: C3 for k in ("M2", "M3", "M4")}, vm={k: "o" for k in ("M2", "M3", "M4")}, ms=6),
                          judge_ticks=False, v0_row=True)
    ax[0].set_yticks(np.arange(4)[::-1], [f"{m98.VLAB[k]}（{A[k]['v']['n_unit']} 单元）" for k in ("M0", "M2", "M3", "M4")])
    ax[0].set_xlabel(r"$\times 10^{-2}$（95% 任务簇 CI）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    ax[0].set_title("(a) 9 judge 面板", loc="left")
    yj = np.arange(len(models))[::-1]
    for c, (k, col, mk) in enumerate((("M2", CP, "o"), ("M3", "#76b7b2", "s"), ("M4", C1, "D"))):
        m98.errbar(ax[1], yj + (1 - c) * .22, [_r(BM[m][k]["diff"]) for m in models], 100, col, mk, m98.VLAB[k], 4)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yj, sh)
    ax[1].set_xlabel(r"$\hat{V}_k-\hat{V}_0$（$\times 10^{-2}$，95% 任务簇 CI）")
    ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    ax[1].set_title("(b) 逐 judge", loc="left")
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def invariance_section(sh: list, F98: dict | None) -> str:
    """第 8 节：不变性（论文 §3.5 定义、§4.3 引用）。只读 93 的 json；F2.3 核对只读 93 转存的 118 数字。"""
    if not F93_JSON.exists():
        return ('<h2>8 不变性：V̂_k、V̂₀ 与 V̂_k − V̂₀</h2><div class="pending">待完成：先跑 '
                "<code>experiments/analysis/93_invariance.py</code>，再重跑本报告。</div>")
    V = json.loads(F93_JSON.read_text("utf-8"))
    A, BM, mt, SL = V["by_mut"], V["by_model"], V["meta"], V["slices"]
    ct = m98.ct
    c = lambda a, d=2: ct(_r(a), d=d)  # noqa: E731
    rows = []
    for k in ("M0", "M2", "M3", "M4"):
        a = A[k]
        rows.append([m98.VLAB[k], f"{a['v']['n_unit']}（{a['v']['n_task']} task）", f"{a['v']['n']:,}", c(a["delta"]), c(a["noise"]), c(a["v"]),
                     "—" if k == "M0" else c(a["v0_on_mk_units"]), "—（= V̂₀）" if k == "M0" else c(a["diff"]),
                     "—" if k == "M0" else f"{a['diff']['n']:,}"])
    srow = []
    for nm, lab in (("nf_m0", "noisefloor_t0 + m0_t0（原口径）"), ("stab", "stability_t0 单臂"), ("all", "三臂合并（主口径）")):
        b = SL[nm]["by_mut"]
        srow.append([lab, f"{SL[nm]['info']['n_units']}"]
                    + [c(b[k]["v"]) if b[k]["v"]["n"] else "—" for k in ("M0", "M2", "M3", "M4")]
                    + [c(b[k]["diff"]) if b[k]["diff"] and b[k]["diff"]["n"] else "—" for k in ("M2", "M3", "M4")])
    models = mt["models"]
    jrows = [[sh[j], c(BM[m]["M0"]["v"])] + [c(BM[m][k]["diff"]) for k in ("M2", "M3", "M4")] for j, m in enumerate(models)]
    nsig = {k: sum(m98.excl0(_r(BM[m][k]["diff"])["ci"]) and BM[m][k]["diff"]["mean"] > 0 for m in models) for k in ("M2", "M3", "M4")}
    x = V.get("vs_118")
    iv = F98["iv|all"] if F98 else None
    sg = lambda a: "" if m98.excl0(_r(a)["ci"]) else "（CI 含 0）"  # noqa: E731
    # 三个切片里各自可算的 V̂−V̂₀，显著性是否与主口径一致
    same = all(m98.excl0(_r(SL[nm]["by_mut"][k]["diff"])["ci"]) == m98.excl0(_r(A[k]["diff"])["ci"])
               for nm in SL for k in ("M2", "M3", "M4") if SL[nm]["by_mut"][k]["diff"] and SL[nm]["by_mut"][k]["diff"]["n"])
    rg = lambda k: (lambda lo, hi: f"{lo}" if lo == hi else f"{lo}–{hi}")(  # noqa: E731
        min(BM[m][k]["diff"]["n_unit"] for m in models), max(BM[m][k]["diff"]["n_unit"] for m in models))
    S_ = [f"<h2>8 不变性：V̂_k、V̂₀ 与 V̂_k − V̂₀</h2>",
          "<p>论文 §3.5：不变性违反 V_k = E<sub>j,u</sub>[δ_j(u,k)²]，δ_j 为同一 judge 在单元 u 上从 gold 到 Mk 的倾向移动；"
          "逐单元的无偏估计 V̂_k(u) = (p̂_k − p̂_g)² − p̂_k(1−p̂_k)/(R_k−1) − p̂_g(1−p̂_g)/(R_g−1)（<code>formulas.invariance_violation</code>，单元上可负、均值不截断）；"
          "k = 0（同义改写 M0）记 V̂₀。V̂_k − V̂₀ 只在同一 judge 同时有 Mk 与 M0 的单元上逐条相减。M1 按构造新增检查点，不报不变性；M5 无一一对应单元。"
          "单元 = 判据族 × 回答档位；数据为重复判定臂（R ≈ 5，温度 0，去 CANNOT_ASSESS），剔除 M0 认证不通过的 2 条判据；"
          f"均值为 (judge × 单元) 记录等权，CI 为任务簇 bootstrap，B = {mt['boot']}。</p>",
          m98.figure(invariance_figure(V, sh), "(a) 主口径（三臂合并）下 9 judge 的 V̂_k 与 V̂_k − V̂₀；(b) 逐 judge 的 V̂_k − V̂₀（每个 judge 只有 75–296 个单元，CI 宽）。"),
          m98.table(["改写", "单元", "judge × 单元", "朴素改判率 Δ", "两侧二项噪声", "V̂_k", "同批单元上的 V̂₀", "V̂_k − V̂₀", "相减记录数"], rows),
          "<p class=\"meta\">表中均为 ×10⁻²；“朴素改判率 Δ” = 全配对不一致率（formulas.d_cross），V̂_k = Δ − 两侧各自重跑抖动的一半之和（与 net_sensitivity 恒等，"
          f"脚本逐条自检残差 {mt['max_identity_residual']:.0e}）。</p>",
          "<h3>8.1 三种取数口径</h3>",
          m98.table(["切片", "单元", "V̂₀", "V̂ M2", "V̂ M3", "V̂ M4", "V̂−V̂₀ M2", "V̂−V̂₀ M3", "V̂−V̂₀ M4"], srow),
          "<h3>8.2 逐 judge</h3>",
          m98.table(["judge", "V̂₀"] + [f"V̂−V̂₀ {m98.VLAB[k]}" for k in ("M2", "M3", "M4")], jrows),
          m98.ul([
              f"主口径：V̂₀ = {c(A['M0']['v'])} ×10⁻²{sg(A['M0']['v'])}：同义改写也会移动单个 judge 的倾向（与第 4 节 M0 的 Δflip 同向）。"
              + "；".join(f"{m98.VLAB[k]} V̂ − V̂₀ = {c(A[k]['diff'])}{sg(A[k]['diff'])}" for k in ("M2", "M3", "M4"))
              + "（×10⁻²）。与第 4 节 Δflip 的读法一致：负向化与同义改写分不开，主观化、去自包含比同义改写多移动。",
              f"逐 judge：V̂ − V̂₀ 显著为正的 judge 数 " + "、".join(f"{m98.VLAB[k]} {nsig[k]}/9" for k in ("M2", "M3", "M4"))
              + f"；每个 judge 的单元数 " + "、".join(f"{m98.VLAB[k]} {rg(k)}" for k in ("M2", "M3", "M4"))
              + "（去自包含、负向化只在 noisefloor_t0 里），逐 judge 区间宽，以面板值为准。",
              f"口径差异：原口径（gold 取 noisefloor_t0、M0 取 m0_t0）V̂₀ = {c(SL['nf_m0']['by_mut']['M0']['v'])}，单臂 stability_t0 为 "
              f"{c(SL['stab']['by_mut']['M0']['v'])}。原口径的 gold 与 M0 来自两次独立运行，V̂₀ 里含有臂间漂移"
              + (f"（F1.1.1 第 1 节：同一 judge × 项跨臂 V̂ = {ct(iv)} ×10⁻²）" if iv else "")
              + "；三臂合并取并集单元、把同一 judge × 项的跨臂判定拼接。三种口径下 V̂ − V̂₀ 的显著性"
              + ("相同。" if same else "不完全相同，见 8.1 表。")
              + "原口径切片的点估计与样本量与 2026-10-09 的旧产出逐位相同（缺口补齐只涉及 stability_t0 与 policy_rank，不碰 noisefloor_t0 / m0_t0）。",
              (f"与 F2.3 核对：F2.3 在同一批 stability_t0 单元上报的逐 judge V（<code>j_V|·|main</code>）9 个平均 {x['judge_mean_V'] * 100:.2f} ×10⁻²，"
               f"与本节 stab 切片的 V̂₀ {x['stab_V0']['mean'] * 100:.2f} ×10⁻² 一致（同一函数、同一批单元）。"
               f"<b>F2.3 正文所称“不变性违反 V₀”{ct(x['panel_shift_sq'])} ×10⁻² 是另一个量</b>：它是 9 judge 平均移动的平方 E<sub>u</sub>[δ_J(u)²]"
               "（先对 judge 平均 δ、再平方，<code>p_net|main</code>），而 §3.5 的 V_0 是逐 judge 平方再平均；judge 之间方向不一的移动在前者里相互抵消，所以前者只有后者的约 "
               f"{x['panel_shift_sq']['est'] / x['judge_mean_V']:.0%}。"
               "二者都正确，但不是同一个定义：论文 §4.3 若引 V̂₀ 应取本节的数（或在 F2.3 的数旁注明是面板平均移动的平方）。") if x else ""]),
          "<p class=\"meta\">数字从 <code>results/analysis/93_invariance_v12.json</code> 现读"
          f"（{mt['generated_at']}，<code>experiments/analysis/93_invariance.py</code>）。</p>"]
    return "".join(S_)


#: 2026-10-19 评审复算 R5/R6（工单 openspec/changes/paper-rewrite/review-r1-recompute.md；红队数学 RM-01 / RM-06）
F126_JSON = REPO / "results/analysis/126_review_invariance_jitter.json"
R56_TAG = "2026-10-19 评审复算 R5/R6"
R56_AUTHOR = "develop agent（评审复算 R1–R7）"
R56_TXT = (f"{R56_TAG}（{R56_AUTHOR}，工单 review-r1-recompute.md）：新增第 9 节——R5 Δflip 增量在 gold、Mk、M0 共有单元上重算，"
           "并给改写侧抖动也扣除的双侧口径（formulas.flip_increment_vs_m0）；R6 人 vs judge 抖动倍数改在同一批 232 个金标准重测项上算"
           "（formulas.matched_instability_ratio）。数字读 126_review_invariance_jitter.json；第 0–8 节数字不变")
MK4 = ["M1", "M2", "M3", "M4"]


def review_r56_section() -> str:
    """第 9 节：评审复算 R5（RM-01）与 R6（RM-06）。只读 126 的 json，不重算。"""
    if not F126_JSON.exists():
        return ('<h2>9 评审复算：不变性增量的抖动扣除与同单元（R5）、人 vs judge 抖动倍数（R6）</h2><div class="pending">待完成：先跑 '
                "<code>experiments/analysis/126_review_invariance_jitter.py</code>。</div>")
    X = json.loads(F126_JSON.read_text("utf-8"))
    T, n, o, mt = X["stats"], X["n"], X["old"], X["meta"]
    ct, sig = m98.ct, m98.sig
    c = lambda r: ct(r, d=2) + ("" if m98.excl0(r["ci"]) else "（含 0）")  # noqa: E731
    rows = [[m98.VLAB[k], c(o["r5a"][k]) + f"<br><span class='meta'>{o['r5a_n'][k]:,} / {o['r5a_n']['M0']} 单元（不同批）</span>",
             c(T[f"r5b_one|{k}"]) + f"<br><span class='meta'>{n['r5_sgl'][k]['unit']} 单元</span>",
             c(T[f"r5c_one|{k}"]) + f"<br><span class='meta'>{n['r5_rep'][k]['unit']} 单元</span>",
             c(T[f"r5c_two|{k}"]), ct(T[f"r5c_gap|{k}"], d=2) + sig(T[f"r5c_gap|{k}"])] for k in MK4]
    r6 = n["r6"]
    pc = lambda r: f"{r['est']:.1%} [{r['ci'][0]:.1%}, {r['ci'][1]:.1%}]"  # noqa: E731
    xx = lambda r: f"{r['est']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"  # noqa: E731
    rows6 = [[f"旧（论文 v0.4 口径）：人 {r6['n_items']} 项 vs judge 全部 1,592 重复判定项（含 M1–M5）", pc(o["human_rt_flip"]), pc(o["judge_within_all"]),
              f"{o['ratio_paper']:.2f}（点估计，两边不同项集，无 CI）"],
             ["旧口径变体：judge 只取重复判定 gold 项（仍非同一批）", pc(o["human_rt_flip"]), pc(o["judge_within_gold"]), f"{o['ratio_gold_all']:.2f}（同上）"]]
    for g, lab in (("p9", "9 judge"), ("p4", "4 个代表 judge")):
        rows6 += [[f"新：同一批 {r6['n_items']} 项，{lab}，臂内重跑（同期）", pc(T["h_item"]), pc(T[f"j_{g}"]), "<b>" + xx(T[f"ratio_item_{g}"]) + "</b>"],
                  [f"新：同上，人按重测对加权（= rt_flip 的同项版）", pc(T["h_pair"]), pc(T[f"j_{g}"]), xx(T[f"ratio_pair_{g}"])],
                  [f"新：同一批项，{lab}，跨期（主网格 vs stability_t0）", pc(T["h_item"]), pc(T[f"jx_{g}"]), xx(T[f"ratio_x_{g}"])]]
    models = n["models"]
    jrows = [[REP_SHORT[m], pc(T[f"jw|{m}"]), pc(T[f"jx|{m}"]),
              xx(T[f"ratio_item|{m}"]) if f"ratio_item|{m}" in T else "—"] for m in REP]
    dt = r6["dates"]
    sgn = {k: (m98.excl0(o["r5a"][k]["ci"]), m98.excl0(T[f"r5b_one|{k}"]["ci"]), m98.excl0(T[f"r5c_one|{k}"]["ci"]),
               m98.excl0(T[f"r5c_two|{k}"]["ci"])) for k in MK4}
    chg = [k for k in MK4 if len(set(sgn[k])) > 1]
    return "".join([
        "<h2>9 评审复算（2026-10-19）：不变性增量的抖动扣除与同单元（R5）、人 vs judge 抖动倍数（R6）</h2>",
        f"<p class='meta'>撰写者：{R56_AUTHOR}　生成时间：{mt['generated_at']}　依据：v0.4 第 1 轮评审红队·数学 RM-01、RM-06；"
        f"工单 <code>openspec/changes/paper-rewrite/review-r1-recompute.md</code>。数字从 <code>{F126_JSON.relative_to(ROOT)}</code> 现读"
        f"（<code>experiments/analysis/126_review_invariance_jitter.py</code>；任务簇 bootstrap，B = {mt['B']}，各表联合重抽）。"
        "第 4 节的现口径不改，新口径并排。</p>",
        "<h3>9.1 R5：Δflip_k − Δflip_0 的两个问题</h3>",
        m98.ul([
            "<b>抖动在增量里恒等相消</b>：第 4 节 Δflip_v = 改判率_v − θ̂_g，两项扣的是同一个金标准侧抖动 θ̂_g，"
            "所以“比 M0 多”恒等于两个朴素改判率之差，并没有扣掉任何抖动。其期望含改写侧版本之间的抖动差 "
            "E[p_k(1−p_k)] − E[p_0(1−p_0)]。双侧口径给每一项扣 (θ̂_g + θ̂_改写)/2（= <code>net_sensitivity</code>，与第 8 节 V̂_k 恒等），"
            "增量 = [Δ̂_k − (θ̂_g + θ̂_k)/2] − [Δ̂_0 − (θ̂_g + θ̂_0)/2]，两口径之差 = −(θ̂_k − θ̂_0)/2（<code>formulas.flip_increment_vs_m0</code>）。",
            f"<b>三者原先不是同一批单元</b>：现口径 M1–M4 取主网格单次判定（{'、'.join(f'{k} {o['r5a_n'][k]:,}' for k in MK4)} 个单元），"
            f"M0 取 m0_t0 第一次判定（{o['r5a_n']['M0']} 个单元），θ̂_g 又取自另一批重复判定 gold 项。"
            "下表 (B) 只留同时有 gold、Mk、M0 的单元、仍用现口径取数；(C) 用三臂合并的重复判定（同 93 的 all 切片，另收 M1），"
            "每条记录 = 同一 judge × 同一单元，gold、Mk、M0 三者都在，单侧 / 双侧在同一批记录上算。"]),
        m98.table(["改写", "(A) 现口径：比 M0 多（第 4 节）", "(B) 同单元·单次判定·单侧", "(C1) 同单元·重复判定·单侧",
                   "(C2) 同单元·重复判定·双侧（新）", "C2 − C1 = −(θ̂_k − θ̂_0)/2"], rows),
        "<p class='meta'>单位 pp（×10⁻²），95% 任务簇 CI。(C) 每格每侧平均约 "
        + "、".join(f"{k} {n['r5_rep_meanR'][k]:.1f}" for k in MK4)
        + " 次判定；(C2) 与第 8 节 V̂_k − V̂₀ 在 M2–M4 上逐位相同（同一组记录、恒等式，单测 test_flip_increment_two_sided_equals_invariance_difference）。"
        "M1 在第 8 节不报不变性，这里只作 Δflip 增量。</p>",
        m98.ul([
            "两口径之差 |C2 − C1| 不超过 " + f"{max(abs(T[f'r5c_gap|{k}']['est']) for k in MK4) * 100:.2f} pp：改写侧抖动差本身不大，"
            "仅在 " + ("、".join(m98.VLAB[k] for k in MK4 if m98.excl0(T[f'r5c_gap|{k}']['ci'])) or "无") + " 上 CI 不含 0"
            "（差为负 = 改写版本的 judge 比 M0 版本更抖，单侧口径把这部分记成了写法效应；差为正反之）。",
            "同单元限定（A → B）对复合化影响最大：" + f"{ct(o['r5a']['M1'], d=2)} → {ct(T['r5b_one|M1'], d=2)}"
            "；主观化 " + f"{ct(o['r5a']['M2'], d=2)} → {ct(T['r5b_one|M2'], d=2)}、去自包含 {ct(o['r5a']['M3'], d=2)} → {ct(T['r5b_one|M3'], d=2)}。"
            "单次判定口径下每单元只有一次 M0，CI 较宽；(C) 的重复判定口径每侧约 5 次，方差小但单元更少（M3、M4 只在 noisefloor_t0 里）。",
            ("<b>结论层变化</b>：" + "；".join(
                f"{m98.VLAB[k]} 显著性 (A/B/C1/C2) = {'/'.join('显著' if s else '含 0' for s in sgn[k])}" for k in chg)
             + "。其余改写四种口径下显著性一致（复合化、主观化都显著为正；负向化都含 0）。") if chg else
            "<b>结论层变化</b>：四种口径下各改写的显著性一致。",
            "论文写法：增量应称“相对同义改写的改判增量”；若保留“扣除抖动”一词，应以 (C2) 双侧口径为准（与 V̂_k − V̂₀ 同一量），"
            "并注明三者原先来自不同单元集合。"]),
        "<h3>9.2 R6：人 vs judge 抖动倍数，同一批项</h3>",
        m98.ul([
            f"项集：稳定性臂同人重测的 {r6['n_items']} 个金标准项（{r6['n_task']} task，{r6['n_pairs']} 个重测对，人按先后两次曝光配对，同 F2.1）。"
            f"judge 侧取同一批项在 stability_t0 臂的重复判定（9 judge 每项各 {min(r6['judge_mean_R'].values()):.0f} 次，两两不一致 = <code>stats.discordance</code>）。",
            f"时间间隔不同：人每对隔 ≥ 5 天；judge 臂内重跑同期（stability_t0 判定日期 {dt['stab']['min']} 至 {dt['stab']['max']}）。"
            f"跨期附注：同一 judge 的主网格单次判定（{dt['main']['min']} 至 {dt['main']['max']}）与 stability_t0 各次的不一致率，间隔 2–6 周，作为与人间隔可比（数周）的对照。",
            "倍数 = 人的翻转率 / judge 两两不一致率（<code>formulas.matched_instability_ratio</code>），分子分母在同一组任务簇重抽上同时取值。"]),
        m98.table(["口径", "人：同人重测翻转", "judge：重跑不一致", "倍数 人 / judge"], rows6),
        m98.table(["代表 judge", "臂内重跑（同期）", "跨期", "倍数（项等权，臂内）"], jrows),
        m98.ul([
            f"<b>旧 → 新</b>：论文“约三倍”= {o['human_rt_flip']['est']:.1%} / {o['judge_within_all']['est']:.1%} = {o['ratio_paper']:.2f}，两边项集不同。"
            f"同一批 {r6['n_items']} 个金标准项上：9 judge {xx(T['ratio_item_p9'])} 倍、4 个代表 judge {xx(T['ratio_item_p4'])} 倍；"
            f"跨期对照 9 judge {xx(T['ratio_x_p9'])}、4 个代表 {xx(T['ratio_x_p4'])}。",
            "<b>结论层变化</b>：方向与显著性不变——所有口径的 CI 下限都远大于 1，人重标同一项的翻转显著多于 judge 重跑；"
            f"“约三倍”在同一批项上仍成立（9 judge 约 {T['ratio_item_p9']['est']:.1f} 倍、代表 judge 约 {T['ratio_item_p4']['est']:.1f} 倍），"
            f"但倍数随 judge 集合而变（代表 judge 逐个 {min(T[f'ratio_item|{m}']['est'] for m in REP):.1f}–{max(T[f'ratio_item|{m}']['est'] for m in REP):.1f} 倍）；"
            f"宜写成“约 {T['ratio_item_p9']['est']:.1f}–{T['ratio_item_p4']['est']:.1f} 倍（同一批金标准项）”并注明人隔 ≥ 5 天、judge 同期。"
            f"judge 跨期不一致（9 judge {T['jx_p9']['est']:.1%}、代表 {T['jx_p4']['est']:.1%}）与同期（{T['j_p9']['est']:.1%}、{T['j_p4']['est']:.1%}）"
            f"{'相近' if abs(T['jx_p9']['est'] - T['j_p9']['est']) < .01 else '有差别'}，跨期倍数 CI 下限仍 &gt; 1，间隔差异不改变方向。"])])


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    R = json.loads(in_json.read_text("utf-8"))
    St, n = R["stats"], R["n"]
    Fg = figures(R)
    Hs = human_ref()
    ct, sig, ul, table, figure = m98.ct, m98.sig, m98.ul, m98.table, m98.figure
    pc = lambda r, d=0: f"{r['est']:.{d}%} [{r['ci'][0]:.{d}%}, {r['ci'][1]:.{d}%}]"
    now = time.strftime("%Y-%m-%d %H:%M")
    nj, sh = len(n["models"]), n["short"]
    rng = f"主网格 {n['W']:,} 项（9 judge 齐）；重复判定 {n['R']:,} 项；改写配对 {n['P']:,} 对"
    key = {"两 judge 不一致 gold": round(St["pdis|gold"]["est"], 3), "同 judge/异 judge": round(St["rp_share|all"]["est"], 2),
           "σ²_r 份额": round(St["rshare|all"]["est"], 3), "M0 Δflip": round(St["pr_dflip|M0"]["est"], 3)}
    prev_vlog = m98.read_version_log(out_html)
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = m98.gapfill_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = m98.wave3_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="本报告的 judge 数字不变，只有引用的人类参照（F2.1 / F2.3 json）随之更新")
    vlog = m98.wave4_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="本报告的 judge 数字不变，只有引用的人类参照（F2.1 / F2.3 json）随之更新")
    vlog = m98.once_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key}, m98.BACKFILL_TAG, BACKFILL_TXT)
    vlog = m98.once_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key}, R56_TAG, R56_TXT)
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    P = pd.DataFrame(R["profiles"])
    lean = [St[f"lean|{j}|gold"]["est"] for j in range(nj)]
    hcmp = (f"人的对应数字（F2.1）：两人不一致 {Hs['pdis|gold']['est']:.1%}、同人/异人 {Hs['bt_share']['est']:.0%}、个人松紧份额 {Hs['rshare|all']['est']:.1%}。"
            if Hs else "")
    summ = [
        f"两个不同 judge 在同一项上的不一致率：原判据 {pc(St['pdis|gold'], 1)}，全部版本 {pc(St['pdis|all'], 1)}（主网格单次判定，{n['W']:,} 项，不用人类标注）。约为两个人之间的一半。",
        f"同一批重复判定项上：同一 judge 重跑两次不一致 {pc(St['rp_within|all'], 1)}，两个不同 judge {pc(St['rp_between|all'], 1)}，"
        f"同 / 异 = {pc(St['rp_share|all'])}：<b>judge 之间的分歧约一半是 judge 自己的重跑抖动</b>（人这一比例约{m98.cheng(Hs['bt_share']['est']) if Hs else '—'}，F2.1）。",
        f"judge 松紧（σ²_r）只占两两分歧的 {pc(St['rshare|all'], 1)}；9 个 judge 的松紧从 {min(lean) * 100:+.1f} 到 {max(lean) * 100:+.1f} pp，"
        f"原判据与改写上高度一致（r = {R['lean_r']:.2f}）：是每个 judge 稳定的“性格”，但量很小。" + hcmp,
        "改写让 judge 更分歧：两两不一致率 " + "；".join(f"{k} {ct(St[f'dpdis|{k}'], d=1)}{sig(St[f'dpdis|{k}'])}" for k in MK)
        + " pp。复合化、去自包含、粗粒化显著上升，主观化、负向化不变；上升几乎全在 ①+③。与人的模式相同。",
        "同一单元改写前后，单个 judge 的净翻转 Δflip = 改判 − 重跑抖动（复现 Weng et al. 2026）：" + "；".join(f"{m98.VLAB[v]} {ct(St[f'pr_dflip|{v}'], d=1)}" for v in PV)
        + " pp。<b>同义改写 M0 也显著高于抖动</b>；负向化与抖动不可分辨；主观化、去自包含与复合化同量级。",
        f"9 个 judge 的 Φ₉ 原判据 {ct(St['phi9|gold'], k=1, sign=False)}（单个 Φ₁ {ct(St['phi1|gold'], k=1, sign=False)}）；"
        f"Beta-二项下 9 票多数与“无穷多 judge 多数”一致 {R['curves']['gold']['maj'][KS.index(9)]:.1%}。",
    ]
    if F93_JSON.exists():
        A93 = json.loads(F93_JSON.read_text("utf-8"))["by_mut"]
        summ.append("不变性（第 8 节，§3.5 的 V̂_k，×10⁻²）：V̂₀ " + ct(_r(A93["M0"]["v"])) + "；V̂_k − V̂₀ "
                    + "；".join(f"{m98.VLAB[k]} {ct(_r(A93[k]['diff']))}" for k in ("M2", "M3", "M4"))
                    + "。与 Δflip 同一结论，且是 §3.5 定义的直接估计。")
    if F126_JSON.exists():
        X6j = json.loads(F126_JSON.read_text("utf-8"))
        X6, n6 = X6j["stats"], X6j["n"]["r6"]["n_items"]
        summ.append("<b>评审复算（2026-10-19，第 9 节）</b>：Δflip 增量在 gold/Mk/M0 共有单元上、两侧都扣抖动后（≡ V̂_k − V̂₀）"
                    + "；".join(f"{m98.VLAB[k]} {ct(X6[f'r5c_two|{k}'], d=2)}" for k in MK4)
                    + f" pp；人 vs judge 抖动倍数在同一批 {n6} 个金标准项上为 "
                    + f"{X6['ratio_item_p9']['est']:.2f} [{X6['ratio_item_p9']['ci'][0]:.2f}, {X6['ratio_item_p9']['ci'][1]:.2f}]（9 judge）/ "
                    + f"{X6['ratio_item_p4']['est']:.2f} [{X6['ratio_item_p4']['ci'][0]:.2f}, {X6['ratio_item_p4']['ci'][1]:.2f}]（4 个代表）。")
    S_ = [f"""<h1>F2.2 judge 不稳定性：不看人，只看 9 个 LLM judge</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　对称篇：<a href="{F21}">F2.1 人类不稳定性</a>
生成脚本 <code>experiments/analysis/102_judge_instability.py</code>（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　活文档。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">模型（本文；与 F2.1 对称）：judge j 对项 u 的单次判定 y ~ Bernoulli(p_ju)，p_ju = p(u) + α_j + γ_ju。
① 重跑抖动 p(1−p)、② judge 松紧 α、③ judge × 项交互 γ；同一项上随机两个 judge 的不一致率 = 2·(E[p(1−p)] + σ²_α + σ²_γ)。
<b>不使用任何人类标注</b>。judge 是固定的 9 个模型（不是从总体随机抽的），G 理论分量与 Φ 按“这 9 个”解读。
CI：95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，各表联合重抽；派生量在同一组重抽上相减。</p>"""]
    S_.append("<h2>0 数据</h2>" + table(["来源", "规模", "用于"], [
        ["主网格单次判定（percriterion_cot_zh_v1 / t=0 / k=1）", f"{n['W']:,} 项 × 9 judge（{n['W_task']} task）；" + "、".join(f"{v} {n['W_by_version'][v]}" for v in HV), "②③①合计、票型、松紧、可靠度"],
        ["重复判定臂（noisefloor_t0、stability_t0、m0_t0）", f"{n['R']:,} 项，9 judge 每项平均 {n['R_mean_draws']:.1f} 次；" + "、".join(f"{v} {n['R_by_version'][v]}" for v in RV), "① 重跑抖动、同 judge vs 异 judge"],
        ["改写配对（同一单元 gold × Mk）", f"{n['P']:,} 对；" + "、".join(f"{v} {n['P_by_version'][v]}" for v in PV) + "（M0 侧取 m0_t0 每 judge 第一次判定；剔除 2 条认证失败判据）", "改写前后的判定移动、Δflip"],
        ["judge", "、".join(sh), "面板 v1.2"]]))
    S_.append(f"<h2>1 judge 与 judge 的分歧从哪来</h2>{figure(Fg['layers'], '(a) 同一批重复判定项上（项等权）：同一 judge 的 5 次判定两两不一致（9 个 judge 平均） vs 两个不同 judge 的判定全配对不一致（36 对平均）。(b) 与 F2.1 的人类对照（人：稳定性臂同人重测 vs 同项异人）。')}")
    S_.append(ul([
        f"合并：同一 judge {pc(St['rp_within|all'], 1)}，两个 judge {pc(St['rp_between|all'], 1)}，比值 {pc(St['rp_share|all'])}；各版本比值都在 45%–53%。",
        f"即 judge 间分歧约一半是“同一个 judge 自己也会变”，另一半是 judge 对具体题的稳定看法（③）与松紧（②，约 1%）。"
        + (f"人这一比值约 {Hs['bt_share']['est']:.0%}：人的分歧更多是自己拿不准，judge 的分歧更多是“不同模型对同一道题有不同的稳定看法”。" if Hs else ""),
        f"主网格两两不一致（原判据 {St['pdis|gold']['est']:.1%}）与重复判定项上的“两个 judge”（{St['rp_between|gold']['est']:.1%}）不同：重复判定项按设计偏难（与 F2.1 稳定性臂同理），比值必须在同一批项上算。"]))
    S_.append(f"<h2>2 9 个 judge 的画像</h2>{figure(Fg['judges'], '(a) 松紧 = 该 judge 判定 − 同项 9 个均值（×9/8 去掉自己）；(b) 原判据上重复判定的两两不一致；(c) 与其余 8 个多数不一致（4:4 剔除）。')}")
    ji = sorted(range(nj), key=lambda j: St[f"jit|{j}"]["est"])
    S_.append(ul([
        f"σ²_r：原判据 {ct(St['s2r|gold'], sign=False)}、合并 {ct(St['s2r|all'], sign=False)} ×10⁻²，占两两分歧 {pc(St['rshare|gold'], 1)}（gold）。"
        f"最松 {sh[int(np.argmax(lean))]}（{max(lean) * 100:+.1f} pp），最严 {sh[int(np.argmin(lean))]}（{min(lean) * 100:+.1f} pp）；原判据与改写上的松紧 r = {R['lean_r']:.2f}（9 个点，点估计）。",
        f"重跑抖动差别大：最稳 {sh[ji[0]]} {St[f'jit|{ji[0]}']['est']:.1%}、{sh[ji[1]]} {St[f'jit|{ji[1]}']['est']:.1%}，最抖 {sh[ji[-1]]} {pc(St[f'jit|{ji[-1]}'], 1)}。"
        "抖动大的 judge 在后面的 Δflip 里扣得也多，单看改判率会误判它“对写法最敏感”（同 Weng et al. 对 GPT-5.4-mini 的提醒）。",
        f"与其余 8 个多数最不一致的是 {sh[int(P['dis'].idxmax())]}（{P['dis'].max():.1%}），最一致的是 {sh[int(P['dis'].idxmin())]}（{P['dis'].min():.1%}）。"]))
    S_.append(f"<h2>3 改写对 judge 一致性的影响</h2>{figure(Fg['versions'], '(a) 主网格项上 9 个 judge 的票型分布；(b) 两两不一致率的版本差与 G 理论 σ²_e、σ²_r 各自的差（×2 换到不一致率单位）。')}")
    S_.append(ul([
        "两两不一致率（pp）：" + "；".join(f"{k} {ct(St[f'dpdis|{k}'], d=1)}" for k in MK) + "。9:0 全票率：" + "、".join(f"{m98.VLAB[v]} {St[f'sp90|{v}']['est']:.0%}" for v in HV) + "。",
        "涨的几乎全在 σ²_e（重跑抖动 + judge × 项看法），松紧 σ²_r 的变化在 0.01–0.07 ×10⁻² 量级：改写不会让某个 judge 整体变严，而是让各 judge 在具体题上的看法分开。",
        "与 F2.1 人的版本差同形：复合化、去自包含、粗粒化让人和 judge 都更分歧，主观化、负向化两边都不变。"]))
    S_.append("<h2>4 同一单元改写前后，judge 怎么变</h2>" + f23_note())
    S_.append(f"{figure(Fg['pair'], '(a) 9 个 judge 判满足比例的移动；(b) 单个 judge 改判率（9 个平均）与 9 票多数改判率，虚线为 9 个 judge 原判据重跑抖动均值；(c) 逐 judge Δflip = 该 judge 改判率 − 其原判据重跑抖动（formulas.delta_flip，复现 Weng et al. 2026 §3.4）。')}")
    S_.append(table(["改写", "配对", "Δp（pp）", "单个 judge 改判", "Δflip（pp）", "比 M0 多（pp）", "9 票多数改判", "多数改判里 满足→不满足"],
                    [[m98.VLAB[v], n["P_by_version"][v], ct(St[f"pr_dp|{v}"], d=1), pc(St[f"pr_j1flip|{v}"], 1), ct(St[f"pr_dflip|{v}"], d=1),
                      ("—" if v == "M0" else ct(St[f"pr_j1flip_vs0|{v}"], d=1)), pc(St[f"pr_mflip|{v}"], 1), pc(St[f"pr_down|{v}"])] for v in PV]))
    S_.append(ul([
        f"同义改写 M0（意思不变、经认证）：Δflip {ct(St['pr_dflip|M0'], d=1)} pp，显著大于 0，量级与 Weng et al. 报告的 certified Δflip（3.5%–7.6%）下沿相当；判满足比例还略降 {ct(St['pr_dp|M0'], d=1)} pp。",
        f"负向化：Δflip {ct(St['pr_dflip|M4'], d=1)} pp，与抖动不可分辨，比 M0 还低（{ct(St['pr_j1flip_vs0|M4'], d=1)}）——<b>judge 把负向写法当成同一个意思</b>，与 F2.1 人一侧一致。",
        f"主观化、去自包含：Δflip {ct(St['pr_dflip|M2'], d=1)}、{ct(St['pr_dflip|M3'], d=1)} pp，与复合化（{ct(St['pr_dflip|M1'], d=1)}）同量级、都比 M0 多约 5 pp："
        "它们不是“只换说法”。主观化把判定推向满足（Δp " + ct(St["pr_dp|M2"], d=1) + "），去自包含整体不挪但逐题翻（与 F2.1 人一侧相同）。",
        "逐 judge（图 c）：9 个 judge 的模式一致——M1/M2/M3 都在 4–11 pp，M4 都接近 0；没有哪个 judge 对写法“免疫”。"
        "M0 逐 judge 多数 CI 含 0（每个 judge 只有 282 对），9 个合起来才显著：同义改写的效应小、但普遍。",
        f"9 票多数改判比单个 judge 少约 0.5–2 pp：合议能抹掉一部分各 judge 自己的翻转，但写法造成的移动是 judge 共同的（F1.1.2 的共享偏），合议去不掉。",
        f"限定：Δflip 的抖动取原判据重复判定项（与配对单元不是同一批项）；M0 侧取 m0_t0 臂第一次判定、gold 侧取主网格。"
        f"跨运行检查：同一 gold 项上主网格与重复臂第一次判定的翻转率 {n['xrun_gold']['flip']:.1%}（{n['xrun_gold']['n']:,} 个 judge × 项），"
        f"与臂内重跑抖动（{St['rp_within|gold']['est']:.1%}）相当，跨臂取数没有引入额外翻转，M0 的 Δflip 不是运行批次造成的。"]))
    S_.append(f"<h2>5 几个 judge 的多数票才够稳</h2>{figure(Fg['curves'], 'Beta-二项拟合 9 票 k 的分布（formulas.beta_binomial_fit），formulas.majority_truth_agreement；假设 judge 可交换（实际 9 个固定、松紧不同），为近似。虚线为 F2.1 人的同一曲线。')}")
    mj = R["curves"]["gold"]["maj"]
    S_.append(ul([
        "K 个 judge 多数票与“无穷多 judge 多数票”一致（原判据）：" + "、".join(f"K={k} {mj[i]:.1%}" for i, k in enumerate(KS)) + "。",
        f"Φ₁ 原判据 {ct(St['phi1|gold'], k=1, sign=False)}、Φ₉ {ct(St['phi9|gold'], k=1, sign=False)}；主观化、粗粒化的 Φ₁ 降到 {St['phi1|M2']['est']:.2f}、{St['phi1|M5']['est']:.2f}。",
        "注意这里的“稳”是 judge 之间彼此一致，不是“对”：F1.1.2 显示 judge 会一起偏向同一边，judge 之间越一致、共享偏越不可见。"]))
    ri = [n["models"].index(m) for m in REP]
    S_.append("<h2>6 代表 judge 逐个报告</h2><p>主表口径（2026-10-11 定，对照 Weng et al. 2026 的逐模型报告）：OpenAI / Anthropic / DeepSeek / 智谱 各取一个，"
              "取该家原判据上与人类多数一致率最高的型号（F1.1.1 口径）。Gemini 暂不纳入：唯一可用的 Gemini 3.7 Flash 参与过候选判据预筛，已因循环性退出 v1.2 面板。"
              "下表数字与第 2、4 节同源（9-judge 面板内的逐 judge 统计）。</p>"
              + table(["judge", "松紧（pp）", "重跑抖动", "与其余 8 个多数不一致"] + [f"Δflip {m98.VLAB[v]}（pp）" for v in PV] + [f"Δp {m98.VLAB[v]}（pp）" for v in ("M1", "M2")],
                      [[REP_SHORT[m], ct(St[f"lean|{j}|gold"], d=1), pc(St[f"jit|{j}"], 1), f"{P.loc[P['j'] == j, 'dis'].iloc[0]:.1%}"]
                       + [ct(St[f"dflip|{j}|{v}"], d=1) for v in PV] + [ct(St[f"dpj|{j}|{v}"], d=1) for v in ("M1", "M2")] for m, j in zip(REP, ri)]))
    S_.append(ul([
        "四个代表的排序与 9-judge 平均一致：负向化 Δflip 都与 0 不可分辨，复合化、主观化、去自包含都显著为正、量级约 5–7 pp；没有哪一家对写法免疫。",
        "同义改写 M0：四家里只有 DS-V4-Flash 单独显著，其余三家 CI 含 0；9 个合起来才显著（第 4 节）——效应小，单个 judge 的 282 对多数检出不了。",
        f"opus-5 重跑抖动最低（{St[f'jit|{ri[1]}']['est']:.1%}），所以它的改判几乎全是“写法造成的”；其余三家抖动约 3%。",
        "限定：选型用了人类一致率（F1.1.1），本报告其余部分不用人类标注。"]))
    S_.append("<h2>7 对论文的含义</h2>" + ul([
        f"judge 与人的不稳定结构对照：人更手抖（同人/异人约{m98.cheng(Hs['bt_share']['est']) if Hs else '—'}），judge 抖得少、但约一半分歧来自不同模型对同一道题的稳定不同看法；两边的松紧都只占约 1%–2%。",
        "改写的效应在 judge 侧可以完全不借助人类标注测出来（Δflip，与 Weng et al. 同口径），且 M0 提供了“意思不变”的基线：M4 ≈ 抖动 &lt; M0 &lt; M1 ≈ M2 ≈ M3。",
        "主观化、去自包含不是语义等价改写，对人和 judge 都会改判（F2.1 3.1/3.2 与本报告第 4 节一致），论文里不应把它们与 M0、M4 归为一类。",
        "待定：是否进论文、验证标准，由用户看完后定。"]))
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    f98 = m98.OUT_D / f"98_three_layer_{m96.tag_of(list(libio.latest_batch_files(m98.LABEL_D)))}.json"
    S_.append(invariance_section(sh, json.loads(f98.read_text("utf-8"))["stats"] if f98.exists() else None))
    S_.append(review_r56_section())
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/102_judge_instability.py --stage compute</code>", "装载 + 联合任务簇 bootstrap", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/102_judge_instability.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/102b_judge_instability_plain.py</code>", "人话版", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>experiments/analysis/126_review_invariance_jitter.py</code>", "第 9 节评审复算 R5/R6（formulas.flip_increment_vs_m0、matched_instability_ratio；任务簇 bootstrap）", f"<code>{F126_JSON.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/93_invariance.py</code>", "第 8 节不变性（formulas.invariance_violation；任务簇 bootstrap）", f"<code>{F93_JSON.relative_to(ROOT)}</code>"],
        ["<code>lib/formulas.py</code>", "gtheory_pxr、rater_reliability、beta_binomial_fit、majority_truth_agreement、delta_flip；<code>lib/stats.py</code> discordance、cross_discordance", "单测 <code>tests/</code>"],
        ["输入", "judge 判定", "<code>results/judge/&lt;model&gt;/results.jsonl</code>；<code>results/judge/{noisefloor_t0,stability_t0,m0_t0}/&lt;model&gt;/results.jsonl</code>"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F2.2 judge 不稳定性</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")


def main() -> None:
    global B
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out-json", default=str(OUT))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    B = a.b
    if a.stage == "compute":
        stage_compute(Path(a.out_json))
    else:
        stage_report(Path(a.out_json), Path(a.out))


if __name__ == "__main__":
    main()
