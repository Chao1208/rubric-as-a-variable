#!/usr/bin/env python3
"""F3.4 四层分解的可识别性：已知真值仿真（命题 1–3）+ 实测数据上的识别诊断（对应 F1.1.2 / 94）。

撰写者：develop agent（线 D）　时间：2026-10-12 13:40
修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:40（RM-08 覆盖率并列一节，只读 127 json）
修订：develop agent（F3.4 评审修正）　时间：2026-10-14 21:10（工单 openspec/changes/contribution-upgrade/review-fix-f34.md）：
      零模型落盘抽样值（ρ₁ 等的百分位与双侧 p，I1）；xpool 加 ΔCov/ΔVar 拆分（B1）；S4 改名为“参照人群自身偏离与 η 相关”
      并报估计对象尺度上的有效强度（B1(e)；标注员对 judge 全盲，S4 只是统计情景）；命题 2 反例闭式覆盖 w < 0、主反例取 w = −1（m1）；
      保真仿真加“1 人单元本来不动”对照（I2）；实测保真数字一律引 94 的 json（m3），本脚本的 real94 只留档。

内容
    sim_grid   命题 1：各层估计量（全部调用 formulas，经 lib.identifiability.estimate）在题数 / 重跑数 R / 人类票数 m
               变化下的偏差、RMSE 与任务簇 percentile bootstrap 95% CI 覆盖率；另给 F1.1.2"ev1 重抽中固定"口径的覆盖率。
    sim_scen   命题 1 / 2 的稳健性：重复子集非随机、组内共同读偏、标注员宽严异质、第一组人向 judge 靠拢、
               第二组人走神、共享载荷不等（逐 judge 共享占比）。
    sim_cex    命题 2 反例：固定 judge 一侧、只换人类参照，judge-only 统计量逐位不变而 σ²_η 连续变化。
    sim_fid    命题 3：β 的可识别率、Frisch 区间与 Fieller 集的覆盖、δ̂_H 噪声合并口径的偏差。
    real_94    94 在 M1/M2 上：合并 / 不合并两种噪声口径的分母、一致性检验、Frisch 区间、Fieller 集、合并前提检验。
    real_100   F1.1.2 数据上：judge-only 可识别的上界 K、ξ 的 judge-only 估计、逐 judge 单因子共享偏、
               第二组人复核的代数恒等式 rho1 = η̂₁ − η̂ₓ 与分层抽样偏差。
统计口径：仿真 CI = 任务簇 percentile bootstrap（同 100：B 次 rng.integers(0, T, T)，重抽拷贝当作不同的题）；
         实测 CI = 任务簇 percentile bootstrap（94 部分 B = 2000，簇序 first_seen 同 94；100 部分 B = 2000）。
产出：results/analysis/104_identifiability.json（compute）；技术版报告（report）；人话版由 104b 生成。
用法（工作区根目录）
    .venv/bin/python experiments/analysis/104_identifiability_sim.py --stage compute [--quick]
    .venv/bin/python experiments/analysis/104_identifiability_sim.py --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, identifiability as I, io as libio, stats as S  # noqa: E402

OUT_D = REPO / "results/analysis"
OUT_JSON = OUT_D / "104_identifiability.json"
SHARD_D = OUT_D / "104_shards"
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.4-四层分解可识别性-技术版.html"
PLAIN = "2026-10-12-F3.4-四层分解可识别性-人话版.html"
F112 = "2026-10-10-F1.1.2-四层模型-技术版.html"
AUTHOR = "develop agent（线 D）"
REVTAG = "develop agent（F3.4 评审修正）"
F94J = libio.latest_fidelity_json(REPO / "results/analysis")   # 94 覆盖波次最多的一份（2026-10-16 起不写死 _w12）
F118J = REPO / "results/analysis/118_m0_human.json"
F23 = "2026-10-14-F2.3-同义改写的人类对照-技术版.html"
SEED = 20261012
NREP, BSIM, BREAL = 200, 200, 2000
#: 覆盖率与偏差报告的估计量（键见 identifiability.KEYS）
CKEYS = ["Jev1", "Jmu2", "Jeps", "etaJ", "Jxi", "Jshare", "tot", "s2epsR", "etaR", "xiR"]
FIXK = [k + "_fix" for k in I.FIX_KEYS]
BASE = I.FourLayerSim()
GRID = {**{f"n{t}": dict(n_tasks=t) for t in (60, 120, 240, 480)},
        **{f"R{r}": dict(R=r) for r in (2, 3, 10)}, **{f"m{m}": dict(m=m) for m in (2, 3, 9)}}
S4 = "S4 参照人群自身偏离与 η 相关"
SCEN = {"S1 重复子集非随机": dict(rep_select=3.0), "S2 组内共同读偏": dict(pool1_icc_sd=0.5, m2=4),
        "S3 标注员宽严异质": dict(leniency_sd=0.6, m2=4), S4: dict(pool1_follow=0.3, m2=4),
        "S5 第二组人走神": dict(pool2_lapse=0.15, m2=4), "S0 基线（含第二组人）": dict(m2=4)}
#: 改名前的分片文件名（参数与种子不变，复用旧分片；2026-10-14 改名，旧名带有“靠拢”这一不成立的机制读法）
SHARD_ALIAS = {S4: "S4 第一组人向 judge 靠拢"}


# ================================================================ 仿真：命题 1 网格与稳健性
def _worker(args) -> dict:
    """一个配置：nrep 份数据 × (点估计 + B 次任务簇重抽)。返回逐份的点估计与 CI 端点。"""
    name, kw, nrep, b, seed = args
    shard = SHARD_D / f"{SHARD_ALIAS.get(name, name).replace(' ', '_')}_{nrep}_{b}.json"
    if shard.exists():                                   # 断点续跑：同配置已算过就跳过
        return json.loads(shard.read_text("utf-8")) | {"name": name}
    sim = replace(BASE, **kw)
    rows = []
    for r in range(nrep):
        d = I.simulate(sim, np.random.default_rng([seed, r]))
        e = I.estimate(d)
        bs = I.cluster_bootstrap(d, b, np.random.default_rng([seed, r, 1]))
        rr = _rep_full(d)
        ef = I.fixed_ev1_variant(e, I._nv1(d, rr))
        row = {"est": {k: e[k] for k in e} | {k + "_fix": v for k, v in ef.items()},
               "ci": {k: list(S.percentile_ci(v)) for k, v in bs.items()}}
        rows.append(row)
    out = {"name": name, "kw": kw, "nrep": nrep, "b": b, "rows": rows}
    libio.atomic_write_json(shard, out, default=float)
    return out


def _rep_full(d: dict) -> np.ndarray:
    rr = I._rep_positions(d)
    return rr[rr >= 0]


def summarize(res: dict, T: dict) -> dict:
    """逐键：真值、偏差（MC 均值 − 真值）及其 MC 标准误、RMSE、覆盖率及其二项 MC 标准误、平均 CI 宽度。"""
    out = {}
    keys = [k for k in res["rows"][0]["ci"]]
    for k in keys:
        tk = k[:-4] if k.endswith("_fix") else k
        if tk not in T:
            continue
        t = T[tk]
        est = np.array([r["est"][k] for r in res["rows"]], float)
        ci = np.array([r["ci"][k] for r in res["rows"]], float)
        ok = np.isfinite(est)
        cov = (ci[:, 0] <= t) & (t <= ci[:, 1])
        n = int(ok.sum())
        out[k] = {"truth": t, "bias": float(np.nanmean(est) - t), "bias_se": float(np.nanstd(est) / math.sqrt(max(n, 1))),
                  "rmse": float(np.sqrt(np.nanmean((est - t) ** 2))), "sd": float(np.nanstd(est)),
                  "cover": float(cov[ok].mean()), "cover_se": float(math.sqrt(max(cov[ok].mean() * (1 - cov[ok].mean()), 1e-4) / n)),
                  "width": float(np.nanmean(ci[:, 1] - ci[:, 0])), "n": n}
    return out


def truth_of(kw: dict, n_tasks: int) -> dict:
    T = I.true_moments(replace(BASE, **kw), np.random.default_rng(SEED + 999), n_tasks=n_tasks)
    return {k: v for k, v in T.items() if not k.startswith("_C") and k != "_tot_j"}


def run_sim_grid(pool, nrep: int, b: int, nt_truth: int) -> dict:
    t0 = time.time()
    T = truth_of({}, nt_truth)                          # 真值与题数、R、m 无关（它们只影响数据）
    jobs = [(nm, kw, nrep, b, SEED + i) for i, (nm, kw) in enumerate(GRID.items())]
    jobs += [(nm, kw, nrep, b, SEED + 100 + i) for i, (nm, kw) in enumerate(SCEN.items())]
    res = {r["name"]: r for r in pool.map(_worker, jobs)}
    grid = {nm: summarize(res[nm], T) for nm in GRID}
    scen = {}
    for nm, kw in SCEN.items():
        Ts = T if not kw.get("leniency_sd") and not kw.get("pool1_icc_sd") else truth_of(kw, nt_truth)
        scen[nm] = summarize(res[nm], Ts)
    print(f"[sim_grid] {len(jobs)} 个配置 × {nrep} 份 × B = {b}（{time.time() - t0:.0f}s）", flush=True)
    return {"truth": T, "grid": grid, "scen": scen, "grid_kw": GRID, "scen_kw": SCEN}


def run_loadings(nrep: int, nt_truth: int) -> dict:
    """S6 共享载荷不等（λ_j ∈ [0.5, 1.5]）：逐 judge 共享占比 shtot_j 的三种算法 vs 真值。
    panel：F1.1.2 第 8 节口径（面板 σ²_η / tot_j）；own：单因子三元组 λ_j²σ² / tot_j（`one_factor_shared`）。"""
    sim = replace(BASE, lam_spread=0.5)
    Tm = I.true_moments(sim, np.random.default_rng(SEED + 7), n_tasks=nt_truth)
    own_t = I.one_factor_shared(Tm["_C"])
    tot_t = Tm["_tot_j"]
    J = sim.n_judges
    rec = {"panel": [], "own": []}
    for r in range(nrep):
        d = I.simulate(sim, np.random.default_rng([SEED, 77, r]))
        D = d["y"] - d["qhat"][:, None]
        n = D.shape[0]
        it, jd, hn = np.repeat(np.arange(n), J), np.tile(np.arange(J), n), np.repeat(d["hn"], J)
        eta = F.shared_item_var(D.ravel(), it, jd, hn)["sigma2_eta"]
        own = I.one_factor_shared(F.pairwise_judge_cov(D.ravel(), it, jd, hn, J))
        tot = np.array([I.total_error_unbiased(D[:, j], d["hn"]) for j in range(J)])
        rec["panel"].append((eta / tot).tolist())
        rec["own"].append((own / tot).tolist())
    P, O = np.array(rec["panel"]), np.array(rec["own"])
    return {"lam": np.linspace(0.5, 1.5, J).tolist(), "true": (own_t / tot_t).tolist(), "true_panel": float(Tm["etaJ"]),
            "panel_mean": P.mean(0).tolist(), "panel_sd": P.std(0).tolist(),
            "own_mean": O.mean(0).tolist(), "own_sd": O.std(0).tolist(), "tot_true": tot_t.tolist(), "nrep": nrep}


# ================================================================ 仿真：命题 2 反例
def run_counterexample(nrep: int, nt_truth: int) -> dict:
    """固定 judge 一侧（同一种子下 y、phat 逐位相同），只换人类参照 q（shift = w ∈ [−1, 1]）。"""
    ws = np.round(np.linspace(-1, 1, 21), 2)
    base = replace(BASE, n_tasks=240)
    out = {"w": ws.tolist(), "true_eta": [], "true_xi": [], "true_tot": [], "est_eta": [], "est_eta_sd": [],
           "est_tot": [], "K": [], "xi_jo": [], "ev1": [], "closed": []}
    L0 = I._latent(base, nt_truth, np.random.default_rng(SEED + 5))
    for w in ws:
        sim = replace(base, shift=float(w))
        T = I.true_moments(sim, np.random.default_rng(SEED + 5), n_tasks=nt_truth)
        out["true_eta"].append(T["etaJ"]); out["true_xi"].append(T["Jxi"]); out["true_tot"].append(T["tot"])
        out["closed"].append(float(I.eta_on_reference_path(L0["p"], L0["q"], w)))
        E = [I.estimate(I.simulate(sim, np.random.default_rng([SEED, 55, r]))) for r in range(nrep)]
        D0 = I.simulate(sim, np.random.default_rng([SEED, 55, 0]))
        out["est_eta"].append(float(np.mean([e["etaJ"] for e in E]))); out["est_eta_sd"].append(float(np.std([e["etaJ"] for e in E])))
        out["est_tot"].append(float(np.mean([e["tot"] for e in E])))
        out["K"].append(I.judge_pair_cov_mean(D0["y"])); out["xi_jo"].append(E[0]["xi_jo"]); out["ev1"].append(E[0]["Jev1"])
    out["judge_side_identical"] = bool(np.ptp(out["K"]) == 0 and np.ptp(out["xi_jo"]) == 0 and np.ptp(out["ev1"]) == 0)
    s_ = L0["q"] + L0["eta"]                             # 识别集下端 σ²_η = 0 要求 q′ = s ∈ [0, 1]（评审 m1）
    out["s_outside_01"] = float(np.mean((s_ < 0) | (s_ > 1)))
    out["w_star"] = next((float(w) for w, e in zip(ws, out["true_eta"]) if w > 0 and e < 0), None)
    out["K_true"] = float(np.mean((np.cov(L0["p"].T) - np.diag(np.diag(np.cov(L0["p"].T)))).sum()
                                  / (base.n_judges * (base.n_judges - 1))))
    return out


# ================================================================ 仿真：命题 3
TAUS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04]
DESIGNS = {"实测 M1 人数分布": I.NU_M1, "每单元 4 人": (0, 0, 0, 208, 0)}
PERSIST = (0.6, 0.18)      # 持续性参数 a：n_u = 1 单元 0.6、n_u ≥ 2 单元 0.18（使 σ²_d 贴近 94 M1 实测 0.105 / 0.20；只是一种生成机制）
TAU_SCALE = (0.0, 1.0)     # 对照机制（评审 I2）：1 人单元 τ² = 0（本来不动）、不改 σ²_d
DP = "实测 M1 人数分布·σ²_d 随 n_u 变"
DT = "实测 M1 人数分布·1 人单元不动"


def _fid_worker(args) -> dict:
    tau2, dname, nu, persist, nrep, b, seed = args[:7]
    tsc = args[7] if len(args) > 7 else (1.0, 1.0)
    keys = ["denom", "cov", "beta", "lo", "hi", "cons"]
    rec = []
    for r in range(nrep):
        rng = np.random.default_rng([seed, r])
        u = I.simulate_fidelity(tau2, 0.5, rng, nu=nu, persist=persist, tau_scale=tsc)
        U = u["dh"].size
        one = {}
        for mode in ("pooled", "unpooled"):
            e = I.fidelity_estimate(u, mode=mode)
            keep = u["n"] >= 2 if mode == "unpooled" else np.ones(U, bool)
            dr = {k: np.full(b, np.nan) for k in keys}
            for t in range(b):
                f = I.fidelity_estimate(u, rng.integers(0, U, U), mode)
                for k in keys:
                    dr[k][t] = np.nan if f[k] is None else f[k]
            lo = {k: S.percentile_ci(v) for k, v in dr.items()}
            okb = np.isfinite(dr["cov"]) & np.isfinite(dr["denom"])
            fs = I.fieller_set(e["cov"], e["denom"], float(np.var(dr["cov"][okb])), float(np.var(dr["denom"][okb])),
                               float(np.cov(dr["cov"][okb], dr["denom"][okb])[0, 1]))
            inF = (fs["type"] == "whole") or (fs["type"] == "bounded" and fs["lo"] <= .5 <= fs["hi"]) or \
                  (fs["type"] == "union" and not (fs["lo"] < .5 < fs["hi"]))
            one[mode] = {"denom": e["denom"], "tau2": float(np.var(u["dh_true"][keep], ddof=1)), "beta": e["beta"],
                         "ident": bool(lo["denom"][0] > 0), "sign": bool(lo["cov"][0] > 0),
                         "frisch_pt": bool(e["lo"] is not None and e["lo"] <= .5 <= e["hi"]),
                         "frisch_ci": bool(np.isfinite(lo["lo"][0]) and lo["lo"][0] <= .5 <= lo["hi"][1]),
                         "fieller": fs["type"], "fieller_cover": bool(inF), "cons": e["cons"], "cons_lo": lo["cons"][0],
                         "cons_hi": lo["cons"][1]}
        rec.append(one)
    return {"tau2": tau2, "design": dname, "persist": list(persist), "rec": rec}


def run_fidelity(pool, nrep: int, b: int) -> dict:
    t0 = time.time()
    jobs = [(t, dn, nu, (0.0, 0.0), nrep, b, SEED + 300 + i) for i, (t, (dn, nu)) in
            enumerate((t, d) for t in TAUS for d in DESIGNS.items())]
    jobs += [(t, DP, I.NU_M1, PERSIST, nrep, b, SEED + 400 + i) for i, t in enumerate(TAUS)]
    jobs += [(t, DT, I.NU_M1, (0.0, 0.0), nrep, b, SEED + 500 + i, TAU_SCALE) for i, t in enumerate(TAUS)]
    out = []
    for r in pool.map(_fid_worker, jobs):
        s = {"tau2": r["tau2"], "design": r["design"], "persist": r["persist"]}
        for mode in ("pooled", "unpooled"):
            R_ = [x[mode] for x in r["rec"]]
            b_ = [x["beta"] for x in R_ if x["ident"] and x["beta"] is not None]
            s[mode] = {"ident_rate": float(np.mean([x["ident"] for x in R_])), "sign_rate": float(np.mean([x["sign"] for x in R_])),
                       "beta_med_ident": float(np.median(b_)) if b_ else None, "n_ident": len(b_),
                       "beta_med_pos": float(np.median([x["beta"] for x in R_ if x["beta"] is not None]))
                       if any(x["beta"] is not None for x in R_) else None,
                       "denom_bias": float(np.mean([x["denom"] - x["tau2"] for x in R_])),
                       "denom_bias_se": float(np.std([x["denom"] - x["tau2"] for x in R_]) / math.sqrt(len(R_))),
                       "frisch_pt": float(np.mean([x["frisch_pt"] for x in R_])), "frisch_ci": float(np.mean([x["frisch_ci"] for x in R_])),
                       "fieller_cover": float(np.mean([x["fieller_cover"] for x in R_])),
                       "fieller_bounded": float(np.mean([x["fieller"] == "bounded" for x in R_])),
                       "cons_reject": float(np.mean([x["cons_hi"] < 0 for x in R_]))}
        out.append(s)
    print(f"[sim_fid] {len(jobs)} 个配置（{time.time() - t0:.0f}s）", flush=True)
    return {"taus": TAUS, "beta": 0.5, "persist": list(PERSIST), "tau_scale": list(TAU_SCALE), "rows": out, "nrep": nrep, "b": b}
# ================================================================ 实测：94（命题 3）
def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def run_real_94(b: int) -> dict:
    """94 的同一份单元数据（复用 94 的装载函数，只读）上：两种噪声口径 × {分母、β、Frisch、一致性、Fieller}，
    以及合并前提检验 gap = s²_pool(n_u ≥ 2) − σ̂²_d(1)，σ̂²_d(1) = Var(δ̂_H | n_u = 1) − τ̂²(n_u ≥ 2)。"""
    from lib import grid
    m94 = _load("m94", "experiments/analysis/94_fidelity.py")
    models = grid.panel("v1.2")
    recs = m94.load_human(m94.HUMAN_GLOB, set())
    H = m94.human_units(recs)
    J, _ = m94.judge_units(models)
    out = {}
    # I2：同人 Mk 与本人 gold 相同的比例 vs 该人重测一致率（不输出任何标注员标识）
    from collections import defaultdict
    by = defaultdict(lambda: defaultdict(dict))
    for r_ in recs:
        by[m94.unit_of(r_["item_id"])][r_["assignee"]][r_["condition"]] = 1.0 if r_["label"] == "MET" else 0.0
    agree = defaultdict(list)
    for people in by.values():
        for a_, c_ in people.items():
            if "S_a" in c_ and "S_b" in c_:
                agree[a_].append(float(c_["S_a"] == c_["S_b"]))
    pa = {a_: float(np.mean(v)) for a_, v in agree.items()}
    cvr = {}
    for mk in m94.MUT:
        nu_, same_, ret_ = [], [], []
        for u_, people in by.items():
            if mk not in J.get(u_, {}):
                continue
            ps = [(a_, c_) for a_, c_ in people.items() if mk in c_ and any(g in c_ for g in m94.GOLD_CONDS)]
            for a_, c_ in ps:
                # same = 与本人各次 gold 一致的比例（只有一次 gold 时即 0/1，与两波时相同）。第 3 波起同一人可能
                # 同时有 S_a、S_b 与 Mk；旧写法“= 本人 gold 均值”在两次 gold 不一致时恒为 0，会把 p_same 压低（2026-10-16 改）
                nu_.append(len(ps)); same_.append(float(np.mean([c_[mk] == c_[g] for g in m94.GOLD_CONDS if g in c_])))
                ret_.append(pa.get(a_, np.nan))
        cvr[mk] = I.copy_vs_retest(nu_, same_, ret_)
    for mk in m94.MUT:
        us = [u for u in sorted(H) if mk in H[u] and mk in J.get(u, {})]
        U = {"dh": np.array([H[u][mk]["delta"] for u in us]), "n": np.array([H[u][mk]["n"] for u in us], float),
             "ss": np.array([H[u][mk]["ss"] for u in us]), "df": np.array([H[u][mk]["df"] for u in us], float),
             "dj": np.array([J[u][mk]["delta"] for u in us]), "nj": np.array([J[u][mk]["noise"] for u in us])}
        cl = S.build_clusters([H[u]["task"] for u in us], order="first_seen")

        def stats(idx):
            r = []
            for mode in ("pooled", "unpooled"):
                e = I.fidelity_estimate(U, idx, mode)
                r += [e["denom"], e["cov"], np.nan if e["beta"] is None else e["beta"], np.nan if e["lo"] is None else e["lo"],
                      np.nan if e["hi"] is None else e["hi"], e["cons"]]
            g = I.pooled_assumption_gap(U["dh"][idx], U["n"][idx], U["ss"][idx], U["df"][idx])
            r += [g["s2pool_n2"], g["s2d_n1"], g["gap"], g["mean_gap"]]
            return np.array(r, float)
        names = [f"{k}|{mode}" for mode in ("pooled", "unpooled") for k in ("denom", "cov", "beta", "lo", "hi", "cons")] + \
                ["s2pool_n2", "s2d_n1", "pool_gap", "mean_gap"]
        pt = stats(np.arange(len(us)))
        rng = np.random.default_rng(SEED + 94)
        dr = np.array([stats(np.concatenate([cl[j] for j in rng.integers(0, len(cl), len(cl))])) for _ in range(b)])
        res = {nm: {"est": float(pt[i]), "ci": list(S.percentile_ci(dr[:, i])), "n_valid": int(np.isfinite(dr[:, i]).sum())}
               for i, nm in enumerate(names)}
        for mode in ("pooled", "unpooled"):
            i_d, i_c = names.index(f"denom|{mode}"), names.index(f"cov|{mode}")
            ok = np.isfinite(dr[:, i_d]) & np.isfinite(dr[:, i_c])
            res[f"fieller|{mode}"] = I.fieller_set(pt[i_c], pt[i_d], float(np.var(dr[ok, i_c])), float(np.var(dr[ok, i_d])),
                                                   float(np.cov(dr[ok, i_c], dr[ok, i_d])[0, 1]))
            res[f"ident|{mode}"] = bool(F.beta_identifiable(res[f"denom|{mode}"]["ci"][0]))
        nu = {int(k): int((U["n"] == k).sum()) for k in np.unique(U["n"])}
        out[mk] = {"stats": res, "n_unit": len(us), "n_unit_ge2": int((U["n"] >= 2).sum()), "nu": nu, "copy_vs_retest": cvr[mk],
                   "n_task": len(cl), "mean_dh_by_n": {int(k): float(U["dh"][U["n"] == k].mean()) for k in np.unique(U["n"])}}
    print("[real_94] 完成", flush=True)
    return out


# ================================================================ 实测：F1.1.2（命题 1、2）
def run_real_100(b: int) -> dict:
    """F1.1.2 的同一份数据（复用 98/100 的装载函数，只读）上的识别诊断，联合任务簇 bootstrap。"""
    from lib import grid
    m100 = _load("m100", "experiments/analysis/100_four_layer.py")
    m98 = m100.m98
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    models = grid.panel(m98.PANEL)
    H, hinfo = m98.load_human(m96)
    Jl, _ = m98.load_single(H, models)
    print(f"[real_100] 人类数据 tag = {hinfo['tag']}，{hinfo['n']} 项", flush=True)
    g2, _ = m100.load_second_pool(H)
    X = m100.cross_table(H, Jl, g2)
    E = m100.ensemble_table(Jl, models)                     # 9 judge 都有判定、m ≥ 2 的项
    nJ = len(models)
    HV = m98.HV
    Y = E[[f"y{k}" for k in range(nJ)]].to_numpy(float)
    qE, mE, vE = E["q"].to_numpy(float), E["m"].to_numpy(float), E["version"].to_numpy()
    hE = qE * (1 - qE) / (mE - 1)
    REP = m100.REP
    ri = [models.index(md) for md in REP]
    # 第二组人重合项（9 judge 齐全）
    Ei = E.set_index("item_id")
    Xs = X[X["item_id"].isin(Ei.index)].reset_index(drop=True)
    YX = Ei.loc[Xs["item_id"], [f"y{k}" for k in range(nJ)]].to_numpy(float)
    q1, m1, q2, m2, vX = (Xs[c].to_numpy() for c in ("q", "m", "q2", "m2", "version"))
    q1, m1, q2, m2 = (np.asarray(a, float) for a in (q1, m1, q2, m2))
    # 主网格长表（μ² 簇稳健对照）
    Jm = Jl[Jl["m"] >= 2].reset_index(drop=True)
    dJ = (Jm["y"] - Jm["q"]).to_numpy(float)
    gJ = (Jm["model"].map({mm: k for k, mm in enumerate(models)}).to_numpy() * len(HV)
          + Jm["version"].map({v: k for k, v in enumerate(HV)}).to_numpy())
    tJ = Jm["task"].map({t: k for k, t in enumerate(sorted(Jm["task"].unique()))}).to_numpy()
    sel_ab = {}
    for v in ("gold", "M1", "M2"):
        hv = H[(H["version"] == v) & (H["m"] == 5)]
        sel_ab[v] = F.beta_binomial_fit(hv["k"].astype(int), hv["m"].astype(int))

    def center_v(D, v):
        D = D.copy()
        for vv in np.unique(v):
            D[v == vv] -= D[v == vv].mean(0)
        return D

    def fn_E(idx):
        r = []
        for vv in ("gold", "M1", "M5"):
            s = idx[vE[idx] == vv]
            Ys, qs, hs = Y[s], qE[s], hE[s]
            D = Ys - qs[:, None]
            n = D.shape[0]
            it, jd = np.repeat(np.arange(n), nJ), np.tile(np.arange(nJ), n)
            eta = F.shared_item_var(D.ravel(), it, jd, np.repeat(hs, nJ))["sigma2_eta"]
            K = I.judge_pair_cov_mean(Ys)
            pb = Ys.mean(1)
            cpq = float(np.cov(pb, qs)[0, 1])
            vq = float(np.var(qs, ddof=1) - hs.mean())
            # 单次判定的 ev1 借 F1.1.2 的面板均值（只进 ξ_jo；ξ_jo − Jxi 只差 ddof，见 judge_only_xi）
            r += [eta, K, cpq, vq, K - 2 * cpq + vq]
            if vv == "gold":
                C = F.pairwise_judge_cov(D.ravel(), it, jd, np.repeat(hs, nJ), nJ)
                own = I.one_factor_shared(C)
                tot = np.array([I.total_error_unbiased(D[:, j], hs) for j in ri])
                r += list(own[ri] / tot) + list(eta / tot) + list(tot) + list(own[ri])
        return np.array(r, float)
    nmE = [f"{k}|{v}" for v in ("gold", "M1", "M5") for k in ("eta", "K", "cov_pq", "var_q", "eta_dec")]
    nmE = nmE[:5] + [f"shown|{r}" for r in range(len(REP))] + [f"shpanel|{r}" for r in range(len(REP))] + \
        [f"tot|{r}" for r in range(len(REP))] + [f"own|{r}" for r in range(len(REP))] + nmE[5:]

    def fn_X(idx):
        D1 = center_v(YX[idx] - q1[idx][:, None], vX[idx])
        D2 = center_v(YX[idx] - q2[idx][:, None], vX[idx])
        n = D1.shape[0]
        it, jd = np.repeat(np.arange(n), nJ), np.tile(np.arange(nJ), n)
        h1, h2 = q1[idx] * (1 - q1[idx]) / (m1[idx] - 1), q2[idx] * (1 - q2[idx]) / (m2[idx] - 1)
        e1 = F.shared_item_var(D1.ravel(), it, jd, np.repeat(h1, nJ))["sigma2_eta"]
        e2 = F.shared_item_var(D2.ravel(), it, jd, np.repeat(h2, nJ))["sigma2_eta"]
        ex = I.cross_pool_eta(D1, D2)
        rho = F.cross_pool_check(q1[idx], m1[idx], q2[idx], m2[idx], D1.mean(1))
        kk = np.rint(q1[idx] * m1[idx]).astype(int)
        sb = np.mean([I.selection_noise_bias([k], 5, *sel_ab[v]) for k, v in zip(kk, vX[idx])])
        c12 = float(np.cov(q1[idx], q2[idx])[0, 1])
        return np.array([e1, ex, e2, rho["rho1"], e1 - ex, e2 - e1, rho["excess"], sb,
                         float(np.var(q1[idx], ddof=1) - h1.mean()) - c12, float(np.var(q2[idx], ddof=1) - h2.mean()) - c12,
                         float(np.cov(q1[idx], q2[idx])[0, 1]), float(np.var(q1[idx], ddof=1) - h1.mean()),
                         float(np.var(q2[idx], ddof=1) - h2.mean()), float(q1[idx].mean() - q2[idx].mean())]
                        + [xs[k] for k in ("cov1", "cov2", "dcov12", "dvq21")
                           for xs in [I.xpool_stats(YX[idx], q1[idx], m1[idx], q2[idx], m2[idx], version=vX[idx])]], float)
    nmX = ["eta1", "etax", "eta2", "rho1", "eta1_minus_etax", "eta2_minus_eta1", "excess", "sel_bias", "s2rho1", "s2rho2",
           "cov_q1q2", "var_q1", "var_q2", "mean_gap", "cov1", "cov2", "dcov12", "dvq21"]

    def fn_J(idx):
        occ = m98.occurrence(idx)
        cl = tJ[idx] * 64 + occ
        r = []
        for vv in ("gold", "M1", "M5"):
            a, c_ = [], []
            for j in range(nJ):
                s = (gJ[idx] == j * len(HV) + HV.index(vv))
                g = F.grouped_mu2(dJ[idx][s], np.zeros(int(s.sum()), int), cl[s])
                a.append(F.squared_mean_unbiased(dJ[idx][s])); c_.append(g["mu2_coarse"])
            r += [np.mean(a), np.mean(c_)]
        return np.array(r, float)
    nmJ = [f"{k}|{v}" for v in ("gold", "M1", "M5") for k in ("mu2", "mu2_cl")]

    tabs = {"E": E["task"].tolist(), "X": Xs["task"].tolist(), "J": Jm["task"].tolist()}
    specs = {"E": ("E", fn_E), "X": ("X", fn_X), "J": ("J", fn_J)}
    names = {"E": nmE, "X": nmX, "J": nmJ}
    pts = {"E": fn_E(np.arange(len(E))), "X": fn_X(np.arange(len(Xs))), "J": fn_J(np.arange(len(Jm)))}
    t0 = time.time()
    draws = S.joint_cluster_bootstrap(tabs, specs, b=b, rng=np.random.default_rng(SEED + 100))
    res = {}
    for k in specs:
        for i, nm in enumerate(names[k]):
            res[nm] = {"est": float(pts[k][i]), "ci": list(S.percentile_ci(draws[k][:, i])),
                       "n_valid": int(np.isfinite(draws[k][:, i]).sum())}
    # 逐 judge 份额的配对差（own − panel）、四家总误差排序是否单调
    for r in range(len(REP)):
        dd = draws["E"][:, nmE.index(f"shown|{r}")] - draws["E"][:, nmE.index(f"shpanel|{r}")]
        res[f"shdiff|{r}"] = {"est": res[f"shown|{r}"]["est"] - res[f"shpanel|{r}"]["est"], "ci": list(S.percentile_ci(dd))}
    print(f"[real_100] B = {b}（{time.time() - t0:.0f}s）", flush=True)
    return {"stats": res, "rep": REP, "models": models,
            "n": {"E_items": {v: int((vE == v).sum()) for v in ("gold", "M1", "M5")}, "X_items": len(Xs),
                  "X_by_v": {v: int((vX == v).sum()) for v in ("gold", "M1", "M2")}, "J_rows": len(Jm),
                  "n_task": {k: len(set(v)) for k, v in tabs.items()}, "H": hinfo["n"], "H_tag": hinfo["tag"],
                  "H_groups": hinfo["groups"], "sel_ab": sel_ab,
                  "k1_dist": np.bincount(np.rint(q1 * m1).astype(int), minlength=6).tolist(),
                  "m2_dist": {int(k): int((m2 == k).sum()) for k in np.unique(m2)}}}


XP_NAMES = ["rho1", "eta1", "etax", "eta2", "eta2_minus_eta1", "s2rho1", "s2rho2", "dcov12", "dvq21"]
XN0, XN4 = "基线：第一组人无自身偏离", "S4 参照人群自身偏离与 η 相关 0.3"


def xpool_stats(Y, q1, m1, q2, m2) -> np.ndarray:
    """第二组人复核的诊断量，排成 `XP_NAMES` 顺序的数组（公式在 `identifiability.xpool_stats`，100 也调用它）。"""
    r = I.xpool_stats(Y, q1, m1, q2, m2)
    return np.array([r[k] for k in XP_NAMES], float)


def run_xpool_null(r100: dict, nrep: int) -> dict:
    """复核诊断量在"第一组人没有自己的偏离"（基线）与"第一组人向 judge 靠拢 0.3"（S4）下的分布，
    **复现实测的选题**：按实测重合项的 k₁ 分布（稳定性臂按 gold 共识强度分层）抽 436 项，第二组人数按实测 m₂ 分布。"""
    target = np.array(r100["n"]["k1_dist"], float)
    m2v = np.repeat(list(map(int, r100["n"]["m2_dist"])), list(r100["n"]["m2_dist"].values()))
    nx = int(target.sum())
    out = {}
    for nm, kw in ((XN0, {}), (XN4, dict(pool1_follow=0.3))):
        sim = replace(BASE, n_tasks=1500, **kw)
        rows = []
        for r in range(nrep):
            rng = np.random.default_rng([SEED, 88, r])
            d = I.simulate(sim, rng)
            k = d["k"].astype(int)
            pk = np.bincount(k, minlength=6) / k.size
            w = target[k] / np.where(pk[k] > 0, pk[k], 1)
            idx = rng.choice(k.size, nx, replace=False, p=w / w.sum())
            m2 = rng.permutation(m2v).astype(float)
            q2 = rng.binomial(m2.astype(int), d["q"][idx]) / m2
            rows.append(xpool_stats(d["y"][idx], d["qhat"][idx], d["m"][idx], q2, m2))
        A = np.array(rows)
        out[nm] = {k: {"mean": float(A[:, i].mean()), "lo": float(np.percentile(A[:, i], 2.5)),
                       "hi": float(np.percentile(A[:, i], 97.5)), "draws": A[:, i].tolist()} for i, k in enumerate(XP_NAMES)}
    print(f"[xpool_null] {nrep} 份", flush=True)
    return out


# ================================================================ compute
def stage_compute(quick: bool) -> None:
    t0 = time.time()
    SHARD_D.mkdir(parents=True, exist_ok=True)
    nrep, bsim, breal = (24, 40, 200) if quick else (NREP, BSIM, BREAL)
    nt_truth = 8000 if quick else 60_000
    with ProcessPoolExecutor(max_workers=9) as pool:
        sim = run_sim_grid(pool, nrep, bsim, nt_truth)
        fid = run_fidelity(pool, 100 if quick else 500, 60 if quick else 300)
    load = run_loadings(20 if quick else 200, nt_truth)
    cex = run_counterexample(10 if quick else 100, nt_truth)
    r94 = run_real_94(breal)
    r100 = run_real_100(breal)
    xnull = run_xpool_null(r100, 40 if quick else 400)
    out = {"meta": {"script": "experiments/analysis/104_identifiability_sim.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED, "quick": quick,
                    "nrep": nrep, "b_sim": bsim, "b_real": breal, "truth_tasks": nt_truth, "base": asdict(BASE),
                    "runtime_sec": round(time.time() - t0, 1)},
           "sim": sim, "fid": fid, "load": load, "cex": cex, "real94": r94, "real100": r100, "xnull": xnull}
    path = OUT_D / ("104_identifiability_quick.json" if quick else "104_identifiability.json")
    libio.atomic_write_json(path, out, default=float)
    print(f"[产出] {path}（{out['meta']['runtime_sec']}s）", flush=True)
# ================================================================ report：共用
LAB = {"Jev1": "① 手抖 ev1", "Jmu2": "② 整体偏 μ²", "Jmu2_cl": "② μ²（簇稳健）", "Jeps": "③ 单题偏 σ²_ε（单次）",
       "etaJ": "③a 共享偏 σ²_η", "Jxi": "③b 独有偏 σ²_ξ", "Jshare": "共享份额 σ²_η/σ²_ε", "tot": "总误差 tot",
       "s2epsR": "σ²_ε（重复判定项）", "etaR": "σ²_η（重复判定项）", "xiR": "σ²_ξ（重复判定项）",
       "xi_jo": "σ²_ξ（judge-only）", "rho1": "复核 rho1", "eta_x": "σ²_η（跨组乘积）"}
KPLOT = ["Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare"]
AX = {"题数（task 数；每 task 约 7 题）": [("n60", 60), ("n120", 120), ("n240", 240), ("n480", 480)],
      "judge 重跑次数 R": [("R2", 2), ("R3", 3), ("n240", 5), ("R10", 10)],
      "人类每题票数 m": [("m2", 2), ("m3", 3), ("n240", 5), ("m9", 9)]}
COL = {"Jev1": "#4c78a8", "Jeps": "#9d755d", "etaJ": "#e15759", "Jxi": "#f28e2b", "tot": "#333333", "Jshare": "#b07aa1",
       "eta_x": "#59a14f", "xi_jo": "#76b7b2"}


def _m98():
    return _load("m98r", "experiments/analysis/98_three_layer.py")


def _f112_json() -> dict | None:
    fs = sorted(OUT_D.glob("100_four_layer_*.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(fs[-1].read_text("utf-8")) if fs else None


def rel(x: dict) -> float:
    """相对偏差（%）；真值接近 0 的量（μ²）返回 NaN。"""
    return 100 * x["bias"] / x["truth"] if abs(x["truth"]) > 1e-4 else float("nan")
MT = {"Jev1": r"$\mathrm{ev1}$", "Jeps": r"$\sigma^2_\varepsilon$", "etaJ": r"$\sigma^2_\eta$", "Jxi": r"$\sigma^2_\xi$",
      "tot": r"$\mathrm{tot}$", "Jshare": r"$\sigma^2_\eta/\sigma^2_\varepsilon$", "eta_x": r"$\hat\sigma^2_{\eta,\times}$",
      "xi_jo": r"$\sigma^2_\xi$ (judge-only)", "rho1": r"$\rho_1$"}


def figures(R: dict) -> dict:
    m98 = _m98()
    plt = m98._plt()
    out = {}
    sim, G = R["sim"], R["sim"]["grid"]
    # ---- 1 命题 1：相对偏差与覆盖率随设计变化
    fig, ax = plt.subplots(2, 3, figsize=(15, 6.6), sharey="row")
    for c, (axn, pts) in enumerate(AX.items()):
        xs = [v for _, v in pts]
        for k in KPLOT:
            b = [rel(G[nm][k]) for nm, _ in pts]
            se = [100 * G[nm][k]["bias_se"] / abs(G[nm][k]["truth"]) for nm, _ in pts]
            ax[0, c].errorbar(xs, b, yerr=[2 * s for s in se], fmt="-o", ms=4, lw=1.2, capsize=2, color=COL[k], label=MT[k])
            cv = [100 * G[nm][k]["cover"] for nm, _ in pts]
            ax[1, c].plot(xs, cv, "-o", ms=4, lw=1.2, color=COL[k], label=MT[k])
            if k in I.FIX_KEYS and k != "Jev1":
                ax[1, c].plot(xs, [100 * G[nm][k + "_fix"]["cover"] for nm, _ in pts], "--", marker="x", ms=4, lw=1,
                              color=COL[k], alpha=.8)
        se95 = 100 * 1.96 * math.sqrt(.95 * .05 / R["meta"]["nrep"])
        ax[1, c].axhspan(95 - se95, 95 + se95, color="#ddd", zorder=0)
        ax[1, c].axhline(95, color="#999", lw=.8)
        ax[0, c].axhline(0, color="#999", lw=.8)
        for a in ax[:, c]:
            a.set_xscale("log"); a.set_xticks(xs, [str(x) for x in xs]); a.minorticks_off()
        ax[1, c].set_xlabel(axn)
    ax[0, 0].set_ylabel("相对偏差（%，± 2 MC 标准误）")
    ax[1, 0].set_ylabel("95% CI 覆盖率（%）")
    ax[1, 0].set_ylim(40, 101)
    ax[0, 0].legend(fontsize=8, frameon=False, ncol=3)
    ax[1, 2].plot([], [], "k--x", label="ev1 重抽中固定（F1.1.2 口径）")
    ax[1, 2].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("其余参数取基线（240 task、R = 5、m = 5、9 judge）；灰带 = 名义 95% 的 MC 容许范围", fontsize=9, x=.01, ha="left")
    fig.tight_layout()
    out["grid"] = m98.fig_png(plt, fig)
    # ---- 2 稳健性情景：偏差（×100）点图
    sc = sim["scen"]
    names = list(sc)
    keys = ["Jev1", "Jeps", "etaJ", "eta_x", "tot", "rho1"]
    fig, ax = plt.subplots(1, len(keys), figsize=(15, 3.4), sharey=True)
    for c, k in enumerate(keys):
        y = np.arange(len(names))[::-1]
        for i, nm in enumerate(names):
            x = sc[nm].get(k)
            if x is None:
                continue
            ax[c].errorbar(100 * x["bias"], y[i], xerr=200 * x["bias_se"], fmt="o", color=COL.get(k, "#555"), ms=5, capsize=2)
            ax[c].text(100 * x["bias"], y[i] + .25, f"覆盖 {x['cover']:.0%}", fontsize=7, ha="center", color="#555")
        ax[c].axvline(0, color="#999", lw=.8)
        ax[c].set_title(MT.get(k, k), fontsize=10)
        ax[c].set_xlabel("偏差 ×100")
    ax[0].set_yticks(np.arange(len(names))[::-1], names, fontsize=8.5)
    fig.tight_layout()
    out["scen"] = m98.fig_png(plt, fig)
    # ---- 3 载荷不等：逐 judge 共享占比
    L = R["load"]
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    lam = np.array(L["lam"])
    ax.plot(lam, 100 * np.array(L["true"]), "k-", lw=2, label="真值 $\\lambda_j^2\\sigma^2/\\mathrm{tot}_j$")
    ax.errorbar(lam - .01, 100 * np.array(L["panel_mean"]), yerr=100 * np.array(L["panel_sd"]), fmt="s", color="#e15759",
                ms=5, capsize=2, label="F1.1.2 口径：面板 $\\sigma^2_\\eta/\\mathrm{tot}_j$")
    ax.errorbar(lam + .01, 100 * np.array(L["own_mean"]), yerr=100 * np.array(L["own_sd"]), fmt="o", color="#4c78a8",
                ms=5, capsize=2, label="单因子三元组 $\\hat\\lambda_j^2\\sigma^2/\\widehat{\\mathrm{tot}}_j$")
    ax.set_xlabel("judge 的共享偏载荷 $\\lambda_j$")
    ax.set_ylabel("共享偏占该 judge 总误差（%）")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out["load"] = m98.fig_png(plt, fig)
    # ---- 4 命题 2 反例
    C = R["cex"]
    w = np.array(C["w"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.0))
    for k, lab, col in (("K", "judge 两两协方差均值 $K$", "#4c78a8"), ("xi_jo", "$\\hat\\sigma^2_\\xi$（judge-only）", "#f28e2b"),
                        ("ev1", "$\\widehat{\\mathrm{ev1}}$", "#76b7b2")):
        ax[0].plot(w, 100 * np.array(C[k]), "-o", ms=3.5, color=col, label=lab)
    ax[0].set_xlabel("参照族参数 $w$（只改人类倾向 $q$，judge 倾向不动）")
    ax[0].set_ylabel("×100（同一份 judge 数据）")
    ax[0].set_title("(a) judge-only 统计量：逐位相同" if C["judge_side_identical"] else "(a) judge-only 统计量", loc="left")
    ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(w, 100 * np.array(C["true_eta"]), "k-", lw=2, label="真 $\\sigma^2_\\eta$")
    ax[1].errorbar(w, 100 * np.array(C["est_eta"]), yerr=100 * np.array(C["est_eta_sd"]), fmt="o", color="#e15759", ms=4,
                   capsize=2, label="有人类参照时的 $\\hat\\sigma^2_\\eta$（均值 ± 1 sd）")
    cl = [(x, 100 * c) for x, c in zip(w, C["closed"]) if c is not None]
    ax[1].plot([a for a, _ in cl], [b for _, b in cl], ":", color="#555", lw=1.5, label="闭式（eta_on_reference_path）")
    if C.get("w_star") is not None:
        ax[1].axvspan(C["w_star"] - .05, 1.05, color="#ddd", zorder=0, label="$\\sigma^2_\\eta<0$：已不是四层模型（补充演示）")
    ax[1].plot([-1, 0], [100 * C["true_eta"][0], 100 * C["true_eta"][C["w"].index(0.0)]], "kD", ms=7, label="模型内主反例：$w=-1$ 对 $w=0$")
    ax[1].plot(w, 100 * np.array(C["true_xi"]), "--", color="#f28e2b", label="真 $\\sigma^2_\\xi$（不随 $w$ 变）")
    ax[1].axhline(0, color="#999", lw=.8)
    ax[1].set_xlabel("$w$：$< 0$ 参照变平（$q$ 的变化记进 $\\eta$），$> 0$ 参照向 judge 均值靠拢")
    ax[1].set_ylabel("×100")
    ax[1].set_title("(b) 同一份 judge 数据下 $\\sigma^2_\\eta$ 随人类参照而变", loc="left")
    ax[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out["cex"] = m98.fig_png(plt, fig)
    # ---- 5 命题 3 仿真
    Fd = R["fid"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    styles = {"实测 M1 人数分布": ("#4c78a8", "-"), "每单元 4 人": ("#59a14f", "-"), DP: ("#e15759", "-"), DT: ("#b07aa1", "-")}
    for dn, (col, ls) in styles.items():
        rows = [r for r in Fd["rows"] if r["design"] == dn]
        if not rows:
            continue
        t = [r["tau2"] for r in rows]
        for mode, mk, ls_ in (("pooled", "o", "-"), ("unpooled", "s", "--")):
            ax[0].plot(t, [100 * r[mode]["ident_rate"] for r in rows], ls_, marker=mk, color=col, ms=4,
                       label=f"{dn}·{'合并' if mode == 'pooled' else '不合并'}")
            ax[1].errorbar(t, [100 * r[mode]["denom_bias"] for r in rows], yerr=[200 * r[mode]["denom_bias_se"] for r in rows],
                           fmt=ls_, marker=mk, color=col, ms=4, capsize=2)
            ax[2].plot(t, [100 * r[mode]["frisch_ci"] for r in rows], ls_, marker=mk, color=col, ms=4)
            ax[2].plot(t, [100 * r[mode]["fieller_cover"] for r in rows], ":", marker=mk, color=col, ms=3, alpha=.6)
    ax[0].set_ylabel("分母 CI 下限 > 0 的比例（%）"); ax[0].set_title("(a) β 被判可识别的概率", loc="left")
    ax[1].set_ylabel("$E[D] - \\tau^2$ ×100"); ax[1].set_title("(b) 分母 $D$ 的偏差", loc="left"); ax[1].axhline(0, color="#999", lw=.8)
    ax[2].set_ylabel("覆盖真 β = 0.5 的比例（%）"); ax[2].set_title("(c) 实线 Frisch 区间（bootstrap 外端点），点线 Fieller 集", loc="left", fontsize=9)
    ax[2].axhline(95, color="#999", lw=.8); ax[2].set_ylim(40, 101)
    for a in ax:
        a.set_xlabel("人类移动的真实方差 $\\tau^2$")
    ax[0].legend(fontsize=6.8, frameon=False, loc="upper left")
    fig.tight_layout()
    out["fid"] = m98.fig_png(plt, fig)
    # ---- 6 实测 94
    r94 = R["_f94st"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    yy = 0
    ticks = []
    for mk in ("M1", "M2"):
        St = r94[mk]
        ax[1].plot([St["lo_all"]["ci"][0], St["hi_all"]["ci"][1]], [yy + .3] * 2, "-", color="#333", lw=1, alpha=.5)
        ax[1].plot([St["lo_all"]["est"], St["hi_all"]["est"]], [yy + .3] * 2, "-", color="#333", lw=5, alpha=.85, solid_capstyle="butt")
        for mode, col in (("pooled", "#e15759"), ("unpooled", "#4c78a8")):
            for k, off, mkr in (("denom", .12, "o"), ("cons", -.12, "D")):
                x = St[f"{k}|{mode}"]
                ax[0].errorbar(100 * x["est"], yy + off, xerr=[[100 * (x["est"] - x["ci"][0])], [100 * (x["ci"][1] - x["est"])]],
                               fmt=mkr, color=col, ms=5, capsize=2)
            fr, lo, hi = St[f"lo|{mode}"], St[f"lo|{mode}"]["ci"][0], St[f"hi|{mode}"]["ci"][1]
            ax[1].plot([lo, hi], [yy, yy], "-", color=col, lw=1, alpha=.5)
            ax[1].plot([fr["est"], St[f"hi|{mode}"]["est"]], [yy, yy], "-", color=col, lw=5, alpha=.85, solid_capstyle="butt")
            fs = St[f"fieller|{mode}"]
            if fs["type"] == "union":
                ax[1].plot([-2, fs["lo"]], [yy - .25] * 2, ":", color="#555"); ax[1].plot([fs["hi"], 6], [yy - .25] * 2, ":", color="#555")
            elif fs["type"] == "bounded":
                ax[1].plot([fs["lo"], fs["hi"]], [yy - .25] * 2, ":", color="#555")
            ticks.append((yy, f"{mk}·{'合并（旧）' if mode == 'pooled' else '不合并（n_u ≥ 2）'}"
                              + ("\n（黑：全部单元 Frisch）" if mode == "pooled" else "")))
            yy -= 1
    for a in ax:
        a.set_yticks([t for t, _ in ticks], [s for _, s in ticks], fontsize=8.5)
    ax[0].axvline(0, color="#999", lw=.8)
    ax[0].set_xlabel("×100（95% 任务簇 CI）：圆 = 分母 $D = \\mathrm{Var}(\\hat\\delta_H) - \\hat\\sigma^2_H$，菱形 = 一致性 $D - C^2/V_J^*$")
    ax[0].set_title("(a) 分母与一致性检验", loc="left")
    ax[1].axvline(0, color="#999", lw=.8); ax[1].axvline(1, color="#ccc", lw=.8, ls="--")
    ax[1].set_xlim(-2, 6)
    ax[1].set_xlabel("β：粗线 = Frisch 区间点估计，细线 = 其 bootstrap 外端点；点线 = Fieller 95% 集（无界部分截到轴边）")
    ax[1].set_title("(b) 不需要 $\\sigma^2_H$ 的部分识别", loc="left")
    fig.tight_layout()
    out["r94"] = m98.fig_png(plt, fig)
    # ---- 7 实测 F1.1.2：第二组人复核 vs 零模型；逐 judge 份额
    S1, XN = R["real100"]["stats"], R["xnull"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
    ks = [("eta1", "$\\hat\\sigma^2_\\eta$ 对第一组人"), ("etax", "$\\hat\\sigma^2_{\\eta,\\times}$ 跨组"), ("eta2", "$\\hat\\sigma^2_\\eta$ 对第二组人"),
          ("rho1", "$\\rho_1$（$= \\hat\\sigma^2_{\\eta,1} - \\hat\\sigma^2_{\\eta,\\times}$）"), ("s2rho1", "$\\hat\\sigma^2_{\\rho_1}$"),
          ("s2rho2", "$\\hat\\sigma^2_{\\rho_2}$")]
    yv = np.arange(len(ks))[::-1]
    nul = XN["基线：第一组人无自身偏离"]
    for i, (k, lab) in enumerate(ks):
        x = S1[k]
        ax[0].errorbar(100 * x["est"], yv[i], xerr=[[100 * (x["est"] - x["ci"][0])], [100 * (x["ci"][1] - x["est"])]],
                       fmt="o", color="#333", ms=5, capsize=2, label="实测" if i == 0 else None)
        if k in nul:
            ax[0].plot([100 * nul[k]["lo"], 100 * nul[k]["hi"]], [yv[i] - .22] * 2, "-", color="#59a14f", lw=4, alpha=.5,
                       label="零模型 95% 范围（同样选题与人数）" if i == 0 else None)
    ax[0].axvline(0, color="#999", lw=.8)
    ax[0].set_yticks(yv, [l for _, l in ks], fontsize=8.5)
    ax[0].set_xlabel("×100（95% 任务簇 CI）")
    ax[0].set_title(f"(a) 第二组人重合 {R['real100']['n']['X_items']} 项（9 judge 齐全）", loc="left")
    ax[0].legend(fontsize=8, frameon=False, loc="lower right")
    rep = R["real100"]["rep"]
    yr = np.arange(len(rep))[::-1]
    for r in range(len(rep)):
        for k, off, col, mk, lab in (("shpanel", .12, "#e15759", "s", "F1.1.2 口径（面板 $\\sigma^2_\\eta$）"),
                                     ("shown", -.12, "#4c78a8", "o", "单因子：该 judge 自己的 $\\lambda_j^2\\sigma^2$")):
            x = S1[f"{k}|{r}"]
            ax[1].errorbar(100 * x["est"], yr[r] + off, xerr=[[100 * (x["est"] - x["ci"][0])], [100 * (x["ci"][1] - x["est"])]],
                           fmt=mk, color=col, ms=5, capsize=2, label=lab if r == 0 else None)
    ax[1].set_yticks(yr, [f"{md}\n总误差 {100 * S1[f'tot|{r}']['est']:.2f}" for r, md in enumerate(rep)], fontsize=8)
    ax[1].set_xlabel("共享偏占该 judge 总误差（%，原判据）")
    ax[1].set_title("(b) 代表 judge 逐个", loc="left")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout()
    out["r100"] = m98.fig_png(plt, fig)
    # ---- 8 judge-only 可见量 K 的拆分
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for i, v in enumerate(("gold", "M1", "M5")):
        K, cpq, vq, eta = (100 * S1[f"{k}|{v}"]["est"] for k in ("K", "cov_pq", "var_q", "eta"))
        parts = [(vq, "#9aa4ae", "$\\mathrm{Var}(q)$"), (2 * (cpq - vq), "#76b7b2", "$2\\,\\mathrm{Cov}(q, \\eta)$"),
                 (eta, "#e15759", "$\\sigma^2_\\eta$")]
        left_p, left_n = 0.0, 0.0
        for x, col, lab in parts:
            if x >= 0:
                ax.barh(i, x, left=left_p, color=col, label=lab if i == 0 else None); left_p += x
            else:
                ax.barh(i, x, left=left_n, color=col, label=lab if i == 0 else None); left_n += x
        ax.plot([K], [i], "k|", ms=22, mew=2)
        ax.text(K + .1, i, f"K = {K:.2f}；$\\sigma^2_\\eta$ 占 {eta / K:.0%}", va="center", fontsize=8.5)
    ax.set_yticks(range(3), ["原判据", "复合化", "粗粒化"])
    ax.axvline(0, color="#999", lw=.8)
    ax.set_xlabel("×100：judge-only 数据只能看到竖线 K（judge 两两协方差均值），看不到它怎么在三块之间分")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
    fig.tight_layout()
    out["K"] = m98.fig_png(plt, fig)
    return out
def pctxt(r: dict) -> str:
    """`identifiability.null_percentile` 的结果 → 报告用语（经验百分位到边界时改说“超出全部 N 份”，并给正态近似 p）。"""
    if r["pct"] in (0.0, 1.0):
        return (f"零模型分布之外（{'高于' if r['pct'] == 1.0 else '低于'}全部 {r['n']} 份零模型抽样；经验双侧 p &lt; {2 / r['n']:.3f}，"
                f"正态近似 z = {r['z']:+.1f}、p ≈ {r['p_norm']:.1g}）")
    return f"零模型分布的第 {100 * r['pct']:.0f} 百分位（经验双侧 p ≈ {r['p_emp']:.2f}；正态近似 z = {r['z']:+.1f}、p ≈ {r['p_norm']:.2f}）"


def f94_stats(by_mut: dict) -> dict:
    """94 json → 作图用的 {mk: {"denom|mode": {est, ci}, ..., "lo_all", "hi_all", "fieller|mode"}}（只搬运，不重算）。"""
    out = {}
    for mk, e in by_mut.items():
        d = {}
        for mode in ("pooled", "unpooled"):
            b_ = e["by_mode"][mode]
            for k, kk in (("denom", "denom"), ("cons", "cons"), ("lo", "frisch_lo"), ("hi", "frisch_hi")):
                d[f"{k}|{mode}"] = {"est": b_[kk], "ci": e["ci"][f"{kk}|{mode}"]}
            d[f"fieller|{mode}"] = e["fieller"][mode]
        d["lo_all"] = {"est": e["frisch_lo_all"], "ci": e["ci"]["frisch_lo_all"]}
        d["hi_all"] = {"est": e["frisch_hi_all"], "ci": e["ci"]["frisch_hi_all"]}
        out[mk] = d
    return out


def real94_bullets(a1: dict, a2: dict, M2s: dict, cvr1: dict, c94, fs_str, pcs_str) -> list:
    """第 4 节实测 94 的读法（数字全部现读自 94 json；2026-10-16 第 3 波入库后改为按数据分支措辞，
    原文写死了两波时的结论：M1 拒绝合并前提、M1 合并口径一致性全负、M2 不可识别、M2 Fieller 无信息）。"""
    g1, g2 = a1["pool_gap"], a2["pool_gap"]
    rej = {mk: a["ci"]["pool_gap"][0] is not None and a["ci"]["pool_gap"][0] > 0 for mk, a in (("M1", a1), ("M2", a2))}
    out = [(f"<b>合并前提检验</b>：n_u = 1 的单元 M1 {g1['n_one']} 个、M2 {g2['n_one']} 个，差值无定义。" if g1["n_one"] == 0 and g2["n_one"] == 0 else
            f"<b>合并前提检验</b>：n_u ≥ 2 单元的 s²_pool 与 n_u = 1 单元隐含的 σ²_d 之差 M1 {100 * g1['gap']:+.2f} [{c94(a1, 'pool_gap')}]、"
            f"M2 {100 * g2['gap']:+.2f} [{c94(a2, 'pool_gap')}] ×10⁻²（n_u = 1 的单元 M1 {g1['n_one']} 个、M2 {g2['n_one']} 个）。")
           + ("、".join(mk for mk, v in rej.items() if v) + " 拒绝“σ²_d 与 n_u 无关”。" if any(rej.values()) else
              ("两种算子都已没有 n_u = 1 的单元（2026-10-21 第 4 波后每个单元都 ≥ 2 人），这项检验无从做起，合并与不合并两口径用的是同一批单元。"
               "两波时 M1 曾拒绝这一前提（见版本记录）。" if g1["n_one"] == 0 and g2["n_one"] == 0 else
               "两种算子都不拒绝“σ²_d 与 n_u 无关”。两波时 M1 曾拒绝这一前提（见版本记录）；第 3 波后同一人在同一单元上有了更多配对，"
               "n_u = 1 的单元只剩个位数，这项检验已几乎没有功效，合并与不合并两口径也基本重合。"))
           + "上一版“那个人的 M1 标注几乎照抄自己 gold 的判断”已撤回：(1) 全部 Mk–gold 配对都是跨波标的；"
           + (f"(2) <code>identifiability.copy_vs_retest</code>：M1 上 n_u = 1 的 {cvr1['n_n1']} 个人次里 Mk 与本人 gold 一致的比例 {cvr1['p_same_n1']:.3f}，"
              f"这些人的同人 S_a–S_b 重测一致率 {cvr1['base_n1']:.3f}（差 {cvr1['excess_n1']:+.3f}）；" if cvr1["n_n1"] else
              "(2) <code>identifiability.copy_vs_retest</code>：第 4 波后 M1 上已没有 n_u = 1 的人次，该组不再可算；")
           + f"n_u ≥ 2 时 {cvr1['p_same_n2']:.3f} 对 {cvr1['base_n2']:.3f}"
           "（与评审核对 <code>Project/review/f34_check/check_nu1_copy2.py</code> 同口径；三波起同一人可有两次 gold，“一致”取与各次 gold 一致的比例）；"
           "(3) gap 检验分不开“同一批单元上 σ²_d 不同”与“两组单元不是同一批（τ² 不同）”，第 3 节紫色情景即后者。"]
    pm, um = a1["by_mode"]["pooled"], a1["by_mode"]["unpooled"]
    neg = a1["ci"]["cons|pooled"][1] is not None and a1["ci"]["cons|pooled"][1] < 0
    out.append(f"<b>M1 两种口径</b>：合并口径 D = {100 * pm['denom']:+.2f} [{c94(a1, 'denom|pooled')}]、一致性 {100 * pm['cons']:+.2f} [{c94(a1, 'cons|pooled')}]；"
               f"不合并口径 D = {100 * um['denom']:+.2f} [{c94(a1, 'denom|unpooled')}]、一致性 {100 * um['cons']:+.2f} [{c94(a1, 'cons|unpooled')}]。"
               + ("合并口径的一致性 CI 全在 0 以下、不合并口径矛盾消失：M1 的负分母部分是口径造成的。" if neg else
                  "两种口径的一致性 CI 都含 0，没有矛盾（两波时合并口径的一致性 CI 全在 0 以下，见版本记录）。")
               + (f"<b>M1 可识别</b>（{'两种口径都' if a1['identifiable_by_mode']['pooled'] else '主口径'}分母 CI 下限 > 0）：β̂ = {um['beta']:.2f}（主口径；合并 {pm['beta']:.2f}），"
                  "点估计经过“可识别”筛选、偏向 0（第 3 节），须与 Frisch 区间同读。两波、三波时 M1 分母 CI 含 0、不可识别（见版本记录）；"
                  "第 4 波后每个单元都 ≥ 2 人，σ̂²_H 估得更准，分母离开 0；"
                  if a1['identifiable_by_mode']['unpooled'] else "M1 仍不可识别（两种口径的分母 CI 都含 0）；")
               + f"不合并口径的估计对象是 {um['n_unit']} 个 n_u ≥ 2 的单元（全部 {a1['n_unit']} 个中丢掉 {a1['n_unit'] - um['n_unit']} 个）。")
    p2, u2 = a2["by_mode"]["pooled"], a2["by_mode"]["unpooled"]
    i2 = a2["identifiable_by_mode"]
    if i2["unpooled"]:
        out.append(f"<b>M2 可识别</b>（{'两种口径都' if i2['pooled'] else '主口径'}分母 CI 下限 > 0）：D = {100 * p2['denom']:+.2f} [{c94(a2, 'denom|pooled')}]（合并）/ "
                   f"{100 * u2['denom']:+.2f} [{c94(a2, 'denom|unpooled')}]（不合并）；β̂ = {u2['beta']:.2f}（主口径；合并 {p2['beta']:.2f}），"
                   "点估计经过“可识别”筛选、偏向 0（第 3 节），须与 Frisch 区间同读。两波时 M2 分母 CI 含 0、不可识别（见版本记录），"
                   "第 3 波起可识别。")
    else:
        out.append(f"M2 两种口径 D {100 * p2['denom']:+.2f} vs {100 * u2['denom']:+.2f}，主口径分母 CI 含 0：M2 的不可识别是 τ² 小，不是口径。")
    out.append(f"<b>Frisch 区间用全部单元</b>（2026-10-14 按评审 I3；与主口径的 n_u ≥ 2 敏感性并报）：M1 [{a1['frisch_lo_all']:.2f}, {a1['frisch_hi_all']:.2f}]"
               f"（n_u ≥ 2：[{um['frisch_lo']:.2f}, {um['frisch_hi']:.2f}]）、"
               f"M2 [{a2['frisch_lo_all']:.2f}, {a2['frisch_hi_all']:.2f}]（n_u ≥ 2：[{u2['frisch_lo']:.2f}, {u2['frisch_hi']:.2f}]）。"
               "下端点 C/V_H 就是不做校正的斜率（σ²_H = 0），本设计里 σ²_H 明显 > 0（M1 主口径 σ̂²_H "
               f"{um['sigma2_h']:.3f}，占 V_H {um['var_h']:.3f} 的 {um['sigma2_h'] / um['var_h']:.0%}），所以下端点明知偏保守。")
    lo2 = M2s["cov|unpooled"]["ci"][0]
    out.append(f"<b>β 的符号用 C 的 CI 判</b>：全部单元上 C ×10⁻² M1 [{c94(a1, 'cov_all')}]、M2 [{c94(a2, 'cov_all')}]，都 > 0；"
               f"主口径（n_u ≥ 2）上 M1 [{c94(a1, 'cov|unpooled')}]、M2 [{c94(a2, 'cov|unpooled')}]。"
               + (f"本脚本 real94 的另一套重抽里 M2 主口径 C 的下限 {100 * lo2:+.2f} ×10⁻²，也 > 0：两套重抽结论一致（两波时一套略低于 0）。"
                  if lo2 is not None and lo2 > 0 else
                  "M2 主口径的下限贴近 0，在 104 的另一套重抽里略低于 0，所以“M2 β > 0”在全部单元上成立、在主口径下是边缘结论。")
               + "不用 Frisch 端点的百分位判符号：C 换号的重抽里区间整体换号，两种符号混在一起。")
    f1, f2 = a1["fieller"]["unpooled"], a2["fieller"]["unpooled"]
    s1 = a1["fieller_sign"]["unpooled"]["pieces"]
    m1lo = s1[0][0] if s1 and s1[0][0] is not None and s1[0][1] is None else None
    out.append(f"<b>Fieller 集里的信息</b>：M1 主口径 Fieller 集 {fs_str(f1)}，与 C &gt; 0 取交得 β ∈ {pcs_str(a1['fieller_sign']['unpooled'])}"
               "（<code>identifiability.fieller_sign_intersect</code>；两个各自 95% 的集合取交，联合覆盖率不是精确 95%）"
               + (f"：<b>judge 至少跟得和人一样多</b>，比 Frisch 的 [{a1['frisch_lo_all']:.2f}, {a1['frisch_hi_all']:.2f}] 信息量大。" if m1lo is not None and m1lo >= 1 else
                  (f"：有界且下端 > 1，<b>judge 跟得比人多</b>（Fieller 与 C 的符号各自 95%，合起来的把握比 95% 略低）；Frisch 区间 [{a1['frisch_lo_all']:.2f}, {a1['frisch_hi_all']:.2f}] 含 1，"
                   "两者不矛盾：Frisch 不用 σ̂²_H，Fieller 用了。" if f1["type"] == "bounded" and f1["lo"] > 1 else "。"))
               + (f"M2 主口径 Fieller 集有界 {fs_str(f2)}（分母可识别），含 1：judge 跟随的程度与人的移动同量级，不能区分“少跟”与“多跟”。"
                  if f2["type"] == "bounded" and f2["lo"] <= 1 <= f2["hi"] else
                  f"M2 主口径 Fieller {fs_str(f2)}，∩ 符号 {pcs_str(a2['fieller_sign']['unpooled'])}。"))
    out.append("94 输出里的 β 百分位“CI”是在分母 > 0 的少数重抽上取的，不是有效区间（命题 3(d)），只留档；94 json 的顶层 beta 在不可识别时已置 null（旧语义见 beta_pooled）。")
    return out


def stage_report(src: Path, out_html: Path) -> None:
    if not src.exists():
        sys.exit(f"[错误] 缺 {src}，先跑 --stage compute")
    R = json.loads(src.read_text("utf-8"))
    m98 = _m98()
    ul, table, figure = m98.ul, m98.table, m98.figure
    R["_f94st"] = f94_stats(json.loads(F94J.read_text("utf-8"))["by_mut"])
    Fg = figures(R)
    now = time.strftime("%Y-%m-%d %H:%M")
    G, SC, T = R["sim"]["grid"], R["sim"]["scen"], R["sim"]["truth"]
    r94, r100, S1, XN = R["real94"], R["real100"], R["real100"]["stats"], R["xnull"]
    f112 = _f112_json()
    x100 = lambda r, d=2: f"{100 * r['est']:+.{d}f} [{100 * r['ci'][0]:+.{d}f}, {100 * r['ci'][1]:+.{d}f}]"
    xr = lambda r, d=3: f"{r['est']:+.{d}f} [{r['ci'][0]:+.{d}f}, {r['ci'][1]:+.{d}f}]"
    pc = lambda r: f"{r['est']:.0%} [{r['ci'][0]:.0%}, {r['ci'][1]:.0%}]"
    cov = lambda nm, k: f"{G[nm][k]['cover']:.0%}"
    nul = XN[XN0]
    fid = {(r["design"], r["tau2"]): r for r in R["fid"]["rows"]}
    M1s, M2s = r94["M1"]["stats"], r94["M2"]["stats"]
    f94 = json.loads(F94J.read_text("utf-8"))["by_mut"]           # 实测保真一律引 94（评审 m3）
    a1, a2 = f94["M1"], f94["M2"]
    cvr1 = r94["M1"].get("copy_vs_retest") or {k: float("nan") for k in ("p_same_n1", "base_n1", "excess_n1", "p_same_n2", "base_n2")} | {"n_n1": 0}
    j118 = json.loads(F118J.read_text("utf-8")) if F118J.exists() else {}
    f118, n118 = j118.get("stats", {}), j118.get("n", {}).get("pools", {})
    base = R["meta"]["base"]
    # ---- 评审修正用的派生量（全部由 identifiability 的函数算，数字现读）
    PC = {k: I.pooled_coverage([G[nm][k]["cover"] for nm in GRID], [G[nm][k]["n"] for nm in GRID])
          for k in ("Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare", "Jxi_fix", "Jshare_fix")}
    pcr = lambda ks: f"{min(PC[k]['cover'] for k in ks):.1%}–{max(PC[k]['cover'] for k in ks):.1%}"
    pzr = lambda ks: f"{min(PC[k]['z'] for k in ks):+.1f} 到 {max(PC[k]['z'] for k in ks):+.1f}"
    K6 = ("Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare")
    NP = {k: I.null_percentile(S1[k]["est"], nul[k]["draws"]) for k in ("rho1", "s2rho1", "eta2_minus_eta1", "dcov12")
          if "draws" in nul.get(k, {})}
    s4n = XN[XN4]
    w_eff = 1 - math.sqrt(max(s4n["eta1"]["mean"], 0) / s4n["eta2"]["mean"]) if s4n["eta2"]["mean"] > 0 else float("nan")
    pw = lambda k: float(np.mean((np.array(s4n[k]["draws"]) < nul[k]["lo"]) | (np.array(s4n[k]["draws"]) > nul[k]["hi"])))
    Cx = R["cex"]
    wi0, wm1 = Cx["w"].index(0.0), Cx["w"].index(-1.0)
    eta0, etam1 = 100 * Cx["true_eta"][wi0], 100 * Cx["true_eta"][wm1]
    fs_str = lambda fs: {"bounded": lambda: f"[{fs['lo']:.2f}, {fs['hi']:.2f}]",
                         "union": lambda: f"(−∞, {fs['lo']:.2f}] ∪ [{fs['hi']:.2f}, ∞)", "whole": lambda: "整条实轴"}[fs["type"]]()
    pcs_str = lambda fg: " ∪ ".join(f"{'(−∞' if a_ is None else f'[{a_:.2f}'}, {'∞)' if b_ is None else f'{b_:.2f}]'}"
                                    for a_, b_ in fg["pieces"])
    c94 = lambda e, k, d=2, s=100: ("—" if e["ci"][k][0] is None else f"{s * e['ci'][k][0]:+.{d}f}, {s * e['ci'][k][1]:+.{d}f}")   # 无定义（如四波后无 n_u = 1 单元）记 —
    key = {"cover_eta_n240": round(G["n240"]["etaJ"]["cover"], 2), "cover_ev1fix": round(G["n240"]["Jev1_fix"]["cover"], 2),
           "rho1×100": round(S1["rho1"]["est"] * 100, 2), "M1 denom unpooled×100": round(M1s["denom|unpooled"]["est"] * 100, 2)}
    rng_txt = (f"仿真 {R['meta']['nrep']} 份 × B = {R['meta']['b_sim']}；实测人类 {r100['n']['H_tag']}（{r100['n']['H']:,} 项）、"
               f"稳定性臂第 {'、'.join(map(str, json.loads(F94J.read_text('utf-8'))['meta']['waves']))} 波")
    import re as _re
    _m = _re.search(r'id="version-log">(.*?)</script>', out_html.read_text("utf-8"), _re.S) if out_html.exists() else None
    prev_rows = json.loads(_m.group(1)) if _m else []
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng_txt, "key": key})
    if not any(REVTAG in (v.get("变化") or "") for v in vlog):
        pv = {v["版本"]: v for v in prev_rows}                 # 既有行原样保留（不刷新上一行的时间）
        vlog = [pv.get(v["版本"], v) for v in vlog]
        vlog = vlog + [{"更新时间": now, "数据范围": rng_txt, "key": key, "版本": f"v{int(vlog[-1]['版本'][1:]) + 1}",
                        "变化": (f"{REVTAG}（工单 review-fix-f34，依据 F3.4 评审 v1 + F2.3 第三组人）：B1 撤回“σ̂²_η 是下界、真值只会更大”，"
                               "改为“依赖参照人群、以 G1–G8 为参照时可能偏低”，补松紧平移不进 η̂ 的说明与 ΔVar/ΔCov 拆分；"
                               "I1 ρ₁ 改为边缘证据（零模型百分位）；I2 撤回“1 人单元照抄自己”；I3 Frisch 改全部单元、β 符号用 C 的 CI、"
                               "加报 Fieller ∩ 符号、删“唯一稳健”；I5 覆盖率改报 10 配置合并值；m1 命题 2 主反例改 w = −1；m2 命题 3 限定二阶矩；"
                               "m3 实测保真引 94 json；m6 A2/A4 结构；S4 改名（标注员对 judge 全盲）。仿真与诊断主数字不变。")}]
    vlog = m98.gapfill_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng_txt, "key": key},
                            extra="仿真部分（sim/fid/load/cex/xnull）与 real100 逐位不变，变的只有 real94（留档）与引用的 94 / 118 json")
    vlog = m98.wave3_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng_txt, "key": key},
                          extra="仿真部分不变；实测（94 / real94 / real100 / xnull）随稳定性臂第 3 波更新；"
                                "real94 的“照抄自己”诊断改为与本人各次 gold 一致的比例（两波时与旧写法相同）")
    vlog = m98.wave4_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng_txt, "key": key},
                          extra="仿真部分不变；实测（94 / real94 / real100 / xnull）随稳定性臂第 4 波更新")
    m127 = m98.load_module("m127", "experiments/analysis/127_review_minor.py")       # 评审复算 R7 RM-08（只读其 json）
    R127 = m127.load_json()
    if R127:
        vlog = m98.once_note(vlog, prev_rows, {"更新时间": now, "数据范围": rng_txt, "key": key}, m127.R7TAG,
                             f"{m127.R7TAG}（{m127.AUTHOR}，工单 review-r1-recompute.md R7，依据 v0.4 第 1 轮红队数学 RM-08）："
                             "第 5 节前新增一节：基线与池效应 / 组内共同读偏 / 非随机重复子集等情景下的覆盖率并列；仿真数字不变（只读 104 json）")
    import html as _h
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    f112s = (f112 or {}).get("stats", {})
    bctxt = ("σ̂²_η ×10⁻²：" + "、".join(f"{m98.VLAB[v]} {100 * f112s[f'etaJ|{v}']['est']:.3f} → {100 * f112s[f'etaJbc|{v}']['est']:.3f}"
                                     for v in ("gold", "M1") if f"etaJbc|{v}" in f112s) + "，影响小、方向为不扣时略偏大"
             if "etaJbc|gold" in f112s else "见 F1.1.2")
    S_ = []
    g0 = G["n240"]
    fx = lambda nm, k: G[nm][k]["cover"]
    sc = lambda nm, k: SC[nm][k]
    fixr = lambda k: f"{min(G[nm][k]['cover'] for nm in GRID):.0%}–{max(G[nm][k]['cover'] for nm in GRID):.0%}"
    e118 = lambda k: (f"{100 * f118[k]['est']:+.2f} [{100 * f118[k]['ci'][0]:+.2f}, {100 * f118[k]['ci'][1]:+.2f}]"
                      if k in f118 else "（118 未产出）")
    summ = [
        "<b>命题 1（无偏性）</b>：F1.1.2 的六个层估计量在"
        "“judge 重跑 R ≥ 2 的子集是随机子集、人类每题 m ≥ 2 票且票在题内可交换、judge 抽样与人类抽样独立”下"
        "对矩定义的真值无偏到 O(1/n)（去均值与任务内相关带来 O(1/n) 偏差；份额为比值，同样到 O(1/n)）；"
        f"基线仿真（{base['n_tasks']} task、R = 5、m = 5、9 judge）相对偏差都在 ±{max(abs(rel(g0[k])) for k in ('Jev1', 'Jeps', 'etaJ', 'Jxi', 'tot')):.1f}% 内。"
        f"<b>CI 名义 95%、实际约 93%</b>：单格覆盖率 {min(fx('n240', k) for k in K6):.0%}–{max(fx('n240', k) for k in K6):.0%} 都在 MC 误差内，"
        f"但 10 个配置合并后为 {pcr(K6)}（z = {pzr(K6)}），系统性偏窄约 1.5–2 pp。"
        "σ²_η 与总误差 tot 根本不需要重跑数据；ev1 只影响 ε 与 ξ 的划分。",
        "<b>命题 2（不可识别）</b>：只有 judge 数据时 σ²_η 不可识别——固定所有 judge 的倾向、只换人类参照 q，judge 数据逐位不变。"
        f"模型内的反例：参照取常数 q′ = E q（w = −1）时 σ²_η = {etam1:.2f}，原参照（w = 0）{eta0:.2f}（×10⁻²），两者都 ≥ 0、judge 数据完全相同；"
        f"w > 0 方向（参照向 judge 均值移）在 w ≳ {Cx.get('w_star') or 0.8:.1f} 后 σ²_η &lt; 0、已跑出四层模型，只作“估计对象依赖参照”的演示。"
        "judge 数据能识别的只有 ev1、μ 的差、σ²_ξ 与"
        f"“共同部分”K = Var(q) + 2Cov(q, η) + σ²_η 整体（原判据 K = {100 * S1['K|gold']['est']:.2f}，其中 σ²_η 只占 {S1['eta|gold']['est'] / S1['K|gold']['est']:.0%}）。"
        "有人类参照时 σ²_η 可识别，但<b>是相对该参照人群的量</b>：F2.3 在同一批 232 个 gold 项上用三组人当参照，"
        f"σ̂²_η = {e118('x_eta1|x3')}（G1–G8）/ {e118('x_eta2|x3')}（稳定性臂）/ {e118('x_eta3|x3')}（G9/G10）×10⁻²。",
        "<b>命题 3（β）</b>：仅用二阶矩时，β 点识别 ⇔ 人类移动的真实方差 τ² > 0 且人类噪声 σ²_H 可识别；分母 D = Var(δ̂_H) − σ̂²_H 的 CI 含 0 时，"
        "任何正确的 β 置信集都必须以正概率无界（Gleser–Hwang）。94 实测（全部单元上的 Frisch 区间，不需要 σ²_H）："
        f"M1 [{a1['frisch_lo_all']:.2f}, {a1['frisch_hi_all']:.2f}]、M2 [{a2['frisch_lo_all']:.2f}, {a2['frisch_hi_all']:.2f}]；"
        f"β 的符号按 C 的 CI 判，两种算子在全部单元上都是 β > 0（C ×10⁻²：M1 [{c94(a1, 'cov_all')}]、M2 [{c94(a2, 'cov_all')}]）。"
        f"M1 主口径（n_u ≥ 2）的 Fieller ∩ 符号给出 β ∈ {pcs_str(a1['fieller_sign']['unpooled'])}：judge 至少跟得和人一样多（联合覆盖率不是精确 95%）。",
        "<b>发现的口径问题（不掩盖，修正见第 5 节）</b>：① 94 的合并噪声前提（σ²_d 与单元人数无关）在两波数据的 M1 上被拒绝，"
        "合并口径因此多扣、分母偏负；但 n_u = 1 的单元移动均值本来就更小，原因未定，“M1 的负分母是口径造成的”只说对一半"
        + ("（2026-10-21 第 4 波入库后已没有 n_u = 1 的单元，两口径用同一批单元，这一问题不再出现）；" if a1['pool_gap']['n_one'] == 0 else
           f"（2026-10-16 第 3 波入库后 n_u = 1 的单元只剩 {a1['pool_gap']['n_one']} 个，差 {100 * a1['pool_gap']['gap']:+.2f} [{c94(a1, 'pool_gap')}] ×10⁻²，"
           f"{'仍拒绝' if a1['ci']['pool_gap'][0] is not None and a1['ci']['pool_gap'][0] > 0 else '已不拒绝，两口径基本重合'}）；")
        + 
        f"② F1.1.2 第 4 节把 rho1 &lt; 0 解释为“标注员异质导致多扣”，推导与仿真都否定这一解释（随机抽人时扣除项无偏），"
        f"rho1 在代数上恒等于 σ̂²_η(第一组) − σ̂²_η,×（{x100(S1['rho1'])} vs {x100(S1['eta1_minus_etax'])}）；"
        f"③ F1.1.2 第 8 节逐 judge 共享占比借用面板 σ²_η，等价于假设各 judge 载荷相同，按单因子逐个估后 gpt-6-astra 与 opus-5 的份额差 "
        f"{x100(S1['shdiff|0'], 0)} / {x100(S1['shdiff|1'], 0)} 个百分点（CI 都贴着 0），“总误差越小共享比例越高”依赖等载荷假设，不能再作为结论；"
        f"④ F1.1.2 把 ev1 在重抽中固定，ε、ξ、份额的 CI 漏掉了这块不确定性（各配置下 ξ 覆盖率 {fixr('Jxi_fix')} vs 现估 {fixr('Jxi')}）；"
        "⑤ 94 在分母 CI 含 0 时报的 β 区间是“分母 > 0 的重抽”上的条件百分位区间，不是有效 CI。",
        "<b>2026-10-14 自我更正（F3.4 评审）</b>：本报告上一版说“σ̂²_η 读作下界、真值只会更大”与“ρ₁ 与零模型相容、不需要额外解释”，"
        f"两句都撤回。两组人整体松紧不同会被按 judge 去均值消掉，不进 η̂；ρ₁ 在{pctxt(NP['rho1'])}，是边缘证据；"
        f"η̂₂ − η̂₁ = {x100(S1['eta2_minus_eta1'])} 落在{pctxt(NP['eta2_minus_eta1'])}，零模型被拒绝。"
        "F2.3 的第三组人表明这不是选题效应，读作“人群判读风格差异”；以 G1–G8 为参照时 σ̂²_η 在三组里最小、可能偏低，但哪组更接近标注员总体定不了。",
    ]
    S_.append(f"""<h1>F3.4 四层分解的可识别性：命题、证明与已知真值仿真</h1>
<p class="meta">撰写者：{AUTHOR}　修订：{REVTAG}（2026-10-14，评审修正）　生成时间：{now}　<a href="{PLAIN}">人话版</a>　前置报告 <a href="{F112}">F1.1.2 四层模型</a>　第三组人 <a href="{F23}">F2.3</a>
　生成脚本 <code>experiments/analysis/104_identifiability_sim.py</code>（数字全部从 <code>{src.relative_to(ROOT)}</code> 现读）　活文档。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>""")
    # ---------------- 0 设定
    S_.append("""<h2>0 设定、记号与估计对象</h2>
<p>题 i（属于任务 t(i)），judge j = 1..J。judge 倾向 p_ij、人类倾向 q_i（标注员总体判“满足”的概率）。观测：
单次判定 y_ij ~ Bern(p_ij)；重复判定子集 𝓡 上 R 次，p̂_ij；人类 m_i 票，q̂_i = k_i/m_i，h_i = q̂_i(1−q̂_i)/(m_i−1)。
d_ij = y_ij − q̂_i。<b>估计对象一律按矩定义</b>（不要求 p = q + μ + η + ξ 严格可加）：</p>
<ul class="read"><li>ev1_j = E p_j(1−p_j)；μ_j = E(p_j − q)；σ²_ε,j = Var(p_j − q)；tot_j = E(y_j − q)² = ev1_j + μ_j² + σ²_ε,j；</li>
<li>σ²_η = mean_(j≠j′) Cov(p_j − q, p_j′ − q)（judge 共同的那部分）；σ²_ξ = mean_j σ²_ε,j − σ²_η；份额 = σ²_η / mean_j σ²_ε,j。</li></ul>
<p>可加模型 p_j = q + μ_j + η + ξ_j（ξ 跨 judge 独立、与 η 独立）下这些量就是 F1.1.2 的四层；可加不成立时（例如倾向被截在 [0, 1]）
它们仍是 F1.1.2 各估计量的估计对象，仿真即按这一定义取真值。</p>
<p><b>数据条件</b>（命题里引用）：</p><ul class="read">
<li><b>A1 judge 抽样</b>：给定 p，各次调用相互独立（跨 judge、跨重跑、跨题），且与人类投票独立。</li>
<li><b>A2 人类抽样</b>：给定 q_i，题 i 的 m_i 票条件独立同分布 Bern(q_i)，且 E[q̂_i | q_i, p_i] = q_i。
标注员随机分派时，即使各人宽严不同，每一票对“总体”也是 Bern(q_i)，A2 成立（命题 2 附注）；
同一组人在题上有<b>共同</b>的读偏（组内相关）时，A2 不成立。
<b>本项目的结构</b>（2026-10-14 按评审 m6 补）：每个批次（876、G1–G8）由固定的 5 人标注，每个 task 跨 5–9 个批次，
是“有限总体 + 交叉设计”而非无限人群随机抽人；“随机分派时 A2 成立”只对无限人群严格成立。批次层面的整组偏离对同批次所有题、
所有 judge 相同，会进 σ̂²_η；F1.1.2 报了先扣批次均值的敏感性（""" + bctxt + """）。</li>
<li><b>A3 重复子集</b>：𝓡 与 p 独立（随机子集）。</li>
<li><b>A4 抽样单位</b>：任务独立同分布（任务内的题可相关），估计对象是题总体上的矩；CI 按任务簇重抽。
任务簇 bootstrap <b>不重抽批次（标注员）</b>，也不重抽 judge：CI 是“条件于这些标注员批次与这 9 个 judge”的。</li></ul>""")
    # ---------------- 1 命题 1
    S_.append(f"""<h2>1 命题 1：各层估计量的无偏性</h2>
<div class="prop"><b>命题 1.</b> 在 A1–A4 下，逐 judge（期望对抽样噪声与题抽样同时取）：
<ol type="a">
<li>R ≥ 2：ev1̂_j = mean_(i∈𝓡) p̂(1−p̂)·R/(R−1)（<code>bernoulli_var_unbiased</code>）无偏；</li>
<li>μ̂²_j = d̄_j² − s²_j/n（<code>squared_mean_unbiased</code>）在题独立时无偏；任务内相关时偏大 O(ρ̄_task/n)，
用簇稳健方差（<code>grouped_mu2</code> 带 clusters）消除；</li>
<li>m ≥ 2：σ̂²_ε,j = Var_i(d_j) − ev1̂_j − h̄（<code>single_shot_item_var</code>）无偏到 O(1/n)（题独立时精确，任务内相关时差 O(1/n)）；
它<b>需要 ev1̂ 与单次判定来自同一题总体</b>（A3），否则 ev1 的偏差一比一转进 σ²_ε 与 σ²_ξ；</li>
<li>m ≥ 2、J ≥ 2：σ̂²_η（<code>shared_item_var</code>）无偏到 O(1/n)（去均值），<b>不需要重复判定</b>；</li>
<li>σ̂²_ξ = σ̂²_ε − σ̂²_η 无偏到 O(1/n)；份额是两个量之比，同样到 O(1/n)（delta 法）；</li>
<li>F1.1.2 的 tot = ev1̂ + max(μ̂², 0) + σ̂²_ε 中 ev1 恒等相消：tot = mean(d²) − h̄ − min(μ̂², 0)，
其中 mean(d²) − h̄（<code>identifiability.total_error_unbiased</code>）对 tot_j 精确无偏；截断带来的上偏 ∈ [0, E s²/n]。
所以 <b>tot 与 σ²_η 都不需要重跑数据</b>，ev1 只决定 σ²_ε 与 σ²_ξ 怎么分。</li></ol></div>
<div class="pf"><b>证明.</b> 记 e_ij = y_ij − p_ij、h̃_i = q̂_i − q_i。由 A1，E[e | p, q, k] = 0，Var(e | p) = p(1−p)；由 A2，E[h̃ | q, p] = 0，
E h̃² = E q(1−q)/m。(a) 二项 p̂ 满足 E[p̂(1−p̂)] = p(1−p)(R−1)/R，由 A3 对 𝓡 取均值仍无偏。
(b) E d̄² = μ² + Var(d̄)；题独立时 E s²/n = Var(d̄)。(c) d_j = (p_j − q) + e_j − h̃，三项两两不相关（e 与 h̃ 条件均值 0 且互相独立），
故 Var(d_j) = σ²_ε,j + ev1_j + E h̃²；而 E h = E[q̂(1−q̂)]/(m−1) = E q(1−q)/m = E h̃²（二项恒等式，A2），ddof = 1 的样本方差对 Var 无偏。
(d) j ≠ j′：Cov(d_j, d_j′) = Cov(p_j − q, p_j′ − q) + Var(h̃)，e_j 与 e_j′ 独立、与其余项不相关，所以 judge 噪声不出现；
对 j ≠ j′ 平均后扣 h̄ 即得 σ²_η。shared_item_var 先按 judge 去均值，乘积的期望多出 −Cov/n 量级的项。
(e) 线性；比值用 delta 法。(f) 恒等式 Var_(ddof=1)(d) + d̄² − s²/n = mean(d²)，代入即 tot = mean(d²) − h̄ + max(μ̂²,0) − μ̂²；
E mean(d²) = E(y − q)² + E h̃²（交叉项期望 0）。∎</div>
<p><b>不需要的条件</b>：σ²_η 与 tot 不需要 R ≥ 2，也不需要 ev1 与主网格同题集；σ²_ε、σ²_ξ、份额、rem 需要。
<b>CI 的口径</b>：F1.1.2 把 ev1̂ 在重抽中固定为全样本点估计——点估计不受影响，但 σ²_ε、σ²_ξ、份额的 CI 漏掉了 ev1̂ 的抽样方差。</p>
<p><b>实践建议</b>（2026-10-14 按评审 I5 补）：任务簇 percentile bootstrap 的 nominal 95% 区间在本设计下实际覆盖约 93%（下一节合并检验），
引用 F1.1.2 的 CI 时按“略窄”读；需要严格覆盖时可改 BCa 或 studentized bootstrap（本报告未做）。</p>""")
    S_.append(figure(Fg["grid"], "上行：MC 均值相对真值的偏差（%），误差棒 ± 2 MC 标准误；下行：95% 任务簇 percentile bootstrap CI 覆盖真值的比例，"
                     "实线 = ev1 在每次重抽里现估（本文），虚线 = ev1 固定（F1.1.2 口径）。每个配置 "
                     f"{R['meta']['nrep']} 份独立数据 × B = {R['meta']['b_sim']}。"))
    rowsG = []
    for nm in GRID:
        g = G[nm]
        rowsG.append([nm] + [f"{rel(g[k]):+.1f}% / {g[k]['cover']:.0%}" for k in ("Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare")]
                     + [f"{g[k]['cover']:.0%}" for k in ("Jeps_fix", "Jxi_fix", "Jshare_fix")]
                     + [f"{100 * g['Jmu2']['bias']:+.4f} / {100 * g['Jmu2_cl']['bias']:+.4f}"])
    S_.append(table(["配置", "ev1", "σ²_ε", "σ²_η", "σ²_ξ", "tot", "份额", "σ²_ε 固定 ev1", "σ²_ξ 固定 ev1", "份额 固定 ev1",
                     "μ² 偏差 ×100（普通 / 簇稳健）"], rowsG))
    tt = {k: 100 * T[k] for k in ("Jev1", "Jmu2", "Jeps", "etaJ", "Jxi", "tot")}
    S_.append(ul([
        f"仿真器参数贴 F1.1.2 原判据：9 judge、R = 5（重复子集占 {base['rep_frac']:.0%}）、m = 5、{base['n_tasks']} task × 约 {base['items_per_task']} 题；"
        f"真值（×10⁻²）ev1 {tt['Jev1']:.2f}、μ² {tt['Jmu2']:.3f}、σ²_ε {tt['Jeps']:.2f}、σ²_η {tt['etaJ']:.2f}、σ²_ξ {tt['Jxi']:.2f}、份额 {T['Jshare']:.0%}、"
        f"人类 q̂ = 1 的题 {T['_desc']['P(q̂=1)']:.0%}（F1.1.2 gold：1.60、0.015、2.15、1.37、0.79、64%、75%）。"
        "judge 倾向 p = clip(0.5 + 3(z − 0.5))，大多为 0/1（温度 0），可加模型因截断不严格成立——这正好检验“按矩定义”的口径。",
        f"基线下各层相对偏差：" + "、".join(f"{LAB[k]} {rel(g0[k]):+.1f}%" for k in ("Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare"))
        + f"；覆盖率 " + "、".join(f"{LAB[k]} {g0[k]['cover']:.0%}" for k in ("Jev1", "Jeps", "etaJ", "Jxi", "tot", "Jshare")) + "。",
        f"题数少时覆盖略偏低（60 task：σ²_η {cov('n60', 'etaJ')}、σ²_ξ {cov('n60', 'Jxi')}；200 份的 MC 标准误约 1.5 pp）：percentile bootstrap 对右偏的方差分量在小样本下偏窄，"
        f"480 task 时回到 {cov('n480', 'etaJ')}、{cov('n480', 'Jxi')}。F1.1.2 的 M3–M5 只有 288–563 题（约 40–80 task 的量级），其 CI 应按偏窄读。",
        "<b>合并 10 个配置看系统性偏差</b>（<code>identifiability.pooled_coverage</code>，2026-10-14 按评审 I5 补）：单格 200 份的 MC 标准误约 1.5 pp，"
        "93%–97% 单看都正常；合并后每个量 2000 份、标准误约 0.5 pp：" + "、".join(
            f"{LAB[k]} {PC[k]['cover']:.1%}（z = {PC[k]['z']:+.1f}）" for k in K6)
        + f"。即名义 95%、实际约 93%，<b>系统性偏窄约 1.5–2 pp</b>，不只是小样本问题（n = 480 task 时 tot 仍是 {cov('n480', 'tot')}）。"
        f"ev1 固定口径合并后 σ²_ξ {PC['Jxi_fix']['cover']:.1%}、份额 {PC['Jshare_fix']['cover']:.1%}。",
        f"重跑 R：R = 2 时 ev1 仍无偏（{rel(G['R2']['Jev1']):+.1f}%），但 ev1 固定的口径下 σ²_ξ 覆盖率掉到 {cov('R2', 'Jxi_fix')}、份额 {cov('R2', 'Jshare_fix')}"
        f"（现估 {cov('R2', 'Jxi')}、{cov('R2', 'Jshare')}）。固定口径的偏窄并不随 R 增大消失：全部 10 个配置里 σ²_ξ 覆盖 {fixr('Jxi_fix')}、份额 {fixr('Jshare_fix')}"
        f"（现估 {fixr('Jxi')}、{fixr('Jshare')}）——重复判定子集只占约四分之一的题，ev1̂ 的抽样方差总是不可忽略。",
        f"人类票数 m：m = 2 时 h = q̂(1−q̂) 仍无偏，σ²_η 偏差 {rel(G['m2']['etaJ']):+.1f}%、覆盖 {cov('m2', 'etaJ')}；只是方差变大（RMSE ×100："
        f"m = 2 {100 * G['m2']['etaJ']['rmse']:.2f}、m = 5 {100 * g0['etaJ']['rmse']:.2f}、m = 9 {100 * G['m9']['etaJ']['rmse']:.2f}）。",
        "μ² 的簇稳健与普通口径在这里几乎没有差别（偏差都在 10⁻⁵ 量级）：judge × 版本内的项数大、μ 本身很小。"]))
    # ---------------- 2 命题 2
    C = R["cex"]
    S_.append(f"""<h2>2 命题 2：共享偏在 judge-only 数据下不可识别</h2>
<div class="prop"><b>命题 2.</b> (a) 只有 judge 数据（任意 J、任意 R）时，可识别的是 ev1_j、μ_j − μ_j′、σ²_ξ 与 K = mean_(j≠j′) Cov(p_j, p_j′)；
σ²_ξ 有 judge-only 估计 σ̂²_ξ,jo = mean_j Var(y_j) − K̂ − ev1̂（<code>identifiability.judge_only_xi</code>），与 F1.1.2 的 σ̂²_ε − σ̂²_η 只差 ddof 因子。
(b) σ²_η 不可识别：存在两个四层模型，judge 观测分布完全相同而 σ²_η 不同；识别集至少包含 [σ²_η(w=0), σ²_η(w=−1)] 这样一段区间
（无约束的 q ⟂ η 可加模型里是 [0, K]，但 q ∈ [0, 1] 的约束下 0 一端一般达不到）。
(c) 有人类参照时，在 A1、A2 下 σ²_η 可识别（命题 1(d)）；若 A2 的“题内票条件独立”不成立，但有两组互不重叠、抽样误差独立的人，
σ̂²_η,× = mean_(j≠j′) Cov(y_j − q̂₁, y_j′ − q̂₂)（<code>identifiability.cross_pool_eta</code>）不需要扣二项噪声即可识别 σ²_η。
无论哪种，σ²_η 都是<b>相对于所选人类总体</b>定义的：换一个总体（q₂ ≠ q₁），σ²_η 本身就变。</div>
<div class="pf"><b>证明.</b> (a) judge-only 数据的分布由 {{p_ij}} 的联合分布决定（A1）。y_j = p_j + e_j，令 s = mean_j p_j，则
Var(y_j) = Var(p_j) + ev1_j、Cov(y_j, y_j′) = Cov(p_j, p_j′)，mean_j Var(p_j) − K = mean_j Var(p_j − s)·J/(J−1)；
在可加模型下 p_j − s = ξ_j − ξ̄ + μ_j − μ̄，方差均值 = σ²_ξ(J−1)/J，故 σ²_ξ = mean Var(y_j) − K − ev1。
(b) <b>构造（模型内，主反例）</b>：取任一模型 M₀ = (q, {{p_j}})，把参照换成常数 q′ = E q（w = −1）。judge 倾向 {{p_j}} 不变，
judge 数据的分布不变；q′ 与一切独立、在 [0, 1] 内，p_j − q′ 的共同部分方差 σ²_η′ = Var(p̄) + A，而 σ²_η(M₀) = Var(p̄ − q) + A，
两者只在 2Cov(p̄, q) = Var(q) 时相等；基线下两者都为正（数值见下），都是四层模型的成员。一般地 q_w = (1−|w|)q + |w|·E q（w ∈ [−1, 0]）连续连接二者
（<code>eta_on_reference_path</code>，闭式 A + Var(p̄ − (1−|w|)q)，A = −mean_j Var(p_j − p̄)/(J−1)）。
<b>补充演示（模型外）</b>：q_w = (1−w)q + w·p̄（w ∈ [0, 1]）给出 σ²_η(w) = A + (1−w)²Var(p̄ − q)，w 大到一定程度后 &lt; 0
（w = 1 时 = A ≈ −σ²_ξ/J：judge 均值本身被当成参照），这些 w 已不满足 σ²_η ≥ 0，只说明“估计对象 σ²_η[q] 由参照定义”，不是模型内不可识别的证明
（2026-10-14 按评审 m1 更正：上一版把 w = 1 当主反例）。
可加模型 p = q + η + ξ 中 judge 只看到 s = q + η，Var(s) = K；q ⟂ η 而不约束 q 的取值时 (Var q, σ²_η) 可取 K 的任意分法；
但 σ²_η = 0 要求 q = s ∈ [0, 1]，而基线下 s 有 {100 * C['s_outside_01']:.0f}% 的题落在 [0, 1] 外，所以下端 0 达不到。
(c) 命题 1(d)。交叉形式：Cov(y_j − q̂₁, y_j′ − q̂₂) = Cov(p_j − q, p_j′ − q) + Cov(h̃₁, h̃₂) − Cov(p_j − q, h̃₂) − Cov(h̃₁, p_j′ − q)，
两组人的抽样误差独立且与 p 独立时后三项为 0，组内票是否条件独立无关紧要。∎</div>""")
    S_.append(figure(Fg["cex"], f"同一份 judge 数据（{base['n_tasks']} task；同一种子下 y、p̂ 逐位相同）配上 21 个不同的人类参照；"
                     "(b) 的 σ̂²_η 为每个 w 下 100 份数据（judge 与人类重新抽样）的均值 ± 1 sd。"))
    wi = C["w"].index(0.0)
    S_.append(ul([
        f"judge-only 统计量在 21 个参照下{'逐位相同' if C['judge_side_identical'] else '不完全相同（检查）'}：K = {100 * C['K'][0]:.2f}、σ̂²_ξ,jo = {100 * C['xi_jo'][0]:.2f}、"
        f"ev1̂ = {100 * C['ev1'][0]:.2f}（×10⁻²）。<b>模型内主反例</b>：真 σ²_η 在 w = −1 时 {100 * C['true_eta'][0]:.2f}、w = 0（原模型）{100 * C['true_eta'][wi]:.2f}，"
        f"两者都 ≥ 0、judge 数据完全相同，σ²_ξ 恒为 {100 * C['true_xi'][wi]:.2f}。"
        f"w > 0 一侧在 w ≥ {C.get('w_star') or float('nan'):.1f} 时 σ²_η &lt; 0（w = 1：{100 * C['true_eta'][-1]:+.2f}），已跑出四层模型，图中灰底标出，只作补充演示。",
        "有人类参照时 σ̂²_η 跟着真值走（红点贴黑线）：命题 1(d) 的估计量没有问题，问题在于“共享偏”这个量本身由参照定义。"
        "这就是线 A 需要代理信号的原因——零人工的体检只能看到 K 与 σ²_ξ，看不到 σ²_η。"]))
    S_.append(figure(Fg["K"], "实测 F1.1.2 主网格（9 judge 齐全、m ≥ 2 的项）：K = Var(q) + 2Cov(q, η) + σ²_η 的三块，人类参照下才分得开；"
                     "Var(q) = Var(q̂) − h̄，Cov(q, η) = Cov(ȳ, q̂) − Var(q)。"))
    S_.append(ul([f"原判据 K = {x100(S1['K|gold'])}，其中 σ²_η = {x100(S1['eta|gold'])}（{S1['eta|gold']['est'] / S1['K|gold']['est']:.0%}）；"
                  f"复合化 {x100(S1['K|M1'])} 中 σ²_η {S1['eta|M1']['est'] / S1['K|M1']['est']:.0%}；粗粒化 {S1['eta|M5']['est'] / S1['K|M5']['est']:.0%}。"
                  "judge 之间“一致”的部分里，绝大多数是它们共同跟对了人（Var q），只有一成多到三成是一起偏——单看 judge 一致性，两者混在一起。"]))
    # 稳健性
    s = lambda nm, k: SC[nm][k]
    S_.append("<h3>A1–A3 被破坏时</h3>" + figure(Fg["scen"], "每个情景 200 份数据（S0、S2–S5 每题另有 4 名第二组人）；点 = 偏差 ×100 ± 2 MC 标准误，上方数字 = CI 覆盖率。"
              "S2、S3 的真值按该情景的人类总体倾向 q 重算。"))
    S_.append(ul([
        f"<b>S1 重复子集非随机</b>（按 judge 抖动大小加权抽，违反 A3）：ev1 偏 {100 * s('S1 重复子集非随机', 'Jev1')['bias']:+.2f}、σ²_ε 偏 {100 * s('S1 重复子集非随机', 'Jeps')['bias']:+.2f}，"
        f"一比一转移；σ²_η（{100 * s('S1 重复子集非随机', 'etaJ')['bias']:+.3f}）与 tot（{100 * s('S1 重复子集非随机', 'tot')['bias']:+.3f}）不受影响。"
        "F1.1.2 的重复判定项不是主网格的随机子集（M3–M5 每 judge 只有 60–75 项），所以 F1.1.2 里 ① 与 ③b 的划分逐版本要按近似读，③a 与 tot 不受影响。",
        f"<b>S2 组内共同读偏</b>（同一组 5 人在一道题上共有一个偏移，违反 A2）：σ̂²_η 偏 {100 * s('S2 组内共同读偏', 'etaJ')['bias']:+.2f}（组内相关冒充共享偏），"
        f"跨组 σ̂²_η,× 偏 {100 * s('S2 组内共同读偏', 'eta_x')['bias']:+.3f}；第二组人复核的 rho1 = {100 * s('S2 组内共同读偏', 'rho1')['bias']:+.2f} 能把它看出来。",
        f"<b>S3 标注员宽严异质</b>（按批次交叉、每批固定 5 人、logit 宽严 sd 0.6）：σ̂²_η 偏 {100 * s('S3 标注员宽严异质', 'etaJ')['bias']:+.3f}、rho1 {100 * s('S3 标注员宽严异质', 'rho1')['bias']:+.3f}——"
        "<b>异质本身不造成偏差</b>（附注）。",
        f"<b>S4 参照人群自身偏离与 η 相关</b>（第一组人倾向 = q + 0.3η（潜分尺度），第二组人没有这一分量；纯统计情景——"
        "用户已确认标注员对 judge 输出全盲，它不对应已知流程，只用来看复核统计量对“第一组人的偏离与 judge 共享偏同向”有多敏感）："
        f"σ̂²_η 偏 {100 * s(S4, 'etaJ')['bias']:+.2f}、跨组 {100 * s(S4, 'eta_x')['bias']:+.2f}，rho1 只有 {100 * s(S4, 'rho1')['bias']:+.3f}："
        "ρ₁ ≈ wη 时 rho1 的期望 Var ρ₁ − Cov(ρ₁, η) ≈ −w(1−w)σ²_η，两项大半相消，<b>ρ₁ 对这一情景在结构上不敏感</b>；"
        f"敏感的是 η̂₂ − η̂₁ 与 ΔCov。0.3 是潜分尺度的值，经 κ = 3 放大与 [0, 1] 截断后，估计对象尺度上的有效强度只有 w_eff ≈ {w_eff:.2f}"
        f"（由零模型仿真里 η̂₁ / η̂₂ 的均值反推：w_eff = 1 − √(η̂₁/η̂₂)）；在这一弱情景下，η̂₂ − η̂₁ 落到零模型 95% 范围外的比例（检验力）为 {pw('eta2_minus_eta1'):.0%}，"
        f"ρ₁ 为 {pw('rho1'):.0%}。“复核几乎没有检验力”只限于这个强度，不是一般结论。",
        f"<b>S5 第二组人走神</b>（每票 15% 乱选）：σ̂²_η 不受影响，rho1 {100 * s('S5 第二组人走神', 'rho1')['bias']:+.3f}；第二组人的质量只进复核，不进主估计。"]))
    S_.append("<div class=\"pf\"><b>附注（更正 F1.1.2 第 4 节）.</b> 设题 i 的 m 名标注员各有倾向 π_a（随机分派自总体，E π_a = q）。条件于这 m 人，"
              "E[q̂(1−q̂)/(m−1) | π] − Var(q̂ | π) = s²_π/(m−1)（<code>leniency_overdeduction</code>），确实“多扣”；但这 m 人整组偏离 ρ = π̄ − q 的方差 E ρ² = σ²_π/m"
              " 恰好等于 E s²_π/(m−1)。相对总体倾向 q，E(q̂ − q)² = E Var(q̂|π) + E ρ² = E h，<b>扣除项无偏</b>。F1.1.2 说 σ²_ρ₁ 为负“因为标注员异质时多扣约 s²_p/(m(m−1))”，"
              "这一解释不成立（S3 与单测 <code>test_leniency_heterogeneity_does_not_bias_eta</code>）。</div>")
    S_.append("<h3>第二组人复核：实测与零模型</h3>" + figure(Fg["r100"], f"(a) 稳定性臂与主批次重合、9 judge 齐全的 {r100['n']['X_items']} 项，逐版本扣 μ̂_j；"
              "绿条 = 零模型（第一组人没有自身偏离）下同一统计量的 95% 范围：仿真按实测重合项的 k₁ 分布抽 436 项、第二组人数按实测 m₂ 分布，400 份。"
              "(b) 原判据，共享占比的两种算法，同一组 2000 次任务簇重抽。"))
    npx = lambda k: (pctxt(NP[k]) if k in NP else "零模型抽样值未落盘")
    S_.append("<div class=\"pf\"><b>哪些组间差别会进 η̂（2026-10-14 按评审 B1(a) 补的数学说明）.</b> "
              "记 ȳ = judge 面板均值、cov_k = Cov(ȳ, q̂_k)、vq_k = Var(q̂_k) − h̄_k（均在版本内去均值）。由 shared_item_var 的定义展开，"
              "η̂_k ≈ K − 2·cov_k + vq_k（K 为 judge 两两协方差均值，与参照无关），故 η̂₂ − η̂₁ ≈ (vq₂ − vq₁) + 2(cov₁ − cov₂)。"
              "若第二组人只是<b>整体</b>更松或更严，q₂ = q − c（c 为常数），则 Var(q₂) = Var(q)、Cov(p, q₂) = Cov(p, q)，按 judge 去均值（扣 μ̂_j）后"
              "c 只进 μ̂_j，<b>不进 η̂</b>；二项噪声扣除项 h̄ 对两组各自无偏，扣完不留差别。能进 η̂ 的只有与题相关的差别："
              "压缩（q₂ = a·q + b，a ≠ 1，进 vq 与 cov）、或与 judge 共享偏的协方差不同（只进 cov）。"
              "上一版把 η̂₂ &gt; η̂₁ 归因于“第二组人整体更严”，这在数学上不成立，予以撤回。</div>")
    S_.append(ul([
        f"代数恒等式：rho1 = σ̂²_η(第一组) − σ̂²_η,×（{x100(S1['rho1'])} 与 {x100(S1['eta1_minus_etax'])}，差别只来自 cross_table 用的项集与去均值口径）。"
        "所以 rho1 &lt; 0 的意思是：用第二组人当参照的一半（交叉乘积）比只用第一组人时的共享偏<b>更大</b>。",
        f"<b>ρ₁ 是边缘证据</b>（2026-10-14 按评审 I1 更正）：零模型（第一组人无自身偏离、两组同一总体）下 rho1 的 95% 范围 "
        f"[{100 * nul['rho1']['lo']:+.2f}, {100 * nul['rho1']['hi']:+.2f}]（均值 {100 * nul['rho1']['mean']:+.2f}），实测 {100 * S1['rho1']['est']:+.2f} 在{npx('rho1')}"
        f"（<code>identifiability.null_percentile</code>，{len(nul['rho1'].get('draws', []))} 份）；任务簇 CI {x100(S1['rho1'])} 也不含零模型均值。"
        "两种推断（基于设计的任务簇 bootstrap、按 gold 校准的模型仿真）宽度相近、结论一致：单看 ρ₁ 不足以下结论。"
        "上一版说“与零模型相容、不需要额外解释”“任务簇 CI 不含 0 不是设计意义上的显著”，两句撤回——任务簇 bootstrap 本来就是对题总体的基于设计的推断。",
        f"<b>η̂₂ − η̂₁ 拒绝零模型</b>：以第二组人为参照的 σ̂²_η = {x100(S1['eta2'])}，比第一组人 {x100(S1['eta1'])} 大 {x100(S1['eta2_minus_eta1'])}，"
        f"零模型 95% 范围 [{100 * nul['eta2_minus_eta1']['lo']:+.2f}, {100 * nul['eta2_minus_eta1']['hi']:+.2f}]，实测在{npx('eta2_minus_eta1')}"
        "（评审核对脚本 <code>Project/review/f34_check/check_null_cluster.py</code> 把“每批固定 5 人、各带宽严偏”加进零模型后范围略宽，实测仍在外）。"
        f"拆分：ΔVar = vq₂ − vq₁ = {x100(S1['dvq21'])}，2ΔCov = 2(cov₁ − cov₂) = 2 × {x100(S1['dcov12'])}（cov₁ − cov₂ 在{npx('dcov12')}）："
        "驱动项是 judge 均值与第一组人的协方差比与第二组人的大，不是两组的方差差。"
        f"两组满足率差 {100 * S1['mean_gap']['est']:.1f} [{100 * S1['mean_gap']['ci'][0]:.1f}, {100 * S1['mean_gap']['ci'][1]:.1f}] pp 按上面的说明不进 η̂。",
        f"σ̂²_ρ₁ = Var̂(q̂₁) − Cov(q̂₁, q̂₂) = {x100(S1['s2rho1'])}（{npx('s2rho1')}）、σ̂²_ρ₂ = {x100(S1['s2rho2'])}"
        f"（零模型 [{100 * nul['s2rho1']['lo']:+.2f}, {100 * nul['s2rho1']['hi']:+.2f}]）。"
        "<b>联合判读</b>：ρ₁、σ̂²_ρ₁、η̂₂ − η̂₁、ΔCov 放在同一个零模型下，后三者在零分布外或边缘，"
        "所以“两组人都是同一标注员总体的无偏样本”这一零模型不成立；两组人在与 judge 共享偏的协方差上不同。",
        f"<b>第三组人（<a href=\"{F23}\">F2.3</a>，2026-10-14 回收）定位了差别在哪一组</b>：同一批 {n118.get('n_X3', '—')} 个 gold 项、"
        f"三组互不重叠的人当参照，σ̂²_η = {e118('x_eta1|x3')}（第一组 G1–G8）/ {e118('x_eta2|x3')}（第二组 稳定性臂）/ {e118('x_eta3|x3')}（第三组 G9/G10 gold）×10⁻²；"
        f"η̂₂ − η̂₁ = {e118('x_d21|x3')}（限定同一批项仍在 → 选题效应不足以解释）、η̂₃ − η̂₁ = {e118('x_d31|x3')}、η̂₃ − η̂₂ = {e118('x_d32|x3')}（不显著）。"
        f"协方差通道：cov₁ − cov₂ = {e118('x_dcov12|x3')}（CI 不含 0），cov₁ − cov₃ = {e118('x_dcov13|x3')}（≈ 0）——"
        "与 judge 的协方差上第三组人复现了第一组，与另两组不同的是第二组（稳定性臂；其设计也不同：同人连标 gold 与改写、按共识强度分层选题、每项 2–5 人，"
        "目前分不开是设计还是人群）。η̂₃ 高于 η̂₁ 主要来自第三组 q 的方差更大。<b>读作“人群判读风格差异”</b>。",
        "<b>结论</b>：σ̂²_η 依赖参照人群；三组里以 G1–G8 为参照时最小，<b>以 G1–G8 为参照时 σ̂²_η 可能偏低</b>。"
        "但上一版“σ̂²_η 只是下界、真值只会更大”撤回：哪一组更接近“标注员总体”，三组数据定不了。"
        "方向性结论不变：换任何一组不重叠的人当参照，共享偏都不降反升，这一块记在 judge 头上。"
        "（用户已确认标注员对 judge 输出全盲，本报告不使用“人参考了 judge”一类解释。）"]))
    L_ = R["load"]
    S_.append("<h3>逐 judge 的共享份额（F1.1.2 第 8 节）</h3>" + figure(Fg["load"], f"S6：λ_j ∈ [0.5, 1.5] 等距，{L_['nrep']} 份数据，均值 ± 1 sd。"))
    S_.append(ul([
        "面板 σ²_η = mean_(j≠j′) λ_jλ_j′σ² 是交叉平均；把它除以单个 judge 的总误差（F1.1.2 第 8 节）等于假设 λ_j 都相同。"
        f"载荷不等时这一口径把趋势画反了：真值随 λ 增大（{100 * L_['true'][0]:.0f}% → {100 * L_['true'][-1]:.0f}%），面板口径随 λ 减小"
        f"（{100 * L_['panel_mean'][0]:.0f}% → {100 * L_['panel_mean'][-1]:.0f}%），因为载荷大的 judge 总误差也大。单因子三元组"
        f"λ̂_j²σ² = median C_jk C_jl / C_kl（<code>one_factor_shared</code>）贴近真值（{100 * L_['own_mean'][0]:.0f}% → {100 * L_['own_mean'][-1]:.0f}%）。",
        "实测（原判据，(b) 图）：" + "；".join(f"{md} 面板 {pc(S1[f'shpanel|{r}'])} → 自己 {pc(S1[f'shown|{r}'])}" for r, md in enumerate(r100["rep"])) + "。"
        f"gpt-6-astra 的配对差 {100 * S1['shdiff|0']['est']:+.0f} [{100 * S1['shdiff|0']['ci'][0]:+.0f}, {100 * S1['shdiff|0']['ci'][1]:+.0f}] pp，opus-5 {100 * S1['shdiff|1']['est']:+.0f} "
        f"[{100 * S1['shdiff|1']['ci'][0]:+.0f}, {100 * S1['shdiff|1']['ci'][1]:+.0f}] pp。F1.1.2 “总误差越小，共享比例越高（四家单调）”是等载荷假设的产物，"
        "按逐个载荷算后四家都在三到五成、排序不再单调。逐 judge 份额应改用单因子口径。"]))
    # ---------------- 3 命题 3
    fM = lambda tau, mode, k, d="实测 M1 人数分布": fid[(d, tau)][mode][k]
    dP, dT = DP, DT
    has_dT = (dT, 0.01) in fid
    S_.append(f"""<h2>3 命题 3：跟随系数 β 的可识别条件</h2>
<div class="prop"><b>命题 3.</b> 单元 u：δ̂_H = δ_H + u_H，δ̂_J = βδ_H + ω + e_J，δ_H、ω、u_H、e_J 两两不相关，Var e_J 已知（judge 重跑）。记
C = Cov(δ̂_J, δ̂_H)、V_H = Var(δ̂_H)、V_J* = Var(δ̂_J) − E Var e_J、τ² = Var δ_H、σ²_H = E Var u_H。以下 (a)(b) 均指<b>仅用二阶矩</b>时
（2026-10-14 按评审 m2 限定）：
(a) 仅用二阶矩时，β 点识别 ⇔ τ² > 0 且 σ²_H 可识别；此时 β = C/(V_H − σ²_H)。同人配对设计里 σ²_H 由单元内离散度识别：E[ss_u/df_u] = σ²_d(u)，需要 n_u ≥ 2。
（充分性一般成立；必要性只在二阶矩意义下成立——δ_H 非正态时 Reiersøl（1950）、Geary 类高阶矩方法在不知道 σ²_H 时也能识别 β。
本项目 δ_H 是二值差的均值，高阶矩不可靠，故只用二阶矩。）
(b) 不知道 σ²_H 时 β 部分识别：C > 0 ⇒ β ∈ [C/V_H, V_J*/C]（Frisch 区间，<code>frisch_bounds</code>）。两端点在二阶矩层面可达，
条件是 σ²_H 在 [0, V_H − C²/V_J*] 内取值（下端点对应 σ²_H = 0，上端点对应 σ²_ω = 0）。Frisch 区间不需要 σ²_H，所以<b>不需要丢掉 n_u = 1 的单元</b>。
(c) 一致性：τ² = V_H − σ²_H 必须 ≥ C²/V_J*（否则 Var ω &lt; 0）。所以 D = V_H − σ̂²_H 显著小于 C²/V_J*（不只是小于 0）就说明 σ̂²_H 高估或模型不成立。
(d) D 的 CI 含 0 时，任何对所有 (C, D) 都有正确覆盖的 β 置信集必须以正概率无界（Gleser & Hwang 1987）；Fieller 集（<code>fieller_set</code>）是一个这样的集，
在“分母 CI > 0 的重抽”上取 β 的百分位区间则不是。β 的符号由 C = βτ² 的符号决定，直接用 C 的 CI 判。
(e) 94 的合并口径 σ̂²_H(u) = s²_pool/n_u 额外要求 σ²_d(u) 与 n_u 无关；不成立时用不合并口径（只用 n_u ≥ 2 的单元、σ̂²_H(u) = ss_u/(df_u n_u)，
<code>fidelity_noise(mode="unpooled")</code>），它对每个单元各自无偏，<b>代价是估计对象换成了 n_u ≥ 2 的单元</b>。</div>
<div class="pf"><b>证明.</b> 由不相关性 C = βτ²、V_H = τ² + σ²_H、V_J* = β²τ² + σ²_ω。(a) 二阶矩给出三个方程四个未知数 (β, τ², σ²_H, σ²_ω)，σ²_H 已知则解出 τ² 与 β；τ² = 0 时 C = 0，β 任意。
(b) σ²_H ≥ 0 ⇒ τ² ≤ V_H ⇒ |β| ≥ |C|/V_H；σ²_ω ≥ 0 ⇒ β²τ² ≤ V_J* ⇒ |β| ≤ V_J*/|C|；σ²_H = 0 或 σ²_ω = 0 时分别取到端点，后者等价于 σ²_H = V_H − C²/V_J*。
(c) 同 (b) 第二个不等式改写为 τ² ≥ C²/V_J*。(d) β = C/D 在 D = 0 处不连续，Gleser–Hwang 定理直接适用。
(e) 合并估计的期望是 Σ df_u σ²_d(u) / Σ df_u，权重只落在 n_u ≥ 2 的单元上，却被除以全部单元的 n_u 用来扣 n_u = 1 单元的噪声；
σ²_d 在 n_u = 1 与 n_u ≥ 2 的单元间不同，扣除就有偏。∎</div>""")
    S_.append(figure(Fg["fid"], f"保真单元仿真：真 β = 0.5，208 个单元；“实测 M1 人数分布”= 两波时 94 M1 的 n_u（1–5 人：86/80/31/7/4；仿真参数固定，第 3 波后实测已几乎全部 ≥ 2 人），“每单元 4 人”为对照设计；"
                     f"红色情景让 σ²_d 随 n_u 变（持续性参数 a = {PERSIST[0]} / {PERSIST[1]}：以概率 a 令 Mk 标注等于本人 gold，使 σ²_d 贴近 94 实测 0.105 / 0.20；"
                     "这只是一种生成机制，实测上没有“照抄”证据，见第 4 节）"
                     + ("；紫色情景为另一种机制：1 人单元本来不动（τ² = 0），σ²_d 不随 n_u 变" if has_dT else "")
                     + f"。每点 {R['fid']['nrep']} 份 × B = {R['fid']['b']}（单元重抽）。实线 = 合并口径，虚线 = 不合并。"))
    tb = [
        f"<b>τ² 小时 β 本来就识别不了</b>：即使设计正确（蓝），τ² = 0.01 时只有 {fM(0.01, 'pooled', 'ident_rate'):.0%} 的数据集分母 CI 下限 > 0，τ² = 0.04 也只有 "
        f"{fM(0.04, 'pooled', 'ident_rate'):.0%}；每单元 4 人（绿）时分别为 {fM(0.01, 'pooled', 'ident_rate', '每单元 4 人'):.0%}、{fM(0.04, 'pooled', 'ident_rate', '每单元 4 人'):.0%}。"
        f"实测的 τ² 下界 C²/V_J*（= D − 一致性量，94 主口径）M1 {a1['by_mode']['unpooled']['denom'] - a1['by_mode']['unpooled']['cons']:.3f}、"
        f"M2 {a2['by_mode']['unpooled']['denom'] - a2['by_mode']['unpooled']['cons']:.3f}——正落在这一段。",
        f"<b>筛过“可识别”的 β̂ 偏向 0</b>：τ² = 0.01、M1 人数分布下，被判可识别的数据集 β̂ 中位数 {fM(0.01, 'pooled', 'beta_med_ident'):.2f}（真值 0.5）："
        "分母 CI 下限 > 0 这一筛选挑中的是分母偶然偏大的样本。不可识别规则防止了报无穷大的 β，但通过筛选的点估计本身也有选择偏差，应与 Frisch 区间一起报。",
        f"<b>σ²_d 随 n_u 变时</b>（红）：合并口径分母偏 {100 * fM(0.01, 'pooled', 'denom_bias', dP):+.1f} ×10⁻²，几乎永远“不可识别”，"
        f"一致性检验拒绝率 {fM(0.0, 'pooled', 'cons_reject', dP):.0%}，Fieller 集覆盖率掉到 {fM(0.01, 'pooled', 'fieller_cover', dP):.0%}；"
        f"不合并口径无偏（{100 * fM(0.01, 'unpooled', 'denom_bias', dP):+.2f}）、Fieller 覆盖 {fM(0.01, 'unpooled', 'fieller_cover', dP):.0%}。"]
    if has_dT:
        tb.append(f"<b>1 人单元本来不动时</b>（紫，评审 I2 要求的对照）：合并口径分母偏 {100 * fM(0.01, 'pooled', 'denom_bias', dT):+.2f}、"
                  f"不合并口径（对 n_u ≥ 2 单元的 τ²）偏 {100 * fM(0.01, 'unpooled', 'denom_bias', dT):+.2f} ×10⁻²；"
                  "此时 σ²_d 不随 n_u 变、合并口径并不多扣，但合并前提检验仍会报 gap > 0：gap 用 n_u ≥ 2 单元的 τ̂² 去扣 1 人单元，"
                  "1 人单元的 τ² 为 0 时 gap 的期望恰为 τ²。两种机制在 gap 上分不开，所以实测 gap > 0 不能指认机制。")
    tb.append(f"<b>Frisch 区间</b>（bootstrap 外端点）在所有情景下覆盖真 β ≥ {min(r[m]['frisch_ci'] for r in R['fid']['rows'] for m in ('pooled', 'unpooled')):.0%}，"
              "不受合并口径影响（它根本不用 σ̂²_H）；不合并口径的 Fieller 集覆盖 "
              f"{min(r['unpooled']['fieller_cover'] for r in R['fid']['rows']):.0%}–{max(r['unpooled']['fieller_cover'] for r in R['fid']['rows']):.0%}，同样可用。"
              "Frisch 只对 σ²_H 的估计错误稳健，对 ω ⟂ δ_H 的模型错误并不稳健（本仿真固定 β = 0.5、ω ⟂ δ_H，没有试 ω 与 δ_H 相关的设定）。"
              "上一版“Frisch 是唯一稳健的报告方式”撤回。")
    S_.append(ul(tb))
    # ---------------- 4 实测 94（数字一律引 94 的 json，评审 m3）
    rows94 = []
    for mk, e in (("M1", a1), ("M2", a2)):
        rows94.append([mk, "Frisch：全部单元（主读）", e["n_unit"], "—", "—", "—", f"[{e['frisch_lo_all']:.2f}, {e['frisch_hi_all']:.2f}]",
                       f"[{e['ci']['frisch_lo_all'][0]:.2f}, {e['ci']['frisch_hi_all'][1]:.2f}]", f"C ×10⁻² {100 * e['cov_all']:+.2f} [{c94(e, 'cov_all')}]"])
        for mode, lab in (("pooled", "合并（旧口径）"), ("unpooled", "不合并（主口径，n_u ≥ 2）")):
            b_ = e["by_mode"][mode]
            rows94.append(["", lab, b_["n_unit"], f"{100 * b_['denom']:+.2f} [{c94(e, f'denom|{mode}')}]", f"{100 * b_['cons']:+.2f} [{c94(e, f'cons|{mode}')}]",
                           "是" if e["identifiable_by_mode"][mode] else "否", f"[{b_['frisch_lo']:.2f}, {b_['frisch_hi']:.2f}]",
                           f"[{e['ci'][f'frisch_lo|{mode}'][0]:.2f}, {e['ci'][f'frisch_hi|{mode}'][1]:.2f}]",
                           f"{fs_str(e['fieller'][mode])}；∩ 符号 {pcs_str(e['fieller_sign'][mode])}"])
    S_.append("<h2>4 实测：94 在 M1 / M2 上</h2>" + figure(Fg["r94"], f"数字来自 <code>results/analysis/{F94J.name}</code>"
              f"（94 自己的任务簇 bootstrap，B = {json.loads(F94J.read_text('utf-8'))['meta']['boot']}）；本脚本 real94 的同口径重抽只留档不引用（评审 m3：两套重抽种子不同，"
              "M2 主口径 C 的 CI 下限一套略低于 0、一套略高于 0）。") + table(
        ["算子", "口径 / 单元集合", "单元", "分母 D ×10⁻²", "一致性 D − C²/V_J* ×10⁻²", "可识别", "Frisch 区间", "Frisch 外端点 CI", "Fieller 95% 集（∩ C 的符号）"], rows94))
    S_.append(ul(real94_bullets(a1, a2, M2s, cvr1, c94, fs_str, pcs_str)))
    if R127:
        S_.append(m127.tech_rm08(R127, m98))
    # ---------------- 5 口径问题与修正
    S_.append("<h2>5 发现的口径问题与修正建议</h2>"
              "<p><b>落地状态</b>：第 1–7 项已由 develop agent（D3 口径修正，2026-10-13）改进 "
              "<code>experiments/analysis/94_fidelity.py</code> 与 <code>100_four_layer.py</code>"
              "（工单 <code>openspec/changes/contribution-upgrade/d3-tasks.md</code>）；第 4、5 项的解读与第 10–12 项由 "
              f"{REVTAG}（2026-10-14，工单 <code>review-fix-f34.md</code>）按 F3.4 评审再次更正。</p>"
              + table(["#", "位置", "问题", "影响", "修正（函数与证据在本线；落地在 94 / 100）"], [
        ["1", "94 δ̂_H 噪声", "合并 s²_pool 的前提在 M1 上被拒绝", "M1 分母偏负",
         "fidelity_noise(mode=\"unpooled\")；同时报一致性 D − C²/V_J*；注明估计对象变为 n_u ≥ 2 的单元"],
        ["2", "94 β 区间", "分母 CI 含 0 时给条件百分位区间", "区间不是有效 CI", "报 frisch_bounds（全部单元）与 fieller_set；符号用 C 的 CI"],
        ["3", "94 不可识别规则", "通过筛选的 β̂ 偏向 0（选择偏差）", "τ² 小时点估计系统性偏低", "点估计与 Frisch 区间同报"],
        ["4", "F1.1.2 第 4 节", "rho1 &lt; 0 归因于标注员异质多扣", "解释错误（异质不致偏）；rho1 ≡ η̂₁ − η̂ₓ；对零模型是边缘证据",
         "删去该解释；报 η̂₁、η̂ₓ、η̂₂、ΔVar/ΔCov 与零模型百分位"],
        ["5", "F1.1.2 第 4 节", "η̂₂ &gt; η̂₁ 被归因于“第二组人整体更严”，并据此称 σ̂²_η 为下界", "均匀平移不进 η̂，机制句不成立；“下界”无依据",
         "改为“依赖参照人群；F2.3 三组人中以 G1–G8 为参照时最小，可能偏低”"],
        ["6", "F1.1.2 第 8 节", "逐 judge 共享占比借用面板 σ²_η（等载荷假设）", "四家“单调”是假设的产物", "one_factor_shared（CI 只反映题抽样）"],
        ["7", "F1.1.2 CI", "ev1 在重抽中固定", "ε、ξ、份额的 CI 偏窄（各配置约 5 pp）", "ev1 在每次重抽里现估（estimate 的缺省）"],
        ["8", "F1.1.2 ① / ③b", "重复判定项不是主网格的随机子集", "ev1 与 σ²_ξ 的划分有偏，σ²_η、tot 不受影响", "头条改用 σ²_η/tot 或 σ²_η/(tot − μ²)"],
        ["9", "F1.1.2 tot", "max(μ̂², 0) 截断", "上偏 ≤ s²/n，实测可忽略", "total_error_unbiased"],
        ["10", "94 / 本报告第 4 节", "“1 人单元照抄自己”", "无直接证据，与重测基线检验相悖", "撤回；写“原因未定”；加 1 人单元不动的仿真对照"],
        ["11", "本报告第 1 节", "覆盖率“接近 95%”", "合并 10 配置后系统性偏窄 1.5–2 pp", "pooled_coverage；写“名义 95%、实际约 93%”"],
        ["12", "本报告命题 2", "主反例 w = 1 跑出四层模型", "只证明估计对象依赖参照", "主反例改 w = −1；识别集不写 [0, K]"]]))
    S_.append(ul(["其余估计量（ev1、μ²、σ²_ε、σ²_η、σ²_ξ、tot）在其数据条件下无偏，仿真未发现 F1.1.2 的数值本身需要更正；需要更正的是 CI 口径与两处解释。",
                  "μ² 的簇稳健口径（grouped_mu2 带 task 簇）与普通口径在实测上也几乎一致：" + "；".join(
                      f"{v} {100 * S1[f'mu2|{v}']['est']:.3f} vs {100 * S1[f'mu2_cl|{v}']['est']:.3f}" for v in ("gold", "M1", "M5")) + "（×10⁻²）。"]))
    # ---------------- 6 产出
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本 / 模块", "内容", "产出"], [
        ["<code>lib/identifiability.py</code>", "仿真器、估计管线（调用 formulas）、命题 2 / 3 的新公式", "单测 <code>tests/test_identifiability.py</code>"],
        ["<code>experiments/analysis/104_identifiability_sim.py --stage compute</code>", "仿真（9 进程，分片断点续跑）+ 实测诊断",
         f"<code>{src.relative_to(ROOT)}</code>；分片 <code>results/analysis/104_shards/</code>"],
        ["<code>… --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/104b_identifiability_plain.py</code>", "人话版（只读 json）", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["输入（只读）", "94 与 98/100 的装载函数", "稳定性臂已回收各波、G1–G8、stability_t0、noisefloor_t0"]]))
    S_.append(f"<p class=\"meta\">运行：{R['meta']['generated_at']}，{R['meta']['runtime_sec']:.0f}s；种子 {R['meta']['seed']}；真值用 {R['meta']['truth_tasks']:,} 个 task 的大样本矩。</p>")
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.4 四层分解可识别性</title><style>{m98.CSS}.prop{{background:var(--card);border-left:4px solid var(--accent);'
           f'padding:8px 16px;margin:12px 0}}.pf{{border-left:2px solid var(--line);padding:2px 14px;margin:6px 0 14px}}</style></head>'
           f'<body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--quick", action="store_true", help="调试：小规模；产出 104_identifiability_quick.json")
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    src = OUT_D / ("104_identifiability_quick.json" if a.quick else "104_identifiability.json")
    if a.stage == "compute":
        stage_compute(a.quick)
    else:
        stage_report(src, Path(a.out))


if __name__ == "__main__":
    main()
