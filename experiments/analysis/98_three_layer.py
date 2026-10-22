#!/usr/bin/env python3
"""F1.1.1 三层模型在现有数据上的检验（--stage compute：装载 + 联合任务簇 bootstrap；--stage report：作图 + html）。

撰写者：develop agent（主 session 派发）　时间：2026-10-10 16:25

模型（论文 §3，本文；用户已确认）
    y ~ Bernoulli(p_j(u_v))                       ① 抽样噪声
    p_j(u_v) = q(u_v) + μ_{j,v} + ε_j(u_v)        ② judge j 在版本 v 上的系统性偏差   ③ 逐项偏差（版本内均值 0）
    E[(y − q)²] = E[p(1−p)] + μ² + σ²_ε           三层在同一项集上的可加分解（第 5 节总览）
    q̂ = 5 人中判"满足"的比例，"无法判定"不计入（m = 实际二值人数）。

数据
    人类  876 旧批 `results/human/rubric_sensitivity_876_final.jsonl` + 正式批 96 合并件（每组最新解析件，
          自动发现；2026-10-10 为 G1–G6+G8，tag g1-6_8；2026-10-12 G7 入库后为 G1–G8，tag g1g8）。无严格多数项已按 96 口径剔除。
    judge 单次：主网格 `results/judge/<slug>/results.jsonl`，面板 `grid.panel("v1.2")` 9 个。
    judge 重复（R≈5，t=0）：noisefloor_t0（gold+M1–M5）、stability_t0（gold/M1/M2；其 M0 正在补跑，本版不用）、
          m0_t0（M0）。同一 judge × item 在两个臂都有时合并全部判定（同 prompt、同温度，均为独立调用）。
          读法 `io.draws_by_item(..., drop_ca=True)`，只留 R ≥ 2。
公式全部调 lib（不在本脚本里重写）
    ① `formulas.bernoulli_var_unbiased`、`stats.discordance`（θ）、`stats.cross_discordance`
    ② `formulas.judge_bias`　③ `formulas.item_deviation_var`　④ `formulas.majority_agreement` /
    `agreement_decomposition` / `agreement_human_noise_term`（先验 `beta_binomial_fit`）
    ⑤ `formulas.squared_mean_unbiased`　CI：`stats.joint_cluster_bootstrap` + `percentile_ci`
    簇 = task（`ids.task_id_of`），B = 2000，seed 固定；差值（Mk − gold）在同一组重抽上逐次相减。
产出
    results/analysis/98_three_layer_<tag>.json            compute（全部点估计与 CI）
    Project/experiment_reports/2026-10-10-F1.1.1-三层模型-技术版.html  report
用法（工作区根目录）
    .venv/bin/python experiments/analysis/98_three_layer.py --stage compute   （约 5 分钟）
    .venv/bin/python experiments/analysis/98_three_layer.py --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, grid, ids, io as libio, labels as lib, stats as S  # noqa: E402

H876 = REPO / "results/human/rubric_sensitivity_876_final.jsonl"
LABEL_D = REPO / "data/human_labels"
JUDGE_D = REPO / "results/judge"
OUT_D = REPO / "results/analysis"
F94 = libio.latest_fidelity_json(OUT_D)            # 94 覆盖波次最多的一份（2026-10-16 起不写死 _w12）
M0_CHECK = ROOT / "data/m0_stab_check_result_1010.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F1.1.1-三层模型-技术版.html"
AUTHOR = "develop agent（主 session 派发）"
PANEL = "v1.2"
B = 2000
SEED = 20261010
VERS = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]      # 层①（M0 无人类标注，只进层①）
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]              # 有人类标注的版本
MK = HV[1:]
#: 重复判定臂 → 本版取用的版本（stability_t0 的 M0 正在 tmux stability_t0_m0 补跑，本版不用）
ARMS = {"noisefloor_t0": set(HV), "stability_t0": {"gold", "M1", "M2"}, "m0_t0": {"M0"}}


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vname(m: str) -> str:
    return "gold" if m == "base" else m


# ================================================================ 装载
def load_human(m96) -> tuple[pd.DataFrame, dict]:
    """876 旧批 + 96 合并件 → 每项一行：k（满足数）、m（二值人数）、q̂、n_agree、终标。"""
    files = libio.latest_batch_files(LABEL_D)
    tag = m96.tag_of(list(files))
    merged = m96.out_paths(tag)["main"]
    rows = []
    for src, path in (("876", H876), ("batch4k", merged)):
        for r in libio.iter_jsonl(path):
            L = [a["判定"] for a in r["annotations"]]
            k, m = L.count(lib.ZH_MET), L.count(lib.ZH_MET) + L.count(lib.ZH_UNMET)
            rows.append({"item_id": r["item_id"], "src": "876" if src == "876" else f"G{r['batch'] - 100}",
                         "version": vname(r["mutation"]), "variant": r["variant"], "k": k, "m": m,
                         "q": k / m if m else np.nan, "n_agree": int(r["n_agree"]), "final": r["final_label"],
                         "task": ids.task_id_of(r["item_id"])})
    H = pd.DataFrame(rows)
    assert H["item_id"].is_unique
    info = {"tag": tag, "merged_file": str(merged.relative_to(ROOT)), "groups": list(files),
            "n_raw": len(H), "drop_m_lt_1": int((H["m"] < 1).sum()), "drop_q_half": int((H["q"] == 0.5).sum())}
    H = H[(H["m"] >= 1) & (H["q"] != 0.5)].reset_index(drop=True)
    info |= {"n": len(H), "by_src": dict(Counter(H["src"])), "by_version": dict(Counter(H["version"])),
             "n_task": int(H["task"].nunique()), "m_dist": dict(Counter(H["m"].astype(int)))}
    return H, info


def load_single(H: pd.DataFrame, models: list) -> tuple[pd.DataFrame, dict]:
    """主网格单次判定（percriterion_cot_zh_v1 / t=0 / k=1）× 人类项 → 长表。"""
    keep, rows, cov = set(H["item_id"]), [], {}
    hi = H.set_index("item_id")
    for md in models:
        v = libio.load_judge_verdicts(JUDGE_D / ids.model_slug(md) / "results.jsonl", keep=keep,
                                      drop_ca=True, on_error="skip")
        cov[md] = len(v)
        rows += [{"model": md, "item_id": i, "y": 1.0 if x == "MET" else 0.0} for i, x in v.items()]
    J = pd.DataFrame(rows).join(hi, on="item_id")
    ok = F.majority_agreement(J["y"].to_numpy(), J["q"].to_numpy()) == \
        ((J["y"] == 1) == (J["final"] == lib.ZH_MET)).to_numpy(float)
    assert ok.all(), "majority_agreement 与 1{y = 终标} 不一致"
    return J, cov


def load_repeated(H: pd.DataFrame, models: list) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """重复判定臂 → (每 judge × item 一行的 p̂/R/θ 表, 跨臂重叠项的稳定性检验表, 元信息)。"""
    fails = {k for k, v in json.loads(M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}
    per, info = {}, {"arms": {}, "m0_check_fail": sorted(fails), "m0_fail_hit": []}
    for arm, vs in ARMS.items():
        info["arms"][arm] = {}
        for md in models:
            p = JUDGE_D / arm / ids.model_slug(md) / "results.jsonl"
            d = libio.draws_by_item(p, drop_ca=True, on_error="skip") if p.exists() else {}
            n_use = 0
            for i, dr in d.items():
                v = ids.variant_type_of(i)
                if v not in vs:
                    continue
                if ids.criterion_id_of(i) in fails:
                    info["m0_fail_hit"].append(i)
                    continue
                per.setdefault((md, i), {})[arm] = dr
                n_use += 1
            info["arms"][arm][md] = n_use
    hq = H.set_index("item_id")
    rows, cross = [], []
    for (md, i), by in per.items():
        draws = [x for dr in by.values() for x in dr]
        if len(draws) < 2:
            continue
        ph, R = F.propensity(draws)
        h = hq.loc[i] if i in hq.index else None
        rows.append({"model": md, "item_id": i, "version": ids.variant_type_of(i), "task": ids.task_id_of(i),
                     "R": R, "p": ph, "theta": S.discordance(draws), "arms": "+".join(sorted(by)),
                     "q": h["q"] if h is not None else np.nan, "m": h["m"] if h is not None else np.nan,
                     "n_agree": h["n_agree"] if h is not None else np.nan,
                     "src": h["src"] if h is not None else None})
        if len(by) == 2:
            a, b_ = by.values()
            iv = F.invariance_violation(a, b_)
            if iv is not None:
                cross.append({"model": md, "item_id": i, "version": ids.variant_type_of(i),
                              "task": ids.task_id_of(i), "iv": iv,
                              "d_cross": S.cross_discordance(a, b_),
                              "theta_within": (S.discordance(a) + S.discordance(b_)) / 2})
    RP = pd.DataFrame(rows)
    RP["v1"] = F.bernoulli_var_unbiased(RP["p"].to_numpy(), RP["R"].to_numpy())
    info["R_dist"] = {str(k): int(v) for k, v in Counter(RP["R"]).items()}
    info["n_rows"] = len(RP)
    info["n_items_by_version"] = {v: int(RP.loc[RP["version"] == v, "item_id"].nunique()) for v in VERS}
    info["n_items_with_human_by_version"] = {v: int(RP.loc[(RP["version"] == v) & RP["q"].notna(), "item_id"].nunique())
                                             for v in VERS}
    return RP, pd.DataFrame(cross), info


# ================================================================ 统计量（每张表一个向量函数）
def grouper(codes: np.ndarray, n_codes: int):
    """行级组码 → f(idx) 返回 n_codes 个行下标数组（重抽下标里的重复行保留）。"""
    def f(idx):
        c = codes[idx]
        o = np.argsort(c, kind="stable")
        cuts = np.searchsorted(c[o], np.arange(n_codes + 1))
        return [idx[o[cuts[g]:cuts[g + 1]]] for g in range(n_codes)]
    return f


class Spec:
    """一张表上的一组具名统计量；`fn(idx)` 返回按 `names` 排列的向量。"""

    def __init__(self, names, fn):
        self.names, self.fn = list(names), fn


def spec_noise(RP: pd.DataFrame, models: list) -> Spec:
    """层①：逐版本池化 9 judge 的单次判定噪声方差 p(1−p) 的无偏估计均值、θ 均值、非退化占比；逐 judge × 版本噪声。"""
    vi = RP["version"].map({v: k for k, v in enumerate(VERS)}).to_numpy()
    mi = RP["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    v1, th, nd = RP["v1"].to_numpy(), RP["theta"].to_numpy(), ((RP["p"] > 0) & (RP["p"] < 1)).to_numpy(float)
    gv, gmv = grouper(vi, len(VERS)), grouper(mi * len(VERS) + vi, len(models) * len(VERS))
    names = ([f"v1|{v}" for v in VERS] + [f"theta|{v}" for v in VERS] + [f"nondeg|{v}" for v in VERS]
             + [f"v1|{m}|{v}" for m in models for v in VERS])

    def fn(idx):
        G = gv(idx)
        out = [v1[g].mean() if len(g) else np.nan for g in G] + [th[g].mean() if len(g) else np.nan for g in G] \
            + [nd[g].mean() if len(g) else np.nan for g in G]
        out += [v1[g].mean() if len(g) else np.nan for g in gmv(idx)]
        return np.array(out)
    return Spec(names, fn)


def spec_cross(CR: pd.DataFrame) -> Spec:
    """层① 的真检验：同 judge × item 在两个独立臂上的 V̂（`formulas.invariance_violation`）均值，伯努利+平稳时期望 0。"""
    vs = sorted(CR["version"].unique())
    vi = CR["version"].map({v: k for k, v in enumerate(vs)}).to_numpy()
    iv, dc, tw = CR["iv"].to_numpy(), CR["d_cross"].to_numpy(), CR["theta_within"].to_numpy()
    gv = grouper(vi, len(vs))
    names = ["iv|all", "dcross|all", "thw|all"] + [f"iv|{v}" for v in vs]

    def fn(idx):
        return np.array([iv[idx].mean(), dc[idx].mean(), tw[idx].mean()]
                        + [iv[g].mean() if len(g) else np.nan for g in gv(idx)])
    return Spec(names, fn)


def spec_bias(J: pd.DataFrame, models: list, tag: str = "") -> Spec:
    """层②：μ̂_{j,v} = judge_bias(y, q̂)；面板 = 9 judge 等权平均；Δμ = Mk − gold（同一重抽上相减）。"""
    vi = J["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    y, q = J["y"].to_numpy(), J["q"].to_numpy()
    gmv = grouper(mi * len(HV) + vi, len(models) * len(HV))
    names = [f"mu{tag}|{m}|{v}" for m in models for v in HV] + [f"mu{tag}|panel|{v}" for v in HV] \
        + [f"dmu{tag}|{m}|{k}" for m in models for k in MK] + [f"dmu{tag}|panel|{k}" for k in MK]

    def fn(idx):
        mu = np.array([F.judge_bias(y[g], q[g]) for g in gmv(idx)]).reshape(len(models), len(HV))
        pan = np.nanmean(mu, axis=0)
        d = mu[:, 1:] - mu[:, :1]
        return np.concatenate([mu.ravel(), pan, d.ravel(), pan[1:] - pan[0]])
    return Spec(names, fn)


def spec_eps(RH: pd.DataFrame, models: list, min_n: int) -> Spec:
    """层③ + 第 5 节：有重复判定且有人类标注的项上，逐 judge × 版本 σ²_ε（`item_deviation_var`）、
    μ̂（`judge_bias`）与 μ² 无偏（`squared_mean_unbiased`）、单次噪声 p(1−p)（`bernoulli_var_unbiased`）。
    面板 = 项数 ≥ min_n 的 judge 等权平均。"""
    vi = RH["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = RH["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    p, r, q, m = (RH[c].to_numpy(float) for c in ("p", "R", "q", "m"))
    v1 = RH["v1"].to_numpy()
    gmv = grouper(mi * len(HV) + vi, len(models) * len(HV))
    nM, nV = len(models), len(HV)
    keys = ["s2eps", "var_obs", "nj", "nh", "emu", "mu2", "ev1"]      # 与层①②的 v1 / mu 名字区分
    names = [f"{k}|{md}|{v}" for k in keys for md in models for v in HV] + \
        [f"{k}|panel|{v}" for k in keys for v in HV] + [f"d{k}|panel|{mk}" for k in keys for mk in MK]

    def fn(idx):
        A = np.full((len(keys), nM, nV), np.nan)
        for g_, g in enumerate(gmv(idx)):
            a, b_ = divmod(g_, nV)
            if len(g) < max(min_n, 2):
                continue
            e = F.item_deviation_var(p[g], r[g], q[g], m[g])
            A[:, a, b_] = [e["sigma2_eps"], e["var_obs"], e["noise_judge"], e["noise_human"],
                           F.judge_bias(p[g], q[g]), F.squared_mean_unbiased(p[g] - q[g]), v1[g].mean()]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pan = np.nanmean(A, axis=1)
        return np.concatenate([A.ravel(), pan.ravel(), (pan[:, 1:] - pan[:, :1]).ravel()])
    return Spec(names, fn)


#: 第 6 节：把 μ 从"judge × 版本"细分到这些口径（主 session 2026-10-10 19:05 追加）
GROUPS = {"tier": "回答档位", "domain": "任务域", "domtier": "任务域×档位", "batch": "批次（标注池）",
          "task": "任务（参照上限）"}


def group_codes(df: pd.DataFrame) -> dict:
    """每行在各细分口径下的整数组码（item_id → 任务域 / 强弱档；src = 876 或 G 批；task）。"""
    dom, tier = df["item_id"].map(ids.domain_of), df["item_id"].map(ids.variant_of)
    cols = {"tier": tier, "domain": dom, "domtier": dom + "|" + tier, "batch": df["src"], "task": df["task"]}
    return {k: pd.factorize(cols[k])[0] for k in GROUPS}


def occurrence(idx: np.ndarray) -> np.ndarray:
    """重抽下标里每行是第几次出现（0 起）。簇重抽把同一 task 抽中 k 次时，它的行整体复制 k 份，
    (task, 出现次序) 即"第几份拷贝"——拷贝之间应当作不同的簇 / 组，否则簇稳健方差把它们并成一个簇。"""
    o = np.argsort(idx, kind="stable")
    s = idx[o]
    first = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    occ_sorted = np.arange(len(s)) - np.repeat(first, np.diff(np.r_[first, len(s)]))
    out = np.empty(len(idx), int)
    out[o] = occ_sorted
    return out


def spec_finer(df: pd.DataFrame, d: np.ndarray, models: list, min_n: int, tag: str, eps=None) -> Spec:
    """第 6 节：逐 judge × 版本把 μ 细分到 GROUPS 各口径（`formulas.grouped_mu2`，簇 = task 的簇稳健口径），
    面板平均：mu2c = 粗 μ²、mu2f = 细 μ²、mv = 挪进整体偏的量（= 细 − 粗）。
    eps = (p̂, R, q̂, m) 时（重复判定表）另给 share = 面板 mv / 面板 σ²_ε（σ²_ε 同第 3 节，同格、同一重抽）。
    重抽里同一 task 的多份拷贝按 `occurrence` 拆成不同的簇（task 口径下也是不同的组）。
    格的取舍同 `spec_eps`：不足 max(min_n, 2) 项的 judge × 版本不进面板平均。"""
    vi = df["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    mi = df["model"].map({m: k for k, m in enumerate(models)}).to_numpy()
    cell = mi * len(HV) + vi
    codes = group_codes(df)
    nM, nV, nG = len(models), len(HV), len(GROUPS)
    nT = int(codes["task"].max()) + 1
    names = [f"mu2c_{tag}|{v}" for v in HV] + [f"{k}_{tag}|{g}|{v}" for k in ("mu2f", "mv") for g in GROUPS for v in HV]
    if eps is not None:
        names += [f"share_{tag}|{g}|{v}" for g in GROUPS for v in HV]

    def fn(idx):
        C, Fn, M = np.full((nM, nV), np.nan), np.full((nG, nM, nV), np.nan), np.full((nG, nM, nV), np.nan)
        E = np.full((nM, nV), np.nan)
        clu = occurrence(idx) * nT + codes["task"][idx]           # 拷贝感知的簇码
        c_ = cell[idx]
        o = np.argsort(c_, kind="stable")
        cuts = np.searchsorted(c_[o], np.arange(nM * nV + 1))
        for g_ in range(nM * nV):
            pos = o[cuts[g_]:cuts[g_ + 1]]
            if len(pos) < max(min_n, 2):
                continue
            a, b_ = divmod(g_, nV)
            rows, cl = idx[pos], clu[pos]
            C[a, b_] = F.grouped_mu2(d[rows], np.zeros(len(rows), int), clusters=cl)["mu2_coarse"]   # 全格、簇稳健
            for k, gk in enumerate(GROUPS):
                r = F.grouped_mu2(d[rows], cl if gk == "task" else codes[gk][rows], clusters=cl)
                Fn[k, a, b_], M[k, a, b_] = r["mu2_fine"], r["moved"]
            if eps is not None:
                E[a, b_] = F.item_deviation_var(*(x[rows] for x in eps))["sigma2_eps"]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c, fn_, mv, e = np.nanmean(C, 0), np.nanmean(Fn, 1), np.nanmean(M, 1), np.nanmean(E, 0)
        out = [c, fn_.ravel(), mv.ravel()]
        if eps is not None:
            out.append((mv / e).ravel())
        return np.concatenate(out)
    return Spec(names, fn)


def finer_dropped(df: pd.DataFrame, d: np.ndarray, models: list, min_n: int) -> dict:
    """第 6 节计数：各口径下因"组内只有 1 项"被剔除的项占比（点估计数据上，按 judge × 版本格汇总）。"""
    codes, out = group_codes(df), {}
    cells = df.groupby(["model", "version"]).indices
    for gk in GROUPS:
        n = dr = 0
        for ix in cells.values():
            if len(ix) >= max(min_n, 2):
                r = F.grouped_mu2(d[ix], codes[gk][ix], clusters=codes["task"][ix])
                n, dr = n + r["n"] + r["n_dropped"], dr + r["n_dropped"]
        out[gk] = {"n": n, "dropped": dr}
    return out


def spec_decomp(J: pd.DataFrame, H: pd.DataFrame, tag: str, mask: np.ndarray) -> tuple[Spec, dict]:
    """第 4 节：A = 0.5 + 清晰度 + judge 项（`agreement_decomposition`），judge 项再拆成人类抽样成分
    （`agreement_human_noise_term`，Beta 先验按版本在 H 上 `beta_binomial_fit`，重抽中固定）与 judge 自身成分。"""
    prior = {}
    for v in HV:
        h = H[(H["version"] == v) & mask_h(H, tag)]
        prior[v] = F.beta_binomial_fit(h["k"].to_numpy(int), h["m"].to_numpy(int))
    vi = J["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    vi = np.where(mask, vi, len(HV))                      # 不在子集内的行落进"丢弃组"
    y, q, k, m = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    gv = grouper(vi, len(HV) + 1)
    keys = ["A", "clarity", "judge", "hnoise", "own"]
    names = [f"{x}{tag}|{v}" for x in keys for v in HV] + [f"d{x}{tag}|{mk}" for x in keys for mk in MK]

    def fn(idx):
        A = np.full((len(keys), len(HV)), np.nan)
        for j, g in enumerate(gv(idx)[:len(HV)]):
            if not len(g):
                continue
            d = F.agreement_decomposition(y[g], q[g])
            hn = F.agreement_human_noise_term(k[g], m[g], *prior[HV[j]])
            A[:, j] = [d["A"], d["clarity"], d["judge"], hn, d["judge"] - hn]
        return np.concatenate([A.ravel(), (A[:, 1:] - A[:, :1]).ravel()])
    return Spec(names, fn), {v: [float(x) for x in prior[v]] for v in HV}


def mask_h(H: pd.DataFrame, tag: str) -> np.ndarray:
    return (H["src"] != "876").to_numpy() if tag == "_b4k" else np.ones(len(H), bool)


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    m96 = load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    models = grid.panel(PANEL)
    H, hinfo = load_human(m96)
    J, cov = load_single(H, models)
    RP, CR, rinfo = load_repeated(H, models)
    RH = RP[RP["q"].notna() & (RP["m"] >= 2)].reset_index(drop=True)
    print(f"[装载] 人类 {len(H)} 项；单次长表 {len(J)} 行；重复判定 {len(RP)} 行（有人类 {len(RH)}）；"
          f"跨臂重叠 {len(CR)} 行（{time.time() - t0:.0f}s）", flush=True)
    specs = {"noise": ("RP", spec_noise(RP, models)), "cross": ("CR", spec_cross(CR)),
             "bias": ("J", spec_bias(J, models)), "eps": ("RH", spec_eps(RH, models, MIN_N))}
    # 第 6 节：μ 细分。RH 用 p̂ − q̂（与第 3、5 节同项集，可算挪走的份额）；J 用 y − q̂（项多，只给绝对量）
    dRH = (RH["p"] - RH["q"]).to_numpy(float)
    dJ = (J["y"] - J["q"]).to_numpy(float)
    specs["finerRH"] = ("RH", spec_finer(RH, dRH, models, MIN_N, "RH",
                                         eps=tuple(RH[c].to_numpy(float) for c in ("p", "R", "q", "m"))))
    specs["finerJ"] = ("J", spec_finer(J, dJ, models, MIN_N, "J"))
    priors = {}
    for tag, mk in (("", np.ones(len(J), bool)), ("_b4k", (J["src"] != "876").to_numpy())):
        sp, pr = spec_decomp(J, H, tag, mk)
        specs[f"decomp{tag}"] = ("J", sp)
        priors[tag or "_all"] = pr
    tables = {"RP": RP["task"].tolist(), "CR": CR["task"].tolist(), "J": J["task"].tolist(),
              "RH": RH["task"].tolist()}
    allnames = [x for _, sp in specs.values() for x in sp.names]
    assert len(allnames) == len(set(allnames)), "统计量重名"
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len({"RP": RP, "CR": CR, "J": J, "RH": RH}[tb])))))
    print(f"[点估计] {len(point)} 个统计量（{time.time() - t0:.0f}s）；开始联合重抽 B={B}", flush=True)
    draws = S.joint_cluster_bootstrap(tables, {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                      b=B, rng=np.random.default_rng(SEED))
    res = {}
    for nm, (tb, sp) in specs.items():
        D = draws[nm]
        for c, name in enumerate(sp.names):
            col = D[:, c]
            lo, hi = S.percentile_ci(col)
            res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(col).sum())}
    # 计数（报告里每个结论写 n）
    n = {"H": hinfo, "single_cov": cov, "repeated": rinfo,
         "J_rows_by_version": {v: int((J["version"] == v).sum()) for v in HV},
         "J_items_by_version": {v: int(J.loc[J["version"] == v, "item_id"].nunique()) for v in HV},
         "J_items_by_version_b4k": {v: int(J.loc[(J["version"] == v) & (J["src"] != "876"), "item_id"].nunique()) for v in HV},
         "RP_rows_by_version": {v: int((RP["version"] == v).sum()) for v in VERS},
         "RH_rows": {f"{m}|{v}": int(((RH["model"] == m) & (RH["version"] == v)).sum()) for m in models for v in HV},
         "RH_items_by_version": {v: int(RH.loc[RH["version"] == v, "item_id"].nunique()) for v in HV},
         "CR_rows_by_version": dict(Counter(CR["version"])), "CR_items": int(CR["item_id"].nunique()),
         "n_task": {"J": int(J["task"].nunique()), "RP": int(RP["task"].nunique()), "RH": int(RH["task"].nunique()),
                    "CR": int(CR["task"].nunique())},
         "finer_dropped": {"RH": finer_dropped(RH, dRH, models, MIN_N), "J": finer_dropped(J, dJ, models, MIN_N)},
         "RH_src_by_version": {v: dict(Counter(RH.loc[RH["version"] == v].drop_duplicates("item_id")["src"])) for v in HV}}
    # 作图用的明细（不进 CI）：θ vs p̂ 的分箱、逐项 (d_cross, θ_within)
    RP["pbin"] = np.round(RP["p"], 2)
    shape = {v: {str(k): {"n": int(len(x)), "theta": float(x["theta"].mean()), "v1": float(x["v1"].mean())}
                 for k, x in RP[RP["version"] == v].groupby("pbin")} for v in VERS}
    out = {"meta": {"script": "experiments/analysis/98_three_layer.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "panel": PANEL, "models": models, "B": B,
                    "seed": SEED, "cluster": "task (ids.task_id_of)", "min_n_eps": MIN_N, "arms": {a: sorted(v) for a, v in ARMS.items()},
                    "beta_priors": priors, "runtime_sec": round(time.time() - t0, 1)},
           "n": n, "stats": res, "shape": shape,
           "cross_items": CR[["model", "version", "d_cross", "theta_within", "iv"]].to_dict("records"),
           "rp_points": RP[["model", "version", "p", "R", "theta"]].to_dict("records")}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")


MIN_N = 10      # 层③ 某 judge × 版本至少 10 项才进面板平均


# ================================================================ report
F46 = {"论文当前所用 876+G1–G4（46_mixed_effects_v12）": OUT_D / "46_mixed_effects_v12.json",
       "G1–G6（F1.1 v1）": OUT_D / "46_mixed_effects_g1g6.json"}
VLAB = {v: (v if v == "gold" else f"{v} {ids.MUT_NAME_ZH[v]}") for v in HV} | {"M0": "M0 同义改写"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
    return plt


def fig_png(plt, fig) -> str:
    import base64
    import io as _io
    import matplotlib
    import re
    for t in fig.findobj(matplotlib.text.Text):         # Hiragino 无 U+2212、组合附加符与上标 ² → mathtext
        s = t.get_text().replace("−", "-")
        s = re.sub(r"(\w)\u0302", r"$\\hat{\1}$", s)
        s = re.sub(r"(\w)\u0304", r"$\\bar{\1}$", s)
        s = s.replace("²", "$^2$")
        if s != t.get_text():
            t.set_text(s)
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def excl0(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def ct(r, k=100, d=2, sign=True, unit=""):
    """{est, ci} → '−2.53 [−3.6, −1.1]'（×k）。"""
    f = (lambda v: f"{v * k:+.{d}f}") if sign else (lambda v: f"{v * k:.{d}f}")
    return f"{f(r['est'])}{unit} [{f(r['ci'][0])}, {f(r['ci'][1])}]"


def sig(r) -> str:
    return "" if excl0(r["ci"]) else "（CI 含 0，不可分辨）"


def panels():
    """论文与实验报告共用的面板函数与样式 → (panels, style)（experiments/figures/；
    同一张图只有一个绘图实现，报告传 `style.report_ps(...)`，论文传 `style.paper_ps()`）。"""
    d = str(REPO / "experiments/figures")
    if d not in sys.path:
        sys.path.insert(0, d)
    import style as _s        # noqa: E402  先 import style（它把 repo 根加入 sys.path，panels 才能 import lib）
    import panels as _p       # noqa: E402
    return _p, _s


def errbar(ax, ys, rs, k, color, marker="o", label=None, size=5, horiz=True):
    est = np.array([r["est"] for r in rs]) * k
    ci = np.array([r["ci"] for r in rs]) * k
    # 百分位 CI 偶发不夹住点估计（重抽分布偏斜，簇少时更易出现）→ 臂长截到 0，否则 errorbar 直接报错
    arm = np.clip([est - ci[:, 0], ci[:, 1] - est], 0, None)
    if horiz:
        ax.errorbar(est, ys, xerr=arm, fmt=marker, color=color, ms=size,
                    capsize=2, lw=1.1, label=label)
    else:
        ax.errorbar(ys, est, yerr=arm, fmt=marker, color=color, ms=size,
                    capsize=2, lw=1.1, label=label)


C1, C2, C3, CH, CG = "#4c78a8", "#e45756", "#54a24b", "#b279a2", "#9d9d9d"


def figures(R: dict) -> dict:
    plt = _plt()
    St, n, models = R["stats"], R["n"], R["meta"]["models"]
    out = {}
    # ---------------- 1 层①
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.7), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    y = np.arange(len(VERS))[::-1]
    errbar(ax[0], y, [St[f"v1|{v}"] for v in VERS], 100, C1, label="E[p(1−p)]（单次判定噪声方差）")
    errbar(ax[0], y - .2, [St[f"nondeg|{v}"] for v in VERS], 10, CG, "s", "非退化项占比 ×0.1（0<p̂<1）", 4)
    for i, v in enumerate(VERS):
        ax[0].text(St[f"v1|{v}"]["ci"][1] * 100 + .1, y[i] + .12, f"{St[f'v1|{v}']['est'] * 100:.2f}", fontsize=7.5)
    ax[0].set_yticks(y, [f"{VLAB[v]}\n(n={n['repeated']['n_items_by_version'][v]} 项)" for v in VERS])
    ax[0].set_xlabel("×100（95% 任务簇 CI）")
    ax[0].set_title("(a) 逐版本单次判定噪声（9 judge 池化）", loc="left")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=1)
    pts = pd.DataFrame(R["rp_points"])
    pts = pts[pts["R"] == 5]
    k = (pts["p"] * 5).round().astype(int)
    cnt = pd.crosstab(pts["version"], k).reindex(VERS).fillna(0)
    sh = cnt.div(cnt.sum(1), axis=0)
    left = np.zeros(len(VERS))
    cols = ["#2f4b7c", "#7a9cc6", "#c9d6ea", "#f2c6b4", "#e58a6c", "#a63b26"]
    for j in range(6):
        v_ = sh[j].to_numpy() if j in sh else np.zeros(len(VERS))
        ax[1].barh(y, v_, left=left, color=cols[j], label=f"k={j}/5")
        left += v_
    ax[1].set_yticks(y, VERS)
    ax[1].set_xlim(0, 1)
    ax[1].set_title("(b) 5 次重复判定中“满足”次数 k 的分布（R=5 的 judge×项）", loc="left")
    ax[1].legend(fontsize=7, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1))
    pp = np.linspace(0, 1, 101)
    tb = pts.assign(k=k).groupby("k")["theta"].agg(["mean", "size"])
    ax[2].plot(pp, 2 * pp * (1 - pp) * 5 / 4, color=CG, lw=1, label="2p̂(1−p̂)·R/(R−1)（恒等式）")
    ax[2].scatter(tb.index / 5, tb["mean"], s=np.sqrt(tb["size"]) * 3, color=C1, zorder=3, label="观测 θ（点大小 ∝ √n）")
    ax[2].plot(pp, 2 * pp * (1 - pp), color=C2, ls="--", lw=1, label="2p(1−p)（倒 U）")
    ax[2].set_xlabel("p̂ = k/5")
    ax[2].set_ylabel("θ（同判据两两不一致率）")
    ax[2].set_title("(c) θ 与 p̂：倒 U 形", loc="left")
    ax[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout()
    out["noise"] = fig_png(plt, fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    CR = pd.DataFrame(R["cross_items"])
    ax[0].scatter(CR["theta_within"], CR["d_cross"], s=8, alpha=.35, color=C1)
    lim = max(CR["d_cross"].max(), CR["theta_within"].max()) + .02
    ax[0].plot([0, lim], [0, lim], color=CG, lw=.8)
    ax[0].set_xlabel("臂内 θ（两臂平均）")
    ax[0].set_ylabel("跨臂不一致率 D_cross")
    ax[0].set_title(f"(d) 同 judge × 项在两个独立重复臂上（{n['CR_items']} 项、{len(CR)} 个 judge×项）", loc="left")
    cv = sorted(n["CR_rows_by_version"])
    yy = np.arange(len(cv) + 1)[::-1]
    errbar(ax[1], yy, [St["iv|all"]] + [St[f"iv|{v}"] for v in cv], 100, C1)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yy, [f"全部 (n={len(CR)})"] + [f"{v} (n={n['CR_rows_by_version'][v]})" for v in cv])
    ax[1].set_xlabel("V̂ = (p̂_a − p̂_b)² − 噪声 ×100（伯努利 + 两臂同 p 时期望 0）")
    ax[1].set_title("(e) 跨臂倾向漂移（formulas.invariance_violation）", loc="left")
    fig.tight_layout()
    out["cross"] = fig_png(plt, fig)

    # ---------------- 2 层②
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    M = np.array([[St[f"mu|{m}|{v}"]["est"] for v in HV] for m in models]) * 100
    im = ax[0].imshow(M, cmap="RdBu", vmin=-12, vmax=12, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            r = St[f"mu|{models[i]}|{HV[j]}"]
            ax[0].text(j, i, f"{M[i, j]:+.1f}" + ("" if excl0(r["ci"]) else "·"), ha="center", va="center",
                       fontsize=7.5, color="white" if abs(M[i, j]) > 7 else "#222")
    ax[0].set_xticks(range(len(HV)), HV)
    ax[0].set_yticks(range(len(models)), models)
    ax[0].set_title("(a) μ̂(j,v) = mean(y − q̂)（pp；“·”= CI 含 0）", loc="left")
    fig.colorbar(im, ax=ax[0], shrink=.8)
    yh = np.arange(len(HV))[::-1]
    errbar(ax[1], yh + .12, [St[f"mu|panel|{v}"] for v in HV], 100, C1, label="μ̂（面板，主网格单次判定）")
    yk = np.arange(len(MK))[::-1]
    errbar(ax[1], yk - .12, [St[f"dmu|panel|{k_}"] for k_ in MK], 100, C2, "D", "Δμ̂ = μ̂_Mk − μ̂_gold（独立池）")
    f94 = R.get("f94") or {}
    for k_, r in f94.items():
        i = MK.index(k_)
        ax[1].plot(r["dmu_paired"] * 100, yk[i] - .32, "s", color=C3, ms=5,
                   label="同人配对 Δμ = δ̄_J − δ̄_H（94，点估计）" if k_ == "M1" else None)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yh, [VLAB[v] for v in HV])
    ax[1].set_xlabel("pp（95% 任务簇 CI）")
    ax[1].set_title("(b) 面板 μ 与 Δμ（森林图）", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    fig.tight_layout()
    out["bias"] = fig_png(plt, fig)

    # ---------------- 3 层③
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    keys = [("var_obs", "Var(p̂ − q̂) 观测", CG), ("nj", "− judge 抽样噪声", C1), ("nh", "− 人类抽样噪声", CH),
            ("s2eps", "= σ²_ε", C2)]
    x = np.arange(len(HV))
    w = .2
    for j, (kk, lab, col) in enumerate(keys):
        errbar(ax[0], x + (j - 1.5) * w, [St[f"{kk}|panel|{v}"] for v in HV], 100, col, "o", lab, 4.5, horiz=False)
    ax[0].axhline(0, color=CG, lw=.8)
    ax[0].set_xticks(x, [f"{v}\n(n={n['RH_items_by_version'][v]})" for v in HV])
    ax[0].set_ylabel("×100（面板平均，95% CI）")
    ax[0].set_title("(a) 层③ 扣噪声：σ²_ε = 观测方差 − 两侧抽样噪声", loc="left")
    ax[0].legend(fontsize=7, frameon=False, ncol=2)
    errbar(ax[1], yk, [St[f"ds2eps|panel|{k_}"] for k_ in MK], 100, C2, "D")
    for i, k_ in enumerate(MK):
        r = St[f"ds2eps|panel|{k_}"]
        ax[1].text(r["ci"][1] * 100 + .1, yk[i], f"{r['est'] * 100:+.2f}", va="center", fontsize=7.5)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yk, [VLAB[k_] for k_ in MK])
    ax[1].set_xlabel("Δσ²_ε = σ²_ε(Mk) − σ²_ε(gold) ×100（同一重抽相减）")
    ax[1].set_title("(b) 改写是否让逐项偏差更分散", loc="left")
    fig.tight_layout()
    out["eps"] = fig_png(plt, fig)

    # ---------------- 4 分解
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1.25, 1]})
    parts = [("dclarity", "人类清晰度 ΔE|q̂−0.5|", CH), ("dhnoise", "judge 项中的人类抽样成分", "#d4a6c8"),
             ("down", "judge 自身偏差 ΔE[(p−q)s]", C2)]
    for j, (kk, lab, col) in enumerate(parts):
        errbar(ax[0], yk + (1 - j) * .2, [St[f"{kk}|{k_}"] for k_ in MK], 100, col, "o", lab, 5)
    errbar(ax[0], yk - .45, [St[f"dA|{k_}"] for k_ in MK], 100, "#111", "D", "ΔA 合计（= 三者之和）", 5)
    a46 = R.get("ame46") or {}
    for nm, (mk_, col) in zip(a46, [("x", "#555"), ("+", "#999"), ("*", C3)]):
        ax[0].plot([a46[nm][k_][0] for k_ in MK], yk - .45, mk_, color=col, ms=7, label=f"46 AME：{nm}")
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yk, [VLAB[k_] for k_ in MK])
    ax[0].set_xlabel("pp（95% 联合任务簇 CI）")
    ax[0].set_title(f"(a) ΔA_k 的分解（876+{R['n']['H']['tag']}，9 judge 池化）", loc="left")
    ax[0].legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    xs = np.arange(len(MK))
    PNL, PST = panels()            # 与论文图 5(b) 同一函数（panels.agreement_decomp），报告配色与图例
    PNL.agreement_decomp(ax[1], St, MK, PST.report_ps(lab=lambda v: v, bar_ec="none"),
                         colors={k_: c_ for k_, _, c_ in parts}, hatches={}, names={k_: l_ for k_, l_, _ in parts} | {"dA": "ΔA"},
                         total_ci=False, width=.6)
    ax[1].axhline(0, color=CG, lw=.8)
    ax[1].set_xticks(xs, MK)
    ax[1].set_ylabel("pp")
    ax[1].set_title("(b) 堆叠：三项之和 = ΔA", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
    fig.tight_layout()
    out["decomp"] = fig_png(plt, fig)

    # ---------------- 5 总览
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    comp = [("ev1", "① E[p(1−p)] 抽样噪声", C1), ("mu2", "② μ² 系统性偏差", C3), ("s2eps", "③ σ²_ε 逐项偏差", C2)]
    bot = np.zeros(len(HV))
    for kk, lab, col in comp:
        v_ = np.array([St[f"{kk}|panel|{v}"]["est"] for v in HV]) * 100
        ax[0].bar(x, np.clip(v_, 0, None), bottom=bot, color=col, width=.6, label=lab)
        bot += np.clip(v_, 0, None)
    for j, v in enumerate(HV):
        ax[0].text(j, bot[j] + .1, f"{bot[j]:.2f}", ha="center", fontsize=7.5)
    ax[0].plot(x, [St[f"nh|panel|{v}"]["est"] * 100 * 5 for v in HV], "_", color=CH, ms=18, mew=2,
               label="参照：单名标注员 q(1−q)")
    ax[0].set_xticks(x, [f"{v}\n(n={n['RH_items_by_version'][v]})" for v in HV])
    ax[0].set_ylabel("E[(y − q)²] ×100")
    ax[0].set_title("(a) 单次判定与人类倾向的均方差 = ① + ② + ③（有重复判定且有人类标注的项）", loc="left")
    ax[0].legend(fontsize=7, frameon=False)
    yy = np.arange(3)[::-1]
    for j, (kk, lab, col) in enumerate(comp):
        rs = [St[f"d{kk}|panel|{k_}"] for k_ in MK]
        errbar(ax[1], np.arange(len(MK))[::-1] + (1 - j) * .2, rs, 100, col, "o", lab, 4.5)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(np.arange(len(MK))[::-1], MK)
    ax[1].set_xlabel("Mk − gold ×100（95% 联合 CI）")
    ax[1].set_title("(b) 三层各自随改写的变化", loc="left")
    ax[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    fig.tight_layout()
    out["overview"] = fig_png(plt, fig)

    # ---------------- 6 μ 细分
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    gcol = dict(zip(GROUPS, [C1, C3, "#f58518", CH, "#333"]))
    yv = np.arange(len(HV))[::-1]
    XL = (-20, 60)
    for j, g in enumerate(GROUPS):
        rs = [St[f"share_RH|{g}|{v}"] for v in HV]
        est = np.array([r["est"] for r in rs]) * 100
        ci = np.clip(np.array([r["ci"] for r in rs]) * 100, *XL)
        yy_ = yv + (2 - j) * .15
        ax[0].errorbar(est, yy_, xerr=[np.clip(est - ci[:, 0], 0, None), np.clip(ci[:, 1] - est, 0, None)],
                       fmt="o", color=gcol[g], ms=4.5, capsize=2, lw=1, label=GROUPS[g])
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_xlim(*XL)
    ax[0].set_yticks(yv, [f"{VLAB[v]}\n(n={n['RH_items_by_version'][v]})" for v in HV])
    ax[0].set_xlabel("挪进整体偏的量 / σ²_ε（%；CI 截到 −20…60）")
    ax[0].set_title("(a) 把 μ 细分到组后，单题偏里挪走的份额（重复判定项）", loc="left")
    ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3)
    xs6 = np.arange(len(HV))
    ax[1].bar(xs6 - .3, [St[f"mu2c_J|{v}"]["est"] * 100 for v in HV], width=.12, color=CG, label="粗 μ²（judge × 版本）")
    for j, g in enumerate(GROUPS):
        ax[1].bar(xs6 - .18 + j * .12, [St[f"mv_J|{g}|{v}"]["est"] * 100 for v in HV], width=.12, color=gcol[g],
                  label=f"+ 细分到{GROUPS[g]}")
    ax[1].axhline(0, color=CG, lw=.8)
    ax[1].set_xticks(xs6, HV)
    ax[1].set_ylabel("×100（点估计）")
    ax[1].set_title("(b) 主网格单次判定（项多）：粗 μ² 与细分后增加的 μ²", loc="left")
    ax[1].legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.08), ncol=3)
    fig.tight_layout()
    out["finer"] = fig_png(plt, fig)
    return out


def load_refs(R: dict, tag: str) -> None:
    """94 同人配对保真与 46 AME：只引用其产出，不重算公式。"""
    f94 = json.loads(F94.read_text(encoding="utf-8"))["by_mut"]
    R["f94"] = {k: {"mean_dj": v["mean_dj"], "mean_dh": v["mean_dh"], "dmu_paired": v["mean_dj"] - v["mean_dh"],
                    "ci_dj": v["ci"]["mean_dj"], "ci_dh": v["ci"]["mean_dh"], "n_unit": v["n_unit"]}
                for k, v in f94.items()}
    paths = dict(F46)
    span = load_module("p96", "experiments/analysis/96_merge_g1g6.py").span_name(R["n"]["H"]["groups"])
    paths[f"{span}（F1.1 当前版，46_mixed_effects_{tag}）"] = OUT_D / f"46_mixed_effects_{tag}.json"
    R["ame46"], R["ame46_missing"] = {}, []
    for nm, p in paths.items():
        if not p.exists():
            R["ame46_missing"].append((nm, str(p.relative_to(ROOT))))
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        R["ame46"][nm] = {r["mutation"]: (r["ame_pp"], r["ame_ci_pp"], r["n_items"]) for r in d["primary"]["mutation_effects"]}
        R["ame46"][nm]["_n"] = d["data"]["n_items"]


def ul(xs) -> str:
    return '<ul class="read">' + "".join(f"<li>{x}</li>" for x in xs if x) + "</ul>"


def table(head, rows) -> str:
    import html as _h
    return ("<table><thead><tr>" + "".join(f"<th>{_h.escape(str(x))}</th>" for x in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</tbody></table>")


def figure(src: str, cap: str) -> str:
    return f'<figure><img src="{src}" alt=""><figcaption>{cap}</figcaption></figure>'


CSS = """
:root{--fg:#1f2328;--muted:#5d6670;--bg:#ffffff;--card:#f6f8fa;--line:#d8dee4;--accent:#3b6ea8;--warn:#9a6700}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--fg:#e6edf3;--muted:#9da7b1;--bg:#0d1117;--card:#161b22;--line:#30363d;--accent:#79a6dc;--warn:#d4a72c}
 :root:not([data-theme="light"]) figure img{background:#fff;border-radius:4px}}
:root[data-theme="dark"]{--fg:#e6edf3;--muted:#9da7b1;--bg:#0d1117;--card:#161b22;--line:#30363d;--accent:#79a6dc;--warn:#d4a72c}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"PingFang SC","Hiragino Sans GB",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:20px 0 6px}.meta{color:var(--muted);font-size:13px}
.summary{background:var(--card);border-left:4px solid var(--accent);padding:10px 18px;margin:16px 0}
.summary li{margin:6px 0}.pending{background:var(--card);border-left:4px solid var(--warn);padding:8px 14px}
figure{margin:14px 0;overflow-x:auto}figure img{max-width:100%;height:auto;display:block}
figcaption{color:var(--muted);font-size:13px;margin-top:4px}
table{border-collapse:collapse;font-size:13px;margin:8px 0;display:block;overflow-x:auto;max-width:100%}
th,td{border:1px solid var(--line);padding:3px 8px;text-align:right;white-space:nowrap}
th{background:var(--card)}td:first-child,th:first-child{text-align:left}
code{background:var(--card);padding:0 4px;border-radius:3px;font-size:12.5px}
.read{margin:4px 0 0 0;padding-left:20px}.read li{margin:3px 0}
"""


def version_log(path: Path, entry: dict) -> list:
    """照 97：读旧报告内嵌的版本记录；数据范围或关键数字变了 → v+1，否则只刷新时间。"""
    import re
    old = []
    if path.exists():
        m = re.search(r'<script type="application/json" id="version-log">(.*?)</script>', path.read_text("utf-8"), re.S)
        if m:
            old = json.loads(m.group(1))
    if not old:
        return [entry | {"版本": "v1", "变化": "首版"}]
    # 只和最近一个带关键数字（key）的版本比：追加节的脚本（splice_marked + html_version_log_append）登记的行不带 key，
    # 排在最后时旧写法 prev["key"] 会 KeyError；新版本号仍按最后一行顺延（develop agent（稳定性臂第 4 波），2026-10-21 17:40）
    keyed = [r for r in old if "key" in r]
    prev = keyed[-1] if keyed else {"数据范围": None, "key": {}}
    nxt = f"v{int(old[-1]['版本'][1:]) + 1}"
    changed = [f"{k} {prev['key'][k]} → {v}" for k, v in entry["key"].items() if k in prev["key"] and prev["key"][k] != v]
    filled = [k for k in entry["key"] if k not in prev["key"]]
    if prev["数据范围"] != entry["数据范围"] or changed:
        diff = [f"数据范围 {prev['数据范围']} → {entry['数据范围']}"] if prev["数据范围"] != entry["数据范围"] else []
        return old + [entry | {"版本": nxt, "变化": "；".join(diff + changed)}]
    prev["更新时间"] = entry["更新时间"]
    if filled:
        prev["key"] = entry["key"]
        prev["变化"] += f"；补齐 {'、'.join(filled)}"
    return old


def read_version_log(path: Path) -> list:
    """报告内嵌的版本记录（无文件或无记录返回 []）。"""
    import re
    if not path.exists():
        return []
    m = re.search(r'<script type="application/json" id="version-log">(.*?)</script>', path.read_text("utf-8"), re.S)
    return json.loads(m.group(1)) if m else []


#: 2026-10-15 判定缺口补齐后重算（工单 openspec/changes/contribution-upgrade/recompute-after-gapfill.md）
GAPFILL_TAG = "2026-10-15 判定缺口补齐后重算"
GAPFILL_AUTHOR = "develop agent（缺口补齐后重算）"
GAPFILL_ARMS = {
    "stab": ("stability_t0（保真臂）gpt-5.5 补 432 个 error 键（其中 M0 259 键，M0 有效 901 → 1,160）、gpt-6-astra 补 12 键，"
             "现 9 judge 各 4,745 键全 ok"),
    "policy": ("policy_rank：gpt-6-astra 非 ok 245 → 0、GLM-5.2 10 → 2；DeepSeek-V4-Flash 240 键仍为 parse_failed"
               "（原始输出全是服务方固定拒答，温度 0 不可恢复，按永久缺失）")}


def gapfill_note(vlog: list, prev: list, entry: dict, arms: tuple = ("stab",), extra: str = "") -> list:
    """把一次性的“判定缺口补齐后重算”说明记进版本记录（只记一次）。

    vlog 为 version_log 的返回值，prev 为调用前报告里已有的版本记录（read_version_log）：本次已新增一版
    （len(vlog) > len(prev)）就把说明并到该行“变化”的最前（其后保留 version_log 自动列出的关键数字旧 → 新）；
    数据范围与关键数字都没变则另起一版，既有行原样保留（撤回 version_log 对上一行更新时间的刷新）。
    """
    n_old = len(prev)
    if any(GAPFILL_TAG in (v.get("变化") or "") for v in vlog):
        return vlog
    txt = (f"{GAPFILL_TAG}（{GAPFILL_AUTHOR}，工单 recompute-after-gapfill.md；2026-10-14 用 run_redo_gaps.sh 只重试 error/invalid 键）："
           + "；".join(GAPFILL_ARMS[a] for a in arms) + "。公式与口径不变，只重跑" + (f"；{extra}" if extra else ""))
    if vlog and len(vlog) > n_old:
        vlog[-1]["变化"] = txt + "。关键数字：" + vlog[-1]["变化"]
        return vlog
    pv = {v["版本"]: v for v in prev}
    vlog = [pv.get(v["版本"], v) for v in vlog]
    return vlog + [entry | {"版本": f"v{int(vlog[-1]['版本'][1:]) + 1}" if vlog else "v1", "变化": txt + "；关键数字（取整后）不变"}]


def cheng(x: float) -> str:
    """比例 → “X 成”（四舍五入到成；报告里的量级读法，数字从 json 现读。2026-10-16 加，供 101/101b 共用）。"""
    return "一二三四五六七八九十"[max(0, min(9, round(x * 10) - 1))] + "成"


#: 2026-10-16 稳定性臂第 3 波入库后重算（工单 openspec/changes/methodology-invariance-fidelity/wave3-intake.md）
WAVE3_TAG = "2026-10-16 稳定性臂第 3 波入库"
WAVE3_AUTHOR = "develop agent（稳定性臂第 3 波）"
WAVE3_TXT = (f"{WAVE3_TAG}（{WAVE3_AUTHOR}，工单 wave3-intake.md）：新增第 3 波 1,245 份（真题 1,195、质检 50；"
             "25 人与前两波同一批人，跨波身份逐人一致）；同人 S_a–S_b 重测对 212 → 592，gold–M1 / gold–M2 同人配对 "
             "387 / 368 → 893 / 851，≥ 2 人的单元 122 / 117 → 236 / 235；公式与口径不变，只重跑"
             "（F2.1 的重测配对改为按先后两次曝光配对，两波时与旧写法逐行相同）")


def wave3_note(vlog: list, prev: list, entry: dict, extra: str = "") -> list:
    """把“稳定性臂第 3 波入库”说明记进版本记录（只记一次；规则同 gapfill_note）。"""
    if any(WAVE3_TAG in (v.get("变化") or "") for v in vlog):
        return vlog
    txt = WAVE3_TXT + (f"；{extra}" if extra else "")
    if vlog and len(vlog) > len(prev):
        vlog[-1]["变化"] = txt + "。关键数字：" + vlog[-1]["变化"]
        return vlog
    pv = {v["版本"]: v for v in prev}
    vlog = [pv.get(v["版本"], v) for v in vlog]
    return vlog + [entry | {"版本": f"v{int(vlog[-1]['版本'][1:]) + 1}" if vlog else "v1", "变化": txt + "；关键数字（取整后）不变"}]


#: 2026-10-16 论文缺出处补报告（工单 openspec/changes/paper-rewrite/evidence-backfill.md）
BACKFILL_TAG = "2026-10-16 论文缺出处补报告"
BACKFILL_AUTHOR = "develop agent（论文缺出处补报告）"

#: 2026-10-21 稳定性臂第 4 波入库后重算（工单 openspec/changes/methodology-invariance-fidelity/wave4-intake.md）
WAVE4_TAG = "2026-10-21 稳定性臂第 4 波入库"
WAVE4_AUTHOR = "develop agent（稳定性臂第 4 波）"
#: 三波时的配对计数（= WAVE3_TXT 里的“新”值），版本记录里作“旧”
WAVE3_COUNTS = {"retest": 592, "M1": 893, "M2": 851, "M1_ge2": 236, "M2_ge2": 235}


def stab_counts() -> dict:
    """稳定性臂全部已回收波次的配对计数（只计数、不估计；复用 94 的 load_human / human_units，同一组文件与去重口径）。"""
    m94 = load_module("p94_cnt", "experiments/analysis/94_fidelity.py")
    recs = m94.load_human(m94.HUMAN_GLOB, set())
    H = m94.human_units(recs)
    out = {"waves": sorted({r["wave"] for r in recs}), "retest": sum(len(r["retest"]) for r in H.values())}
    for mk in m94.MUT:
        out[mk] = sum(r[mk]["n"] for r in H.values() if mk in r)
        out[f"{mk}_ge2"] = sum(1 for r in H.values() if mk in r and r[mk]["n"] >= 2)
    return out


def wave4_txt() -> str:
    c, o = stab_counts(), WAVE3_COUNTS
    return (f"{WAVE4_TAG}（{WAVE4_AUTHOR}，工单 wave4-intake.md）：新增第 4 波 1,245 份（真题 1,195、质检 50；"
            f"25 人与前三波同一批人，跨波身份逐人一致；现用波次 {'、'.join(map(str, c['waves']))}）；"
            f"同人 S_a–S_b 重测对 {o['retest']} → {c['retest']}，gold–M1 / gold–M2 同人配对 {o['M1']} / {o['M2']} → "
            f"{c['M1']} / {c['M2']}，≥ 2 人的单元 {o['M1_ge2']} / {o['M2_ge2']} → {c['M1_ge2']} / {c['M2_ge2']}；"
            "四波后每个（人，单元）S_a、S_b、M1、M2 各见一次，设计完整；公式与口径不变，只重跑")


def wave4_note(vlog: list, prev: list, entry: dict, extra: str = "") -> list:
    """把“稳定性臂第 4 波入库”说明记进版本记录（只记一次；规则同 wave3_note / once_note）。"""
    if any(WAVE4_TAG in (v.get("变化") or "") for v in vlog):
        return vlog
    txt = wave4_txt() + (f"；{extra}" if extra else "")
    if vlog and len(vlog) > len(prev):
        vlog[-1]["变化"] = txt + "。关键数字：" + vlog[-1]["变化"]
        return vlog
    pv = {v["版本"]: v for v in prev}
    vlog = [pv.get(v["版本"], v) for v in vlog]
    return vlog + [entry | {"版本": f"v{int(vlog[-1]['版本'][1:]) + 1}" if vlog else "v1", "变化": txt + "；关键数字（取整后）不变"}]


def once_note(vlog: list, prev: list, entry: dict, tag: str, txt: str) -> list:
    """把一次性的说明 txt（须含 tag）记进版本记录，只记一次；规则同 gapfill_note / wave3_note：
    本次 version_log 已新增一版 → 并到该行“变化”最前；否则另起一版，既有行原样保留。"""
    if any(tag in (v.get("变化") or "") for v in vlog):
        return vlog
    if vlog and len(vlog) > len(prev):
        vlog[-1]["变化"] = txt + "。关键数字：" + vlog[-1]["变化"]
        return vlog
    pv = {v["版本"]: v for v in prev}
    vlog = [pv.get(v["版本"], v) for v in vlog]
    return vlog + [entry | {"版本": f"v{int(vlog[-1]['版本'][1:]) + 1}" if vlog else "v1", "变化": txt}]


def circularity_section(tag: str) -> str:
    """附节 8：循环性上界（论文附录 A.4）。只读 87 的产出 json，不重算（2026-10-16，develop agent（论文缺出处补报告））。"""
    p = OUT_D / f"87_circularity_bound_{tag}.json"
    if not p.exists():
        return (f'<h2>8 附节：循环性上界</h2><div class="pending">待完成：<code>{p.relative_to(ROOT)}</code> 尚不存在，'
                "先跑 <code>experiments/analysis/87_circularity_bound.py</code>，再重跑本报告。</div>")
    C = json.loads(p.read_text(encoding="utf-8"))
    St, L, mt = C["strata"], C.get("legacy"), C["meta"]
    f = lambda e: f"{e['mean']:+.2f} [{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]"  # noqa: E731
    lab = {"variant": "自产回答：strong 档 vs weak 档", "arm": "自己放行的突变：改写 vs gold", "origin": "自己预筛的判据：consensus vs author"}
    rows = []
    for k, s in St.items():
        sp = s["suspect"]
        rows.append([lab[k], sp, f"{s['n_items_hi']:,} / {s['n_items_lo']:,}（{s['n_tasks']} task）",
                     f"{s['gap_pp'][sp]['mean']:+.2f}", f"<b>{f(s['excess_pp'][sp])}</b>",
                     f"{min(s['excess_pp'][m]['mean'] for m in mt['models'] if m != sp):+.2f} … {max(s['excess_pp'][m]['mean'] for m in mt['models'] if m != sp):+.2f}",
                     f(L["strata"][k]["excess"]) if L else "—",
                     (f"{f(L['attribution']['old_items'][k])} / {f(L['attribution']['new_items'][k])}" if L and "attribution" in L else "—")])
    up = max(s["excess_pp"][s["suspect"]]["ci"][1] for s in St.values())
    rest = max(abs(s["excess_pp"][m]["mean"]) for s in St.values() for m in mt["models"] if m != s["suspect"])
    n_rest_sig = sum(excl0(s["excess_pp"][m]["ci"]) for s in St.values() for m in mt["models"] if m != s["suspect"])
    sig_any = any(s["excess_pp"][s["suspect"]]["ci"][0] > 0 for s in St.values())
    h = mt["human"]
    out = [f"<h2>8 附节：循环性上界（论文附录 A.4）</h2>",
           "<p>面板内有两个模型既参与了数据生产又当 judge：claude-opus-5 生成了全部 strong 档回答、且是突变审计的唯一闸门；"
           "GLM-5.2 是候选判据三方预筛的一票。做法为差中之差：涉事模型在两层上的人机一致率之差，减去其余 8 个 judge 同一差值的均值"
           "（<code>formulas.circularity_excess</code>）；其余 judge 同样面对两层、但没参与任一层的生产，它们的差值即层间难度的基线。"
           "<b>这是上界不是点估计</b>：超额里仍混着“该模型恰好在某层更强”。</p>",
           table(["分层", "涉事模型", "项数 涉事层 / 对照层", "一致率差（pp）", "超额差 95% CI（pp，新）", "其余 8 个 judge 的超额差范围",
                  "旧口径（2,875 项）", "新装载 × 旧项 / × 新增项"], rows),
           ul([f"口径：人类 {h['tag']} {h['n_human']:,} 项（876 + G1–G8，与本报告第 0 节同一装载 <code>load_human</code> / <code>load_single</code>，"
               f"无严格多数项已剔除），面板共同子集 {mt['n_items_common']:,} 项 × 9 judge；一致 = <code>formulas.majority_agreement</code>。"
               f"CI 为任务簇 bootstrap 百分位区间，B = {mt['boot']}，一次重抽同时用于全部 9 个模型。",
               ("三条都" + ("有" if sig_any else "没有") + f"检出偏袒：涉事模型超额差的 95% 上限最大为 {up:+.2f} pp。"
                f"作为参照，其余没有参与生产的 judge 按同一做法算出的超额差绝对值最大 {rest:.2f} pp，3 个分层 × 8 个 judge 中 {n_rest_sig} 个 CI 不含 0"
                "（正负都有）：judge 之间本就有这一量级的层间能力差，涉事模型的超额差落在其中。"),
               ("旧 → 新：旧数出自 <code>87_circularity_bound_v12.json</code>（876 + G1–G4 的 2,875 项文件，2,872 项共同子集）。"
                "新装载限定在旧的那批项上逐位复现旧数（表末列前半），故<b>变化全部来自新增的 G5–G8 项，不是装载口径改变</b>；"
                + "；".join(f"{lab[k].split('：')[0]} {L['strata'][k]['excess']['mean']:+.2f} → {St[k]['excess_pp'][St[k]['suspect']]['mean']:+.2f}"
                           + ("（旧 CI 不含 0）" if excl0(L["strata"][k]["excess"]["ci"]) else "")
                           + ("（新 CI 不含 0）" if excl0(St[k]["excess_pp"][St[k]["suspect"]]["ci"]) else "") for k in St)
                + f" pp；新增项共 {L['attribution']['new_items']['n_items']:,} 项。") if L and "attribution" in L else "",
               "origin 分层为弱对照：author 判据的预勾选默认集同出三方预筛（267 条中 266 条逐字采用）；该分层只落在 gold 判据项上"
               "（突变项的 criterion_id 指向突变本身、不在 rubrics.jsonl 内，M5 无单一来源）。",
               f"产出：<code>{p.relative_to(ROOT)}</code>（{mt['generated_at']}）；台账：<code>{mt['provenance']}</code>。",
               a4_reconcile(p, St, mt)])]
    return "".join(out)


#: 2026-10-19 评审复算（v0.4 第 1 轮，红队·证据 RE01/RE02；工单 openspec/changes/paper-rewrite/review-r1-recompute.md R7）
REVIEW_R1_TAG = "2026-10-19 评审复算 R1–R7"
REVIEW_R1_AUTHOR = "develop agent（评审复算 R1–R7）"


def a4_reconcile(p: Path, St: dict, mt: dict) -> str:
    """论文附录 A.4 的出处与口径对账（RE01/RE02）：现口径计数从 g1g8 json 现读，旧冻结集计数从 v12 json 现读，并排列出。"""
    old_p = OUT_D / "87_circularity_bound_v12.json"
    O = json.loads(old_p.read_text(encoding="utf-8")) if old_p.exists() else None
    v, o = St["variant"], St["origin"]
    cur = (f"<b>论文附录 A.4 的出处与口径（{REVIEW_R1_TAG}，红队·证据 RE01/RE02）</b>：A.4 的超额差、1.85 与 1.3 一律出自 "
           f"<code>{p.relative_to(ROOT)}</code>（{mt['generated_at']}，G1–G8 口径），不是 <code>87_circularity_bound_v12.json</code>。"
           f"现口径计数：面板共同子集 {mt['n_items_common']:,} 项，其中 strong 档回答 {v['n_items_hi']:,} 项"
           f"（{v['n_items_hi'] / mt['n_items_common']:.1%}）；origin 分层共 {o['n_items_lo'] + o['n_items_hi']:,} 个金标准判定项"
           f"（{o['n_items_lo']:,} + {o['n_items_hi']:,}）。")
    if O:
        ov, oo, om = O["strata"]["variant"], O["strata"]["origin"], O["meta"]
        cur += (f"旧冻结集（876 + G1–G4，{om['generated_at']}）的对应数为 {om['n_items_common']:,} 项、strong 档 {ov['n_items_hi']:,} 项"
                f"（{ov['n_items_hi'] / om['n_items_common']:.1%}）、origin {oo['n_items_lo'] + oo['n_items_hi']:,} 项"
                f"（{oo['n_items_lo']:,} + {oo['n_items_hi']:,}）——稿件里这几个旧数应换成上面的现口径，或在句中注明是旧冻结集口径。")
    return cur


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    t0 = time.time()
    if not in_json.exists():
        sys.exit(f"[错误] 缺 {in_json}，先跑 --stage compute")
    R = json.loads(in_json.read_text(encoding="utf-8"))
    tag = R["n"]["H"]["tag"]
    load_refs(R, tag)
    Fg = figures(R)
    St, n, models = R["stats"], R["n"], R["meta"]["models"]
    now = time.strftime("%Y-%m-%d %H:%M")
    hi = n["H"]
    m96 = load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    span = m96.span_name(hi["groups"])
    rng = f"876 + {span}（{hi['n']:,} 项人类标注）；重复判定 {n['repeated']['n_rows']:,} 个 judge×项"
    key = {"ΔA M1": round(St["dA|M1"]["est"] * 100, 2), "ΔA M5": round(St["dA|M5"]["est"] * 100, 2),
           "Δ清晰度 M1": round(St["dclarity|M1"]["est"] * 100, 2), "Δ清晰度 M5": round(St["dclarity|M5"]["est"] * 100, 2),
           "Δμ 面板 M1": round(St["dmu|panel|M1"]["est"] * 100, 2), "Δμ 面板 M5": round(St["dmu|panel|M5"]["est"] * 100, 2),
           "σ²_ε gold×100": round(St["s2eps|panel|gold"]["est"] * 100, 2)}
    prev = read_version_log(out_html)
    vlog = version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = gapfill_note(vlog, prev, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = wave3_note(vlog, prev, {"更新时间": now, "数据范围": rng, "key": key},
                      extra="本报告只引用 94 的同人配对人类移动（层② 对照的 E δ_H、E δ_J 与二者之差随之更新；其余数字不变）")
    vlog = wave4_note(vlog, prev, {"更新时间": now, "数据范围": rng, "key": key},
                      extra="本报告只引用 94 的同人配对人类移动（层② 对照的 E δ_H、E δ_J 与二者之差随之更新；其余数字不变）")
    vlog = once_note(vlog, prev, {"更新时间": now, "数据范围": rng, "key": key}, BACKFILL_TAG,
                     f"{BACKFILL_TAG}（{BACKFILL_AUTHOR}，工单 evidence-backfill.md 第 2 节）：新增附节 8 循环性上界"
                     "（87_circularity_bound.py 改用本报告同一装载函数、按 G1–G8 口径复算，列旧 2,875 项口径 → 新）；第 0–7 节数字不变")
    vlog = once_note(vlog, prev, {"更新时间": now, "数据范围": rng, "key": key}, REVIEW_R1_TAG,
                     f"{REVIEW_R1_TAG}（{REVIEW_R1_AUTHOR}，工单 review-r1-recompute.md R7，红队·证据 RE01/RE02）：附节 8 末尾加"
                     "论文附录 A.4 的出处与口径对账（出处一律 87_circularity_bound_g1g8.json；现口径 4,867 / 2,416 / 1,911 与旧冻结集"
                     " 2,872 / 1,455 / 1,113 并列，均从两份 json 现读）；第 4 节一致率分解第三项（judge 自身成分）作为价目表的并排口径之一，"
                     "见 F1.1 第 R2 节；数字不变")
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    f94, a46 = R["f94"], R["ame46"]
    v2 = next((k for k in a46 if "F1.1 当前版" in k), None)

    # ------------------------------------------------ 结论摘要
    def share(k_):
        a, c = St[f"dA|{k_}"]["est"], St[f"dclarity|{k_}"]["est"]
        return c / a if a else float("nan")
    summ = [
        f"层① 抽样噪声：9 judge 池化的单次判定噪声方差 E[p(1−p)] 在 gold 上为 {ct(St['v1|gold'], d=2, sign=False)} ×10⁻²，"
        f"各版本在 {min(St[f'v1|{v}']['est'] for v in VERS) * 100:.2f}–{max(St[f'v1|{v}']['est'] for v in VERS) * 100:.2f} ×10⁻² 之间；"
        f"只有 {ct(St['nondeg|gold'], d=1, sign=False)}% 的 gold judge×项 在 5 次重复里出现过分歧。"
        f"跨两个独立重复臂的倾向漂移 V̂ = {ct(St['iv|all'], d=2)} ×10⁻²（{len(R['cross_items'])} 个 judge×项），"
        "CI 不含 0 但量级很小：伯努利假设基本成立，另有少量臂间漂移。",
        f"层② 系统性偏差（主网格单次判定，{hi['n']:,} 项 × 9 judge）：面板 μ̂_gold = {ct(St['mu|panel|gold'])} pp，"
        f"μ̂_M1 = {ct(St['mu|panel|M1'])} pp，μ̂_M5 = {ct(St['mu|panel|M5'])} pp；"
        f"Δμ 复合化 {ct(St['dmu|panel|M1'])} pp、粗粒化 {ct(St['dmu|panel|M5'])} pp，其余三个突变不可分辨。"
        "judge 在 M1/M5 上比人类更少判“满足”。这是独立池设计下的 Δμ，混有池间差异"
        + (f"；稳定性臂同人配对（94）的 δ̄_J − δ̄_H 在 M1 上为 {f94['M1']['dmu_paired'] * 100:+.2f} pp（{f94['M1']['n_unit']} 个单元），方向相反，见第 2 节" if "M1" in f94 else "") + "。",
        f"层③ 逐项偏差：扣掉两侧抽样噪声后 σ²_ε(gold) = {ct(St['s2eps|panel|gold'], d=2, sign=False)} ×10⁻²"
        f"（{n['RH_items_by_version']['gold']} 项）；改写后 Δσ²_ε " + "、".join(f"{k_} {ct(St[f'ds2eps|panel|{k_}'])}{sig(St[f'ds2eps|panel|{k_}'])}" for k_ in MK)
        + f" ×10⁻²，" + ("显著的只有 " + "、".join(k_ for k_ in MK if excl0(St[f"ds2eps|panel|{k_}"]["ci"])) if any(excl0(St[f"ds2eps|panel|{k_}"]["ci"]) for k_ in MK) else "均不可分辨")
        + f"（Mk 侧每版本只有 {min(n['RH_items_by_version'][k_] for k_ in MK)}–{max(n['RH_items_by_version'][k_] for k_ in MK)} 项）。",
        "价目表的分解（第 4 节，pp，联合任务簇 CI）：" + "；".join(
            f"{VLAB[k_]} ΔA = {ct(St[f'dA|{k_}'])}，其中人类清晰度 {ct(St[f'dclarity|{k_}'])}、"
            f"judge 项中的人类抽样成分 {ct(St[f'dhnoise|{k_}'])}、judge 自身偏差 {ct(St[f'down|{k_}'])}"
            for k_ in ("M1", "M5")) +
        f"。按点估计，复合化的一致率代价约 {share('M1'):.0%}、粗粒化约 {share('M5'):.0%} 来自“人类自己更分歧”，"
        f"另有 {St['dhnoise|M1']['est'] / St['dA|M1']['est']:.0%} / {St['dhnoise|M5']['est'] / St['dA|M5']['est']:.0%} 是人类多数票噪声在 judge 项里的残留，"
        "其余来自 judge 自身偏差。M3 的 ΔA 不可分辨，但清晰度项显著为负、judge 自身项为正，两者相互抵消。",
        f"总览（第 5 节）：在有重复判定且有人类标注的项上，E[(y − q)²] 的三层占比 gold 为 ① {St['ev1|panel|gold']['est'] * 100:.2f} / "
        f"② {St['mu2|panel|gold']['est'] * 100:.2f} / ③ {St['s2eps|panel|gold']['est'] * 100:.2f}（×10⁻²）：逐项偏差 ③ 最大，"
        "抽样噪声 ① 次之，版本级系统性偏差 ② 的平方很小（M4 上 ① 略大于 ③）。也就是说，judge 与人类的分歧主要是逐判据的，不是整体平移。"
        f"② 按 judge × 版本 各算一个；第 6 节再细分到任务域、回答档位，挪走的不到 ③ 的 5%（gold），"
        f"细分到标注批次在 M1/M5 上挪走约 {St['share_RH|batch|M1']['est']:.0%}/{St['share_RH|batch|M5']['est']:.0%}——③ 里含有一块标注池效应。"
        "占比是平方量的占比，② 在求和量（总分、排名）上的影响比占比显示的大。",
    ]
    S_ = [f"""<h1>F1.1.1 三层模型：抽样噪声、系统性偏差、逐项偏差</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="2026-10-10-F1.1.1-三层模型-人话版.html">人话版</a>　生成脚本 <code>experiments/analysis/98_three_layer.py</code>
（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　本报告为活文档，人类批次或重复判定补齐后重跑即更新。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">模型（论文 §3，本文）：单次判定 y ~ Bernoulli(p_j(u_v))；p_j(u_v) = q(u_v) + μ_(j,v) + ε_j(u_v)。
① y − p 为抽样噪声；② μ_(j,v) 为 judge j 在版本 v 上的系统性偏差；③ ε 为逐判定项偏差（版本内均值 0）。
q̂ = 该项二值标注中“满足”的比例（“无法判定”不计入，m = 实际二值人数）。
一切 CI 为 95% 百分位任务簇 bootstrap（簇 = <code>ids.task_id_of</code>，B = {R['meta']['B']}，seed {R['meta']['seed']}），
所有表（单次长表、重复判定表、跨臂表）在同一组重抽 task 上联合计算（<code>stats.joint_cluster_bootstrap</code>），
差值（Mk − gold）逐次相减。面板 = 9 个 v1.2 judge 等权平均。</p>"""]

    # ------------------------------------------------ 0 数据
    rep = n["repeated"]
    S_.append(f"""<h2>0 数据</h2>{table(["来源", "规模", "用于"], [
        ["人类：876 旧批 + " + span + f"（96 合并件 <code>{hi['merged_file']}</code>）",
         f"{hi['n']:,} 项、{hi['n_task']} task；m 分布 {hi['m_dist']}；无严格多数已剔除", "q̂、m（层②③④）"],
        ["judge 单次：主网格 percriterion_cot_zh_v1 / t=0 / k=1", f"{sum(n['J_rows_by_version'].values()):,} 行（9 judge）；"
         + "、".join(f"{v} {n['J_items_by_version'][v]}" for v in HV) + " 项", "层②、第 4 节"],
        ["judge 重复（R≈5）：noisefloor_t0（gold+M1–M5）、stability_t0（gold/M1/M2）、m0_t0（M0）",
         f"{rep['n_rows']:,} 个 judge×项（R 分布 {rep['R_dist']}）；项数 " + "、".join(f"{v} {rep['n_items_by_version'][v]}" for v in VERS)
         + "；其中有人类标注 " + "、".join(f"{v} {rep['n_items_with_human_by_version'][v]}" for v in HV), "层①（全部）、层③与第 5 节（有人类）"],
        ["跨臂重叠：同 judge × 项同时在 noisefloor_t0 与 stability_t0", f"{len(R['cross_items'])} 个 judge×项 / {n['CR_items']} 项 / {n['n_task']['CR']} task", "层① 平稳性检验"],
        ["同人配对人类（稳定性臂已回收各波）", f"引用 <code>results/analysis/{F94.name}</code>（不重算）", "层② 对照"],
    ])}""")
    S_.append(ul([
        "同一 judge × 项在两个重复臂都有时合并全部判定（同 prompt、同温度，均为独立调用；R≈10 的 " + str(rep["R_dist"].get("10", 0)) + " 行即此）。",
        f"M0 人工抽检（<code>data/m0_stab_check_result_1010.json</code>）：28 条中 2 条不合格"
        f"（{'、'.join(rep['m0_check_fail'])}），不合格率 7.1% &lt; 10% 门槛，不需全量复核。这两条只出现在 stability_t0 的 M0 里，"
        f"本报告口径不使用 stability_t0 的 M0（该臂 M0 已落盘并于 2026-10-15 补齐缺口，由 F3.1 / F2.3 使用；本报告 M0 只取 m0_t0），m0_t0 中命中 {len(rep['m0_fail_hit'])} 条，故本版无需剔除。",
        "M0 没有人类标注，只进层①；M3–M5 的重复判定只有 noisefloor_t0 的 60–75 项，层③在这三个版本上的 CI 很宽。"]))

    # ------------------------------------------------ 1 层①
    S_.append(f"""<h2>1 层① 抽样噪声</h2>{figure(Fg["noise"], "(a) 每个 judge×项 用 R 次重复判定算 p̂(1−p̂)·R/(R−1)（formulas.bernoulli_var_unbiased，p(1−p) 的无偏估计），逐版本池化 9 judge；灰方块为 0&lt;p̂&lt;1 的占比。(b) R=5 的 judge×项 上“满足”次数 k 的分布。(c) θ（stats.discordance）按 k 分箱的均值。")}""")
    lo_v, hi_v = min(VERS, key=lambda v: St[f"v1|{v}"]["est"]), max(VERS, key=lambda v: St[f"v1|{v}"]["est"])
    S_.append(ul([
        f"单次判定噪声方差最低 {VLAB[lo_v]} {ct(St[f'v1|{lo_v}'], d=2, sign=False)} ×10⁻²，最高 {VLAB[hi_v]} {ct(St[f'v1|{hi_v}'], d=2, sign=False)} ×10⁻²；"
        f"gold {ct(St['v1|gold'], d=2, sign=False)}、M0 {ct(St['v1|M0'], d=2, sign=False)}。量级很小：温度 0 下多数 judge×项 重复判定全同（出现分歧的占比 "
        + "、".join(f"{v} {St[f'nondeg|{v}']['est']:.1%}" for v in VERS) + "，图 b 两端）。",
        f"θ 与 2p̂(1−p̂) 的“贴合”是代数恒等式（θ = 2p̂(1−p̂)·R/(R−1)，见 formulas.bernoulli_var_unbiased 的 docstring），"
        "不能拿来检验伯努利假设；图 (c) 只用来展示噪声随 p 的倒 U 形：p̂ 在 0.4–0.6 时 θ 约 0.6，两端为 0。",
        f"伯努利假设的真检验是图 (d)(e)：同一 judge × 项在两个独立臂上，跨臂不一致率 D_cross = {ct(St['dcross|all'], d=2, sign=False)} ×10⁻²，"
        f"臂内 θ = {ct(St['thw|all'], d=2, sign=False)} ×10⁻²；V̂（formulas.invariance_violation，两臂 p 相同时期望 0）= {ct(St['iv|all'], d=2)} ×10⁻²，"
        "CI 不含 0，说明两次运行之间有少量真实漂移（同 prompt、不同调用批次），点估计约为臂内 θ 的 "
        f"{St['iv|all']['est'] / St['thw|all']['est']:.0%}；只有 {n['n_task']['CR']} 个 task，CI 宽。",
        "读法：各版本的噪声机制相同（同一 judge 同温度的独立伯努利抽样），大小随 p 变——改写把更多项推到 p 中间，噪声就大一些；"
        "版本间噪声差（Mk − gold）见第 5 节 (b)：" + "、".join(f"{k_} {ct(St[f'dev1|panel|{k_}'])}{sig(St[f'dev1|panel|{k_}'])}" for k_ in MK) + " ×10⁻²，"
        + (("其中 " + "、".join(k_ for k_ in MK if excl0(St[f"dev1|panel|{k_}"]["ci"])) + " 显著变大，其余不可分辨。")
           if any(excl0(St[f"dev1|panel|{k_}"]["ci"]) for k_ in MK) else "五个突变均不可分辨。")]))
    S_.append(figure(Fg["cross"], f"跨臂表 {len(R['cross_items'])} 行来自 {n['n_task']['CR']} 个 task，CI 宽；对角线 = 两臂同分布时的期望。"))

    # ------------------------------------------------ 2 层②
    S_.append(f"""<h2>2 层② 系统性偏差 μ</h2>{figure(Fg["bias"], f"μ̂_(j,v) = mean_i(y_ij − q̂_i)（formulas.judge_bias；单次判定 y 是 p 的无偏估计）。数据：主网格 {sum(n['J_rows_by_version'].values()):,} 行。(b) 红菱形 Δμ = μ̂_Mk − μ̂_gold 在同一组重抽上相减；绿方块为稳定性臂同人配对的 δ̄_J − δ̄_H（94 产出，只有点估计）。")}""")
    sigd = [k_ for k_ in MK if excl0(St[f"dmu|panel|{k_}"]["ci"])]
    nsig = {k_: sum(excl0(St[f"dmu|{m}|{k_}"]["ci"]) and St[f"dmu|{m}|{k_}"]["est"] < 0 for m in models) for k_ in MK}
    S_.append(ul([
        f"gold 上面板 μ̂ = {ct(St['mu|panel|gold'])} pp（不可分辨）；逐 judge 在 gold 上从 "
        f"{min(St[f'mu|{m}|gold']['est'] for m in models) * 100:+.1f} 到 {max(St[f'mu|{m}|gold']['est'] for m in models) * 100:+.1f} pp，有正有负。",
        "面板 Δμ：" + "；".join(f"{k_} {ct(St[f'dmu|panel|{k_}'])}{sig(St[f'dmu|panel|{k_}'])}" for k_ in MK) + " pp。"
        + f"逐 judge Δμ 显著为负的个数：" + "、".join(f"{k_} {nsig[k_]}/9" for k_ in MK) + "。",
        f"方向：在复合化与粗粒化上 judge 比人类更倾向判“不满足”（μ 变负）——judge 对改写后的判据更严。",
        "独立池设计的混淆：Mk 与 gold 的 q̂ 来自不同标注池、不同项，Δμ 混有“两个池对同类判据的松紧不同”。"
        + ("稳定性臂同人配对（94，" + "、".join(f"{k_} {f94[k_]['n_unit']} 单元" for k_ in f94) + "）："
           + "；".join(f"{k_} δ̄_J = {f94[k_]['mean_dj'] * 100:+.2f} [{f94[k_]['ci_dj'][0] * 100:+.2f}, {f94[k_]['ci_dj'][1] * 100:+.2f}]、"
                      f"δ̄_H = {f94[k_]['mean_dh'] * 100:+.2f} [{f94[k_]['ci_dh'][0] * 100:+.2f}, {f94[k_]['ci_dh'][1] * 100:+.2f}] pp → 配对 Δμ ≈ {f94[k_]['dmu_paired'] * 100:+.2f} pp"
                      for k_ in f94)
           + "。94 没有给差值的 CI，两分量 CI 重叠，配对 Δμ 不可分辨。同一批人看 gold 与 M1 时也降低了“满足”率（δ̄_H 显著为负），"
             "而且降得不比 judge 少；独立池下 M1 的 Δμ（" + ct(St["dmu|panel|M1"]) + " pp）至少有一部分来自“M1 池的人比 gold 池的人松”，"
             "不宜全部读成 judge 偏差。M3–M5 在稳定性臂里没有配对，无法对照。"
             "<b>口径说明（2026-10-13）</b>：94 的人类噪声口径已按 F3.4 命题 3 由合并（s²_pool/n_u）改为不合并"
             "（只用 n_u ≥ 2 的单元，σ̂²_H = ss_u/(df_u·n_u)）——这只影响跟随系数 β 的分母与区间，"
             "本节引用的 δ̄_J、δ̄_H 及其 CI 是逐单元均值，<b>与噪声口径无关、数值未变</b>（逐位相同）。" if f94 else "")]))

    # ------------------------------------------------ 3 层③
    S_.append(f"""<h2>3 层③ 逐项偏差 ε</h2>{figure(Fg["eps"], f"σ̂²_ε = Var_i(p̂ − q̂) − mean[p̂(1−p̂)/(R−1)] − mean[q̂(1−q̂)/(m−1)]（formulas.item_deviation_var），逐 judge × 版本计算后取面板平均（某格不足 {R['meta']['min_n_eps']} 项不进平均）。只用有重复判定且有人类标注的项："
                                                                                      + "、".join(f"{v} {n['RH_items_by_version'][v]}" for v in HV) + " 项。可为负，不截断。")}""")
    S_.append(ul([
        f"gold：观测方差 {ct(St['var_obs|panel|gold'], d=2, sign=False)}，扣 judge 噪声 {St['nj|panel|gold']['est'] * 100:.2f}、"
        f"人类噪声 {St['nh|panel|gold']['est'] * 100:.2f} 后 σ²_ε = {ct(St['s2eps|panel|gold'], d=2, sign=False)}（×10⁻²）：扣掉的噪声约占观测的 "
        f"{(St['nj|panel|gold']['est'] + St['nh|panel|gold']['est']) / St['var_obs|panel|gold']['est']:.0%}，其中人类一侧（5 人）是 judge 一侧（5 次）的 "
        f"{St['nh|panel|gold']['est'] / St['nj|panel|gold']['est']:.1f} 倍。",
        "Δσ²_ε（×10⁻²）：" + "；".join(f"{k_} {ct(St[f'ds2eps|panel|{k_}'])}{sig(St[f'ds2eps|panel|{k_}'])}" for k_ in MK) + "。",
        f"粗粒化让逐项偏差更分散（judge 对有的粗判据更严、有的更松{'' if excl0(St['ds2eps|panel|M5']['ci']) else '；点估计最大但 CI 含 0'}），"
        f"负向化{'反而更集中' if excl0(St['ds2eps|panel|M4']['ci']) else '点估计更集中但 CI 含 0'}；复合化、去自包含点估计为正但 CI 含 0。"
        f"Mk 侧项数少（{min(n['RH_items_by_version'][k_] for k_ in MK)}–{max(n['RH_items_by_version'][k_] for k_ in MK)}），这一层的版本比较只能读方向。"]))

    # ------------------------------------------------ 4 分解
    S_.append("<h2>4 价目表的分解：人类清晰度 vs judge 偏差</h2>")
    S_.append(figure(Fg["decomp"], "恒等式（formulas.agreement_decomposition，单测逐例闭合）：a = 0.5 + |q̂−0.5| + (y−q̂)s，s = sign(q̂−0.5)；"
                     "judge 项 (y−q̂)s 再拆为人类抽样成分 E[(q−q̂)s]（formulas.agreement_human_noise_term，q 的后验均值取按版本拟合的 Beta 先验，"
                     "formulas.beta_binomial_fit）与 judge 自身偏差 E[(p−q)s]（差额）。数据：主网格 9 judge × " + f"{hi['n']:,} 项（876 + {span}）；"
                     "ΔA 为原始一致率差，46 的 AME 另调整了 judge 与强/弱回答，两者口径不同但应同向。"))
    rows = []
    for k_ in MK:
        r = [VLAB[k_]] + [ct(St[f"{x}|{k_}"]) for x in ("dA", "dclarity", "djudge", "dhnoise", "down")]
        r += [f"{a46[nm][k_][0]:+.2f} [{a46[nm][k_][1][0]:+.2f}, {a46[nm][k_][1][1]:+.2f}]" for nm in a46]
        rows.append(r)
    S_.append(table(["突变", "ΔA", "Δ清晰度", "Δjudge 项", "其中 人类抽样", "其中 judge 自身"] + [f"AME：{nm}" for nm in a46], rows))
    if R["ame46_missing"]:
        S_.append("".join(f'<div class="pending">待完成：{_h.escape(nm)}。产出 <code>{p}</code> 尚不存在（46 在 tmux 会话 f11v2_46 中运行），完成后重跑 <code>98_three_layer.py --stage report</code> 即补齐。</div>'
                          for nm, p in R["ame46_missing"]))
    S_.append(ul([
        "核心问题的答案（pp）：" + "；".join(
            f"{VLAB[k_]} 的一致率代价 {ct(St[f'dA|{k_}'])} 中，人类清晰度下降贡献 {ct(St[f'dclarity|{k_}'])}，judge 偏差项贡献 {ct(St[f'djudge|{k_}'])}"
            for k_ in ("M1", "M5")) + "。两项都显著为负：复合化、粗粒化让人类自己更分歧，同时 judge 也更偏离人类倾向。",
        f"judge 偏差项里有一块是人类多数票本身的噪声（q̂ 在多数方向上比 q 更极端，judge 即使按 q 判也会显得不一致）："
        f"M1 {ct(St['dhnoise|M1'])}、M5 {ct(St['dhnoise|M5'])}；扣掉后 judge 自身偏差 M1 {ct(St['down|M1'])}、M5 {ct(St['down|M5'])}。"
        f"按点估计，M1 代价的 {(St['dclarity|M1']['est'] + St['dhnoise|M1']['est']) / St['dA|M1']['est']:.0%}、"
        f"M5 代价的 {(St['dclarity|M5']['est'] + St['dhnoise|M5']['est']) / St['dA|M5']['est']:.0%} 可归到人类一侧（清晰度 + 多数票噪声），其余归 judge。",
        f"去自包含 M3：ΔA = {ct(St['dA|M3'])}（不可分辨），但清晰度项 {ct(St['dclarity|M3'])} 显著为负、judge 自身项 {ct(St['down|M3'])} 为正——"
        "人类在 M3 上更分歧，judge 反而更贴近人类倾向，两者抵消，所以价目表上看不到 M3 的代价。M2、M4 三项均不可分辨。",
        f"只用正式批（去掉 876，{sum(n['J_items_by_version_b4k'].values()):,} 项）复算：" + "；".join(
            f"{k_} ΔA {ct(St[f'dA_b4k|{k_}'])}、Δ清晰度 {ct(St[f'dclarity_b4k|{k_}'])}、judge 自身 {ct(St[f'down_b4k|{k_}'])}" for k_ in ("M1", "M5"))
        + "。正式批上清晰度项占比更大，" + ("、".join(k_ for k_ in ("M1", "M5") if not excl0(St[f"down_b4k|{k_}"]["ci"])) + " 的 judge 自身偏差不再显著"
           if any(not excl0(St[f"down_b4k|{k_}"]["ci"]) for k_ in ("M1", "M5")) else "judge 自身偏差仍显著")
        + "——人类一侧解释的份额对批次口径敏感，结论应以“两者都有”而非精确份额引用。",
        ("与 46 AME 并列：" + "；".join(f"{nm} M1 {a46[nm]['M1'][0]:+.2f}、M5 {a46[nm]['M5'][0]:+.2f}" for nm in a46)
         + "；ΔA 与 AME 同向、量级相近。") if a46 else ""]))

    # ------------------------------------------------ 5 总览
    S_.append(f"""<h2>5 小结：三层的量级</h2>{figure(Fg["overview"], "E[(y − q)²] = E[p(1−p)] + μ² + σ²_ε：① 用 bernoulli_var_unbiased 的项均值、② 用 formulas.squared_mean_unbiased（扣掉 μ̂ 的抽样方差）、③ 同第 3 节；逐 judge × 版本计算后面板平均，数据同第 3 节。紫色横线为单名标注员的 q(1−q) 参照。")}""")
    S_.append(ul([
        "各版本（×10⁻²）：" + "；".join(f"{v} ① {St[f'ev1|panel|{v}']['est'] * 100:.2f} ② {St[f'mu2|panel|{v}']['est'] * 100:.2f} ③ {St[f's2eps|panel|{v}']['est'] * 100:.2f}" for v in HV) + "。",
        ("三层里逐项偏差 ③ 在" + ("全部版本" if all(St[f"s2eps|panel|{v}"]["est"] >= St[f"ev1|panel|{v}"]["est"] for v in HV) else
         "除 " + "、".join(v for v in HV if St[f"s2eps|panel|{v}"]["est"] < St[f"ev1|panel|{v}"]["est"]) + " 外的各版本")
         + "上最大，是 judge–人类分歧的主体；") + f"版本级平移 ② 的平方在 gold 上几乎为 0，M5 最大（{ct(St['mu2|panel|M5'], d=2, sign=False)} ×10⁻²）但 CI 含 0；"
        f"抽样噪声 ① 在 gold 上约为 ③ 的 {St['ev1|panel|gold']['est'] / St['s2eps|panel|gold']['est']:.0%}、在 M5 上约为 {St['ev1|panel|M5']['est'] / St['s2eps|panel|M5']['est']:.0%}。",
        ("改写的效应主要落在 ③（M5 " + ("显著增大" if excl0(St["ds2eps|panel|M5"]["ci"]) else f"点估计增大 {St['ds2eps|panel|M5']['est'] * 100:+.2f} ×10⁻²、CI 含 0") + "）与人类清晰度上，"
         + ("而不是 ①：温度 0 的重复抽样噪声在各版本间不可分辨。" if not any(excl0(St[f"dev1|panel|{k_}"]["ci"]) for k_ in MK) else
            "① 的版本差小得多（" + "、".join(f"{k_} {St[f'dev1|panel|{k_}']['est'] * 100:+.2f}" for k_ in MK if excl0(St[f'dev1|panel|{k_}']['ci'])) + " ×10⁻² 显著，其余不可分辨）。")),
        "读法上的三条限定：(i) μ 只在 judge × 版本 上取一个数，版本内按任务域、回答档位、标注批次的系统性差异都计入 ③——第 6 节把它们细分出来，"
        "挪走的份额很小，③ 的主体确实是逐项的；(ii) 人类噪声按“5 人独立抽自总体”扣除，每批固定的一组人自己的松紧（池效应）扣不掉，会落进 ③，"
        "第 6 节按批次细分看到的就是它；(iii) 占比是平方量的占比：M1 上面板 μ 约 "
        f"{St['mu|panel|M1']['est'] * 100:+.1f} pp，平方后只有 {St['mu|panel|M1']['est'] ** 2 * 100:.2f} ×10⁻²，"
        "但在 rubric 总分、模型排名这类对很多项求和的量上，逐项偏差相互抵消、整体偏不抵消，所以“② 占比小”不等于“② 不重要”。",
        "对论文的含义：价目表里的一致率代价不能整体记成“judge 对改写过敏”；人类在复合化、粗粒化判据上的分歧同时抬高了代价。"]))

    # ------------------------------------------------ 6 μ 细分
    fd = n["finer_dropped"]
    shr = lambda g, v: St[f"share_RH|{g}|{v}"]
    pc = lambda r: f"{r['est'] * 100:+.0f}% [{r['ci'][0] * 100:+.0f}%, {r['ci'][1] * 100:+.0f}%]"
    S_.append(f"""<h2>6 补充：把整体偏细分到组，单题偏里有多少会挪过去</h2>{figure(Fg["finer"],
        "μ̂ 从 judge × 版本 细分到组 g：μ²_细 = Σ w_g(d̄_g² − V̂(d̄_g))，挪走的量 = μ²_细 − μ²_粗（formulas.grouped_mu2；"
        "V̂ 取簇 = task 的簇稳健方差——同一 task 的项相关，按项独立扣会把组越细的口径高估得越多）。"
        "(a) 重复判定项（同第 3、5 节，d = p̂ − q̂），挪走的量 ÷ 同格 σ²_ε，逐 judge × 版本 计算后面板平均；"
        "(b) 主网格单次判定（d = y − q̂，项多但没有 σ²_ε 可作分母）。“任务”口径给每个 task 一个 μ，是能挪走的上限参照。")}""")
    S_.append(ul([
        "按回答档位（强/弱）、任务域、任务域×档位细分：gold 上挪走 " + "、".join(f"{GROUPS[g]} {pc(shr(g, 'gold'))}" for g in ("tier", "domain", "domtier"))
        + "；改写版本上点估计在 −5%…+14% 之间、CI 很宽。judge 并没有“在某个任务域、某一档回答上整体偏松或偏严”这种成块的偏差。",
        f"按标注批次（标注池）细分：gold {pc(shr('batch', 'gold'))}，M1 {pc(shr('batch', 'M1'))}，M5 {pc(shr('batch', 'M5'))}。"
        f"主网格单次判定上，M1 按批次细分增加的 μ²（{St['mv_J|batch|M1']['est'] * 100:.2f} ×10⁻²）与粗 μ² 本身（{St['mu2c_J|M1']['est'] * 100:.2f}）同量级："
        "judge 是同一个，不同批次的“judge − 人”差得不一样，只能来自各批人的松紧不同。这是池效应落进 ③ 的直接证据，也说明层② 的 Δμ（独立池）混有池间差异（第 2 节）。",
        f"按任务细分（上限参照，每个 task 一个 μ）：gold {pc(shr('task', 'gold'))}，M1 {pc(shr('task', 'M1'))}。即使允许每个任务各有一个整体偏，"
        "gold 上也只挪走一成左右，③ 的主体在同一任务内的不同判据、不同回答之间。"
        f"注意：重复判定项里有 {fd['RH']['task']['dropped']:,}/{fd['RH']['task']['n']:,} 个 judge×项 所在 task 在该格只有 1 项，按任务细分时被剔除，这一行只能读量级。",
        "结论：第 5 节“③ 是 judge–人类分歧的主体”在细分后成立；需要修正的是 ③ 的解释——它包含一块标注池效应（按批次可见），不全是 judge 的逐项看法。"]))

    # ------------------------------------------------ 7 第二组人复核（引用 F1.1.2 的产出，不重算）
    f112 = OUT_D / f"100_four_layer_{tag}.json"
    if f112.exists():
        X2 = json.loads(f112.read_text(encoding="utf-8"))
        T, xn = X2["stats"], X2["n"]
        S_.append("<h2>7 补充：换一组人来标，单题偏还在吗</h2>" + ul([
            f"稳定性臂已回收各波的标注员与 G 系列完全不重叠（{xn['pool2']['n_annotators']} 人）；与主批次重合且第二组 ≥ 2 人的项 {xn['X_items']['all']} 个"
            f"（gold {xn['X_items']['gold']}、M1 {xn['X_items']['M1']}、M2 {xn['X_items']['M2']}），第二组同人同项重复只留最早一波。",
            f"两组人之间超出二项抽样噪声的分歧 E[(q̂₁ − q̂₂)²] − 两侧噪声 = {ct(T['xp_excess|all'])} ×10⁻²；"
            f"主批次 5 人自己的整组偏离 σ²_ρ₁ = {ct(T['xp_rho1|all'])} ×10⁻²（不大于 0）；同一批项上所有 judge 共享的偏离 σ²_η = {ct(T['etaJov|all'], sign=False)} ×10⁻²。",
            f"(q̂₂ − q̂₁) 对 (judge − q̂₁) 的回归斜率 {ct(T['xp_slope|all'], k=1)}：若共享偏全是主批次那组人的错应接近 "
            f"{T['xp_slope_null|all']['est'] + T['etaJov|all']['est'] / T['xp_var_gap|all']['est']:.2f}，若全是 judge 的应接近 {T['xp_slope_null|all']['est']:.2f}。"
            "实测不高于后者：judge 与主批次人类分歧的地方，换一组人多半仍站在人这边。",
            f"结论：③ 里 judge 一起偏离人类的那一块不是主批次标注员的错。进一步把 ③ 拆成 judge 共享 / judge 独有，见 "
            f'<a href="2026-10-10-F1.1.2-四层模型-技术版.html">F1.1.2 四层模型</a>（数字取自 <code>{f112.relative_to(ROOT)}</code>）。']))

    # ------------------------------------------------ 8 附节：循环性上界（引用 87 的产出，不重算）
    S_.append(circularity_section(tag))

    # ------------------------------------------------ 生成脚本
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/98_three_layer.py --stage compute</code>", "装载 + 联合任务簇 bootstrap（约 30 秒）", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/98_three_layer.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/87_circularity_bound.py</code>", "附节 8 循环性上界（同一装载函数 load_human / load_single）", f"<code>results/analysis/87_circularity_bound_{tag}.json</code>"],
        ["<code>lib/formulas.py</code>（2026-10-10 三层模型段）", "bernoulli_var_unbiased、judge_bias、item_deviation_var、majority_agreement、agreement_decomposition、agreement_human_noise_term、squared_mean_unbiased、grouped_mu2；circularity_excess（附节 8）", "单测 <code>tests/test_three_layer.py</code>、<code>tests/test_formulas.py</code>"],
        ["<code>lib/stats.py</code>", "joint_cluster_bootstrap、percentile_ci", "同上"],
        ["引用", "同人配对保真；46 AME", f"<code>results/analysis/{F94.name}</code>；" + "；".join(f"<code>{p.relative_to(ROOT)}</code>" for p in list(F46.values()) + [OUT_D / f"46_mixed_effects_{tag}.json"])],
        ["输入", "人类与 judge", f"<code>results/human/rubric_sensitivity_876_final.jsonl</code>；<code>{hi['merged_file']}</code>；<code>results/judge/&lt;slug&gt;/results.jsonl</code>；<code>results/judge/{{noisefloor_t0,stability_t0,m0_t0}}/</code>"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F1.1.1 三层模型</title><style>{CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    out_html.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB，{time.time() - t0:.0f}s）")


def main() -> None:
    global B
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--b", type=int, default=B, help="调试用；正式产出 B = 2000")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    B = a.b
    m96 = load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    tag = m96.tag_of(list(libio.latest_batch_files(LABEL_D)))
    out_json = Path(a.out_json) if a.out_json else OUT_D / f"98_three_layer_{tag}.json"
    if a.stage == "compute":
        stage_compute(out_json)
    else:
        stage_report(out_json, Path(a.out))


if __name__ == "__main__":
    main()
