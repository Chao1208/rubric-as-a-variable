#!/usr/bin/env python3
"""F2.3 同义改写（M0）的人类对照：意思不变的改写，人会不会改判？judge 在 M0 上多翻的部分是不是 judge 独有的？

撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:50
修订：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:15（第 4.1 节：选题不对称，只读 123 json，不改既有口径）
openspec：`openspec/changes/methodology-invariance-fidelity/`（tasks 10）

数据
    人类 M0：G9 / G10（`117_intake_g9g10.py` 的匿名解析件 `data/human_labels/g9g10_m0_20261014.jsonl`）。
        稳定性臂的 232 个单元 u = (family, strength)，每个单元 M0 由一组 5 人标、gold 由另一组 5 人标（交叉平衡：
        F1 半的 M0 在 G9、gold 在 G10；F2 反过来）。M0 人工认证不通过的 2 条判据（98.M0_CHECK）主分析剔除，
        含它们的 232 单元版本作敏感性对照。
    judge M0：`stability_t0` 臂（9 judge × gold / M0 × R≈5，温度 0），同一批单元。
    第三组人：G9/G10 的 gold 判定项与稳定性臂 S_a 相同，标注员与 G1–G8、稳定性臂 25 人都不重叠（117 第 4 项）。
口径（全部调用 lib，不在本脚本重写公式）
    人类移动        formulas.rewrite_vote_shift（未扣池效应，与 F2.1 §3.1 的 M1–M4 同口径）；
                    formulas.pool_adjusted_vote_shift（交叉平衡扣两池均匀松紧差 ĉ，`crossover_pool_effect`）
    多数票改判      实测 vs "判据不变、只换一组人"的预期 formulas.majority_flip_chance（gold 的 Beta-二项先验取 F2.1 json）
    人类 Δflip      formulas.cross_group_flip_excess（随机一人 vs 随机一人的改判率 − gold 组内两人不一致率）
    judge Δflip     同一函数作用在 judge 的重复判定计数上：改判率 = 全配对不一致率（stats.cross_discordance），
                    抖动 = gold 上同一 judge 重跑两两不一致率（stats.discordance）；与 F2.2 的 Δflip = 改判率 − 重跑抖动同一泛函
    judge 移动      逐 judge：shift_noise_var + squared_mean_unbiased / single_shot_item_var（= mean invariance_violation）；
                    面板 9 judge 平均 formulas.panel_shift
    方向表          formulas.pair_direction_table（人 5 票多数 vs judge 面板平均倾向 > 0.5）
    保真            identifiability.fidelity_from_noise（β̂ / 分母 / Frisch / 一致性量）+ fieller_set；formulas.beta_identifiable
                    δ̂_H 噪声 = 两侧二项噪声（两侧不同人，design.md 第 4 节"M0 用 shift_noise_var 口径"）
    ω_Mk − ω_M0     M1/M2 的单元来自 94（同人配对，94.load_human / human_units / judge_units），与 M0 取共同单元；
                    两侧 β 都只有 Frisch 部分识别区间时，报 ω 均值之差的区间（区间的像）与不依赖 β 的部分 E δ_J,k − E δ_J,0
    三组人参照      identifiability.xpool_stats（第一组 G1–G8 / 第二组 稳定性臂 / 第三组 G9/G10 gold，三组都覆盖的 gold 项上；
                    judge 侧用主网格 9 judge 单次判定，同 F1.1.2 第 4 节）
CI：任务簇 bootstrap（簇 = task，B = 2000），各表联合重抽（stats.joint_cluster_bootstrap）；差值在同一组重抽上相减。
产出：results/analysis/118_m0_human.json；Project/experiment_reports/2026-10-14-F2.3-同义改写的人类对照-技术版.html
用法（工作区根目录）
    .venv/bin/python experiments/analysis/118_m0_human.py --stage compute
    .venv/bin/python experiments/analysis/118_m0_human.py --stage report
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
from lib import formulas as F, grid, identifiability as I, ids, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m98 = _load("m98", "experiments/analysis/98_three_layer.py")
m94 = _load("m94", "experiments/analysis/94_fidelity.py")
m100 = _load("m100", "experiments/analysis/100_four_layer.py")

G9G10 = REPO / "data/human_labels/g9g10_m0_20261014.jsonl"
JUDGE_ARM = REPO / "results/judge/stability_t0"
F21_JSON = REPO / "results/analysis/101_human_instability.json"
F22_JSON = REPO / "results/analysis/102_judge_instability.json"
F112_JSON = REPO / "results/analysis/100_four_layer_g1g8.json"
F94_JSON = libio.latest_fidelity_json(REPO / "results/analysis")   # 2026-10-16 起不写死 _w12
OUT = REPO / "results/analysis/118_m0_human.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-14-F2.3-同义改写的人类对照-技术版.html"
PLAIN = "2026-10-14-F2.3-同义改写的人类对照-人话版.html"
AUTHOR = "develop agent（G9/G10 入库与 M0 分析）"
REP = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]   # 同 F2.1 / F2.2 的代表 judge
MKS = ["M1", "M2"]
B, SEED = 2000, 20261014
GRP = {"G9": 1.0, "G10": -1.0}       # sign：M0 由 G9 标 → +1（F1 半），由 G10 标 → −1（F2 半）


# ================================================================ 装载
def load_units(models: list) -> tuple[pd.DataFrame, dict]:
    """G9/G10 + stability_t0 → 每单元一行：人类 kg/km（5 票里判满足数）、sign、task；
    逐 judge 计数 KG_j/RG_j/KM_j/RM_j；面板 δ̂_J / 噪声 / 平均倾向；94 的 M1/M2 单元量（无则 NaN）。"""
    fails = {k for k, v in json.loads(m98.M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}
    rows = libio.read_jsonl(G9G10)
    by = {}
    for r in rows:
        k = sum(x == "MET" for x in r["labels"])
        m = sum(x in ("MET", "UNMET") for x in r["labels"])
        u = by.setdefault(r["unit"], {"unit": r["unit"], "family_id": r["family_id"], "strength": r["strength"],
                                      "task": r["task_id"], "category": r["category"], "half": r["half"]})
        if r["version"] == "M0":
            u |= {"km": k, "mm": m, "sign": GRP[r["group"]], "m0_item": r["item_id"],
                  "cert_fail": ids.criterion_id_of(r["item_id"]) in fails}
        else:
            u |= {"kg": k, "mg": m, "gold_item": r["item_id"], "gold_group": r["group"]}
    U = pd.DataFrame(by.values()).sort_values("unit").reset_index(drop=True)
    assert (U["mg"] == 5).all() and (U["mm"] == 5).all() and len(U) == 232
    D = {m: libio.draws_by_item(JUDGE_ARM / ids.model_slug(m) / "results.jsonl", drop_ca=True, on_error="skip") for m in models}
    met = lambda dr: sum(x == "MET" for x in dr)  # noqa: E731
    pm, pdl, pno, pg, pk, pnj = [], [], [], [], [], []
    for j, m in enumerate(models):
        g = [D[m].get(i, []) for i in U["gold_item"]]
        k = [D[m].get(i, []) for i in U["m0_item"]]
        U[f"KG{j}"], U[f"RG{j}"] = [met(x) for x in g], [len(x) for x in g]
        U[f"KM{j}"], U[f"RM{j}"] = [met(x) for x in k], [len(x) for x in k]
        U[f"V{j}"] = [np.nan if (v := F.invariance_violation(a, b)) is None else v for a, b in zip(g, k)]
        U[f"DP{j}"] = [F.propensity(b)[0] - F.propensity(a)[0] if a and b else np.nan for a, b in zip(g, k)]
    for _, r in U.iterrows():
        pairs = [(D[m].get(r["gold_item"], []), D[m].get(r["m0_item"], [])) for m in models]
        ps = F.panel_shift(pairs)
        pdl.append(ps["delta"] if ps else np.nan)
        pno.append(ps["noise_var"] if ps else np.nan)
        pnj.append(ps["n_judges"] if ps else 0)
        ok = [(a, b) for a, b in pairs if a and b]
        pg.append(np.mean([F.propensity(a)[0] for a, _ in ok]))
        pk.append(np.mean([F.propensity(b)[0] for _, b in ok]))
    U["dj"], U["nj"], U["n_judges"], U["pbar_g"], U["pbar_k"] = pdl, pno, pnj, pg, pk
    # 94：M1/M2 的同人配对人类移动 + stability_t0 judge 移动（同 94 口径，全部已回收波次）
    H94 = m94.human_units(m94.load_human(m94.HUMAN_GLOB, set()))
    J94, _ = m94.judge_units(models)
    for mk in MKS:
        hd, jd, jn = [], [], []
        for f, s in zip(U["family_id"], U["strength"]):
            h, jj = H94.get((f, s), {}).get(mk), J94.get((f, s), {}).get(mk)
            ok = h is not None and jj is not None
            hd.append(h["delta"] if ok else np.nan)
            jd.append(jj["delta"] if ok else np.nan)
            jn.append(jj["noise"] if ok else np.nan)
        U[f"dh_{mk}"], U[f"dj_{mk}"], U[f"nj_{mk}"] = hd, jd, jn
    info = {"n_units": len(U), "n_cert_fail": int(U["cert_fail"].sum()), "cert_fail_units": sorted(U.loc[U["cert_fail"], "unit"]),
            "n_task": int(U["task"].nunique()), "by_half": U["half"].value_counts().to_dict(),
            "judge_units_R2": {ids.model_slug(m): int(((U[f"RG{j}"] >= 2) & (U[f"RM{j}"] >= 1)).sum()) for j, m in enumerate(models)},
            "judge_R_m0": {ids.model_slug(m): {str(k): int(v) for k, v in U[f"RM{j}"].value_counts().sort_index().items()}
                           for j, m in enumerate(models)},
            "common_units": {mk: int(U[f"dh_{mk}"].notna().sum()) for mk in MKS}}
    return U, info


def load_three_pools(models: list, U: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """gold 项 × 三组人：第一组 G1–G8（98.load_human）、第二组 稳定性臂（100.load_second_pool）、第三组 G9/G10 gold；
    judge 用主网格 9 judge 单次判定（100.ensemble_table，m ≥ 2）。→ (三组都覆盖的表 X3, 前两组覆盖的 F1.1.2 口径表 X2, 元信息)。"""
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, _ = m98.load_human(m96)
    J, _ = m98.load_single(H, models)
    E = m100.ensemble_table(J, models)
    g2, pinfo = m100.load_second_pool(H)
    g3 = U.set_index("gold_item")[["kg", "mg", "half", "gold_group"]].rename(columns={"kg": "k3", "mg": "m3"})
    g3["q3"] = g3["k3"] / g3["m3"]
    E = E[E["version"] == "gold"]
    X2 = E.join(g2, on="item_id", how="inner")
    X2 = X2[X2["m2"] >= 2].reset_index(drop=True)
    X3 = X2.join(g3, on="item_id", how="inner").reset_index(drop=True)
    info = {"pool2": pinfo, "n_X2": len(X2), "n_X3": len(X3), "n_task_X3": int(X3["task"].nunique()),
            "gold_units_not_in_X3": int(len(g3) - len(X3)),
            "m1_X3": {str(k): int(v) for k, v in X3["m"].value_counts().items()},
            "m2_X3": {str(k): int(v) for k, v in X3["m2"].value_counts().items()}}
    return X3, X2, info


# ================================================================ 统计量
HK = ["qg", "qk", "raw_shift", "raw_mu2", "raw_s2", "raw_net", "noise", "pool", "shift", "mu2", "s2", "net",
      "mean_pos", "mean_neg", "flip", "flip0", "xflip", "down", "pflip", "pjit", "pexcess", "u50g", "u50k"]
JK = ["flip", "jit", "excess", "dp", "V"]
DK = ["n_hflip", "jflip", "follow", "nonfollow", "reverse", "extra"]


def spec_units(U: pd.DataFrame, nj: int, prior_gold: tuple, tag: str, mask: np.ndarray) -> m98.Spec:
    """单元表上的人类 M0 移动、逐 judge 与面板的 M0 移动、两者之差（同一组重抽）。tag：h_<k>|<tag> 等。"""
    kg, km, sg = U["kg"].to_numpy(float), U["km"].to_numpy(float), U["sign"].to_numpy(float)
    m5 = np.full(len(U), 5.0)
    null = np.array([F.majority_flip_chance(int(a), 5, *prior_gold, n_new=5) for a in kg])
    hb, hm = kg > 2.5, km > 2.5
    KG = U[[f"KG{j}" for j in range(nj)]].to_numpy(float); RG = U[[f"RG{j}" for j in range(nj)]].to_numpy(float)
    KM = U[[f"KM{j}" for j in range(nj)]].to_numpy(float); RM = U[[f"RM{j}" for j in range(nj)]].to_numpy(float)
    DP, V = U[[f"DP{j}" for j in range(nj)]].to_numpy(float), U[[f"V{j}" for j in range(nj)]].to_numpy(float)
    okj = (RG >= 2) & (RM >= 1)
    dj, njv = U["dj"].to_numpy(float), U["nj"].to_numpy(float)
    jb, jm = U["pbar_g"].to_numpy() > .5, U["pbar_k"].to_numpy() > .5
    names = ([f"h_{k}|{tag}" for k in HK] + [f"j_{k}|{j}|{tag}" for j in range(nj) for k in JK]
             + [f"p_{k}|{tag}" for k in ("flip", "jit", "excess", "dj", "net", "mu2", "s2")]
             + [f"d_{k}|{tag}" for k in DK] + [f"x_excess|{j}|{tag}" for j in range(nj)] + [f"x_excess|panel|{tag}"]
             + [f"x_net|{j}|{tag}" for j in range(nj)] + [f"x_net|panel|{tag}"])

    def fn(idx):
        r = idx[mask[idx]]
        hs = F.rewrite_vote_shift(kg[r], m5[r], km[r], m5[r])
        pa = F.pool_adjusted_vote_shift(kg[r], m5[r], km[r], m5[r], sg[r])
        cp = F.crossover_pool_effect((km[r] - kg[r]) / 5, sg[r])
        fl = (hb[r] != hm[r]).astype(float)
        ce = F.cross_group_flip_excess(kg[r], m5[r], km[r], m5[r])
        h = [kg[r].mean() / 5, km[r].mean() / 5, hs["shift"], hs["mu2"], hs["s2"], hs["net"], hs["noise"],
             pa["pool"], pa["shift"], pa["mu2"], pa["s2"], pa["net"], cp["mean_pos"], cp["mean_neg"],
             fl.mean(), null[r].mean(), fl.mean() - null[r].mean(),
             (hb[r] & ~hm[r]).sum() / fl.sum() if fl.sum() else np.nan,
             ce["flip"], ce["jitter"], ce["excess"], np.isin(kg[r], [0, 5]).mean(), np.isin(km[r], [0, 5]).mean()]
        jj = []
        for j in range(nj):
            rr = r[okj[r, j]]
            e = F.cross_group_flip_excess(KG[rr, j], RG[rr, j], KM[rr, j], RM[rr, j])
            jj += [e["flip"], e["jitter"], e["excess"], np.nanmean(DP[r, j]), np.nanmean(V[r, j])]
        J = np.array(jj).reshape(nj, len(JK))
        pmu, ps2 = F.squared_mean_unbiased(dj[r]), F.single_shot_item_var(dj[r], 0.0, njv[r])
        p = [J[:, 0].mean(), J[:, 1].mean(), J[:, 2].mean(), dj[r].mean(), pmu + ps2, pmu, ps2]
        t = F.pair_direction_table(hb[r], hm[r], jb[r], jm[r])
        d = [t["n_hflip"], float((jb[r] != jm[r]).mean()), t["follow"], t["nonfollow"], t["reverse"], t["extra"]]
        x = list(J[:, 2] - ce["excess"]) + [p[2] - ce["excess"]] + list(J[:, 4] - pa["net"]) + [p[4] - pa["net"]]
        return np.array(h + jj + p + d + x, float)
    return m98.Spec(names, fn)


FK = ["C", "V_H", "denom", "beta", "lo", "hi", "cons", "mean_dh", "mean_dj", "om_lo", "om_hi"]


def spec_fidelity(U: pd.DataFrame, mask: np.ndarray, adjust: bool, tag: str) -> m98.Spec:
    """M0 的保真：δ̂_H = q̂_M0 − q̂_gold（adjust：扣交叉平衡池效应 ĉ，每次重抽重估），噪声 = 两侧二项噪声；
    `identifiability.fidelity_from_noise`。ω 均值在 β 的 Frisch 区间上的像 [om_lo, om_hi]（β 不可识别时用）。"""
    kg, km, sg = U["kg"].to_numpy(float), U["km"].to_numpy(float), U["sign"].to_numpy(float)
    hn = F.bernoulli_var_unbiased(kg / 5, 5) / 5 + F.bernoulli_var_unbiased(km / 5, 5) / 5
    dj, njv = U["dj"].to_numpy(float), U["nj"].to_numpy(float)
    names = [f"f_{k}|{tag}" for k in FK]

    def fn(idx):
        r = idx[mask[idx]]
        d = (km[r] - kg[r]) / 5
        dh = F.crossover_pool_effect(d, sg[r])["adjusted"] if adjust else d
        e = I.fidelity_from_noise(dj[r], dh, njv[r], hn[r])
        om = [dj[r].mean() - b * dh.mean() for b in (e["lo"], e["hi"]) if b is not None]
        return np.array([e["cov"], e["var_h"], e["denom"], np.nan if e["beta"] is None else e["beta"],
                         np.nan if e["lo"] is None else e["lo"], np.nan if e["hi"] is None else e["hi"], e["cons"],
                         dh.mean(), dj[r].mean(), min(om) if om else np.nan, max(om) if om else np.nan], float)
    return m98.Spec(names, fn)


OK_ = ["dj_k", "dj_0", "dh_k", "dh_0", "dj_diff", "lo_k", "hi_k", "lo_0", "hi_0", "omd_lo", "omd_hi"]


def spec_omega_diff(U: pd.DataFrame, mask: np.ndarray, mk: str) -> m98.Spec:
    """ω_Mk − ω_M0（同一批单元逐单元相减 = 均值之差）。两侧 β 都只有 Frisch 部分识别区间：
    E ω_k − E ω_0 = (E δ_J,k − E δ_J,0) − (β_k E δ_H,k − β_0 E δ_H,0)，在 β_k × β_0 的区间积上取极值（线性 → 四个角）。
    M0 的 δ̂_H 扣池效应；Mk 的 δ̂_H 为 94 的同人配对。"""
    kg, km, sg = U["kg"].to_numpy(float), U["km"].to_numpy(float), U["sign"].to_numpy(float)
    dj0, nj0 = U["dj"].to_numpy(float), U["nj"].to_numpy(float)
    dhk, djk, njk = (U[f"{c}_{mk}"].to_numpy(float) for c in ("dh", "dj", "nj"))
    m2 = mask & np.isfinite(dhk)
    names = [f"o_{k}|{mk}" for k in OK_]

    def fn(idx):
        r = idx[m2[idx]]
        dh0 = F.crossover_pool_effect((km[r] - kg[r]) / 5, sg[r])["adjusted"]
        fk, f0 = I.frisch_bounds(djk[r], dhk[r], njk[r]), I.frisch_bounds(dj0[r], dh0, nj0[r])
        a, b = djk[r].mean(), dj0[r].mean()
        hk, h0 = dhk[r].mean(), dh0.mean()
        if None in (fk["lo"], f0["lo"]):
            cs = [np.nan]
        else:
            cs = [(a - bk * hk) - (b - b0 * h0) for bk in (fk["lo"], fk["hi"]) for b0 in (f0["lo"], f0["hi"])]
        g = lambda v: np.nan if v is None else v  # noqa: E731
        return np.array([a, b, hk, h0, a - b, g(fk["lo"]), g(fk["hi"]), g(f0["lo"]), g(f0["hi"]), min(cs), max(cs)], float)
    return m98.Spec(names, fn)


XK = ["eta1", "eta2", "eta3", "x12", "x13", "x23", "d21", "d31", "d32", "s2rho1", "s2rho2", "s2rho3",
      "cov1", "cov2", "cov3", "q1", "q2", "q3", "vq1", "vq2", "vq3", "dcov13", "dcov12", "dcov32", "dvq31", "dvq21",
      "n13_shift", "n13_s2", "n13_net", "n13_excess", "n13_mflip", "n13_mflip0",
      "n12_shift", "n12_net", "n12_excess", "n23_shift", "n23_net", "n23_excess"]


def spec_pools(X: pd.DataFrame, nj: int, tag: str, prior_gold: tuple, by_half: bool = False) -> m98.Spec:
    """三组人参照下的 σ̂²_η（identifiability.xpool_stats 两两调用）：eta_k 以第 k 组人为参照（扣该组二项噪声），
    x_kl 两组交叉（不扣噪声）；d_kl = eta_k − eta_l；s2rho_k 第 k 组整组偏离方差（与第一组配对时）；
    cov_k = Cov(judge 面板均值, q̂_k)（F3.4 评审 B1 拆出的驱动项）；vq_k = Var(q̂_k) − h̄_k（第 k 组 q 的真方差，含整组偏离）；
    q_k 各组满足率；η̂_k ≈ K − 2cov_k + vq_k，故 d_kl ≈ (vq_k − vq_l) − 2(cov_k − cov_l)。
    n<kl>_*："判据一字不动、只换一组人"的零对照——同一 gold 项上第 k 组 → 第 l 组，套与 M0 相同的函数
    （`rewrite_vote_shift` 的 shift / σ²_Δ / 净移动、`cross_group_flip_excess`、多数票改判 vs `majority_flip_chance`）。
    by_half：版本内去均值改成按 G9/G10 半去均值。"""
    Y = X[[f"y{j}" for j in range(nj)]].to_numpy(float)
    Q = [X[c].to_numpy(float) for c in ("q", "q2", "q3")]
    M = [X[c].to_numpy(float) for c in ("m", "m2", "m3")]
    hv = X["half"].map({"F1": 0, "F2": 1}).to_numpy() if by_half else None
    K = [np.rint(Q[k] * M[k]) for k in range(3)]
    H_ = [Q[k] * (1 - Q[k]) / (M[k] - 1) for k in range(3)]
    null13 = np.array([F.majority_flip_chance(int(a), 5, *prior_gold, n_new=5) for a in K[0]])
    names = [f"x_{k}|{tag}" for k in XK]

    def nul(a, b, idx):
        s = F.rewrite_vote_shift(K[a][idx], M[a][idx], K[b][idx], M[b][idx])
        e = F.cross_group_flip_excess(K[a][idx], M[a][idx], K[b][idx], M[b][idx])
        return s, e

    def fn(idx):
        v = None if hv is None else hv[idx]
        a = I.xpool_stats(Y[idx], Q[0][idx], M[0][idx], Q[1][idx], M[1][idx], version=v)
        b = I.xpool_stats(Y[idx], Q[0][idx], M[0][idx], Q[2][idx], M[2][idx], version=v)
        c = I.xpool_stats(Y[idx], Q[1][idx], M[1][idx], Q[2][idx], M[2][idx], version=v)
        yb = Y[idx].mean(1)
        cv = [float(np.cov(yb, Q[k][idx])[0, 1]) for k in range(3)]
        e1, e2, e3 = a["eta1"], a["eta2"], b["eta2"]
        vq = [float(np.var(Q[k][idx], ddof=1) - H_[k][idx].mean()) for k in range(3)]
        s13, e13 = nul(0, 2, idx)
        s12, e12 = nul(0, 1, idx)
        s23, e23 = nul(1, 2, idx)
        odd = (M[2][idx] % 2 == 1)
        mf = float(((K[0][idx] > 2.5) != (K[2][idx] > M[2][idx] / 2))[odd].mean())
        return np.array([e1, e2, e3, a["etax"], b["etax"], c["etax"], e2 - e1, e3 - e1, e3 - e2,
                         a["s2rho1"], a["s2rho2"], b["s2rho2"]] + cv + [Q[k][idx].mean() for k in range(3)] + vq
                        + [cv[0] - cv[2], cv[0] - cv[1], cv[2] - cv[1], vq[2] - vq[0], vq[1] - vq[0],
                           s13["shift"], s13["s2"], s13["net"], e13["excess"], mf, float(null13[idx][odd].mean()),
                           s12["shift"], s12["net"], e12["excess"], s23["shift"], s23["net"], e23["excess"]], float)
    return m98.Spec(names, fn)


def spec_pair_excess(P: pd.DataFrame) -> m98.Spec:
    """F2.1 §3.1 的 M1–M4 配对单元（两侧不同批 5 人）上的人类 Δflip（cross_group_flip_excess），与 M0 同一函数。"""
    PV = ["M1", "M2", "M3", "M4"]
    vi = P["version"].map({v: k for k, v in enumerate(PV)}).to_numpy()
    kg, kk = P["kg"].to_numpy(float), P["kk"].to_numpy(float)
    m5 = np.full(len(P), 5.0)
    names = [f"pp_{k}|{v}" for k in ("pflip", "pjit", "pexcess") for v in PV]

    def fn(idx):
        o = np.full((3, len(PV)), np.nan)
        for c in range(len(PV)):
            r = idx[vi[idx] == c]
            if len(r):
                e = F.cross_group_flip_excess(kg[r], m5[r], kk[r], m5[r])
                o[:, c] = [e["flip"], e["jitter"], e["excess"]]
        return o.ravel()
    return m98.Spec(names, fn)


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    models = grid.panel(m98.PANEL)
    nj = len(models)
    U, uinfo = load_units(models)
    X3, X2, xinfo = load_three_pools(models, U)
    m101 = _load("m101", "experiments/analysis/101_human_instability.py")
    I_, _, _ = m101.load_main()
    P = m101.paired_table(I_)
    F21 = json.loads(F21_JSON.read_text("utf-8"))
    prior = tuple(F21["priors"]["gold"])
    main = ~U["cert_fail"].to_numpy()
    allu = np.ones(len(U), bool)
    print(f"[装载] 单元 {len(U)}（认证通过 {main.sum()}）；三组人 gold 项 {len(X3)}；F2.1 配对 {len(P)}（{time.time() - t0:.0f}s）", flush=True)
    specs = {"um": ("U", spec_units(U, nj, prior, "main", main)), "ua": ("U", spec_units(U, nj, prior, "all", allu)),
             "fa": ("U", spec_fidelity(U, main, True, "adj")), "fr": ("U", spec_fidelity(U, main, False, "raw")),
             "o1": ("U", spec_omega_diff(U, main, "M1")), "o2": ("U", spec_omega_diff(U, main, "M2")),
             "x3": ("X3", spec_pools(X3, nj, "x3", prior)), "x3h": ("X3", spec_pools(X3, nj, "x3h", prior, by_half=True)),
             "pp": ("P", spec_pair_excess(P))}
    tabs = {"U": U, "X3": X3, "P": P}
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    print(f"[点估计] {len(point)} 个；联合重抽 B={B}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                          {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                          b=B, rng=np.random.default_rng(SEED))
    col = {name: draws[nm][:, c] for nm, (tb, sp) in specs.items() for c, name in enumerate(sp.names)}
    # 与 F2.2 对照的派生量：人类 M0 Δflip 与 F2.1 M1–M4 的人类 Δflip 之差（同一组重抽）
    for v in ("M1", "M2", "M3", "M4"):
        point[f"pp_vs0|{v}"] = point[f"pp_pexcess|{v}"] - point["h_pexcess|main"]
        col[f"pp_vs0|{v}"] = col[f"pp_pexcess|{v}"] - col["h_pexcess|main"]
    # 人类 M0 − "只换一组人"零对照（同一 gold 项第一组 → 第三组）；judge 的 M0 专属 Δflip − 人的（同一组重抽）
    der = {"z_s2_vs_null": ("h_s2|main", "x_n13_s2|x3", 1), "z_excess_vs_null": ("h_pexcess|main", "x_n13_excess|x3", 1),
           "z_xflip_null": ("x_n13_mflip|x3", "x_n13_mflip0|x3", 1), "z_denom_minus_null": ("f_denom|adj", "x_n13_s2|x3", 1)}
    for nm, (a, b, _) in der.items():
        point[nm], col[nm] = point[a] - point[b], col[a] - col[b]
    point["z_mflip_vs_null"] = point["h_xflip|main"] - point["z_xflip_null"]
    col["z_mflip_vs_null"] = col["h_xflip|main"] - col["z_xflip_null"]
    for j in list(range(nj)) + ["panel"]:
        a = "p_excess|main" if j == "panel" else f"j_excess|{j}|main"
        point[f"z_spec|{j}"] = point[a] - point["z_excess_vs_null"]
        col[f"z_spec|{j}"] = col[a] - col["z_excess_vs_null"]
    res = {}
    for name, c in col.items():
        lo, hi = S.percentile_ci(c)
        res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(c).sum())}
    fid = {}
    for tag in ("adj", "raw"):
        c, d = col[f"f_C|{tag}"], col[f"f_denom|{tag}"]
        ok = np.isfinite(c) & np.isfinite(d)
        fs = I.fieller_set(point[f"f_C|{tag}"], point[f"f_denom|{tag}"], float(np.var(c[ok])), float(np.var(d[ok])),
                           float(np.cov(c[ok], d[ok])[0, 1]))
        lo = res[f"f_denom|{tag}"]["ci"][0]
        fid[tag] = {"fieller": fs, "identifiable": bool(lo is not None and F.beta_identifiable(lo)),
                    "frisch_outer": [res[f"f_lo|{tag}"]["ci"][0], res[f"f_hi|{tag}"]["ci"][1]]}
    # F2.2 的 judge M0 数字（只读），对照"+1.6 pp"出自同一口径还是不同口径
    F22 = json.loads(F22_JSON.read_text("utf-8"))["stats"]
    f22 = {k: F22[k] for k in ("pr_dflip|M0", "pr_j1flip|M0", "pr_mflip|M0", "pr_dp|M0", "rp_within|gold", "rp_within|M0")}
    f22["dflip_rep"] = {md: F22[f"dflip|{models.index(md)}|M0"] for md in REP}
    F21s = F21["stats"]
    f21 = {f"{k}|{v}": F21s[f"pv_{k}|{v}"] for k in ("qg", "qk", "shift", "mu2", "s2", "net", "noise", "flip", "flip0", "xflip", "down")
           for v in ("M1", "M2", "M3", "M4")}
    f112 = json.loads(F112_JSON.read_text("utf-8"))["stats"] if F112_JSON.exists() else {}
    f112 = {k: f112[k] for k in ("xe_eta1|gold", "xe_eta2|gold", "xe_etax|gold", "xe_eta2_minus_eta1|gold",
                                 "xe_eta1|all", "xe_eta2|all", "xe_eta2_minus_eta1|all") if k in f112}
    f94 = json.loads(F94_JSON.read_text("utf-8"))
    f94 = {mk: {"identifiable": e["identifiable"], "frisch": [e["by_mode"]["unpooled"]["frisch_lo"], e["by_mode"]["unpooled"]["frisch_hi"]],
                "fieller": e["fieller"]["unpooled"], "mean_dh": e["mean_dh"], "mean_dj": e["mean_dj"], "n_unit": e["n_unit"]}
           for mk, e in f94["by_mut"].items() if e}
    pts = {"dh": ((U["km"] - U["kg"]) / 5).round(3).tolist(), "dj": U["dj"].round(4).tolist(), "sign": U["sign"].tolist(),
           "cert_fail": U["cert_fail"].tolist()}
    trans = np.histogram2d(U.loc[main, "kg"], U.loc[main, "km"], bins=[np.arange(7) - .5] * 2)[0].astype(int).tolist()
    x3pts = {"q1": X3["q"].round(3).tolist(), "q2": X3["q2"].round(3).tolist(), "q3": X3["q3"].round(3).tolist(),
             "jbar": X3[[f"y{j}" for j in range(nj)]].mean(axis=1).round(4).tolist()}
    out = {"meta": {"script": "experiments/analysis/118_m0_human.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": B, "seed": SEED, "cluster": "task",
                    "models": models, "rep": REP, "prior_gold_from": str(F21_JSON.relative_to(ROOT)),
                    "inputs": [str(G9G10.relative_to(ROOT)), str(JUDGE_ARM.relative_to(ROOT)), "data/human_labels/stability_wave*_*.jsonl",
                               "data/human_labels/batch4k_g*_*.jsonl（每组最新）"],
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"units": uinfo, "pools": xinfo, "P_by_version": {v: int((P["version"] == v).sum()) for v in ("M1", "M2", "M3", "M4")},
                 "n_main": int(main.sum())},
           "stats": res, "fidelity": fid, "prior_gold": prior, "f21": f21, "f22": f22, "f112": f112, "f94": f94,
           "points": pts, "transitions": trans, "x3_points": x3pts}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")


# ================================================================ report
C1, C2, C3, C4, CG, CP = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9d9d9d", "#b07aa1"
SHORT = {"claude-opus-5": "opus-5", "claude-haiku-4-5-20251001": "haiku-4.5", "gpt-5.5": "gpt-5.5",
         "gpt-6-astra": "gpt-6-astra", "doubao-seed-2-1-pro-260628": "doubao-2.1-pro", "DeepSeek-V4-Pro": "DS-V4-Pro",
         "DeepSeek-V4-Flash": "DS-V4-Flash", "GLM-5.2": "GLM-5.2", "Grok-4.6": "Grok-4.6"}
PV = ["M1", "M2", "M3", "M4"]


def figures(R: dict) -> dict:
    plt = m98._plt()
    St, models = R["stats"], R["meta"]["models"]
    out = {}
    # ---- 1 Δflip：人 M0、只换一组人、人 M1–M4；judge 面板与逐 judge
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.1]})
    rows = [("人：M0 同义改写（G9/G10，两侧不同 5 人）", St["h_pexcess|main"], "#222"),
            ("人：判据不变、只换一组人（G1-G8 -> G9/G10，同一 gold 项）", St["x_n13_excess|x3"], CG)]
    rows += [(f"人：{m98.VLAB[v]}（F2.1 配对单元）", St[f"pp_pexcess|{v}"], C3) for v in PV]
    yy = np.arange(len(rows))[::-1]
    for y_, (lab, r, c) in zip(yy, rows):
        m98.errbar(ax[0], [y_], [r], 100, c, "o", None, 7)
        ax[0].text(r["ci"][1] * 100 + .3, y_, f"{r['est'] * 100:+.1f}", va="center", fontsize=9, color=c)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yy, [r[0] for r in rows], fontsize=8.5)
    ax[0].set_xlabel("人的 Δflip：随机一人 vs 随机一人的改判率 - gold 组内两人不一致率（pp，95% 任务簇 CI）")
    ax[0].set_title("(a) 人：意思不变的改写，改判比“换一个人”多多少", loc="left", fontsize=10)
    jr = [("9 judge 平均", St["p_excess|main"], C1)] + [(SHORT[m], St[f"j_excess|{j}|main"], C1 if m in REP else "#9ab3d0")
                                                    for j, m in enumerate(models)]
    hr = St["h_pexcess|main"]
    yy = np.arange(len(jr))[::-1]
    ax[1].axvspan(hr["ci"][0] * 100, hr["ci"][1] * 100, color="#ddd", zorder=0, label="人 M0 Δflip 的 95% CI")
    ax[1].axvline(hr["est"] * 100, color="#222", lw=1, ls="--", label=f"人 M0 Δflip {hr['est'] * 100:+.1f}")
    for y_, (lab, r, c) in zip(yy, jr):
        m98.errbar(ax[1], [y_], [r], 100, c, "D" if y_ == yy[0] else "o", None, 6)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yy, [r[0] for r in jr], fontsize=8.5)
    ax[1].set_xlabel("judge 的 Δflip：gold vs M0 全配对改判率 - gold 上同一 judge 重跑不一致率（pp）")
    ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    ax[1].set_title("(b) judge（stability_t0，同一批 230 个单元；深色 = 代表 judge）", loc="left", fontsize=10)
    fig.tight_layout()
    out["dflip"] = m98.fig_png(plt, fig)
    # ---- 2 人类 M0 移动：两半与池效应；票数转移
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    yb = [("F1 半：M0 由 G9 标、gold 由 G10 标", St["h_mean_pos|main"], C3), ("F2 半：M0 由 G10 标、gold 由 G9 标", St["h_mean_neg|main"], C1),
          ("平衡后的平均移动（两半等权）", St["h_shift|main"], "#222"), ("池效应 c = (G9 - G10)/2", St["h_pool|main"], C4),
          ("对照：G1-G8 -> G9/G10 的同一 gold 项", St["x_n13_shift|x3"], CG)]
    yy = np.arange(len(yb))[::-1]
    for y_, (lab, r, c) in zip(yy, yb):
        m98.errbar(ax[0], [y_], [r], 100, c, "o", None, 7)
        ax[0].text(r["ci"][1] * 100 + .3, y_, f"{r['est'] * 100:+.1f}", va="center", fontsize=9, color=c)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yy, [r[0] for r in yb], fontsize=8.5)
    ax[0].set_xlabel("5 人判满足比例的移动 M0 - gold（pp）")
    ax[0].set_title("(a) 交叉平衡把“换了一组人”与“换了写法”分开", loc="left", fontsize=10)
    T = np.array(R["transitions"], float)
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1)
    ax[1].imshow(Tn, cmap="Blues", vmin=0, vmax=1, origin="lower")
    for i in range(6):
        for j in range(6):
            if T[i, j]:
                ax[1].text(j, i, int(T[i, j]), ha="center", va="center", fontsize=8, color="white" if Tn[i, j] > .55 else "#333")
    ax[1].axhline(2.5, color=C3, lw=.6); ax[1].axvline(2.5, color=C3, lw=.6)
    ax[1].set_xlabel("M0：5 人里判满足的人数"); ax[1].set_ylabel("gold（另一组 5 人）：判满足的人数")
    ax[1].set_title("(b) 票数转移（单元数，行归一化着色）", loc="left", fontsize=10)
    fig.tight_layout()
    out["shift"] = m98.fig_png(plt, fig)
    # ---- 3 保真散点：δ_H vs δ_J
    P = R["points"]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    dh, dj, cf = np.array(P["dh"]), np.array(P["dj"]), np.array(P["cert_fail"])
    rg = np.random.default_rng(0)
    ax.scatter(dh[~cf] + rg.normal(0, .015, (~cf).sum()), dj[~cf], s=12, color=C1, alpha=.5, label="单元（认证通过）")
    ax.scatter(dh[cf], dj[cf], s=30, marker="x", color=C3, label="认证不通过（剔除）")
    ax.axhline(0, color=CG, lw=.5); ax.axvline(0, color=CG, lw=.5)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-.7, .7)
    ax.set_xlabel("人：q_M0 - q_gold（两侧不同 5 人）"); ax.set_ylabel("judge：p_M0 - p_gold（9 个平均）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("M0 上人与 judge 的移动：两边几乎都不动，β 不可识别", loc="left", fontsize=10)
    fig.tight_layout()
    out["fid"] = m98.fig_png(plt, fig)
    # ---- 4 三组人参照
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
    # (a) 与论文图 7(b) 同一函数（panels.reference_groups_eta；键 x_eta1/2/3|x3 与交叉项 x_x13/12/23|x3），报告的行序、配色与数值标注
    PNL, PST = m98.panels()
    PNL.reference_groups_eta(ax[0], St, PST.report_ps(ms=7, fs=9), groups=("1", "3", "2"), cross=("13", "12", "23"),
                             labels={"1": "参照 = 第一组 G1-G8", "3": "参照 = 第三组 G9/G10 gold", "2": "参照 = 第二组 稳定性臂",
                                     "13": "交叉 一 x 三（不扣二项噪声）", "12": "交叉 一 x 二", "23": "交叉 二 x 三"},
                             colors={"1": C1, "3": C2, "2": C3, "13": "#7fa6cf", "12": "#d9898a", "23": "#a7c99a"},
                             horiz=True, value_label=True)
    for tl in ax[0].get_yticklabels():
        tl.set_fontsize(8.5)
    ax[0].set_xlabel("judge 共享偏 sigma2_eta（x100），同一批 232 个 gold 项")
    ax[0].set_title("(a) 同一批 judge 数据，换三组人当参照", loc="left", fontsize=10)
    dr = [("eta(二) - eta(一)", St["x_d21|x3"], "#333"), ("  其中 -2[Cov(judge, 二) - Cov(judge, 一)]", {k: (-2 * np.array(v) if k == "ci" else -2 * v) if k in ("est", "ci") else v for k, v in St["x_dcov12|x3"].items()}, C3),
          ("  其中 Var(二) - Var(一)", St["x_dvq21|x3"], C4),
          ("eta(三) - eta(一)", St["x_d31|x3"], "#333"), ("  其中 -2[Cov(judge, 三) - Cov(judge, 一)]", {k: (-2 * np.array(v) if k == "ci" else -2 * v) if k in ("est", "ci") else v for k, v in St["x_dcov13|x3"].items()}, C3),
          ("  其中 Var(三) - Var(一)", St["x_dvq31|x3"], C4), ("eta(三) - eta(二)", St["x_d32|x3"], "#333")]
    for r in dr:                                     # -2 倍后区间端点顺序反转
        r[1]["ci"] = sorted(list(r[1]["ci"]))
    yy = np.arange(len(dr))[::-1]
    for y_, (lab, r, c) in zip(yy, dr):
        m98.errbar(ax[1], [y_], [r], 100, c, "o", None, 6)
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yy, [r[0] for r in dr], fontsize=8.5)
    ax[1].set_xlabel("x100；拆分为近似恒等式 eta_k ≈ K - 2Cov(judge 均值, q_k) + Var(q_k)")
    ax[1].set_title("(b) 差异来自哪一项", loc="left", fontsize=10)
    fig.tight_layout()
    out["pools"] = m98.fig_png(plt, fig)
    return out


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    R = json.loads(in_json.read_text("utf-8"))
    St, n, models = R["stats"], R["n"], R["meta"]["models"]
    Fg = figures(R)
    ct, sig, ul, table, figure, excl0 = m98.ct, m98.sig, m98.ul, m98.table, m98.figure, m98.excl0
    pc = lambda r, d=1: f"{r['est']:.{d}%} [{r['ci'][0]:.{d}%}, {r['ci'][1]:.{d}%}]"  # noqa: E731
    s = lambda k, d=1, kk=100: ct(St[k], k=kk, d=d)  # noqa: E731
    now = time.strftime("%Y-%m-%d %H:%M")
    nu, npo = n["units"], n["pools"]
    rng_ = (f"G9/G10 {nu['n_units']} 个单元（主分析 {n['n_main']}，剔除 M0 认证不通过 {nu['n_cert_fail']}）× stability_t0 9 judge；"
            f"三组人 gold 项 {npo['n_X3']}")
    key = {"人 M0 Δflip": round(St["h_pexcess|main"]["est"], 4), "judge 面板 M0 Δflip": round(St["p_excess|main"]["est"], 4),
           "池效应": round(St["h_pool|main"]["est"], 4), "eta1/eta2/eta3": [round(St[f"x_eta{k}|x3"]["est"], 4) for k in (1, 2, 3)]}
    prev_vlog = m98.read_version_log(out_html)
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng_, "key": key})
    vlog = m98.gapfill_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_, "key": key})
    vlog = m98.wave3_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_, "key": key},
                          extra="受影响的是 ω_Mk − ω_M0 一节（M1 / M2 的同人配对单元来自 94）与第二组人参照；M0 的人类与 judge 数字不变")
    vlog = m98.wave4_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_, "key": key},
                          extra="受影响的是 ω_Mk − ω_M0 一节（M1 / M2 的同人配对单元来自 94）与第二组人参照；M0 的人类与 judge 数字不变")
    m123 = m98.load_module("m123", "experiments/analysis/123_review_select_pools.py")      # 评审复算 R3（只读其 json）
    R123 = m123.load_json()
    r3_sec, r3_sum = m123.tech_section(R123, m98) if R123 else ("", "")
    if R123:
        vlog = m98.once_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_, "key": key}, m123.R3TAG,
                             f"{m123.R3TAG}（{m123.AUTHOR}，工单 review-r1-recompute.md R3，依据 v0.4 第 1 轮白队 M7、红队数学 RM-07、红队证据 RE04）："
                             "新增第 4.1 节：selection_noise_bias 校正后的 η̂₁ᶜ 与组间差、不受选择影响的交叉估计 η̂ₓ(2,3)；结论摘要加一条。其余各节数字不变")
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    fid = R["fidelity"]
    f22, f21 = R["f22"], R["f21"]
    ident = fid["adj"]["identifiable"]
    summ = [
        f"<b>人：意思不变的改写，人几乎不改判。</b>同一单元 M0 与 gold 由两组不同的 5 人标（交叉平衡），平衡后满足率移动 {s('h_shift|main')} pp，"
        f"逐题挪 σ²_Δ = {s('h_s2|main', 2)} ×10⁻²；多数票改判 {pc(St['h_flip|main'])}，“判据不变、只换一组人”的模型预期 {St['h_flip0|main']['est']:.1%}。"
        f"同一 gold 项上直接换一组人（G1–G8 → G9/G10）的实测零对照：σ²_Δ {s('x_n13_s2|x3', 2)}、多数票改判 {pc(St['x_n13_mflip|x3'])}，与 M0 相当。",
        f"<b>两组人整体松紧不同。</b>G9 比 G10 判满足的比例整体高 2c = {St['h_pool|main']['est'] * 200:.1f} pp（池效应 c = {s('h_pool|main')} pp）；"
        "交叉平衡下它在平均移动里两半抵消，但会进单元级的方差，本报告逐项给出扣与不扣两种口径。",
        f"<b>judge 在同一批单元上的 M0 多翻：</b>9 judge 平均 Δflip = {s('p_excess|main', 2)} pp（改判 {St['p_flip|main']['est']:.1%} − 重跑抖动 {St['p_jit|main']['est']:.1%}），"
        f"显著大于 0；F2.2 的 +{f22['pr_dflip|M0']['est'] * 100:.1f} pp 是另一套取数（m0_t0 单次 vs 主网格单次），量级一致。",
        f"<b>judge 多翻没有超出人。</b>人在 M0 上同一口径的 Δflip = {s('h_pexcess|main', 2)} pp，judge − 人 = {s('x_excess|panel|main', 2)} pp（CI 含 0、点估计为负）；"
        f"而人的这部分 Δflip 又与“只换一组人”的 {s('x_n13_excess|x3', 2)} pp 相当（差 {s('z_excess_vs_null', 2)}）。"
        f"所以：judge 的 M0 多翻真实存在（约 1 pp），但人这一侧的分辨率（±3 pp）粗于它，<b>既不能说它是 judge 独有的，也不能说人也有</b>。",
        f"<b>M0 的 β 不可识别</b>（分母 Var(δ̂_H) − σ̂²_H 的 CI 下限 {St['f_denom|adj']['ci'][0]:+.4f} ≤ 0；Fieller 集为整条实轴），不报点估计；"
        f"Frisch 区间外端点 [{fid['adj']['frisch_outer'][0]:.0f}, {fid['adj']['frisch_outer'][1]:.0f}]，无信息。可报的是不依赖 β 的部分："
        f"E δ_J,M0 = {s('p_dj|main', 2)} pp，E δ_J,M1 − E δ_J,M0 = {s('o_dj_diff|M1')} pp、E δ_J,M2 − E δ_J,M0 = {s('o_dj_diff|M2')} pp。",
        f"<b>三组人参照（同一批 {npo['n_X3']} 个 gold 项）：</b>σ̂²_η 以 G1–G8 为参照 {s('x_eta1|x3', 2)}、以 G9/G10 {s('x_eta3|x3', 2)}、以稳定性臂 {s('x_eta2|x3', 2)}（×10⁻²）。"
        f"η̂₂ − η̂₁ = {s('x_d21|x3', 2)} 在同一批项上仍在 → 不是选题效应；它的驱动项是 judge 均值与第一组人的协方差比与第二组人大 "
        f"{s('x_dcov12|x3', 2)}，而第三组人与 judge 的协方差和第一组几乎相同（差 {s('x_dcov13|x3', 2)}）。η̂₃ 高于 η̂₁ 主要来自第三组人 q 的方差更大。",
    ]
    if r3_sum:
        summ.append(r3_sum)
    S_ = [f"""<h1>F2.3 同义改写（M0）的人类对照</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　生成脚本 <code>experiments/analysis/118_m0_human.py</code>
（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　活文档。入库校验见 <code>Project/qa_reports/2026-10-14_G9G10回收校验_v1.html</code>。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">问题：(1) 意思不变的改写（M0，经人工认证），人会不会改判？(2) judge 在 M0 上比重跑抖动多翻的部分，是 judge 独有的吗？
口径一律调用 <code>lib</code>（formulas / identifiability / stats）。CI：95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，各表联合重抽，差值在同一组重抽上相减。
标注员只用匿名代号；用户已确认标注员从未看到任何 judge / 大模型输出。</p>"""]
    S_.append("<h2>0 数据与设计</h2>" + table(["来源", "规模", "用于"], [
        ["G9 / G10（M0 人类补标，交叉平衡）", f"{nu['n_units']} 个单元 (family, strength)、{nu['n_task']} task；按 family 分两半 {nu['by_half']}："
         "F1 的 M0 由 G9 标、gold 由 G10 标，F2 反过来；每题 5 人，两组 10 人互不重叠且与 G1–G8、稳定性臂都不重叠",
         "人类 M0 移动、池效应、人类 Δflip、M0 保真"],
        ["M0 人工认证（98.M0_CHECK）", f"不通过 {nu['n_cert_fail']} 条：" + "、".join(f"<code>{u}</code>" for u in nu["cert_fail_units"]), "主分析剔除；含它们的 232 单元作敏感性"],
        ["judge：stability_t0", "9 judge × gold / M0，温度 0，每项 R = 5（2026-10-15 gpt-5.5 的 M0 缺口已补齐，9 judge 各 1,160 个 M0 判定）；逐 judge 可用单元 "
         + "、".join(f"{SHORT[m]} {nu['judge_units_R2'][ids.model_slug(m)]}" for m in models), "judge M0 移动与 Δflip"],
        ["三组人（gold 项）", f"第一组 G1–G8（5 票）、第二组 稳定性臂（{npo['pool2']['n_annotators']} 人，每项 m₂ 分布 {npo['m2_X3']}）、第三组 G9/G10 gold（5 票）；"
         f"三组都覆盖 {npo['n_X3']} 项、{npo['n_task_X3']} task；judge 用主网格 9 judge 单次判定", "F3.4 评审 B1 检验"],
        ["对照", f"F2.1 M1–M4 配对单元 {n['P_by_version']}（两侧不同批 5 人）；94 的 M1/M2（稳定性臂同人配对，与 M0 共同单元 {nu['common_units']}）",
         "同表并列、ω_Mk − ω_M0"]]))
    # 1 人类 M0 移动
    rowsM = [["M0 同义改写（本报告，扣池效应）", f"{St['h_qg|main']['est']:.1%} → {St['h_qk|main']['est']:.1%}", s("h_shift|main"),
              s("h_mu2|main", 2), s("h_s2|main", 2), f"{St['h_noise|main']['est'] * 100:.2f}", pc(St["h_flip|main"]),
              f"{St['h_flip0|main']['est']:.1%}", s("h_xflip|main"), pc(St["h_down|main"], 0)],
             ["M0（不扣池效应，与 F2.1 同口径）", "同上", s("h_raw_shift|main"), s("h_raw_mu2|main", 2), s("h_raw_s2|main", 2), "同上", "同上", "同上", "同上", "同上"],
             ["零对照：同一 gold 项 G1–G8 → G9/G10", f"{St['x_q1|x3']['est']:.1%} → {St['x_q3|x3']['est']:.1%}", s("x_n13_shift|x3"), "—",
              s("x_n13_s2|x3", 2), "—", pc(St["x_n13_mflip|x3"]), f"{St['x_n13_mflip0|x3']['est']:.1%}", "—", "—"]]
    for v in PV:
        g = lambda k: f21[f"{k}|{v}"]  # noqa: E731
        rowsM.append([f"{m98.VLAB[v]}（F2.1，未扣批间松紧）", f"{g('qg')['est']:.1%} → {g('qk')['est']:.1%}", ct(g("shift"), d=1), ct(g("mu2")), ct(g("s2")),
                      f"{g('noise')['est'] * 100:.2f}", pc(g("flip")), f"{g('flip0')['est']:.1%}", ct(g("xflip"), d=1), pc(g("down"), 0)])
    S_.append(f"<h2>1 意思不变的改写，人会不会改判</h2>{figure(Fg['shift'], '(a) 两半各自的移动、平衡后的移动、池效应（formulas.crossover_pool_effect），与同一 gold 项上直接换一组人的移动；(b) 主分析 230 个单元的票数转移，红线分开多数票两侧。')}"
              + table(["", "满足率 gold → 改写", "整体挪 Δq̄（pp）", "μ²_Δ（×10⁻²）", "σ²_Δ（×10⁻²）", "二项噪声（已扣）", "多数票改判", "只换人预期", "多出（pp）", "改判里 满足→不满足"], rowsM))
    S_.append(ul([
        f"平衡后的平均移动 {s('h_shift|main')} pp，CI 含 0；整体挪 μ²_Δ ≈ 0。两半分开看：F1 半（M0 在 G9）{s('h_mean_pos|main')}、F2 半（M0 在 G10）{s('h_mean_neg|main')}，"
        f"差值来自 G9 比 G10 整体更松（池效应 c = {s('h_pool|main')} pp，CI 不含 0；入库校验里 G9 两版满足率 85% / 80%、G10 76% / 83% 同向）。",
        f"逐题挪 σ²_Δ：扣池效应 {s('h_s2|main', 2)}、不扣 {s('h_raw_s2|main', 2)}（×10⁻²），都在 0 附近；"
        f"同一 gold 项上直接换一组人的零对照 {s('x_n13_s2|x3', 2)}，M0 − 零对照 = {s('z_s2_vs_null', 2)}。"
        f"对照 F2.1：复合化 {ct(f21['s2|M1'])}、去自包含 {ct(f21['s2|M3'])}、负向化 {ct(f21['s2|M4'])}——M0 与负向化同属“人几乎不动”的一档。",
        f"多数票改判 {pc(St['h_flip|main'])} vs 模型预期（formulas.majority_flip_chance，gold 先验取 F2.1）{St['h_flip0|main']['est']:.1%}，多出 {s('h_xflip|main')} pp；"
        f"实测零对照（G1–G8 → G9/G10 的同一 gold 项，只取第三组票数为奇数的项）{pc(St['x_n13_mflip|x3'])}，M0 比它多 {s('z_mflip_vs_null')} pp。",
        f"敏感性：含 2 条认证不通过的 232 单元，Δflip {s('h_pexcess|all', 2)}（主分析 {s('h_pexcess|main', 2)}），结论不变。",
        "限定：两侧是不同的 5 人，池效应只能扣“均匀平移”；两池在不同题上松紧不同的部分仍在 σ²_Δ 里，这也是 F2.1 的 M1–M4（不同批 5 人、未扣）同样带着的项。"]))
    # 2 judge vs 人
    S_.append(f"<h2>2 judge 在 M0 上多翻的部分是不是 judge 独有的</h2>{figure(Fg['dflip'], '(a) 人的 Δflip（formulas.cross_group_flip_excess）：两组不同的人一个标 gold、一个标改写，随机各取一人的不一致率，减去 gold 组内两个不同的人的不一致率；(b) judge 的 Δflip 同一函数作用在 stability_t0 的重复判定计数上（改判率 = gold 与 M0 的全配对不一致率，抖动 = gold 上同一 judge 重跑两两不一致率），灰带为人 M0 的 CI。')}")
    jrow = [["9 judge 平均", s("p_flip|main", 2), s("p_jit|main", 2), s("p_excess|main", 2), s("x_excess|panel|main", 2), s("z_spec|panel", 2), s("p_net|main", 2), s("x_net|panel|main", 2)]]
    for j, m in enumerate(models):
        jrow.append([SHORT[m] + ("（代表）" if m in REP else ""), s(f"j_flip|{j}|main", 2), s(f"j_jit|{j}|main", 2), s(f"j_excess|{j}|main", 2),
                     s(f"x_excess|{j}|main", 2), s(f"z_spec|{j}", 2), s(f"j_V|{j}|main", 2), s(f"x_net|{j}|main", 2)])
    jrow.append(["人（G9/G10，5 人）", s("h_pflip|main", 2), s("h_pjit|main", 2), s("h_pexcess|main", 2), "—", "—", s("h_net|main", 2), "—"])
    jrow.append(["人：只换一组人（零对照）", "—", "—", s("x_n13_excess|x3", 2), "—", "—", s("x_n13_net|x3", 2), "—"])
    S_.append(table(["", "改判率（pp）", "判据不变时的不一致（pp）", "Δflip（pp）", "judge − 人 M0（pp）", "judge − (人 M0 − 零对照)（pp）", "净移动 V₀（×10⁻²）", "V₀ − 人净移动（×10⁻²）"], jrow))
    S_.append(ul([
        f"judge 的 M0 多翻真实存在：9 judge 平均 Δflip = {s('p_excess|main', 2)} pp，逐 judge 从 {min(St[f'j_excess|{j}|main']['est'] for j in range(len(models))) * 100:+.1f} 到 "
        f"{max(St[f'j_excess|{j}|main']['est'] for j in range(len(models))) * 100:+.1f} pp；不变性违反 V₀（invariance_violation 的均值）{s('p_net|main', 2)} ×10⁻²。"
        f"与 F2.2 的 M0 Δflip +{f22['pr_dflip|M0']['est'] * 100:.1f} [{f22['pr_dflip|M0']['ci'][0] * 100:.1f}, {f22['pr_dflip|M0']['ci'][1] * 100:.1f}] pp 量级一致"
        "（F2.2 用 m0_t0 每 judge 第一次判定 vs 主网格单次 gold，地板为全部 gold 重复项的平均抖动；本节两侧都取 stability_t0 的 5 次判定，地板取同一单元的 gold 重跑）。",
        f"人在同一批单元上同一口径的 Δflip = {s('h_pexcess|main', 2)} pp，judge − 人 = {s('x_excess|panel|main', 2)} pp：<b>judge 的 M0 多翻没有超出人</b>；"
        "逐 judge 也都不显著超出（doubao 显著低于人）。",
        f"但人的 Δflip 本身含“两组人整体不同”：同一 gold 项上直接换一组人也有 {s('x_n13_excess|x3', 2)} pp，人 M0 减去它只剩 {s('z_excess_vs_null', 2)} pp。"
        f"把 judge 与这个“人 M0 净多翻”比，差 {s('z_spec|panel', 2)} pp，CI 宽约 ±3.5 pp——<b>人这一侧的分辨率粗于 judge 的 1 pp 效应</b>：数据不支持“judge 独有”，也不支持“人也一样多翻”。",
        f"方向表（formulas.pair_direction_table，人 5 票多数 vs judge 面板平均倾向 > 0.5）：人多数票改判 {round(St['d_n_hflip|main']['est'])} 个单元，judge 面板一个都没跟着改；"
        f"人不改时 judge 面板改判 {pc(St['d_extra|main'])}。人这 {round(St['d_n_hflip|main']['est'])} 次改判在“只换一组人”的预期范围内（第 1 节），judge 不跟是对的。",
        f"对照 F2.1 的 M1–M4（同一函数）：人 Δflip 复合化 {s('pp_pexcess|M1')}、主观化 {s('pp_pexcess|M2')}、去自包含 {s('pp_pexcess|M3')}、负向化 {s('pp_pexcess|M4')} pp；"
        f"减去人 M0：复合化 {s('pp_vs0|M1')}（显著）、其余 CI 含 0。M1–M4 的两侧是不同批的 5 人，同样含批间差异，与 M0 可比。"]))
    # 3 保真
    fr = lambda k: f"[{St[f'o_lo_{k}|M1']['est']:.2f}, {St[f'o_hi_{k}|M1']['est']:.2f}]"  # noqa: E731
    S_.append(f"<h2>3 M0 的保真（β / ω）</h2>{figure(Fg['fid'], '每点一个单元。δ̂_H 的噪声取两侧二项噪声（两侧不同人，design.md 第 4 节：M0 用 shift_noise_var 口径）；identifiability.fidelity_from_noise。')}")
    frows = []
    for tag, lab in (("adj", "扣池效应（主）"), ("raw", "不扣")):
        fs = fid[tag]["fieller"]
        fstr = {"bounded": lambda: f"[{fs['lo']:+.2f}, {fs['hi']:+.2f}]", "union": lambda: f"(−∞, {fs['lo']:+.2f}] ∪ [{fs['hi']:+.2f}, ∞)",
                "whole": lambda: "整条实轴"}[fs["type"]]()
        frows.append([lab, s(f"f_C|{tag}", 3), s(f"f_V_H|{tag}", 2), s(f"f_denom|{tag}", 2), "可识别" if fid[tag]["identifiable"] else "不可识别",
                      f"[{fid[tag]['frisch_outer'][0]:.1f}, {fid[tag]['frisch_outer'][1]:.1f}]", fstr, s(f"f_mean_dh|{tag}"), s(f"f_mean_dj|{tag}")])
    S_.append(table(["δ̂_H 口径", "C = Cov(δ̂_J, δ̂_H)（×10⁻²）", "Var(δ̂_H)（×10⁻²）", "分母 D（×10⁻²）", "判定", "Frisch 外端点", "Fieller 95% 集", "E δ̂_H（pp）", "E δ̂_J（pp）"], frows))
    S_.append(ul([
        f"按不可识别规则（formulas.beta_identifiable：分母 CI 下限 > 0 才报）：M0 的分母 CI 下限 {St['f_denom|adj']['ci'][0]:+.5f} ≤ 0 → <b>{'可识别' if ident else '不可识别'}</b>，不报点估计，不放宽。"
        f"原因同预期：人与 judge 在 M0 上都几乎不动（C ≈ 0），分母只剩人类两组之间的差异（D − 零对照 σ²_Δ = {s('z_denom_minus_null', 2, 1)}）。",
        "ω_M0 的均值 = E δ_J − β·E δ_H：E δ_H 不为 0，β 不可识别，ω_M0 只有区间的像（无信息），故只报 E δ_J,M0 本身"
        f"（{s('p_dj|main', 2)} pp）：judge 面板在 M0 上整体不挪。",
        f"<b>ω_Mk − ω_M0</b>（openspec tasks 10；与 94 的 M1/M2 共同单元 {nu['common_units']}）："
        + ("两侧 β 都只有 Frisch 部分识别区间" if not any(R["f94"][mk]["identifiable"] for mk in MKS) else
           "M0 侧 β 不可识别；Mk 侧 94 主口径 " + "、".join(f"{mk} {'可识别' if R['f94'][mk]['identifiable'] else '不可识别'}" for mk in MKS)
           + "（M2 自 2026-10-16 第 3 波、M1 自 2026-10-21 第 4 波入库后可识别；按 94 json 现读），但 M0 侧只有 Frisch 区间，故仍在区间积上取像，两侧都用共同单元上的 Frisch 区间")
        + f"（M1 {fr('k')}；M0 {fr('0')}），ω 均值之差在区间积上的像：M1 [{St['o_omd_lo|M1']['est']:+.2f}, {St['o_omd_hi|M1']['est']:+.2f}]、"
        f"M2 [{St['o_omd_lo|M2']['est']:+.2f}, {St['o_omd_hi|M2']['est']:+.2f}]（概率尺度），都含 0，无结论。不依赖 β 的部分：E δ_J,M1 − E δ_J,M0 = {s('o_dj_diff|M1')} pp，"
        f"E δ_J,M2 − E δ_J,M0 = {s('o_dj_diff|M2')} pp——judge 在 M1/M2 上的整体移动全部超出 M0。",
        "<b>不可直接相减的部分</b>：M1/M2 的 δ_H 来自稳定性臂同人配对（同一个人前后两次，噪声用单元内离散度，94 主口径只用 n_u ≥ 2 的单元），"
        "M0 的 δ_H 来自 G9/G10 两组不同的人（噪声为两侧二项噪声，且含两池松紧差）。两种设计的人类噪声结构与人群都不同，"
        "β_Mk 与 β_M0 的估计误差不可比；所以本节只报 E δ_J 之差与区间的像，不报 β_Mk − β_M0。"]))
    # 4 三组人
    S_.append(f"<h2>4 第三组人：F3.4 评审阻断 B1 的检验</h2>{figure(Fg['pools'], '同一批 232 个 gold 项（三组都覆盖），judge 用主网格 9 judge 单次判定（各自扣 μ̂_j）；identifiability.xpool_stats 两两调用。(b) 的拆分按 F3.4 评审 B1 的近似恒等式，Var(q_k) 为扣掉该组二项噪声后的方差。')}")
    S_.append(table(["参照", "σ̂²_η（×10⁻²）", "Cov(judge 均值, q̂)（×10⁻²）", "Var(q̂) − 二项噪声（×10⁻²）", "满足率"],
                    [[lab, s(f"x_eta{k}|x3", 2), s(f"x_cov{k}|x3", 2), s(f"x_vq{k}|x3", 2), f"{St[f'x_q{k}|x3']['est']:.1%}"]
                     for k, lab in ((1, "第一组 G1–G8"), (2, "第二组 稳定性臂"), (3, "第三组 G9/G10 gold"))]))
    f112 = R["f112"]
    S_.append(ul([
        f"F1.1.2 第 4 节在第二组人重合的 gold 项上报 η̂₁ = {f112['xe_eta1|gold']['est'] * 100:.2f}、η̂₂ = {f112['xe_eta2|gold']['est'] * 100:.2f}；"
        f"限定到三组都覆盖的 {npo['n_X3']} 项后 η̂₁ = {s('x_eta1|x3', 2)}、η̂₂ = {s('x_eta2|x3', 2)}，差 {s('x_d21|x3', 2)} 仍不含 0："
        "<b>η̂₂ > η̂₁ 不是选题效应</b>（不是“稳定性臂的项本来就难”造成的），是两组人在同一批项上的判读差异。",
        f"第三组人：η̂₃ = {s('x_eta3|x3', 2)}，落在 η̂₁ 与 η̂₂ 之间；η̂₃ − η̂₁ = {s('x_d31|x3', 2)}（下限贴 0）、η̂₃ − η̂₂ = {s('x_d32|x3', 2)}。"
        f"三个交叉估计（不扣二项噪声、不依赖组内独立）一×三 {s('x_x13|x3', 2)}、一×二 {s('x_x12|x3', 2)}、二×三 {s('x_x23|x3', 2)}。",
        f"拆分（B1 的驱动项）：Cov(judge 均值, q̂₁) − Cov(judge 均值, q̂₂) = {s('x_dcov12|x3', 2)}，CI 不含 0；而 Cov(judge 均值, q̂₁) − Cov(judge 均值, q̂₃) = {s('x_dcov13|x3', 2)}，≈ 0。"
        f"即与 judge 的协方差上，<b>第三组人与第一组人一致，第二组人偏低</b>。η̂₃ 比 η̂₁ 高的部分主要来自 Var(q̂₃) − Var(q̂₁) = {s('x_dvq31|x3', 2)}（第三组人 5 票更分散），"
        "不是协方差通道。",
        "两种解释的取舍：(i) 选题效应——同一批项上差异仍在，不支持；(ii) 人群判读风格差异——支持，且只有第二组（稳定性臂）在“与 judge 的协方差”上与另两组不同。"
        "第三组人（与 G1–G8、稳定性臂都不重叠）在与 judge 的协方差上复现了第一组；不同于另两组的是第二组（稳定性臂），其设计也与另两组不同"
        "（同一人连续标 gold 与改写、按共识强度分层选题、每项 2–5 人），目前分不开是设计还是人群造成的。"
        "三组都只是“人群”的样本，哪一组更接近标注员总体，这三组数据定不了；σ̂²_η 依赖参照人群这一点不变。",
        f"按 G9/G10 半分别去均值（两半由不同组标 gold）重算，σ̂²_η 三个值逐位接近（η̂₃ {s('x_eta3|x3h', 2)}），结论不变。",
        f"“只换一组人”的移动：G1–G8 → G9/G10 满足率 {s('x_n13_shift|x3')} pp、G1–G8 → 稳定性臂 {s('x_n12_shift|x3')} pp：三组人整体松紧不同，"
        "但按 B1 (a)，均匀平移会被 μ̂_j 去均值消掉，不进 σ̂²_η。"]))
    if r3_sec:
        S_.append(r3_sec)
    S_.append("<h2>5 对论文的含义</h2>" + ul([
        "M0 作为“判据意思不变”的对照，在人一侧成立：人在 M0 上的改判与只换一组人相当。这是 F2.2 把 M0 当 judge 侧对照、以及 V_k − V₀ 读法的人类依据。",
        "judge 的 M0 多翻（约 1 pp）是真实的，但不能写成“judge 独有的过度反应”：人类侧在当前规模（每单元 5 人、230 单元）下分辨不出 1 pp 量级。论文里应写“未超出人类对照”。",
        "M0 的保真系数不可识别，tasks 10 的 ω_Mk − ω_M0 只能报 E δ_J 之差；不要报 β_M0。",
        "F1.1.2 第 4 节 / F3.4 B1：限定同一批单元后差异仍在，选题效应不足以解释；σ̂²_η 依赖参照人群，以 G1–G8 为参照时三者最小，论文须注明参照人群。",
        "待定：是否进论文、用什么标准算验证通过，由用户看完后定。"]))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/117_intake_g9g10.py</code>", "G9/G10 入库（复用 53 的解析与匿名化）", "<code>data/human_labels/g9g10_m0_20261014.jsonl</code>；qa 报告"],
        ["<code>experiments/analysis/118_m0_human.py --stage compute</code>", "装载 + 联合任务簇 bootstrap", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/118_m0_human.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/118b_m0_human_plain.py</code>", "人话版（只读 json）", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>lib/formulas.py</code>（M0 的人类对照段）", "crossover_pool_effect、pool_adjusted_vote_shift、cross_group_flip_excess（新增）；另用 rewrite_vote_shift、majority_flip_chance、pair_direction_table、panel_shift、invariance_violation、fidelity_beta、beta_identifiable",
         "单测 <code>tests/test_m0_human.py</code>"],
        ["<code>lib/identifiability.py</code>", "fidelity_from_noise（从 fidelity_estimate 抽出，数值不变）、frisch_bounds、fieller_set、xpool_stats", "单测 <code>tests/test_m0_human.py</code>、<code>test_identifiability.py</code>"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F2.3 同义改写人类对照</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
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
