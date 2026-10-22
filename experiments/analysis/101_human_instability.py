#!/usr/bin/env python3
"""F2.1 人类不稳定性：不看 judge，只看人。

撰写者：主 session（Ducc）　时间：2026-10-10 22:20

模型（本文；与 F1.1.2 的 judge 侧对称）
    z_au ~ Bernoulli(r_au)                         ① 同人手抖：同一人同一项重标会变
    r_au = q(u) + α_a + γ_au                       ② 标注员松紧 α_a   ③ 人 × 项交互 γ（某人对某项稳定的个人看法）
    E_a[(z_au − q_u)²] = q_u(1 − q_u) = E[r(1−r)] + σ²_α + σ²_γ    （= 同一项上随机两人不一致率的一半）
识别
    ②③① 合计与 ②：正式批 G1–G8（8 批、40 名标注员，批与批是不同的人；2026-10-12 G7 入库前为 7 批 35 人；**合并为一个整体**，用户 2026-10-10 要求）。
        每批 5 人 × ~500 项全交叉，按 p × r 设计做 G 理论方差分量（`formulas.gtheory_pxr`，各批 SS/df 相加后一次估计）：
        σ²_r = 标注员松紧（只在同批 5 人之间可识别；批与批的整体松紧与项集混杂，不单独估）、σ²_e = ③ + ①。
    ①：稳定性臂同人重测（另 25 人，与 G 批完全不重叠；gold 的 S_a / S_b，同一人隔 ≥ 5 天在两个不同的波各标一次，
        按先后配对，`formulas.retest_noise_var`；已回收各波全用，2026-10-16 起含第 3 波）；
        同一批重测项上还有 2–5 名不同的人，同项比较"同一个人两次"与"两个不同的人"（苹果对苹果）。
    多数票可靠度：Beta-二项（`beta_binomial_fit`）给出 K 人多数票的曲线（`majority_truth_agreement`、`rater_reliability`），
        并用第二组人（稳定性臂）在重合项上直接检验"换一组人多数票翻不翻"（`majority_flip_chance` 作预测）。
    自报置信度：每条标注与其余 4 人多数（平票剔除）是否一致、重测会不会翻，按置信度分档。
    改写前后人 vs judge（2026-10-11 00:40 补）：同一配对单元上加 9 个 judge 的主网格单次判定（`98.load_single`），
        比较满足率移动、多数票改判与跟随方向（`pair_direction_table`）、单元级跟随系数 β（`fidelity_beta` / `beta_identifiable`）。
    改写前后人的票（2026-10-11 00:05 补）：同一单元（回答 × 判据族）的 gold 与 Mk 由两批不同的 5 人标，
        配成一对看票数怎么变（`formulas.rewrite_vote_shift`：整体挪 μ²_Δ + 逐题挪 σ²_Δ，已扣两组人的二项噪声），
        多数票改判率与"判据不变、只换一组人"的预期（`majority_flip_chance`）比。M5 由多条判据合并而来、无一一对应，不进此项。
标注员身份只用匿名序号（rNN / sNN），真名不进任何产出。876 旧批没有标注员编号，不进本实验。
CI：任务簇 bootstrap（簇 = task，B = 2000），各表联合重抽；σ²_r 另给去一名标注员的刀切法 SE（标注员只有 40 人）。
产出
    results/analysis/101_human_instability.json
    Project/experiment_reports/2026-10-10-F2.1-人类不稳定性-技术版.html（人话版由 101b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/101_human_instability.py --stage compute
    .venv/bin/python experiments/analysis/101_human_instability.py --stage report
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
from lib import formulas as F, grid, ids, io as libio, stats as S  # noqa: E402

spec98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(spec98)
spec98.loader.exec_module(m98)

LABEL_D = REPO / "data/human_labels"
STAB = list(libio.stability_wave_files(LABEL_D).values())     # 全部已回收波次（与 94 的 HUMAN_GLOB 同口径）
OUT = REPO / "results/analysis/101_human_instability.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-10-F2.1-人类不稳定性-技术版.html"
PLAIN = "2026-10-10-F2.1-人类不稳定性-人话版.html"
AUTHOR = "主 session（Ducc）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
MK = HV[1:]
VA = HV + ["all"]
XV = ["gold", "M1", "M2"]
KS = [1, 3, 5, 7, 9, 11, 15, 21]
PV = ["M1", "M2", "M3", "M4"]          # 与 gold 有一一对应单元的改写（M5 按任务合并多条判据，无单元）
B, SEED = 2000, 20261010


# ================================================================ 装载
def load_main() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """正式批 → (项级宽表 I：z0..z4、k、m、block、version、task；标注级长表 L：rater、z、conf、loo)。"""
    files = libio.latest_batch_files(LABEL_D)
    code, rows, items = {}, [], []
    for b, (g, f) in enumerate(files.items()):
        for r in libio.iter_jsonl(f):
            lab = [(a["annotator"], a["label"], a.get("confidence")) for a in r["annotations"]]
            zs = []
            for name, l, c in lab:
                key = (g, name)
                if key not in code:
                    code[key] = f"r{len(code) + 1:02d}"         # 匿名序号；真名不出本函数
                if l in ("MET", "UNMET"):
                    zs.append((code[key], 1.0 if l == "MET" else 0.0, c))
            if len(zs) < 2:
                continue
            it = r["item_id"]
            ys = np.array([z for _, z, _ in zs])
            k, m = ys.sum(), len(ys)
            items.append({"item_id": it, "block": b, "version": ids.variant_type_of(it), "task": ids.task_id_of(it),
                          "tier": ids.variant_of(it), "k": k, "m": m, "full": m == 5,
                          **{f"z{j}": z for j, (_, z, _) in enumerate(sorted(zs))}})
            for rc, z, c in zs:
                oth = k - z
                loo = np.nan if 2 * oth == m - 1 else float(oth > (m - 1) / 2)      # 其余人多数（平票 → NaN）
                rows.append({"item_id": it, "block": b, "version": items[-1]["version"], "task": items[-1]["task"],
                             "rater": rc, "z": z, "conf": c if isinstance(c, (int, float)) else np.nan, "loo": loo})
    I, L = pd.DataFrame(items), pd.DataFrame(rows)
    info = {"groups": list(files), "n_items": len(I), "n_full": int(I["full"].sum()), "n_raters": len(code),
            "n_labels": len(L), "by_version": {v: int((I["version"] == v).sum()) for v in HV},
            "n_task": int(I["task"].nunique()), "conf_missing": int(L["conf"].isna().sum())}
    return I, L, info


def load_stability() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """稳定性臂 → (同人重测对 Rt, 同一批项上不同人的项级表 Bt, 第二组人每项 k₂/m₂, 元信息)。"""
    S_ = pd.DataFrame([r for f in STAB for r in libio.iter_jsonl(f)])
    S_ = S_[~S_["is_qc"].astype(bool) & S_["label"].isin(["MET", "UNMET"])].copy()
    S_["y"] = (S_["label"] == "MET").astype(float)
    S_["rater"] = S_["assignee"].map({a: f"s{k + 1:02d}" for k, a in enumerate(sorted(S_["assignee"].unique()))})
    S_ = S_.drop(columns=["assignee"])
    S_["task"] = S_["item_id"].map(ids.task_id_of)
    # 同人同项（gold 的 S_a / S_b 两次曝光）按波次先后配对：y1 / conf1 = 先一次，y2 = 后一次。
    # 两波时等价于旧写法（pivot 第 1、2 波后 dropna）；三波起同一对可能落在 (1,2)/(1,3)/(2,3)，
    # 旧写法的 dropna 要求每列非空，会把全部对丢掉（2026-10-16 第 3 波入库时改）。
    o = S_.sort_values(["item_id", "rater", "wave"]).copy()
    o["k"] = o.groupby(["item_id", "rater"]).cumcount()
    o = o[o.groupby(["item_id", "rater"])["y"].transform("size") == 2]
    assert S_.groupby(["item_id", "rater"]).size().max() <= 2, "同人同项曝光 > 2 次，与设计不符"
    a_, b_ = (o[o["k"] == j].set_index(["item_id", "rater"]) for j in (0, 1))
    Rt = pd.DataFrame({"y1": a_["y"], "y2": b_["y"], "conf1": a_["confidence"],
                       "w1": a_["wave"], "w2": b_["wave"]}).sort_index().reset_index()
    Rt["task"] = Rt["item_id"].map(ids.task_id_of)
    first = S_.sort_values("wave").drop_duplicates(["item_id", "rater"], keep="first")
    g = first[first["item_id"].isin(set(Rt["item_id"]))].groupby("item_id")["y"].agg(["sum", "size"])
    Bt = g[g["size"] >= 2].rename(columns={"sum": "k", "size": "m"}).reset_index()
    Bt["pdis"] = 2 * Bt["k"] * (Bt["m"] - Bt["k"]) / (Bt["m"] * (Bt["m"] - 1))     # 该项上两个不同人的不一致率
    Bt["task"] = Bt["item_id"].map(ids.task_id_of)
    fl = Rt.assign(f=(Rt["y1"] != Rt["y2"]).astype(float)).groupby("item_id")["f"].mean()
    Bt = Bt.join(fl.rename("flip"), on="item_id")
    pool2 = first.groupby("item_id")["y"].agg(["sum", "size"]).rename(columns={"sum": "k2", "size": "m2"})
    info = {"n_raters": int(S_["rater"].nunique()), "n_pairs": len(Rt), "n_items_pairs": int(Rt["item_id"].nunique()),
            "Bt_m": {str(k): int(v) for k, v in Bt["m"].value_counts().sort_index().items()},
            "waves": sorted(int(w) for w in S_["wave"].unique()),
            "pairs_by_waves": {f"{a}-{b}": int(n) for (a, b), n in Rt.groupby(["w1", "w2"]).size().items()}}
    return Rt, Bt, pool2, info


def cross_table(I: pd.DataFrame, pool2: pd.DataFrame) -> pd.DataFrame:
    """主批次 5 票项 × 第二组人奇数票（3 或 5）的重合项：两组多数票是否一致。"""
    X = I[I["full"] & I["version"].isin(XV)].join(pool2, on="item_id", how="inner")
    X = X[X["m2"].isin([3, 5])].copy()
    X["maj1"] = (X["k"] > 2.5).astype(float)
    X["maj2"] = (X["k2"] > X["m2"] / 2).astype(float)
    X["margin"] = np.maximum(X["k"], 5 - X["k"]).astype(int)       # 5 / 4 / 3
    return X.reset_index(drop=True)


def paired_table(I: pd.DataFrame) -> pd.DataFrame:
    """同一单元 u = (判据族, 回答档位) 的 gold 5 票项与 Mk 5 票项配成一行（两侧是不同批、不同的 5 个人）。"""
    I = I[I["full"]].copy()
    I["unit"] = I["item_id"].map(lambda i: ids.family_id_of(i) + "__" + ids.variant_of(i))
    g = I[I["version"] == "gold"].set_index("unit")[["k", "block", "item_id"]].rename(columns={"k": "kg", "block": "bg", "item_id": "ig"})
    P = I[I["version"].isin(PV)][["unit", "version", "task", "tier", "k", "block", "item_id"]].rename(columns={"k": "kk", "item_id": "ik"})
    P = P.join(g, on="unit", how="inner").reset_index(drop=True)
    P[["kg", "kk"]] = P[["kg", "kk"]].astype(int)
    return P


def load_judges() -> tuple[pd.DataFrame, list]:
    """9 个 judge 的主网格单次判定（同 F1.1.1/F1.1.2，`98.load_single`）→ 项 × judge 的 0/1 宽表。"""
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    models = grid.panel(m98.PANEL)
    H, _ = m98.load_human(m96)
    J, _ = m98.load_single(H, models)
    return J.pivot_table(index="item_id", columns="model", values="y")[models], models


def judge_pair_table(P: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    """配对单元上加 judge：gold 项与 Mk 项两侧 9 个 judge 都有判定的单元，列 jg0..8、jk0..8。"""
    nj = W.shape[1]
    Wg = W.set_axis([f"jg{j}" for j in range(nj)], axis=1)
    Wk = W.set_axis([f"jk{j}" for j in range(nj)], axis=1)
    Q = P.join(Wg, on="ig", how="inner").join(Wk, on="ik", how="inner")
    return Q.dropna(subset=list(Wg.columns) + list(Wk.columns)).reset_index(drop=True)


# ================================================================ 统计量
def spec_paired(P: pd.DataFrame, priors: dict) -> m98.Spec:
    """改写前后人的票：满足率 gold / Mk、整体挪 / 逐题挪 / 净移动（`rewrite_vote_shift`）、
    多数票改判率（实测、"只换一组人"的预期、多出来的部分）、改判方向、全票率；满足率移动按回答档位拆。"""
    vi = P["version"].map({v: k for k, v in enumerate(PV)}).to_numpy()
    kg, kk = P["kg"].to_numpy(), P["kk"].to_numpy()
    st = (P["tier"] == "strong").to_numpy()
    m5 = np.full(len(P), 5)
    flip = ((kg > 2.5) != (kk > 2.5)).astype(float)
    down = ((kg > 2.5) & (kk < 2.5)).astype(float)
    null = np.array([F.majority_flip_chance(int(a), 5, *priors["gold"], n_new=5) for a in kg])
    keys = ["qg", "qk", "shift", "mu2", "s2", "net", "noise", "flip", "flip0", "xflip", "down", "u50g", "u50k",
            "shift_st", "shift_wk"]
    names = [f"pv_{x}|{v}" for x in keys for v in PV]

    def fn(idx):
        o = np.full((len(keys), len(PV)), np.nan)
        for c in range(len(PV)):
            r = idx[vi[idx] == c]
            if len(r) < 2:
                continue
            s = F.rewrite_vote_shift(kg[r], m5[r], kk[r], m5[r])
            fr = flip[r]
            d = (kk[r] - kg[r]) / 5
            o[:, c] = [kg[r].mean() / 5, kk[r].mean() / 5, s["shift"], s["mu2"], s["s2"], s["net"], s["noise"],
                       fr.mean(), null[r].mean(), fr.mean() - null[r].mean(),
                       down[r].sum() / fr.sum() if fr.sum() else np.nan,
                       np.isin(kg[r], [0, 5]).mean(), np.isin(kk[r], [0, 5]).mean(),
                       d[st[r]].mean() if st[r].any() else np.nan, d[~st[r]].mean() if (~st[r]).any() else np.nan]
        return o.ravel()
    return m98.Spec(names, fn)


def spec_judge_pair(Q: pd.DataFrame, nj: int, priors: dict) -> m98.Spec:
    """同一单元改写前后，人 vs judge：满足率移动、多数票改判率（人 5 票 / judge 9 票多数 / 单个 judge 平均）、
    人改判时 judge 合议跟随 / 不跟随 / 反向、人不改时 judge 多余改判（`pair_direction_table`），
    单元级 judge 移动对人类移动的跟随系数 β（`fidelity_beta`，分母扣人类两组人的二项噪声）。
    人类改判里有一部分只是换了一组人的偶然改判（s_chance = Σ majority_flip_chance / 人类改判数），judge 在这些对上不改判是对的，
    所以观测的不跟随率偏高。`deconvolve_nonfollow` 在本数据上 s 太大（38%–100%+）、结果不稳，不报；改用连续量 β 比较。"""
    vi = Q["version"].map({v: k for k, v in enumerate(PV)}).to_numpy()
    kg, kk = Q["kg"].to_numpy(float), Q["kk"].to_numpy(float)
    Yg = Q[[f"jg{j}" for j in range(nj)]].to_numpy(float)
    Yk = Q[[f"jk{j}" for j in range(nj)]].to_numpy(float)
    dh = (kk - kg) / 5
    dj = Yk.mean(1) - Yg.mean(1)
    hn = F.bernoulli_var_unbiased(kg / 5, 5) / 5 + F.bernoulli_var_unbiased(kk / 5, 5) / 5
    hb, hm = kg > 2.5, kk > 2.5
    jb, jm = Yg.sum(1) > nj / 2, Yk.sum(1) > nj / 2
    j1 = (Yg != Yk).mean(1)
    null = np.array([F.majority_flip_chance(int(a), 5, *priors["gold"], n_new=5) for a in kg])
    keys = ["dh", "dj", "hflip", "jflip", "j1flip", "follow", "nonfollow", "reverse", "extra", "beta", "den", "dj_down",
            "s_chance"]
    names = [f"jv_{x}|{v}" for x in keys for v in PV]

    def fn(idx):
        o = np.full((len(keys), len(PV)), np.nan)
        for c in range(len(PV)):
            r = idx[vi[idx] == c]
            if len(r) < 3:
                continue
            t = F.pair_direction_table(hb[r], hm[r], jb[r], jm[r])
            fb = F.fidelity_beta(dj[r], dh[r], hn[r])
            jf = jb[r] != jm[r]
            sc = null[r].sum() / t["n_hflip"] if t["n_hflip"] else np.nan
            o[:, c] = [dh[r].mean(), dj[r].mean(), t["human_flip_rate"], jf.mean(), j1[r].mean(),
                       t["follow"], t["nonfollow"], t["reverse"], t["extra"],
                       fb["beta"] if fb["beta"] is not None else np.nan, fb["denom"],
                       (jf & jb[r]).sum() / jf.sum() if jf.sum() else np.nan,
                       sc]
        return o.ravel()
    return m98.Spec(names, fn)


#: 代表 judge（2026-10-11 用户定：OpenAI / Anthropic / DeepSeek / 智谱 各一个，取该家与人多数一致率最高的；Gemini 暂不纳入）
REP = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]


def spec_judge_rep(Q: pd.DataFrame, models: list, priors: dict) -> m98.Spec:
    """代表 judge 逐个跑 `spec_judge_pair`（单个 judge：多数票 = 它自己的判定），统计量名加前缀 r<序号>_。"""
    subs = []
    for md in REP:
        j = models.index(md)
        Qr = Q.drop(columns=[c for c in Q.columns if c[:2] in ("jg", "jk")]).assign(jg0=Q[f"jg{j}"], jk0=Q[f"jk{j}"])
        subs.append(spec_judge_pair(Qr, 1, priors))
    names = [f"r{r}_{nm}" for r, sp in enumerate(subs) for nm in sp.names]
    return m98.Spec(names, lambda idx: np.concatenate([sp.fn(idx) for sp in subs]))


def spec_main(I: pd.DataFrame) -> m98.Spec:
    """逐版本（与合并）的 G 理论分量、两两不一致率、票型分布、单人与 5 人可靠度；Mk − gold。"""
    Z = I[[f"z{j}" for j in range(5)]].to_numpy(float)
    full, blk = I["full"].to_numpy(), I["block"].to_numpy()
    vi = I["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    k, m = I["k"].to_numpy(float), I["m"].to_numpy(float)
    pdis = 2 * k * (m - k) / (m * (m - 1))
    keys = ["s2p", "s2r", "s2e", "tot", "rshare", "pdis", "phi1", "phi5", "sp50", "sp41", "sp32"]
    names = [f"{x}|{v}" for x in keys for v in VA] + [f"d{x}|{mk}" for x in ("tot", "s2r", "s2e", "pdis", "phi5") for mk in MK]
    nb = int(blk.max()) + 1

    def fn(idx):
        out = np.full((len(keys), len(VA)), np.nan)
        for c, v in enumerate(VA):
            sel_v = (vi[idx] == c) if v != "all" else np.ones(len(idx), bool)
            r = idx[sel_v]
            # 重抽里的重复项要保留：直接用行下标取矩阵
            rf = r[full[r]]
            bl = [Z[rf[blk[rf] == b_]] for b_ in range(nb)]
            bl = [x for x in bl if len(x) >= 2]
            if not bl:
                continue
            g = F.gtheory_pxr(bl)
            tot = g["sigma2_r"] + g["sigma2_e"]
            kk = k[rf]
            out[:, c] = [g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], tot, g["sigma2_r"] / tot, pdis[r].mean(),
                         float(F.rater_reliability(g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], 1)),
                         float(F.rater_reliability(g["sigma2_p"], g["sigma2_r"], g["sigma2_e"], 5)),
                         np.isin(kk, [0, 5]).mean(), np.isin(kk, [1, 4]).mean(), np.isin(kk, [2, 3]).mean()]
        ix = {x: keys.index(x) for x in keys}
        d = [out[ix[x], 1:len(HV)] - out[ix[x], 0] for x in ("tot", "s2r", "s2e", "pdis", "phi5")]
        return np.concatenate([out.ravel(), np.concatenate(d)])
    return m98.Spec(names, fn)


def spec_retest(Rt: pd.DataFrame) -> m98.Spec:
    """同人重测：翻转率、σ²_w = 翻转率/2（`retest_noise_var`）、先后两次的满足率；按先一次置信度分档的翻转率。"""
    y1, y2 = Rt["y1"].to_numpy(), Rt["y2"].to_numpy()
    hi = (Rt["conf1"] == 3).to_numpy()
    names = ["rt_flip", "rt_s2w", "rt_met1", "rt_met2", "rt_flip_c3", "rt_flip_c12", "rt_dmet"]

    def fn(idx):
        a, b = y1[idx], y2[idx]
        h = hi[idx]
        return np.array([(a != b).mean(), F.retest_noise_var(a, b), a.mean(), b.mean(),
                         (a[h] != b[h]).mean() if h.any() else np.nan, (a[~h] != b[~h]).mean() if (~h).any() else np.nan,
                         b.mean() - a.mean()])                  # 先后两次满足率之差（2026-10-16 加，漂移的 CI）
    return m98.Spec(names, fn)


def spec_between(Bt: pd.DataFrame) -> m98.Spec:
    """同一批重测项上：同一个人两次 vs 两个不同的人（项等权）。within_share = 同人 / 异人。"""
    pd_, fl = Bt["pdis"].to_numpy(), Bt["flip"].to_numpy()

    def fn(idx):
        w, b_ = fl[idx].mean(), pd_[idx].mean()
        return np.array([w, b_, w / b_])
    return m98.Spec(["bt_within", "bt_between", "bt_share"], fn)


def spec_cross(X: pd.DataFrame, priors: dict) -> m98.Spec:
    """换一组人：两组多数票不一致率（按第一组票型 5:0 / 4:1 / 3:2 与合并），及 Beta-二项预测（重抽中先验固定）。"""
    k, m2, mg = X["k"].to_numpy(int), X["m2"].to_numpy(int), X["margin"].to_numpy()
    dis = (X["maj1"] != X["maj2"]).to_numpy(float)
    pred = np.array([F.majority_flip_chance(int(kk), 5, *priors[v], n_new=int(mm))
                     for kk, mm, v in zip(k, m2, X["version"])])
    names = [f"xp_{t}|{g}" for t in ("obs", "pred") for g in ("5", "4", "3", "all")]

    def fn(idx):
        o, p = [], []
        for g in (5, 4, 3, None):
            r = idx if g is None else idx[mg[idx] == g]
            o.append(dis[r].mean() if len(r) else np.nan)
            p.append(pred[r].mean() if len(r) else np.nan)
        return np.array(o + p)
    return m98.Spec(names, fn)


def spec_conf(L: pd.DataFrame) -> m98.Spec:
    """自报置信度：标注与其余人多数不一致的比例，按置信度 3 / 2 / 1 与版本（gold、改写合并）。"""
    ok = L["loo"].notna().to_numpy()
    dis = (L["z"] != L["loo"]).to_numpy(float)
    c = L["conf"].to_numpy()
    g = (L["version"] == "gold").to_numpy()
    names = [f"cf_{s}|{lv}" for s in ("gold", "mut", "all") for lv in ("3", "2", "1")] + ["cf_share3"]

    def fn(idx):
        r = idx[ok[idx]]
        out = []
        for s in ("gold", "mut", "all"):
            rs = r[g[r]] if s == "gold" else r[~g[r]] if s == "mut" else r
            for lv in (3, 2, 1):
                x = rs[c[rs] == lv]
                out.append(dis[x].mean() if len(x) >= 5 else np.nan)
        return np.array(out + [(c[idx] == 3).mean()])
    return m98.Spec(names, fn)


def rater_profiles(L: pd.DataFrame, I: pd.DataFrame) -> pd.DataFrame:
    """正式批标注员（G1–G8 共 40 名）的画像（点估计）：同批内的相对松紧（pp）、与其余人多数不一致率、gold 与改写上各自的松紧、平均置信度。"""
    L = L.copy()
    L["dev"] = L["z"] - L.groupby("item_id")["z"].transform("mean")                    # 相对同项其余人（含自己）
    Lf = L[L["item_id"].isin(set(I.loc[I["full"], "item_id"]))]
    out = Lf.groupby("rater").agg(lean=("dev", "mean"), n=("z", "size"), conf=("conf", "mean"), met=("z", "mean"))
    out["lean"] *= 5 / 4                                                                  # 去掉自己在项均值里的 1/5
    dis = Lf[Lf["loo"].notna()].assign(d=lambda x: (x["z"] != x["loo"]).astype(float)).groupby("rater")["d"].mean()
    out["dis"] = dis
    for nm, sel in (("lean_gold", Lf["version"] == "gold"), ("lean_mut", Lf["version"] != "gold")):
        out[nm] = Lf[sel].groupby("rater")["dev"].mean() * 5 / 4
    return out.reset_index()


def rater_jackknife(I: pd.DataFrame) -> dict:
    """σ²_r 的去一名标注员刀切法 SE（gold 与合并）：每次删掉一个人（其所在批变为 4 人）。"""
    Z = I[[f"z{j}" for j in range(5)]].to_numpy(float)
    full, blk = I["full"].to_numpy(), I["block"].to_numpy()
    out = {}
    for v in ("gold", "all"):
        sel = full & ((I["version"] == v).to_numpy() if v != "all" else True)
        bl = [Z[sel & (blk == b_)] for b_ in range(int(blk.max()) + 1)]
        th = []
        for b_ in range(len(bl)):
            for j in range(5):
                bb = [x if i != b_ else np.delete(x, j, axis=1) for i, x in enumerate(bl)]
                th.append(F.gtheory_pxr(bb)["sigma2_r"])
        th = np.array(th)
        n = len(th)
        se = float(np.sqrt((n - 1) / n * ((th - th.mean()) ** 2).sum()))
        est = F.gtheory_pxr(bl)["sigma2_r"]
        out[v] = {"est": est, "se": se, "ci": [est - 1.96 * se, est + 1.96 * se], "n_raters": n}
    return out


# ================================================================ compute
def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    I, L, minfo = load_main()
    Rt, Bt, pool2, sinfo = load_stability()
    X = cross_table(I, pool2)
    Pp = paired_table(I)
    W, models = load_judges()
    Q = judge_pair_table(Pp, W)
    priors = {v: tuple(float(x) for x in F.beta_binomial_fit(I.loc[I["version"] == v, "k"].astype(int),
                                                             I.loc[I["version"] == v, "m"].astype(int))) for v in HV}
    print(f"[装载] 主批次 {len(I)} 项 / {minfo['n_raters']} 人；重测 {len(Rt)} 对；同项异人 {len(Bt)} 项；"
          f"第二组人重合 {len(X)} 项（{time.time() - t0:.0f}s）", flush=True)
    specs = {"main": ("I", spec_main(I)), "rt": ("Rt", spec_retest(Rt)), "bt": ("Bt", spec_between(Bt)),
             "xp": ("X", spec_cross(X, priors)), "cf": ("L", spec_conf(L)), "pv": ("P", spec_paired(Pp, priors)),
             "jv": ("Q", spec_judge_pair(Q, len(models), priors)), "jr": ("Q", spec_judge_rep(Q, models, priors))}
    tabs = {"I": I, "Rt": Rt, "Bt": Bt, "X": X, "L": L, "P": Pp, "Q": Q}
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    print(f"[点估计] {len(point)} 个；联合重抽 B={B}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                          {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()},
                                          b=B, rng=np.random.default_rng(SEED))
    res = {}
    for nm, (tb, sp) in specs.items():
        for c, name in enumerate(sp.names):
            col = draws[nm][:, c]
            lo, hi = S.percentile_ci(col)
            res[name] = {"est": float(point[name]), "ci": [lo, hi], "n_valid": int(np.isfinite(col).sum())}
    # 曲线（点估计）：Beta-二项多数票与 Φ_K
    curves = {v: {"maj": F.majority_truth_agreement(*priors[v], KS).tolist(),
                  "phi": F.rater_reliability(res[f"s2p|{v}"]["est"], res[f"s2r|{v}"]["est"], res[f"s2e|{v}"]["est"], KS).tolist()}
              for v in HV}
    prof = rater_profiles(L, I)
    rr = prof[["lean_gold", "lean_mut"]].dropna()
    rng_ = np.random.default_rng(SEED)
    bs = [np.corrcoef(*rr.iloc[rng_.integers(0, len(rr), len(rr))].to_numpy().T)[0, 1] for _ in range(B)]
    lean_r = {"est": float(np.corrcoef(rr["lean_gold"], rr["lean_mut"])[0, 1]), "ci": list(S.percentile_ci(np.array(bs)))}
    n = {"main": minfo, "stab": sinfo, "X": {"n": len(X), "by_margin": {str(k): int(v) for k, v in X["margin"].value_counts().items()},
                                             "by_version": {v: int((X["version"] == v).sum()) for v in XV},
                                             "m2": {str(k): int(v) for k, v in X["m2"].value_counts().items()}},
         "full_by_version": {v: int((I["full"] & (I["version"] == v)).sum()) for v in HV},
         "L_conf": {str(int(k)): int(v) for k, v in L["conf"].value_counts().items()},
         "P": {"n": len(Pp), "by_version": {v: int((Pp["version"] == v).sum()) for v in PV},
               "same_block": int((Pp["block"] == Pp["bg"]).sum()), "n_task": int(Pp["task"].nunique())},
         "Qpts": {"version": Q["version"].tolist(), "dh": ((Q["kk"] - Q["kg"]) / 5).round(3).tolist(),
                  "dj": (Q[[f"jk{j}" for j in range(len(models))]].to_numpy().mean(1)
                         - Q[[f"jg{j}" for j in range(len(models))]].to_numpy().mean(1)).round(4).tolist()},
         "Q": {"n": len(Q), "by_version": {v: int((Q["version"] == v).sum()) for v in PV}, "models": models}}
    trans = {v: np.histogram2d(Pp.loc[Pp["version"] == v, "kg"], Pp.loc[Pp["version"] == v, "kk"],
                               bins=[np.arange(7) - .5] * 2)[0].astype(int).tolist() for v in PV}
    out = {"meta": {"script": "experiments/analysis/101_human_instability.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": B, "seed": SEED, "cluster": "task", "KS": KS,
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": n, "stats": res, "priors": priors, "curves": curves, "jack": rater_jackknife(I),
           "profiles": prof.to_dict("records"), "lean_r": lean_r, "transitions": trans,
           "split_by_version": {v: {str(int(kk)): int(c) for kk, c in I.loc[I["full"] & (I["version"] == v), "k"].value_counts().items()} for v in HV}}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")
# ================================================================ report
C1, C2, C3, C4, CG, CP = "#4c78a8", "#59a14f", "#e15759", "#f28e2b", "#9d9d9d", "#b07aa1"
VC = {"gold": "#222222", "M1": C3, "M2": CP, "M3": "#76b7b2", "M4": C1, "M5": C4}
TAG = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py").tag_of(list(libio.latest_batch_files(LABEL_D)))  # 同 98/100
F98 = REPO / f"results/analysis/98_three_layer_{TAG}.json"


F118_JSON = REPO / "results/analysis/118_m0_human.json"
F23 = "2026-10-14-F2.3-同义改写的人类对照-技术版.html"


def f23_note() -> str:
    """3.1 节的 F2.3 交叉引用（2026-10-14 首次手工加入；2026-10-15 改由脚本从 118 json 现读，重算不再丢失）。"""
    if not F118_JSON.exists():
        return ""
    T = json.loads(F118_JSON.read_text("utf-8"))["stats"]
    c = lambda k, d=1: m98.ct(T[k], d=d)  # noqa: E731
    sig_ = [m98.VLAB[v] for v in PV if m98.excl0(T[f"pp_vs0|{v}"]["ci"])]
    tail = ("只有" + "、".join(f"{m98.VLAB[v]}显著（{c(f'pp_vs0|{v}')} pp）" for v in PV if m98.excl0(T[f"pp_vs0|{v}"]["ci"]))
            if sig_ else "都不显著")
    return (f'<p class="pending">2026-10-14 补充（develop agent（G9/G10 入库与 M0 分析））：M0 同义改写（G9/G10，两侧不同 5 人、交叉平衡）'
            f'的同口径结果见 <a href="{F23}">F2.3</a> 第 1 节：平衡后满足率移动 {c("h_shift|main")} pp，'
            f"逐题挪 σ²_Δ {c('h_s2|main', 2)} ×10⁻²，与“判据不变、只换一组人”相当；本节 M1–M4 的人类 Δflip 减去 M0 后，{tail}。"
            "（数字从 <code>results/analysis/118_m0_human.json</code> 现读）</p>")


def layer_shares(St: dict) -> dict:
    """① 同人手抖 / ② 个人松紧 / ③ 人×项看法 占"两个人之间分歧"的份额（点估计）。
    ① 取同一批重测项上 同人 / 异人；② 取主批次 σ²_r / (σ²_r + σ²_e)（合并口径）；③ = 1 − ① − ②。两者来自不同人群，是近似拼接。"""
    w, r = St["bt_share"]["est"], St["rshare|all"]["est"]
    return {"w": w, "r": r, "g": 1 - w - r}


def figures(R: dict) -> dict:
    plt = m98._plt()
    St, n = R["stats"], R["n"]
    out = {}
    jt = json.loads(F98.read_text("utf-8"))["stats"]["theta|gold"] if F98.exists() else None
    # ---- 1 分歧从哪来：同一批项上同人两次 vs 两人；+ 份额条
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = [(f"同一个人隔几天重标（稳定性臂，{n['stab']['n_items_pairs']} 项）", St["bt_within"], C1),
            ("同一批项上两个不同的人（稳定性臂）", St["bt_between"], C3),
            ("两个不同的人（正式批 G，gold，全部项）", St["pdis|gold"], "#7a1f22")]
    if jt:
        rows.append(("参照：同一 judge 温度 0 重跑（F1.1.1）", jt, CG))
    yy = np.arange(len(rows))[::-1]
    for y_, (lab, r, c) in zip(yy, rows):
        m98.errbar(ax[0], [y_], [r], 100, c, "o", None, 7)
        ax[0].text(r["ci"][1] * 100 + .3, y_, f"{r['est'] * 100:.1f}%", va="center", fontsize=9, color=c)
    ax[0].set_yticks(yy, [r[0] for r in rows], fontsize=8.5)
    ax[0].set_xlim(0, 22)
    ax[0].set_xlabel("两次判定不一致的比例（%，95% 任务簇 CI）")
    ax[0].set_title("(a) 同一个人自己 vs 两个人之间", loc="left")
    sh = layer_shares(St)
    left = 0
    for x, c, lab in ((sh["w"], C1, "① 同人手抖"), (sh["r"], C2, "② 个人松紧"), (sh["g"], C4, "③ 个人对具体题的看法")):
        ax[1].barh(0, x * 100, left=left, color=c, label=lab)
        if x > .06:
            ax[1].text(left + x * 50, 0, f"{x:.0%}", ha="center", va="center", color="white", fontsize=11)
        left += x * 100
    ax[1].set_xlim(0, 100); ax[1].set_yticks([]); ax[1].spines["left"].set_visible(False)
    ax[1].set_xlabel("两个人之间分歧的构成（%，点估计）")
    ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.35), ncol=3, frameon=False, fontsize=8.5)
    ax[1].set_title("(b) 拆成三层", loc="left")
    fig.tight_layout()
    out["layers"] = m98.fig_png(plt, fig)
    # ---- 2 35 名标注员：松紧条带 + gold vs 改写散点
    P = pd.DataFrame(R["profiles"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    P = P.sort_values("lean").reset_index(drop=True)
    sc = ax[0].scatter(P["lean"] * 100, np.zeros(len(P)) + np.random.default_rng(1).uniform(-.3, .3, len(P)),
                       c=P["dis"] * 100, cmap="Reds", s=P["n"] / 5, edgecolor="#555", lw=.5, vmin=0)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_ylim(-1, 1); ax[0].set_yticks([])
    ax[0].set_xlabel("相对同一项上其他人更爱判“满足”多少（pp）← 偏严 ｜ 偏松 →")
    ax[0].set_title(f"(a) {len(P)} 名标注员（点大小 ∝ 标注数；颜色 = 与其余人多数不一致率）", loc="left", fontsize=9)
    fig.colorbar(sc, ax=ax[0], label="不一致率 %", shrink=.8)
    ax[1].scatter(P["lean_gold"] * 100, P["lean_mut"] * 100, s=28, color=C1, alpha=.8)
    lim = np.nanmax(np.abs(P[["lean_gold", "lean_mut"]].to_numpy())) * 110
    ax[1].plot([-lim, lim], [-lim, lim], ls="--", color=CG, lw=.8)
    ax[1].axhline(0, color=CG, lw=.5); ax[1].axvline(0, color=CG, lw=.5)
    ax[1].set_xlim(-lim, lim); ax[1].set_ylim(-lim, lim)
    lr = R["lean_r"]
    ax[1].set_xlabel("原判据上的松紧（pp）"); ax[1].set_ylabel("改写判据上的松紧（pp）")
    ax[1].set_title(f"(b) 松紧是不是个人稳定特征：r = {lr['est']:.2f} [{lr['ci'][0]:.2f}, {lr['ci'][1]:.2f}]", loc="left", fontsize=9)
    fig.tight_layout()
    out["raters"] = m98.fig_png(plt, fig)
    # ---- 3 改写对人的影响：票型 100% 堆叠 + 分量森林图
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    yv = np.arange(len(HV))[::-1]
    for i, v in enumerate(HV):
        left = 0
        for k, c, lab in (("sp50", C2, "5:0 全体一致"), ("sp41", "#a0cbe8", "4:1"), ("sp32", C3, "3:2 勉强多数")):
            x = St[f"{k}|{v}"]["est"] * 100
            ax[0].barh(yv[i], x, left=left, color=c, label=lab if i == 0 else None)
            ax[0].text(left + x / 2, yv[i], f"{x:.0f}", ha="center", va="center", fontsize=8, color="white" if k != "sp41" else "#333")
            left += x
    ax[0].set_yticks(yv, [f"{m98.VLAB[v]}（{n['full_by_version'][v]}）" for v in HV])
    ax[0].set_xlim(0, 100); ax[0].set_xlabel("5 名标注员的票型（%）")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=3, frameon=False, fontsize=8)
    yk = np.arange(len(MK))[::-1]
    m98.errbar(ax[1], yk + .15, [St[f"dpdis|{k}"] for k in MK], 100, "#333", "D", "两人不一致率的变化（pp）")
    m98.errbar(ax[1], yk - .05, [St[f"ds2e|{k}"] for k in MK], 200, C4, "o", "其中 ①+③（×2，同单位）")
    m98.errbar(ax[1], yk - .25, [St[f"ds2r|{k}"] for k in MK], 200, C2, "s", "其中 ② 个人松紧（×2）")
    ax[1].axvline(0, color=CG, lw=.8)
    ax[1].set_yticks(yk, [m98.VLAB[k] for k in MK])
    ax[1].set_xlabel("Mk - 原判据（pp，95% 任务簇 CI）")
    ax[1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    ax[1].set_title("(b) 改写让人更分歧，涨在哪一层", loc="left")
    fig.tight_layout()
    out["versions"] = m98.fig_png(plt, fig)
    # ---- 3b 改写前后同一单元：满足率哑铃 + 净移动拆成整体挪/逐题挪 + 多数票改判 实测 vs 预期
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.6), gridspec_kw={"width_ratios": [1, 1, 1]})
    yp = np.arange(len(PV))[::-1]
    for y_, v in zip(yp, PV):
        g_, k_ = St[f"pv_qg|{v}"]["est"] * 100, St[f"pv_qk|{v}"]["est"] * 100
        ax[0].annotate("", xy=(k_, y_), xytext=(g_, y_), arrowprops=dict(arrowstyle="->", color=VC[v], lw=2))
        ax[0].plot(g_, y_, "o", color="#222", ms=6)
        ax[0].text(max(g_, k_) + .4, y_, f"{St[f'pv_shift|{v}']['est'] * 100:+.1f}{'' if m98.excl0(St[f'pv_shift|{v}']['ci']) else '（不显著）'}",
                   ha="left", va="center", fontsize=9, color=VC[v])
    ax[0].set_yticks(yp, [f"{m98.VLAB[v]}（{n['P']['by_version'][v]}）" for v in PV])
    xs_ = [St[f"pv_q{s}|{v}"]["est"] * 100 for v in PV for s in ("g", "k")]
    ax[0].set_xlim(min(xs_) - 2.5, max(xs_) + 2.5)
    ax[0].set_xlabel("5 人判“满足”的比例（%）：● 原判据 → 改写")
    ax[0].set_title("(a) 同一单元上，人群倾向整体挪了多少", loc="left", fontsize=10)
    left = np.zeros(len(PV))
    for kx, c, lab in (("mu2", C1, r"整体挪 $\mu^2_\Delta$"), ("s2", C4, r"逐题挪 $\sigma^2_\Delta$")):
        x = np.array([max(St[f"pv_{kx}|{v}"]["est"], 0) * 100 for v in PV])
        ax[1].barh(yp, x, left=left, color=c, label=lab, height=.55)
        left += x
    for y_, v in zip(yp, PV):
        r = St[f"pv_net|{v}"]
        ax[1].errorbar(r["est"] * 100, y_, xerr=[[r["est"] * 100 - r["ci"][0] * 100], [r["ci"][1] * 100 - r["est"] * 100]],
                       fmt="none", color="#333", capsize=2, lw=1)
    ax[1].set_yticks(yp, [m98.VLAB[v] for v in PV])
    ax[1].set_xlabel("净移动 E[(q_k - q_g)^2]（×100，已扣两组人的二项噪声）")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    ax[1].set_title("(b) 移动是整体的还是逐题的", loc="left", fontsize=10)
    m98.errbar(ax[2], yp + .12, [St[f"pv_flip|{v}"] for v in PV], 100, "#333", "D", "实测：多数票改判", 6)
    m98.errbar(ax[2], yp - .12, [St[f"pv_flip0|{v}"] for v in PV], 100, CG, "o", "预期：判据不变、只换一组人", 6)
    ax[2].set_yticks(yp, [m98.VLAB[v] for v in PV])
    ax[2].set_xlabel("同一单元上 5 人多数票改判的比例（%）")
    ax[2].set_xlim(0, None)
    ax[2].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2)
    ax[2].set_title("(c) 改判有多少是改写造成的", loc="left", fontsize=10)
    fig.tight_layout()
    out["paired"] = m98.fig_png(plt, fig)
    # ---- 3c 票数转移热图：gold k → Mk k（行归一化）
    fig, ax = plt.subplots(1, len(PV), figsize=(16, 3.9))
    for a_, v in zip(ax, PV):
        T = np.array(R["transitions"][v], float)
        Tn = T / np.maximum(T.sum(1, keepdims=True), 1)
        a_.imshow(Tn, cmap="Blues", vmin=0, vmax=1, origin="lower")
        for i in range(6):
            for j in range(6):
                if T[i, j]:
                    a_.text(j, i, int(T[i, j]), ha="center", va="center", fontsize=8, color="white" if Tn[i, j] > .55 else "#333")
        a_.plot([-.5, 5.5], [-.5, 5.5], color=CG, lw=.6, ls=":")
        a_.axhline(2.5, color=C3, lw=.6); a_.axvline(2.5, color=C3, lw=.6)
        a_.set_xticks(range(6)); a_.set_yticks(range(6))
        a_.set_xlabel(f"{m98.VLAB[v]}：5 人里判满足的人数")
        a_.set_title(m98.VLAB[v], loc="left", fontsize=10)
    ax[0].set_ylabel("原判据：5 人里判满足的人数")
    fig.tight_layout()
    out["trans"] = m98.fig_png(plt, fig)
    # ---- 3d 同一单元改写前后：人 vs judge（满足率移动、改判、跟随拆分、单元散点）
    jv = lambda x, v: St[f"jv_{x}|{v}"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    yp = np.arange(len(PV))[::-1]
    m98.errbar(ax[0], yp + .13, [jv("dh", v) for v in PV], 100, "#333", "D", "人（5 人判满足比例）", 6)
    m98.errbar(ax[0], yp - .13, [jv("dj", v) for v in PV], 100, C3, "o", "judge（9 个判满足比例）", 6)
    ax[0].axvline(0, color=CG, lw=.8)
    ax[0].set_yticks(yp, [f"{m98.VLAB[v]}（{n['Q']['by_version'][v]}）" for v in PV])
    ax[0].set_xlabel("改写 - 原判据（pp，95% 任务簇 CI）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    ax[0].set_title("(a) 判满足的比例往哪挪", loc="left", fontsize=10)
    left = np.zeros(len(PV))
    for kx, c, lab in (("follow", C2, "judge 合议跟着改"), ("nonfollow", CG, "judge 没改"), ("reverse", C3, "judge 反着改")):
        x = np.array([jv(kx, v)["est"] * 100 for v in PV])
        ax[1].barh(yp, x, left=left, color=c, label=lab, height=.55)
        for y_, xx, l_ in zip(yp, x, left):
            if xx > 8:
                ax[1].text(l_ + xx / 2, y_, f"{xx:.0f}", ha="center", va="center", color="white", fontsize=9)
        left += x
    for y_, v in zip(yp, PV):
        ax[1].text(101, y_, ("偶然 ≥100%" if jv('s_chance', v)['est'] >= 1 else f"偶然 {jv('s_chance', v)['est']:.0%}"), va="center", fontsize=8, color="#555")
    ax[1].set_yticks(yp, [m98.VLAB[v] for v in PV])
    ax[1].set_xlim(0, 118)
    ax[1].set_xlabel("人类多数票改判的单元里，9 个 judge 多数票怎么做（%）")
    ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    ax[1].set_title("(b) 人改了，judge 跟不跟（右侧：其中只换一组人也会改的期望占比）", loc="left", fontsize=9)
    Qp = pd.DataFrame(n["Qpts"])
    rg = np.random.default_rng(0)
    for v in PV:
        q_ = Qp[Qp["version"] == v]
        ax[2].scatter(q_["dh"] + rg.normal(0, .015, len(q_)), q_["dj"], s=9, color=VC[v], alpha=.45, label=None)
        b = jv("beta", v)
        if np.isfinite(b["est"]) and F.beta_identifiable(St[f"jv_den|{v}"]["ci"][0]):
            xx = np.array([-1, 1])
            ax[2].plot(xx, q_["dj"].mean() + b["est"] * (xx - q_["dh"].mean()), color=VC[v], lw=1.6,
                       label=f"{m98.VLAB[v]} β = {b['est']:.2f} [{b['ci'][0]:.2f}, {b['ci'][1]:.2f}]")
        else:
            ax[2].plot([], [], color=VC[v], lw=1.6, label=f"{m98.VLAB[v]} β 不可识别（人几乎不动）")
    ax[2].plot([-1, 1], [-1, 1], ls=":", color=CG, lw=.8)
    ax[2].axhline(0, color=CG, lw=.5); ax[2].axvline(0, color=CG, lw=.5)
    ax[2].set_xlim(-1.05, 1.05); ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_xlabel("人：q_k - q_g（每点一个单元）"); ax[2].set_ylabel("judge：p_k - p_g（9 个平均）")
    ax[2].legend(frameon=False, fontsize=7, loc="upper left")
    ax[2].set_title("(c) 单元级：judge 的移动跟人的移动", loc="left", fontsize=10)
    fig.tight_layout()
    out["jpair"] = m98.fig_png(plt, fig)
    # ---- 4 多人多数票曲线
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    ks = R["meta"]["KS"]
    for v in HV:
        ax[0].plot(ks, np.array(R["curves"][v]["maj"]) * 100, "-o", color=VC[v], ms=3.5, lw=1.4, label=m98.VLAB[v])
        ax[1].plot(ks, R["curves"][v]["phi"], "-o", color=VC[v], ms=3.5, lw=1.4, label=m98.VLAB[v])
    for a_ in ax:
        a_.axvline(5, color=CG, ls=":", lw=.8)
        a_.set_xticks(ks)
        a_.set_xlabel("参与多数票 / 平均的人数 K")
    ax[0].set_ylabel("与“无穷多人多数票”一致的项（%）")
    ax[0].set_title("(a) K 人多数票有多可靠（Beta-二项模型）", loc="left")
    ax[1].set_ylabel("Φ_K（绝对一致可靠度）")
    ax[1].set_title("(b) K 人平均分的可靠度（G 理论，计入个人松紧）", loc="left")
    ax[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    out["curves"] = m98.fig_png(plt, fig)
    # ---- 5 换一组人：观测 vs 预测（哑铃）
    fig, ax = plt.subplots(figsize=(8, 3.2))
    gs = [("5", "5:0"), ("4", "4:1"), ("3", "3:2"), ("all", "合并")]
    yy = np.arange(len(gs))[::-1]
    for y_, (g, lab) in zip(yy, gs):
        o, p = St[f"xp_obs|{g}"], St[f"xp_pred|{g}"]
        ax.plot([p["est"] * 100, o["est"] * 100], [y_, y_], color=CG, lw=2, zorder=1)
        m98.errbar(ax, [y_ + .12], [o], 100, "#333", "D", "实测（换一组人）" if g == "5" else None, 6)
        ax.plot(p["est"] * 100, y_ - .12, "o", color=C4, ms=7, label="模型预测（标注员可交换）" if g == "5" else None)
    ax.set_yticks(yy, [f"第一组 {lab}（{n['X']['by_margin'].get(g, n['X']['n'])} 项）" if g != "all" else f"合并（{n['X']['n']} 项）" for g, lab in gs])
    ax.set_xlabel("两组人多数票不一致的比例（%）")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    out["cross"] = m98.fig_png(plt, fig)
    # ---- 6 自报置信度：校准折线
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    for s, c, lab in (("gold", "#222", "原判据"), ("mut", C3, "改写判据")):
        rs = [St[f"cf_{s}|{lv}"] for lv in ("1", "2", "3")]
        ok = [i for i, r in enumerate(rs) if np.isfinite(r["est"])]
        m98.errbar(ax[0], [i + (0 if s == "gold" else .08) for i in ok], [rs[i] for i in ok], 100, c, "o", lab, 6, horiz=False)
        ax[0].plot([i + (0 if s == "gold" else .08) for i in ok], [rs[i]["est"] * 100 for i in ok], color=c, lw=1.2)
    ax[0].set_xticks([0, 1, 2], [f"1 不确定\n（{n['L_conf'].get('1', 0)} 条）", f"2\n（{n['L_conf'].get('2', 0)} 条）", f"3 确定\n（{n['L_conf'].get('3', 0)} 条）"])
    ax[0].set_ylabel("与其余人多数不一致（%）")
    ax[0].set_title("(a) 自报置信度 vs 是否站在多数一边", loc="left")
    ax[0].legend(fontsize=8, frameon=False)
    m98.errbar(ax[1], [0, 1], [St["rt_flip_c12"], St["rt_flip_c3"]], 100, C1, "s", None, 7, horiz=False)
    ax[1].set_xticks([0, 1], ["第一次标 1–2", "第一次标 3"])
    ax[1].set_xlim(-.6, 1.6)
    ax[1].set_ylabel("隔几天重标翻转（%）")
    ax[1].set_title("(b) 自报置信度 vs 重测翻不翻", loc="left")
    fig.tight_layout()
    out["conf"] = m98.fig_png(plt, fig)
    return out


#: 2026-10-19 评审复算 R6（红队数学 RM-06；工单 openspec/changes/paper-rewrite/review-r1-recompute.md）
F126_JSON = REPO / "results/analysis/126_review_invariance_jitter.json"
R6_TAG = "2026-10-19 评审复算 R6"
R6_TXT = (f"{R6_TAG}（develop agent（评审复算 R1–R7），工单 review-r1-recompute.md）：第 1 节新增 1.1 小节，"
          "人 vs judge 抖动倍数改在同一批 232 个金标准重测项上算（formulas.matched_instability_ratio，任务簇 bootstrap，"
          "数字读 126_review_invariance_jitter.json，与 F2.2 技术版第 9 节同源）；本报告其余数字不变")


def r6_section() -> str:
    """1.1 小节：同一批重测项上 人 vs judge 的倍数（只读 126 json，不重算）。"""
    if not F126_JSON.exists():
        return ""
    X = json.loads(F126_JSON.read_text("utf-8"))
    T, r6, o = X["stats"], X["n"]["r6"], X["old"]
    pc = lambda r: f"{r['est']:.1%} [{r['ci'][0]:.1%}, {r['ci'][1]:.1%}]"  # noqa: E731
    xx = lambda r: f"{r['est']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"  # noqa: E731
    rows = [["旧：论文 v0.4（judge 取全部重复判定项，含 M1–M5，项集不同）", pc(o["human_rt_flip"]), pc(o["judge_within_all"]), f"{o['ratio_paper']:.2f}（无 CI）"]]
    for g, lab in (("p9", "9 judge"), ("p4", "4 个代表 judge")):
        rows += [[f"新：同一批 {r6['n_items']} 项，{lab}，同期重跑", pc(T["h_item"]), pc(T[f"j_{g}"]), "<b>" + xx(T[f"ratio_item_{g}"]) + "</b>"],
                 [f"新：同一批 {r6['n_items']} 项，{lab}，跨期（间隔 2–6 周）", pc(T["h_item"]), pc(T[f"jx_{g}"]), xx(T[f"ratio_x_{g}"])]]
    lo = min(T[f"ratio_{a}_{g}"]["ci"][0] for a in ("item", "x") for g in ("p9", "p4"))
    return ("<h3>1.1 评审复算 R6（2026-10-19）：人 vs judge 抖动倍数，同一批项</h3>"
            + m98.table(["口径", "人：同人重测翻转（项等权）", "judge：两两不一致", "倍数 人 / judge"], rows)
            + m98.ul([
                f"红队数学 RM-06：论文 v0.4 的“约三倍”= 人 {o['human_rt_flip']['est']:.1%}（这 {r6['n_items']} 个按共识强度分层抽的金标准项）/ "
                f"judge {o['judge_within_all']['est']:.1%}（全部 1,592 个重复判定项，含改写版本），两边项集不同。上图 (a) 的 judge 参照（F1.1.1 的 θ gold）同样不是这批项。",
                f"改在同一批 {r6['n_items']} 项（{r6['n_task']} task）上：judge 取 stability_t0 臂的 5 次重复判定（同期，{r6['dates']['stab']['min']} 至 {r6['dates']['stab']['max']}），"
                f"倍数 9 judge {xx(T['ratio_item_p9'])}、4 个代表 judge {xx(T['ratio_item_p4'])}，比值在同一组任务簇重抽上算（B = {X['meta']['B']}）。"
                f"人每对隔 ≥ 5 天；judge 跨期对照（主网格 {r6['dates']['main']['min']} 至 {r6['dates']['main']['max']} 的单次判定 vs stability_t0）给出 "
                f"{xx(T['ratio_x_p9'])} / {xx(T['ratio_x_p4'])}。",
                f"<b>结论层变化</b>：无——全部口径的 CI 下限最小 {lo:.2f}，均 &gt; 1，“人比 judge 更手抖”在同一批项、可比间隔下都成立；"
                f"倍数宜写成约 {T['ratio_item_p9']['est']:.1f}–{T['ratio_item_p4']['est']:.1f} 倍（同一批金标准项），并注明时间间隔不同。逐 judge 见 F2.2 技术版第 9 节。"]))


def _drift_txt(St: dict) -> str:
    """先后两次重标的满足率漂移（2026-10-16 起按 CI 是否含 0 措辞，原写死“升到”）。"""
    a, b, d = St["rt_met1"]["est"], St["rt_met2"]["est"], St.get("rt_dmet")
    up = "升到" if b > a else "降到"
    if d and d["ci"][0] is not None and (d["ci"][0] > 0 or d["ci"][1] < 0):
        return (f"先后两次重标之间满足率从 {a:.1%} {up} {b:.1%}（差 {d['est']:+.1%}，CI 不含 0）：重测翻转里含"
                f"“隔几天整体变{'松' if b > a else '严'}”的漂移，① 的份额因此偏大。")
    ci = f"，差 {d['est']:+.1%} [{d['ci'][0]:+.1%}, {d['ci'][1]:+.1%}]，CI 含 0" if d else ""
    return f"先后两次重标之间满足率从 {a:.1%} {up} {b:.1%}{ci}：整体漂移不显著，① 里最多混入少量漂移。"


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    R = json.loads(in_json.read_text("utf-8"))
    St, n = R["stats"], R["n"]
    Fg = figures(R)
    ct, sig, ul, table, figure = m98.ct, m98.sig, m98.ul, m98.table, m98.figure
    pc = lambda r, d=0: f"{r['est']:.{d}%} [{r['ci'][0]:.{d}%}, {r['ci'][1]:.{d}%}]"
    now = time.strftime("%Y-%m-%d %H:%M")
    mi = n["main"]
    rng = f"正式批 {'、'.join(mi['groups'])}（{mi['n_items']:,} 项、{mi['n_raters']} 人）+ 稳定性臂第 {'、'.join(map(str, n['stab'].get('waves', [1, 2])))} 波（{n['stab']['n_raters']} 人）"
    key = {"两人不一致 gold": round(St["pdis|gold"]["est"], 3), "同人翻转": round(St["rt_flip"]["est"], 3),
           "同人/异人": round(St["bt_share"]["est"], 2), "σ²_r 份额": round(St["rshare|all"]["est"], 3), "M1 满足率移动": round(St["pv_shift|M1"]["est"], 3), "M1 judge 跟随 β": round(St["jv_beta|M1"]["est"], 2)}
    prev_vlog = m98.read_version_log(out_html)
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key})
    vlog = m98.gapfill_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key},
                            extra="本报告的人类数字不变，只有第 1 节图里的“同一 judge 重跑”参照（F1.1.1 的 θ gold）随 98 重算更新")
    vlog = m98.wave3_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="受影响的是同人重测（①）、同项异人对照与换一组人多数票（第二组人票数变多）")
    vlog = m98.wave4_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key},
                          extra="受影响的是同人重测（①，第 4 波带来 (1,4)/(2,4)/(3,4) 三类新的先后配对）、同项异人对照与换一组人多数票")
    vlog = m98.once_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng, "key": key}, R6_TAG, R6_TXT)
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    sh = layer_shares(St)
    jk = R["jack"]
    P = pd.DataFrame(R["profiles"])
    summ = [
        f"两个不同的人在同一项上的不一致率：原判据 {pc(St['pdis|gold'], 1)}，全部版本合并 {pc(St['pdis|all'], 1)}（正式批 G，{mi['n_raters']} 人合并）。",
        f"同一个人隔 ≥ 5 天重标同一项，翻转率 {pc(St['rt_flip'], 1)}（{n['stab']['n_pairs']} 对）；在同一批 {n['stab']['n_items_pairs']} 项上，"
        f"两个不同的人不一致 {pc(St['bt_between'], 1)}，同人 / 异人 = {pc(St['bt_share'])}：<b>人与人之间的分歧，约{m98.cheng(St['bt_share']['est'])}同一个人自己重标也会出现</b>。",
        f"个人松紧（G 理论 σ²_r）只占两人分歧的 {pc(St['rshare|all'], 1)}（刀切法：σ²_r = {jk['all']['est'] * 100:.2f} ± {jk['all']['se'] * 100:.2f} ×10⁻²）；"
        f"{mi['n_raters']} 人里最松与最严相差 {(P['lean'].max() - P['lean'].min()) * 100:.0f} pp，但松紧是稳定的个人特征（原判据与改写上的松紧相关 r = {R['lean_r']['est']:.2f}）。"
        f"三层拼接（点估计）：① 同人手抖 {sh['w']:.0%}、② 个人松紧 {sh['r']:.0%}、③ 个人对具体题的看法 {sh['g']:.0%}。",
        "改写让人更分歧：两人不一致率 " + "；".join(f"{k} {ct(St[f'dpdis|{k}'], d=1)}{sig(St[f'dpdis|{k}'])}" for k in MK)
        + " pp。复合化、去自包含、粗粒化显著上升，涨在 ①+③，个人松紧几乎不变。",
        f"5 人多数票的可靠度：Φ₅ 原判据 {ct(St['phi5|gold'], k=1, sign=False)}；Beta-二项模型下 5 人多数票与“无穷多人多数票”一致 "
        f"{R['curves']['gold']['maj'][KS.index(5)]:.1%}（原判据）。换一组人直接检验：{n['X']['n']} 个重合项上两组多数票不一致 {pc(St['xp_obs|all'], 1)}，"
        f"模型预测 {pc(St['xp_pred|all'], 1)}；第一组 3:2 的项上实测 {pc(St['xp_obs|3'])}。",
        f"自报置信度是有效信号：标“确定（3）”的标注与其余人多数不一致 {pc(St['cf_all|3'], 1)}，标 2 的 {pc(St['cf_all|2'], 1)}，标 1 的 {pc(St['cf_all|1'])}；"
        f"{St['cf_share3']['est']:.0%} 的标注标了 3。",
        f"同一单元改写前后（{n['P']['n']} 对，两侧不同的 5 人）：复合化让满足率降 {ct(St['pv_shift|M1'], d=1)} pp、多数票改判比只换一组人多出 {ct(St['pv_xflip|M1'], d=1)} pp；"
        f"主观化让满足率升 {ct(St['pv_shift|M2'], d=1)} pp；去自包含整体不挪但逐题挪显著；负向化几乎不挪（改判 {St['pv_flip|M4']['est']:.1%}，与只换人预期 {St['pv_flip0|M4']['est']:.1%} 相当）。",
        f"同一单元上 judge 跟着人挪：单元级跟随系数 β 复合化 {ct(St['jv_beta|M1'], k=1, sign=False)}、主观化 {ct(St['jv_beta|M2'], k=1, sign=False)}、"
        f"去自包含 {ct(St['jv_beta|M3'], k=1, sign=False)}，都含 1；9 个 judge 的合议几乎不反着人改；负向化人和 judge 都几乎不动。",
    ]
    S_ = [f"""<h1>F2.1 人类不稳定性：不看 judge，只看人</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　生成脚本 <code>experiments/analysis/101_human_instability.py</code>
（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读）　活文档。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summ)}</ol></div>
<p class="meta">模型（本文；与 F1.1.2 的 judge 侧对称）：标注员 a 对项 u 的单次标注 z ~ Bernoulli(r_au)，r_au = q(u) + α_a + γ_au。
① 同人手抖（r(1−r)）、② 个人松紧 α、③ 人 × 项交互 γ；同一项上随机两人的不一致率 = 2·(E[r(1−r)] + σ²_α + σ²_γ)。
正式批 {len(mi['groups'])} 批（每批 5 名不同的人，共 {mi['n_raters']} 人）<b>合并为一个整体</b>估计；σ²_α 只在同批 5 人之间可识别（各批看的项不同，批间整体松紧与项集混杂）。
CI：95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，各表联合重抽。标注员只用匿名序号；876 旧批无标注员编号，不进本实验。</p>"""]
    S_.append("<h2>0 数据</h2>" + table(["来源", "规模", "用于"], [
        [f"正式批 {'、'.join(mi['groups'])}", f"{mi['n_items']:,} 项（5 票 {mi['n_full']:,}）、{mi['n_raters']} 人、{mi['n_labels']:,} 条二值标注、{mi['n_task']} task；"
         + "、".join(f"{v} {mi['by_version'][v]}" for v in HV), "②③①合计、票型、可靠度、置信度"],
        [f"稳定性臂第 {'、'.join(map(str, n['stab'].get('waves', [1, 2])))} 波（{n['stab']['n_raters']} 人，与 G 批不重叠）",
         f"同人重测 {n['stab']['n_pairs']} 对 / {n['stab']['n_items_pairs']} 项（gold，S_a / S_b 按先后配对；按波次对 "
         + "、".join(f"{k} 波 {v}" for k, v in n['stab'].get('pairs_by_waves', {'1-2': n['stab']['n_pairs']}).items())
         + f"）；这些项上不同人数 {n['stab']['Bt_m']}", "① 同人手抖、同项异人对照"],
        ["两组人重合（主批 5 票 × 稳定性臂 3 或 5 票）", f"{n['X']['n']} 项（" + "、".join(f"{v} {c}" for v, c in n['X']['by_version'].items()) + f"；第二组票数 {n['X']['m2']}）", "换一组人多数票翻不翻"]]))
    S_.append(f"<h2>1 人与人的分歧从哪来</h2>{figure(Fg['layers'], f'(a) 前两行在同一批 {n["stab"]["n_items_pairs"]} 项上（项等权）；第三行为正式批 gold 全部项；judge 参照为 F1.1.1 的 θ（同一 judge × 项 5 次重复的两两不一致率）。(b) ① 取 (a) 前两行之比、② 取正式批 σ²_r 份额、③ 为余量。')}")
    S_.append(ul([
        f"同一批项上：同一个人两次不一致 {pc(St['bt_within'], 1)}，两个不同的人 {pc(St['bt_between'], 1)}。两个人之间多出来的只有约 {(St['bt_between']['est'] - St['bt_within']['est']) * 100:.0f} pp。"
        f"比值的 CI 宽（{pc(St['bt_share'])}），只有 {n['stab']['n_items_pairs']} 项；“约{m98.cheng(St['bt_share']['est'])}”读作量级。"
        + ("比值 CI 不含 1：两个不同的人确实比同一个人两次分歧更大，差额就是 ②③。" if St['bt_share']['ci'][1] < 1 else ""),
        f"稳定性臂这 {n['stab']['n_items_pairs']} 项上两人不一致（{St['bt_between']['est']:.1%}）高于正式批 gold 全部项（{St['pdis|gold']['est']:.1%}）：稳定性臂抽的项人类分歧本来就偏多，所以比值必须在同一批项上算。",
        _drift_txt(St),
        f"③ 是由 1 − ① − ② 拼出来的余量，① 与 ② 来自不同人群（稳定性臂 {n['stab']['n_raters']} 人 vs 正式批 {mi['n_raters']} 人），只作量级参考。",
        f"对照 judge：同一 judge 温度 0 重跑的不一致率远低于同一个人重标——人比 judge 更“手抖”，但 judge 有共享偏（F1.1.2），人没有一组人整体看偏的证据（F1.1.2 第 4 节）。"]))
    S_.append(r6_section())
    S_.append(f"<h2>2 {mi['n_raters']} 名标注员的画像</h2>{figure(Fg['raters'], '松紧 = 该人标注 − 同项 5 人均值（×5/4 去掉自己），在全部 5 票项上平均；与其余人多数不一致率剔除其余 4 人平票的项。')}")
    S_.append(ul([
        f"σ²_r（个人松紧的方差）：原判据 {ct(St['s2r|gold'], sign=False)}、合并 {ct(St['s2r|all'], sign=False)} ×10⁻²；刀切法 SE "
        f"{jk['gold']['se'] * 100:.2f} / {jk['all']['se'] * 100:.2f}。占两人分歧的 {pc(St['rshare|gold'], 1)}（gold）。",
        f"个人松紧从 {P['lean'].min() * 100:+.1f} 到 {P['lean'].max() * 100:+.1f} pp；原判据与改写上的松紧相关 {R['lean_r']['est']:.2f}"
        f" [{R['lean_r']['ci'][0]:.2f}, {R['lean_r']['ci'][1]:.2f}]（{mi['n_raters']} 人重抽）：松紧是个人的稳定特征，但量太小，解释不了分歧。",
        f"与其余人多数不一致率最高的几个人都偏严（松紧与不一致率的相关 {np.corrcoef(P['lean'], P['dis'])[0, 1]:.2f}）："
        "88% 的项人类多数判满足，偏严的人更常落在少数一方——这是基础率造成的，不等于他们标得差。"]))
    S_.append(f"<h2>3 改写对人的影响</h2>{figure(Fg['versions'], '(a) 5 票项的票型分布；(b) 两人不一致率的版本差，与 G 理论 ①+③（σ²_e）、② 个人松紧（σ²_r）各自的差（×2 换到不一致率单位）。')}")
    S_.append(ul([
        "两人不一致率（pp）：" + "；".join(f"{k} {ct(St[f'dpdis|{k}'], d=1)}" for k in MK) + "。",
        "上升几乎全部落在 σ²_e（①+③），个人松紧 σ²_r 的变化都在 0.1 ×10⁻² 量级：改写不会让某些人系统性变严，而是让每个人在每道题上更拿不准。",
        "可靠度 Φ₅ 的变化：" + "；".join(f"{k} {ct(St[f'dphi5|{k}'], k=1)}" for k in MK)
        + "。主观化的分歧没有上升，Φ₅ 却下降，是因为它的项大多一致判“满足”、项间真差异 σ²_p 变小——可靠度系数受项分布影响，比较版本时以不一致率为准。"]))
    pv = lambda x, v: St[f"pv_{x}|{v}"]
    S_.append(f"<h3>3.1 同一单元改写前后，人的票怎么变</h3>" + f23_note()
              + f"<p>配对：同一单元（判据族 × 回答档位）的 gold 5 票项与 Mk 5 票项，共 {n['P']['n']} 对（"
              + "、".join(f"{v} {n['P']['by_version'][v]}" for v in PV)
              + f"；{n['P']['n_task']} task）。两侧由<b>不同批、不同的 5 个人</b>标（同批配对 {n['P']['same_block']} 对），"
              "所以“改写前后的差”里含两组人的二项噪声与批间松紧；前者用 <code>formulas.rewrite_vote_shift</code> 扣掉，"
              "后者用“判据不变、只换一组人”的多数票改判预期（<code>majority_flip_chance</code>，gold 的 Beta-二项先验）作对照。M5 由多条判据合并，无一一对应，不进此节。</p>"
              + figure(Fg["paired"], "(a) 5 人判满足比例的均值，gold → Mk；(b) 净移动 = 整体挪 μ²_Δ + 逐题挪 σ²_Δ，误差棒为净移动的 95% CI；(c) 多数票改判：实测 vs 只换一组人的预期。")
              + figure(Fg["trans"], "票数转移：行 = 原判据上 5 人里判满足的人数，列 = 改写后；格内为单元数，颜色按行归一化。红线分开多数票的两侧，跨线即多数票改判。"))
    S_.append(table(["改写", "满足率 gold → Mk（%）", "整体挪 Δq̄（pp）", "μ²_Δ（×10⁻²）", "σ²_Δ（×10⁻²）", "二项噪声（已扣）", "多数票改判（%）", "只换人预期（%）", "多出（pp）", "改判里 满足→不满足"],
                    [[m98.VLAB[v], f"{pv('qg', v)['est']:.1%} → {pv('qk', v)['est']:.1%}", ct(pv("shift", v), d=1), ct(pv("mu2", v)), ct(pv("s2", v)),
                      f"{pv('noise', v)['est'] * 100:.2f}", pc(pv("flip", v), 1), f"{pv('flip0', v)['est']:.1%}", ct(pv("xflip", v), d=1), pc(pv("down", v))] for v in PV]))
    S_.append(ul([
        f"复合化：满足率显著下降 {ct(pv('shift', 'M1'), d=1)} pp（强档 {ct(pv('shift_st', 'M1'), d=1)}、弱档 {ct(pv('shift_wk', 'M1'), d=1)}），"
        f"多数票改判 {pc(pv('flip', 'M1'), 1)}，比只换一组人多出 {ct(pv('xflip', 'M1'), d=1)} pp，改判里 {pv('down', 'M1')['est']:.0%} 是满足 → 不满足："
        "人确实按“多了一个检查点”从严判了，方向与构造一致。",
        f"主观化：满足率反而上升 {ct(pv('shift', 'M2'), d=1)} pp（模糊写法让人更宽松），多出的改判 {ct(pv('xflip', 'M2'), d=1)} pp，以 不满足 → 满足 为主。",
        f"去自包含：整体不挪（{ct(pv('shift', 'M3'), d=1)}），但逐题挪 σ²_Δ = {ct(pv('s2', 'M3'))} 显著大于 0——各题往不同方向变，"
        f"多出的改判 {ct(pv('xflip', 'M3'), d=1)} pp。",
        f"负向化：整体不挪（{ct(pv('shift', 'M4'), d=1)}），逐题挪也最小（净移动 {ct(pv('net', 'M4'))}，"
        f"{'CI 含 0' if not m98.excl0(pv('net', 'M4')['ci']) else '下限刚过 0、为四种改写里最小'}），多数票改判 {pc(pv('flip', 'M4'), 1)} 与只换一组人的预期"
        f"（{pv('flip0', 'M4')['est']:.1%}）相当：<b>人把负向写法读成了同一个意思</b>，这正是负向化在 judge 侧单题偏也最小的人类对照。",
        "逐题挪 σ²_Δ 是净移动的主体（复合化 μ²_Δ 也只占约一成）：改写对人的影响主要是“每道题被推向不同方向”，不是整体平移。",
        "全票率：" + "；".join(f"{m98.VLAB[v]} {pv('u50g', v)['est']:.0%} → {pv('u50k', v)['est']:.0%}" for v in PV)
        + "（配对子集上；与第 3 节同向：复合化、去自包含让人更分裂，主观化、负向化不变或略升）。",
        "限定：两侧是不同的 5 人，批间整体松紧会混进 Δq̄；“只换一组人”的预期假设标注员可交换，是下界（第 5 节实测换组翻转略高于预测）。"]))
    jv = lambda x, v: St[f"jv_{x}|{v}"]
    f12 = REPO / f"results/analysis/100_four_layer_{TAG}.json"
    fl12 = "见 F1.1.2"
    if f12.exists():
        M_ = json.loads(f12.read_text("utf-8"))["flows"]["M1"]
        fl12 = f"改写后“一起错”的 {sum(r[2] for r in M_)} 道里 {M_[0][2]} 道在原写法下 judge 与人同向"
    lst = lambda x, lab=True: "、".join((f"{m98.VLAB[v]} " if lab else "") + f"{jv(x, v)['est']:.1%}" for v in PV)
    S_.append(f"<h3>3.2 同一单元改写前后：人怎么变，judge 怎么变</h3>"
              f"<p>在 3.1 的配对单元上加 9 个 judge 的主网格单次判定（同 F1.1.1/F1.1.2；两侧 9 个都有判定的 {n['Q']['n']} 对）。"
              "人：5 人判满足比例 q 与多数票；judge：9 个判满足的比例 p 与 9 票多数（合议）。"
              "跟随 / 不跟随 / 反向按 <code>formulas.pair_direction_table</code>；单元级跟随系数 β = Cov(Δp, Δq) / (Var(Δq) − 人类二项噪声)"
              "（<code>fidelity_beta</code>），分母区间下限 ≤ 0 时记不可识别（<code>beta_identifiable</code>）。</p>"
              + figure(Fg["jpair"], "(a) 人与 judge 判满足比例的移动；(b) 人类多数票改判的单元里 judge 合议的反应，右侧为这些人类改判中“只换一组人也会改”的期望占比（Σ majority_flip_chance / 人类改判数，可超过 100%）；(c) 每点一个单元，线为 β 斜率，虚线 = judge 与人移动相同。"))
    S_.append(table(["改写", "人 Δq（pp）", "judge Δp（pp）", "人多数票改判", "judge 合议改判", "单个 judge 改判", "人改 → judge 跟", "人改 → judge 不改", "人不改 → judge 改", "人改中偶然占比", "β"],
                    [[m98.VLAB[v], ct(jv("dh", v), d=1), ct(jv("dj", v), d=1), pc(jv("hflip", v), 1), pc(jv("jflip", v), 1), f"{jv('j1flip', v)['est']:.1%}",
                      pc(jv("follow", v)), pc(jv("nonfollow", v)), pc(jv("extra", v), 1), f"{jv('s_chance', v)['est']:.0%}",
                      (ct(jv("beta", v), k=1, sign=False) if F.beta_identifiable(St[f"jv_den|{v}"]["ci"][0]) else "不可识别")] for v in PV]))
    S_.append(ul([
        f"方向与幅度上 judge 跟着人走：复合化人 {ct(jv('dh', 'M1'), d=1)}、judge {ct(jv('dj', 'M1'), d=1)} pp；主观化人 {ct(jv('dh', 'M2'), d=1)}、judge {ct(jv('dj', 'M2'), d=1)} pp；"
        f"去自包含、负向化两边都不显著。单元级 β：复合化 {ct(jv('beta', 'M1'), k=1, sign=False)}、主观化 {ct(jv('beta', 'M2'), k=1, sign=False)}、"
        f"去自包含 {ct(jv('beta', 'M3'), k=1, sign=False)}，都含 1——<b>平均而言，人在哪道题上挪多少，judge 也挪多少</b>。"
        + (f"负向化人几乎不动，β {ct(jv('beta', 'M4'), k=1, sign=False)}"
           + ("（不含 1：judge 比人挪得少；但人的逐题挪动很小、分母区间下限仅 "
              f"{St['jv_den|M4']['ci'][0] * 100:.2f} ×10⁻²，β 很不稳，只作参考）。" if St['jv_beta|M4']['ci'][1] < 1 else "，只作参考。")
           if F.beta_identifiable(St["jv_den|M4"]["ci"][0]) else "负向化人几乎不动，β 不可识别。"),
        f"复合化 judge 合议的改判 {jv('dj_down', 'M1')['est']:.0%} 是满足 → 不满足，与人（{St['pv_down|M1']['est']:.0%}）同向；主观化 judge 合议改判以 不满足 → 满足 为主，也与人同向。"
        "judge 合议几乎没有反着人改（反向：" + "、".join(f"{m98.VLAB[v]} {jv('reverse', v)['est']:.0%}" for v in PV) + "）。",
        f"“人改了、judge 没改”的比例看上去很高（复合化 {jv('nonfollow', 'M1')['est']:.0%}、负向化 {jv('nonfollow', 'M4')['est']:.0%}），但人类改判里本来就有一大块是换一组人的偶然改判"
        f"（期望占比：复合化 {jv('s_chance', 'M1')['est']:.0%}、主观化 {jv('s_chance', 'M2')['est']:.0%}、去自包含 {jv('s_chance', 'M3')['est']:.0%}、负向化 {jv('s_chance', 'M4')['est']:.0%}），"
        f"这些对上 judge 不改才是对的。负向化上人类改判{'可以全部' if jv('s_chance', 'M4')['est'] >= 1 else '几乎全部可以'}用偶然解释，judge 合议几乎不改（改判 "
        f"{jv('jflip', 'M4')['est']:.1%}）是正确行为。用 <code>deconvolve_nonfollow</code> 去卷积在 s 这么大时极不稳定，不报。",
        f"人不改、judge 合议却改了（多余改判）：{lst('extra')}；"
        f"单个 judge 的改判率（{lst('j1flip', False)}）与人的 5 人多数票改判相近，9 票合议后更稳。",
        "与 F1.1.2 的关系：β ≈ 1 说的是“平均跟随”，单元上偏离这条线的部分（ω = Δp − βΔq）就是改写放大的 judge 偏差；"
        f"复合化上 judge 合议既按人的方向从严、又有若干单元被一起带偏（F1.1.2 冲积图：{fl12}），两者不矛盾。",
        "限定：人的两侧是不同的 5 人，judge 两侧是同 9 个模型；单个 judge 的改判含温度 0 下的重跑抖动（约 3%，F1.1.1），未扣。"]))
    rv = lambda r, x, v: St[f"r{r}_jv_{x}|{v}"]
    bt = lambda r, v: (ct(rv(r, "beta", v), k=1, sign=False) if F.beta_identifiable(St[f"jv_den|{v}"]["ci"][0]) else "不可识别")
    RS = {"gpt-6-astra": "OpenAI gpt-6-astra", "claude-opus-5": "Anthropic opus-5", "DeepSeek-V4-Flash": "DeepSeek V4-Flash", "GLM-5.2": "智谱 GLM-5.2"}
    S_.append("<h4>代表 judge 逐个（主表口径）</h4><p>OpenAI / Anthropic / DeepSeek / 智谱 各取一个、取该家与人多数一致率最高的型号（2026-10-11 定；Gemini 暂不纳入）。"
              "单个 judge 时“judge 合议”换成该 judge 自己的判定，其余口径同上表。</p>"
              + table(["judge", "改写", "judge Δp（pp）", "改判", "人改 → 跟", "人改 → 反着改", "人不改 → judge 改", "β"],
                      [[RS[m] if c == 0 else "", m98.VLAB[v], ct(rv(r, "dj", v), d=1), pc(rv(r, "jflip", v), 1), pc(rv(r, "follow", v)),
                        pc(rv(r, "reverse", v)), pc(rv(r, "extra", v), 1), bt(r, v)]
                       for r, m in enumerate(REP) for c, v in enumerate(PV)]))
    oth = [0, 2, 3]                                        # opus-5（r=1）之外的三家
    span_ = lambda x, v, rs, f_: f"{f_(min(rv(r, x, v)['est'] for r in rs))}–{f_(max(rv(r, x, v)['est'] for r in rs))}"
    b2 = lambda v: f"{min(rv(r, 'beta', v)['est'] for r in range(len(REP))):.2f}–{max(rv(r, 'beta', v)['est'] for r in range(len(REP))):.2f}"
    has1 = lambda v: "都含 1" if all(rv(r, "beta", v)["ci"][0] <= 1 <= rv(r, "beta", v)["ci"][1] for r in range(len(REP))) else "并非都含 1"
    nh = lambda v: round(jv("hflip", v)["est"] * n["Q"]["by_version"][v])          # 人类多数票改判的单元数
    S_.append(ul([
        f"复合化上四家与 9 个合议几乎相同：β 在 {b2('M1')}、区间{has1('M1')}，judge 判满足比例降 "
        + span_("dj", "M1", range(len(REP)), lambda x: f"{-x * 100:.1f}") + f" pp，与人（{jv('dh', 'M1')['est'] * 100:+.1f}）同向同量。",
        f"主观化：四家 β 在 {b2('M2')}、区间{has1('M2')}；opus-5 往“宽松”挪得最少（Δp " + ct(rv(1, "dj", "M2"), d=1) + "），其余三家 "
        + span_("dj", "M2", oth, lambda x: f"{x * 100:+.1f}") + f" pp，人 {jv('dh', 'M2')['est'] * 100:+.1f}。",
        "去自包含差别最大：opus-5 的 β " + bt(1, "M3") + "、人改判时只跟 " + f"{rv(1, 'follow', 'M3')['est']:.0%}" + "，其余三家 β 约 "
        + span_("beta", "M3", oth, lambda x: f"{x:.2f}") + "、跟 " + span_("follow", "M3", oth, lambda x: f"{x:.0%}") + f"；但人改判只有 {nh('M3')} 道，只看量级。",
        "负向化：人的改判几乎都可用“换一组人”解释（3.2 正文），单个 judge 跟或反着改的几道都在偶然范围内；DS-V4-Flash 反着改 "
        + f"{rv(2, 'reverse', 'M4')['est']:.0%}" + f"（{nh('M4')} 道里 {round(rv(2, 'reverse', 'M4')['est'] * nh('M4'))} 道）"
        + ("；逐个 β 区间都很宽，只看方向。" if F.beta_identifiable(St["jv_den|M4"]["ci"][0]) else "。"),
        "人不改、judge 却改了：复合化上 opus-5 最低（" + f"{rv(1, 'extra', 'M1')['est']:.1%}" + "，其余三家 " + span_("extra", "M1", oth, lambda x: f"{x:.1%}")
        + "），与它重跑抖动最低（F2.2）一致；其余版本四家都在 "
        + f"{min(rv(r, 'extra', v)['est'] for r in range(len(REP)) for v in PV[1:]):.0%}–{max(rv(r, 'extra', v)['est'] for r in range(len(REP)) for v in PV[1:]):.0%}、区间重叠。",
        "结论：主表逐个报告不改变 3.2 的结论——单个强 judge 与 9 个合议都“平均跟着人走”；9 个合议的价值主要在抹平弱 judge（F2.2 第 2 节），不在强 judge 之上再提升。"]))
    S_.append(f"<h2>4 多少人的多数票才够稳</h2>{figure(Fg['curves'], '(a) Beta-二项拟合（formulas.beta_binomial_fit，逐版本）下 formulas.majority_truth_agreement；标注员可交换，不含个人松紧，为上界。(b) formulas.rater_reliability，Φ_K = σ²_p / (σ²_p + (σ²_r + σ²_e)/K)。虚线 K = 5 为本项目设计。')}")
    mj = R["curves"]
    S_.append(ul([
        "K 人多数票与“无穷多人多数票”一致（原判据）：" + "、".join(f"K={k} {mj['gold']['maj'][i]:.1%}" for i, k in enumerate(KS) if k in (1, 3, 5, 9, 21)) + "。",
        f"5 人到 9 人只提高约 {(mj['gold']['maj'][KS.index(9)] - mj['gold']['maj'][KS.index(5)]) * 100:.1f} 个百分点；复合化、粗粒化同样 K 下低 "
        f"{(mj['gold']['maj'][KS.index(5)] - mj['M1']['maj'][KS.index(5)]) * 100:.1f}、{(mj['gold']['maj'][KS.index(5)] - mj['M5']['maj'][KS.index(5)]) * 100:.1f} 个百分点（K = 5）。",
        f"Φ₅ 在原判据上约 {St['phi5|gold']['est']:.2f}，按心理测量学惯例（≥ 0.8）可用；主观化、去自包含、粗粒化降到 "
        f"{min(St[f'phi5|{v}']['est'] for v in ('M2', 'M3', 'M5')):.2f}–{max(St[f'phi5|{v}']['est'] for v in ('M2', 'M3', 'M5')):.2f}。"]))
    S_.append(f"<h2>5 换一组人，多数票会不会翻</h2>{figure(Fg['cross'], '第二组人：稳定性臂（与 G 批不重叠），只取第二组恰有 3 或 5 票的项，避免平票。预测：formulas.majority_flip_chance（给定第一组 k/5 票的 Beta-二项后验预测）。')}")
    S_.append(ul([
        f"合并：实测 {pc(St['xp_obs|all'], 1)}，预测 {pc(St['xp_pred|all'], 1)}；第一组 5:0 的项实测 {pc(St['xp_obs|5'], 1)}、4:1 {pc(St['xp_obs|4'])}、3:2 {pc(St['xp_obs|3'])}。",
        f"实测{'略高于' if St['xp_obs|all']['est'] > St['xp_pred|all']['est'] else '不高于'}“标注员可交换”的预测，但 CI 重叠：两组人之间没有可分辨的系统差别，多数票翻转主要来自 3:2、4:1 这类本来就勉强的项。",
        f"实际含义：5:0 的终标几乎不会被换一组人推翻，3:2 的终标约 {St['xp_obs|3']['est']:.0%} 会（{n['X']['by_margin'].get('3', 0)} 项，CI {pc(St['xp_obs|3'])}）——这类项上的“人类终标”很不牢靠。"]))
    S_.append(f"<h2>6 自报置信度准不准</h2>{figure(Fg['conf'], '(a) 每条标注与其余人多数（剔除平票）是否一致，按该条自报置信度分档；(b) 稳定性臂同人重测，按先一次标注的置信度分档。')}")
    S_.append(ul([
        f"不一致率随置信度单调上升：3 → {St['cf_all|3']['est']:.1%}、2 → {St['cf_all|2']['est']:.1%}、1 → {St['cf_all|1']['est']:.0%}；原判据与改写判据同形。",
        f"重测翻转：第一次标 3 的 {pc(St['rt_flip_c3'], 1)}，标 1–2 的 {pc(St['rt_flip_c12'], 1)}（后者样本少）。",
        "可用作加权或筛选：置信度低的标注更可能是少数派、也更可能重测翻转。"]))
    S_.append("<h2>7 对论文的含义</h2>" + ul([
        "人类参照的不稳定主要是“同一个人自己拿不准”，不是“不同的人有稳定的不同看法”，也不是“某一组人整体看偏”。这支持把 q 定义为“人群倾向”、用 5 人比例 q̂ 而不是多数票作参照。",
        "改写让人更拿不准（复合化、去自包含、粗粒化不一致率上升 3–4 pp），与 F1.1.1 的“坏写法的代价约一半在人这边”一致。",
        "与 judge 对照：人更手抖、没有共享偏；judge 几乎不手抖、但有共享偏。两边的误差结构正好相反——这条对照可作为论文的一个小节。",
        "待定：是否进论文、用什么标准算验证通过，由用户看完后定。"]))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/analysis/101_human_instability.py --stage compute</code>", "装载 + 联合任务簇 bootstrap", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/101_human_instability.py --stage report</code>", "作图 + 本报告", f"<code>{out_html.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/101b_human_instability_plain.py</code>", "人话版", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>experiments/analysis/126_review_invariance_jitter.py</code>", "1.1 小节评审复算 R6（formulas.matched_instability_ratio）", f"<code>{F126_JSON.relative_to(ROOT)}</code>"],
        ["<code>lib/formulas.py</code>（人类不稳定性段）", "gtheory_pxr、rater_reliability、majority_truth_agreement、panel_disagreement_prob（另用 retest_noise_var、beta_binomial_fit、majority_flip_chance）",
         "单测 <code>tests/test_three_layer.py</code>"],
        ["输入", "人类标注", "<code>data/human_labels/batch4k_g*_*.jsonl</code>（每组最新）；<code>data/human_labels/stability_wave*_*.jsonl</code>（全部已回收波次）"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F2.1 人类不稳定性</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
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
