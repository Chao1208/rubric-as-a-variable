#!/usr/bin/env python3
"""F3.5 判定提示稳健性（技术版）：同一批项 × 3 个判定提示 × 4 个 judge，写法敏感度、与人一致率、保真、共享偏是不是提示的产物。

撰写者：develop agent（F3.5 判定提示稳健性分析）　时间：2026-10-16 14:35
openspec：openspec/changes/prompt-robustness/（design.md §3 六项分析、§4 预期 H1–H3；tasks.md 任务 7）

提示（design §2）：P0 percriterion_cot_zh_v1（原提示，本臂内重跑）；P1 percriterion_direct_zh_v1（去推理链）；
P2 percriterion_intent_zh_v1（口径 2 由"按字面执行"换成"按判据意图执行"）。judge = gpt-6-astra、claude-opus-5、DeepSeek-V4-Flash、GLM-5.2。

口径
    第 1 遍（sample_idx = 0）出主结果。第 2 遍（sample_idx = 1）按唯一键完整度自动启用：12 个（提示 × judge）格的
    k = 2 唯一键都 ≥ 99.5% 期望才算齐（`prompt_abl_status.cell`，同键取最新）；不齐则报告注明"待第 2 遍"、不报这些量：
    各提示自己的重跑抖动与 Δflip、四层模型 ev1 拆分（σ²_ξ、η/ε）、保真的 judge 噪声、M5 相对重跑的超额、P0 臂内重跑抖动。
    共同子集：所需的 12 个格全部有二值判定的单元才进分析（CANNOT_ASSESS、invalid、refused、缺失一律剔除；
    DeepSeek-V4-Flash 的 refused 为服务方固定拒答，按永久缺失）。M0 剔除认证失败的 2 条（98.M0_CHECK）。
 1 写法敏感度：单元 u = (判据族, 回答档位)；flip_{p,j}(Mk) = mean_u 1{y(gold) ≠ y(Mk)}，"4 judge 平均" = 单 judge 改判率的平均；
   相对 M0 的增量 inc = flip(Mk) − flip(M0)（各版本全部单元的均值相减，同 102 的 pr_j1flip_vs0）。Δflip = flip − gold 重跑抖动
   （`formulas.delta_flip`）两边减去的是同一个抖动，故增量不依赖抖动、k = 1 即可估。
 2 稳健性主检验：dP(Mk) = inc_P(Mk) − inc_P0(Mk)，P ∈ {P1, P2}、Mk ∈ {M1..M4}，事先声明这 8 个、Holm 校正
   （`ranking.holm`；p = bootstrap 双侧 `stats.bootstrap_p_two_sided`）；inc 的符号与"CI 是否含 0"是否保持；
   版本排序（M0..M4 的 flip，5 个版本）在提示间的 Kendall τ（`stats.kendall_tau`）。H1 的"τ 高"按 τ ≥ 0.6 读
   （10 对版本里至多 2 对换序；本报告取的读数口径）。
   M5：没有与 gold 一一对应的单元（同 F2.2），在 (task, 回答档位) 上比整张 rubric 得分 |S(M5) − S(gold)|
   （`formulas.rubric_score`，polarity 有向、等权）；没有 M0 对照，k = 2 后报相对重跑 |S(gold, 第 2 遍) − S(gold, 第 1 遍)| 的超额。
 3 与人一致率：876 + G1–G8 多数票（98.load_human，同 98/97；无严格多数项已剔除），`formulas.majority_agreement`；另列主网格原判定。
 4 保真：稳定性臂单元，人类侧同 94（`m94.human_units`，同人配对、unpooled 噪声；全部已回收波次 `io.stability_wave_files`）；
   judge 侧 δ̂_J = 4 judge 平均移动（`formulas.panel_shift`；k = 1 时 min_draws = 1，judge 噪声记 0 ⇒ V_J* 偏大、Frisch 上端点偏宽）；
   报 E δ_J − E δ_H、C = Cov(δ̂_J, δ̂_H)、全部单元 Frisch 区间与 β（`m94.estimate`，不可识别规则同 94：分母 CI 下限 ≤ 0 不报 β）。
 5 四层（4-judge 面板，有人类标注的项）：σ̂²_η（`formulas.shared_item_var`）、共享占比 η / (Var(d) − h̄)（= 100 的 Jshev，不含 ev1）、
   η / 总误差（Jshtot）；跨提示共享偏协方差与相关 ρ_η（`identifiability.cross_condition_eta` / `eta_cross_corr`，去衰减）；
   12 成员面板（judge × 提示）的 σ̂²_η 只作描述。
 6 漂移：P0 本臂重跑 vs 主网格原判定（同 judge、同项、sample 0）的一致率与满足率差；对照 F2.2 的 gold 重跑抖动（102 json）。
CI：95% 百分位任务簇 bootstrap（簇 = task，B = 2000）；1/2/3/5/6 联合重抽（派生量在同一组重抽上运算），4 单独重抽（同簇）。
产出
    results/analysis/121_prompt_robustness.json
    Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-技术版.html（人话版由 121b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/121_prompt_robustness.py --stage compute
    .venv/bin/python experiments/analysis/121_prompt_robustness.py --stage report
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
from lib import formulas as F, identifiability as I, ids, io as libio, labels as LB, ranking as RK, stats as S  # noqa: E402


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m98 = _load("m98", "experiments/analysis/98_three_layer.py")
m94 = _load("m94", "experiments/analysis/94_fidelity.py")
mst = _load("mst", "experiments/judge_runner/prompt_abl_status.py")     # PROMPTS / JUDGES / runner.cache_key / preamble_len

OUT = REPO / "results/analysis/121_prompt_robustness.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-技术版.html"
PLAIN = "2026-10-16-F3.5-判定提示稳健性-人话版.html"
AUTHOR = "develop agent（F3.5 判定提示稳健性分析）"
ITEMS = REPO / "data/prompt_abl_items.jsonl"
JUDGE_D = REPO / "results/judge"
F102 = REPO / "results/analysis/102_judge_instability.json"
P = ["cot", "direct", "intent"]                      # 臂代号（= results/judge/prompt_abl_<代号>）
PN = {"cot": "P0", "direct": "P1", "intent": "P2"}
PL = {"cot": "P0 原提示（逐条推理、按字面）", "direct": "P1 去推理链", "intent": "P2 按意图执行"}
JUDGES = list(mst.JUDGES)
JS = {"gpt-6-astra": "gpt-6-astra", "claude-opus-5": "opus-5", "DeepSeek-V4-Flash": "DS-V4-Flash", "GLM-5.2": "GLM-5.2"}
UV = ["M0", "M1", "M2", "M3", "M4"]                  # 有 gold 一一对应单元的版本
MK = UV[1:]
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]          # 有人类标注的版本
FV = ["M1", "M2"]                                    # 稳定性臂保真
K2_READY = 0.995                                     # 第 2 遍按唯一键完整度 ≥ 99.5% 才启用
TAU_HIGH = 0.6                                       # H1 "版本排序 τ 高" 的读数口径（10 对里至多 2 对换序）
B, SEED = 2000, 20261016
nP, nJ = len(P), len(JUDGES)


# ================================================================ 装载
def load_arm(arm: str, pv: str, model: str, item_ids: list) -> tuple[dict, dict]:
    """一个（提示, judge）格 → ({sample: {item_id: 'MET'|'UNMET'}}（只留二值判定）, 完整度)。

    同键取最新（redo 语义，`io.latest_by_key`）；完整度按期望缓存键（`runner.cache_key`，含提示版本与臂标签）唯一计数，
    与 prompt_abl_status.py 同一口径；另统计 JSON 前带推理文字的比例（`prompt_abl_status.preamble_len` > 40 字符）。
    """
    mst.R.RUN_TAG = f"prompt_abl_{arm}"
    f = JUDGE_D / f"prompt_abl_{arm}" / ids.model_slug(model) / "results.jsonl"
    recs = libio.latest_by_key(libio.iter_jsonl(f, on_error="skip")) if f.exists() else {}
    out, comp = {}, {}
    for s in (0, 1):
        exp = {mst.R.cache_key(model, pv, i, s): i for i in item_ids}
        st, pre, n_ok = {}, 0, 0
        for k, i in exp.items():
            r = recs.get(k)
            status = r["status"] if r else "missing"
            st[status] = st.get(status, 0) + 1
            if r and status == "ok":
                n_ok += 1
                pre += mst.record_preamble_len(r) > 40
                if r.get("verdict") in (LB.MET, LB.UNMET):
                    out.setdefault(s, {})[i] = r["verdict"]
                else:
                    st["ok_CA"] = st.get("ok_CA", 0) + 1
        got = len(exp) - st.get("missing", 0)
        comp[s] = {"expected": len(exp), "got": got, "got_frac": got / len(exp), "status": st,
                   "binary": len(out.get(s, {})), "reasoning_text_rate": pre / n_ok if n_ok else None}
    return out, comp


def load_main(model: str) -> dict:
    """主网格原判定（percriterion_cot_zh_v1 / t = 0 / sample 0）→ {item_id: 二值判定}。"""
    v = RK.load_verdicts_by_sample(JUDGE_D / ids.model_slug(model) / "results.jsonl").get(0, {})
    return {i: x for i, x in v.items() if x in (LB.MET, LB.UNMET)}


def m0_fails() -> set:
    return {k for k, v in json.loads(m98.M0_CHECK.read_text("utf-8")).items() if v["verdict"] != "pass"}


def y01(v: dict, i: str) -> float:
    x = v.get(i)
    return np.nan if x is None else (1.0 if x == LB.MET else 0.0)


def stack(V: dict, iids: list, s: int = 0) -> np.ndarray:
    """→ (n, nP, nJ) 的 0/1 数组（缺失 NaN）。V[p][j] = {sample: {item: verdict}}。"""
    out = np.full((len(iids), nP, nJ), np.nan)
    for a, p in enumerate(P):
        for b, j in enumerate(JUDGES):
            v = V[p][j].get(s, {})
            out[:, a, b] = [y01(v, i) for i in iids]
    return out


# ================================================================ 表
def unit_table(V: dict, item_ids: list, fails: set) -> pd.DataFrame:
    """单元 u = (判据族, 档位)：gold 项 × Mk 项（M0–M4）。只留 12 格两侧都有二值判定的单元（共同子集）。"""
    iset = set(item_ids)
    rows = []
    for i in item_ids:
        v = ids.variant_type_of(i)
        if v not in UV or (v == "M0" and ids.criterion_id_of(i) in fails):
            continue
        g = f"{ids.family_id_of(i)}__{ids.variant_of(i)}"
        if g in iset:
            rows.append({"version": v, "task": ids.task_id_of(i), "unit": g, "gold": g, "mut": i})
    U = pd.DataFrame(rows)
    return U


def table_arrays(U: pd.DataFrame, V: dict, s: int = 0) -> tuple[np.ndarray, np.ndarray]:
    return stack(V, U["gold"].tolist(), s), stack(V, U["mut"].tolist(), s)


def finite_rows(*arrs) -> np.ndarray:
    m = np.ones(len(arrs[0]), bool)
    for a in arrs:
        m &= np.isfinite(a.reshape(len(a), -1)).all(1)
    return m


# ================================================================ 统计量（每个 spec：names + fn(idx) → 向量）
def _bymean(x: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    c = np.bincount(codes, minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.bincount(codes, x, minlength=n) / c


def spec_units(U: pd.DataFrame, G: np.ndarray, K: np.ndarray) -> m98.Spec:
    """第 1/2 项：逐（提示, judge, 版本）改判率 flip、判满足比例移动 dp；相对 M0 的增量 inc；提示间增量之差 dP；版本排序 τ。"""
    vi = U["version"].map({v: k for k, v in enumerate(UV)}).to_numpy()
    FL, DP = (G != K).astype(float), K - G
    nV = len(UV)
    jn = JUDGES + ["panel"]
    names = ([f"flip|{p}|{j}|{v}" for p in P for j in jn for v in UV] + [f"dp|{p}|{v}" for p in P for v in UV]
             + [f"inc|{p}|{j}|{k}" for p in P for j in jn for k in MK]
             + [f"dP|{p}|{j}|{k}" for p in P[1:] for j in jn for k in MK]
             + [f"tau|{a}|{b}" for a, b in combinations(P, 2)] + [f"tauinc|{a}|{b}" for a, b in combinations(P, 2)])

    def fn(idx):
        c = vi[idx]
        fl = np.array([[_bymean(FL[idx, a, b], c, nV) for b in range(nJ)] for a in range(nP)])     # (P, J, V)
        dp = np.array([np.mean([_bymean(DP[idx, a, b], c, nV) for b in range(nJ)], axis=0) for a in range(nP)])
        fl = np.concatenate([fl, fl.mean(1, keepdims=True)], axis=1)                              # (P, J+1, V)
        inc = fl[:, :, 1:] - fl[:, :, :1]
        dP = inc[1:] - inc[:1]
        tau = [S.kendall_tau(fl[a, -1], fl[b, -1]) for a, b in combinations(range(nP), 2)]
        taui = [S.kendall_tau(inc[a, -1], inc[b, -1]) for a, b in combinations(range(nP), 2)]
        return np.concatenate([fl.ravel(), dp.ravel(), inc.ravel(), dP.ravel(), tau, taui])
    return m98.Spec(names, fn)


def spec_jitter(GI: pd.DataFrame, Y0: np.ndarray, Y1: np.ndarray) -> m98.Spec:
    """（第 2 遍齐后）各提示自己的重跑抖动：同一项两遍判定不一致率（gold 项 / 全部项），逐 judge 与 4 judge 平均。
    两遍任一缺二值判定的（提示, judge, 项）不计。"""
    isg = (GI["version"] == "gold").to_numpy()
    ok = np.isfinite(Y0) & np.isfinite(Y1)
    D = np.where(ok, (Y0 != Y1).astype(float), 0.0)
    names = [f"jit{s}|{p}|{j}" for s in ("g", "a") for p in P for j in JUDGES + ["panel"]]

    def fn(idx):
        out = []
        for sel in (idx[isg[idx]], idx):
            with np.errstate(invalid="ignore", divide="ignore"):
                m = D[sel].sum(0) / ok[sel].sum(0)
            out.append(np.concatenate([m, m.mean(1, keepdims=True)], axis=1).ravel())
        return np.concatenate(out)
    return m98.Spec(names, fn)


def spec_m5(M: pd.DataFrame, SG: np.ndarray, S5: np.ndarray, SM: np.ndarray, SG1) -> m98.Spec:
    """M5：(task, 档位) 上整张 rubric 得分移动 |S(M5) − S(gold)| 与带号移动；P0 跨运行（本臂 vs 主网格）的 |ΔS|；
    第 2 遍齐后另报各提示 gold 重跑的 |ΔS| 与 M5 的超额。"""
    A = np.abs(S5 - SG)
    Sg = S5 - SG
    X = np.abs(SG[:, 0, :] - SM)                            # P0 本臂 vs 主网格（含漂移）
    R1 = None if SG1 is None else np.abs(SG1 - SG)
    jn = JUDGES + ["panel"]
    names = ([f"m5abs|{p}|{j}" for p in P for j in jn] + [f"m5sgn|{p}" for p in P] + [f"m5dP|{p}" for p in P[1:]]
             + [f"m5xrun|{j}" for j in jn])
    if R1 is not None:
        names += [f"m5rr|{p}|{j}" for p in P for j in jn] + [f"m5ex|{p}" for p in P]

    def fn(idx):
        a = A[idx].mean(0)
        a = np.concatenate([a, a.mean(1, keepdims=True)], axis=1)
        x = X[idx].mean(0)
        out = [a.ravel(), Sg[idx].mean(0).mean(1), a[1:, -1] - a[0, -1], np.r_[x, x.mean()]]
        if R1 is not None:
            r = R1[idx].mean(0)
            r = np.concatenate([r, r.mean(1, keepdims=True)], axis=1)
            out += [r.ravel(), a[:, -1] - r[:, -1]]
        return np.concatenate(out)
    return m98.Spec(names, fn)


def spec_drift(D: pd.DataFrame, Y0: np.ndarray, YM: np.ndarray, Y1) -> m98.Spec:
    """第 6 项：P0 本臂 vs 主网格原判定（同 judge、同项、sample 0）一致率与满足率差（gold / 全部）；
    换提示改判率（P1/P2 vs P0，同项 sample 0）；第 2 遍齐后各提示全部项的重跑不一致率。"""
    isg = (D["version"] == "gold").to_numpy()
    jn = JUDGES + ["panel"]
    names = ([f"drift_agree|{s}|{j}" for s in ("gold", "all") for j in jn] + [f"drift_dmet|{j}" for j in jn]
             + [f"drift_n|{j}" for j in JUDGES] + [f"chg|{p}|{j}" for p in P[1:] for j in jn])
    if Y1 is not None:
        names += [f"rerun|{p}|{j}" for p in P for j in jn] + [f"drift_ex|{j}" for j in jn]

    def mean_ok(x, ok):
        return float(x[ok].mean()) if ok.any() else np.nan

    def fn(idx):
        ag = {"gold": [], "all": []}
        dm, nn, ch = [], [], {p: [] for p in P[1:]}
        for b in range(nJ):
            ok = np.isfinite(Y0[idx, 0, b]) & np.isfinite(YM[idx, b])
            eq = (Y0[idx, 0, b] == YM[idx, b]).astype(float)
            ag["all"].append(mean_ok(eq, ok))
            ag["gold"].append(mean_ok(eq, ok & isg[idx]))
            dm.append(mean_ok(Y0[idx, 0, b] - YM[idx, b], ok))
            nn.append(float(ok.sum()))
            for a, p in enumerate(P[1:], start=1):
                o2 = np.isfinite(Y0[idx, 0, b]) & np.isfinite(Y0[idx, a, b])
                ch[p].append(mean_ok((Y0[idx, a, b] != Y0[idx, 0, b]).astype(float), o2))
        out = [np.r_[ag["gold"], np.mean(ag["gold"])], np.r_[ag["all"], np.mean(ag["all"])], np.r_[dm, np.mean(dm)], nn]
        out += [np.r_[ch[p], np.mean(ch[p])] for p in P[1:]]
        if Y1 is not None:
            rr = np.full((nP, nJ), np.nan)
            for a in range(nP):
                for b in range(nJ):
                    ok = np.isfinite(Y0[idx, a, b]) & np.isfinite(Y1[idx, a, b])
                    rr[a, b] = mean_ok((Y0[idx, a, b] != Y1[idx, a, b]).astype(float), ok)
            rr = np.concatenate([rr, rr.mean(1, keepdims=True)], axis=1)
            dex = (1 - np.r_[ag["all"], np.mean(ag["all"])]) - rr[0]
            out += [rr.ravel(), dex]
        return np.concatenate(out)
    return m98.Spec(names, fn)


def _center_v(D: np.ndarray, vc: np.ndarray, nv: int) -> np.ndarray:
    """(n, C) 按版本组逐列去均值（版本不同的 μ 不能混在一个均值里，同 100 的 ov_all）。"""
    out = D.copy()
    for v in range(nv):
        s = vc == v
        if s.any():
            out[s] -= D[s].mean(0)
    return out


HVA = HV + ["all"]


def spec_human(HT: pd.DataFrame, Y: np.ndarray, YM: np.ndarray, Y1) -> m98.Spec:
    """第 3 项（与人一致率）与第 5 项（四层：σ̂²_η、共享占比、跨提示共享偏相关、12 成员面板）。

    Y：(n, P, J) 第 1 遍；YM：(n, J) 主网格原判定（可 NaN，只进一致率的"main"列）；Y1：第 2 遍（齐后才给，用于 ev1）。
    四层只用 m ≥ 2 的项（人类噪声 q̂(1−q̂)/(m−1) 才有定义）。
    """
    vc = HT["version"].map({v: k for k, v in enumerate(HV)}).to_numpy()
    q, m = HT["q"].to_numpy(float), HT["m"].to_numpy(float)
    nv = len(HV)
    A = F.majority_agreement(Y.reshape(len(Y), -1), np.repeat(q[:, None], nP * nJ, 1)).reshape(Y.shape)
    AM = np.where(np.isfinite(YM), F.majority_agreement(np.nan_to_num(YM), np.repeat(q[:, None], nJ, 1)), np.nan)
    ok_m = m >= 2
    hn = np.where(ok_m, q * (1 - q) / np.where(ok_m, m - 1, 1), np.nan)
    Dd = Y - q[:, None, None]                                          # (n, P, J)
    jn = JUDGES + ["panel"]
    pairs = list(combinations(range(nP), 2))
    names = ([f"agr|{p}|{j}|{v}" for p in P + ["main"] for j in jn for v in HVA] + [f"dagr|{p}|{v}" for p in P[1:] for v in HVA]
             + [f"{k}|{p}|{v}" for k in ("eta", "shev", "shtot") for p in P for v in HVA]
             + [f"deta|{p}|{v}" for p in P[1:] for v in HVA]
             + [f"{k}|{P[a]}|{P[b]}|{v}" for k in ("c12", "rho") for a, b in pairs for v in HVA]
             + ["pc12|samej", "pc12|samep", "pc12|diff", "eta12"])
    if Y1 is not None:
        names += [f"{k}|{p}|{v}" for k in ("ev1", "xi", "share") for p in P for v in HV]
        P1 = (Y + Y1) / 2

    def fn(idx):
        c = vc[idx]
        out = []
        for a in range(nP):
            for b in range(nJ):
                out.append(np.r_[_bymean(A[idx, a, b], c, nv), A[idx, a, b].mean()])
            out.append(np.mean(out[-nJ:], axis=0))
        am = []
        for b in range(nJ):
            x = AM[idx, b]
            f_ = np.isfinite(x)
            am.append(np.r_[_bymean(x[f_], c[f_], nv), x[f_].mean() if f_.any() else np.nan])
        am.append(np.mean(am, axis=0))
        agr = np.array(out + am).reshape(nP + 1, nJ + 1, len(HVA))
        res = [agr.ravel(), (agr[1:nP, -1] - agr[0, -1]).ravel()]
        # ---- 四层：σ̂²_η / 共享占比（逐版本 + 合并），m ≥ 2
        ii = idx[ok_m[idx]]
        ci_ = vc[ii]
        eta, shev, shtot = (np.full((nP, len(HVA)), np.nan) for _ in range(3))
        c12 = np.full((len(pairs), len(HVA)), np.nan)
        Dc = {}
        for k, v in enumerate(HVA):
            sel = ii if v == "all" else ii[ci_ == k]
            if len(sel) < 3:
                continue
            h = hn[sel]
            Dv = [(_center_v(Dd[sel, a], vc[sel], nv) if v == "all" else Dd[sel, a] - Dd[sel, a].mean(0)) for a in range(nP)]
            Dc[v] = (Dv, h, sel)
            it, jd = np.repeat(np.arange(len(sel)), nJ), np.tile(np.arange(nJ), len(sel))
            for a in range(nP):
                eta[a, k] = F.shared_item_var(Dv[a].ravel(), it, jd, np.repeat(h, nJ))["sigma2_eta"]
                if v != "all":
                    raw = np.mean([F.single_shot_item_var(Dd[sel, a, b], 0.0, h) for b in range(nJ)])   # = ev1 + σ²_ε
                    mu2 = np.mean([F.squared_mean_unbiased(Dd[sel, a, b]) for b in range(nJ)])
                    shev[a, k] = eta[a, k] / raw
                    shtot[a, k] = eta[a, k] / (raw + max(mu2, 0))
            for r, (a, b) in enumerate(pairs):
                c12[r, k] = I.cross_condition_eta(Dv[a], Dv[b], h)
        rho = np.array([[I.eta_cross_corr(c12[r, k], eta[a, k], eta[b, k]) for k in range(len(HVA))] for r, (a, b) in enumerate(pairs)])
        res += [eta.ravel(), shev.ravel(), shtot.ravel(), (eta[1:] - eta[:1]).ravel(), c12.ravel(), rho.ravel()]
        # ---- 12 成员面板（judge × 提示，合并版本）：逐对协方差按类型平均
        if "all" in Dc:
            Dv, h, _ = Dc["all"]
            M = np.concatenate(Dv, axis=1)                             # 列序 = 提示 × judge
            C = M.T @ M / len(M) - h.mean()
            pj = [(a, b) for a in range(nP) for b in range(nJ)]
            grp = {"samej": [], "samep": [], "diff": []}
            for x in range(len(pj)):
                for y in range(x + 1, len(pj)):
                    t = "samej" if pj[x][1] == pj[y][1] else ("samep" if pj[x][0] == pj[y][0] else "diff")
                    grp[t].append(C[x, y])
            res.append(np.r_[[np.mean(grp[t]) for t in ("samej", "samep", "diff")], I.cross_condition_eta(M, M, h)])
        else:
            res.append(np.full(4, np.nan))
        if Y1 is not None:
            ev, xi, sh = (np.full((nP, nv), np.nan) for _ in range(3))
            for k, v in enumerate(HV):
                sel = ii[ci_ == k]
                if len(sel) < 3:
                    continue
                h = hn[sel]
                for a in range(nP):
                    e1 = np.nanmean(F.bernoulli_var_unbiased(P1[sel, a], 2), axis=0)              # 逐 judge ev1（两遍都有的项）
                    eps = np.mean([F.single_shot_item_var(Dd[sel, a, b], e1[b], h) for b in range(nJ)])
                    ev[a, k] = e1.mean()
                    xi[a, k] = eps - eta[a, k]
                    sh[a, k] = eta[a, k] / eps
            res += [ev.ravel(), xi.ravel(), sh.ravel()]
        return np.concatenate(res)
    return m98.Spec(names, fn)
# ================================================================ 第 4 项：保真
def fidelity_human() -> tuple[dict, dict]:
    """稳定性臂全部已回收波次（`io.stability_wave_files`）→ 94 的同人配对单元（`m94.load_human` / `human_units`）。"""
    files = libio.stability_wave_files(REPO / "data/human_labels")
    seen = {}
    for f in files.values():
        for r in m94.load_human(str(f), set()):
            seen[r["task_uid"]] = r
    recs = list(seen.values())
    H = m94.human_units(recs)
    return H, {"waves": sorted(files), "files": [str(f.relative_to(REPO)) for f in files.values()],
               "n_labels": len(recs), "n_units": len(H)}


def fidelity_block(H: dict, V: dict, k2: bool, rng) -> dict:
    """逐提示：δ̂_J（4 judge，`formulas.panel_shift`）× δ̂_H（94）→ `m94.estimate` / `m94.boot`；
    另在同一组任务簇重抽上给 E δ_J − E δ_H 及其提示间差（P − P0）。只用 12 格 gold 与 Mk 都有二值判定的单元。"""
    samples = (0, 1) if k2 else (0,)
    md = 2 if k2 else 1

    def draws(p, j, i):
        return [V[p][j][s][i] for s in samples if i in V[p][j].get(s, {})]

    out = {"min_draws": md, "by": {}}
    for mk in FV:
        units = sorted(u for u, r in H.items() if mk in r)
        rows = {p: [] for p in P}
        keep = []
        for fam, st in units:
            g, m_ = f"{fam}__{st}", f"{fam}_{mk}__{st}"
            js = {p: F.panel_shift(((draws(p, j, g), draws(p, j, m_)) for j in JUDGES), min_draws=md) for p in P}
            if any(x is None or x["n_judges"] < nJ for x in js.values()):
                continue
            keep.append((fam, st))
            for p in P:
                x = js[p]
                rows[p].append(dict(H[(fam, st)], h={mk: H[(fam, st)][mk]},
                                    j={mk: {"delta": x["delta"], "noise": x["noise_var"] or 0.0, "n_judges": x["n_judges"]}}))
        o = {"n_units_human": len(units), "n_units": len(keep), "by_prompt": {}}
        for p in P:
            e = m94.estimate(rows[p], mk)
            ci, fieller = m94.boot(rows[p], mk, B, rng)
            ident = ci["denom|unpooled"][0] is not None and F.beta_identifiable(ci["denom|unpooled"][0])
            o["by_prompt"][p] = {"n_unit": e["n_unit"], "n_unit_df": e["n_unit_df"], "mean_dh": e["mean_dh"], "mean_dj": e["mean_dj"],
                                 "cov_all": e["cov_all"], "frisch_lo_all": e["frisch_lo_all"], "frisch_hi_all": e["frisch_hi_all"],
                                 "denom": e["by_mode"]["unpooled"]["denom"], "beta": e["by_mode"]["unpooled"]["beta"] if ident else None,
                                 "identifiable": ident, "fieller": fieller["unpooled"],
                                 "ci": {k: ci[k] for k in ("mean_dh", "mean_dj", "cov_all", "frisch_lo_all", "frisch_hi_all", "denom|unpooled", "cov|unpooled")}}
        # E δ_J − E δ_H 与提示间差（同一组簇重抽）
        dh = np.array([r["h"][mk]["delta"] for r in rows[P[0]]])
        dj = np.array([[r["j"][mk]["delta"] for r in rows[p]] for p in P]).T          # (n, P)
        task = [r["task"] for r in rows[P[0]]]
        nm = [f"gap|{p}" for p in P] + [f"dgap|{p}" for p in P[1:]] + [f"dj|{p}" for p in P]

        def fn(idx):
            g = dj[idx].mean(0) - dh[idx].mean()
            return np.r_[g, g[1:] - g[0], dj[idx].mean(0)]
        pt = fn(np.arange(len(dh)))
        dr = S.joint_cluster_bootstrap({"u": task}, {"x": ("u", fn)}, b=B, rng=rng)["x"]
        o["gap"] = {n_: {"est": float(pt[c]), "ci": list(S.percentile_ci(dr[:, c])), "p": S.bootstrap_p_two_sided(dr[:, c])}
                    for c, n_ in enumerate(nm)}
        out["by"][mk] = o
        print(f"    [保真 {mk}] {len(keep)}/{len(units)} 单元", flush=True)
    return out


# ================================================================ compute
def m5_table(item_ids: list, V: dict, VM: dict) -> tuple:
    """(task, 档位) × 整张 rubric 得分：gold（全部 gold 判据）与 M5（全部 M5 判据），polarity 有向、等权（`formulas.rubric_score`）。"""
    meta = libio.load_items(REPO / "data/items.jsonl")
    pol, anc = libio.load_polarity_anchor(meta, REPO / "data/rubrics.jsonl", REPO / "data/mutations.jsonl")
    grp = {}
    for i in item_ids:
        v = ids.variant_type_of(i)
        if v in ("gold", "M5") and i in meta:
            grp.setdefault((ids.task_id_of(i), ids.variant_of(i)), {"gold": [], "M5": []})[v].append(i)
    keys = sorted(k for k, g in grp.items() if g["gold"] and g["M5"])

    def sc(iids, vv):
        x = F.rubric_score(iids, vv, pol, anc)
        return np.nan if x is None else x
    shp = (len(keys), nP, nJ)
    SG, S5, SG1 = np.full(shp, np.nan), np.full(shp, np.nan), np.full(shp, np.nan)
    SM = np.full((len(keys), nJ), np.nan)
    for r, k in enumerate(keys):
        for a, p in enumerate(P):
            for b, j in enumerate(JUDGES):
                SG[r, a, b] = sc(grp[k]["gold"], V[p][j].get(0, {}))
                S5[r, a, b] = sc(grp[k]["M5"], V[p][j].get(0, {}))
                SG1[r, a, b] = sc(grp[k]["gold"], V[p][j].get(1, {}))
        for b, j in enumerate(JUDGES):
            SM[r, b] = sc(grp[k]["gold"], VM[j])
    T = pd.DataFrame({"task": [k[0] for k in keys], "tier": [k[1] for k in keys]})
    return T, SG, S5, SM, SG1
def summarize(specs: dict, tabs: dict, rng) -> dict:
    """点估计 + 联合任务簇 bootstrap → {name: {est, ci, p, n_valid}}（p = bootstrap 双侧，对 0）。"""
    point = {}
    for nm, (tb, sp) in specs.items():
        point |= dict(zip(sp.names, sp.fn(np.arange(len(tabs[tb])))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = S.joint_cluster_bootstrap({k: v["task"].tolist() for k, v in tabs.items()},
                                          {nm: (tb, sp.fn) for nm, (tb, sp) in specs.items()}, b=B, rng=rng)
    res, cols = {}, {}
    for nm, (tb, sp) in specs.items():
        for c, name in enumerate(sp.names):
            col = draws[nm][:, c]
            cols[name] = col
            res[name] = {"est": float(point[name]), "ci": list(S.percentile_ci(col)),
                         "p": S.bootstrap_p_two_sided(col), "n_valid": int(np.isfinite(col).sum())}
    return res, cols, point


def derive(res: dict, cols: dict, point: dict, name: str, f, *keys) -> None:
    """派生量在同一组重抽上运算（f 作用于点估计与每次重抽值）。"""
    c = f(*(cols[k] for k in keys))
    res[name] = {"est": float(f(*(point[k] for k in keys))), "ci": list(S.percentile_ci(c)),
                 "p": S.bootstrap_p_two_sided(c), "n_valid": int(np.isfinite(c).sum())}


def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    item_ids = [r["item_id"] for r in libio.iter_jsonl(ITEMS)]
    V, comp = {p: {} for p in P}, {p: {} for p in P}
    for p in P:
        for j in JUDGES:
            V[p][j], comp[p][j] = load_arm(p, mst.PROMPTS[p], j, item_ids)
    k2_frac = min(comp[p][j][1]["got_frac"] for p in P for j in JUDGES)
    k2 = k2_frac >= K2_READY
    VM = {j: load_main(j) for j in JUDGES}
    print(f"[装载] {len(item_ids):,} 项；第 1 遍最低完整度 {min(comp[p][j][0]['got_frac'] for p in P for j in JUDGES):.2%}；"
          f"第 2 遍最低 {k2_frac:.2%} → {'启用' if k2 else '待第 2 遍'}（{time.time() - t0:.0f}s）", flush=True)
    fails = m0_fails()
    # ---- 1/2 单元表（共同子集）
    U0 = unit_table(V, item_ids, fails)
    G, K = table_arrays(U0, V)
    ok = finite_rows(G, K)
    U, G, K = U0[ok].reset_index(drop=True), G[ok], K[ok]
    # ---- 抖动 / 漂移：全部项（共同子集）
    GI = pd.DataFrame({"item_id": item_ids, "version": [ids.variant_type_of(i) for i in item_ids],
                       "task": [ids.task_id_of(i) for i in item_ids]})
    GI = GI[~((GI["version"] == "M0") & GI["item_id"].map(ids.criterion_id_of).isin(fails))].reset_index(drop=True)
    Y0 = stack(V, GI["item_id"].tolist(), 0)
    okI = finite_rows(Y0)
    YM = np.array([[y01(VM[j], i) for j in JUDGES] for i in GI["item_id"]])
    D = GI[okI].reset_index(drop=True)
    Y0d, YMd = Y0[okI], YM[okI]
    Y1d = stack(V, D["item_id"].tolist(), 1) if k2 else None
    # ---- 3/5 人类表
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, hinfo = m98.load_human(m96)
    H = H[H["item_id"].isin(set(item_ids))].reset_index(drop=True)
    YH = stack(V, H["item_id"].tolist(), 0)
    okH = finite_rows(YH)
    HT = H[okH].reset_index(drop=True)
    YHd = YH[okH]
    YHM = np.array([[y01(VM[j], i) for j in JUDGES] for i in HT["item_id"]])
    YH1 = stack(V, HT["item_id"].tolist(), 1) if k2 else None
    # ---- M5
    MT, SG, S5, SM, SG1 = m5_table(item_ids, V, VM)
    okM = finite_rows(SG, S5, SM) & (finite_rows(SG1) if k2 else True)
    MT, SG, S5, SM, SG1 = MT[okM].reset_index(drop=True), SG[okM], S5[okM], SM[okM], (SG1[okM] if k2 else None)
    print(f"[表] 单元 {len(U):,}/{len(U0):,}；全部项 {len(D):,}/{len(GI):,}；人类项 {len(HT):,}/{len(H):,}；M5 (task, 档位) {len(MT)}", flush=True)
    specs = {"u": ("U", spec_units(U, G, K)), "dr": ("D", spec_drift(D, Y0d, YMd, Y1d)),
             "h": ("H", spec_human(HT, YHd, YHM, YH1)), "m5": ("M", spec_m5(MT, SG, S5, SM, SG1))}
    tabs = {"U": U, "D": D, "H": HT, "M": MT}
    if k2:
        specs["jit"] = ("D", spec_jitter(D, Y0d, Y1d))
    st, cols, point = summarize(specs, tabs, rng)
    print(f"[bootstrap] {len(st)} 个量（{time.time() - t0:.0f}s）", flush=True)
    # ---- 2 主检验 Holm（事先声明的 8 个：P1/P2 × M1–M4，4 judge 平均）
    prim = {f"{p}|{k}": st[f"dP|{p}|panel|{k}"]["p"] for p in P[1:] for k in MK}
    holm = RK.holm(prim)
    # ---- Δflip（第 2 遍齐后）：flip − 该提示 gold 重跑抖动，逐 judge
    if k2:
        for p in P:
            for j in JUDGES + ["panel"]:
                for v in UV:
                    derive(st, cols, point, f"dflip|{p}|{j}|{v}", F.delta_flip, f"flip|{p}|{j}|{v}", f"jitg|{p}|{j}")
    # ---- M5 的 k = 1 噪声参照：P0 本臂 vs 主网格的 gold 整张 rubric |ΔS|（重跑 + 跨运行漂移，偏保守地大于纯重跑）
    for p in P:
        derive(st, cols, point, f"m5ex_x|{p}", lambda a, b: a - b, f"m5abs|{p}|panel", "m5xrun|panel")
    # ---- 12 成员面板：同 judge 跨提示 / 同提示跨 judge / 都不同 的协方差之差（同一组重抽）
    derive(st, cols, point, "pc12|samej-samep", lambda a, b: a - b, "pc12|samej", "pc12|samep")
    derive(st, cols, point, "pc12|samep-diff", lambda a, b: a - b, "pc12|samep", "pc12|diff")
    # ---- 第 2 遍齐后：换提示改判率超出 P0 同期重跑不一致多少（同一组重抽，4 judge 平均）
    if k2:
        for p in P[1:]:
            derive(st, cols, point, f"chg_ex|{p}", lambda a, b: a - b, f"chg|{p}|panel", "rerun|cot|panel")
    # ---- 4 保真
    Hf, finfo = fidelity_human()
    fid = fidelity_block(Hf, V, k2, rng)
    f102 = json.loads(F102.read_text("utf-8")) if F102.exists() else None
    ref102 = None
    if f102:
        mi = f102["n"]["models"]
        ref102 = {"jit_gold": {j: f102["stats"][f"jit|{mi.index(j)}"] for j in JUDGES},
                  "rp_within_gold": f102["stats"]["rp_within|gold"],
                  "xrun_gold": f102["n"]["xrun_gold"],
                  "dflip_main": {v: f102["stats"][f"pr_dflip|{v}"] for v in UV},
                  "j1flip_vs0_main": {v: f102["stats"][f"pr_j1flip_vs0|{v}"] for v in MK}}
    n = {"items": len(item_ids), "units": len(U), "units_all": len(U0),
         "units_by_version": {v: int((U["version"] == v).sum()) for v in UV},
         "units_all_by_version": {v: int((U0["version"] == v).sum()) for v in UV},
         "D": len(D), "D_all": len(GI), "D_by_version": {v: int((D["version"] == v).sum()) for v in ["gold"] + UV + ["M5"]},
         "H": len(HT), "H_all": len(H), "H_by_version": {v: int((HT["version"] == v).sum()) for v in HV},
         "H_m2": int((HT["m"] >= 2).sum()), "M5": len(MT), "n_task": {k: int(v["task"].nunique()) for k, v in tabs.items()},
         "human": hinfo, "fid_human": finfo}
    out = {"meta": {"script": "experiments/analysis/121_prompt_robustness.py --stage compute", "author": AUTHOR,
                    "时间": time.strftime("%Y-%m-%d %H:%M"), "B": B, "seed": SEED, "cluster": "task",
                    "prompts": {p: mst.PROMPTS[p] for p in P}, "judges": JUDGES, "k2_ready": k2, "k2_min_frac": k2_frac,
                    "k2_threshold": K2_READY, "tau_high": TAU_HIGH, "primary": list(prim), "runtime_sec": round(time.time() - t0, 1)},
           "completeness": {p: {j: comp[p][j] for j in JUDGES} for p in P}, "n": n, "stats": st, "holm": holm,
           "fidelity": fid, "ref102": ref102}
    libio.atomic_write_json(out_json, out, indent=None, default=float)
    print(f"[产出] {out_json}（{out['meta']['runtime_sec']}s）")
# ================================================================ report
CP = {"cot": "#4c78a8", "direct": "#f28e2b", "intent": "#59a14f", "main": "#9d9d9d"}
VLAB = m98.VLAB


def g(St: dict, k: str) -> dict:
    return St.get(k) or {"est": float("nan"), "ci": [float("nan")] * 2, "p": float("nan")}


def excl0(r) -> bool:
    return r["ci"][0] is not None and np.isfinite(r["ci"][0]) and (r["ci"][0] > 0 or r["ci"][1] < 0)


def pos_sig(r) -> bool:
    return r["est"] > 0 and r["ci"][0] is not None and r["ci"][0] > 0


def fmt_p(p: float) -> str:
    return "—" if p is None or not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "&lt; 0.001")


def hypotheses(R: dict) -> dict:
    """§4 的 H1–H3：逐条件列出读数，并给"成立 / 不成立 / 证据不足"（规则写在每条的 rule 里；是否算"通过"由用户定）。"""
    St, holm = R["stats"], R["holm"]
    out = {}
    # ---- H1
    conds = []
    for p in P[1:]:
        for k in ("M1", "M2"):
            r = g(St, f"inc|{p}|panel|{k}")
            conds.append({"what": f"{PN[p]} 下 {k} 相对 M0 的增量 > 0 且 CI 不含 0", "val": r, "ok": pos_sig(r)})
        if f"m5ex|{p}" in St:          # 第 2 遍齐后：相对本提示 gold 重跑（PENDING_K2 第 2 条的替换口径）
            r = g(St, f"m5ex|{p}")
            conds.append({"what": f"{PN[p]} 下 M5 的整张 rubric 移动超出本提示 gold 重跑 > 0 且 CI 不含 0（M5 无 M0 对照）", "val": r, "ok": pos_sig(r)})
        else:
            r = g(St, f"m5ex_x|{p}")
            conds.append({"what": f"{PN[p]} 下 M5 的整张 rubric 移动超出 P0 跨运行参照 > 0 且 CI 不含 0（M5 无 M0 对照）", "val": r, "ok": pos_sig(r)})
    for a, b in combinations(P, 2):
        r = g(St, f"tau|{a}|{b}")
        conds.append({"what": f"版本排序 τ({PN[a]}, {PN[b]}) ≥ {TAU_HIGH}（点估计）", "val": r, "ok": r["est"] >= TAU_HIGH, "tau": True})
    neg = [c for c in conds if not c.get("tau") and c["val"]["est"] < 0 and excl0(c["val"])]
    out["H1"] = {"conds": conds, "verdict": "成立" if all(c["ok"] for c in conds) else ("不成立" if neg or any(not c["ok"] for c in conds if c.get("tau")) else "证据不足"),
                 "rule": "全部条件满足 → 成立；有增量显著为负或 τ 点估计 < 0.6 → 不成立；其余（有增量 CI 含 0）→ 证据不足"}
    # ---- H2
    conds = []
    for k in ("M3", "M4"):
        r = g(St, f"dP|intent|panel|{k}")
        pa = holm.get(f"intent|{k}", float("nan"))
        conds.append({"what": f"P2 − P0 的 {k} 增量差 < 0（Holm p < 0.05）", "val": r, "padj": pa, "ok": r["est"] < 0 and pa < .05,
                      "against": r["est"] > 0 and pa < .05})
    fm = R["fidelity"]["by"].get("M1", {}).get("gap", {})
    side = {"dP_M1": g(St, "dP|intent|panel|M1"), "dgap_M1": fm.get("dgap|intent")}
    v = "成立" if all(c["ok"] for c in conds) else ("不成立" if any(c["against"] for c in conds) else "证据不足")
    out["H2"] = {"conds": conds, "side": side, "verdict": v,
                 "rule": "M3、M4 两个增量差都显著为负（Holm）→ 成立；任一显著为正 → 不成立；其余 → 证据不足。"
                         "\"代价可能是 M1 保真变差\"是可能性陈述，只报读数（M1 的 E δ_J − E δ_H 在 P2 与 P0 间的差），不计入判定"}
    # ---- H3
    conds = []
    for p in P:
        for v_ in ("gold", "all"):
            r = g(St, f"eta|{p}|{v_}")
            conds.append({"what": f"{PN[p]} 的 σ̂²_η（{'gold' if v_ == 'gold' else '全部版本'}）> 0 且 CI 不含 0", "val": r, "ok": pos_sig(r), "k": 100})
    for a, b in combinations(P, 2):
        r = g(St, f"rho|{a}|{b}|all")
        conds.append({"what": f"项层面共享偏相关 ρ_η({PN[a]}, {PN[b]}) > 0 且 CI 不含 0（全部版本）", "val": r, "ok": pos_sig(r), "k": 1})
    bad = [c for c in conds if c["val"]["ci"][1] is not None and c["val"]["ci"][1] <= 0]
    out["H3"] = {"conds": conds, "verdict": "成立" if all(c["ok"] for c in conds) else ("不成立" if bad else "证据不足"),
                 "rule": "全部条件满足 → 成立；任一 CI 上限 ≤ 0 → 不成立；其余 → 证据不足"}
    return out
def figures(R: dict) -> dict:
    plt = m98._plt()
    St = R["stats"]
    out = {}
    off = {p: (k - 1) * .22 for k, p in enumerate(P)}
    # 1 写法敏感度：flip（左）与相对 M0 增量（右），三提示
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    yy = np.arange(len(UV))[::-1]
    for p in P:
        m98.errbar(ax[0], yy + off[p], [g(St, f"flip|{p}|panel|{v}") for v in UV], 100, CP[p], "o", PL[p], 5)
    ax[0].set_yticks(yy, [VLAB[v] for v in UV])
    ax[0].set_xlabel("单个 judge 改判率 flip（4 judge 平均，%；95% 任务簇 CI）")
    ax[0].legend(frameon=False, fontsize=8)
    yk = np.arange(len(MK))[::-1]
    PNL, PST = m98.panels()       # 与论文图 8(a)(b) 同一函数（panels.prompt_increment / prompt_eta），本报告配色与提示全名
    ps = PST.report_ps(pc=CP, pm={p: "o" for p in P}, names=PL)
    PNL.prompt_increment(ax[1], St, ps, MK, off=off)
    ax[1].set_xlabel("相对 M0 的增量 flip(Mk) − flip(M0)（pp）")
    fig.tight_layout()
    out["flip"] = m98.fig_png(plt, fig)
    # 2 主检验：dP = inc_P − inc_P0（P1、P2），逐 judge 圆点 + 4 judge 平均方块
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.6), sharex=True)
    cj = {"gpt-6-astra": "#4c78a8", "claude-opus-5": "#e45756", "DeepSeek-V4-Flash": "#54a24b", "GLM-5.2": "#b279a2", "panel": "#222"}
    for a_, p in zip(ax, P[1:]):
        for k, j in enumerate(JUDGES + ["panel"]):
            m98.errbar(a_, yk + (k - 2) * .14, [g(St, f"dP|{p}|{j}|{v}") for v in MK], 100, cj[j],
                       "s" if j == "panel" else "o", "4 judge 平均" if j == "panel" else JS[j], 6 if j == "panel" else 3.5)
        a_.axvline(0, color="#9d9d9d", lw=.8)
        a_.set_yticks(yk, [VLAB[k] for k in MK])
        a_.set_title(f"{PL[p]} − P0", loc="left")
        a_.set_xlabel("增量之差 inc_P(Mk) − inc_P0(Mk)（pp）")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["dP"] = m98.fig_png(plt, fig)
    # 3 与人一致率（逐版本），含主网格
    fig, ax = plt.subplots(figsize=(10, 3.8))
    yv = np.arange(len(HVA))[::-1]
    for k, p in enumerate(P + ["main"]):
        m98.errbar(ax, yv + (k - 1.5) * .17, [g(St, f"agr|{p}|panel|{v}") for v in HVA], 100, CP[p], "o",
                   PL.get(p, "主网格原判定（P0，8 月）"), 5)
    ax.set_yticks(yv, [VLAB.get(v, "全部版本") for v in HVA])
    ax.set_xlabel("与 5 人多数票一致率（4 judge 平均，%）")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    out["agree"] = m98.fig_png(plt, fig)
    # 4 保真：E δ_J − E δ_H 与 Frisch 区间
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.2))
    fb = R["fidelity"]["by"]
    yf = np.arange(len(FV))[::-1]
    for p in P:
        m98.errbar(ax[0], yf + off[p], [fb[mk]["gap"][f"gap|{p}"] for mk in FV], 100, CP[p], "o", PL[p], 5)
        for y_, mk in zip(yf, FV):
            b = fb[mk]["by_prompt"][p]
            if b["frisch_lo_all"] is not None:
                ax[1].plot([b["frisch_lo_all"], b["frisch_hi_all"]], [y_ + off[p]] * 2, color=CP[p], lw=3, solid_capstyle="butt")
                lo, hi = b["ci"]["frisch_lo_all"][0], b["ci"]["frisch_hi_all"][1]
                if lo is not None and hi is not None:
                    ax[1].plot([lo, hi], [y_ + off[p]] * 2, color=CP[p], lw=.8)
    for a_ in ax:
        a_.set_yticks(yf, [VLAB[v] for v in FV])
    ax[0].axvline(0, color="#9d9d9d", lw=.8)
    ax[0].set_xlabel("E δ_J − E δ_H（pp；> 0 = judge 比人少往下挪）")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].axvline(1, color="#9d9d9d", lw=.8, ls="--")
    ax[1].set_xlabel("β 的 Frisch 区间（粗 = 点估计端点，细 = bootstrap 外端点；全部单元）")
    fig.tight_layout()
    out["fid"] = m98.fig_png(plt, fig)
    # 5 四层：σ̂²_η 逐版本（左）与跨提示 ρ_η（右）
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    PNL.prompt_eta(ax[0], St, ps, HVA, horiz=True, off=off, sep=False)
    ax[0].set_xlabel("σ̂²_η（×0.01；4 judge 面板）")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3)
    pr = list(combinations(P, 2))
    cc = ["#6f4e7c", "#c97b84", "#7aa974"]
    for k, (a, b) in enumerate(pr):
        m98.errbar(ax[1], yv + (k - 1) * .22, [g(St, f"rho|{a}|{b}|{v}") for v in HVA], 1, cc[k], "o", f"{PN[a]} vs {PN[b]}", 5)
    ax[1].axvline(1, color="#9d9d9d", lw=.8, ls="--")
    ax[1].axvline(0, color="#9d9d9d", lw=.8)
    ax[1].set_yticks(yv, [VLAB.get(v, "全部版本") for v in HVA])
    ax[1].set_xlabel("项层面共享偏的跨提示相关 ρ_η（去衰减；1 = 同一个共享偏）")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["eta"] = m98.fig_png(plt, fig)
    # 6 漂移：逐 judge 的一致率 + 换提示改判率
    fig, ax = plt.subplots(figsize=(10, 3.2))
    yj = np.arange(nJ + 1)[::-1]
    jn = JUDGES + ["panel"]
    lab = [JS.get(j, "4 judge 平均") for j in jn]
    m98.errbar(ax, yj + .2, [{**g(St, f"drift_agree|all|{j}"), "est": 1 - g(St, f"drift_agree|all|{j}")["est"],
                               "ci": [1 - g(St, f"drift_agree|all|{j}")["ci"][1], 1 - g(St, f"drift_agree|all|{j}")["ci"][0]]} for j in jn],
               100, "#333", "D", "P0 本臂 vs 主网格原判定（同提示、跨运行）", 5)
    for k, p in enumerate(P[1:]):
        m98.errbar(ax, yj - .05 - k * .2, [g(St, f"chg|{p}|{j}") for j in jn], 100, CP[p], "o", f"{PL[p]} vs P0（同期）", 5)
    if R.get("ref102"):
        jm = np.mean([R["ref102"]["jit_gold"][j]["est"] for j in JUDGES]) * 100
        ax.axvline(jm, color="#4c78a8", ls="--", lw=1)
        ax.text(jm + .05, nJ + .45, f"F2.2 gold 重跑抖动（4 judge 平均）{jm:.1f}%", color="#4c78a8", fontsize=8)
    if f"rerun|cot|panel" in St:
        m98.errbar(ax, yj - .45, [g(St, f"rerun|cot|{j}") for j in jn], 100, "#9d9d9d", "s", "P0 本臂两遍（同期重跑）", 4)
    ax.set_yticks(yj, lab)
    ax.set_ylim(-.6, nJ + .8)
    ax.set_xlabel("同一项判定不一致的比例（%，全部版本共同子集）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3)
    fig.tight_layout()
    out["drift"] = m98.fig_png(plt, fig)
    return out
PENDING_K2 = ["各提示自己的重跑抖动（gold 项与全部项）与 Δflip = flip − 抖动（第 1 节）", "M5 相对各提示 gold 重跑的超额（第 2 节，现用 P0 跨运行参照代替）",
              "保真的 judge 噪声（第 4 节，现记 0 ⇒ V_J* 偏大、Frisch 上端点偏宽）", "四层模型 ev1 拆分：σ²_ξ、η / ε（第 5 节）",
              "P0 臂内重跑抖动，用于把第 6 节的跨运行不一致拆成\"重跑 + 漂移\""]


def hyp_html(Hy: dict) -> str:
    import html
    rows = []
    for h, x in Hy.items():
        for c in x["conds"]:
            k = c.get("k", 100)
            val = f"{c['val']['est']:.2f}" if c.get("tau") else m98.ct(c["val"], k=k, d=3 if k == 1 else 2)
            if "padj" in c:
                val += f"（Holm p {fmt_p(c['padj'])}）"
            rows.append([h, html.escape(c["what"]), val, "✓" if c["ok"] else "✗"])
    return m98.table(["预期", "条件", "读数（95% 任务簇 CI）", "满足"], rows)


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    R = json.loads(in_json.read_text("utf-8"))
    St, n, meta, holm = R["stats"], R["n"], R["meta"], R["holm"]
    Fg = figures(R)
    Hy = hypotheses(R)
    ct, table, figure, ul = m98.ct, m98.table, m98.figure, m98.ul
    now = time.strftime("%Y-%m-%d %H:%M")
    k2 = meta["k2_ready"]
    c0 = min(R["completeness"][p][j]["0"]["got_frac"] for p in P for j in JUDGES)
    rng_s = (f"9,246 项 × 3 提示 × 4 judge；第 1 遍唯一键完整度最低 {c0:.2%}，第 2 遍最低 {meta['k2_min_frac']:.1%}"
             f"（{'已启用' if k2 else '待第 2 遍'}）；共同子集 单元 {n['units']:,}、全部项 {n['D']:,}、人类项 {n['H']:,}、M5 (task, 档位) {n['M5']}")
    key = {f"inc {PN[p]} {k}": round(g(St, f"inc|{p}|panel|{k}")["est"], 4) for p in P for k in MK}
    key |= {f"eta {PN[p]} all": round(g(St, f"eta|{p}|all")["est"], 5) for p in P}
    key |= {"P0 跨运行一致率": round(g(St, "drift_agree|all|panel")["est"], 4)}
    if k2:
        key |= {f"gold 重跑抖动 {PN[p]}": round(g(St, f"jitg|{p}|panel")["est"], 4) for p in P}
        key |= {f"ev1 {PN[p]} gold": round(g(St, f"ev1|{p}|gold")["est"], 5) for p in P}
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng_s, "key": key})
    K2_NOTE = ("【develop agent（绘图统一与 F3.5 第 2 遍）】第 2 遍到齐（12 格 k = 2 唯一键完整度 100%，2026-10-16 19:29 ALL DONE）：启用各提示 gold / 全部项重跑抖动与 Δflip、"
               "M5 相对本提示重跑的超额（H1 的 M5 条件改用它，替代 P0 跨运行参照）、保真 judge 噪声（min_draws = 2）、四层 ev1 拆分、P0 臂内重跑；"
               "共同子集随之变化（M5 与保真要求两遍都有判定）")
    if k2 and len(vlog) > 1 and "第 2 遍到齐" not in "".join(v["变化"] for v in vlog):
        vlog[-1]["变化"] = K2_NOTE + "；" + vlog[-1]["变化"]
    prev_vlog = m98.read_version_log(out_html)          # 2026-10-21 稳定性臂第 4 波（develop agent（稳定性臂第 4 波））
    vlog = m98.wave4_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_s, "key": key},
                          extra="受影响的只有第 4 节保真（人类侧同人配对单元来自全部已回收波次）；judge 侧数字不变")
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    S_ = [f"""<h1>F3.5 判定提示稳健性：写法敏感与共享偏是不是提示的产物</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>　设计：<code>openspec/changes/prompt-robustness/design.md</code>
生成脚本 <code>experiments/analysis/121_prompt_robustness.py</code>（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读，compute 时间 {meta['时间']}）　活文档。</p>"""]
    S_.append(f'<div class="pending"><b>数据状态</b>：第 1 遍（sample 0）唯一键完整度最低 {c0:.2%}，本报告主结果全部来自第 1 遍；'
              + ("第 2 遍已齐（≥ 99.5%），抖动与 ev1 相关量已启用。" if k2 else
                 f"第 2 遍完整度最低 {meta['k2_min_frac']:.1%}，<b>待第 2 遍</b>到齐（12 格都 ≥ 99.5%）后同一脚本重算自动补上："
                 + "；".join(PENDING_K2) + "。") + "</div>")
    S_.append(f"<h3>版本记录</h3>{table(['版本', '更新时间', '数据范围', '变化'], vrows)}"
              f'<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>')
    # ---- 结论摘要：H1–H3
    S_.append('<div class="summary"><b>结论摘要：设计 §4 的三条预期（先写下的理论预期；是否算"通过"由用户看结果后定，本报告只给成立 / 不成立 / 证据不足）</b><ol>'
              + "".join(f"<li><b>{h}：{x['verdict']}</b>。判定规则：{_h.escape(x['rule'])}。</li>" for h, x in Hy.items()) + "</ol>"
              + hyp_html(Hy) + "</div>")
    # ---- 0 数据
    crow = []
    for p in P:
        for j in JUDGES:
            c = R["completeness"][p][j]["0"]
            c1 = R["completeness"][p][j]["1"]
            crow.append([PN[p], JS[j], f"{c['got']:,}/{c['expected']:,}", f"{c['got_frac']:.2%}", f"{c['binary']:,}",
                         _h.escape(json.dumps(c["status"], ensure_ascii=False)),
                         f"{c['reasoning_text_rate']:.1%}" if c["reasoning_text_rate"] is not None else "—", f"{c1['got_frac']:.1%}"])
    nb = n["units_by_version"]
    S_.append("<h2>0 数据与共同子集</h2>" + table(
        ["提示", "judge", "第 1 遍 唯一键", "完整度", "二值判定", "状态分布", "JSON 前带推理文字", "第 2 遍完整度"], crow)
        + ul([f"提示版本：" + "；".join(f"{PN[p]} <code>{v}</code>" for p, v in meta["prompts"].items())
              + "。三个提示的口径 1（只看回答写出的内容）、口径 4（CANNOT_ASSESS 条件）与输出 JSON 格式逐字相同；P1、P2 各只改一处（tasks.md 任务 1）。",
              f"<b>共同子集</b>：12 个（提示 × judge）格全部有二值判定才进分析（CANNOT_ASSESS、invalid、refused、缺失一律剔除；DS-V4-Flash 的 refused 为服务方固定拒答，按永久缺失）。"
              f"改写配对单元 {n['units']:,} / {n['units_all']:,}（" + "、".join(f"{v} {nb[v]}" for v in UV) + f"）；全部项 {n['D']:,} / {n['D_all']:,}；"
              f"有人类多数票的项 {n['H']:,} / {n['H_all']:,}（876 + {'、'.join(n['human']['groups'])}）；M5 (task, 档位) {n['M5']}。M0 剔除认证失败的 2 条判据。",
              f"\"JSON 前带推理文字\" = raw 去掉最后一个 JSON 后仍 &gt; 40 字符（<code>prompt_abl_status.preamble_len</code>）：P1 应接近 0（去推理链确实生效），"
              "DS-V4-Flash 的推理在 reasoning 通道、正文本就短。",
              f"CI：95% 百分位任务簇 bootstrap（B = {meta['B']}，seed {meta['seed']}），第 1/2/3/5/6 节联合重抽、派生量在同一组重抽上运算；第 4 节单独重抽（同簇）。"
              "p 一律为 bootstrap 双侧（<code>stats.bootstrap_p_two_sided</code>）。"]))
    # ---- 1 写法敏感度
    fr = []
    for p in P:
        for v in UV:
            r = [PL[p] if v == "M0" else "", VLAB[v], ct(g(St, f"flip|{p}|panel|{v}"), d=2, sign=False), ct(g(St, f"dp|{p}|{v}"), d=2)]
            r.append("—（零点）" if v == "M0" else f"<b>{ct(g(St, f'inc|{p}|panel|{v}'), d=2)}</b>")
            r += [f"{g(St, f'inc|{p}|{j}|{v}')['est'] * 100:+.1f}" if v != "M0" else "—" for j in JUDGES]
            if k2:
                r.append(ct(g(St, f"dflip|{p}|panel|{v}"), d=2))
            fr.append(r)
    ref = R.get("ref102") or {}
    jt_html = ""
    if k2:
        jr_ = [[PL[p]] + [ct(g(St, f"jitg|{p}|{j}"), d=2, sign=False) for j in JUDGES + ["panel"]]
               + [ct(g(St, f"jita|{p}|panel"), d=2, sign=False)] for p in P]
        if ref:
            jr_.append(["F2.2 主网格 gold 重跑抖动（参照）"] + [f"{ref['jit_gold'][j]['est'] * 100:.2f}" for j in JUDGES]
                       + [f"{np.mean([ref['jit_gold'][j]['est'] for j in JUDGES]) * 100:.2f}", "—"])
        dr_ = [[PL[p]] + [ct(g(St, f"dflip|{p}|panel|{v}"), d=2) for v in UV] for p in P]
        if ref:
            dr_.append(["F2.2 主网格（9 judge，参照）"] + [ct(ref["dflip_main"][v], d=2) for v in UV])
        jt_html = ("<h3>第 2 遍：各提示自己的重跑抖动与 Δflip</h3>"
                   + table(["提示"] + [f"{JS[j]} gold" for j in JUDGES] + ["4 judge 平均 gold", "4 judge 平均 全部项"], jr_)
                   + table(["提示"] + [f"Δflip {VLAB[v]}（pp）" for v in UV], dr_)
                   + ul(["重跑抖动 = 同一提示、同一 judge、同一项第 1 遍与第 2 遍（温度 0）判定不一致的比例（两遍都有二值判定的项）；"
                         "Δflip = flip − 该提示 gold 重跑抖动（<code>formulas.delta_flip</code>，同一组重抽上相减）。",
                         "增量 inc = Δflip(Mk) − Δflip(M0) 与第 1 遍的估计相同（两边减去同一个抖动），见上表与第 2 节。"]))
    S_.append("<h2>1 写法敏感度：各提示下的改判率与相对 M0 的增量</h2>"
              + figure(Fg["flip"], "左：单个 judge 改判率（gold 与 Mk 同一单元的判定不同，4 judge 平均）；右：相对同义改写 M0 的增量。三种颜色 = 三个提示。")
              + table(["提示", "版本", "flip（%）", "Δp 判满足比例移动（pp）", "增量 flip(Mk) − flip(M0)（pp）"] + [f"{JS[j]} 增量" for j in JUDGES]
                      + (["Δflip = flip − 抖动（pp）"] if k2 else []), fr)
              + jt_html
              + ul(["增量的零点是同义改写 M0（F3.2 评审 B3 的口径）：Δflip = flip − 该提示 gold 重跑抖动，Mk 与 M0 减去的是同一个抖动，"
                    "故增量 = Δflip(Mk) − Δflip(M0) = flip(Mk) − flip(M0)，<b>不需要第 2 遍</b>。"
                    + ("" if k2 else "各提示自己的 Δflip 本身（相对抖动）待第 2 遍。"),
                    (f"对照主网格（F2.2，9 judge、P0、8 月运行）：增量 " + "、".join(f"{k} {ct(ref['j1flip_vs0_main'][k], d=1)}" for k in MK) + " pp。")
                    if ref else ""]))
    # ---- 2 稳健性主检验
    mr = []
    for p in P[1:]:
        for k in MK:
            a, b = g(St, f"inc|{p}|panel|{k}"), g(St, f"inc|cot|panel|{k}")
            d = g(St, f"dP|{p}|panel|{k}")
            keep = np.sign(a["est"]) == np.sign(b["est"]) and excl0(a) == excl0(b)
            mr.append([f"{PN[p]} − P0", VLAB[k], ct(b, d=2), ct(a, d=2), f"<b>{ct(d, d=2)}</b>", fmt_p(d["p"]),
                       fmt_p(holm.get(f"{p}|{k}")), "保持" if keep else "<b>变了</b>",
                       "　".join(f"{JS[j]} {g(St, f'dP|{p}|{j}|{k}')['est'] * 100:+.1f}" for j in JUDGES)])
    tr = [[f"{PN[a]} vs {PN[b]}", f"{g(St, f'tau|{a}|{b}')['est']:.2f} [{g(St, f'tau|{a}|{b}')['ci'][0]:.2f}, {g(St, f'tau|{a}|{b}')['ci'][1]:.2f}]",
           f"{g(St, f'tauinc|{a}|{b}')['est']:.2f} [{g(St, f'tauinc|{a}|{b}')['ci'][0]:.2f}, {g(St, f'tauinc|{a}|{b}')['ci'][1]:.2f}]",
           " &gt; ".join(VLAB[UV[i]].split()[0] for i in np.argsort([-g(St, f"flip|{a}|panel|{v}")["est"] for v in UV])),
           " &gt; ".join(VLAB[UV[i]].split()[0] for i in np.argsort([-g(St, f"flip|{b}|panel|{v}")["est"] for v in UV]))]
          for a, b in combinations(P, 2)]
    m5r = [[PL[p], ct(g(St, f"m5abs|{p}|panel"), d=2, sign=False), ct(g(St, f"m5sgn|{p}"), d=2),
            ct(g(St, f"m5ex_x|{p}"), d=2), ct(g(St, f"m5dP|{p}"), d=2) if p != "cot" else "—"]
           + ([ct(g(St, f"m5ex|{p}"), d=2)] if k2 else []) for p in P]
    S_.append("<h2>2 稳健性主检验：增量在换提示后变了多少</h2>"
              + f"<p class=\"meta\">dP(Mk) = inc_P(Mk) − inc_P0(Mk)，同一组任务簇重抽内相减。<b>事先声明的主检验为这 8 个</b>（P1、P2 × M1–M4，4 judge 平均），"
              "Holm 校正在这 8 个之内（<code>ranking.holm</code>）。\"符号与显著性\"列：inc 的符号与\"CI 是否含 0\"在 P 与 P0 下是否相同。"
              f"版本排序 = M0–M4 五个版本按 flip 排序，Kendall τ-b（<code>stats.kendall_tau</code>，10 对版本；τ = 0.6 ⇔ 换序 2 对）；本报告按 τ ≥ {TAU_HIGH} 读\"高\"。</p>"
              + figure(Fg["dP"], "方块 = 4 judge 平均，圆点 = 单个 judge；0 = 换提示后增量不变。")
              + table(["对比", "版本", "inc P0（pp）", "inc P（pp）", "dP（pp）", "双侧 p", "Holm p", "符号与显著性", "逐 judge dP（pp）"], mr)
              + table(["提示对", "τ（flip，5 版本）", "τ（增量，4 版本）", "排序（前者）", "排序（后者）"], tr)
              + "<h3>M5 粗粒化（整张 rubric 得分移动）</h3><p class=\"meta\">M5 没有与 gold 一一对应的单元（同 F2.2），也没有 M0 对照：在 (task, 回答档位) 上比整张 rubric 得分"
              "（<code>formulas.rubric_score</code>，polarity 有向、等权、缺一条即整格剔除）。k = 1 时噪声参照取 <b>P0 本臂 gold vs 主网格 gold 的 |ΔS|</b>"
              "（同提示、跨运行，含重跑与 8 月以来的漂移，偏保守地大于纯重跑）；第 2 遍到齐后改为各提示自己的 gold 重跑 |ΔS|。</p>"
              + table(["提示", "|S(M5) − S(gold)|（pp）", "S(M5) − S(gold)（pp）", "超出 P0 跨运行参照（pp）", "|ΔS| 提示间差（P − P0）"]
                      + (["超出本提示重跑（pp）"] if k2 else []), m5r)
              + ul([f"P0 跨运行参照 |ΔS|（4 judge 平均）{ct(g(St, 'm5xrun|panel'), d=2, sign=False)} pp。"]
                   + ([f"第 2 遍：各提示 gold 整张 rubric 重跑 |ΔS|（4 judge 平均）" + "；".join(f"{PN[p]} {ct(g(St, f'm5rr|{p}|panel'), d=2, sign=False)}" for p in P)
                       + " pp；\"超出本提示重跑\"列 = |S(M5) − S(gold)| − 该值，H1 的 M5 条件用这一列。"] if k2 else [])))
    # ---- 3 与人一致率
    ar = []
    for p in P + ["main"]:
        ar.append([PL.get(p, "主网格原判定（P0，8 月运行）")] + [ct(g(St, f"agr|{p}|panel|{v}"), d=1, sign=False) for v in HVA]
                  + [ct(g(St, f"dagr|{p}|{v}"), d=2) if p in P[1:] else "—" for v in ("gold", "all")])
    jr = [[PN.get(p, "主网格")] + [f"{g(St, f'agr|{p}|{j}|gold')['est']:.1%}" for j in JUDGES] for p in P + ["main"]]
    S_.append("<h2>3 与人类多数票的一致率</h2>" + figure(Fg["agree"], "与 876 + G1–G8 的 5 人多数票一致率（无严格多数项已剔除，<code>formulas.majority_agreement</code>）。灰 = 主网格原判定。")
              + table(["提示"] + [VLAB.get(v, "全部") for v in HVA] + ["P − P0 gold（pp）", "P − P0 全部（pp）"], ar)
              + "<h3>逐 judge（gold）</h3>" + table(["提示"] + [JS[j] for j in JUDGES], jr)
              + ul(["P2 改了口径 2（\"按字面\" → \"按意图\"），偏离了人类标注指南的字面口径；本节看它是否因此更不像人。"
                    + f"读数：P2 − P0 在 gold 上 {ct(g(St, 'dagr|intent|gold'), d=2)} pp、全部版本 {ct(g(St, 'dagr|intent|all'), d=2)} pp——"
                    + ("<b>P2 没有更不像人</b>" + ("，反而略高" if pos_sig(g(St, 'dagr|intent|all')) else "")
                       if g(St, "dagr|intent|all")["ci"][0] > -0.005 else "P2 与人的一致率有所下降") + "；"
                    + f"P1 − P0 全部版本 {ct(g(St, 'dagr|direct|all'), d=2)} pp。",
                    "人类标注员对 judge 全盲（从未看到任何大模型输出），一致率的变化只反映 judge 一侧。"]))
    # ---- 4 保真
    fb, finfo = R["fidelity"]["by"], n["fid_human"]
    fr = []
    for mk in FV:
        G_ = fb[mk]["gap"]
        for p in P:
            b = fb[mk]["by_prompt"][p]
            ci = b["ci"]
            fs = b["fieller"]
            fstr = {"bounded": lambda: f"[{fs['lo']:+.2f}, {fs['hi']:+.2f}]", "union": lambda: f"(−∞, {fs['lo']:+.2f}] ∪ [{fs['hi']:+.2f}, ∞)",
                    "whole": lambda: "整条实轴"}[fs["type"]]()
            fr.append([VLAB[mk] if p == "cot" else "", PL[p], f"{b['n_unit']}（≥2 人 {b['n_unit_df']}）", f"{b['mean_dh'] * 100:+.2f}",
                       ct(G_[f"dj|{p}"], d=2), f"<b>{ct(G_[f'gap|{p}'], d=2)}</b>", ct(G_[f"dgap|{p}"], d=2) if p != "cot" else "—",
                       f"{b['cov_all'] * 1e3:+.2f} [{ci['cov_all'][0] * 1e3:+.2f}, {ci['cov_all'][1] * 1e3:+.2f}]",
                       f"[{b['frisch_lo_all']:.2f}, {b['frisch_hi_all']:.2f}]（外端点 [{ci['frisch_lo_all'][0]:.2f}, {ci['frisch_hi_all'][1]:.2f}]）"
                       if b["frisch_lo_all"] is not None else "—",
                       "可识别" if b["identifiable"] else "不可识别", f"{b['beta']:+.2f}" if b["beta"] is not None else "不报", fstr])
    S_.append("<h2>4 保真：judge 移动 vs 人类移动（稳定性臂）</h2>"
              + f"<p class=\"meta\">人类侧同 94：稳定性臂全部已回收波次（{'、'.join(f'第 {w} 波' for w in finfo['waves'])}，有效标注 {finfo['n_labels']:,}，{finfo['n_units']} 单元），"
              "同人配对 δ̂_H(u) = mean_i[y_i(Mk) − ȳ_i(gold)]（<code>formulas.paired_shift</code>），噪声 unpooled 主口径。judge 侧 δ̂_J(u) = 4 judge 平均移动"
              f"（<code>formulas.panel_shift</code>，{'第 1+2 遍' if k2 else '第 1 遍单次判定，min_draws = 1'}）。人类一侧三个提示完全相同，差别只在 judge。"
              "E δ_J − E δ_H > 0 = judge 比人少往下挪（M1 上人往\"不满足\"挪）。β = Cov / [Var(δ̂_H) − σ̂²_H]，不可识别规则同 94（分母 CI 下限 ≤ 0 不报 β）；"
              "Frisch 区间在全部单元上算、不依赖 σ̂²_H"
              + ("" if k2 else "；<b>k = 1 时 judge 噪声记 0</b>，V_J* 偏大，Frisch 上端点偏宽（第 2 遍后修正）") + "。C 的单位 ×10⁻³。</p>"
              + figure(Fg["fid"], "左：E δ_J − E δ_H；右：β 的 Frisch 区间（虚线 β = 1）。")
              + table(["版本", "提示", "单元", "E δ_H（pp）", "E δ_J（pp）", "E δ_J − E δ_H（pp）", "差 P − P0（pp）", "C ×10⁻³", "Frisch（全部单元）", "β", "β̂", "Fieller 95%"], fr))
    # ---- 5 四层
    er = []
    for p in P:
        er.append([PL[p]] + [ct(g(St, f"eta|{p}|{v}"), d=2) for v in HVA]
                  + [ct(g(St, f"shev|{p}|gold"), k=1, d=2, sign=False), ct(g(St, f"shtot|{p}|gold"), k=1, d=2, sign=False),
                     ct(g(St, f"deta|{p}|all"), d=2) if p != "cot" else "—"])
    rr = [[f"{PN[a]} vs {PN[b]}"] + [ct(g(St, f"rho|{a}|{b}|{v}"), k=1, d=2, sign=False) for v in HVA]
          + [ct(g(St, f"c12|{a}|{b}|all"), d=2)] for a, b in combinations(P, 2)]
    S_.append("<h2>5 四层模型：共享偏 σ̂²_η 是不是提示带来的</h2>"
              + f"<p class=\"meta\">4-judge 面板、有人类多数票且 m ≥ 2 的项（{n['H_m2']:,}）。σ̂²_η = 同一项不同 judge 的 d = y − q̂（按 judge 去均值）两两乘积均值 − 人类噪声"
              "（<code>formulas.shared_item_var</code>；全部版本列按版本各自去均值后合并）。共享占比 = σ̂²_η / (Var(d) − h̄)（= 100 的 Jshev，ev1 恒等相消，不含 ev1）与 σ̂²_η / 总误差（Jshtot）。"
              "跨提示：σ̂_η(P, P′) = 两提示下 d 的跨 judge 交叉乘积 − 人类噪声（<code>identifiability.cross_condition_eta</code>，j ≠ j′，"
              "同一 judge 跨提示稳定的独有偏不进入），ρ_η = σ̂_η(P, P′) / √(σ̂²_η(P) σ̂²_η(P′))（<code>eta_cross_corr</code>；三者都已扣人类噪声，是去衰减的相关，"
              "比值估计量可略越过 1，不截断）。<b>ρ_η 高 → 共享偏不是某个提示的产物</b>。</p>"
              + figure(Fg["eta"], "左：各提示的 σ̂²_η；右：跨提示的共享偏相关。")
              + table(["提示"] + [VLAB.get(v, "全部") for v in HVA] + ["η / (Var d − h̄) gold", "η / 总误差 gold", "全部版本 P − P0"], er)
              + "<h3>跨提示共享偏相关 ρ_η</h3>"
              + table(["提示对"] + [VLAB.get(v, "全部") for v in HVA] + ["σ̂_η(P, P′) 全部（×10⁻²）"], rr)
              + "<h3>12 成员面板（judge × 提示，只作描述）</h3>"
              + ul([f"把 3 个提示当作面板成员的另一维度：12 个成员两两 d 的协方差（扣人类噪声、全部版本）按类型平均——同一 judge、不同提示 "
                    f"{ct(g(St, 'pc12|samej'), d=2)}；同一提示、不同 judge {ct(g(St, 'pc12|samep'), d=2)}；judge 与提示都不同 {ct(g(St, 'pc12|diff'), d=2)}（×10⁻²）。",
                    f"差：同 judge − 同提示 {ct(g(St, 'pc12|samej-samep'), d=2)}；同提示 − 都不同 {ct(g(St, 'pc12|samep-diff'), d=2)}。"
                    "\"同提示\"若明显高于\"都不同\"，说明提示会给不同 judge 带来额外的共同偏（换提示能像换 judge 一样稀释 η）；接近则说明换提示稀释不了共享偏。",
                    f"读数：同提示比都不同只多 {g(St, 'pc12|samep-diff')['est'] * 100:.2f} ×10⁻²（约为\"都不同\"的 "
                    f"{g(St, 'pc12|samep-diff')['est'] / g(St, 'pc12|diff')['est']:.0%}），同 judge 跨提示比同提示跨 judge 多 {g(St, 'pc12|samej-samep')['est'] * 100:.2f} ×10⁻²："
                    "提示给不同 judge 带来的额外共同偏很小；judge 自己的独有偏跨提示基本不变。",
                    f"12 成员面板的 σ̂²_η = {ct(g(St, 'eta12'), d=2)} ×10⁻²（4-judge P0 面板 {ct(g(St, 'eta|cot|all'), d=2)}）。"]
                   + ([] if k2 else ["σ²_ξ（独有偏）与 η / ε 份额需要 ev1，<b>待第 2 遍</b>。"]))
              + (("<h3>第 2 遍：四层 ev1 拆分（逐版本）</h3>"
                  + table(["提示", "量"] + [VLAB[v] for v in HV],
                          [[PL[p] if q == "ev1" else "", lab_] + [ct(g(St, f"{q}|{p}|{v}"), k=kk, d=2, sign=q != "ev1") for v in HV]
                           for p in P for q, lab_, kk in (("ev1", "ev1 重跑抖动（×10⁻²）", 100), ("xi", "σ̂²_ξ 独有偏（×10⁻²）", 100),
                                                         ("share", "σ̂²_η / σ̂²_ε", 1))])
                  + ul(["ev1 = 4 judge 平均的 p̂(1 − p̂)·R/(R − 1)，R = 2（<code>formulas.bernoulli_var_unbiased</code>，两遍都有判定的项）；"
                        "σ̂²_ε = Var(d) − ev1 − h̄（<code>formulas.single_shot_item_var</code>，逐 judge 再平均），σ̂²_ξ = σ̂²_ε − σ̂²_η。",
                        "σ̂²_η / σ̂²_ε 借用 ev1，同 100 的辅助比值；头条共享占比仍是上表不含 ev1 的 η / (Var d − h̄)。"
                        "本臂 ev1 来自全部有人类标注项上的两遍（不是 F1.1.2 的重复判定子集）。"]))
                 if k2 else ""))
    # ---- 6 漂移
    dr = [[JS.get(j, "4 judge 平均"), f"{int(g(St, f'drift_n|{j}')['est']):,}" if j != "panel" else "—",
           ct(g(St, f"drift_agree|gold|{j}"), d=1, sign=False), ct(g(St, f"drift_agree|all|{j}"), d=1, sign=False),
           ct(g(St, f"drift_dmet|{j}"), d=2), ct(g(St, f"chg|direct|{j}"), d=1, sign=False), ct(g(St, f"chg|intent|{j}"), d=1, sign=False),
           (f"{ref['jit_gold'][j]['est']:.1%}" if j != "panel" else f"{np.mean([ref['jit_gold'][x]['est'] for x in JUDGES]):.1%}") if ref else "—"]
          + ([ct(g(St, f"rerun|cot|{j}"), d=1, sign=False), ct(g(St, f"drift_ex|{j}"), d=2)] if k2 else [])
          for j in JUDGES + ["panel"]]
    S_.append("<h2>6 漂移披露：P0 本臂重跑 vs 主网格原判定</h2>"
              + figure(Fg["drift"], "黑 = 同一提示 P0、同一 judge、同一项，本臂（2026-10-16）与主网格（8 月）sample 0 的不一致率；彩色 = 同期换提示的改判率；"
                       + ("灰方块 = P0 本臂两遍（同期重跑）的不一致率；" if k2 else "") + "虚线 = F2.2 的 gold 重跑抖动。")
              + table(["judge", "项", "一致率 gold", "一致率 全部", "满足率 本臂 − 主网格（pp）", "改判率 P1 vs P0", "改判率 P2 vs P0", "F2.2 gold 重跑抖动"]
                      + (["P0 臂内重跑不一致", "跨运行 − 臂内重跑（pp）"] if k2 else []), dr)
              + ul([f"读数：同一提示 P0 隔两个月重跑，4 judge 平均有 {1 - g(St, 'drift_agree|all|panel')['est']:.1%} 的判定与主网格不同，"
                    f"满足率 {g(St, 'drift_dmet|panel')['est'] * 100:+.1f} pp；同一时间窗里换提示（P1 / P2 vs P0）改判 "
                    f"{g(St, 'chg|direct|panel')['est']:.1%} / {g(St, 'chg|intent|panel')['est']:.1%}——<b>换提示改动的判定与\"同一提示隔期重跑\"同量级</b>。"
                    "逐 judge：opus-5 最稳，gpt-6-astra、GLM-5.2 在本臂里判\"满足\"更少。",
                    "跨运行不一致 = 温度 0 的重跑抖动 + 两次运行之间的模型 / 服务漂移。F2.2 的重跑抖动来自重复判定臂（gold 项、另一批运行），只作量级参照；"
                    + ("本臂第 2 遍给出同期抖动，上表最后两列为扣除后的漂移：P0 臂内重跑不一致（4 judge 平均）"
                       f"{g(St, 'rerun|cot|panel')['est']:.1%}，跨运行比它多 {g(St, 'drift_ex|panel')['est'] * 100:+.2f} pp"
                       f"（{ct(g(St, 'drift_ex|panel'), d=2)}）；逐 judge 见上表。同期换提示的改判率比 P0 同期重跑不一致多 "
                       + " / ".join(f"{PN[p]} {ct(g(St, f'chg_ex|{p}'), d=2)}" for p in P[1:]) + " pp。"
                       if k2 else "<b>拆分待第 2 遍</b>（P0 臂内两遍的不一致 = 同期抖动）。"),
                    "所以 F3.5 的比较一律在本臂内做（三个提示同一时间窗），不拿 P1/P2 去和 8 月的主网格比；主网格的历史数字与本臂 P0 的差异就是这一节的量。"]))
    # ---- 7 对论文的含义
    h1, h2, h3 = Hy["H1"], Hy["H2"], Hy["H3"]
    S_.append("<h2>7 对论文的含义（待用户定）</h2>" + ul([
        f"H1（写法效应不是提示的产物）{h1['verdict']}：M1、M2 相对 M0 的增量在三个提示下 "
        + "；".join(f"{PN[p]} " + "、".join(f"{k} {g(St, f'inc|{p}|panel|{k}')['est'] * 100:+.1f}" for k in ("M1", "M2", "M3", "M4")) for p in P)
        + " pp；8 个主检验 Holm 后" + ("无一显著" if all(v >= .05 for v in holm.values()) else "有显著项：" + "、".join(k for k, v in holm.items() if v < .05)) + "。",
        f"H2（按意图执行降低 M3/M4 的增量）{h2['verdict']}：P2 − P0 的点估计 " + "、".join(f"{k} {g(St, f'dP|intent|panel|{k}')['est'] * 100:+.1f}" for k in MK)
        + f" pp（{'方向都为负' if all(g(St, f'dP|intent|panel|{k}')['est'] < 0 for k in MK) else '方向不一'}，"
        + f"Holm 后{'都不显著' if all(holm.get(f'intent|{k}', 1) >= .05 for k in MK) else '有显著项'}）"
        + ("；M1、M2 也同向下降，即 P2 的作用更像\"整体少翻一点\"，不是专对\"只改措辞\"的 M3/M4。"
           if all(g(St, f"dP|intent|panel|{k}")["est"] < 0 for k in ("M1", "M2")) else "。"),
        f"H3（共享偏不是提示的产物）{h3['verdict']}：三个提示下 σ̂²_η（全部版本）"
        + ("都显著 &gt; 0" if all(pos_sig(g(St, f"eta|{p}|all")) for p in P) else "并非都显著 &gt; 0")
        + "，项层面跨提示相关 ρ_η "
        + "、".join(f"{PN[a]}–{PN[b]} {g(St, f'rho|{a}|{b}|all')['est']:.2f}" for a, b in combinations(P, 2)) + "。",
        "范围：F3.2 的下游排名不在三提示下重跑；HealthBench 不做（design §5）。" + ("" if k2 else "抖动、Δflip 与 ev1 拆分待第 2 遍（tasks 任务 8）。"),
        *([f"第 2 遍（抖动基线）：各提示 gold 重跑抖动（4 judge 平均）" + "、".join(f"{PN[p]} {g(St, f'jitg|{p}|panel')['est']:.1%}" for p in P)
           + "；Δflip(M1) " + "、".join(f"{PN[p]} {g(St, f'dflip|{p}|panel|M1')['est'] * 100:+.1f}" for p in P)
           + " pp；ev1（gold，×10⁻²）" + "、".join(f"{PN[p]} {g(St, f'ev1|{p}|gold')['est'] * 100:.2f}" for p in P)
           + "。第 1 遍 → 第 2 遍的数字变化见版本记录（共同子集随两遍完整度略变；保真改用 min_draws = 2 后单元数与 judge 噪声都变）。"] if k2 else []),
        "是否算\"通过\"、论文怎么写由用户看完后定。"]))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/data_construction/120_build_prompt_abl_items.py</code>", "9,246 项构造", "<code>data/prompt_abl_items.jsonl</code>"],
        ["<code>experiments/judge_runner/run_prompt_abl.sh</code>、<code>prompt_abl_status.py</code>", "3 提示 × 4 judge × k = 2 判定、唯一键进度",
         "<code>results/judge/prompt_abl_{cot,direct,intent}/&lt;judge&gt;/results.jsonl</code>"],
        ["<code>experiments/analysis/121_prompt_robustness.py --stage compute / report</code>", "统计 + 本报告", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/121b_prompt_robustness_plain.py</code>", "人话版（只读本 json）", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>lib/</code>", "本报告新增：<code>stats.bootstrap_p_two_sided</code>、<code>identifiability.cross_condition_eta</code> / <code>eta_cross_corr</code>、"
         "<code>formulas.panel_shift(min_draws=)</code>；复用 delta_flip、majority_agreement、shared_item_var、single_shot_item_var、squared_mean_unbiased、"
         "rubric_score、paired_shift、frisch_bounds、fieller_set、ranking.holm、stats.kendall_tau / joint_cluster_bootstrap", "单测 <code>tests/</code>"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.5 判定提示稳健性</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")
# @@REPORT@@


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
