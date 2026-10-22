#!/usr/bin/env python3
"""保真：跟随系数 β 与过度反应 ω（论文 §3.4 新口径 / §4.x），稳定性臂同人配对 × stability_t0。

撰写者：develop agent（主 session）　时间：2026-10-09 16:05
修订：develop agent（D3 口径修正）　时间：2026-10-13 16:05（第 1–3 处：噪声改不合并口径、β 区间改 Frisch / Fieller、
      点估计与区间同报；依据 F3.4 技术版命题 3，openspec/changes/contribution-upgrade/d3-tasks.md）
修订：develop agent（F3.4 评审修正）　时间：2026-10-14 20:55（主口径不变；依据 F3.4 评审 I2/I3/m4，
      工单 openspec/changes/contribution-upgrade/review-fix-f34.md）：撤回“1 人单元照抄自己”的机制句；Frisch 区间
      加报全部单元口径（不需要 σ²_H，故不必丢 1 人单元）；β 的符号用 C 的 CI 判、加报 Fieller ∩ 符号；
      新增 beta_pooled 键保留旧语义，顶层 beta 在不可识别时置 null。
openspec：`openspec/changes/methodology-invariance-fidelity/`（tasks 9）

口径（design.md 第 4 节；2026-10-13 按 F3.4 命题 3 修正）
--------------------------
- 单元 u = (family_id, strength)，稳定性臂 239 个。算子 Mk ∈ {M1, M2}（M0 待 G9/G10，tasks 10）。
- **人类移动 δ̂_H(u)**：同人配对。每个在已回收各波里**同时**标过 Mk 与 gold（S_a 或 S_b）的人 i，
  d_i = y_i(Mk) − ȳ_i(gold)；δ̂_H(u) = mean_i d_i（`formulas.paired_shift`）。
  波次顺序由随机排列决定，故已回收各波是四条件配对的随机子样本（2026-10-16 起含第 3 波：同一人在一个单元上
  可同时有 S_a、S_b 与 Mk，ȳ_i(gold) 取两次 gold 的均值；unpooled 噪声 ss_u/(df_u·n_u) 对 d_i 方差不齐仍无偏）。
- **人类噪声**（`identifiability.fidelity_noise`，两种口径都算、都落盘）：
  * `unpooled`（**主口径**，2026-10-13 起）：只用 n_u ≥ 2 的单元，σ̂²_H(u) = ss_u/(df_u·n_u)，对每个单元各自无偏；
    估计对象因此是 **n_u ≥ 2 的单元**（两波时 M1 122 / 208 个；三波 236 / 239 个），不是全部单元；
  * `pooled`（旧口径，保留对照）：全部单元，σ̂²_H(u) = s²_pool/n_u（`formulas.pooled_within_var`），
    额外要求 σ²_d 与 n_u 无关。该前提在两波数据的 M1 上被拒绝（第 3 波后 n_u = 1 的单元只剩个位数，不再拒绝）（`identifiability.pooled_assumption_gap`，
    实测 gap = s²_pool(n≥2) − σ̂²_d(1) 显著为正）：n_u = 1 的单元离散度与移动均值都更小，**原因未定**
    （2026-10-14 撤回旧稿“那个人前后近乎照抄自己”：这些人次 Mk 与本人 gold 相同的比例与其重测基线相同，
    见 `identifiability.copy_vs_retest`）。两种机制下合并口径都会多扣，分母偏负。两波时被丢掉的 86 个 1 人单元上
    人类确实几乎没动（移动均值 −0.012），所以“M1 的负分母是口径造成的”只说对一半。
  同人 S_a–S_b 的 σ̂²_w（`formulas.retest_noise_var`）只作为人类重测地板报出，**不用于校正**。
- **judge 移动 δ̂_J(u)**：9 个 judge 平均（`formulas.panel_shift`），数据为 `stability_t0` 臂
  （同 239 单元、R = 5、温度 0），噪声方差逐单元给出。
- β̂ = Cov(δ̂_J, δ̂_H) / [Var(δ̂_H) − σ̂²_H]（`formulas.fidelity_beta`）；**不可识别规则**：
  分母的 95% 任务簇 bootstrap 下限 ≤ 0 时不报点估计（`formulas.beta_identifiable`）。
- **区间**（2026-10-13 修正）：不可识别时**不再报 β 的百分位区间**——它只在分母 > 0 的少数重抽上取分位，
  是条件区间、不是有效 CI（命题 3(d)，Gleser–Hwang 1987）。改报
  * `identifiability.frisch_bounds`：部分识别区间 [C/V_H, V_J*/C]，**不依赖 σ̂²_H**（bootstrap 两端点）；
    2026-10-14 起加报**全部单元**上的区间（frisch_lo_all / frisch_hi_all，主读这个；Frisch 不需要 σ²_H，
    没有理由丢 1 人单元），n_u ≥ 2 单元上的区间作敏感性；下端点 C/V_H 对应 σ²_H = 0，本设计里明知偏保守；
  * `identifiability.fieller_set`：比值的 Fieller 置信集（分母不显著时为无界的两段射线之并）；
  * **β 的符号**用 C = Cov(δ̂_J, δ̂_H) 的 CI 判（不用 Frisch 端点的百分位：C 换号的重抽里区间整体换号）；
    C 显著时加报 Fieller ∩ 符号（`identifiability.fieller_sign_intersect`，联合覆盖率不是精确 95%）；
  * 一致性量 cons = D − C²/V_J*（命题 3(c)）：显著 < 0 说明 σ̂²_H 高估或模型不成立。
  可识别时点估计与 Frisch 区间**同报**：通过"分母 CI 下限 > 0"筛选的 β̂ 有选择偏差、偏向 0
  （F3.4 仿真：真值 0.5、筛后中位 0.10）。
- ω = δ̂_J − β̂·δ̂_H：均值（系统性）与超额方差（个体性）（`formulas.overreaction_moments`），逐口径给出。
- 人类 CANNOT_ASSESS 与质检探针不进入；judge CANNOT_ASSESS / 失败不进入。
- 区间：任务簇 cluster bootstrap；每次重抽**连同 s²_pool / 逐单元噪声与 σ̂²_w 一起重估**。

用法：
    .venv/bin/python experiments/analysis/94_fidelity.py
    .venv/bin/python experiments/analysis/94_fidelity.py --waves 1,2 --boot 2000
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import formulas          # noqa: E402
from lib import grid as libgrid   # noqa: E402
from lib import identifiability as I  # noqa: E402
from lib import ids as libids     # noqa: E402
from lib import io as libio       # noqa: E402
from lib import stats as libstats  # noqa: E402

HUMAN_GLOB = str(REPO / "data/human_labels/stability_wave*_*.jsonl")
JUDGE_ARM = REPO / "results/judge/stability_t0"
MUT = ["M1", "M2"]
GOLD_CONDS = ("S_a", "S_b")
SEED = 20261009
MODES = ("pooled", "unpooled")       # 人类噪声口径；pooled 为旧口径，保留对照
PRIMARY = "unpooled"                 # 主口径（2026-10-13 起，F3.4 命题 3(e)）


def unit_of(item_id: str) -> tuple[str, str]:
    return libids.family_id_of(item_id), libids.variant_of(item_id)


def load_human(pattern: str, waves) -> list[dict]:
    """各波解析件（不含姓名）→ 去质检、去 CANNOT_ASSESS 的记录；按 task_uid 去重。"""
    seen = {}
    for p in sorted(glob.glob(pattern)):
        for r in libio.iter_jsonl(p):
            if waves and r["wave"] not in waves:
                continue
            seen[r["task_uid"]] = r
    return [r for r in seen.values()
            if not r["is_qc"] and r["label"] in ("MET", "UNMET")]


def human_units(recs: list[dict]) -> dict:
    """→ {unit: {"task", "retest", Mk: {"delta", "n", "ss", "df"}}}。

    `retest`：同人 S_a–S_b 配对 [(y_a, y_b), ...]（重抽时随单元一起重抽、重估 σ̂²_w）；
    `ss`/`df`：单元内 d_i 的离差平方和与自由度（合并成 s²_pool，单元噪声 = s²_pool / n）。
    """
    by = defaultdict(lambda: defaultdict(dict))         # unit → assignee → cond → y
    for r in recs:
        by[unit_of(r["item_id"])][r["assignee"]][r["condition"]] = 1.0 if r["label"] == "MET" else 0.0
    out = {}
    for u, people in by.items():
        row = {"task": libids.task_id_of(u[0]),
               "retest": [(c["S_a"], c["S_b"]) for c in people.values()
                          if all(k in c for k in GOLD_CONDS)]}
        for mk in MUT:
            pairs = [(c[mk], [c[g] for g in GOLD_CONDS if g in c])
                     for c in people.values() if mk in c]
            ps = formulas.paired_shift(pairs)
            if ps is not None:
                row[mk] = {"delta": ps["delta"], "n": ps["n_annotators"],
                           "ss": ps["ss"], "df": ps["df"]}
        out[u] = row
    return out


def judge_units(models: list[str]) -> tuple[dict, dict]:
    """→ ({unit: {Mk: {"delta", "noise", "n_judges"}}}, 逐 judge 可用判定数)。"""
    D = {}
    coverage = {}
    for m in models:
        p = JUDGE_ARM / libids.model_slug(m) / "results.jsonl"
        D[m] = libio.draws_by_item(p, drop_ca=True) if p.is_file() else {}
        coverage[m] = sum(len(v) for v in D[m].values())
    units = {unit_of(i) for d in D.values() for i in d}
    out = {}
    for fam, st in units:
        gold = f"{fam}__{st}"
        row = {}
        for mk in MUT:
            mut = f"{fam}_{mk}__{st}"
            ps = formulas.panel_shift((D[m].get(gold, []), D[m].get(mut, [])) for m in models)
            if ps is not None:
                row[mk] = {"delta": ps["delta"], "noise": ps["noise_var"], "n_judges": ps["n_judges"]}
        out[(fam, st)] = row
    return out, coverage


def unit_arrays(rows: list[dict], mk: str) -> dict:
    """可用单元行（h、j 两侧都有 Mk）→ `identifiability.fidelity_estimate` 要的逐单元数组。"""
    use = [r for r in rows if mk in r["h"] and mk in r["j"]]
    return {"dh": np.array([r["h"][mk]["delta"] for r in use], float),
            "n": np.array([r["h"][mk]["n"] for r in use], float),
            "ss": np.array([r["h"][mk]["ss"] for r in use], float),
            "df": np.array([r["h"][mk]["df"] for r in use], float),
            "dj": np.array([r["j"][mk]["delta"] for r in use], float),
            "nj": np.array([r["j"][mk]["noise"] for r in use], float)}


def estimate(rows: list[dict], mk: str) -> dict | None:
    """在给定单元行上算两种噪声口径下的 β / Frisch / 一致性 / ω，以及 s²_pool、合并前提检验、σ̂²_w。
    rows 允许重复（bootstrap）。主口径 = `unpooled`（见模块 docstring）。"""
    U = unit_arrays(rows, mk)
    if U["dh"].size < 3:
        return None
    s2p = formulas.pooled_within_var(U["ss"], U["df"])
    if s2p is None:
        return None
    pairs = [p for r in rows for p in r["retest"]]
    s2w = (formulas.retest_noise_var([x for x, _ in pairs], [y for _, y in pairs])
           if pairs else None)
    g = I.pooled_assumption_gap(U["dh"], U["n"], U["ss"], U["df"])
    out = {"n_unit": int(U["dh"].size), "n_unit_df": int((U["n"] >= 2).sum()),
           "sigma2_pool": s2p, "sigma2_w": s2w,
           "mean_dh": float(U["dh"].mean()), "mean_dj": float(U["dj"].mean()),
           "beta_naive": formulas.fidelity_beta(U["dj"], U["dh"], 0.0)["beta"],
           "pool_gap": g, "by_mode": {}}
    fa = I.frisch_bounds(U["dj"], U["dh"], U["nj"])           # 全部单元（不需要 σ²_H；F3.4 评审 I3）
    out |= {"frisch_lo_all": fa["lo"], "frisch_hi_all": fa["hi"], "cov_all": fa["C"]}
    for mode in MODES:
        noise, keep = I.fidelity_noise(U["n"], U["ss"], U["df"], mode)
        e = I.fidelity_estimate(U, None, mode)
        om = (formulas.overreaction_moments(U["dj"][keep], U["dh"][keep], e["beta"], U["nj"][keep], noise[keep])
              if e["beta"] is not None and noise is not None else None)
        out["by_mode"][mode] = {
            "n_unit": e["n"], "sigma2_h": float(np.mean(noise[keep])) if noise is not None else float("nan"),
            "denom": e["denom"], "cov": e["cov"], "var_h": e["var_h"], "vj": e["vj"], "cons": e["cons"],
            "beta": e["beta"], "frisch_lo": e["lo"], "frisch_hi": e["hi"],
            "omega_mean": om["mean"] if om else None, "omega_excess_var": om["excess_var"] if om else None}
    p = out["by_mode"][PRIMARY]
    out |= {k: p[k] for k in ("beta", "denom", "sigma2_h", "omega_mean", "omega_excess_var")}
    out["beta_pooled"] = out["by_mode"]["pooled"]["beta"]       # 2026-10-13 前顶层 beta 的语义（合并口径）
    return out


#: bootstrap 跟踪的键（扁平化；`fl` 负责从 estimate 的嵌套结果里取）
MODE_KEYS = ("denom", "cov", "beta", "frisch_lo", "frisch_hi", "cons", "sigma2_h",
             "omega_mean", "omega_excess_var")
FLAT_KEYS = (("mean_dh", "mean_dj", "sigma2_pool", "sigma2_w", "beta_naive",
              "pool_gap", "pool_mean_gap", "pool_s2pool_n2", "pool_s2d_n1", "frisch_lo_all", "frisch_hi_all", "cov_all")
             + tuple(f"{k}|{mode}" for mode in MODES for k in MODE_KEYS))


def fl(e: dict | None, key: str):
    """扁平键 → estimate 结果里的值（None / 缺失 → NaN）。"""
    if e is None:
        return np.nan
    if "|" in key:
        k, mode = key.split("|")
        v = e["by_mode"][mode][k]
    elif key.startswith("pool_"):
        v = e["pool_gap"][{"pool_gap": "gap", "pool_mean_gap": "mean_gap",
                           "pool_s2pool_n2": "s2pool_n2", "pool_s2d_n1": "s2d_n1"}[key]]
    else:
        v = e[key]
    return np.nan if v is None else v


def boot(rows: list[dict], mk: str, b: int, rng) -> tuple[dict, dict]:
    """任务簇 bootstrap → (每个扁平键的 95% 百分位区间与未定义次数, 逐口径的 Fieller 集)。

    Fieller 集按 (C, D) 的重抽方差 / 协方差构造（`identifiability.fieller_set`）：分母可能为 0 时
    它是唯一水平正确的 β 置信集，而 β 的百分位区间不是（命题 3(d)）。"""
    clusters = libstats.build_clusters([r["task"] for r in rows], order="first_seen")
    draws = {k: [] for k in FLAT_KEYS}
    for _ in range(b):
        pick = rng.integers(0, len(clusters), len(clusters))
        e = estimate([rows[i] for j in pick for i in clusters[j]], mk)
        for k in FLAT_KEYS:
            draws[k].append(fl(e, k))
    ci = {}
    for k, v in draws.items():
        a = np.asarray(v, float)
        ci[k] = (libstats._percentile(a, "omit") if np.isfinite(a).any() else (None, None))
        ci[k + "_n_undefined"] = int((~np.isfinite(a)).sum())
    pt = estimate(rows, mk)
    fieller = {}
    for mode in MODES:
        c = np.asarray(draws[f"cov|{mode}"], float)
        d = np.asarray(draws[f"denom|{mode}"], float)
        ok = np.isfinite(c) & np.isfinite(d)
        fieller[mode] = (I.fieller_set(fl(pt, f"cov|{mode}"), fl(pt, f"denom|{mode}"), float(np.var(c[ok])),
                                       float(np.var(d[ok])), float(np.cov(c[ok], d[ok])[0, 1]))
                         if ok.sum() >= 3 else {"type": "whole", "lo": None, "hi": None})
    return ci, fieller


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", default="", help="逗号分隔，如 1,2；缺省用全部已解析波次")
    ap.add_argument("--human-glob", default=HUMAN_GLOB)
    ap.add_argument("--panel", default="v1.2", choices=libgrid.PANEL_VERSIONS)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="")
    ap.add_argument("--export-points", action="store_true",
                    help="只导出已算好的逐单元 δ̂_H / δ̂_J / n_u（论文图 4 用），不做 bootstrap、不改主产出")
    a = ap.parse_args()
    t0 = time.time()
    waves = {int(w) for w in a.waves.split(",") if w}
    models = libgrid.panel(a.panel)

    hrecs = load_human(a.human_glob, waves)
    H = human_units(hrecs)
    J, coverage = judge_units(models)
    got_waves = sorted({r["wave"] for r in hrecs})
    print(f"人类：波次 {got_waves}　有效标注 {len(hrecs):,}　单元 {len(H)}　"
          f"S_a–S_b 同人配对 {sum(len(r['retest']) for r in H.values())}")
    for mk in MUT:
        print(f"  gold–{mk} 同人配对 {sum(r[mk]['n'] for r in H.values() if mk in r)}"
              f"（{sum(1 for r in H.values() if mk in r)} 单元）")
    print("judge（stability_t0，去 CA 后可用判定数）：" +
          "　".join(f"{libids.model_slug(m)} {coverage[m]}" for m in models))

    rows = [dict(H[u], h={mk: H[u][mk] for mk in MUT if mk in H[u]}, j=J.get(u, {}))
            for u in sorted(H)]
    if a.export_points:
        # 2026-10-16 develop agent（论文图表）：只导出 unit_arrays 已算出的中间量，口径与主产出完全相同
        tag = "w" + "".join(str(w) for w in got_waves)
        out = REPO / f"results/analysis/94_fidelity_{a.panel.replace('.', '')}_{tag}_points.json"
        pts = {}
        for mk in MUT:
            U = unit_arrays(rows, mk)
            pts[mk] = {k: np.round(U[k], 6).tolist() for k in ("dh", "dj", "n")}
            pts[mk]["n_unit"] = int(U["dh"].size)
            pts[mk]["mean_dh"], pts[mk]["mean_dj"] = float(U["dh"].mean()), float(U["dj"].mean())
        libio.atomic_write_json(out, dict(
            meta=dict(script="experiments/analysis/94_fidelity.py --export-points", panel=a.panel,
                      waves=got_waves, generated_at=time.strftime("%Y-%m-%d %H:%M"),
                      note="逐单元 δ̂_H（同人配对）、δ̂_J（9 judge 平均）与作答人数 n_u；与主产出同一 unit_arrays，"
                           "mean_dh / mean_dj 应与主产出 by_mut 逐位相同"),
            by_mut=pts))
        print(f"[产出] {out}")
        return 0
    rng = np.random.default_rng(a.seed)
    res = {}
    for mk in MUT:
        e = estimate(rows, mk)
        if e is None:
            print(f"\n{mk}：可用单元 < 3 或无 ≥2 人的单元，跳过"); res[mk] = None; continue
        ci, fieller = boot(rows, mk, a.boot, rng)
        ident = {m: ci[f"denom|{m}"][0] is not None and formulas.beta_identifiable(ci[f"denom|{m}"][0])
                 for m in MODES}
        e.update(ci=ci, fieller=fieller, identifiable_by_mode=ident,
                 identifiable=ident[PRIMARY], primary_mode=PRIMARY)
        # β 的符号用 C 的 CI 判；C 显著时 Fieller ∩ 符号（F3.4 评审 I3；联合覆盖率不是精确 95%）
        e["fieller_sign"] = {m: I.fieller_sign_intersect(fieller[m], *ci[f"cov|{m}"]) for m in MODES}
        if not ident[PRIMARY]:
            e["beta"] = None                                     # 不可识别时顶层 beta 置 null（F3.4 评审 m4）
        res[mk] = e
        c = lambda k, s=3: (f"[{ci[k][0]:+.{s}f}, {ci[k][1]:+.{s}f}]" if ci[k][0] is not None else "[—]")
        s2w = f"{e['sigma2_w']:.4f}" if e["sigma2_w"] is not None else "—"
        g = e["pool_gap"]
        print(f"\n── {mk}（{e['n_unit']} 单元，其中 {e['n_unit_df']} 个 ≥2 人）──")
        print(f"  E[δ_H] {e['mean_dh']:+.2%}　E[δ_J] {e['mean_dj']:+.2%}　s²_pool {e['sigma2_pool']:.4f}　"
              f"重测地板 σ̂²_w {s2w}　朴素 β（未校正）{e['beta_naive']:+.3f} {c('beta_naive')}")
        print(f"  Frisch 区间（全部 {e['n_unit']} 单元，主读）[{e['frisch_lo_all']:.2f}, {e['frisch_hi_all']:.2f}]"
              f"（外端点 [{ci['frisch_lo_all'][0]:.2f}, {ci['frisch_hi_all'][1]:.2f}]）　C（全部单元）{e['cov_all']:+.4f} {c('cov_all', 4)}")
        print(f"  合并前提检验 gap = s²_pool(n≥2) − σ̂²_d(1) = {g['gap']:+.4f} {c('pool_gap', 4)}"
              f"（n_u = 1 的 {g['n_one']} 个 / ≥2 的 {g['n_two']} 个单元；"
              f"δ̄_H 之差 {g['mean_gap']:+.4f} {c('pool_mean_gap', 4)}）"
              f"　→ {'前提被拒绝，主口径取 unpooled' if ci['pool_gap'][0] is not None and ci['pool_gap'][0] > 0 else '未被拒绝'}")
        for mode in MODES:
            m_ = e["by_mode"][mode]
            tag_ = "旧口径" if mode == "pooled" else "主口径"
            fs = fieller[mode]
            fstr = {"bounded": lambda: f"[{fs['lo']:+.2f}, {fs['hi']:+.2f}]",
                    "union": lambda: f"(−∞, {fs['lo']:+.2f}] ∪ [{fs['hi']:+.2f}, ∞)",
                    "whole": lambda: "整条实轴"}[fs["type"]]()
            fr = (f"[{m_['frisch_lo']:.2f}, {m_['frisch_hi']:.2f}]"
                  f"（外端点 [{ci[f'frisch_lo|{mode}'][0]:.2f}, {ci[f'frisch_hi|{mode}'][1]:.2f}]）"
                  if m_["frisch_lo"] is not None and ci[f"frisch_lo|{mode}"][0] is not None else "—")
            print(f"  [{mode} / {tag_}] {m_['n_unit']} 单元　σ̂²_H {m_['sigma2_h']:.4f}　"
                  f"分母 D = {m_['denom']:+.4f} {c(f'denom|{mode}', 4)} → {'可识别' if ident[mode] else '不可识别'}")
            fsg = e["fieller_sign"][mode]
            sg = {1: "β > 0", -1: "β < 0", 0: "符号未定"}[fsg["sign"]]
            pcs = " ∪ ".join(f"{'(−∞' if a_ is None else f'[{a_:+.2f}'}, {'∞)' if b_ is None else f'{b_:+.2f}]'}" for a_, b_ in fsg["pieces"])
            print(f"      一致性 D − C²/V_J* = {m_['cons']:+.4f} {c(f'cons|{mode}', 4)}　"
                  f"Frisch 区间（本口径单元）{fr}　Fieller 95% 集 {fstr}")
            print(f"      C = {m_['cov']:+.4f} {c(f'cov|{mode}', 4)} → {sg}；Fieller ∩ 符号 {pcs}（联合覆盖率不是精确 95%）")
            if ident[mode]:
                print(f"      β̂ = {m_['beta']:+.3f}（点估计有选择偏差、偏向 0，须与 Frisch 区间同读）　"
                      f"ω 均值 {m_['omega_mean']:+.2%} {c(f'omega_mean|{mode}')}　"
                      f"超额方差 {m_['omega_excess_var']:+.3f} {c(f'omega_excess_var|{mode}')}")
            else:
                print("      β 点估计不报（分母 CI 下限 ≤ 0）；β 的百分位区间是条件区间、不是有效 CI，不作区间报告")

    tag = "w" + "".join(str(w) for w in got_waves)
    out = Path(a.out) if a.out else REPO / f"results/analysis/94_fidelity_{a.panel.replace('.', '')}_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_json(out, dict(
        meta=dict(script="experiments/analysis/94_fidelity.py", section="§3.4 保真",
                  panel=a.panel, models=models, waves=got_waves, boot=a.boot, seed=a.seed,
                  cluster="task", judge_arm="stability_t0", judge_coverage=coverage,
                  generated_at=time.strftime("%Y-%m-%d %H:%M"), modes=list(MODES), primary_mode=PRIMARY,
                  revised="2026-10-13 develop agent（D3 口径修正）：噪声主口径改 unpooled；"
                          "β 区间改报 Frisch / Fieller；加合并前提检验与一致性量。"
                          "2026-10-14 develop agent（F3.4 评审修正）：加 frisch_lo_all/frisch_hi_all/cov_all（全部单元）、"
                          "fieller_sign（Fieller ∩ C 的符号）、beta_pooled（旧顶层 beta 的语义）；顶层 beta 不可识别时为 null",
                  key_semantics=("顶层 beta：2026-10-13 前为 pooled 口径的 β̂；2026-10-13 起为主口径（unpooled）β̂，"
                                 "且 2026-10-14 起不可识别时为 null（防误引）；旧语义见 beta_pooled。"
                                 "frisch_lo|<mode>/frisch_hi|<mode> 是该口径入选单元上的区间（unpooled = n_u ≥ 2）；"
                                 "frisch_lo_all/frisch_hi_all 是全部单元上的区间（主读）。"),
                  note=("δ_H 为同人配对（Mk − 该人 gold 均值）；δ_H 噪声两种口径都算（by_mode）："
                        "unpooled = ss_u/(df_u·n_u)（主口径，只用 n_u ≥ 2 的单元）、"
                        "pooled = s²_pool/n_u（旧口径，前提 σ²_d 与 n_u 无关，见 pool_gap）；"
                        "每次 bootstrap 重估；σ²_w（S_a–S_b）只作重测地板；分母 CI 下限 ≤ 0 记不可识别。"
                        "**ci['beta|<mode>'] 是在分母 > 0 的重抽上取的条件百分位区间，不是有效 CI**"
                        "（命题 3(d)，Gleser–Hwang 1987），只为留档；区间一律读 Frisch（frisch_lo/frisch_hi 的外端点）"
                        "或 fieller。identifiable_by_mode 为 false 时 beta 的点估计（含顶层 beta）不得引用。"
                        "依据 F3.4 技术版 2026-10-12-F3.4-四层分解可识别性-技术版.html")),
        by_mut=res))
    print(f"\n[产出] {out}　用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
