#!/usr/bin/env python3
"""数学家审阅复算 R8（v0.5.1 审阅 B1）：全票项上 judge 两两同错倍数的参照错误。

撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:10
工单：openspec/changes/paper-rewrite/math-review-recompute.md R8。只用已有数据，不新增判定。

问题：122 的同错倍数 ceu_ratio = coerr / Σ f_a f_b 把“5 票全票”当真值。若全票与人类总体的真多数相反（概率 mis），
两个都判对真多数的 judge 会同时“与全票相反”——即使给定真多数时 judge 独立，coerr 也大于边际之积。
做法（同一批行、同一项编码，与 122 逐位相同）：
    原比值      ratio_indep = coerr / null_indep（= 122 ceu_ratio，点估计与 CI 逐位核对）
    EB 调整     ratio_eb = coerr / null_truth(mis_i)，mis_i = P(样本多数 ≠ 真多数 | k_i) 由 Beta-二项先验给出
                （`identifiability.majority_mismatch_prob`；α、β 与 122 同式 `formulas.beta_binomial_fit`，在每次重抽内对该版本
                全部 m ≥ 2 项现拟合，先验的抽样不确定性进区间）；judge 相对真多数的错误率 g 由格内边际反解（`coerror_truth_null`）
    LP 最坏     ratio_lp = coerr / null_truth(mis = 122 的 lp_unan_z196 上端点)：零模型同错预期关于 mis 单调增
                （`truth_null_pair_prob` 的导数），故上端点给最小的比值；上端点是“与 5 票分布相容的任何先验”下的最坏情形，固定不重抽
    逐对        36 对 judge 各自的三种比值（`pairwise_coerror`，全部版本合并、f/g 按 judge × 版本 校准），逐对范围
    M0（补充）  G9/G10 的 M0 人类 5 票 × stability_t0 臂第 1 次判定（9 judge），同一套函数；LP 界在本脚本里按 122 同式现算。
口径核对：论文“9–21 倍”是 122 逐版本合并比值（ceu_ratio）的版本间范围（min M5 9.2 – max M2 21.4），不是逐对范围。
CI：任务簇 bootstrap B = 2000、种子与 122 相同（`stats.joint_cluster_bootstrap`，rng = default_rng(20261019)；M0 表与主表
同一组簇重抽）。比值的 CI 是重抽比值的百分位。
产出：results/analysis/131_coerror_reference_adjust.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/131_coerror_reference_adjust.py [--b 2000]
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
from lib import formulas as F, identifiability as I, ids, io as libio, ranking as RK, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m122 = _load("m122", "experiments/analysis/122_binarization_floor.py")
m98 = m122.m98
OUT = REPO / "results/analysis/131_coerror_reference_adjust.json"
J122 = REPO / "results/analysis/122_binarization_floor.json"
G9G10 = REPO / "data/human_labels/g9g10_m0_20261014.jsonl"
STAB = REPO / "results/judge/stability_t0"
AUTHOR = "develop agent（数学家审阅复算）"
HV = m122.HV
B, SEED = m122.B, m122.SEED
KINDS = ("indep", "eb", "lp")


# ================================================================ 装载
def load_m0(models: list) -> pd.DataFrame:
    """M0 补充表：G9/G10 的 M0 项（m = 5 的二值票，认证不通过的判据剔除）× stability_t0 第 1 次判定（sample 0）。"""
    fails = {k for k, v in json.loads(m98.M0_CHECK.read_text("utf-8")).items() if v["verdict"] != "pass"}
    H = {}
    for r in libio.iter_jsonl(G9G10):
        if r["version"] != "M0" or ids.criterion_id_of(r["item_id"]) in fails:
            continue
        L = [a["label"] for a in r["annotations"]]
        k, m = L.count("MET"), L.count("MET") + L.count("UNMET")
        if m >= 2 and 2 * k != m:
            H[r["item_id"]] = (k, m, r["task_id"])
    rows = []
    for md in models:
        v = RK.load_verdicts_by_sample(STAB / ids.model_slug(md) / "results.jsonl").get(0, {})
        for i, (k, m, t) in H.items():
            if v.get(i) in ("MET", "UNMET"):
                rows.append({"model": md, "item_id": i, "task": t, "version": "M0", "y": float(v[i] == "MET"),
                             "k": float(k), "m": float(m), "q": k / m})
    return pd.DataFrame(rows)


def lp_unan_upper(k: np.ndarray, m: np.ndarray) -> list | None:
    """122 同式：m = 5 项的票数分布 ± 1.96·SE → 真多数在全票项上与全票相反的比例的识别区间（`oracle_floor_bounds`）。"""
    P, se = I.vote_dist_tol(k[m == 5].astype(int))
    b = I.oracle_floor_bounds(P, tol=se, unanimous=True)
    return [b["lo"], b["hi"]] if b["feasible"] else None


# ================================================================ 统计量
def make_fn(T: pd.DataFrame, vers: list, models: list, lp_hi: dict):
    """→ (names, fn(idx))。T：长表（逐 judge × 项一行，含 version / model / y / q / k / m）。"""
    vi = T["version"].map({v: c for c, v in enumerate(vers)}).to_numpy()
    mi = T["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    items = pd.factorize(T["item_id"])[0]
    k, m, q, y = (T[c].to_numpy(float) for c in ("k", "m", "q", "y"))
    err = 1.0 - F.majority_agreement(y, q)
    unan = I.unanimous_mask(k, m)
    nJ = len(models)
    off = ~np.eye(nJ, dtype=bool)
    stat = ("coerr", "null_indep", "null_eb", "null_lp", "ratio_indep", "ratio_eb", "ratio_lp", "infl_eb", "infl_lp",
            "excess_indep", "excess_eb", "excess_lp", "mis_eb", "mis_lp", "g_eb", "f", "alpha", "beta", "clip_eb", "clip_lp")
    names = [f"{s}|{v}" for v in vers + ["all"] for s in stat]
    names += [f"pair_{x}|{a}|{b}" for x in KINDS for a in range(nJ) for b in range(a + 1, nJ)]
    names += [f"pairrng_{x}|{e}" for x in KINDS for e in ("min", "max")]

    def fn(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        out, mis_eb, mis_lp = {}, np.full(len(idx), np.nan), np.full(len(idx), np.nan)
        for c, v in enumerate(vers):
            sv = vi[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            kk, mm = k[idx][sv][first], m[idx][sv][first]
            al, be = F.beta_binomial_fit(kk.astype(int), mm.astype(int))          # 122 同式：该版本全部 m ≥ 2 项
            su = sv & unan[idx]
            mis_eb[su] = I.majority_mismatch_prob(k[idx][su], m[idx][su], al, be)
            mis_lp[su] = lp_hi[v] if lp_hi.get(v) is not None else np.nan
            r = {x: I.coerror_truth_null(err[idx][su], it[su], mi[idx][su], ms) for x, ms in
                 (("eb", mis_eb[su]), ("lp", mis_lp[su]))}
            out |= {f"alpha|{v}": al, f"beta|{v}": be}
            out |= _pack(r, v)
        su = unan[idx]
        cell = vi[idx] * nJ + mi[idx]
        r = {x: I.coerror_truth_null(err[idx][su], it[su], cell[su], ms[su]) for x, ms in (("eb", mis_eb), ("lp", mis_lp))}
        out |= _pack(r, "all") | {"alpha|all": np.nan, "beta|all": np.nan}
        # 逐对（全部版本合并）
        pw = {x: I.pairwise_coerror(err[idx][su], it[su], mi[idx][su], cell[su], ms[su]) for x, ms in (("eb", mis_eb), ("lp", mis_lp))}
        rat = {"indep": pw["eb"]["ratio_indep"], "eb": pw["eb"]["ratio_truth"], "lp": pw["lp"]["ratio_truth"]}
        for x in KINDS:
            for a in range(nJ):
                for b in range(a + 1, nJ):
                    out[f"pair_{x}|{a}|{b}"] = rat[x][a, b]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[f"pairrng_{x}|min"], out[f"pairrng_{x}|max"] = np.nanmin(rat[x][off]), np.nanmax(rat[x][off])
        return np.array([out[nm] for nm in names], float)
    return names, fn


def _pack(r: dict, v: str) -> dict:
    e, l_ = r["eb"], r["lp"]
    return {f"coerr|{v}": e["coerr"], f"null_indep|{v}": e["null_indep"], f"null_eb|{v}": e["null_truth"],
            f"null_lp|{v}": l_["null_truth"], f"ratio_indep|{v}": e["ratio_indep"], f"ratio_eb|{v}": e["ratio_truth"],
            f"ratio_lp|{v}": l_["ratio_truth"], f"infl_eb|{v}": e["ref_inflation"], f"infl_lp|{v}": l_["ref_inflation"],
            f"excess_indep|{v}": e["coerr"] - e["null_indep"], f"excess_eb|{v}": e["excess_truth"],
            f"excess_lp|{v}": l_["excess_truth"], f"mis_eb|{v}": e["mis_mean"], f"mis_lp|{v}": l_["mis_mean"],
            f"g_eb|{v}": e["g_mean"], f"f|{v}": e["f_mean"], f"clip_eb|{v}": e["n_cells_clipped"],
            f"clip_lp|{v}": l_["n_cells_clipped"]}


def pair_desc(T: pd.DataFrame, vers: list, models: list, lp_hi: dict, AB: dict) -> dict:
    """逐版本的逐对比值（点估计；每版本全票项上两两同错次数少，只作描述）：三种比值的 36 对范围与 coerr = 0 的对数。"""
    out = {}
    nJ = len(models)
    off = ~np.eye(nJ, dtype=bool)
    for v in vers:
        t = T[(T["version"] == v) & I.unanimous_mask(T["k"], T["m"])]
        if t.empty:
            continue
        err = 1.0 - F.majority_agreement(t["y"].to_numpy(float), t["q"].to_numpy(float))
        it = pd.factorize(t["item_id"])[0]
        mi = t["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
        me = I.majority_mismatch_prob(t["k"], t["m"], *AB[v])
        pe = I.pairwise_coerror(err, it, mi, mi, me)
        pl = I.pairwise_coerror(err, it, mi, mi, lp_hi[v] if lp_hi.get(v) is not None else np.nan)
        rr = {"indep": pe["ratio_indep"][off], "eb": pe["ratio_truth"][off], "lp": pl["ratio_truth"][off]}
        out[v] = {x: {"min": float(np.nanmin(r)), "median": float(np.nanmedian(r)), "max": float(np.nanmax(r))} for x, r in rr.items()}
        out[v]["n_pairs_zero_coerr"] = int((pe["coerr"][off] == 0).sum() // 2)
        out[v]["n_items"] = int(t["item_id"].nunique())
    return out


# ================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    t0 = time.time()
    J, models, hinfo = m122.load()
    M0 = load_m0(models)
    R122 = json.loads(J122.read_text("utf-8"))
    lp_hi = {v: (R122["true_majority"][v]["lp_unan_z196"] or [None, None])[1] for v in HV}
    lp0 = lp_unan_upper(M0.drop_duplicates("item_id")["k"].to_numpy(float), M0.drop_duplicates("item_id")["m"].to_numpy(float))
    lp_hi_m0 = {"M0": lp0[1] if lp0 else None}
    print(f"[装载] 主表 {len(J)} 行；M0 补充 {len(M0)} 行、{M0['item_id'].nunique()} 项（{time.time() - t0:.0f}s）", flush=True)
    names, fn = make_fn(J, HV, models, lp_hi)
    names0, fn0 = make_fn(M0, ["M0"], models, lp_hi_m0)
    point = dict(zip(names, fn(np.arange(len(J))))) | {f"m0:{k}": v for k, v in zip(names0, fn0(np.arange(len(M0))))}
    print(f"[点估计] {time.time() - t0:.0f}s；bootstrap B = {arg.b}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"J": J["task"].tolist(), "M0": M0["task"].tolist()},
                                       {"x": ("J", fn), "m0": ("M0", fn0)}, b=arg.b, rng=np.random.default_rng(SEED))
    cols = {nm: dr["x"][:, c] for c, nm in enumerate(names)} | {f"m0:{nm}": dr["m0"][:, c] for c, nm in enumerate(names0)}
    res = {}
    for nm, c in cols.items():
        lo, hi = S.percentile_ci(c)
        res[nm] = {"est": float(point[nm]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(c), "n_valid": int(np.isfinite(c).sum())}
    for x in KINDS:                                 # 比值是否 > 1：对 1 的双侧 p（取 log 不改变百分位反演）
        for v in HV + ["all"]:
            res[f"ratio_{x}|{v}"]["p_vs1"] = S.bootstrap_p_two_sided(cols[f"ratio_{x}|{v}"], null=1.0)
        res[f"m0:ratio_{x}|M0"]["p_vs1"] = S.bootstrap_p_two_sided(cols[f"m0:ratio_{x}|M0"], null=1.0)
    AB = {v: (point[f"alpha|{v}"], point[f"beta|{v}"]) for v in HV}
    St122 = R122["stats"]
    check = {v: {"ceu_ratio_122": St122[f"ceu_ratio|{v}"]["est"], "ceu_ratio_ci_122": St122[f"ceu_ratio|{v}"]["ci"],
                 "ratio_indep_131": res[f"ratio_indep|{v}"]["est"], "ratio_indep_ci_131": res[f"ratio_indep|{v}"]["ci"],
                 "alpha_122": R122["true_majority"][v]["alpha"], "alpha_131": AB[v][0],
                 "mis_eb_122": R122["true_majority"][v]["eb_mis_unan"], "mis_eb_131": res[f"mis_eb|{v}"]["est"]} for v in HV}
    universe = sorted(set(J["task"]) | set(M0["task"]))
    out = {"meta": {"script": "experiments/analysis/131_coerror_reference_adjust.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "cluster": "task",
                    "work_order": "openspec/changes/paper-rewrite/math-review-recompute.md R8",
                    "review": "Project/review_reports/2026-10-19_论文v0.5.1-数学家-公式变量数字_v1.json B1",
                    "models": models, "human_tag": hinfo["tag"], "lp_unan_hi": lp_hi | lp_hi_m0,
                    "same_universe_as_122": len(universe) == J["task"].nunique(),
                    "nine_to_21_is": "122 逐版本合并比值 ceu_ratio 的版本间范围（不是逐对范围）",
                    "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "unan_items": {v: int(J.loc[(J["version"] == v) & I.unanimous_mask(J["k"], J["m"]), "item_id"].nunique()) for v in HV},
                 "m0_rows": len(M0), "m0_items": int(M0["item_id"].nunique()),
                 "m0_unan_items": int(M0.loc[I.unanimous_mask(M0["k"], M0["m"]), "item_id"].nunique()), "m0_tasks": int(M0["task"].nunique())},
           "check_vs_122": check, "pair_by_version": pair_desc(J, HV, models, lp_hi, AB),
           "pair_by_version_m0": pair_desc(M0, ["M0"], models, lp_hi_m0, {"M0": (point["m0:alpha|M0"], point["m0:beta|M0"])}),
           "stats": res}
    libio.atomic_write_json(Path(arg.out), out, indent=1, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")
    for v in HV + ["all"]:
        print(v, *(f"{x} {res[f'ratio_{x}|{v}']['est']:.2f} [{res[f'ratio_{x}|{v}']['ci'][0]:.2f}, {res[f'ratio_{x}|{v}']['ci'][1]:.2f}]" for x in KINDS))
    print("M0", *(f"{x} {res[f'm0:ratio_{x}|M0']['est']:.2f} {res[f'm0:ratio_{x}|M0']['ci']}" for x in KINDS))


if __name__ == "__main__":
    main()
