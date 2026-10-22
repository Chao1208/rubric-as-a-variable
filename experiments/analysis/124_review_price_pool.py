#!/usr/bin/env python3
"""评审复算 R2：价目表（judge–人类多数票一致率的 AME）的池效应与适用子集（白队 B1/M1、红队数学 RM-17）。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:38
工单：openspec/changes/paper-rewrite/review-r1-recompute.md（R2）

主口径不动（F1.1 / 46 主规格：GLM 固定效应 = 算子 + judge + 回答档位，AME 在原始全样本上评估，
task 级 cluster bootstrap 只传播 β）。本脚本在**同一份长表**（46.build_long，经 65.load_df；人类 G1–G8 终标，
9 judge 主网格，非 ok / CANNOT_ASSESS 丢弃）上并排给出：
  main     复现主口径（应与 46_mixed_effects_g1g8.json primary 逐位一致，作对账）
  pool     (a) 设计矩阵另加标注池固定效应（池 = 标注批次 G1…G8，每批固定 5 人；每个 task 跨多个池，池效应可识别）
  sub      (b1) 适用子集：算子 k 的 GLM 只用 k 的项 + 其母判据的金标准项（M1–M4：同判据族、同一回答；
           M5：同任务、同一回答的全部金标准项），逐算子各拟合一次；AME 在该子集上评估
  subpool  (b1)+(a)
  pair     (b2) 单元内配对差（`formulas.family_paired_diff`；单元 = 判据族 × 回答 × judge，M5 为 任务 × 回答 × judge），
           无模型，×100 记为 pp
  sel      M1 建议的选择效应：母判据子集的金标准一致率 − 全体金标准一致率（pp）
  (c) judge 自身偏差项：只读 98_three_layer_g1g8.json 的 down / down_b4k（F1.1.1 第 4 节，一致率分解第三项扣人类抽样成分），
      不重算。
CI：95% 百分位 task 簇 bootstrap，B = 2000，同一组重抽 task 同时用于全部口径（口径间之差可直接读联合 CI）。
产出：results/analysis/124_review_price_pool.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/124_review_price_pool.py [--b 2000]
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
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, io as libio, stats as S  # noqa: E402

OUT = REPO / "results/analysis/124_review_price_pool.json"
HUMAN_F = REPO / "results/human/rubric_sensitivity_g1g8_final.jsonl"
J46 = REPO / "results/analysis/46_mixed_effects_g1g8.json"
J98 = REPO / "results/analysis/98_three_layer_g1g8.json"
AUTHOR = "develop agent（评审复算 R1–R7）"
MUTS5 = ["M1", "M2", "M3", "M4", "M5"]
SEED = 20260909          # 与 46 同种子
BINOM = sm.families.Binomial()


def load_script(name: str, fname: str):
    sp = importlib.util.spec_from_file_location(name, REPO / "experiments/analysis" / fname)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def design(m46, d: pd.DataFrame, pools: list | None) -> np.ndarray:
    """46.make_design（主效应）+ 可选标注池哑变量（参照池 = pools[0]）。"""
    X = m46.make_design(d, m46.MODELS, False)
    if pools:
        src = d["source"].to_numpy()
        for p in pools[1:]:
            X[f"pool_{p}"] = (src == p).astype(float)
    return np.asarray(X, float)


class Arm:
    """一种口径下的一个 GLM：设计矩阵、反事实矩阵、按 task 的行簇。AME 在本臂原始样本上评估（同 46）。"""

    def __init__(self, m46, d: pd.DataFrame, pools, muts):
        self.y = d["agree"].to_numpy(float)
        self.X = design(m46, d, pools)
        self.cf = {lv: design(m46, d.assign(mutation=lv), pools) for lv in ["base"] + muts}
        self.muts = muts
        self.rows = {t: np.flatnonzero(d["task"].to_numpy() == t) for t in sorted(d["task"].unique())}
        self.n_items = {m: int(d.loc[d["mutation"] == m, "item_id"].nunique()) for m in ["base"] + muts}

    def ame(self, params) -> dict:
        return {m: F.ame_pp(params, self.cf[m], self.cf["base"]) for m in self.muts}

    def fit(self, ii=None):
        y, X = (self.y, self.X) if ii is None else (self.y[ii], self.X[ii])
        return sm.GLM(y, X, family=BINOM).fit(maxiter=200).params

    def idx(self, picked):
        parts = [self.rows[t] for t in picked if t in self.rows]
        return np.concatenate(parts) if parts else np.array([], int)


def unit_keys(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """每行的配对单元：M1–M4 与金标准 = (判据族, 回答档位, judge)；M5 与金标准另一套 = (任务, 回答档位, judge)。"""
    fam = df["family"].astype(str) + "|" + df["variant"] + "|" + df["model"]
    tsk = df["task"].astype(str) + "|" + df["variant"] + "|" + df["model"]
    return fam.to_numpy(object), tsk.to_numpy(object)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    m46 = load_script("m46", "46_mixed_effects.py")
    m65 = load_script("m65", "65_ame_by_subbatch.py")
    _, _, df = m65.load_df(m46, HUMAN_F)
    pools = sorted(df["source"].unique(), key=lambda s: int(s[1:]))
    fam, tsk = unit_keys(df)
    mut = df["mutation"].to_numpy()
    agree = df["agree"].to_numpy(float)
    gold = mut == "base"
    # 母判据金标准行：M1–M4 按判据族单元，M5 按任务单元
    parent = {}
    for m in MUTS5:
        key = tsk if m == "M5" else fam
        need = set(key[mut == m])
        parent[m] = gold & np.isin(key, list(need))
    # 配对差的逐行量（单元在同一 task 内，task 重抽时单元与其参照一起进出，参照均值不变）
    pair_row = {}
    pair_pt = {}
    for m in MUTS5:
        key = tsk if m == "M5" else fam
        r = F.family_paired_diff(agree[mut == m], key[mut == m], agree[gold], key[gold])
        ref = F.pd_free_group_mean(key[gold], agree[gold])
        rm = np.array([ref.get(u, np.nan) for u in key], float)
        v = np.where((mut == m) & np.isfinite(rm), agree - rm, np.nan)
        pair_row[m], pair_pt[m] = v, r
    arms = {"main": Arm(m46, df, None, MUTS5), "pool": Arm(m46, df, pools, MUTS5)}
    for m in MUTS5:
        dsub = df[(mut == m) | parent[m]].reset_index(drop=True)
        arms[f"sub|{m}"] = Arm(m46, dsub, None, [m])
        arms[f"subpool|{m}"] = Arm(m46, dsub, pools, [m])
    task = df["task"].to_numpy()
    rows_all = {t: np.flatnonzero(task == t) for t in sorted(set(task))}

    def stat(picked) -> dict:
        out = {}
        for nm, A in arms.items():
            ii = None if picked is None else A.idx(picked)
            try:
                p = A.fit(ii)
                e = A.ame(p) if np.all(np.isfinite(p)) else {m: np.nan for m in A.muts}
            except Exception:
                e = {m: np.nan for m in A.muts}
            for m, v in e.items():
                out[f"{nm.split('|')[0]}|{m}"] = v
        ii = np.arange(len(df)) if picked is None else np.concatenate([rows_all[t] for t in picked])
        g_all = agree[ii][gold[ii]].mean()
        for m in MUTS5:
            v = pair_row[m][ii]
            out[f"pair|{m}"] = float(np.nanmean(v)) * 100 if np.isfinite(v).any() else np.nan
            pm = parent[m][ii]
            out[f"sel|{m}"] = (agree[ii][pm].mean() - g_all) * 100 if pm.any() else np.nan
            out[f"raw|{m}"] = (agree[ii][mut[ii] == m].mean() - g_all) * 100
        return out

    point = stat(None)
    print(f"[点估计]（{time.time() - t0:.0f}s）" + "  ".join(f"{k} {v:+.2f}" for k, v in point.items()), flush=True)
    keys = list(point)
    tasks = sorted(set(task))
    rng = np.random.default_rng(SEED + 124)
    D = np.full((a.b, len(keys)), np.nan)
    for b in range(a.b):
        picked = [tasks[j] for j in rng.integers(0, len(tasks), len(tasks))]
        s = stat(picked)
        D[b] = [s[k] for k in keys]
        if (b + 1) % 100 == 0:
            print(f"  重抽 {b + 1}/{a.b}（{time.time() - t0:.0f}s）", flush=True)
    res = {}
    for c, k in enumerate(keys):
        lo, hi = S.percentile_ci(D[:, c])
        res[k] = {"est": float(point[k]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(D[~np.isnan(D[:, c]), c]),
                  "n_valid": int(np.isfinite(D[:, c]).sum())}
    # 口径之差（同一组重抽）：新口径 − 主口径
    for nm in ("pool", "sub", "subpool", "pair"):
        for m in MUTS5:
            v = D[:, keys.index(f"{nm}|{m}")] - D[:, keys.index(f"main|{m}")]
            lo, hi = S.percentile_ci(v)
            res[f"d_{nm}|{m}"] = {"est": float(point[f"{nm}|{m}"] - point[f"main|{m}"]), "ci": [lo, hi]}
    # (c) judge 自身偏差项：读 98（不重算）
    j98 = json.loads(J98.read_text("utf-8"))
    own = {f"{k}{tg}|{m}": {"est": j98["stats"][f"{k}{tg}|{m}"]["est"] * 100,
                            "ci": [x * 100 for x in j98["stats"][f"{k}{tg}|{m}"]["ci"]]}
           for k in ("dA", "djudge", "dhnoise", "down") for tg in ("", "_b4k") for m in MUTS5
           if f"{k}{tg}|{m}" in j98["stats"]}
    j46 = json.loads(J46.read_text("utf-8"))
    ref46 = {r["mutation"]: {"est": r["ame_pp"], "ci": r["ame_ci_pp"]} for r in j46["primary"]["mutation_effects"]}
    n = {"rows": int(len(df)), "items": int(df["item_id"].nunique()), "tasks": int(len(tasks)), "pools": pools,
         "items_by_mut": {m: int(df.loc[mut == m, "item_id"].nunique()) for m in ["base"] + MUTS5},
         "parent_gold_items": {m: int(df.loc[parent[m], "item_id"].nunique()) for m in MUTS5},
         "pair": {m: {k: pair_pt[m][k] for k in ("n", "n_units", "n_unmatched")} for m in MUTS5},
         "pair_items_matched": {m: int(df.loc[np.isfinite(pair_row[m]), "item_id"].nunique()) for m in MUTS5},
         "pool_items": {p: int(df.loc[df["source"] == p, "item_id"].nunique()) for p in pools},
         "pool_tasks_per_task": float(df.groupby("task")["source"].nunique().mean()),
         "pool_by_mut_items": df.drop_duplicates("item_id").groupby(["mutation", "source"]).size().unstack(fill_value=0).to_dict("index")}
    out = {"meta": {"script": "experiments/analysis/124_review_price_pool.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": a.b, "seed": SEED + 124, "cluster": "task",
                    "human_file": str(HUMAN_F.relative_to(ROOT)), "panel": "v1.2", "runtime_sec": round(time.time() - t0, 1),
                    "own_source": str(J98.relative_to(ROOT)), "ref46": str(J46.relative_to(ROOT))},
           "n": n, "stats": res, "own": own, "ref46": ref46}
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{out['meta']['runtime_sec']}s）")


if __name__ == "__main__":
    main()
