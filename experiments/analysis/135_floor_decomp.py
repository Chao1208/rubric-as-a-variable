#!/usr/bin/env python3
"""数学家复审复算 R12（v0.6 复审 NM1）：σ̂²_η 的地板分解。

撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:30
工单：openspec/changes/paper-rewrite/math-review-r2-recompute.md R12。只用已有数据，不新增判定。

理论（报告第 12.3 节）：d = y − q̂ = (o − q̂) + (y − o)，o = 1{q̂ > ½}。代入式 (3)（`formulas.shared_item_var`，按 judge × 版本
去均值、同项不同 judge 两两相乘、扣人类噪声），由双线性得逐位恒等式（`identifiability.eta_floor_decomposition`）：
    σ̂²_η = floor（样本多数地板 B(a, a) − h̄）+ cross（B(a, b) + B(b, a)）+ cov（B(b, b)：相对样本多数的同错协方差）
floor 与 judge 无关（= 122 的 oracle 面板 σ̂²_η）；cross 为负（分歧项上 judge 站到少数方时 d 朝 q̂ 回落）；
故 σ̂²_η − floor = cross + cov ≈ 0 或 < 0 不说明 judge 没有共有误差。σ²_η = 0 面板（p = q）下三项的期望
（`floor_decomposition_null`，EB 先验）一并报，实测 − 期望 才是相对“没有共享偏差”的超出。
做法：与 122 / 132 同一批行（主网格单次判定、9 judge、m ≥ 2），逐版本 × {全部项, 全票项}：σ̂²_η、floor、cross、cov、
恒等式残差，σ²_η = 0 面板下的 floor0 / cross0 / cov0 / eta0，及 cov − cov0、cross − cross0、σ̂²_η − eta0。
CI：任务簇 bootstrap B = 2000、种子 20261019（同 122/132）；簇全集固定为 data/items.jsonl 的全部 task（n8）。
    α、β 每次重抽内对该版本全部项现拟合（同 131/132）。
产出：results/analysis/135_floor_decomp.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/135_floor_decomp.py [--b 2000]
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
from lib import formulas as F, identifiability as I, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


m122 = _load("m122", "experiments/analysis/122_binarization_floor.py")
m134 = _load("m134", "experiments/analysis/134_coerror_null_sigma0.py")
m98 = m122.m98
OUT = REPO / "results/analysis/135_floor_decomp.json"
AUTHOR = "develop agent（数学家复审复算）"
HV = m122.HV
B, SEED = m122.B, m122.SEED
SUBS = ("all", "unan")
PARTS = ("eta", "floor", "cross", "cov", "resid", "floor0", "cross0", "cov0", "eta0", "dcov", "dcross", "deta")


def make_fn(J: pd.DataFrame, models: list):
    vi = J["version"].map({v: c for c, v in enumerate(HV)}).to_numpy()
    mi = J["model"].map({m: c for c, m in enumerate(models)}).to_numpy()
    items = pd.factorize(J["item_id"])[0]
    y, q, k, m = (J[c].to_numpy(float) for c in ("y", "q", "k", "m"))
    hn = q * (1 - q) / (m - 1)
    unan = I.unanimous_mask(k, m)
    smask = {"all": np.ones(len(J), bool), "unan": unan}
    names = [f"{x}|{s}|{v}" for x in PARTS for s in SUBS for v in HV]

    def fn(idx):
        it = m98.occurrence(idx) * (int(items.max()) + 1) + items[idx]
        o = {}
        for c, v in enumerate(HV):
            sv = vi[idx] == c
            _, first = np.unique(it[sv], return_index=True)
            al, be = F.beta_binomial_fit(k[idx][sv][first].astype(int), m[idx][sv][first].astype(int))
            for s in SUBS:
                msk = sv & smask[s][idx]
                R = idx[msk]
                r = I.eta_floor_decomposition(y[R], q[R], it[msk], mi[R], hn[R])
                _, fi, cnt = np.unique(it[msk], return_index=True, return_counts=True)
                ok = cnt >= 2                                    # 与 shared_item_var 同口径：只用 k_i ≥ 2 的项
                z = I.floor_decomposition_null(k[R][fi][ok], m[R][fi][ok], al, be)
                o |= {f"{x}|{s}|{v}": r[x] for x in ("eta", "floor", "cross", "cov", "resid")}
                o |= {f"{x}|{s}|{v}": z[x] for x in ("floor0", "cross0", "cov0", "eta0")}
                o |= {f"dcov|{s}|{v}": r["cov"] - z["cov0"], f"dcross|{s}|{v}": r["cross"] - z["cross0"],
                      f"deta|{s}|{v}": r["eta"] - z["eta0"]}
        return np.array([o[nm] for nm in names], float)
    return names, fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default=str(OUT))
    arg = ap.parse_args()
    t0 = time.time()
    J, models, hinfo = m122.load()
    names, fn = make_fn(J, models)
    point = dict(zip(names, fn(np.arange(len(J)))))
    uni = m134.task_universe()
    print(f"[装载] {len(J)} 行；点估计 {time.time() - t0:.0f}s；最大恒等式残差 "
          f"{max(abs(point[f'resid|{s}|{v}']) for s in SUBS for v in HV):.1e}；bootstrap B = {arg.b}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"J": J["task"].tolist()}, {"x": ("J", fn)}, b=arg.b,
                                       rng=np.random.default_rng(SEED), universe=uni)["x"]
    res = {}
    for c, nm in enumerate(names):
        lo, hi = S.percentile_ci(dr[:, c])
        res[nm] = {"est": float(point[nm]), "ci": [lo, hi], "p": S.bootstrap_p_two_sided(dr[:, c]),
                   "n_valid": int(np.isfinite(dr[:, c]).sum())}
    R122 = json.loads(m122.OUT.read_text("utf-8"))["stats"]
    R132 = json.loads((REPO / "results/analysis/132_floor_reference_compare.json").read_text("utf-8"))["stats"]
    check = {v: {"eta_122": R122[f"real|all|{v}|eta"]["est"], "eta_135": res[f"eta|all|{v}"]["est"],
                 "oracle_122": R122[f"oracle|all|{v}|eta"]["est"], "floor_135": res[f"floor|all|{v}"]["est"],
                 "eta_ci_132": R132[f"eta|all|{v}"]["ci"], "eta_ci_135": res[f"eta|all|{v}"]["ci"],
                 "eta_unan_132": R132[f"eta|unan|{v}"]["est"], "eta_unan_135": res[f"eta|unan|{v}"]["est"]} for v in HV}
    out = {"meta": {"script": "experiments/analysis/135_floor_decomp.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "B": arg.b, "seed": SEED, "cluster": "task",
                    "universe": "data/items.jsonl 全部 task（排序）", "n_universe": len(uni),
                    "work_order": "openspec/changes/paper-rewrite/math-review-r2-recompute.md R12",
                    "review": "Project/review_reports/2026-10-19_论文v0.6-数学家-复审_v1.json NM1",
                    "models": models, "human_tag": hinfo["tag"], "runtime_sec": round(time.time() - t0, 1)},
           "n": {"rows": len(J), "items_by_version": {v: int(J.loc[J["version"] == v, "item_id"].nunique()) for v in HV}},
           "check_vs_122_132": check, "stats": res}
    libio.atomic_write_json(Path(arg.out), out, indent=1, default=float)
    print(f"[产出] {arg.out}（{time.time() - t0:.0f}s）")
    f = lambda r: f"{r['est'] * 100:+.2f} [{r['ci'][0] * 100:+.2f}, {r['ci'][1] * 100:+.2f}]"
    for s in SUBS:
        for v in HV:
            print(s, v, *(f"{x} {f(res[f'{x}|{s}|{v}'])}" for x in ("eta", "floor", "cross", "cov", "cov0", "dcov", "deta")))


if __name__ == "__main__":
    main()
