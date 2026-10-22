#!/usr/bin/env python3
"""评审复算 R7 小项（v0.4 第 1 轮红队数学 RM-02、RM-08）：合议曲线的代数恒等、仿真覆盖率在偏离设定下并列。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:30
工单：openspec/changes/paper-rewrite/review-r1-recompute.md R7。

RM-02：F1.1.2 图 5(a)/论文图 2(b) 的实测点是“从 9 个 judge 取 K 个的子集平均”的均方差（`formulas.ensemble_mse`）。
    实现：组合数 ≤ 36 时全取，否则固定种子抽 36 个（`100.judge_subsets`），不是“全部子集”。
    对**全部**子集取平均时（9 judge 齐全项、各列按 judge 去均值 d̃）恒有
        mean_S MSE(S) = C + (A − C)/K，A = mean_j mean_i d̃²_ij − h̄，C = mean_{j≠j′} mean_i d̃_ij d̃_ij′ − h̄（= 该表上的 σ̂²_η）
    即实测点落在 σ̂²_η + (σ̂²_ξ + ê_v1)/K 上是代数结果（差别只来自 ddof、缺失 judge 与 36 子集抽样），不是独立验证。
    本脚本在 100 的同一张表（`100.ensemble_table`）上逐版本、逐 K 报：全子集均值、36 子集均值（= 100 的点估计）、恒等式右端、
    100 的四层预测（`formulas.ensemble_mse_pred`，参数取 100 json），以及三者之差。只报点估计（恒等式不需要 CI）。
RM-08：把 F3.4 仿真里基线与“池效应 / 组内共同读偏”“重复子集非随机”等偏离下的 95% CI 覆盖率并列（只读 104 json，不重跑仿真）。
产出：results/analysis/127_review_minor.json
用法：.venv/bin/python experiments/analysis/127_review_minor.py
"""
from __future__ import annotations

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, grid, io as libio  # noqa: E402

OUT = REPO / "results/analysis/127_review_minor.json"
J100 = REPO / "results/analysis/100_four_layer_g1g8.json"
J104 = REPO / "results/analysis/104_identifiability.json"
AUTHOR = "develop agent（评审复算 R1–R7）"
R7TAG = "2026-10-19 评审复算 R7（RM-02 / RM-08）"
#: RM-08 并列的量与情景（104 json sim.scen 的键）
COV_K = ["etaJ", "Jeps", "Jxi", "Jev1", "tot", "Jshare"]
COV_LAB = {"etaJ": "σ²_η", "Jeps": "σ²_ε", "Jxi": "σ²_ξ", "Jev1": "ev1", "tot": "tot", "Jshare": "份额 σ²_η/σ²_ε"}


def load_m(name: str, rel: str):
    import importlib.util
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def rm02() -> dict:
    m100 = load_m("m100", "experiments/analysis/100_four_layer.py")
    m98 = m100.m98
    models = grid.panel(m98.PANEL)
    H, _ = m98.load_human(m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py"))
    J, _ = m98.load_single(H, models)
    E = m100.ensemble_table(J, models)
    St = json.loads(J100.read_text("utf-8"))["stats"]
    nj = len(models)
    out = {}
    for v in m98.HV:
        x = E[E["version"] == v]
        Y = x[[f"y{k}" for k in range(nj)]].to_numpy(float)
        q, m = x["q"].to_numpy(float), x["m"].to_numpy(float)
        hn = q * (1 - q) / (m - 1)
        Yc = Y - (Y - q[:, None]).mean(0)
        D = Yc - q[:, None]
        A = float((D ** 2).mean() - hn.mean())
        C = float(np.mean((D.sum(1) ** 2 - (D ** 2).sum(1)) / (nj * (nj - 1))) - hn.mean())
        rows = []
        for K in m100.KS:
            allS = [list(c) for c in combinations(range(nj), K)]
            full = float(F.ensemble_mse(Yc, q, hn, allS).mean())
            samp = float(F.ensemble_mse(Yc, q, hn, m100.judge_subsets(nj, K)).mean())
            pred = float(F.ensemble_mse_pred(St[f"etaJ|{v}"]["est"], St[f"Jxirs|{v}"]["est"], St[f"Jev1rs|{v}"]["est"], K))
            rows.append({"K": K, "n_subsets_all": len(allS), "n_subsets_used": len(m100.judge_subsets(nj, K)),
                         "full": full, "sampled": samp, "identity": C + (A - C) / K, "pred100": pred,
                         "ens100": St[f"ensM|{v}|{K}"]["est"]})
        out[v] = {"n_items": int(len(x)), "A": A, "C": C, "eta100": St[f"etaJ|{v}"]["est"], "rows": rows,
                  "max_full_minus_identity": max(abs(r["full"] - r["identity"]) for r in rows),
                  "max_sampled_minus_full": max(abs(r["sampled"] - r["full"]) for r in rows),
                  "max_sampled_minus_pred": max(abs(r["sampled"] - r["pred100"]) for r in rows),
                  "max_sampled_minus_ens100": max(abs(r["sampled"] - r["ens100"]) for r in rows)}
    return out


def rm08() -> dict:
    R = json.loads(J104.read_text("utf-8"))
    sc, kw = R["sim"]["scen"], R["sim"]["scen_kw"]
    return {s: {"kw": kw.get(s, {}), "cover": {k: sc[s][k]["cover"] for k in COV_K if k in sc[s]},
                "cover_se": {k: sc[s][k]["cover_se"] for k in COV_K if k in sc[s]},
                "rel_bias": {k: sc[s][k]["bias"] / sc[s][k]["truth"] for k in COV_K if k in sc[s] and sc[s][k]["truth"]},
                "n": sc[s]["etaJ"]["n"]} for s in sc}


def main() -> None:
    t0 = time.time()
    out = {"meta": {"script": "experiments/analysis/127_review_minor.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"),
                    "inputs": [str(J100.relative_to(ROOT)), str(J104.relative_to(ROOT))],
                    "work_order": "openspec/changes/paper-rewrite/review-r1-recompute.md R7（RM-02、RM-08）"},
           "rm02": rm02(), "rm08": rm08()}
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）")


# ================================================================ 报告节（只读本脚本 json）
def load_json() -> dict | None:
    return json.loads(OUT.read_text("utf-8")) if OUT.exists() else None


def tech_rm02(R: dict, m98_) -> str:
    D = R["rm02"]
    table, ul = m98_.table, m98_.ul
    rows = []
    for v, d in D.items():
        for r in d["rows"]:
            if r["K"] in (1, 3, 5, 9):
                rows.append([m98_.VLAB[v] if r["K"] == 1 else "", r["K"], f"{r['n_subsets_used']} / {r['n_subsets_all']}",
                             f"{r['full'] * 100:.4f}", f"{r['identity'] * 100:.4f}", f"{r['sampled'] * 100:.4f}", f"{r['pred100'] * 100:.4f}"])
    mx = lambda k: max(d[k] for d in D.values()) * 100  # noqa: E731
    return ("<h2>10 评审复算 R7（RM-02）：合议曲线吻合是代数恒等</h2>"
            "<p>第 7 节图 (a) 的实测点是子集平均：组合数 ≤ 36 时全取，<b>否则固定种子抽 36 个</b>（<code>judge_subsets</code>），不是“全部子集”。"
            "对全部子集取平均时恒有 mean_S MSE(S) = C + (A − C)/K，A = mean_j mean_i d̃² − h̄、C = mean_(j≠j′) mean_i d̃d̃′ − h̄（即这张表上的 σ̂²_η），"
            "所以实测点落在 σ̂²_η + (σ̂²_ξ + ê_v1)/K 上是代数结果，<b>不检验</b>“独有偏与噪声独立同方差”，也不是共享地板存在的独立证据；"
            "合议地板的直接读数是右图的多数票一致率。产出 <code>results/analysis/127_review_minor.json</code>（点估计，恒等式不需要 CI）。</p>"
            + table(["版本", "K", "子集 实用 / 全部", "全子集均值 ×100", "恒等式右端 ×100", "36 子集均值（图上点）×100", "四层预测（实线）×100"], rows)
            + ul([f"全子集均值与恒等式右端之差最大 {mx('max_full_minus_identity'):.1e} ×10⁻²（浮点误差）；36 子集抽样带来的差最大 {mx('max_sampled_minus_full'):.3f}；"
                  f"图上点与实线之差最大 {mx('max_sampled_minus_pred'):.3f} ×10⁻²，来自缺失 judge（实线参数取全部项、点只用 9 judge 齐全项）与 ddof。",
                  "图注改为“组合数不超过 36 时全取，否则随机抽 36 个”；“实测点落在曲线上”不再作为验证；K &gt; 9 的虚线外推依赖独立同方差假设。"]))


def tech_rm08(R: dict, m98_) -> str:
    D = R["rm08"]
    table, ul = m98_.table, m98_.ul
    order = sorted(D, key=lambda s: s[:2])
    rows = [[s, ", ".join(f"{k}={v}" for k, v in D[s]["kw"].items())] + [f"{D[s]['cover'][k]:.1%}" if k in D[s]["cover"] else "—" for k in COV_K]
            for s in order]
    b = next(s for s in order if s.startswith("S0"))
    s1 = next(s for s in order if s.startswith("S1"))
    s2 = next(s for s in order if s.startswith("S2"))
    s3 = next(s for s in order if s.startswith("S3"))
    return ("<h2>评审复算 R7（RM-08）：覆盖率在偏离设定下并列（2026-10-19）</h2>"
            "<p>第 1 节“合并 10 个配置约 93%”只来自满足 A1–A4 的基线及其规模变体（重复子集随机、人类票条件独立）。本设计有两处偏离："
            "固定 5 人池跨任务交叉（池效应 / 组内共同读偏，任务簇 bootstrap 不重抽批次），以及重复判定子集非随机。"
            "下表把同一仿真里这些情景的 95% CI 覆盖率并列（每格 200 份，MC 标准误约 1.5 pp；只读 104 json，<code>127_review_minor.py</code> 汇总）。</p>"
            + table(["情景", "参数", *[COV_LAB[k] for k in COV_K]], rows)
            + ul([f"σ²_η：基线 {D[b]['cover']['etaJ']:.1%}；批次交叉 + 宽严异质（{s3}）{D[s3]['cover']['etaJ']:.1%}；"
                  f"组内共同读偏（{s2}）{D[s2]['cover']['etaJ']:.1%}——池效应型偏离下覆盖在 85%–95% 之间。",
                  f"重复子集非随机（{s1}）：σ²_η {D[s1]['cover']['etaJ']:.1%}、tot {D[s1]['cover']['tot']:.1%} 不受影响（不借 ev1），"
                  f"但 ev1、σ²_ε、σ²_ξ 的覆盖为 {D[s1]['cover']['Jev1']:.0%} / {D[s1]['cover']['Jeps']:.0%} / {D[s1]['cover']['Jxi']:.0%}（ev1 的偏差一比一转进 σ²_ε、σ²_ξ）。",
                  "论文写法：“在满足 A1–A4 的理想化设定下实际覆盖约 93%”；本设计的池交叉与非随机重复子集下，σ²_η 的仿真覆盖为 85%–95%，"
                  "依赖 ev1 的 σ²_ξ、σ²_ε 接近 0，只作近似读。"]))


def plain_rm08(R: dict) -> str:
    D = R["rm08"]
    s1 = next(s for s in D if s.startswith("S1"))
    s2 = next(s for s in D if s.startswith("S2"))
    return (f"<h2>补充（2026-10-19 评审复算）：区间准不准，要看数据有没有偏离理想设定</h2>"
            f"<p class=\"big\">前面说“名义 95% 的区间实际约 93%”，那是在理想设定下。我们的数据有两处不理想：同一组 5 个人标很多题（组内可能有共同的读法），"
            f"有重跑的题不是随机挑的。仿真里前者让“大家一起偏”的区间实际覆盖降到约 {D[s2]['cover']['etaJ']:.0%}；"
            f"后者不影响“大家一起偏”（{D[s1]['cover']['etaJ']:.0%}），但“各偏各的”那块的区间基本失效（{D[s1]['cover']['Jxi']:.0%}）。"
            f"所以论文里的区间要按“偏窄”读，“各偏各的”只作近似。</p>")


if __name__ == "__main__":
    main()
