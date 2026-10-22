#!/usr/bin/env python3
"""评审复算 R7（白队 M10）：judge 判定的剔除率与人类"无法判定"票的处理。

撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:45
工单：openspec/changes/paper-rewrite/review-r1-recompute.md（R7 剔除率）

judge 侧：主网格（percriterion_cot_zh_v1 / t=0 / k=1）9 个 v1.2 面板 judge 的 results.jsonl。
    · 最终口径（同 46 / 98：同 item 取最后一行）：各版本 × judge 的 非 ok（error / invalid）、CANNOT_ASSESS、保留率
      （`formulas.exclusion_rates`）；分两个分母：全部判定项、带人类标注的分析项（876 + G1–G8）。
    · 历史口径：同 item 曾出现过非 ok 记录、后经重试得到 ok 的条数（说明剔除率低是重试的结果，不是一次成功）。
    · 敏感性："无法判定 / 非 ok 当作与人类不一致"（46.build_long 的 nonok_as_disagree=True）重估各算子 AME 点估计
      （GLM 主规格，不做 bootstrap；剔除行极少，只看点估计是否移动）。
人类侧：876 定版与 G1–G8 合并件（96 主口径）的每项票型：5 票中"无法判定"票数 → 二值票数 m；
    q̂ = 满足票 / m（分母只计二值票）；m = 4 且 2:2 的项无严格多数，按 96 / 98 口径剔除。
产出：results/analysis/125_exclusion_rates.json
用法（工作区根目录）：.venv/bin/python experiments/analysis/125_exclusion_rates.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, grid, ids, io as libio  # noqa: E402

OUT = REPO / "results/analysis/125_exclusion_rates.json"
JUDGE_D = REPO / "results/judge"
H876 = REPO / "results/human/rubric_sensitivity_876_final.jsonl"
HG = REPO / "results/human/rubric_sensitivity_g1g8_final.jsonl"
AUTHOR = "develop agent（评审复算 R1–R7）"
VERS = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]


def load_script(name: str, fname: str):
    sp = importlib.util.spec_from_file_location(name, REPO / "experiments/analysis" / fname)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def human_votes(path: Path) -> dict:
    """每项票型 → 计数：n_ann、n_ca（无法判定票）、m（二值票）、是否 2:2 无严格多数。"""
    rows = list(libio.iter_jsonl(path))
    ca = Counter()
    m_dist, tie, by_v = Counter(), 0, Counter()
    n_votes = n_ca_votes = 0
    for r in rows:
        L = [a["判定"] for a in r["annotations"]]
        k, c = L.count("满足"), L.count("无法判定")
        m = len(L) - c
        n_votes += len(L)
        n_ca_votes += c
        ca[c] += 1
        m_dist[m] += 1
        if c:
            by_v[ids.variant_type_of(r["item_id"])] += 1
        tie += int(m > 0 and 2 * k == m)
    return {"items": len(rows), "votes": n_votes, "ca_votes": n_ca_votes, "ca_vote_rate": n_ca_votes / n_votes,
            "items_by_n_ca": {str(k): v for k, v in sorted(ca.items())}, "m_dist": {str(k): v for k, v in sorted(m_dist.items())},
            "items_tie_no_majority": tie, "items_with_ca_by_version": dict(by_v)}


def main() -> None:
    t0 = time.time()
    models = grid.panel("v1.2")
    hum = {i for p in (H876, HG) for i in (r["item_id"] for r in libio.iter_jsonl(p))}
    final, hist = {}, {}
    for md in models:
        last, ever_bad = {}, Counter()
        for r in libio.iter_jsonl(JUDGE_D / ids.model_slug(md) / "results.jsonl", on_error="skip"):
            if r.get("status") != "ok":
                ever_bad[r["item_id"]] += 1
            last[r["item_id"]] = r
        for scope, keep in (("all", None), ("human", hum)):
            for v in VERS + ["all"]:
                rs = [r for i, r in last.items() if (keep is None or i in keep)
                      and (v == "all" or ids.variant_type_of(i) == v)]
                if rs:
                    final[f"{scope}|{md}|{v}"] = F.exclusion_rates([r["status"] for r in rs], [r.get("verdict") for r in rs])
        hist[md] = {"items_ever_nonok": len(ever_bad), "nonok_records": int(sum(ever_bad.values())),
                    "recovered_ok": int(sum(last[i]["status"] == "ok" for i in ever_bad)),
                    "items_final": len(last)}
    # 面板合并（每版本）
    pan = {}
    for scope in ("all", "human"):
        for v in VERS + ["all"]:
            ks = [final[f"{scope}|{md}|{v}"] for md in models if f"{scope}|{md}|{v}" in final]
            if ks:
                n = sum(k["n"] for k in ks)
                pan[f"{scope}|{v}"] = {"n": n, **{x: sum(k[x] * k["n"] for k in ks) / n for x in ("error", "ca", "kept")},
                                       "n_ca": int(round(sum(k["ca"] * k["n"] for k in ks))),
                                       "n_error": int(round(sum(k["error"] * k["n"] for k in ks)))}
    # 敏感性：非二值判定当作不一致（G1–G8 分析集，46 主规格 GLM 点估计）
    m46 = load_script("m46", "46_mixed_effects.py")
    m46.HUMAN_F = HG
    human, items = m46.load_human(), m46.load_items()
    sens = {}
    for tag, flag in (("drop", False), ("as_disagree", True)):
        df = m46.build_long(human, items, m46.MODELS, nonok_as_disagree=flag)
        X = np.asarray(m46.make_design(df, m46.MODELS, False), float)
        p = sm.GLM(df["agree"].to_numpy(float), X, family=sm.families.Binomial()).fit(maxiter=200).params
        cf = {lv: np.asarray(m46.make_design(df.assign(mutation=lv), m46.MODELS, False), float) for lv in m46.MUTS}
        sens[tag] = {"n_rows": int(len(df)), "n_nonbinary_rows": int(sum(df.attrs.get("nonok", {}).values())),
                     "ame_pp": {m: F.ame_pp(p, cf[m], cf["base"]) for m in m46.MUTS[1:]},
                     "nonbinary_by_mut": {m: int(((df["mutation"] == m) & ~df["verdict"].isin(["MET", "UNMET"])).sum())
                                          for m in m46.MUTS}}
    out = {"meta": {"script": "experiments/analysis/125_exclusion_rates.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "panel": "v1.2", "models": models,
                    "prompt": "percriterion_cot_zh_v1 / t=0 / k=1", "runtime_sec": round(time.time() - t0, 1),
                    "dedup": "同 item 取最后一行（同 46 / 98）"},
           "judge_final": final, "judge_panel": pan, "judge_history": hist,
           "human": {"876": human_votes(H876), "G1-G8": human_votes(HG)}, "sensitivity_m3": sens}
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{out['meta']['runtime_sec']}s）")
    for k in ("human|all", "all|all"):
        print(k, pan[k])
    print(out["human"])
    print({t: s["ame_pp"] for t, s in sens.items()}, {t: s["nonbinary_by_mut"] for t, s in sens.items()})
    print(hist)


if __name__ == "__main__":
    main()
