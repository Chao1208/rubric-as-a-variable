#!/usr/bin/env python3
"""M0 同义改写地板：把净敏感性从「相对重测」升级为「相对同义改写」（openspec 第 10 项）。

问题
----
`37_noise_floor.py` 的净敏感性是

    NetSens_retest(Mk) = D_cross(gold, Mk) − D_self

`D_self` 是**同一判据重复判定**的不一致率（重测地板）。它挡不住一个替代解释：
**M1–M5 的效应可能只是 paraphrase 敏感性**——任何表面改写都会让 judge 改判，
与所违反的设计属性无关（FormatSpread 2310.11324 / JudgeSense 那条线的标准批评）。

本脚本口径
----------
    NetSens_para(Mk) = D_cross(gold, Mk) − D_cross(gold, M0)

M0 = 语义等价改写、不违反任何一条设计原则（`data/mutations_m0.jsonl` 261 条，
展开为 `data/m0_items.jsonl` 282 item，与 gold **共用同一批 response**）。
两个口径**并列报告**，并实测两个地板的大小关系——`D_cross(gold,M0) ≥ D_self`
只是经验预期、不是恒等式（见 `formulas.net_sensitivity_paraphrase` 的 docstring）。

配对单元与 37 完全一致：`(family_id, strength)`，同一单元里同时要有 gold / Mk / M0
三方的 ok 判定才计入。**M5 不在覆盖内**——M5 组内无 gold（`family_id` 为
`<task_id>_grp`），故 37 的净敏感性表本来也只有 M1–M4，本脚本同此。

消融
----
- **A1 去掉 13 条"仅不自然"的 M0 改写**（`mutations_m0.audit.jsonl` 里 `natural=False`
  但五原则全过）。保留它们是保守选择（别扭改写若也让 judge 改判，会抬高地板、压小净效应），
  剔除等于按结果筛样本，两个方向都报出来。
- **A2 只留三方都是 5 次满额判定的单元**（排除覆盖不全导致的分母差异）。

用法
----
    .venv/bin/python experiments/analysis/52_m0_net_sensitivity.py
    .venv/bin/python experiments/analysis/52_m0_net_sensitivity.py --boot 500  # 快跑

撰写者：主agent　时间：2026-09-11 11:20
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import formulas          # noqa: E402
from lib import ids as libids     # noqa: E402
from lib import io as libio       # noqa: E402
from lib import stats as libstats  # noqa: E402

RES = REPO / "results/judge"
ITEMS_META = REPO / "data/items.jsonl"
SUBSET = REPO / "data/noisefloor_items.jsonl"
M0_ITEMS = REPO / "data/m0_items.jsonl"
M0_AUDIT = REPO / "data/mutations_m0.audit.jsonl"
GOLD_ARM = "noisefloor_t0"
M0_ARM = "m0_t0"
OUT_JSON = REPO / "results/analysis/52_m0_net_sensitivity.json"
OUT_MD = REPO / "results/judge/m0_net_sensitivity.md"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
          "Gemini 3.7 Flash"]
MUT = ["M1", "M2", "M3", "M4"]      # M5 组内无 gold，无法配对（与 37 同）
R = 5
SEED = 20260901


def build_units() -> tuple[dict, dict]:
    """`(family_id, strength)` → {variant_type: item_id}，含 M0；并返回 M0 的 natural 标记。"""
    meta = libio.load_items(ITEMS_META)
    units: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in libio.iter_jsonl(SUBSET):
        d = meta[r["item_id"]]
        units[(d["family_id"], d["strength"])][d["variant_type"]] = r["item_id"]
    # M0 项不在 items.jsonl 里（新臂），family/strength 由 item_id 解析
    for r in libio.iter_jsonl(M0_ITEMS):
        iid = r["item_id"]
        units[(libids.family_id_of(iid), libids.variant_of(iid))]["M0"] = iid
    natural = {r["uid"]: bool(r["natural"]) for r in libio.iter_jsonl(M0_AUDIT)}
    return units, natural


def per_unit(units, natural, draws_gold_arm, draws_m0_arm, *,
             only_natural=False, require_full=False, models=None) -> dict:
    """逐 (模型, Mk) 收集单元级的四个量。返回 {model: {mk: [记录, ...]}}。

    `models` 缺省为本脚本的 MODELS（含 v1.2 退出的两个循环 judge）；下游按 grid v1.2
    面板复用时须显式传入，否则地板与主表不是同一面板。"""
    models = MODELS if models is None else models
    out: dict[str, dict[str, list]] = {m: {mk: [] for mk in MUT} for m in models}
    for m in models:
        dg, d0 = draws_gold_arm[m], draws_m0_arm[m]
        for (fam, _st), v in units.items():
            if "gold" not in v or "M0" not in v:
                continue
            if only_natural and not natural.get(libids.criterion_id_of(v["M0"]), True):
                continue
            g, z = dg.get(v["gold"], []), d0.get(v["M0"], [])
            if not g or not z:
                continue
            for mk in MUT:
                if mk not in v:
                    continue
                b = dg.get(v[mk], [])
                if not b:
                    continue
                if require_full and not (len(g) == len(b) == len(z) == R):
                    continue
                ds = formulas.d_self(g, b)
                dc_mut = formulas.d_cross(g, b)
                dc_m0 = formulas.d_cross(g, z)
                if ds is None or dc_mut is None or dc_m0 is None:
                    continue
                out[m][mk].append(dict(family=fam, d_self=ds, d_cross_mut=dc_mut,
                                       d_cross_m0=dc_m0,
                                       net_retest=formulas.net_sensitivity(g, b),
                                       net_para=formulas.net_sensitivity_paraphrase(g, b, z)))
    return out


def agg(recs: list[dict], key: str, b: int, rng) -> dict:
    """族级 cluster bootstrap 均值 + 95% CI。口径与 37 一致（cluster_order='sorted'）。"""
    if not recs:
        return dict(n=0, mean=None, ci_lo=None, ci_hi=None)
    vals = [r[key] for r in recs]
    fams = [r["family"] for r in recs]
    lo, hi = libstats.bootstrap_mean_ci(vals, fams, b=b, rng=rng,
                                        cluster_order="sorted", nan_policy="propagate")
    return dict(n=len(vals), n_family=len(set(fams)), mean=float(np.mean(vals)),
                ci_lo=float(lo), ci_hi=float(hi))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    t0 = time.time()

    units, natural = build_units()
    n_m0_units = sum(1 for v in units.values() if "M0" in v)
    n_triple = sum(1 for v in units.values() if "M0" in v and "gold" in v)
    print(f"配对单元 {len(units)} 个，其中含 M0 {n_m0_units}、同时含 gold+M0 {n_triple}")

    D_gold, D_m0 = {}, {}
    for m in MODELS:
        pg = RES / GOLD_ARM / libids.model_slug(m) / "results.jsonl"
        p0 = RES / M0_ARM / libids.model_slug(m) / "results.jsonl"
        D_gold[m] = libio.draws_by_item(pg) if pg.is_file() else {}
        D_m0[m] = libio.draws_by_item(p0) if p0.is_file() else {}
    cov = {m: (sum(len(v) for v in D_m0[m].values()), len(D_m0[m])) for m in MODELS}
    short = {m: c for m, c in cov.items() if c[0] < n_m0_units * R}
    print(f"M0 臂落盘：{sum(c[0] for c in cov.values()):,} 条 ok 判定 / 应有 "
          f"{n_m0_units * R * len(MODELS):,}")
    if short:
        print(f"⚠ {len(short)} 个模型未满额：" +
              "  ".join(f"{m}:{c[0]}" for m, c in list(short.items())[:5]))

    rng = np.random.default_rng(a.seed)
    res = dict(meta=dict(script="experiments/analysis/52_m0_net_sensitivity.py",
                         section="§4.8 M0 同义改写地板", author="主agent",
                         generated_at=time.strftime("%Y-%m-%d %H:%M"),
                         arms=[GOLD_ARM, M0_ARM], boot=a.boot, seed=a.seed,
                         n_units_total=len(units), n_units_with_m0=n_m0_units,
                         n_units_gold_and_m0=n_triple,
                         m0_coverage={m: c[0] for m, c in cov.items()},
                         mutations_covered=MUT,
                         note=("M5 组内无 gold（family_id 为 <task_id>_grp），无法配对，"
                               "与 37_noise_floor.py 同；M0 覆盖 261/271 gold criterion，"
                               "缺的 10 条主体为引语/数值/公式，无法同义改写")),
               arms={})

    for tag, kw in (("main", {}),
                    ("A1_drop_unnatural", dict(only_natural=True)),
                    ("A2_full_draws_only", dict(require_full=True))):
        pu = per_unit(units, natural, D_gold, D_m0, **kw)
        block = dict(by_model={}, pooled={})
        for m in MODELS:
            block["by_model"][m] = {
                mk: {k: agg(pu[m][mk], k, a.boot, rng)
                     for k in ("d_self", "d_cross_mut", "d_cross_m0",
                               "net_retest", "net_para")}
                for mk in MUT}
        for mk in MUT:                      # 汇总所有模型（族仍作簇）
            allr = [r for m in MODELS for r in pu[m][mk]]
            block["pooled"][mk] = {k: agg(allr, k, a.boot, rng)
                                   for k in ("d_self", "d_cross_mut", "d_cross_m0",
                                             "net_retest", "net_para")}
        res["arms"][tag] = block
        p = block["pooled"]
        print(f"\n[{tag}] 汇总（n=单元×模型）")
        for mk in MUT:
            r, q = p[mk]["net_retest"], p[mk]["net_para"]
            f1, f2 = p[mk]["d_self"], p[mk]["d_cross_m0"]
            if r["mean"] is None:
                print(f"  {mk}: —"); continue
            print(f"  {mk} n={r['n']:>4}  重测口径 {r['mean']:+.2%} "
                  f"[{r['ci_lo']:+.2%},{r['ci_hi']:+.2%}]　"
                  f"改写口径 {q['mean']:+.2%} [{q['ci_lo']:+.2%},{q['ci_hi']:+.2%}]　"
                  f"地板 D_self {f1['mean']:.2%} vs D_cross(gold,M0) {f2['mean']:.2%}")

    # 两地板的大小关系：实测，不假定
    pm = res["arms"]["main"]["pooled"]
    hi = [mk for mk in MUT if pm[mk]["d_cross_m0"]["mean"] is not None
          and pm[mk]["d_cross_m0"]["mean"] > pm[mk]["d_self"]["mean"]]
    res["floor_comparison"] = dict(
        m0_floor_higher_in=hi, n_mutations=len(MUT),
        verdict=("同义改写地板高于重测地板（经验预期成立）" if len(hi) == len(MUT)
                 else f"仅 {len(hi)}/{len(MUT)} 个突变上成立，**不得假定**该大小关系"))
    print(f"\n地板比较：{res['floor_comparison']['verdict']}")

    res["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ {OUT_JSON.relative_to(REPO)}　{res['meta']['runtime_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
