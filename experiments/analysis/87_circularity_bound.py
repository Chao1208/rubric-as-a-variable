#!/usr/bin/env python3
"""循环性的上界：面板内三个"既造数据又当 judge"的模型，各自的偏袒幅度能有多大。

撰写者：主 session（Ducc）　时间：2026-09-25 16:52

**这个脚本存在的理由**：附录 B.4 原只披露两个循环性模型，2026-09-25 的台账核查
（`Project/qa_reports/2026-09-25_循环性台账核查_v1.html`）在落盘 provenance 里查出
面板内还有两处未披露的循环性，其中一处正是引文 Panickssery et al. (2024) 讲的场景：

    claude-opus-5   写了全部 240 条 strong 档回答 —— 面板共同子集 2,872 项里
                    1,455 项（50.7%）的被判对象是它自己的输出；
                    它还是突变审计（3,776 单元）与 M0 审计（261 单元）的唯一闸门。
    GLM-5.2         是三方候选判据预筛的一票，与被退出的那家权重相同；
                    留一法抽掉它，198 个 consensus 任务里 172 个的判据集合会变。

循环性本身**无法通过换模型消除**（strong 回答只有一个生成者，换掉 judge 也改不了
回答的来源），只能定上界。做法统一为"**差中之差**"：取一个该模型参与过 / 未参与过的
分层变量，算它在两层上的人机一致率之差，再减去其余 8 个 judge 同一差值的均值。
其余 8 个 judge 同样面对这两层，但没参与过任一层的生产，因此它们的差值就是"这两层
本身难度不同"的基线；扣掉它之后剩下的超额部分，才是可归给偏袒的那一份。

三个分层各回答一个问题：

    variant  strong / weak    claude-opus-5 是否偏袒自己写的回答（自我偏好）
    arm      gold / mutated   claude-opus-5 是否偏袒自己放行的突变文本
    origin   consensus/author GLM-5.2 是否偏袒经自己预筛定稿的判据

**这是上界不是点估计**，三条都要这么读：超额差值里仍混着"该模型恰好在某一层更强"
这类与循环性无关的成分，本脚本不做进一步归因。origin 那条还额外弱一层 —— 267 条
author 判据的预勾选默认集同出这三方、266 条逐字采用，故 author 层并非干净对照
（台账 §3.3）；它的样本也只落在 1,113 个 gold 判据项上，因为突变项的 criterion_id
指向突变本身、不在 `rubrics.jsonl` 里，M5 更无单一来源。

口径：面板由 `lib/grid.py` 从 grid_config.yaml 解析（默认 v1.2）；只有 status=ok 且 verdict ∈ {MET, UNMET} 进分析；
CI 为任务级 cluster bootstrap 百分位区间（与 46 号的主口径同为 task 簇）。

2026-10-16 改为 G1–G8 口径（develop agent（论文缺出处补报告），工单
`openspec/changes/paper-rewrite/evidence-backfill.md` 第 2 节）：人类与主网格判定改用 98（F1.1.1）的同一装载函数
`98.load_human` / `98.load_single`（876 旧批 + 96 合并件，无严格多数项剔除；judge 判定去 CANNOT_ASSESS），
一致 = `formulas.majority_agreement`（≡ 1{y = 多数票终标}），超额差 = `formulas.circularity_excess`。
旧口径（876+G1–G4 的 2,875 项文件 `rubric_sensitivity_876g1g4_final.jsonl`）的产出
`87_circularity_bound_v12.json` 原样保留作旧 → 新对照；新产出按人类标注标签命名（如 `87_circularity_bound_g1g8.json`），
由 F1.1.1 技术版附节读取。

用法：
    .venv/bin/python experiments/analysis/87_circularity_bound.py
    .venv/bin/python experiments/analysis/87_circularity_bound.py --panel v1.1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lib import formulas as F            # noqa: E402
from lib import grid as libgrid          # noqa: E402
from lib import io as libio              # noqa: E402

REPO = ROOT
ITEMS_F = REPO / "data/items.jsonl"
RUBRICS_F = REPO / "data/rubrics.jsonl"
OUT = REPO / "results/analysis/87_circularity_bound_{tag}.json"
OUT_LEGACY = REPO / "results/analysis/87_circularity_bound_v12.json"   # 旧 2,875 项口径（2026-09-25），只读

_sp98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(_sp98)
_sp98.loader.exec_module(m98)

SEED = 20260925
BOOT = 2000

# 分层：名称 → (低层, 高层, 被怀疑偏袒"高层"的模型, 一句话说明)
STRATA = {
    "variant": ("weak", "strong", "claude-opus-5",
                "strong 档回答由 claude-opus-5 生成，weak 档由 qwen3.6-35b-a3b 生成"),
    "arm": ("gold", "mutated", "claude-opus-5",
            "突变文本经 claude-opus-5 审计闸门放行，gold 判据未过该闸门"),
    "origin": ("author", "consensus", "GLM-5.2",
               "consensus 判据由三方预筛多数票定出，GLM-5.2 是其中一票"),
}


def load_rows(models: list[str]) -> tuple[list[dict], dict]:
    """一行 = (item, judge)：agree 与三个分层变量。只留面板共同子集（9 个 judge 都有可用判定）的项。

    人类与判定装载与 F1.1.1 同一函数（`98.load_human` / `98.load_single`）。"""
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, hinfo = m98.load_human(m96)
    J, _cov = m98.load_single(H, models)
    J["agree"] = F.majority_agreement(J["y"].to_numpy(), J["q"].to_numpy())
    items = libio.load_items(ITEMS_F, add_strength=False)
    origin = {r["criterion_id"]: r["origin"] for r in libio.iter_jsonl(RUBRICS_F)}

    nmod = J.groupby("item_id")["model"].nunique()
    common = set(nmod.index[nmod == len(models)])
    J = J[J["item_id"].isin(common)].sort_values(["item_id", "model"])
    rows = []
    for r in J.itertuples(index=False):
        cid = items[r.item_id].get("criterion_id") or ""
        rows.append(dict(model=r.model, item_id=r.item_id, task=r.task, agree=int(r.agree),
                         variant=r.variant,
                         arm="gold" if r.version == "gold" else "mutated",
                         # M5 为组级替换、criterion_id 为空，origin 无单一取值 → 该分层排除
                         origin=origin.get(cid) if r.version != "M5" else None))
    info = dict(tag=hinfo["tag"], n_human=hinfo["n"], human_by_src=hinfo["by_src"],
                merged_file=hinfo["merged_file"], n_common=len(common))
    return rows, info


def gap_by_model(rows: list[dict], var: str, lo: str, hi: str,
                 models: list[str], boot: int, rng) -> dict:
    """每个模型在 hi 层与 lo 层上的一致率之差，及"某模型 − 其余模型均值"的超额差。

    bootstrap 按任务重抽，**一次重抽同时用于所有模型**：超额差是模型间的对比，
    分子分母必须落在同一批任务上，否则差值里混进重抽噪声。
    """
    sel = [r for r in rows if r.get(var) in (lo, hi)]
    tasks = sorted({r["task"] for r in sel})
    by_task = {t: [] for t in tasks}
    for r in sel:
        by_task[r["task"]].append(r)

    def gaps(sample_rows) -> dict:
        acc = {m: {lo: [0, 0], hi: [0, 0]} for m in models}
        for r in sample_rows:
            c = acc[r["model"]][r[var]]
            c[0] += r["agree"]; c[1] += 1
        out = {}
        for m in models:
            a, b = acc[m][hi], acc[m][lo]
            out[m] = (a[0] / a[1] - b[0] / b[1]) * 100 if a[1] and b[1] else np.nan
        return out

    point = gaps(sel)
    excess = {m: F.circularity_excess(point, m) for m in models}

    boot_gap = {m: [] for m in models}
    boot_exc = {m: [] for m in models}
    for _ in range(boot):
        pick = rng.integers(0, len(tasks), len(tasks))
        srows = [r for i in pick for r in by_task[tasks[i]]]
        g = gaps(srows)
        for m in models:
            boot_gap[m].append(g[m])
            boot_exc[m].append(F.circularity_excess(g, m))

    def ci(v):
        v = np.asarray(v, float); v = v[~np.isnan(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    n_hi = sum(1 for r in sel if r[var] == hi) // len(models)
    n_lo = sum(1 for r in sel if r[var] == lo) // len(models)
    return dict(
        stratum=var, lo=lo, hi=hi, n_items_lo=n_lo, n_items_hi=n_hi, n_tasks=len(tasks),
        gap_pp={m: dict(mean=point[m], ci=ci(boot_gap[m])) for m in models},
        excess_pp={m: dict(mean=excess[m], ci=ci(boot_exc[m])) for m in models})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="v1.2", choices=libgrid.PANEL_VERSIONS)
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    t0 = time.time()
    models = libgrid.panel(a.panel)
    rng = np.random.default_rng(a.seed)

    rows, linfo = load_rows(models)
    n_items = len(rows) // len(models)
    print(f"面板 {a.panel}（{len(models)} 模型）　人类 {linfo['tag']} {linfo['n_human']} 项　"
          f"共同子集 {n_items} 项，长表 {len(rows)} 行")

    out = {}
    for var, (lo, hi, suspect, why) in STRATA.items():
        r = gap_by_model(rows, var, lo, hi, models, a.boot, rng)
        r["suspect"] = suspect
        r["why"] = why
        out[var] = r
        print(f"\n── 分层 {var}：{hi} vs {lo}　（{hi} {r['n_items_hi']} 项 / "
              f"{lo} {r['n_items_lo']} 项，{r['n_tasks']} 任务）")
        print(f"   {why}")
        print(f"   {'模型':<28}{'一致率差(pp)':>14}{'超额差(pp)':>13}{'超额差 95% CI':>22}")
        for m in models:
            g, e = r["gap_pp"][m], r["excess_pp"][m]
            mark = "  ← 涉事" if m == suspect else ""
            sig = "*" if (e["ci"][0] > 0 or e["ci"][1] < 0) else " "
            print(f"   {m:<28}{g['mean']:>+14.2f}{e['mean']:>+13.2f}{sig}"
                  f"{f'''[{e['ci'][0]:+.2f}, {e['ci'][1]:+.2f}]''':>21}{mark}")
        s = r["excess_pp"][suspect]
        verdict = ("**超出基线，循环性影响非零**" if s["ci"][0] > 0 else
                   "未检出偏袒（CI 含 0 或为负）")
        print(f"   → {suspect} 的超额差 {s['mean']:+.2f} pp "
              f"[{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}]：{verdict}")

    # 旧 → 新对照（旧口径产出只读，不重算）
    legacy = None
    if a.panel == "v1.2" and OUT_LEGACY.is_file():
        old = json.loads(OUT_LEGACY.read_text("utf-8"))
        legacy = dict(file=str(OUT_LEGACY.relative_to(ROOT)), generated_at=old["meta"]["generated_at"],
                      human_file=old["meta"]["human_file"], n_items_common=old["meta"]["n_items_common"],
                      strata={k: dict(n_items_lo=s["n_items_lo"], n_items_hi=s["n_items_hi"], n_tasks=s["n_tasks"],
                                      excess=s["excess_pp"][s["suspect"]]) for k, s in old["strata"].items()})
        print("\n旧 → 新（涉事模型超额差，pp）：")
        for k, s in out.items():
            o, nw = legacy["strata"][k]["excess"], s["excess_pp"][s["suspect"]]
            print(f"   {k:<8}{o['mean']:+.2f} [{o['ci'][0]:+.2f}, {o['ci'][1]:+.2f}] → "
                  f"{nw['mean']:+.2f} [{nw['ci'][0]:+.2f}, {nw['ci'][1]:+.2f}]")
        # 变化归因：新装载限定在旧文件的项上（应逐位复现旧数 → 差异只来自数据范围），以及只用新增项
        old_items = {r["item_id"] for r in libio.iter_jsonl(Path(old["meta"]["human_file"]))}
        legacy["attribution"] = {}
        for nm, sub in (("old_items", [r for r in rows if r["item_id"] in old_items]),
                        ("new_items", [r for r in rows if r["item_id"] not in old_items])):
            rg = np.random.default_rng(a.seed)
            legacy["attribution"][nm] = {"n_items": len(sub) // len(models)} | {
                var: gap_by_model(sub, var, lo, hi, models, a.boot, rg)["excess_pp"][suspect]
                for var, (lo, hi, suspect, _w) in STRATA.items()}
        print("   归因（新装载 × 旧 2,875 项 / × 新增项）：" + "；".join(
            f"{var} {legacy['attribution']['old_items'][var]['mean']:+.2f} / {legacy['attribution']['new_items'][var]['mean']:+.2f}"
            for var in STRATA))

    tag = linfo["tag"] if a.panel == "v1.2" else f"{linfo['tag']}_{a.panel.replace('.', '')}"
    p = Path(str(OUT).format(tag=tag))
    p.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_json(p, dict(
        meta=dict(script="experiments/analysis/87_circularity_bound.py",
                  section="附录 A.4 循环性披露的上界（F1.1.1 技术版附节）", panel=a.panel, models=models,
                  boot=a.boot, seed=a.seed, n_items_common=n_items,
                  generated_at=time.strftime("%Y-%m-%d %H:%M"),
                  human=linfo,
                  loader="98_three_layer.load_human / load_single（与 F1.1.1 同一装载）",
                  design="差中之差：涉事模型的层间一致率差 − 其余模型同一差值的均值（formulas.circularity_excess）",
                  ci="任务级 cluster bootstrap 百分位区间；一次重抽同时用于所有模型",
                  caveats=("这是上界不是点估计，超额差里仍混着与循环性无关的层间能力差异；"
                           "origin 分层为弱对照（author 层的预勾选默认集同出三方预筛，"
                           "267 条中 266 条逐字采用）；origin 分层实际只落在 gold 判据项上 —— "
                           "突变项的 criterion_id 指向突变而非原判据、不在 rubrics.jsonl 内，"
                           "M5 更无单一取值，两者都被排除"),
                  provenance="Project/qa_reports/2026-09-25_循环性台账核查_v1.html"),
        strata=out, legacy=legacy))
    print(f"\n[产出] {p.relative_to(ROOT)}　用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
