#!/usr/bin/env python3
"""不变性：V_k、V₀、V_k − V₀（论文 §3.4 新口径 / §4.2 表 2），任务簇 bootstrap。

撰写者：develop agent（主 session）　时间：2026-10-09 16:00
openspec：`openspec/changes/methodology-invariance-fidelity/`（tasks 8）

口径（design.md 第 4 节）
--------------------------
- 单元 u = (family_id, strength)；judge j 在版本 v 上的倾向 p_j(u, v) 由可用判定估计。
  **CANNOT_ASSESS / 解析失败 / 拒答不进入判定流**（`draws_by_item(drop_ca=True)`）。
  旧脚本 86 把 CANNOT_ASSESS 当第三类参与两两比较，故本脚本与 86 的数字可有小差，
  差值单独报出（`vs_86`），不是公式不同。
- V̂_k(u) = `formulas.invariance_violation`：(p_k − p_g)² 的无偏估计，单元上可负，均值不截断。
  适用 M0、M2、M3、M4；**M1 不报不变性**（按构造新增独立检查点、原意已变）。
- V_k − V₀ 只在同一 judge、同一单元同时有 Mk 与 M0 的记录上逐条相减。
- 汇总：(judge × 单元) 记录的均值；区间为**任务簇** cluster bootstrap
  （同一任务下各判据族共用同一条回答；簇 = `ids.task_id_of(family_id)`）。
- 恒等自检：同一组（去 CA 后的）判定上 V̂ ≡ D_cross − D_self、V_k − V₀ ≡ λ，逐条核对。

数据：gold/M1–M4 取 `noisefloor_t0`，M0 取 `m0_t0`（同批 response、k = 5、温度 0）；
单元构造原复用 52 的 `build_units`（与 86 逐位同一批单元）；2026-10-16 起由各臂判定的 item_id 解析（`load_slice`），
`nf_m0` 切片与原口径逐位相同（已核）。

2026-10-16 补三个切片（develop agent（论文缺出处补报告），工单 `openspec/changes/paper-rewrite/evidence-backfill.md`
第 1 节；判定缺口补齐后的三臂；结果由 F2.2 技术版第 8 节读取）：
- `nf_m0`  = 上述原口径（noisefloor_t0 的 gold/M2–M4 × m0_t0 的 M0）；M0 与 gold 来自不同臂，V̂₀ 含少量跨臂漂移（F1.1.1 §1）。
- `stab`   = 只用 stability_t0（gold/M0/M2 同一臂；即 F2.3 的单元），V̂₀ 与 F2.3 逐 judge 的 V 同口径，用来核对。
- `all`    = 三臂合并（同 98.ARMS 的取法，但 stability_t0 的 M0 也纳入）：同一 judge × 项跨臂判定拼接，单元取并集。主口径。
三个切片都剔除 M0 人工认证不通过的 2 条判据（98.M0_CHECK；m0_t0 中命中 0 条，原口径不受影响）。

用法：
    .venv/bin/python experiments/analysis/93_invariance.py
    .venv/bin/python experiments/analysis/93_invariance.py --panel v1.1 --boot 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import formulas          # noqa: E402
from lib import grid as libgrid   # noqa: E402
from lib import ids as libids     # noqa: E402
from lib import io as libio       # noqa: E402
from lib import stats as libstats  # noqa: E402

RES = REPO / "results/judge"
INV = ["M0", "M2", "M3", "M4"]        # 报不变性的算子
SEED = 20261009
#: 臂 → 取用的版本（2026-10-16 加；M1/M5 不报不变性，不取）
ARMS = {"noisefloor_t0": {"gold", "M2", "M3", "M4"}, "stability_t0": {"gold", "M0", "M2"}, "m0_t0": {"M0"}}
SLICES = {"nf_m0": ("noisefloor_t0", "m0_t0"), "stab": ("stability_t0",), "all": tuple(ARMS)}
M0_CHECK = REPO / "data/m0_stab_check_result_1010.json"
F118_JSON = REPO / "results/analysis/118_m0_human.json"


def collect(units, models, D_gold, D_m0) -> list[dict]:
    """→ 记录列表，每条 = (judge, 单元, 算子)：v（V̂_k）、delta（Δ 朴素改判率）、noise（移动噪声）。

    M0 记录另带 `kind="M0"`；Mk 记录若同单元有可用 M0 则附 `v0` 与 `diff = v − v0`。
    """
    recs = []
    for m in models:
        dg, d0 = D_gold[m], D_m0[m]
        for (fam, st), v in units.items():
            g = dg.get(v.get("gold"), [])
            if len(g) < 2:
                continue
            base = dict(model=m, family=fam, strength=st, task=libids.task_id_of(fam))
            z = d0.get(v["M0"], []) if "M0" in v else []
            v0 = formulas.invariance_violation(g, z) if len(z) >= 2 else None
            if v0 is not None:
                recs.append(dict(base, mk="M0", v=v0, delta=formulas.d_cross(g, z),
                                 noise=formulas.shift_noise_var(g, z),
                                 check=v0 - formulas.net_sensitivity(g, z)))
            for mk in INV[1:]:
                b = dg.get(v.get(mk), [])
                vk = formulas.invariance_violation(g, b) if len(b) >= 2 else None
                if vk is None:
                    continue
                r = dict(base, mk=mk, v=vk, delta=formulas.d_cross(g, b),
                         noise=formulas.shift_noise_var(g, b),
                         check=vk - formulas.net_sensitivity(g, b))
                if v0 is not None:
                    r["v0"], r["diff"] = v0, vk - v0
                    r["check_lam"] = r["diff"] - formulas.semantic_following(g, b, z)
                recs.append(r)
    return recs


def agg(recs: list[dict], key: str, b: int, rng) -> dict:
    """任务簇 cluster bootstrap 均值 + 95% CI。"""
    recs = [r for r in recs if r.get(key) is not None]
    if not recs:
        return dict(n=0, mean=None, ci_lo=None, ci_hi=None)
    vals = [r[key] for r in recs]
    tasks = [r["task"] for r in recs]
    lo, hi = libstats.bootstrap_mean_ci(vals, tasks, b=b, rng=rng, cluster_order="sorted")
    return dict(n=len(vals), n_unit=len({(r["family"], r["strength"]) for r in recs}),
                n_task=len(set(tasks)), mean=float(np.mean(vals)),
                ci_lo=float(lo), ci_hi=float(hi))


def fmt(a: dict) -> str:
    if not a["n"]:
        return f"{'—':>30}"
    mark = "*" if a["ci_lo"] > 0 or a["ci_hi"] < 0 else " "
    return f"{a['mean']:>+8.2%}{mark}[{a['ci_lo']:+.2%}, {a['ci_hi']:+.2%}]"


def load_slice(arms: tuple, models: list, fails: set) -> tuple[dict, dict, dict]:
    """臂切片 → (单元 {(family, strength): {版本: item_id}}, 逐 judge 判定 {model: {item_id: [...]}}, 元信息)。

    同一 judge × 项跨臂的判定拼接（同 prompt、同温度、均为独立调用；同 98.load_repeated）；
    版本按 ARMS 取；M0 认证不通过的判据（98.M0_CHECK 同一文件）剔除。单元取各臂项的并集。"""
    D = {m: {} for m in models}
    units: dict = {}
    hit = 0
    for arm in arms:
        for m in models:
            p = RES / arm / libids.model_slug(m) / "results.jsonl"
            for i, dr in libio.draws_by_item(p, drop_ca=True, on_error="skip").items():
                vt = libids.variant_type_of(i)
                if vt not in ARMS[arm]:
                    continue
                if libids.criterion_id_of(i) in fails:
                    hit += 1
                    continue
                D[m].setdefault(i, []).extend(dr)
                units.setdefault((libids.family_id_of(i), libids.variant_of(i)), {})[vt] = i
    info = dict(arms=list(arms), n_units=len(units), m0_fail_hit=hit,
                n_units_by_version={v: sum(v in u for u in units.values()) for v in ["gold"] + INV})
    return units, D, info


def summarize(recs: list[dict], models: list, boot: int, seed: int, verbose: bool = True) -> tuple[dict, dict]:
    """记录 → (按算子的面板汇总, 逐 judge 汇总)；同一 seed 重新起 rng，切片之间可复现。"""
    rng = np.random.default_rng(seed)
    by_mk = {}
    if verbose:
        hdr = (f"  {'臂':<4}{'n':>6}{'单元':>6}{'任务':>6}{'Δ（朴素）':>12}{'噪声':>9}"
               f"{'V_k  95% 任务簇 CI':>34}{'V_k − V₀  95% 任务簇 CI':>36}")
        print(hdr + "\n  " + "-" * 104)
    for mk in INV:
        rs = [r for r in recs if r["mk"] == mk]
        A = {k: agg(rs, k, boot, rng) for k in ("v", "delta", "noise")}
        A["diff"] = agg(rs, "diff", boot, rng) if mk != "M0" else None
        A["v_on_m0_units"] = agg([r for r in rs if "diff" in r], "v", boot, rng) if mk != "M0" else None
        A["v0_on_mk_units"] = agg([dict(r, v0_=r["v0"]) for r in rs if "diff" in r], "v0_", boot, rng) \
            if mk != "M0" else None
        by_mk[mk] = A
        if verbose and A["v"]["n"]:
            d = fmt(A["diff"]) if A["diff"] else f"{'（= V₀ 自身）':>30}"
            print(f"  {mk:<4}{A['v']['n']:>6}{A['v']['n_unit']:>6}{A['v']['n_task']:>6}"
                  f"{A['delta']['mean']:>+12.2%}{A['noise']['mean']:>+9.2%}  {fmt(A['v'])}  {d}")
    by_model = {m: {mk: {k: agg([r for r in recs if r["model"] == m and r["mk"] == mk], k, boot, rng)
                         for k in ("v", "diff")} for mk in INV} for m in models}
    return by_mk, by_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="v1.2", choices=libgrid.PANEL_VERSIONS)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    t0 = time.time()
    models = libgrid.panel(a.panel)
    fails = {k for k, v in json.loads(M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}

    slices, worst_all = {}, 0.0
    for name, arms in SLICES.items():
        units, D, info = load_slice(arms, models, fails)
        recs = collect(units, models, D, D)
        worst = max(abs(r["check"]) for r in recs)
        worst_l = max((abs(r["check_lam"]) for r in recs if "check_lam" in r), default=0.0)
        assert worst < 1e-9 and worst_l < 1e-9, "不变性估计量与旧口径不再恒等，先查 lib.formulas"
        worst_all = max(worst_all, worst, worst_l)
        print(f"\n── 切片 {name}（{' + '.join(arms)}）　单元 {info['n_units']}，记录 {len(recs):,}；"
              f"认证失败剔除 {info['m0_fail_hit']} 个 judge×项；恒等残差 {max(worst, worst_l):.1e}")
        by_mk, by_model = summarize(recs, models, a.boot, a.seed)
        slices[name] = dict(info=info, n_records=len(recs), by_mut=by_mk, by_model=by_model)
    print("  * = 95% 任务簇 CI 不含 0；M1 不报不变性（原意已变）")

    # F2.3 核对：同一 stability_t0 单元上 118 报的量（只读其 json）
    vs118 = None
    if F118_JSON.is_file():
        T = json.loads(F118_JSON.read_text("utf-8"))["stats"]
        vs118 = dict(file=str(F118_JSON.relative_to(REPO)),
                     judge_mean_V=float(np.mean([T[f"j_V|{j}|main"]["est"] for j in range(len(models))])),
                     judge_V={m: T[f"j_V|{j}|main"] for j, m in enumerate(models)},
                     panel_shift_sq=T["p_net|main"],
                     stab_V0=slices["stab"]["by_mut"]["M0"]["v"],
                     note=("F2.3 正文的 V₀ = p_net|main 是面板平均移动的平方 E_u[δ_J(u)²]（先对 9 judge 平均 δ 再平方），"
                           "§3.5 的 V_0 = E_{j,u}[δ_j(u)²]（逐 judge 平方再平均）对应 F2.3 的逐 judge j_V|·|main 的均值"))
        print(f"\nF2.3 核对：stab 切片 V̂₀ = {vs118['stab_V0']['mean']:.2%}；118 逐 judge V 的均值 {vs118['judge_mean_V']:.2%}；"
              f"118 面板移动平方 p_net = {vs118['panel_shift_sq']['est']:.2%}")

    # 与 86（旧口径：CA 计为第三类、族簇）的数值差，只为说明差异来源（对原口径切片 nf_m0）
    vs86 = None
    p86 = REPO / f"results/analysis/86_three_way_{a.panel.replace('.', '')}.json"
    if p86.is_file():
        old, bm = json.loads(p86.read_text()), slices["nf_m0"]["by_mut"]
        vs86 = {"psi_old": old["psi"]["psi"]["mean"], "V0_new": bm["M0"]["v"]["mean"]}
        for mk in INV[1:]:
            if mk in old.get("by_mut", {}):
                vs86[f"lambda_{mk}_old"] = old["by_mut"][mk]["lam"]["mean"]
                vs86[f"diff_{mk}_new"] = bm[mk]["diff"]["mean"]

    out = REPO / f"results/analysis/93_invariance_{a.panel.replace('.', '')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_json(out, dict(
        meta=dict(script="experiments/analysis/93_invariance.py",
                  section="§3.5 不变性 / §4.3（F2.2 技术版第 8 节）", panel=a.panel, models=models,
                  arms=list(ARMS), arm_versions={k: sorted(v) for k, v in ARMS.items()},
                  slices={k: list(v) for k, v in SLICES.items()}, main_slice="all",
                  boot=a.boot, seed=a.seed, cluster="task", ca_policy="drop", operators=INV,
                  m0_check=str(M0_CHECK.relative_to(REPO)), m0_check_fail=sorted(fails),
                  generated_at=time.strftime("%Y-%m-%d %H:%M"),
                  max_identity_residual=worst_all,
                  note=("V̂_k 为 (p_k − p_g)² 的无偏估计（formulas.invariance_violation）、均值不截断；"
                        "V_k − V₀ 逐条相减，只用同一 judge 同时有 Mk 与 M0 的单元；M1 不报不变性；"
                        "顶层 by_mut / by_model = 主切片 all")),
        by_mut=slices["all"]["by_mut"], by_model=slices["all"]["by_model"],
        slices=slices, vs_118=vs118, vs_86=vs86))
    print(f"\n[产出] {out.relative_to(REPO)}　用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
