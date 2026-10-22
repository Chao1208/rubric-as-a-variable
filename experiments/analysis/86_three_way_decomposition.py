#!/usr/bin/env python3
"""三分解 θ / ψ / λ：论文 §3.4 式 (1)–(4) 的实测（贡献一的数学基础）。

撰写者：主 session（Ducc）　时间：2026-09-25 14:10

**这个脚本存在的理由**：52 报的是两个"净敏感性"口径（减重测地板 / 减 M0 地板），
它们是两个标量。论文 v0.15 起把同一批数据重新组织成一个**可加记账**：

    Δ_k = θ_k + ψ + λ_k                       （式 (4)）

      θ_k = d_self(gold, Mk)                  抖动：判据一字不动、同一 judge 重复判定
      ψ   = d_cross(gold, M0) − d_self(gold, M0)   过度反应：语义等价改写引发的超额改判
      λ_k = (Δ_k − θ_k) − ψ                   语义跟随：可归因于被违反属性的部分

与 52 的关系 —— **52 的 net_para 不等于 λ**：

    net_para = Δ_k − Δ_0 = λ_k + (θ_k − θ_0)

即 52 少减了一次抖动（θ_0），只在两臂抖动相等时两者一致。本脚本并列报出，
差值 (θ_k − θ_0) 单独成列，便于判断 52 的旧数字偏了多少。

**ψ 不随 k 变化**：它只由 (gold, M0) 这一对决定。故 ψ 按 (模型 × 单元) 汇总一次，
不按 Mk 分组重复报 —— 那样只是把同一批值切成四份子集，会造成"ψ 逐算子不同"的假象。

口径与 52 逐位对齐（不另建一套）：配对单元 = `(family_id, strength)`，gold/Mk 取
`noisefloor_t0` 臂、M0 取 `m0_t0` 臂（同 k=5、同温度 0、同批 response —— 这是
ψ 与 θ 可比的唯一前提）；`build_units` 与 `agg` 直接从 52 import。
**M5 不在覆盖内**：M5 组内无 gold（family_id 为 `<task_id>_grp`），无法一对一配对，
λ 对 M5 无定义（论文 §3.4 已声明）。

面板：默认 grid v1.2 的 9 个全覆盖 judge。`--panel v11` 可切到含循环性的旧面板做对照。

用法：
    .venv/bin/python experiments/analysis/86_three_way_decomposition.py
    .venv/bin/python experiments/analysis/86_three_way_decomposition.py --panel v11
    .venv/bin/python experiments/analysis/86_three_way_decomposition.py --boot 500
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import formulas          # noqa: E402
from lib import ids as libids     # noqa: E402
from lib import io as libio       # noqa: E402

RES = REPO / "results/judge"
GOLD_ARM, M0_ARM = "noisefloor_t0", "m0_t0"
MUT = ["M1", "M2", "M3", "M4"]
R = 5
SEED = 20260925

PANELS = {
    # grid v1.2：剔除两个循环性模型（gpt-5.6-sol 起草判据、Gemini 预筛）后补入两个
    "v12": ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.5", "gpt-6-astra",
            "doubao-seed-2-1-pro-260628", "DeepSeek-V4-Pro", "DeepSeek-V4-Flash",
            "GLM-5.2", "Grok-4.6"],
    # grid v1.1：含循环性的旧面板，仅作对照
    "v11": ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.5", "gpt-5.6-sol",
            "Gemini 3.7 Flash", "DeepSeek-V4-Pro", "DeepSeek-V4-Flash",
            "GLM-5.2", "Grok-4.6"],
}


def load_m52():
    """复用 52 的 `build_units` 与 `agg`：配对口径必须与既有 M0 报告逐位一致。"""
    spec = importlib.util.spec_from_file_location(
        "m52", REPO / "experiments/analysis/52_m0_net_sensitivity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect(units, models, D_gold, D_m0) -> tuple[dict, dict]:
    """→ (per_mk, psi_recs)。

    `per_mk[model][mk]` = [{family, theta_k, delta_k, lam, net_para, gap, resid}, ...]
    `psi_recs[model]`    = [{family, psi, theta0, delta0}, ...]   ψ 与 k 无关，单独一份
    """
    per_mk = {m: {mk: [] for mk in MUT} for m in models}
    psi_recs = {m: [] for m in models}
    for m in models:
        dg, d0 = D_gold[m], D_m0[m]
        for (fam, _st), v in units.items():
            if "gold" not in v or "M0" not in v:
                continue
            g, z = dg.get(v["gold"], []), d0.get(v["M0"], [])
            if not g or not z:
                continue
            psi = formulas.over_reaction(g, z)
            if psi is None:
                continue
            psi_recs[m].append(dict(family=fam, psi=psi,
                                    theta0=formulas.d_self(g, z),
                                    delta0=formulas.d_cross(g, z)))
            for mk in MUT:
                if mk not in v:
                    continue
                b = dg.get(v[mk], [])
                if not b:
                    continue
                d = formulas.three_way_decomposition(g, b, z)
                if d is None:
                    continue
                theta0 = formulas.d_self(g, z)
                per_mk[m][mk].append(dict(
                    family=fam, theta_k=d["theta"], delta_k=d["total"],
                    lam=d["lambda"], resid=d["residual"],
                    net_para=formulas.net_sensitivity_paraphrase(g, b, z),
                    gap=d["theta"] - theta0))
    return per_mk, psi_recs
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="v12", choices=sorted(PANELS))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    m52 = load_m52()
    models = PANELS[a.panel]
    t0 = time.time()

    units, _natural = m52.build_units()
    n_triple = sum(1 for v in units.values() if "M0" in v and "gold" in v)
    print(f"面板 {a.panel}（{len(models)} 模型）　配对单元 {len(units)} 个，"
          f"其中同时含 gold+M0 的 {n_triple} 个")

    D_gold, D_m0 = {}, {}
    for m in models:
        pg = RES / GOLD_ARM / libids.model_slug(m) / "results.jsonl"
        p0 = RES / M0_ARM / libids.model_slug(m) / "results.jsonl"
        if not (pg.is_file() and p0.is_file()):
            print(f"  ⚠ {m} 缺臂数据，跳过"); models = [x for x in models if x != m]; continue
        D_gold[m], D_m0[m] = libio.draws_by_item(pg), libio.draws_by_item(p0)

    per_mk, psi_recs = collect(units, models, D_gold, D_m0)
    rng = np.random.default_rng(a.seed)

    # ---- 恒等式自检：Δ = θ + ψ + λ 必须逐条闭合 ----
    resids = [abs(r["resid"]) for m in models for mk in MUT for r in per_mk[m][mk]]
    print(f"\n恒等式 Δ = θ + ψ + λ 自检：{len(resids):,} 条记录，"
          f"最大残差 {max(resids):.2e}（应为浮点误差量级）")
    assert max(resids) < 1e-9, "三分解恒等式被破坏，先查 formulas.three_way_decomposition"

    # ---- ψ：与 k 无关，单独汇总一次 ----
    all_psi = [r for m in models for r in psi_recs[m]]
    psi_all = m52.agg(all_psi, "psi", a.boot, rng)
    th0 = m52.agg(all_psi, "theta0", a.boot, rng)
    dl0 = m52.agg(all_psi, "delta0", a.boot, rng)
    print(f"\n── 过度反应 ψ（与 k 无关，按 模型×单元 汇总一次）──")
    print(f"  n={psi_all['n']:,}（{psi_all['n_family']} 族）　"
          f"θ₀ = {th0['mean']:+.2%}　Δ₀ = {dl0['mean']:+.2%}")
    print(f"  ψ = {psi_all['mean']:+.2%}　95% 族级 cluster CI "
          f"[{psi_all['ci_lo']:+.2%}, {psi_all['ci_hi']:+.2%}]"
          f"　{'不含 0' if psi_all['ci_lo'] > 0 or psi_all['ci_hi'] < 0 else '含 0'}")

    # ---- θ_k / Δ_k / λ_k：逐算子 ----
    print(f"\n── 逐算子（汇总所有模型，族仍作簇）──")
    hdr = (f"  {'臂':<4}{'n':>6}{'族':>5}{'Δ_k':>9}{'θ_k':>9}{'ψ':>9}{'λ_k':>9}"
           f"{'λ 的 95% CI':>22}{'52 的 net_para':>15}{'θ_k−θ₀':>9}")
    print(hdr + "\n  " + "-" * (len(hdr) - 2))
    pooled = {}
    for mk in MUT:
        recs = [r for m in models for r in per_mk[m][mk]]
        if not recs:
            print(f"  {mk:<4}{'—':>6}"); continue
        A = {k: m52.agg(recs, k, a.boot, rng)
             for k in ("delta_k", "theta_k", "lam", "net_para", "gap")}
        pooled[mk] = A
        lam = A["lam"]
        mark = "*" if (lam["ci_lo"] > 0 or lam["ci_hi"] < 0) else " "
        ci = f"[{lam['ci_lo']:+.2%}, {lam['ci_hi']:+.2%}]"
        print(f"  {mk:<4}{lam['n']:>6}{lam['n_family']:>5}"
              f"{A['delta_k']['mean']:>+9.2%}{A['theta_k']['mean']:>+9.2%}"
              f"{psi_all['mean']:>+9.2%}{lam['mean']:>+9.2%}{mark}"
              f"{ci:>21}{A['net_para']['mean']:>+15.2%}{A['gap']['mean']:>+9.2%}")
    print("  * = λ 的 95% 族级 cluster CI 不含 0")

    out = REPO / f"results/analysis/86_three_way_{a.panel}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_json(out, dict(
        meta=dict(script="experiments/analysis/86_three_way_decomposition.py",
                  section="§3.4 三分解 θ/ψ/λ", panel=a.panel, models=models,
                  arms=[GOLD_ARM, M0_ARM], boot=a.boot, seed=a.seed,
                  generated_at=time.strftime("%Y-%m-%d %H:%M"),
                  n_units_gold_and_m0=n_triple, mutations_covered=MUT,
                  max_identity_residual=max(resids),
                  note=("ψ 与 k 无关故单独汇总；λ 对 M5 无定义（组内无 gold）；"
                        "52 的 net_para = λ + (θ_k − θ₀)，并列报出")),
        psi=dict(psi=psi_all, theta0=th0, delta0=dl0),
        by_mut=pooled,
        by_model={m: {mk: {k: m52.agg(per_mk[m][mk], k, a.boot, rng)
                           for k in ("delta_k", "theta_k", "lam", "net_para", "gap")}
                      for mk in MUT} for m in models},
        psi_by_model={m: m52.agg(psi_recs[m], "psi", a.boot, rng) for m in models},
    ))
    print(f"\n[产出] {out.relative_to(REPO)}　用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
