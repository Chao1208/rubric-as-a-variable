#!/usr/bin/env python
"""面板有效规模：LLM 面板相当于几份独立人类判定，以及坏 rubric 是否压低它。

公式全部来自 `lib/panel.py`（带 39 个单测，含与移植源逐位相等的比对），
本脚本不就地重写任何公式。

回答两个问题：
  1. 9 个全覆盖模型的面板，相当于几份独立人类判定？（ν_MSE / n_eff / 设计效应）
  2. 坏 rubric 会不会降低面板的有效规模？（逐突变臂算 ν_MSE / γ_co）

**三处尚未做，引用数字时必须一起说**：
  - 无 CI（逐臂 n 小，M3 只有 33 项）；
  - 逐臂 item 组成不匹配（base n=316 vs M3 n=33），是非配对比较；
  - 人类一侧的有效规模不在本脚本范围（需要 annotator × item 矩阵，见 59_human_rho.py）。

有限样本校正见 `lib.panel.nu_mse_corrected` 的 docstring：二值下对任意 L 精确，
但前提是 m 名标注员 i.i.d.，而实测 ρ̄ = 0.44–0.64（有效人数 1.4–1.8 而非 5），
故传 m=5 得到的是**校正不足**的版本，raw 与 corrected 必须并列报。

用法：.venv/bin/python experiments/analysis/58_panel_effective_size.py
      （缺省 = 876 定版、面板取"全覆盖模型"，输出与 2026-09-21 版逐行相同，末尾多一段上限）

合并口径（2026-09-23 develop agent（数字冻结）加）：
    --human PATH   换人工终标文件
    --panel LIST   逗号分隔的固定面板；给定时 item 取"面板内每个模型都有可用判定"的交集，
                   而不是按"全覆盖"筛模型 —— 合并口径下个别模型缺 1–3 条判定，按旧规则会把
                   9 模型面板缩成 6 个，与 876 口径不可比。
    --out-json P   逐臂数字落盘（冻结报告取数用）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "repo")
from lib.panel import (design_effect, effective_size, effective_size_limit,  # noqa: E402
                       nu_mse_corrected, panel_metrics)

HUMAN = "results/human/rubric_sensitivity_876_final.jsonl"
JUDGE = "results/judge/*/results.jsonl"
N_RATERS = 5



def load_human(path: str) -> dict:
    """item_id -> (h_met, h_unmet, final_label, mutation, unanimous, n_raters)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        labs = [a["判定"] for a in r["annotations"]]
        p = sum(1 for x in labs if x == "满足") / len(labs)
        out[r["item_id"]] = (p, 1.0 - p, r["final_label"],
                             str(r["mutation"]), r["unanimous"], len(labs))
    return out


def load_judges(pattern: str, keep: set) -> dict:
    """model -> {item_id: 0 (MET) | 1 (UNMET)}，只保留 status=ok 的判定。"""
    out = {}
    for path in sorted(glob.glob(pattern)):
        model, votes = os.path.basename(os.path.dirname(path)), {}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("verdict") in ("MET", "UNMET") \
                    and r["item_id"] in keep:
                votes[r["item_id"]] = 0 if r["verdict"] == "MET" else 1
        out[model] = votes
    return out


def corrected(j_hat: float, e_hat: float, m: int = N_RATERS):
    """薄封装：调 `lib.panel.nu_mse_corrected`，返回本脚本打印需要的三元组。"""
    out = nu_mse_corrected(j_hat, e_hat, m)
    return out["J_true"], out["E_true"], out["nu_corrected"]



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--panel", default=None, help="逗号分隔的固定面板（缺省按全覆盖筛模型）")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()
    hum = load_human(a.human)
    judges = load_judges(JUDGE, set(hum))
    if a.panel:
        full = sorted(a.panel.split(","))
        keep = set.intersection(*[set(judges[m]) for m in full])
        print(f"人工终标 {len(hum)} 项（{a.human}）；固定面板 {len(full)} 模型：{full}")
        print(f"面板内全员有可用判定的交集 {len(keep)} 项，缺判定而剔除 {len(hum) - len(keep)} 项："
              f"{sorted(set(hum) - keep)}")
        hum = {i: v for i, v in hum.items() if i in keep}
        dropped = {m: len(v) for m, v in judges.items() if m not in full}
    else:
        full = sorted(m for m, v in judges.items() if len(v) == len(hum))
        dropped = {m: len(v) for m, v in judges.items() if m not in full}
    ids = sorted(hum)

    if not a.panel:
        print(f"人工终标 {len(ids)} 项；全覆盖模型 {len(full)}/{len(judges)}：{full}")
    print(f"未{'入面板' if a.panel else '全覆盖而排除'}：{dropped}")
    print(f"h_i 取值谱（{N_RATERS} 人 → 只有 {N_RATERS + 1} 档）："
          f"{sorted({v[0] for v in hum.values()})}")

    idx = np.array([[judges[m][i] for i in ids] for m in full], dtype=int)
    h = np.array([[hum[i][0], hum[i][1]] for i in ids], dtype=float)
    gold = np.array([0 if hum[i][2] == "满足" else 1 for i in ids], dtype=int)

    hdr = (f"{'臂':<6}{'n':>5}{'PR':>7}{'J_hat':>8}{'E_hat':>8}{'nu_raw':>8}"
           f"{'E_true':>8}{'nu_corr':>8}{'gamma':>7}{'deff_bin':>9}{'deff_dis':>9}{'n_eff':>7}{'全票':>7}")
    print("\n" + hdr + "\n" + "-" * len(hdr))

    table = {}

    def row(name: str, sub: list) -> None:
        r = panel_metrics(idx[:, sub], h[sub], gold[sub])
        _, e_true, nu_c = corrected(r["J"], r["E"])
        table[name] = {"n": len(sub), "PR": r["PR"], "J_hat": r["J"], "E_hat": r["E"],
                       "nu_MSE_raw": r["nu_MSE"], "E_true": e_true, "nu_MSE_corr": nu_c,
                       "gamma_co": r["gamma_co_all"], "phi_bar": r["phi_bar"],
                       "deff_bin": design_effect(r["k"], r["phi_bar"]),
                       "deff_dis": r["k"] * r["gamma_co_all"], "n_eff": r["n_eff"],
                       "unanimous_share": sum(1 for j in sub if hum[ids[j]][4]) / len(sub)}
        una = sum(1 for j in sub if hum[ids[j]][4]) / len(sub)
        nu_c_s = f"{nu_c:8.3f}" if nu_c is not None else f"{'n/a':>8}"
        print(f"{name:<6}{len(sub):5d}{r['PR']:7.3f}{r['J']:8.4f}{r['E']:8.4f}"
              f"{r['nu_MSE']:8.3f}{e_true:8.4f}{nu_c_s}{r['gamma_co_all']:7.4f}"
              f"{design_effect(r['k'], r['phi_bar']):9.3f}"
              f"{r['k'] * r['gamma_co_all']:9.3f}{r['n_eff']:7.3f}{una:7.1%}")

    for mut in ["base", "M1", "M2", "M3", "M4", "M5"]:
        sub = [j for j, i in enumerate(ids) if hum[i][3] == mut]
        if len(sub) >= 20:
            row(mut, sub)
    row("ALL", list(range(len(ids))))
    row("nonU", [j for j, i in enumerate(ids) if not hum[i][4]])

    phi = table["ALL"]["phi_bar"]
    lim = effective_size_limit(phi)
    scale = {k: effective_size(k, phi) for k in (len(full), 18, 32)}
    print(f"\nALL：φ̄ = {phi:.4f}；n_eff 的 k→∞ 上限 1/φ̄ = {lim:.3f}，"
          f"当前 k={len(full)} 已达上限的 {table['ALL']['n_eff'] / lim:.1%}；"
          f"同 φ̄ 下 k=18 → {scale[18]:.3f}、k=32 → {scale[32]:.3f}")
    if a.out_json:
        with open(a.out_json, "w", encoding="utf-8") as f:
            json.dump({"human_file": a.human, "panel": full, "n_items": len(ids),
                       "excluded_models": dropped, "arms": table,
                       "ALL_limit_1_over_phi": lim,
                       "ALL_n_eff_at_k": {str(k): v for k, v in scale.items()}},
                      f, ensure_ascii=False, indent=1)
        print(f"[产出] {a.out_json}")

    print("\n读法（务必连同上面三处未做一起读）：")
    print("  · J_hat 在各臂间几乎不动，E_hat 动 4 倍以上 ⇒ nu_MSE 的下降来自面板误差，")
    print("    不是来自人类分歧变大（否则 J 会同步涨）。这是逐臂比较成立的前提。")
    print("  · 两个设计效应答的是不同问题，不可混用（前作对四个量的同一条纪律）：")
    print("    deff_bin = 1+(k-1)*phi_bar = k/n_eff，建在**二值误差**上 —— 本文的 pp 口径")
    print("      CI 都是对齐率（二值），故要引的是这一个；把 judge 当独立重复观测会把")
    print("      精度高估约 sqrt(deff_bin) 倍。n_eff 的 k->inf 上限 1/phi_bar，加 judge 买不回来。")
    print("    deff_dis = k*gamma_co，建在**残差分布**上，与 nu_MSE 配套，不要拿它修 pp 的 CI。")
    print("  · nu_corr 在 E_true 接近 0 的臂上不稳定，不要单独引用该格；且它按 m=5 校正，")
    print("    而标注员并非 i.i.d.（实测 rho_bar 0.44-0.64），故为校正不足的版本。")


if __name__ == "__main__":
    main()
