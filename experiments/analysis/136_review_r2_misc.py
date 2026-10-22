#!/usr/bin/env python3
"""数学家复审复算 R13（v0.6 复审 NM2 / n2 / n3 / n8）：LP 锐集与放宽集、§4.8 差值拆分、225 项落盘、bootstrap 簇全集。

撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:40
工单：openspec/changes/paper-rewrite/math-review-r2-recompute.md R13。只用已有数据与 json，不新增判定。

    lp   NM2：122 的“真多数”地板与 131 的全票项 mis 上端点，锐识别集（z0：逐 k 容差 1e-4）与逐 k 放宽 1.96·SE 的集合（z196，
         **不是识别集**，含部分抽样误差、未重抽）并列；实测 σ̂²_η 在不在各区间内；超出地板的识别集与“锐集 × bootstrap”外包区间
         （只在 z0 上叠 bootstrap，不在 z196 上叠——后者把抽样误差计入两次）；写法放大 Δ 的同一口径（`excess_diff_bounds`）。
    n2   §4.8：P2 下负向化朴素 −1.52 → 两侧 −0.05 的差拆成“配对口径”（own_one − inc：全配对两遍 vs 第 1 遍）与“抖动差”
         （own_gap = own_two − own_one），同一组重抽（133 的 spec，簇全集固定）各给区间；逐提示 × 算子全表。
    n3   changelog C10 的“重合 225 项”：101.load_stability 的同人重测项（232）∩ 123.load 的三组人覆盖项（232）。
    n8   同一 B、种子、函数给出不同区间的原因：`stats.joint_cluster_bootstrap` 的簇全集 = 同时传入的各表簇标签的并集；
         121（并集 239 个 task）与 133（多一张 126 记录表，并集 240）因此不同。核对：行序打乱不改变区间；簇全集取 239 / 240 分别
         逐位复现 121 / 133。修正：lib 加 `universe` 参数（缺省行为不变，已发表数字可原样复现），新脚本固定为 items.jsonl 的 240 个
         task（`io.task_universe`）。影响：121 / 126 / 118 / 123（多表或子集表，并集 ≠ 240）在固定全集下重抽，报论文引用的量旧 → 新。
产出：results/analysis/136_review_r2_misc.json；`--stage report` 把 F1.1.2 第 12 节 / 人话版发现九、F3.5 第 9 节 / 人话版发现六
追加进报告（读 134 / 135 / 136 的 json）。
用法（工作区根目录）：.venv/bin/python experiments/analysis/136_review_r2_misc.py [--stage compute|report]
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
from lib import grid, identifiability as I, io as libio, stats as S  # noqa: E402


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


RES = REPO / "results/analysis"
OUT = RES / "136_review_r2_misc.json"
AUTHOR = "develop agent（数学家复审复算）"
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]
MK = ["M1", "M2", "M3", "M4"]
UNI = libio.task_universe(REPO / "data/items.jsonl")


def _j(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text("utf-8"))


def _inside(x: float, b) -> bool | None:
    return None if b is None else bool(b[0] <= x <= b[1])


# ================================================================ NM2：LP 锐集 vs 放宽集
def lp_section() -> dict:
    R122, R132, R131 = _j("122_binarization_floor"), _j("132_floor_reference_compare"), _j("131_coerror_reference_adjust")
    TM, S2, S1 = R122["true_majority"], R132["stats"], R131["stats"]
    out = {"floor": {}, "dexcess": {}, "mis_hi": {}}
    for s in ("all", "unan"):
        out["floor"][s] = {}
        for v in HV:
            e = S2[f"eta|{s}|{v}"]
            z0, z1 = TM[v][f"lp_{s}_z0"], TM[v][f"lp_{s}_z196"]
            r = {"eta": e["est"], "eta_ci": e["ci"], "z0": z0, "z196": z1, "feasible_z0": z0 is not None,
                 "inside_z0": _inside(e["est"], z0), "inside_z196": _inside(e["est"], z1),
                 "above_z0": None if z0 is None else bool(e["est"] > z0[1]), "below_z0": None if z0 is None else bool(e["est"] < z0[0])}
            if z0 is not None:
                r |= {"ex_ident_z0": [e["est"] - z0[1], e["est"] - z0[0]],
                      "ex_outer_z0": [e["ci"][0] - z0[1], e["ci"][1] - z0[0]]}          # 锐集 × bootstrap
            if z1 is not None:
                r |= {"ex_set_z196": [e["est"] - z1[1], e["est"] - z1[0]]}                # 放宽集（不叠 bootstrap）
            out["floor"][s][v] = r
        out["dexcess"][s] = {}
        for k in MK:
            d = S2[f"deta|{s}|{k}"]
            zk, zg = TM[k][f"lp_{s}_z0"], TM["gold"][f"lp_{s}_z0"]
            pt = I.excess_diff_bounds(d["est"], d["est"], zk, zg)
            oc = I.excess_diff_bounds(d["ci"][0], d["ci"][1], zk, zg)
            p1 = I.excess_diff_bounds(d["est"], d["est"], TM[k][f"lp_{s}_z196"], TM["gold"][f"lp_{s}_z196"])
            out["dexcess"][s][k] = {"ident_z0": [pt["lo"], pt["hi"]], "outer_z0": [oc["lo"], oc["hi"]], "set_z196": [p1["lo"], p1["hi"]]}
    for v in HV:
        out["mis_hi"][v] = {"z0": (TM[v]["lp_unan_z0"] or [None, None])[1], "z196": (TM[v]["lp_unan_z196"] or [None, None])[1],
                            "ratio_lp_z196": S1[f"ratio_lp|{v}"]}
    return out


# ================================================================ n2：§4.8 差值拆分
def n2_section() -> dict:
    m133 = _load("m133", "experiments/analysis/133_prompt_inc_dejitter.py")
    m121 = m133.m121
    item_ids = [r["item_id"] for r in libio.iter_jsonl(m121.ITEMS)]
    V = {p: {j: m121.load_arm(p, m121.mst.PROMPTS[p], j, item_ids)[0] for j in m121.JUDGES} for p in m121.P}
    fails = m121.m0_fails()
    U0 = m121.unit_table(V, item_ids, fails)
    G, K = m121.table_arrays(U0, V)
    U = U0[m121.finite_rows(G, K)].reset_index(drop=True)
    G, K = m121.table_arrays(U, V)
    UO, AO = m133.own_table(U0, V)
    su, so = m121.spec_units(U, G, K), m133.spec_own(UO, AO)
    pt = dict(zip(su.names, su.fn(np.arange(len(U))))) | dict(zip(so.names, so.fn(np.arange(len(UO)))))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dr = S.joint_cluster_bootstrap({"U": U["task"].tolist(), "O": UO["task"].tolist()}, {"u": ("U", su.fn), "o": ("O", so.fn)},
                                       b=m133.B, rng=np.random.default_rng(m133.SEED), universe=UNI)
    col = {n: dr["u"][:, c] for c, n in enumerate(su.names)} | {n: dr["o"][:, c] for c, n in enumerate(so.names)}
    st133 = _j("133_prompt_inc_dejitter")["stats"]
    rs = lambda est, c: {"est": float(est), "ci": list(S.percentile_ci(c)), "p": S.bootstrap_p_two_sided(c)}
    out, check = {}, {}
    for p in m121.P:
        for k in MK:
            inc, o1, o2 = (f"inc|{p}|panel|{k}", f"own_one|{p}|panel|{k}", f"own_two|{p}|panel|{k}")
            key = f"{p}|{k}"
            out[key] = {"inc": rs(pt[inc], col[inc]), "own_one": rs(pt[o1], col[o1]), "own_two": rs(pt[o2], col[o2]),
                        "pairing": rs(pt[o1] - pt[inc], col[o1] - col[inc]),          # 配对口径：全配对两遍 vs 第 1 遍
                        "jitter": rs(pt[o2] - pt[o1], col[o2] - col[o1]),             # 抖动差 = own_gap
                        "total": rs(pt[o2] - pt[inc], col[o2] - col[inc])}
            check[key] = {x: [st133[n]["ci"], out[key][y]["ci"]] for x, n, y in (("inc", inc, "inc"), ("own_two", o2, "own_two"),
                                                                                  ("own_gap", f"own_gap|{p}|panel|{k}", "jitter"))}
    return {"by": out, "check_vs_133": check, "prompts": m121.PN, "B": m133.B, "seed": m133.SEED,
            "universe_tables": len(set(U["task"]) | set(UO["task"]))}


# ================================================================ n3：重合 225 项
def n3_section() -> dict:
    m101 = _load("m101", "experiments/analysis/101_human_instability.py")
    m123 = _load("m123", "experiments/analysis/123_review_select_pools.py")
    Rt, _, _, _ = m101.load_stability()
    _, _, X3, _, _, _ = m123.load()
    a, b = set(Rt["item_id"]), set(X3["item_id"])
    ab = a & b
    tid = lambda s: {libio_ids().task_id_of(i) for i in s}
    return {"retest_items": len(a), "retest_tasks": len(tid(a)), "three_pool_items": len(b), "three_pool_tasks": len(tid(b)),
            "overlap_items": len(ab), "overlap_tasks": len(tid(ab)), "only_retest": len(a - b), "only_three_pool": len(b - a),
            "source": "101.load_stability 的 Rt.item_id（同人重测对）∩ 123.load 的 X3.item_id（三组人覆盖的 gold 项）"}


def libio_ids():
    from lib import ids
    return ids


# ================================================================ n8：bootstrap 簇全集
N8_DIR = RES / "136_n8"
N8_RUNS = {   # 脚本 → (模块文件, 调用方式)；旧 json 只读，新 json 写到 136_n8/，不覆盖已发表产出
    "121": ("experiments/analysis/121_prompt_robustness.py", "121_prompt_robustness"),
    "126": ("experiments/analysis/126_review_invariance_jitter.py", "126_review_invariance_jitter"),
    "118": ("experiments/analysis/118_m0_human.py", "118_m0_human"),
    "123": ("experiments/analysis/123_review_select_pools.py", "123_review_select_pools"),
}
# 论文正文引用的量（v0.6 §4.3 / §4.7 / §4.8 与图 7、8、9 的出处注释）
CITED = {"121": [f"chg_ex|{p}" for p in ("direct", "intent")] + [f"eta|{p}|all" for p in ("cot", "direct", "intent")]
                + ["pc12|samej", "pc12|samep", "pc12|diff", "pc12|samep-diff", "dagr|intent|gold", "rerun|cot|panel"]
                + [f"inc|{p}|panel|{k}" for p in ("cot", "direct", "intent") for k in MK],
         "126": [f"r5c_two|{k}" for k in MK] + ["h_item", "h_pair", "ratio_item_p9", "ratio_item_p4", "ratio_pair_p9", "ratio_pair_p4"],
         "118": [], "123": ["eta1", "eta2", "eta3", "eta1c", "x23_m_eta1c"]}


def _run_fixed(tag: str) -> Path:
    """在“簇全集固定为 240 个 task”的口径下重跑一个既有脚本的 compute（只替换 `stats.joint_cluster_bootstrap` 的 universe，
    其余逐行不变），产出写到 136_n8/。"""
    rel, stem = N8_RUNS[tag]
    N8_DIR.mkdir(parents=True, exist_ok=True)
    dst = N8_DIR / f"{stem}__universe240.json"
    orig = S.joint_cluster_bootstrap
    S.joint_cluster_bootstrap = lambda *a, **k: orig(*a, **({"universe": UNI} | k))
    argv = sys.argv
    try:
        m = _load(f"n8_{tag}", rel)
        if tag in ("121", "118"):
            m.stage_compute(dst)
        else:
            m.OUT = dst
            sys.argv = [rel]
            m.main()
    finally:
        S.joint_cluster_bootstrap = orig
        sys.argv = argv
    return dst


def _ci_shift(old: dict, new: dict) -> dict:
    """两份 stats 的 CI 端点差：最大 |Δ|、“CI 是否含 0”翻转的量。"""
    d, flips, de = [], [], []
    for k, o in old.items():
        n = new.get(k)
        if isinstance(o, dict) and isinstance(n, dict) and isinstance(o.get("est"), float) and isinstance(n.get("est"), float) \
                and np.isfinite(o["est"]) and np.isfinite(n["est"]):
            de.append(abs(o["est"] - n["est"]))
        n = new.get(k)
        if not (isinstance(o, dict) and isinstance(n, dict) and "ci" in o and "ci" in n):
            continue
        a, b = o["ci"], n["ci"]
        if None in a or None in b or not all(np.isfinite(a + b)):
            continue
        d.append((max(abs(a[0] - b[0]), abs(a[1] - b[1])), k))
        if (a[0] > 0 or a[1] < 0) != (b[0] > 0 or b[1] < 0):
            flips.append({"key": k, "old": a, "new": b, "est": o["est"]})
    d.sort(reverse=True)
    return {"n_compared": len(d), "max_abs": d[0][0] if d else None, "argmax": d[0][1] if d else None,
            "median_abs": float(np.median([x for x, _ in d])) if d else None, "flips_excl0": flips,
            "est_max_abs_diff": float(max(de)) if de else None}


def n8_section() -> dict:
    """原因核对 + 四个既有脚本在固定全集下的旧 → 新。"""
    m133 = _load("m133b", "experiments/analysis/133_prompt_inc_dejitter.py")
    m121 = m133.m121
    item_ids = [r["item_id"] for r in libio.iter_jsonl(m121.ITEMS)]
    V = {p: {j: m121.load_arm(p, m121.mst.PROMPTS[p], j, item_ids)[0] for j in m121.JUDGES} for p in m121.P}
    U0 = m121.unit_table(V, item_ids, m121.m0_fails())
    G, K = m121.table_arrays(U0, V)
    U = U0[m121.finite_rows(G, K)].reset_index(drop=True)
    G, K = m121.table_arrays(U, V)
    su = m121.spec_units(U, G, K)
    ix = su.names.index("inc|intent|panel|M4")
    boot = lambda T, sp, **kw: S.percentile_ci(S.joint_cluster_bootstrap({"U": T["task"].tolist()}, {"u": ("U", sp.fn)}, b=m121.B,
                                                                          rng=np.random.default_rng(m121.SEED), **kw)["u"][:, ix])
    perm = np.random.default_rng(1).permutation(len(U))
    U2 = U.iloc[perm].reset_index(drop=True)
    su2 = m121.spec_units(U2, *m121.table_arrays(U2, V))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cause = {"key": "inc|intent|panel|M4", "tasks_in_121_U": int(U["task"].nunique()),
                 "missing_task": sorted(set(UNI) - set(U["task"])),
                 "ci_121_json": _j("121_prompt_robustness")["stats"]["inc|intent|panel|M4"]["ci"],
                 "ci_133_json": _j("133_prompt_inc_dejitter")["stats"]["inc|intent|panel|M4"]["ci"],
                 "ci_union239": list(boot(U, su)), "ci_universe240": list(boot(U, su, universe=UNI)),
                 "ci_rows_shuffled_union239": list(boot(U2, su2)),
                 "n_task_universe_133": _j("133_prompt_inc_dejitter")["meta"]["n_task_universe"]}
    impact = {}
    for tag, (_, stem) in N8_RUNS.items():
        t0 = time.time()
        new = json.loads(_run_fixed(tag).read_text("utf-8"))
        old = _j(stem)
        so, sn = old["stats"], new["stats"]
        impact[tag] = {"json_old": f"results/analysis/{stem}.json", "json_new": f"results/analysis/136_n8/{stem}__universe240.json",
                       "shift": _ci_shift(so, sn), "cited": {k: {"est_old": so[k]["est"], "est_new": sn[k]["est"], "ci_old": so[k]["ci"],
                                                                 "ci_new": sn[k]["ci"]} for k in CITED[tag] if k in so and k in sn},
                       "runtime_sec": round(time.time() - t0, 1)}
        if tag == "121":
            impact[tag]["holm_old"], impact[tag]["holm_new"] = old.get("holm"), new.get("holm")
        print(f"    [n8] {tag}：{impact[tag]['shift']['n_compared']} 个区间，最大端点变化 {impact[tag]['shift']['max_abs']:.2e}"
              f"（{impact[tag]['shift']['argmax']}），含 0 翻转 {len(impact[tag]['shift']['flips_excl0'])} 个", flush=True)
    return {"cause": cause, "impact": impact, "universe": "data/items.jsonl 全部 task（排序），n = %d" % len(UNI)}


# ================================================================ 报告节（F1.1.2 技术版第 12 节 / 人话版发现九；F3.5 技术版第 9 节 / 人话版发现六）
# 撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:55
# 只读 134 / 135 / 136 的 json；追加到 100 / 100b、121 / 121b 生成的报告（`io.splice_marked`，有标记则原位替换），原报告重新生成后须重跑。
TECH = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-技术版.html"
PLAIN = ROOT / "Project/experiment_reports/2026-10-10-F1.1.2-四层模型-人话版.html"
TECH35 = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-技术版.html"
PLAIN35 = ROOT / "Project/experiment_reports/2026-10-16-F3.5-判定提示稳健性-人话版.html"
TAG = "2026-10-19 数学家复审复算 R11–R13"
MARK = "math-review-r2"
VL = {"gold": "金标准", "M1": "M1 复合化", "M2": "M2 主观化", "M3": "M3 去自包含", "M4": "M4 负向化", "M5": "M5 粗粒化",
      "all": "全部版本合并", "noM1": "去掉复合化的合并", "pool": "全部版本合并"}
ZH = {"gold": "原判据", "M1": "复合化", "M2": "主观化", "M3": "去自包含", "M4": "负向化", "M5": "粗粒化", "all": "合并", "noM1": "去掉复合化"}


def _r(x: dict, k: float = 1, d: int = 2) -> str:
    return f"{x['est'] * k:.{d}f} [{x['ci'][0] * k:.{d}f}, {x['ci'][1] * k:.{d}f}]"


def _s(x: dict, k: float = 100, d: int = 2) -> str:
    return f"{x['est'] * k:+.{d}f} [{x['ci'][0] * k:+.{d}f}, {x['ci'][1] * k:+.{d}f}]"


def _iv(b, k: float = 1, d: int = 2, sign: bool = False) -> str:
    if b is None or b[0] is None or not np.isfinite(b[0]):
        return "不可行"
    f = (lambda v: f"{v * k:+.{d}f}") if sign else (lambda v: f"{v * k:.{d}f}")
    return f"[{f(b[0])}, {f(b[1])}]"


def _gt1(x: dict) -> str:
    return "<b>&gt; 1</b>" if x["ci"][0] > 1 else ("&lt; 1" if x["ci"][1] < 1 else "含 1")


def fig_r2(A: dict, D: dict, m98) -> str:
    """(a) 全票项同错倍数：N1 / N2 / R8 EB / R8 LP 锐集上端；(b) σ²_η = 0 仿真下 N1 与 R8 EB 比值的 95% 范围与实测；
    (c) K 个 judge 多数票与人类多数不一致率（合并），实测 vs σ²_η = 0 面板；(d) 全部项 σ̂²_η 的地板分解。"""
    S1, sim, S3 = A["stats"], A["sim"], D["stats"]
    plt = m98._plt()
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.8))
    vv = HV + ["all", "noM1"]
    yv = np.arange(len(vv))[::-1]
    for o, (x, c, lab) in enumerate((("q", "#e45756", "N1：$\\sigma^2_\\eta$ = 0、p = q"), ("mu", "#f28e2b", "N2：$\\sigma^2_\\eta$ = 0、边际校准"),
                                     ("eb", "#4c78a8", "R8 EB（g 格内恒定）"), ("lp0", "#9d9d9d", "R8 LP 锐集上端"))):
        rs = [S1[f"ratio_{x}|{v}"] for v in vv]
        ok = [i for i, r in enumerate(rs) if np.isfinite(r["est"])]
        m98.errbar(ax[0, 0], yv[ok] + (1.5 - o) * .17, [rs[i] for i in ok], 1, c, "o", lab, 4)
    ax[0, 0].axvline(1, color="#333", lw=.8)
    ax[0, 0].set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax[0, 0].xaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
    ax[0, 0].xaxis.set_minor_locator(NullLocator())
    ax[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax[0, 0].set_yticks(yv, [VL[v] for v in vv], fontsize=8)
    ax[0, 0].set_xlabel("全票项上 judge 两两同错 / 零点（对数轴；95% 任务簇 CI）")
    ax[0, 0].set_title("(a) 同错倍数：四种零点", loc="left")
    ax[0, 0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    for o, (x, c, lab) in enumerate((("q", "#e45756", "N1"), ("eb", "#4c78a8", "R8 EB"))):
        for i, v in enumerate(vv):
            s_ = sim[f"ratio_{x}|{v}"]
            yy = yv[i] + (.5 - o) * .3
            ax[0, 1].plot([s_["q025"], s_["q975"]], [yy, yy], color=c, lw=5, alpha=.35, solid_capstyle="butt",
                          label=f"$\\sigma^2_\\eta$ = 0 仿真的 95% 范围（{lab}）" if i == 0 else None)
            ax[0, 1].plot(s_["mean"], yy, "|", color=c, ms=10, mew=2)
            ax[0, 1].plot(S1[f"ratio_{x}|{v}"]["est"], yy, "o", color=c, ms=5, label=f"实测（{lab}）" if i == 0 else None)
    ax[0, 1].axvline(1, color="#333", lw=.8)
    ax[0, 1].set_yticks(yv, [VL[v] for v in vv], fontsize=8)
    ax[0, 1].set_xlabel(f"同错倍数（{A['meta']['n_sim']} 份 $\\sigma^2_\\eta$ = 0 仿真，同一估计流程）")
    ax[0, 1].set_title("(b) 仿真核对：$\\sigma^2_\\eta$ = 0 时 N1 ≈ 1、R8 EB ≈ 2", loc="left")
    ax[0, 1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    K = [1, 3, 5, 7, 9]
    for s, ls, lab in (("all", "-", "全部项"), ("unan", "--", "全票项")):
        ob = [S1[f"ens_obs|{s}|pool|{k}"] for k in K]
        ax[1, 0].errorbar(K, [100 * (1 - r["est"]) for r in ob], yerr=[[100 * (r["ci"][1] - r["est"]) for r in ob],
                          [100 * (r["est"] - r["ci"][0]) for r in ob]], color="#7a1f22", ls=ls, marker="o", ms=4, capsize=2,
                          label=f"实测（{lab}）")
        for x, c, nm in (("n1", "#e45756", "N1"), ("n2", "#f28e2b", "N2")):
            ax[1, 0].plot([1, 9], [100 * (1 - S1[f"ens_{x}|{s}|pool|{k}"]["est"]) for k in (1, 9)], color=c, ls=ls, marker="s", ms=4,
                          label=f"$\\sigma^2_\\eta$ = 0 面板 {nm}（{lab}）")
    ax[1, 0].set_xticks(K)
    ax[1, 0].set_xlabel("合议 judge 数 K（多数票）")
    ax[1, 0].set_ylabel("与人类样本多数不一致（%）")
    ax[1, 0].set_title("(c) 投票能消掉多少：实测 vs 没有共享偏差的面板", loc="left")
    ax[1, 0].legend(fontsize=7, frameon=False, ncol=2)
    yh = np.arange(len(HV))[::-1]
    g = lambda x, v: S3[f"{x}|all|{v}"]["est"] * 100
    ax[1, 1].barh(yh, [g("floor", v) for v in HV], color="#bbb", height=.6, label="样本多数地板")
    ax[1, 1].barh(yh, [g("cov", v) for v in HV], left=[g("floor", v) for v in HV], color="#e45756", height=.6,
                  label="相对多数的同错协方差")
    ax[1, 1].barh(yh, [g("cross", v) for v in HV], color="#4c78a8", height=.6, label="交叉项（负）")
    ax[1, 1].plot([g("eta", v) for v in HV], yh, "kD", ms=6, label="$\\hat\\sigma^2_\\eta$ = 三项之和")
    ax[1, 1].plot([g("floor", v) + g("cov0", v) for v in HV], yh + .38, "v", color="#7a1f22", ms=6,
                  label="地板 + $\\sigma^2_\\eta$ = 0 面板的同错协方差")
    ax[1, 1].axvline(0, color="#333", lw=.8)
    ax[1, 1].set_yticks(yh, [VL[v] for v in HV], fontsize=8)
    ax[1, 1].set_xlabel("×100（全部项）")
    ax[1, 1].set_title("(d) $\\hat\\sigma^2_\\eta$ 的地板分解", loc="left")
    ax[1, 1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    fig.tight_layout()
    return m98.fig_png(plt, fig)


def tech_section(A: dict, D: dict, C: dict, m98) -> tuple[str, str]:
    """F1.1.2 技术版第 12 节（R11、R12、R13 的 LP 部分与 n3）→ (节 html, 摘要后指引框)。数字全部从 134 / 135 / 136 json 现读。"""
    S1, sim, lp, lb, S3, L = A["stats"], A["sim"], A["lp"], A["lp_bounds"], D["stats"], C["lp"]
    ct, table, ul, figure = m98.ct, m98.table, m98.ul, m98.figure
    vv = HV + ["all", "noM1"]
    nu = lambda v: A["n"]["unan_items"][v] if v in HV else sum(A["n"]["unan_items"][x] for x in A["meta"]["groups"][v])
    sig = lambda key: [VL[v] for v in vv if S1[f"{key}|{v}"]["ci"][0] > (1 if key.startswith("ratio") else 0)]
    rows_sim = [[VL[v], *(f"{sim[f'{x}|{v}']['mean']:.2f} [{sim[f'{x}|{v}']['q025']:.2f}, {sim[f'{x}|{v}']['q975']:.2f}]"
                          for x in ("ratio_indep", "ratio_eb", "ratio_q", "ratio_mu")),
                 f"{sim[f'eta|{v}']['mean'] * 100:.2f} / {sim[f'eta0|{v}']['mean'] * 100:.2f}",
                 f"{sim[f'eta_ex|{v}']['mean'] * 100:+.2f} [{sim[f'eta_ex|{v}']['q025'] * 100:+.2f}, {sim[f'eta_ex|{v}']['q975'] * 100:+.2f}]"]
                for v in vv]
    rows_real = []
    for v in vv:
        l0 = lp[v]["z0"]
        rows_real.append([VL[v], nu(v), f"{S1[f'coerr|{v}']['est'] * 100:.2f}", f"{S1[f'null_q|{v}']['est'] * 100:.2f} / {S1[f'null_mu|{v}']['est'] * 100:.2f}",
                          f"{_r(S1[f'ratio_q|{v}'])}（{_gt1(S1[f'ratio_q|{v}'])}）", f"{_r(S1[f'ratio_mu|{v}'])}（{_gt1(S1[f'ratio_mu|{v}'])}）",
                          _r(S1[f"ratio_eb|{v}"]), _r(S1[f"ratio_lp|{v}"]),
                          (_r(S1[f"ratio_lp0|{v}"]) if np.isfinite(S1[f"ratio_lp0|{v}"]["est"]) else "锐集不可行")
                          + ("" if l0 is None or not l0["excluded"] else f"（不含 {'、'.join(l0['excluded'])}）"),
                          f"{int(S1[f'clip_eb|{v}']['est'])} / {int(S1[f'clip_lp|{v}']['est'])}（重抽最多 {int(S1[f'clip_eb|{v}']['max'])} / {int(S1[f'clip_lp|{v}']['max'])}）"])
    rows_eta = [[VL[v], ct(S1[f"eta|{v}"], sign=False), f"{S1[f'eta0|{v}']['est'] * 100:.2f}", f"<b>{ct(S1[f'eta_ex|{v}'])}</b>",
                 _iv(lb[v]["z0"]["var"], 100) if v in HV else _iv(lp[v]["z0"] and lp[v]["z0"]["eta0"], 100),
                 _iv(lp[v]["z0"] and lp[v]["z0"]["eta_ex_ident"], 100, sign=True), _iv(lp[v]["z0"] and lp[v]["z0"].get("eta_ex_outer"), 100, sign=True),
                 _iv(lp[v]["z196"] and lp[v]["z196"]["eta_ex_ident"], 100, sign=True)] for v in vv]
    rows_lpr = [[VL[v], _iv(lb[v]["z0"]["r2"], 100) if v in HV else _iv(lp[v]["z0"] and lp[v]["z0"]["null_q"], 100),
                 _iv(lp[v]["z0"] and lp[v]["z0"]["ratio_ident"]), _iv(lp[v]["z0"] and lp[v]["z0"].get("ratio_outer")),
                 _iv(lb[v]["z196"]["r2"], 100) if v in HV else _iv(lp[v]["z196"] and lp[v]["z196"]["null_q"], 100),
                 _iv(lp[v]["z196"] and lp[v]["z196"]["ratio_ident"])] for v in vv]
    pv = HV + ["pool"]
    rows_ens = []
    for s in ("all", "unan"):
        for v in pv:
            rows_ens.append([("全部项" if s == "all" else "全票项") if v == "gold" else "", VL[v], int(S1[f"n|{s}|{v}"]["est"]),
                             f"{S1[f'ens_obs|{s}|{v}|1']['est']:.1%} → {S1[f'ens_obs|{s}|{v}|9']['est']:.1%}",
                             _s(S1[f"gain_obs|{s}|{v}"]), _s(S1[f"gain_n1|{s}|{v}"]), _s(S1[f"gain_n2|{s}|{v}"]),
                             f"<b>{_s(S1[f'dgain_n1|{s}|{v}'])}</b>", _s(S1[f"dgain_n2|{s}|{v}"]),
                             f"{S1[f'keep_obs|{s}|{v}']['est']:.0%} / {S1[f'keep_n1|{s}|{v}']['est']:.0%} / {S1[f'keep_n2|{s}|{v}']['est']:.0%}"])
    rows_dec = []
    for s in ("all", "unan"):
        for v in HV:
            g = lambda x: S3[f"{x}|{s}|{v}"]
            rows_dec.append([("全部项" if s == "all" else "全票项") if v == "gold" else "", VL[v], ct(g("eta"), sign=False), ct(g("floor"), sign=False),
                             ct(g("cross")), ct(g("cov"), sign=False), f"{abs(g('resid')['est']):.0e}",
                             f"{g('floor0')['est'] * 100:.2f} / {g('cross0')['est'] * 100:+.2f} / {g('cov0')['est'] * 100:.2f}",
                             f"<b>{ct(g('dcov'))}</b>", ct(g("deta"))])
    F_ = L["floor"]
    rows_nm2 = [[("全部项" if s == "all" else "全票项") if v == "gold" else "", VL[v], f"{F_[s][v]['eta'] * 100:.2f}",
                 _iv(F_[s][v]["z0"], 100), _iv(F_[s][v]["z196"], 100),
                 "不可行" if F_[s][v]["z0"] is None else ("区间内" if F_[s][v]["inside_z0"] else ("<b>高于上端</b>" if F_[s][v]["above_z0"] else "<b>低于下端</b>")),
                 "区间内" if F_[s][v]["inside_z196"] else "区间外",
                 _iv(F_[s][v].get("ex_ident_z0"), 100, sign=True), _iv(F_[s][v].get("ex_outer_z0"), 100, sign=True),
                 _iv(F_[s][v].get("ex_set_z196"), 100, sign=True)] for s in ("all", "unan") for v in HV]
    rows_dx = [[VL[k], *(_iv(L["dexcess"][s][k][x], 100, sign=True) for s in ("all", "unan") for x in ("ident_z0", "outer_z0", "set_z196"))] for k in MK]
    n3 = C["n3"]
    sim_q = [sim[f"ratio_q|{v}"]["mean"] for v in vv]
    sim_eb = [sim[f"ratio_eb|{v}"]["mean"] for v in HV]
    sig_q, sig_mu = sig("ratio_q"), sig("ratio_mu")
    sig_ex = sig("eta_ex")
    dsig = [VL[v] for v in HV if S3[f"dcov|all|{v}"]["ci"][0] > 0]
    gp, gu = S1["dgain_n1|all|pool"], S1["dgain_n1|unan|pool"]
    T = ["<h2>12 数学家复审复算 R11–R13（v0.6 复审 NB1、NM1、NM2）：“没有共享偏差”的正确零点</h2>",
         "<h3>12.1 理论：全票项上 σ²_η = 0 的面板也有正的 σ̂²_η 与同错</h3>",
         "<p>第 9、11 节把人类全票项（m = 5 且 5:0 / 0:5）当作“参照没有抽样误差”的项：这些项上 q̂ ∈ {0, 1}，扣除项 h = q̂(1−q̂)/(m−1) = 0。"
         "但全票项是<b>按 q̂ 选出的</b>：给定 5:0，人类总体倾向 q 仍有后验离散，r = q̂ − q ≠ 0，且 r 对同一项的所有 judge 相同。"
         "取“没有共享偏差”的面板 p_ij = q_i + μ_j + ξ_ij（ξ 跨 judge 独立，σ²_η = 0；给定项时各 judge 判定条件独立、与人类票独立），"
         "d_ij = y_ij − q̂_i 的条件均值为 μ_j − r_i + ξ_ij，按 judge 去均值后不同 judge 的乘积期望为 (r_i − r̄)² 的项均，故</p>"
         "<p style='margin-left:2em'>E[σ̂²_η | 选出的项] ≈ mean_i(E[r²|k_i] − h_i) − (mean_i E[r|k_i])²　（<code>identifiability.sigma0_eta_null</code>）</p>"
         "<p>不选题时 Σ_k P(k)(E[r²|k] − h_k) = 0、Σ_k P(k)E[r|k] = 0（扣除项无偏，零点为 0，单测按 Beta-二项边际精确核对）；"
         "在全票项上 h = 0 而 E[r²|全票] &gt; 0，这块整块进入 σ̂²_η。同理，judge 与样本多数相反的条件概率为 u = |o − q|（o = 样本多数），"
         "给定 q 两 judge 独立，故</p>"
         "<p style='margin-left:2em'>N1（p_j = q）：E[同错 | 全票] = mean_i E[u²|k_i]（全票项上 u = |r|，与上式第一项相同）<br>"
         "N2（p_j = q + μ_j，μ_j 按 judge 边际校准）：E[c_a c_b | k] = u2 − s(μ_a + μ_b)·u1 + μ_aμ_b，s = 2o − 1（<code>sigma0_coerror_null</code>、<code>shift_calibrate</code>）</p>"
         "<p>两 judge 同格时 N2 = f_a f_b + (mean u2 − ū²)：原“独立出错”的边际积再加上 u 在项间与后验内的离散。"
         "R8 的零模型（第 11 节，judge 相对<b>真多数</b>的错误率 g 在格内恒定）等价于 u 只取 0/1（judge 只看 1{q &gt; ½}），"
         "漏掉了全票项内 q 的连续离散——它不含 p_j = q 的面板。EB 下 E[r²|k]、E[u²|k] 用 Beta 后验矩（<code>posterior_ref_moments</code>），"
         "LP 下在与票数分布相容的倾向分布上求 E[u²|全票] 与 Var(r|全票) 的上下确界（<code>sigma0_unan_bounds</code>）。"
         "“投票消不掉”的直接对照：σ²_η = 0 面板上 K 个 judge 的多数票与人类样本多数的一致率（<code>sigma0_majority_agreement</code>：N1 为 Beta-二项闭式，"
         "N2 为 Poisson-二项对后验求积）。</p>",
         figure(fig_r2(A, D, m98), "(a) 全票项同错倍数在四种零点下（红 = N1、橙 = N2、蓝 = 第 11 节 R8 EB、灰 = R8 LP 锐集上端）；"
                "(b) 在 σ²_η = 0 面板仿真（与实测同项、同票数、同 judge 缺失结构、EB 先验）上跑同一估计流程：N1 比值（红带）以 1 为中心，"
                "R8 EB 比值（蓝带）约为 2，圆点为实测；(c) K 个 judge 多数票与人类多数的不一致率（合并），深红为实测，红 / 橙为 σ²_η = 0 面板的预期；"
                "(d) 全部项 σ̂²_η = 样本多数地板（灰）+ 相对多数的同错协方差（红）+ 交叉项（蓝，负），菱形为三项之和，倒三角为地板 + σ²_η = 0 面板的同错协方差。"),
         "<h3>12.2 仿真核对：新零点下比值 ≈ 1，R8 EB 零点下 ≈ 2</h3>",
         f"<p>做法：逐版本用实测的项、票数 m、judge 缺失结构与该版本的 EB 先验（α、β，第 11 节同式）生成 σ²_η = 0 面板（q ~ Beta(α, β)、k ~ Binom(m, q)、"
         f"y ~ Bern(q)），{A['meta']['n_sim']} 份，每份跑与实测完全相同的估计流程（先验在仿真数据上重拟合，种子 {A['meta']['sim_seed']}）。下表为仿真均值与 2.5% / 97.5% 分位。</p>",
         table(["版本", "原比值（第 9 节口径）", "R8 EB 比值（第 11 节）", "N1 比值（新）", "N2 比值（新）", "全票项 σ̂²_η / 零点（×10⁻²）",
                "σ̂²_η − 零点（×10⁻²）"], rows_sim),
         ul([f"N1 比值的仿真均值 {min(sim_q):.2f}–{max(sim_q):.2f}，N2 同样以 1 为中心；全票项 σ̂²_η − 零点的仿真均值在 0 附近：<b>新零点通过仿真核对</b>。",
             f"同一 σ²_η = 0 面板在 R8 EB 零点下的比值为 {min(sim_eb):.2f}–{max(sim_eb):.2f}（审稿人点估计 1.96–2.32），原比值 "
             f"{min(sim[f'ratio_indep|{v}']['mean'] for v in HV):.1f}–{max(sim[f'ratio_indep|{v}']['mean'] for v in HV):.1f}：<b>审稿人“R8 EB 零点下约 2”得到复现</b>，"
             "第 11 节的 EB 比值 “约 4 倍”中约一半是零点本身的偏差，不是 judge 的共同误差。"]),
         "<h3>12.3 实测：相对 σ²_η = 0 零点的同错倍数与全票项 σ̂²_η 超出</h3>",
         f"<p>与第 9、11 节同一批行；CI 为任务簇 bootstrap B = {A['meta']['B']}、种子 {A['meta']['seed']}，簇全集固定为 items.jsonl 的 {A['meta']['n_universe']} 个 task"
         "（n8，见 F3.5 第 9 节；本表簇集即这 240 个，与缺省口径逐位相同：原比值、EB、LP z196 的点估计与 CI 与第 11 节逐位一致，json check_vs_131）。"
         "“去掉复合化的合并”回应 n10。R8 列的截断格数为 g &lt; 0 被截到 0 的 judge × 版本格（n1），括号内为 2000 次重抽中的最大值。</p>",
         table(["版本", "全票项数", "同错（×10⁻²）", "零点 N1 / N2（×10⁻²）", "N1 倍数", "N2 倍数", "R8 EB（第 11 节）", "R8 LP z196（第 11 节）",
                "R8 LP 锐集 z0", "R8 截断格 EB / LP"], rows_real),
         table(["版本", "全票项 σ̂²_η", "EB 零点", "超出 EB 零点", "LP 锐集零点", "超出：锐识别集", "超出：锐集 × bootstrap", "超出：放宽集（z196）"], rows_eta),
         ul([f"相对 σ²_η = 0 零点，CI 下限 &gt; 1 的：N1 {'、'.join(sig_q) or '无'}；N2 {'、'.join(sig_mu) or '无'}。逐版本只有复合化显著；"
             f"合并 {_r(S1['ratio_q|all'])}，去掉复合化后 {_r(S1['ratio_q|noM1'])}（N2 {_r(S1['ratio_mu|noM1'])}）。"
             f"金标准 {_r(S1['ratio_q|gold'])}、负向化 {_r(S1['ratio_q|M4'])}。",
             f"全票项 σ̂²_η 超出 EB 零点显著 &gt; 0 的：{'、'.join(sig_ex) or '无'}（复合化 {ct(S1['eta_ex|M1'])}，合并 {ct(S1['eta_ex|all'])}，"
             f"去掉复合化 {ct(S1['eta_ex|noM1'])}）；第 11 节“全票项上六个版本都超出 EB 地板”改读：超出的 EB 地板不是 σ²_η = 0 的零点。",
             f"R8 LP（第 11 节 1.5 倍）与 N1 不是同一零点：R8 用 mis 的上端点、g 格内恒定，N1 用 E[u²|全票]。第 11 节 LP 截断格（n1）点估计合并 "
             f"{int(S1['clip_lp|all']['est'])} 格（负向化 {int(S1['clip_lp|M4']['est'])}），重抽中最多 {int(S1['clip_lp|all']['max'])} 格；N2 校准无不可行格。"]),
         "<h3>12.4 “投票消不掉”的直接证据：K = 1 → 9 的多数票一致率</h3>",
         "<p>9 judge 齐全、m ≥ 2 的项（与第 8 节合议同一张表，K = 1…9 的子集同 100 <code>judge_subsets</code>，实测值与 100 json 的 ensA 逐位相同）。"
         "一致率 = K 个 judge 的多数票与人类 5 票多数相同的比例；σ²_η = 0 面板的预期在同一批项上逐项计算后平均（先验同版本现拟合）；合并为各版本项数加权。"
         "“剩余错误份额”= (1 − A₉)/(1 − A₁)：投票后还剩多少不一致。</p>",
         table(["项集", "版本", "项数", "实测 A₁ → A₉", "实测提升（pp）", "σ²_η = 0 预期提升 N1", "N2", "实测 − N1", "实测 − N2", "剩余错误份额 实测 / N1 / N2"], rows_ens),
         ul([f"合并：全部项上 9 票多数只把一致率提高 {_s(S1['gain_obs|all|pool'])} 个百分点，没有共享偏差的面板应提高 {_s(S1['gain_n1|all|pool'])}，差 {_s(gp)}；"
             f"全票项上 {_s(S1['gain_obs|unan|pool'])} vs {_s(S1['gain_n1|unan|pool'])}，差 {_s(gu)}。",
             f"剩余错误份额：σ²_η = 0 面板投票后全部项剩 {S1['keep_n1|all|pool']['est']:.0%}、全票项剩 {S1['keep_n1|unan|pool']['est']:.0%}"
             f"（全票项上消掉八成以上，与审稿人一致）；实测剩 {S1['keep_obs|all|pool']['est']:.0%} 与 {S1['keep_obs|unan|pool']['est']:.0%}。",
             f"仿真核对：σ²_η = 0 面板上 实测 − N1 的仿真均值 {sim['dgain_n1|all|pool']['mean'] * 100:+.2f}（全部项）/ {sim['dgain_n1|unan|pool']['mean'] * 100:+.2f}（全票项）pp，零点无偏。"
             "这一读数不依赖 g 恒定的假设、也不依赖同错比值的分母；逐版本 实测 − N1 显著为负的：全部项 "
             + ("、".join(VL[v] for v in HV if S1[f"dgain_n1|all|{v}"]["ci"][1] < 0) or "无") + "；全票项 "
             + ("、".join(VL[v] for v in HV if S1[f"dgain_n1|unan|{v}"]["ci"][1] < 0) or "无") + "。"]),
         "<h3>12.5 R12（NM1）：σ̂²_η 的地板分解</h3>",
         "<p>d = y − q̂ = a + b，a = o − q̂（同项所有 judge 相同），b = y − o ∈ {−1, 0, 1}。式 (3) 是 d 的双线性形式 B(d, d) − h̄（按 judge 去均值、同项不同 judge 两两相乘），"
         "故逐位有 σ̂²_η = [B(a, a) − h̄] + [B(a, b) + B(b, a)] + B(b, b) = 样本多数地板 + 交叉项 + 相对多数的同错协方差"
         "（<code>identifiability.eta_floor_decomposition</code>；恒等式残差见表）。σ²_η = 0 面板（p = q）下三项的期望由 EB 后验给出"
         "（<code>floor_decomposition_null</code>：cross₀ = 2 Cov(a, E[q|k] − o)，cov₀ = E[(q − o)²] − (E[q − o])²），三者之和即 12.1 的零点（全部项上 ≈ 0）。"
         f"产出 <code>135_floor_decomp.json</code>（{D['meta']['generated_at']}，B = {D['meta']['B']}，同一簇全集）。</p>",
         table(["项集", "版本", "σ̂²_η", "样本多数地板", "交叉项", "同错协方差", "|残差|", "σ²_η = 0 期望：地板 / 交叉 / 同错协方差",
                "同错协方差 − σ²_η = 0 期望", "σ̂²_η − σ²_η = 0 期望"], rows_dec),
         ul([f"交叉项 CI 上限 &lt; 0 的版本：{'、'.join(VL[v] for v in HV if S3[f'cross|all|{v}']['ci'][1] < 0)}（分歧项上 judge 站到少数方时 d 朝 q̂ 回落），所以 σ̂²_η − 样本多数地板 = 交叉项 + 同错协方差 ≈ 0 或 &lt; 0 "
             "<b>不说明</b> judge 没有共有误差；第 11 节“显著低于地板”只是交叉项的绝对值大于同错协方差。",
             f"相对多数的同错协方差超出 σ²_η = 0 面板期望显著 &gt; 0 的：{'、'.join(dsig) or '无'}；全票项上 a ≡ 0，地板与交叉项为 0，同错协方差 = σ̂²_η，"
             "其超出与 12.3 的“超出 EB 零点”相同。",
             f"全部项上 σ²_η = 0 面板的 σ̂²_η 期望约为 0（扣除项无偏，{min(S3[f'eta0|all|{v}']['est'] for v in HV) * 100:+.3f}–{max(S3[f'eta0|all|{v}']['est'] for v in HV) * 100:+.3f} ×10⁻²），"
             f"实测 σ̂²_η 显著超出它的：{'、'.join(VL[v] for v in HV if S3[f'deta|all|{v}']['ci'][0] > 0) or '无'}；"
             "第 9、11 节的“地板”回答的是另一个问题"
             "（二值输出相对比例参照的定义性部分），不是“没有共享偏差”的零点。"]),
         "<h3>12.6 R13（NM2）：LP 锐识别集与放宽集</h3>",
         "<p>122 / 131 / 132 的 LP 区间（第 9、11 节，lp_*_z196）把每个 k 的频率放宽 ±1.96·SE 后求解、且不重抽——<b>它不是识别集</b>，"
         "含一部分抽样误差；锐识别集是逐 k 容差 1e-4 的 lp_*_z0（观测票数分布须恰为某个二项混合，抽样误差可使之不可行）。"
         "外包区间只在锐集上叠 bootstrap（[CI_lo − 上端, CI_hi − 下端]）；在放宽集上再叠 bootstrap 会把抽样误差计入两次，不报。</p>",
         table(["项集", "版本", "实测 σ̂²_η", "真多数地板锐集 z0", "放宽集 z196", "实测相对锐集", "相对放宽集", "超出：锐识别集",
                "超出：锐集 × bootstrap", "超出：放宽集"], rows_nm2),
         table(["算子", "全部项 Δ 超出：锐集", "锐集 × bootstrap", "放宽集", "全票项 Δ 超出：锐集", "锐集 × bootstrap", "放宽集"], rows_dx),
         table(["版本", "N1 零点锐集 z0（×10⁻²）", "同错倍数：锐识别集", "锐集 × bootstrap", "N1 零点放宽集 z196", "倍数：放宽集"], rows_lpr),
         ul([f"真多数地板（全部项）在锐集下：实测高于上端的 {'、'.join(VL[v] for v in HV if F_['all'][v]['above_z0']) or '无'}，"
             f"低于下端的 {'、'.join(VL[v] for v in HV if F_['all'][v]['below_z0']) or '无'}，不可行的 {'、'.join(VL[v] for v in HV if not F_['all'][v]['feasible_z0']) or '无'}；"
             f"第 9 节“六个版本都包含实测值”只对放宽集成立（{'、'.join(VL[v] for v in HV if F_['all'][v]['inside_z196'])}）。",
             f"N1 零点的锐集：除 {'、'.join(lp['all']['z0']['excluded']) or '无'} 不可行外都可行；同错倍数的锐识别集下端 &gt; 1 的："
             f"{'、'.join(VL[v] for v in vv if lp[v]['z0'] and lp[v]['z0']['ratio_ident'][0] > 1) or '无'}；叠上抽样误差（锐集 × bootstrap）后下端仍 &gt; 1 的："
             f"{'、'.join(VL[v] for v in vv if lp[v]['z0'] and lp[v]['z0']['ratio_outer'][0] > 1) or '无'}。",
             f"n3：changelog C10 的“重合 225 项”= 101.load_stability 的同人重测项 {n3['retest_items']}（{n3['retest_tasks']} 个任务）∩ 123.load 的三组人覆盖项 "
             f"{n3['three_pool_items']}（{n3['three_pool_tasks']} 个任务）= {n3['overlap_items']} 项（{n3['overlap_tasks']} 个任务），已落盘 136 json n3。"]),
         "<h3>12.7 结论层变化</h3>",
         ul([f"<b>NB1</b>：全票项同错的零点改为 σ²_η = 0 面板（仿真核对通过）。逐版本只有复合化显著 &gt; 1（N1 {_r(S1['ratio_q|M1'])}）；"
             f"合并 {_r(S1['ratio_q|all'])}，主要来自复合化（去掉后 {_r(S1['ratio_q|noM1'])}）。第 11 节的“约 4 倍”“最坏 1.5 倍”都以 g 恒定的零点为据，"
             "前者在 σ²_η = 0 面板上本身就约为 2，应撤下作为核心读数。",
             f"<b>投票消不掉</b>改以 12.4 为据：9 票多数在全部项上只提高 {S1['gain_obs|all|pool']['est'] * 100:.1f} 个百分点（没有共享偏差时应为 "
             f"{S1['gain_n1|all|pool']['est'] * 100:.1f}），全票项上剩下 {S1['keep_obs|unan|pool']['est']:.0%} 的不一致（应剩 {S1['keep_n1|unan|pool']['est']:.0%}）。",
             "<b>NM1</b>：“σ̂²_η 与地板之差”不读作有无共有误差；judge 共有误差改用相对多数的同错协方差超出 σ²_η = 0 期望（12.5）或 12.3 / 12.4 的零点。",
             "<b>NM2</b>：LP 区间注明是逐 k 放宽 1.96·SE 的集合（含部分抽样误差、未重抽），并报锐集与不可行情形；外包区间只在锐集上叠 bootstrap。"])]
    box = (f'<div class="pending"><b>{TAG}（develop agent（数学家复审复算），工单 math-review-r2-recompute.md）</b>：全票项是按 q̂ 选出的，'
           f"没有共享偏差的面板（p = q）在这些项上也有 σ̂²_η ≈ E[r²|全票] 与同错，且在第 11 节的 R8 EB 零点下给出约 2 倍。"
           f"相对 σ²_η = 0 零点，同错倍数逐版本只有复合化显著 &gt; 1，合并 {_r(S1['ratio_q|all'])}、去掉复合化 {_r(S1['ratio_q|noM1'])}；"
           f"9 票多数相对没有共享偏差的面板少提高 {abs(gp['est']) * 100:.1f} 个百分点。详见第 12 节。</div>")
    return "".join(T), box


def plain_section(A: dict, D: dict, m98) -> tuple[str, str]:
    """F1.1.2 人话版发现九（只读 json）→ (节, 开头指引框)。"""
    S1, sim, S3 = A["stats"], A["sim"], D["stats"]
    plt = m98._plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    vv = HV + ["all"]
    yv = np.arange(len(vv))[::-1]
    ax[0].plot([S1[f"ratio_eb|{v}"]["est"] for v in vv], yv + .15, "o", color="#9aa4ae", ms=8, label="上一轮的算法")
    ax[0].plot([S1[f"ratio_q|{v}"]["est"] for v in vv], yv - .15, "o", color="#e45756", ms=8, label="这一轮：和“没有共同偏差”的 judge 比")
    ax[0].axvline(1, color="#333", lw=1)
    ax[0].set_yticks(yv, [ZH[v] for v in vv])
    ax[0].set_xlabel("5 人全同意的题上，judge 两两一起错是“没有共同偏差”时的几倍")
    ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
    K = [1, 3, 5, 7, 9]
    ax[1].plot(K, [100 * (1 - S1[f"ens_obs|all|pool|{k}"]["est"]) for k in K], "o-", color="#7a1f22", label="实际的 judge")
    ax[1].plot([1, 9], [100 * (1 - S1[f"ens_n1|all|pool|{k}"]["est"]) for k in (1, 9)], "s--", color="#e45756", label="没有共同偏差的 judge")
    ax[1].set_xticks(K)
    ax[1].set_xlabel("几个 judge 投票")
    ax[1].set_ylabel("和人的多数不一致（%）")
    ax[1].legend(frameon=False, fontsize=8)
    img = m98.fig_png(plt, fig)
    e = lambda k: S1[k]["est"]
    sig = [ZH[v] for v in HV if S1[f"ratio_q|{v}"]["ci"][0] > 1]
    sec = f"""
<h2>发现九（2026-10-19 数学家复审复算）：“一起错几倍”换了正确的比较对象后只剩复合化，但“投票消不掉”有了更直接的证据</h2>
<figure><img src="{img}" alt="正确零点下的同错倍数与投票"></figure>
<p class="big">发现八说：扣掉“5 人全票也会错”之后，judge 在全票题上一起错仍是“各错各的”的约 {e('ratio_eb|all'):.0f} 倍。数学家复审指出，那个“各错各的”的算法本身就偏了：
一个完全没有共同偏差、只是按人的倾向随机判的 judge 面板，在全票题上也会算出约 {sim['ratio_eb|all']['mean']:.0f} 倍——因为 5 人全同意的题里，有些题其实只有八九成的人会同意，这种“不那么确定”的题大家都容易错。</p>
<p class="big">我们先在电脑里造了一批“确定没有共同偏差”的 judge，用和真实数据一模一样的流程去算：新算法给出约 1 倍（{min(sim[f'ratio_q|{v}']['mean'] for v in vv):.2f}–{max(sim[f'ratio_q|{v}']['mean'] for v in vv):.2f}），旧算法给出约 2 倍，确认新算法是对的。
换成新算法后（红点），真实 judge 一起错是“没有共同偏差”时的：原判据约 {e('ratio_q|gold'):.1f} 倍、复合化约 {e('ratio_q|M1'):.1f} 倍、全部合起来约 {e('ratio_q|all'):.1f} 倍；
单看每种写法，明显大于 1 的只剩{'、'.join(sig) or '无'}，去掉复合化后合起来约 {e('ratio_q|noM1'):.1f} 倍（{'刚好和 1 分得开' if S1['ratio_q|noM1']['ci'][0] > 1 else '和 1 分不开'}）。</p>
<p class="big">“投票消不掉”换了一个更直接的证据（右图）：如果 judge 之间没有共同偏差，9 个 judge 投票应该把和人的不一致从 {100 * (1 - e('ens_n1|all|pool|1')):.1f}% 降到 {100 * (1 - e('ens_n1|all|pool|9')):.1f}%（降掉约 {1 - e('keep_n1|all|pool'):.0%}）；
实际只从 {100 * (1 - e('ens_obs|all|pool|1')):.1f}% 降到 {100 * (1 - e('ens_obs|all|pool|9')):.1f}%（降掉约 {1 - e('keep_obs|all|pool'):.0%}）。在 5 人全同意的题上，没有共同偏差时投票能消掉约 {1 - e('keep_n1|unan|pool'):.0%} 的错，实际只消掉约 {1 - e('keep_obs|unan|pool'):.0%}。
这个对比不依赖上一轮那个有问题的假设；“实际比应有的少降”在所有题上{'六种写法都成立' if all(S1[f'dgain_n1|all|{v}']['ci'][1] < 0 for v in HV) else '并非六种写法都成立'}。</p>
<div class="box big"><b>另外两处更正：</b>(1) 发现七、八里“比地板高多少”的读法要改：judge 偏离人的那部分可以拆成“完美照抄多数票也会有的地板”“一起错”和一项很大的负数，
所以“和地板差不多”不等于“没有一起错”。按“一起错”这一项和“没有共同偏差”时比，明显更多的是{'、'.join(ZH[v] for v in HV if S3[f'dcov|all|{v}']['ci'][0] > 0) or '无'}。
(2) 发现七里那个“5 票数据允许的范围”其实是放宽过的范围；按严格的范围，有的写法的实测值落在范围外，去自包含的严格范围甚至不存在。细节见技术版第 12 节。</div>
"""
    box = (f'<div class="box big"><b>2026-10-19 补充（发现九）：</b>“judge 一起错约 4 倍”用的比较对象偏了；换成“没有共同偏差的 judge”后，合起来约 '
           f"{e('ratio_q|all'):.1f} 倍、主要来自复合化；但 9 个 judge 投票只消掉约 {1 - e('keep_obs|all|pool'):.0%} 的不一致（没有共同偏差时应消掉 {1 - e('keep_n1|all|pool'):.0%}）。</div>")
    return sec, box


def tech35(C: dict, m98) -> tuple[str, str]:
    """F3.5 技术版第 9 节（n2 + n8）→ (节, 指引框)。"""
    N2, N8 = C["n2"], C["n8"]
    ct, table, ul = m98.ct, m98.table, m98.ul
    PN = N2["prompts"]
    rows = [[PN[k.split("|")[0]], VL[k.split("|")[1]], ct(b["inc"]), ct(b["pairing"]), ct(b["jitter"]), ct(b["own_two"]), ct(b["total"])]
            for k, b in N2["by"].items()]
    b = N2["by"]["intent|M4"]
    cz = N8["cause"]
    f4 = lambda c: f"[{c[0] * 100:+.3f}, {c[1] * 100:+.3f}]"
    rows8 = []
    for tag, im in N8["impact"].items():
        sh = im["shift"]
        rows8.append([tag, sh["n_compared"], f"{sh['median_abs']:.1e}", f"{sh['max_abs']:.2g}（{sh['argmax']}）",
                      f"{sh['est_max_abs_diff']:.0e}", "、".join(f"{x['key']} {_iv(x['old'], 100, 2, True)} → {_iv(x['new'], 100, 2, True)}"
                                                         for x in sh["flips_excl0"]) or "无"])
    rows_c = [[tag, k, f"{c['est_old'] * (100 if 'ratio' not in k else 1):.2f}", _iv(c["ci_old"], 100 if "ratio" not in k else 1),
               _iv(c["ci_new"], 100 if "ratio" not in k else 1)]
              for tag, im in N8["impact"].items() for k, c in im["cited"].items()
              if max(abs(c["ci_old"][0] - c["ci_new"][0]), abs(c["ci_old"][1] - c["ci_new"][1])) * (100 if "ratio" not in k else 1) >= 0.005]
    h_old, h_new = N8["impact"]["121"]["holm_old"], N8["impact"]["121"]["holm_new"]
    ex0 = lambda c: c[0] > 0 or c[1] < 0
    cited_flip = [f"{tag} {k}" for tag, im in N8["impact"].items() for k, c in im["cited"].items() if ex0(c["ci_old"]) != ex0(c["ci_new"])]
    S_ = ["<h2>9 数学家复审复算 R13（v0.6 复审 n2、n8）：负向化差值的拆分与 bootstrap 簇全集</h2>",
          "<h3>9.1 n2：朴素 → 两侧的差 = 配对口径 + 抖动差</h3>",
          "<p>第 8 节的“两侧·各自单元”与第 1–2 节的朴素增量差两处：配对口径（全配对两遍 vs 只用第 1 遍：own_one − inc）与抖动差"
          "（own_two − own_one = own_gap）。两部分在同一组重抽上相减（133 的 spec 原样调用，簇全集固定为 items.jsonl 的 240 个 task，"
          f"inc / own_two / own_gap 的区间与 133 json 逐位相同，136 json n2.check_vs_133）。B = {N2['B']}，种子 {N2['seed']}。</p>",
          table(["提示", "算子", "朴素 inc", "配对口径", "抖动差", "两侧·各自单元", "合计差"], rows),
          ul([f"P2 下负向化：朴素 {ct(b['inc'])} → 两侧 {ct(b['own_two'])}，合计差 {ct(b['total'])} = 配对口径 {ct(b['pairing'])} + 抖动差 {ct(b['jitter'])}。"
              f"抖动差显著、配对口径{'不显著' if b['pairing']['ci'][0] <= 0 <= b['pairing']['ci'][1] else '显著'}；"
              "只换配对口径（own_one）时已不显著（第 8 节 own_one）。正文宜写“主要来自抖动差（" + f"{b['jitter']['est'] * 100:+.2f}" + "），其余来自配对口径”。"]),
          "<h3>9.2 n8：同一 B、种子、函数给出不同区间的原因</h3>",
          f"<p>原因：<code>stats.joint_cluster_bootstrap</code> 的簇全集是“同时传入的各表簇标签的并集”。121 的单元表等只覆盖 {cz['tasks_in_121_U']} 个 task"
          f"（缺 {'、'.join(cz['missing_task'])}），133 多传了一张覆盖它的表，并集为 {cz['n_task_universe_133']}：n 变了，同一串随机整数选中的簇全变。"
          f"核对（{cz['key']}，×10⁻²）：121 json {f4(cz['ci_121_json'])}；133 json {f4(cz['ci_133_json'])}；"
          f"本脚本以并集 239 重抽 {f4(cz['ci_union239'])}（= 121）、以固定 240 重抽 {f4(cz['ci_universe240'])}（= 133）、"
          f"行序打乱后以并集 239 重抽 {f4(cz['ci_rows_shuffled_union239'])}（= 121）。<b>与行序无关</b>（簇按标签排序、簇内行下标只决定拼接顺序），只与簇全集有关。</p>"
          "<p>修正：<code>stats.joint_cluster_bootstrap</code> 加 <code>universe</code> 参数（缺省 None = 原行为，已发表数字可原样复现；给定时须包含各表全部簇标签），"
          "<code>io.task_universe(items.jsonl)</code> 给固定全集（240 个 task）；134–136 与本节均用固定全集。不在某张表里的 task 被抽中时只是不贡献行，"
          "该表的有效簇数随重抽变化——这与多表联合重抽中覆盖较少的表本来的情形相同，对应“240 个任务是抽样单位”的设计。</p>"
          f"<p>影响：在固定全集下重跑 121 / 126 / 118 / 123 的 compute（只替换簇全集，其余逐行不变；新 json 在 <code>results/analysis/136_n8/</code>，旧 json 与旧报告不改）。"
          "点估计全部不变；区间变化为 Monte Carlo 量级。</p>",
          table(["脚本", "比较的区间数", "端点变化中位数", "最大端点变化（量）", "点估计最大差", "“CI 含 0”翻转的量"], rows8),
          table(["脚本", "论文引用的量", "点估计（×10⁻² 或倍）", "旧区间", "新区间（固定 240）"], rows_c),
          ul([f"121 的主检验 Holm（8 个）旧 → 新：{', '.join(f'{k} {h_old[k]:.3f}→{h_new[k]:.3f}' for k in h_old if abs(h_old[k] - h_new[k]) > 1e-9) or '不变'}；"
              f"Holm 后显著的仍为 {'、'.join(k for k in h_new if h_new[k] < .05) or '无'}。",
              "上表只列端点变化 ≥ 0.005（×10⁻² 或倍）的引用量；论文引用的量里“CI 是否含 0”翻转的："
              + ("、".join(k for k in cited_flip) or "无") + "（全部 CI 的翻转见上表，均不在论文引用之列）。"
              "论文若改用固定全集的数字，§4.3 去自包含与 §4.7 的倍数上端点按上表更新。"])]
    box = (f'<div class="pending"><b>{TAG}（develop agent（数学家复审复算））</b>：P2 下负向化 −1.52 → −0.05 的差中，抖动差 {ct(b["jitter"])}、'
           f"配对口径 {ct(b['pairing'])}；同一 B / 种子给出不同区间是因为簇全集随传入的表变化（与行序无关），lib 已加固定全集参数。详见第 9 节。</div>")
    return "".join(S_), box


def plain35(C: dict) -> tuple[str, str]:
    b = C["n2"]["by"]["intent|M4"]
    e = lambda k: b[k]["est"] * 100
    ex0 = lambda c: c[0] > 0 or c[1] < 0
    flip = any(ex0(c["ci_old"]) != ex0(c["ci_new"]) for im in C["n8"]["impact"].values() for c in im["cited"].values())
    sec = f"""
<h2>发现六（2026-10-19 数学家复审复算）：“负向化少改判”的那 1.5 个点从哪来</h2>
<p class="big">发现五说，按意图判时负向化的“少改判”从约 {e('inc'):.1f} 个点变成约 {e('own_two'):+.2f}，差的那 {e('total'):.1f} 个点“来自抖动差”。
数学家复审算了一下：其中约 {e('jitter'):.1f} 个点确实来自两个版本 judge 重跑抖动程度不同，另外约 {e('pairing'):.1f} 个点来自算法的另一处改动（两遍判定全部配对 vs 只用第一遍），
后者单独看{'和 0 分不开' if not ex0(b['pairing']['ci']) else '也和 0 分得开'}。所以准确的说法是“主要来自抖动差，其余来自配对方式”。</p>
<p class="big">另一个技术问题也查清了：同一套随机数为什么在两个脚本里给出的区间差一点点——因为有一个任务只在其中一个脚本的数据里出现，
随机抽任务时的“任务名单”长度不同。已经把名单固定成全部 240 个任务；重算后点估计不变、区间只在第二、三位小数上动，{'论文引用的数里有区间是否含 0 发生了变化（见技术版第 9 节）' if flip else '论文引用的数的结论都不变'}。</p>
"""
    box = (f'<div class="box big"><b>2026-10-19 补充（发现六）：</b>负向化“少改判”消失的 {e("total"):.1f} 个点里，约 {e("jitter"):.1f} 个来自抖动差、'
           f"约 {e('pairing'):.1f} 个来自配对方式。</div>")
    return sec, box


def stage_report() -> None:
    """F1.1.2 技术版第 12 节 / 人话版发现九；F3.5 技术版第 9 节 / 人话版发现六（有标记则原位替换），技术版版本记录各登记一行。"""
    m98 = _load("m98r", "experiments/analysis/98_three_layer.py")
    A, D, C = _j("134_coerror_null_sigma0"), _j("135_floor_decomp"), _j("136_review_r2_misc")
    now = time.strftime("%Y-%m-%d %H:%M")
    S1 = A["stats"]
    sec, box = tech_section(A, D, C, m98)
    t = TECH.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, '<p class="meta">模型（本文）')
    last = m98.read_version_log(TECH)[-1]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（develop agent（数学家复审复算），工单 openspec/changes/paper-rewrite/math-review-r2-recompute.md，依据 v0.6 数学家复审 NB1、NM1、NM2、"
               "n1、n3、n10）：新增第 12 节与摘要后指引框：全票项同错与 σ̂²_η 改以 σ²_η = 0 面板为零点（理论、仿真核对、实测、K = 1 → 9 投票对照）、"
               "σ̂²_η 的地板分解、LP 锐集与放宽集并列。"
               f"合并同错倍数 R8 EB {S1['ratio_eb|all']['est']:.2f} → N1 {S1['ratio_q|all']['est']:.2f}（去掉复合化 {S1['ratio_q|noM1']['est']:.2f}）。"
               "第 0–11 节数字不变（134 json 与第 11 节逐位核对）；本节由 136_review_r2_misc.py --stage report 追加，100 重新生成本报告后须重跑")}, TAG)
    libio.atomic_write_text(TECH, t)
    psec, pbox = plain_section(A, D, m98)
    p = PLAIN.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现九由 <code>experiments/analysis/136_review_r2_misc.py --stage report</code> 追加'
                            f"（develop agent（数学家复审复算），{now}），数字读 134 / 135 / 136 的 json，与技术版第 12 节同源。</p>", "<h2>还没搞清楚的</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>我们想验证什么</h2>")
    libio.atomic_write_text(PLAIN, p)
    sec, box = tech35(C, m98)
    t = TECH35.read_text("utf-8")
    t = libio.splice_marked(t, MARK, sec, "<h2>生成脚本与产出文件</h2>")
    t = libio.splice_marked(t, MARK + "-box", box, "<h2>0 数据与共同子集</h2>")
    last = m98.read_version_log(TECH35)[-1]
    b = C["n2"]["by"]["intent|M4"]
    t = libio.html_version_log_append(t, {
        "更新时间": now, "数据范围": last["数据范围"],
        "变化": (f"{TAG}（develop agent（数学家复审复算），工单 math-review-r2-recompute.md R13，依据 v0.6 数学家复审 n2、n8）：新增第 9 节："
               f"P2 M4 朴素 → 两侧的差拆为配对口径 {b['pairing']['est'] * 100:+.2f} 与抖动差 {b['jitter']['est'] * 100:+.2f}；bootstrap 簇全集的原因与固定全集下的旧 → 新。"
               "第 0–8 节数字不变；本节由 136_review_r2_misc.py --stage report 追加，121 重新生成本报告后须重跑")}, TAG)
    libio.atomic_write_text(TECH35, t)
    psec, pbox = plain35(C)
    p = PLAIN35.read_text("utf-8")
    p = libio.splice_marked(p, MARK, psec + f'<p class="meta">发现六由 <code>experiments/analysis/136_review_r2_misc.py --stage report</code> 追加'
                            f"（develop agent（数学家复审复算），{now}），数字读 136 的 json，与技术版第 9 节同源。</p>", "<h2>对我们意味着什么</h2>")
    p = libio.splice_marked(p, MARK + "-box", pbox, "<h2>发现一")
    libio.atomic_write_text(PLAIN35, p)
    for x in (TECH, PLAIN, TECH35, PLAIN35):
        print(f"[报告] {x}")


# ================================================================ main
def stage_compute() -> None:
    t0 = time.time()
    out = {"meta": {"script": "experiments/analysis/136_review_r2_misc.py", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"),
                    "work_order": "openspec/changes/paper-rewrite/math-review-r2-recompute.md R13",
                    "review": "Project/review_reports/2026-10-19_论文v0.6-数学家-复审_v1.json NM2、n2、n3、n8"}}
    out["lp"] = lp_section()
    print(f"[lp] {time.time() - t0:.0f}s", flush=True)
    out["n3"] = n3_section()
    print(f"[n3] 重合 {out['n3']['overlap_items']} 项（{time.time() - t0:.0f}s）", flush=True)
    out["n2"] = n2_section()
    print(f"[n2] {time.time() - t0:.0f}s", flush=True)
    out["n8"] = n8_section()
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    libio.atomic_write_json(OUT, out, indent=1, default=float)
    print(f"[产出] {OUT}（{time.time() - t0:.0f}s）")
    b = out["n2"]["by"]["intent|M4"]
    f = lambda r: f"{r['est'] * 100:+.2f} [{r['ci'][0] * 100:+.2f}, {r['ci'][1] * 100:+.2f}]"
    print("n2 P2 M4: inc", f(b["inc"]), "pairing", f(b["pairing"]), "jitter", f(b["jitter"]), "own_two", f(b["own_two"]))
    print("n8 cause", out["n8"]["cause"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report"], default="compute")
    a = ap.parse_args()
    if a.stage == "report":
        return stage_report()
    stage_compute()


if __name__ == "__main__":
    main()
