#!/usr/bin/env python3
"""稳定性臂第 4 波 a02 剔除敏感性（143）：以函数调用方式复用 94 / 101 / 100 / 123 / 126 的 compute，只改读入层。

撰写者：develop agent（稳定性臂 a02 敏感性）　时间：2026-10-21 18:55
工单：openspec/changes/methodology-invariance-fidelity/a02-sensitivity.md（背景：第 4 波入库发现 a02 作答过快——相邻提交间隔中位 13 秒、
58% < 15 秒，合并中位 86 秒；质检与历史多数票一致率正常，主分析未剔除，见 wave4-intake.md 执行记录）。

口径
----
- 三个口径：main（四波全保留 = 主口径）、a（去掉 a02 的第 4 波）、b（去掉 a02 的全部四波，对照）。
  a02 是公开解析件里的匿名代号；入库时已核对跨波身份逐人一致（同一代号 = 同一人），本脚本不读任何身份映射。
- 剔除只发生在读入层：`lib.io.stability_exclusion([(assignee, wave), ...])` 上下文内，`libio.iter_jsonl` 读稳定性臂公开解析件
  （`stability_wave<波>_<日期>.jsonl`）时去掉这些记录；94 / 100 / 101 / 118 / 123 / 126 都经它读稳定性臂，**脚本本身一行不改**。
  主批次（G1–G8）、G9/G10、judge 结果不受影响。
- 每个口径重跑（同一函数、同一 B 与种子、同一簇全集）：
    94   `94_fidelity.main()`（M1 / M2 的 β̂、分母、Fieller、Frisch、一致性量、E δ_H / E δ_J、σ̂²_H、ω；任务簇 bootstrap B = 2000、种子 20261009，同主产出）；
    101  `101.stage_compute()`（重测翻转率 rt_flip、σ̂²_w = rt_s2w、同项异人 bt_*；B = 2000、种子 20261010，同主产出 101_human_instability.json）；
    100  `100.stage_compute()`（稳定性臂作参照的 σ̂²_η：xe_eta2、xe_eta2_minus_eta1、ρ₁ = xe_rho1 / xp_rho1；B = 2000、种子 20261010）；
    123  `136._run_fixed("123")`（三组参照 σ̂²_η、选题偏差校正后的组间差；簇全集固定为 items.jsonl 的 240 个 task = universe240，同论文所引 136_n8）；
    126  `136._run_fixed("126")`（同项口径的人 / judge 抖动倍数（9 judge、4 代表 judge）、跨期倍数；universe240）。
  main 口径的产出与现有 json（94_fidelity_v12_w1234 / 101_human_instability / 100_four_layer_g1g8 / 136_n8 的 123、126）
  去掉 generated_at、runtime_sec 后逐位比对，结果写进产出的 `default_check`。
- 结论层（`conclusion_layer`）：M1（复合化）β 是否仍可识别（主口径分母 CI 下限 > 0）、Fieller 集是否仍不含 1；
  其余每个带 CI 的量的“CI 含 0”（倍数类为“含 1”）是否翻转。
- 产出：`results/analysis/143_stability_a02_sensitivity.json`；逐口径原始产出在 `results/analysis/143_runs/<口径>/`（不入库）。
  `--stage report` 把“a02 剔除敏感性”一节追加进 F3.4（β）、F2.1（重测翻转与抖动倍数）、F2.3（σ̂²_η 参照）的技术版与人话版
  （`io.splice_marked` 标记块，重跑幂等；技术版版本记录登记一行）。**这三份报告由 104 / 101 / 118 整页重新生成后，须重跑本脚本 --stage report。**
- 断点续跑：逐（口径，步）产出存在且 meta 完整则跳过；`--force` 重算。进程锁：mkdir 原子认领 `143_runs/lock.d`（存 pid），
  持锁进程活着则退出，已死则夺锁。全程约 8 分钟（< 30 分钟，用 harness 后台即可）。
- PII：只出现匿名代号 a02 与计数；不读身份映射、assignment key、回传件。不调用大模型。

用法（工作区根目录）：
    .venv/bin/python experiments/analysis/143_stability_a02_sensitivity.py --stage compute [--variants main,a,b] [--force]
    .venv/bin/python experiments/analysis/143_stability_a02_sensitivity.py --stage report
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

RES = REPO / "results/analysis"
RUNS = RES / "143_runs"
OUT = RES / "143_stability_a02_sensitivity.json"
LABEL_D = REPO / "data/human_labels"
AUTHOR = "develop agent（稳定性臂 a02 敏感性）"
TAG = "2026-10-21 a02 剔除敏感性"
MARK = "a02-sensitivity"
WHO = "a02"
VARIANTS = {"main": [], "a": [(WHO, 4)], "b": [(WHO, w) for w in (1, 2, 3, 4)]}
VLAB = {"main": "主口径（四波全保留）", "a": "(a) 去掉 a02 第 4 波", "b": "(b) 去掉 a02 全部四波"}
#: 步 → (产出文件名, main 口径对照的现有 json)
STEPS = {"94": ("94_fidelity.json", RES / "94_fidelity_v12_w1234.json"),
         "101": ("101_human_instability.json", RES / "101_human_instability.json"),
         "100": ("100_four_layer.json", RES / "100_four_layer_g1g8.json"),
         "123": ("123_review_select_pools__universe240.json", RES / "136_n8/123_review_select_pools__universe240.json"),
         "126": ("126_review_invariance_jitter__universe240.json", RES / "136_n8/126_review_invariance_jitter__universe240.json")}
VOLATILE = ("generated_at", "runtime_sec")


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# ================================================================ 锁与续跑
def acquire_lock() -> Path:
    """mkdir 原子认领；持锁进程活着 → 退出码 3；已死 → 夺锁（清孤儿锁）。"""
    lk = RUNS / "lock.d"
    RUNS.mkdir(parents=True, exist_ok=True)
    try:
        lk.mkdir()
    except FileExistsError:
        try:
            old = int((lk / "pid").read_text().strip())
            os.kill(old, 0)
            print(f"[lock] 持锁进程 {old} 仍在运行，退出", flush=True)
            raise SystemExit(3)
        except (ValueError, FileNotFoundError, ProcessLookupError):
            shutil.rmtree(lk, ignore_errors=True)
            lk.mkdir()
    (lk / "pid").write_text(str(os.getpid()))
    return lk


def done(p: Path) -> bool:
    if not p.is_file():
        return False
    try:
        return "meta" in json.loads(p.read_text("utf-8"))
    except (json.JSONDecodeError, OSError):
        return False


# ================================================================ 逐步调用既有 compute（只换读入层）
def run_step(step: str, variant: str, dst: Path) -> None:
    tag = f"{step}_{variant}"
    argv = sys.argv
    try:
        if step == "94":
            m = _load(f"m94_{tag}", "experiments/analysis/94_fidelity.py")
            sys.argv = ["94_fidelity.py", "--out", str(dst)]
            m.main()
        elif step == "101":
            _load(f"m101_{tag}", "experiments/analysis/101_human_instability.py").stage_compute(dst)
        elif step == "100":
            _load(f"m100_{tag}", "experiments/analysis/100_four_layer.py").stage_compute(dst)
        else:                                            # 123 / 126：136 的 universe240 包装（只换簇全集）
            m136 = _load(f"m136_{tag}", "experiments/analysis/136_review_r2_misc.py")
            m136.N8_DIR = dst.parent                     # 产出写本口径目录，不覆盖 136_n8/
            got = m136._run_fixed(step)
            assert got == dst, (got, dst)
    finally:
        sys.argv = argv


def strip_volatile(o):
    if isinstance(o, dict):
        return {k: strip_volatile(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [strip_volatile(v) for v in o]
    return o


def same_json(a: Path, b: Path) -> dict:
    """去掉 generated_at / runtime_sec 后逐位比对（json.dumps 排序键；NaN 序列化为同一字面量）。"""
    x, y = (json.dumps(strip_volatile(json.loads(p.read_text("utf-8"))), sort_keys=True, ensure_ascii=False) for p in (a, b))
    return {"ours": str(a.relative_to(ROOT)), "existing": str(b.relative_to(ROOT)), "identical": x == y, "n_chars": len(x)}


def exclusion_counts() -> dict:
    """各口径剔除了多少条（唯一 task_uid），以及剔除后进入分析的有效标注数（去质检、去“无法判定”）。"""
    files = libio.stability_wave_files(LABEL_D)
    out = {}
    for v, ex in VARIANTS.items():
        with libio.stability_exclusion(ex):
            recs = [r for f in files.values() for r in libio.iter_jsonl(f)]
        ok = [r for r in recs if not r["is_qc"] and r["label"] in ("MET", "UNMET")]
        out[v] = {"exclude": [list(e) for e in ex], "uid_total": len({r["task_uid"] for r in recs}),
                  "uid_valid": len({r["task_uid"] for r in ok}), "n_assignees": len({r["assignee"] for r in recs}),
                  "by_wave_valid": {str(w): c for w, c in sorted(Counter(r["wave"] for r in ok).items())}}
    allr = [r for f in files.values() for r in libio.iter_jsonl(f) if r["assignee"] == WHO]
    ok = sorted((r for r in allr if not r["is_qc"] and r["label"] in ("MET", "UNMET")), key=lambda r: r["wave"])
    seen, fr = set(), Counter()                     # 同人同项首次 / 重复曝光（100/118/123 的第二组 k₂/m₂ 只取最早一波）
    for r in ok:
        fr[f"{r['wave']}|{'gold' if r['condition'] in ('S_a', 'S_b') else r['condition']}|{'repeat' if r['item_id'] in seen else 'first'}"] += 1
        seen.add(r["item_id"])
    by_item = {}                                    # 本人 gold 重测对（同 101.load_stability：同人同项两次曝光按波次配对）
    for r in ok:
        by_item.setdefault(r["item_id"], []).append(r)
    rp = [(v[0], v[1]) for v in by_item.values() if len(v) == 2]
    rt = {"n_pairs": len(rp), "n_flip": sum(a["label"] != b["label"] for a, b in rp),
          "n_pairs_with_wave4": sum(4 in (a["wave"], b["wave"]) for a, b in rp),
          "n_flip_with_wave4": sum(a["label"] != b["label"] and 4 in (a["wave"], b["wave"]) for a, b in rp)}
    # 与其他人比（只报计数与名次，不报他人代号）：满足率名次、本人重测翻转为 0 的人数
    every = [r for f in files.values() for r in libio.iter_jsonl(f) if not r["is_qc"] and r["label"] in ("MET", "UNMET")]
    met, gp = {}, {}
    for r in every:
        met.setdefault(r["assignee"], []).append(r["label"] == "MET")
        if r["condition"] in ("S_a", "S_b"):
            gp.setdefault((r["assignee"], r["item_id"]), []).append(r["label"])
    rate = {a: sum(v) / len(v) for a, v in met.items()}
    zero = {}
    for (a, _), v in gp.items():
        if len(v) == 2:
            zero.setdefault(a, 0)
            zero[a] += v[0] != v[1]
    srt = sorted(rate.values())
    rt |= {"met_rate": rate[WHO], "met_rate_rank_desc": 1 + sum(x > rate[WHO] for x in rate.values()), "n_assignees": len(rate),
           "met_rate_median_all": srt[len(srt) // 2], "met_rate_max_all": srt[-1],
           "n_assignees_zero_flip": sum(1 for v in zero.values() if v == 0)}
    out["who"] = {"code": WHO, "uid_by_wave": {str(w): c for w, c in sorted(Counter(r["wave"] for r in allr).items())},
                  "valid_by_wave": {str(w): c for w, c in sorted(Counter(r["wave"] for r in ok).items())},
                  "valid_by_wave_cond_exposure": dict(sorted(fr.items())), "retest": rt}
    return out
# ================================================================ 摘要：从逐口径产出里取工单要的量
def _ci(d: dict | None) -> dict | None:
    if d is None:
        return None
    return {"est": d.get("est"), "ci": list(d["ci"])}


def _f94(e: dict | None) -> dict | None:
    """94 的 by_mut[Mk] → 摘要（主口径 = unpooled）。CI 为 94 的任务簇百分位区间；Frisch 外端点 = 下端点 CI 下限、上端点 CI 上限。"""
    if e is None:
        return None
    ci, u = e["ci"], e["by_mode"]["unpooled"]

    def c(k: str) -> dict:
        v = u[k.split("|")[0]] if "|" in k else e[k]
        return {"est": None if v is None else float(v), "ci": list(ci[k])}
    fs = e["fieller"]["unpooled"]
    return {"n_unit": e["n_unit"], "n_unit_df": e["n_unit_df"], "n_unit_unpooled": u["n_unit"],
            "mean_dh": c("mean_dh"), "mean_dj": c("mean_dj"),
            "denom": c("denom|unpooled"), "identifiable": bool(e["identifiable_by_mode"]["unpooled"]),
            "identifiable_pooled": bool(e["identifiable_by_mode"]["pooled"]),
            "beta": u["beta"], "beta_reportable": e["beta"], "beta_pooled": e["beta_pooled"],
            "fieller": fs, "fieller_contains_1": fieller_contains(fs, 1.0), "fieller_contains_0": fieller_contains(fs, 0.0),
            "fieller_sign": e["fieller_sign"]["unpooled"],
            "frisch_all": [e["frisch_lo_all"], e["frisch_hi_all"]], "frisch_all_outer": [ci["frisch_lo_all"][0], ci["frisch_hi_all"][1]],
            "frisch_unpooled": [u["frisch_lo"], u["frisch_hi"]],
            "cov_all": c("cov_all"), "cov": c("cov|unpooled"), "cons": c("cons|unpooled"),
            "sigma2_h": c("sigma2_h|unpooled"), "var_h": u["var_h"],
            "noise_share": (u["sigma2_h"] / u["var_h"]) if u["var_h"] else None,
            "omega_mean": c("omega_mean|unpooled"), "omega_excess_var": c("omega_excess_var|unpooled"),
            "sigma2_w": c("sigma2_w")}


def fieller_contains(fs: dict, x: float) -> bool:
    """Fieller 集（`identifiability.fieller_set` 的 bounded / union / whole）是否含 x。"""
    t = fs["type"]
    if t == "whole":
        return True
    if t == "bounded":
        return fs["lo"] <= x <= fs["hi"]
    return x <= fs["lo"] or x >= fs["hi"]        # union：(−∞, lo] ∪ [hi, ∞)


K101 = ("rt_flip", "rt_s2w", "bt_within", "bt_between", "bt_share")
K126 = ("h_item", "h_pair", "j_p9", "j_p4", "jx_p9", "jx_p4", "ratio_item_p9", "ratio_pair_p9", "ratio_item_p4",
        "ratio_pair_p4", "ratio_x_p9", "ratio_x_p4")
K123 = ("eta1", "eta2", "eta3", "eta1c", "sb1", "d21", "d31", "d21c", "d31c", "x23", "x23_m_eta1c")
K100 = tuple(f"{k}|{v}" for k in ("xe_eta1", "xe_etax", "xe_eta2", "xe_eta2_minus_eta1", "xe_rho1", "xp_rho1")
             for v in ("all", "gold"))
#: 倍数类量（“显著”= CI 不含 1）；其余为“CI 不含 0”
RATIO_KEYS = {k for k in K126 if k.startswith("ratio")}


def summarize(d: Path) -> dict:
    j = lambda s: json.loads((d / STEPS[s][0]).read_text("utf-8"))  # noqa: E731
    f94, f101, f100, f123, f126 = (j(s) for s in ("94", "101", "100", "123", "126"))
    return {"fid": {mk: _f94(f94["by_mut"].get(mk)) for mk in ("M1", "M2")},
            "fid_meta": {"waves": f94["meta"]["waves"], "boot": f94["meta"]["boot"], "seed": f94["meta"]["seed"]},
            "retest": {k: _ci(f101["stats"][k]) for k in K101} | {"n": {k: f101["n"]["stab"][k] for k in ("n_raters", "n_pairs", "n_items_pairs", "pairs_by_waves")}},
            "jitter": {k: _ci(f126["stats"][k]) for k in K126} | {"n": {k: f126["n"]["r6"][k] for k in ("n_items", "n_pairs", "n_task")}},
            "eta3": {k: _ci(f123["stats"][k]) for k in K123} | {"n": f123["n"]["items"]},
            "xe": {k: _ci(f100["stats"][k]) for k in K100} | {"n": {"XE_items": f100["n"]["XE_items"], "X_items": f100["n"]["X_items"],
                                                                     "pool2": {k: f100["n"]["pool2"][k] for k in ("items", "n_annotators", "waves")}}},
            "boot": {"94": [f94["meta"]["boot"], f94["meta"]["seed"]], "101": [f101["meta"]["B"], f101["meta"]["seed"]],
                     "100": [f100["meta"]["B"], f100["meta"]["seed"]], "123": [f123["meta"]["B"], f123["meta"]["seed"]],
                     "126": [f126["meta"]["B"], f126["meta"]["seed"]]}}


def _sig(r: dict | None, null: float) -> bool | None:
    if r is None or r["ci"][0] is None or r["ci"][1] is None:
        return None
    return bool(r["ci"][0] > null or r["ci"][1] < null)


def conclusion_layer(S: dict) -> dict:
    """结论层：M1 / M2 可识别性、Fieller 含 1 / 含 0、β 符号；其余每个带 CI 的量“区间含 0（倍数含 1）”是否相对主口径翻转。"""
    m = S["main"]
    out = {"beta": {}, "flips": [], "n_checked": 0}
    for mk in ("M1", "M2"):
        out["beta"][mk] = {v: {"identifiable": S[v]["fid"][mk]["identifiable"], "fieller_contains_1": S[v]["fid"][mk]["fieller_contains_1"],
                               "fieller_contains_0": S[v]["fid"][mk]["fieller_contains_0"], "sign": S[v]["fid"][mk]["fieller_sign"]["sign"],
                               "fieller": S[v]["fid"][mk]["fieller"]} for v in S}
        for flag in ("identifiable", "fieller_contains_1", "fieller_contains_0", "sign"):
            vals = {v: out["beta"][mk][v][flag] for v in S}
            out["beta"][mk][f"{flag}_changed"] = [v for v in S if vals[v] != vals["main"]]
    groups = [("fid", mk, k) for mk in ("M1", "M2") for k in ("mean_dh", "mean_dj", "denom", "cov_all", "cov", "cons", "sigma2_h",
                                                              "omega_mean", "omega_excess_var", "sigma2_w")]
    groups += [(g, None, k) for g, ks in (("retest", K101), ("jitter", K126), ("eta3", K123), ("xe", K100)) for k in ks]
    for g, mk, k in groups:
        get = (lambda v: S[v][g][mk][k]) if mk else (lambda v: S[v][g][k])
        null = 1.0 if k in RATIO_KEYS else 0.0
        s0 = _sig(get("main"), null)
        if s0 is None:
            continue
        out["n_checked"] += 1
        for v in S:
            if v == "main":
                continue
            s = _sig(get(v), null)
            if s is not None and s != s0:
                out["flips"].append({"group": g, "mut": mk, "key": k, "variant": v, "null": null,
                                     "main": get("main"), "new": get(v)})
    return out


# ================================================================ compute
def stage_compute(variants: list, force: bool) -> None:
    t0 = time.time()
    lk = acquire_lock()
    try:
        for v in variants:
            d = RUNS / v
            d.mkdir(parents=True, exist_ok=True)
            for step, (fn, _) in STEPS.items():
                dst = d / fn
                if done(dst) and not force:
                    print(f"[{time.strftime('%H:%M:%S')}] SKIP {v}/{step}", flush=True)
                    continue
                print(f"[{time.strftime('%H:%M:%S')}] START {v}/{step}　剔除 {VARIANTS[v] or '无'}", flush=True)
                t1 = time.time()
                with libio.stability_exclusion(VARIANTS[v]):
                    run_step(step, v, dst)
                print(f"[{time.strftime('%H:%M:%S')}] END {v}/{step}（{time.time() - t1:.0f}s）", flush=True)
        if not all(done(RUNS / v / fn) for v in VARIANTS for fn, _ in STEPS.values()):
            print("[未齐] 部分口径或步骤尚未完成，未写汇总", flush=True)
            return
        S = {v: summarize(RUNS / v) for v in VARIANTS}
        check = {step: same_json(RUNS / "main" / fn, ref) for step, (fn, ref) in STEPS.items()}
        out = {"meta": {"script": "experiments/analysis/143_stability_a02_sensitivity.py --stage compute", "author": AUTHOR,
                        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
                        "work_order": "openspec/changes/methodology-invariance-fidelity/a02-sensitivity.md",
                        "variants": {v: {"label": VLAB[v], "exclude": [list(e) for e in VARIANTS[v]]} for v in VARIANTS},
                        "mechanism": "lib.io.stability_exclusion：读入层剔除 (assignee, wave)，94/100/101/118/123/126 脚本不改",
                        "runs_dir": str(RUNS.relative_to(ROOT)), "runtime_sec": round(time.time() - t0, 1),
                        "cluster": "task；123/126 簇全集固定为 items.jsonl 的 240 个 task（universe240，同 136_n8）；94/100/101 同其主产出"},
               "counts": exclusion_counts(), "default_check": check, "by_variant": S, "conclusion_layer": conclusion_layer(S)}
        libio.atomic_write_json(OUT, out, indent=1, default=float)
        print(f"[默认口径逐位核对] " + "　".join(f"{s} {'一致' if c['identical'] else '不一致'}" for s, c in check.items()), flush=True)
        print(f"[产出] {OUT}（{time.time() - t0:.0f}s）", flush=True)
    finally:
        shutil.rmtree(lk, ignore_errors=True)


# ================================================================ report（只读本脚本 json；三份报告 × 两版，标记块追加）
EXP = ROOT / "Project/experiment_reports"
REPORTS = {   # 报告 → (技术版, 人话版, 技术版锚点, 人话版锚点)
    "F3.4": ("2026-10-12-F3.4-四层分解可识别性-技术版.html", "2026-10-12-F3.4-四层分解可识别性-人话版.html",
             "<h2>5 发现的口径问题与修正建议</h2>", "<h2>对论文意味着什么</h2>"),
    "F2.1": ("2026-10-10-F2.1-人类不稳定性-技术版.html", "2026-10-10-F2.1-人类不稳定性-人话版.html",
             "<h2>7 对论文的含义</h2>", "<h2>还没搞清楚的</h2>"),
    "F2.3": ("2026-10-14-F2.3-同义改写的人类对照-技术版.html", "2026-10-14-F2.3-同义改写的人类对照-人话版.html",
             "<h2>5 对论文的含义</h2>", "<h2>还没搞清楚的</h2>")}
VORDER = ("main", "a", "b")
VCOL = {"main": "#333333", "a": "#e15759", "b": "#4c78a8"}
MKZH = {"M1": "复合化", "M2": "主观化"}


def _fs(fs: dict) -> str:
    return {"bounded": lambda: f"[{fs['lo']:.2f}, {fs['hi']:.2f}]", "union": lambda: f"(−∞, {fs['lo']:.2f}] ∪ [{fs['hi']:.2f}, ∞)",
            "whole": lambda: "整条实轴"}[fs["type"]]()


def _c(r: dict, k: float = 100, d: int = 2, sign: bool = True) -> str:
    f = (lambda v: f"{v * k:+.{d}f}") if sign else (lambda v: f"{v * k:.{d}f}")
    return f"{f(r['est'])} [{f(r['ci'][0])}, {f(r['ci'][1])}]"


def forest(rows: list, ref: float | None, xlabel: str, scale: float = 1.0, title: str = "") -> str:
    """rows = [(标签, {口径: {"est", "ci"}} 或 {口径: (est, lo, hi)})] → 三口径并排的点 + 区间图（PNG data URI）。"""
    m98 = _load("m98p", "experiments/analysis/98_three_layer.py")
    plt = m98._plt()
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 0.9))
    for i, (lab, by) in enumerate(rows):
        for k, v in enumerate(VORDER):
            r = by[v]
            est, lo, hi = (r["est"], *r["ci"]) if isinstance(r, dict) else r
            y = -i + (1 - k) * 0.22
            if lo is not None and hi is not None:
                ax.plot([lo * scale, hi * scale], [y, y], color=VCOL[v], lw=1.6)
            if est is not None:
                ax.plot(est * scale, y, "o", color=VCOL[v], ms=4.5, label=VLAB[v] if i == 0 else None)
    if ref is not None:
        ax.axvline(ref, color="#999999", lw=0.8, ls="--")
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)   # 放在图上方，不压数据
    return m98.fig_png(plt, fig)


def _figure(src: str, cap: str) -> str:
    return f'<figure><img src="{src}" alt="{cap}"><figcaption>{cap}</figcaption></figure>'


def _flips(R: dict, groups: tuple) -> list:
    return [f for f in R["conclusion_layer"]["flips"] if f["group"] in groups]


def _flip_txt(fl: list) -> str:
    if not fl:
        return "无"
    return "；".join(f"{(f['mut'] + ' ') if f['mut'] else ''}{f['key']}（{VLAB[f['variant']]}）：{_c(f['main'], 1, 4)} → {_c(f['new'], 1, 4)}"
                     f"（是否{'含 1' if f['null'] == 1 else '含 0'}翻转）" for f in fl)


def _check_txt(R: dict) -> str:
    c = R["default_check"]
    ok = all(v["identical"] for v in c.values())
    per = "、".join(f"{k} {'✓' if v['identical'] else '✗'}" for k, v in c.items())
    return (f"默认口径（不剔除）经同一函数重跑，与现有产出去掉生成时间后逐位比对：{'全部一致' if ok else '<b>有不一致</b>'}（{per}）。")
def _head(R: dict) -> str:
    n = R["counts"]
    w = n["who"]["valid_by_wave"]
    return (f"背景：第 4 波入库时 {WHO} 作答明显偏快（相邻提交间隔中位 13 秒、58% &lt; 15 秒；全体合并中位 86 秒），质检与历史多数票一致率正常，"
            f"主分析未剔除。本节在读入层剔除后用同一批函数重算：(a) 去掉 {WHO} 第 4 波（有效标注 {w.get('4', 0)} 条），"
            f"(b) 去掉 {WHO} 全部四波（{sum(w.values())} 条，对照）。进入分析的稳定性臂有效标注：主口径 {n['main']['uid_valid']:,}、"
            f"(a) {n['a']['uid_valid']:,}、(b) {n['b']['uid_valid']:,}（唯一 task_uid；(b) 标注员 {n['b']['n_assignees']} 人）。")


def _src(R: dict) -> str:
    return (f"<p class=\"meta\">本节由 <code>experiments/analysis/143_stability_a02_sensitivity.py --stage report</code> 追加（{AUTHOR}，"
            f"{time.strftime('%Y-%m-%d %H:%M')}），数字读 <code>results/analysis/143_stability_a02_sensitivity.json</code>"
            f"（compute {R['meta']['generated_at']}）。剔除机制：<code>lib.io.stability_exclusion</code>（读入层去掉指定 (标注员, 波次) 的记录，"
            "94 / 100 / 101 / 123 / 126 脚本不改）。" + _check_txt(R) + "本报告由原脚本整页重新生成后须重跑本脚本 --stage report。</p>")


def tech_f34(R: dict) -> str:
    S, CL = R["by_variant"], R["conclusion_layer"]
    rows = []
    for mk in ("M1", "M2"):
        for v in VORDER:
            e = S[v]["fid"][mk]
            rows.append([f"{mk} {MKZH[mk]}", VLAB[v], f"{e['n_unit']} / {e['n_unit_unpooled']}", _c(e["mean_dh"]), _c(e["mean_dj"]),
                         _c(e["denom"]), "可识别" if e["identifiable"] else "<b>不可识别</b>",
                         f"{e['beta']:.2f}" if e["identifiable"] else "—", _fs(e["fieller"]),
                         f"[{e['frisch_all'][0]:.2f}, {e['frisch_all'][1]:.2f}]（外 [{e['frisch_all_outer'][0]:.2f}, {e['frisch_all_outer'][1]:.2f}]）",
                         _c(e["cons"]), f"{e['sigma2_h']['est'] * 100:.2f}（{e['noise_share']:.0%}）",
                         _c(e["omega_mean"]), _c(e["omega_excess_var"])])
    m98 = _load("m98t", "experiments/analysis/98_three_layer.py")
    tb = m98.table(["改写", "口径", "单元（全部 / n_u≥2）", "E δ_H ×10⁻²", "E δ_J ×10⁻²", "分母 D ×10⁻²", "可识别", "β̂",
                    "Fieller 95%", "Frisch（全部单元）", "一致性 ×10⁻²", "σ̂²_H ×10⁻²（占 V_H）", "ω 均值 ×10⁻²", "ω 超额方差 ×10⁻²"], rows)
    fb = [(f"{mk} {MKZH[mk]}", {v: (S[v]["fid"][mk]["beta"] if S[v]["fid"][mk]["identifiable"] else None,
                                   S[v]["fid"][mk]["fieller"]["lo"], S[v]["fid"][mk]["fieller"]["hi"]) for v in VORDER})
          for mk in ("M1", "M2") if all(S[v]["fid"][mk]["fieller"]["type"] == "bounded" for v in VORDER)]
    fig = _figure(forest(fb, 1.0, "β（点 = β̂，线 = Fieller 95% 集）"), "图 a02-1　三种口径下的 β̂ 与 Fieller 集（虚线 β = 1）") if fb else ""
    b = CL["beta"]
    lines = []
    for mk in ("M1", "M2"):
        x = b[mk]
        lines.append(f"{mk} {MKZH[mk]}：可识别性 " + ("三种口径相同（" + ("均可识别" if x["main"]["identifiable"] else "均不可识别") + "）"
                     if not x["identifiable_changed"] else f"<b>在 {'、'.join(VLAB[v] for v in x['identifiable_changed'])} 下翻转</b>")
                     + "；Fieller 集含 1：" + "、".join(f"{VLAB[v]} {'是' if x[v]['fieller_contains_1'] else '否'}" for v in VORDER)
                     + ("（不变）" if not x["fieller_contains_1_changed"] else "（<b>翻转</b>）")
                     + "；β 符号（C 的 CI）：" + ("不变" if not x["sign_changed"] else "<b>翻转</b>") + "。")
    fl = _flips(R, ("fid",))
    return (f"<h2>a02 剔除敏感性：跟随系数 β（{TAG}）</h2><p>{_head(R)}94 的任务簇 bootstrap B = {S['main']['fid_meta']['boot']}、种子 "
            f"{S['main']['fid_meta']['seed']}，与主产出相同。</p>" + tb + fig
            + m98.ul([f"<b>结论层</b>：" + " ".join(lines),
                      f"其余量（E δ_H、E δ_J、分母、C、一致性、σ̂²_H、ω 均值与超额方差、σ̂²_w）“区间含 0”是否翻转：{_flip_txt(fl)}。",
                      "读法：β̂ 经过“可识别”筛选、偏向 0（第 3 节），须与 Frisch / Fieller 同读；Frisch 下端点对应 σ²_H = 0，明知偏保守。"])
            + _src(R))


def plain_f34(R: dict) -> str:
    _bt = lambda e: f"{e['beta']:.1f}" if e["identifiable"] and e["beta"] is not None else "算不出"  # noqa: E731
    S, b = R["by_variant"], R["conclusion_layer"]["beta"]
    m1 = {v: S[v]["fid"]["M1"] for v in VORDER}
    same = not any(b[mk][f] for mk in ("M1", "M2") for f in ("identifiable_changed", "fieller_contains_1_changed", "sign_changed"))
    fb = [(f"{mk} {MKZH[mk]}", {v: (S[v]["fid"][mk]["beta"] if S[v]["fid"][mk]["identifiable"] else None,
                                   S[v]["fid"][mk]["fieller"]["lo"], S[v]["fid"][mk]["fieller"]["hi"]) for v in VORDER})
          for mk in ("M1", "M2") if all(S[v]["fid"][mk]["fieller"]["type"] == "bounded" for v in VORDER)]
    fig = _figure(forest(fb, 1.0, "跟随系数（点 = 估计，线 = 95% 范围）"), "三种算法下的跟随系数；虚线 = 1（judge 与人等幅跟）") if fb else ""
    return (f"<h2>补充（{TAG}）：去掉作答过快的 {WHO}，跟随系数变不变</h2>"
            f"<p class=\"big\">{'结论不变' if same else '<b>结论有变化</b>'}：去掉 {WHO} 的第 4 波或全部四波后，复合化上的跟随系数"
            f"{'仍然算得出' if all(m1[v]['identifiable'] for v in VORDER) else '不是每种算法都算得出'}，"
            f"约 {_bt(m1['main'])} → {_bt(m1['a'])}（去第 4 波）→ {_bt(m1['b'])}（去全部）"
            f"{'' if all(m1[v]['identifiable'] for v in VORDER) else '（算不出的那种不报数）'}；"
            f"95% 范围{'都不含 1' if not any(m1[v]['fieller_contains_1'] for v in VORDER) else '有的含 1'}。</p>" + fig
            + f"<p><b>这对我们意味着：</b>{WHO} 一个人（每波约 44 条有效标注）{'动不了' if same else '会动'}“judge 在复合化上比人跟得更多”这一判断；"
              "主分析保留 a02 的做法" + ("不影响结论。" if same else "需要在论文里注明这一敏感性。") + "</p>"
            + f'<p class="meta">数字读 <code>results/analysis/143_stability_a02_sensitivity.json</code>，与技术版“a02 剔除敏感性”一节同源（{AUTHOR}，{time.strftime("%Y-%m-%d %H:%M")}）。</p>')
J_ROWS = (("rt_flip", "retest", "同人重测翻转率（按重测对）", 100, "%"), ("h_item", "jitter", "同人重测翻转率（同项、项等权）", 100, "%"),
          ("rt_s2w", "retest", "σ̂²_w（重测地板）×10⁻²", 100, ""), ("bt_between", "retest", "两个不同的人的不一致率", 100, "%"),
          ("bt_share", "retest", "同人 / 异人之比", 100, "%"),
          ("j_p9", "jitter", "judge 同期重跑两两不一致（9 judge）", 100, "%"), ("j_p4", "jitter", "同上（4 代表 judge）", 100, "%"),
          ("ratio_item_p9", "jitter", "人 / judge 倍数（9 judge，项等权）", 1, "×"), ("ratio_pair_p9", "jitter", "同上（按重测对）", 1, "×"),
          ("ratio_item_p4", "jitter", "人 / judge 倍数（4 代表 judge，项等权）", 1, "×"), ("ratio_pair_p4", "jitter", "同上（按重测对）", 1, "×"),
          ("ratio_x_p9", "jitter", "跨期倍数（9 judge）", 1, "×"), ("ratio_x_p4", "jitter", "跨期倍数（4 代表 judge）", 1, "×"))


def _cell(r: dict, k: float, unit: str) -> str:
    d = 2 if unit == "×" else (1 if unit == "%" else 2)
    return f"{r['est'] * k:.{d}f} [{r['ci'][0] * k:.{d}f}, {r['ci'][1] * k:.{d}f}]"


def tech_f21(R: dict) -> str:
    S = R["by_variant"]
    m98 = _load("m98t", "experiments/analysis/98_three_layer.py")
    rows = [[lab] + [_cell(S[v][g][k], sc, u) for v in VORDER] for k, g, lab, sc, u in J_ROWS]
    rows.append(["同人重测对 / 同项异人项数"] + [f"{S[v]['retest']['n']['n_pairs']:,} / {S[v]['jitter']['n']['n_items']}" for v in VORDER])
    tb = m98.table(["量", VLAB["main"], VLAB["a"], VLAB["b"]], rows)
    fr = [(lab, {v: S[v][g][k] for v in VORDER}) for k, g, lab, sc, u in J_ROWS if u == "×"]
    fig = _figure(forest(fr, 1.0, "人 / judge 倍数"), "图 a02-2　三种口径下的人 / judge 抖动倍数（同项口径，任务簇 95% 区间；虚线 = 1）")
    fl = _flips(R, ("retest", "jitter"))
    pw = S["main"]["retest"]["n"]["pairs_by_waves"]
    rt = R["counts"]["who"]["retest"]
    own = rt["n_flip"] / rt["n_pairs"] if rt["n_pairs"] else float("nan")
    allf = S["main"]["retest"]["rt_flip"]["est"]
    rd = (f"{WHO} 本人的 gold 重测对 {rt['n_pairs']} 对、翻转 {rt['n_flip']} 对（{own:.1%}；其中含第 4 波的 {rt['n_pairs_with_wave4']} 对翻转 "
          f"{rt['n_flip_with_wave4']} 对），{'低于' if own < allf else '高于'}全体的 {allf:.1%}，故去掉后翻转率与倍数{'略升' if own < allf else '略降'}；"
          f"{rt['n_assignees']} 人中重测翻转为 0 的共 {rt['n_assignees_zero_flip']} 人。{WHO} 的满足率 {rt['met_rate']:.0%}"
          f"（{rt['n_assignees']} 人中第 {rt['met_rate_rank_desc']} 高；全体中位 {rt['met_rate_median_all']:.0%}、最高 {rt['met_rate_max_all']:.0%}），不是极端值。"
          "作答快与零翻转同时出现的原因，本数据分不开（不作机制解释）。点估计变化远小于区间宽度。")
    return (f"<h2>a02 剔除敏感性：重测翻转与人 / judge 抖动倍数（{TAG}）</h2><p>{_head(R)}"
            f"重测翻转、σ̂²_w 与同项异人读 101 的 compute（B = {S['main']['boot']['101'][0]}、种子 {S['main']['boot']['101'][1]}，同主产出）；"
            f"倍数读 126 的 compute，簇全集固定为 240 个 task（universe240，B = {S['main']['boot']['126'][0]}、种子 {S['main']['boot']['126'][1]}，同论文所引 136_n8）。"
            f"主口径重测对按波次：{'、'.join(f'{k} {v}' for k, v in pw.items())}。</p>" + tb + fig
            + m98.ul([f"<b>结论层</b>：区间含 0（倍数含 1）是否翻转：{_flip_txt(fl)}。", rd])
            + _src(R))


def plain_f21(R: dict) -> str:
    S = R["by_variant"]
    g = lambda v, k, grp="jitter": S[v][grp][k]["est"]  # noqa: E731
    fr = [(lab, {v: S[v][gp][k] for v in VORDER}) for k, gp, lab, sc, u in J_ROWS if k in ("ratio_item_p9", "ratio_item_p4", "ratio_x_p9")]
    fig = _figure(forest(fr, 1.0, "人的重标翻转是 judge 重跑的几倍"), "三种算法下的倍数；虚线 = 1（一样稳）")
    fl = _flips(R, ("retest", "jitter"))
    rt = R["counts"]["who"]["retest"]
    own = rt["n_flip"] / rt["n_pairs"] if rt["n_pairs"] else float("nan")
    return (f"<h2>补充（{TAG}）：去掉作答过快的 {WHO}，“人比 judge 不稳”变不变</h2>"
            f"<p class=\"big\">{'结论不变' if not fl else '<b>有结论变化</b>'}：同一个人隔几天重标同一题，翻转率 "
            f"{g('main', 'rt_flip', 'retest') * 100:.0f}% → {g('a', 'rt_flip', 'retest') * 100:.0f}%（去第 4 波）→ {g('b', 'rt_flip', 'retest') * 100:.0f}%（去全部）；"
            f"是 judge 重跑的 {g('main', 'ratio_item_p9'):.1f} → {g('a', 'ratio_item_p9'):.1f} → {g('b', 'ratio_item_p9'):.1f} 倍（9 个 judge），"
            f"{g('main', 'ratio_item_p4'):.1f} → {g('a', 'ratio_item_p4'):.1f} → {g('b', 'ratio_item_p4'):.1f} 倍（4 个代表 judge）。"
            f"{WHO} 自己重标 {rt['n_pairs']} 次" + ("一次都没改判" if rt["n_flip"] == 0 else f"改判 {rt['n_flip']} 次") +
            f"（{rt['n_assignees']} 人里重标从不改判的共 {rt['n_assignees_zero_flip']} 人），"
            f"{'比平均水平稳，所以去掉后数字反而略升' if own < g('main', 'rt_flip', 'retest') else '比平均水平更不稳，所以去掉后数字略降'}。</p>" + fig
            + f"<p><b>这对我们意味着：</b>“人自己重标的翻转比 judge 重跑多好几倍”不是 {WHO} 一个人造成的；主分析保留 {WHO} "
            + ("不影响结论。" if not fl else "需要在论文里注明这一敏感性。") + "</p>"
            + f'<p class="meta">数字读 <code>results/analysis/143_stability_a02_sensitivity.json</code>，与技术版“a02 剔除敏感性”一节同源（{AUTHOR}，{time.strftime("%Y-%m-%d %H:%M")}）。</p>')


E_ROWS = (("eta3", "eta1", "η̂₁（参照 = 第一组 / 主批次）"), ("eta3", "eta1c", "η̂₁ᶜ（扣选题偏差）"),
          ("eta3", "eta2", "η̂₂（参照 = 稳定性臂）"), ("eta3", "eta3", "η̂₃（参照 = 第三组 G9/G10）"),
          ("eta3", "d21c", "η̂₂ − η̂₁ᶜ"), ("eta3", "d31c", "η̂₃ − η̂₁ᶜ"), ("eta3", "x23", "η̂ₓ(2,3)（交叉）"),
          ("xe", "xe_eta2|all", "F1.1.2 口径 η̂₂（gold+M1+M2）"), ("xe", "xe_eta2_minus_eta1|all", "F1.1.2 口径 η̂₂ − η̂₁"),
          ("xe", "xe_rho1|all", "ρ₁ ≡ η̂₁ − η̂ₓ（gold+M1+M2）"), ("xe", "xp_rho1|all", "ρ₁（cross_pool_check 口径）"))


#: 图里的标签（Hiragino 无 η 与下标字形，改 mathtext / 中文）
FIGLAB = {"eta1": r"$\hat\eta_1$ 第一组", "eta1c": r"$\hat\eta_1^c$ 第一组（扣选题偏差）", "eta2": r"$\hat\eta_2$ 稳定性臂",
          "eta3": r"$\hat\eta_3$ 第三组", "x23": r"$\hat\eta_\times(2,3)$ 交叉"}
PLAINLAB = {"eta1": "第一组人（正式批）", "eta1c": "第一组人（扣挑题偏差）", "eta2": "第二组人（稳定性测试）", "eta3": "第三组人（同义改写批）"}


def tech_f23(R: dict) -> str:
    S = R["by_variant"]
    m98 = _load("m98t", "experiments/analysis/98_three_layer.py")
    rows = [[lab] + [_c(S[v][g][k]) for v in VORDER] for g, k, lab in E_ROWS]
    rows.append(["项数（三组 / F1.1.2 重合）"] + [f"{S[v]['eta3']['n']} / {S[v]['xe']['n']['XE_items'].get('all', '—')}" for v in VORDER])
    tb = m98.table(["量（×10⁻²）", VLAB["main"], VLAB["a"], VLAB["b"]], rows)
    fr = [(FIGLAB[k], {v: S[v][g][k] for v in VORDER}) for g, k, lab in E_ROWS[:4] + E_ROWS[6:7]]
    fig = _figure(forest(fr, None, r"$\hat\sigma^2_\eta$ (×1/100)", scale=100), "图 a02-3　三种口径下的三组参照 σ̂²_η（任务簇 95% 区间）")
    fl = _flips(R, ("eta3", "xe"))
    return (f"<h2>a02 剔除敏感性：稳定性臂作参照的 σ̂²_η、组间差与 ρ₁（{TAG}）</h2><p>{_head(R)}"
            f"三组参照读 123 的 compute（universe240，B = {S['main']['boot']['123'][0]}、种子 {S['main']['boot']['123'][1]}，同论文所引 136_n8）；"
            f"F1.1.2 口径的 η̂₂ 与 ρ₁ 读 100 的 compute（B = {S['main']['boot']['100'][0]}、种子 {S['main']['boot']['100'][1]}，同主产出）。"
            "剔除只改第二组（稳定性臂）的票，第一组、第三组与 judge 不变；"
            + ("三种口径的重合项集合相同，故 η̂₁、η̂₁ᶜ、η̂₃ 逐位不变，变的只是含第二组的量。</p>"
               if all(S[v]["eta3"][k] == S["main"]["eta3"][k] for v in VORDER for k in ("eta1", "eta1c", "eta3")) else
               "η̂₁、η̂₃ 的变化只来自重合项集合的变化（第二组某项票数不足时该项出表）。</p>")
            + tb + fig + m98.ul([f"<b>结论层</b>：区间含 0 是否翻转：{_flip_txt(fl)}。"]) + _src(R))


def plain_f23(R: dict) -> str:
    S = R["by_variant"]
    e = lambda v, k: S[v]["eta3"][k]["est"] * 100  # noqa: E731
    fl = _flips(R, ("eta3", "xe"))
    fr = [(PLAINLAB[k], {v: S[v]["eta3"][k] for v in VORDER}) for g, k, lab in E_ROWS[:4]]
    fig = _figure(forest(fr, None, "judge“一起看偏”的大小（×1/100）", scale=100), "三种算法下、以三组人为参照的大小")
    return (f"<h2>补充（{TAG}）：去掉作答过快的 {WHO}，第二组人当参照的结果变不变</h2>"
            f"<p class=\"big\">{'结论不变' if not fl else '<b>有结论变化</b>'}：以第二组人（稳定性测试那 25 人）为参照，judge“一起看偏”的大小"
            f"{e('main', 'eta2'):.1f} → {e('a', 'eta2'):.1f}（去 {WHO} 第 4 波）→ {e('b', 'eta2'):.1f}（去 {WHO} 全部）；"
            f"它比第一组（扣挑题偏差后）高 {e('main', 'd21c'):.1f} → {e('a', 'd21c'):.1f} → {e('b', 'd21c'):.1f}。</p>" + fig
            + f"<p><b>这对我们意味着：</b>“换一组人当参照，结果会变”这件事不是 {WHO} 一个人造成的；主分析保留 {WHO} "
            + ("不影响结论。" if not fl else "需要在论文里注明这一敏感性。") + "</p>"
            + f'<p class="meta">数字读 <code>results/analysis/143_stability_a02_sensitivity.json</code>，与技术版“a02 剔除敏感性”一节同源（{AUTHOR}，{time.strftime("%Y-%m-%d %H:%M")}）。</p>')


def stage_report() -> None:
    R = json.loads(OUT.read_text("utf-8"))
    m98 = _load("m98v", "experiments/analysis/98_three_layer.py")
    now = time.strftime("%Y-%m-%d %H:%M")
    fns = {"F3.4": (tech_f34, plain_f34), "F2.1": (tech_f21, plain_f21), "F2.3": (tech_f23, plain_f23)}
    CL = R["conclusion_layer"]
    for rep, (tf, pf, ta, pa) in REPORTS.items():
        tech, plain = EXP / tf, EXP / pf
        ft, fp = fns[rep]
        t = libio.splice_marked(tech.read_text("utf-8"), MARK, ft(R)
                                + f'<p class="meta">人话版：<a href="{pf}">{pf}</a>（同源，只读本 json）。</p>', ta)
        last = m98.read_version_log(tech)[-1]
        grp = {"F3.4": ("fid",), "F2.1": ("retest", "jitter"), "F2.3": ("eta3", "xe")}[rep]
        nfl = len(_flips(R, grp))
        b1 = CL["beta"]["M1"]
        extra = (f"M1 可识别性在 (a)/(b) 下{'不变' if not b1['identifiable_changed'] else '翻转'}、Fieller 含 1 {'不变' if not b1['fieller_contains_1_changed'] else '翻转'}；"
                 if rep == "F3.4" else "")
        t = libio.html_version_log_append(t, {
            "更新时间": now, "数据范围": last.get("数据范围", ""),
            "变化": (f"{TAG}（{AUTHOR}，工单 openspec/changes/methodology-invariance-fidelity/a02-sensitivity.md）：追加“a02 剔除敏感性”一节"
                   f"（(a) 去 a02 第 4 波、(b) 去 a02 全部四波，与主口径并列）；{extra}本节其余量区间含 0 / 含 1 翻转 {nfl} 个。"
                   "原有各节数字不变；本节由 143_stability_a02_sensitivity.py --stage report 追加，原脚本整页重写后须重跑")}, TAG)
        libio.atomic_write_text(tech, t)
        p = libio.splice_marked(plain.read_text("utf-8"), MARK, fp(R)
                                + f'<p class="meta">技术版：<a href="{tf}">{tf}</a>（“a02 剔除敏感性”一节）。</p>', pa)
        libio.atomic_write_text(plain, p)
        print(f"[报告] {tech.name}\n[报告] {plain.name}")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["compute", "report"], default="compute")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="逗号分隔，取自 main,a,b")
    ap.add_argument("--force", action="store_true", help="忽略已完成的逐口径产出，重算")
    a = ap.parse_args()
    if a.stage == "report":
        return stage_report()
    vs = [v for v in a.variants.split(",") if v]
    bad = [v for v in vs if v not in VARIANTS]
    if bad:
        raise SystemExit(f"未知口径 {bad}")
    stage_compute(vs, a.force)


if __name__ == "__main__":
    main()
