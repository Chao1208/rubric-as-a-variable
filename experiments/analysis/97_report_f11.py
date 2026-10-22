#!/usr/bin/env python3
"""F1.1 实验报告：正式批 G1–G<N> 人类标注与 judge 一致性（分析 + 作图 + 生成自包含 html）。

撰写者：develop agent（主 session 派发）　时间：2026-10-09 20:50
2026-10-10 15:35（develop agent（主 session 派发））：G8 先于 G7 回收，批次名改用 96.span_name /
tag_of（G1–G6+G8 → tag g1-6_8），不把缺 G7 的集合误称 G1–G8；"六批"等写死的措辞改为按批数生成。

实验报告是活文档：新批次（G7/G8…）经 53 解析、96 合并后，按下列顺序重跑即更新**同一份**报告，
报告头部的"版本记录"自动追加一行（数据范围、哪些数字变了）。
    1  .venv/bin/python experiments/analysis/96_merge_g1g6.py
    2  tmux：46 主规格   46_mixed_effects.py --human <96 主口径> --tag _<tag> --panel v1.2
       tmux：46 去近重复 46_mixed_effects.py --human <96 excl-dup> --tag _<tag>_excl-dup --panel v1.2
    3  tmux：本脚本 --stage compute（逐批 AME + 联合任务簇重抽检验，约 20 分钟）
    4  本脚本（缺省 --stage report，约 3 分钟）→ 生成 / 更新 html
   第 2、3 步未完成时第 4 步照样出报告，对应节标"待完成"并写明产出路径；完成后重跑第 4 步即可。

批次与口径
    · 批次不写死：`lib.io.latest_batch_files()` 自动发现每组最新解析件，tag = `96.tag_of()`
      （G1–G6 → g1g6）；人类终标一律读 96 的合并件（5 人多数票、无严格多数剔除），不并入 876。
    · judge = grid v1.2 分析面板 9 个（`lib.grid.panel`），主网格 percriterion_cot_zh_v1 / temp=0 / k=1；
      长表由 46 的 `build_long()` 构造（经 65 的 `load_df()`），非 ok / CANNOT_ASSESS 判定丢弃，与 46 同口径。
    · 一切 CI = 95% 百分位 cluster bootstrap，簇 = 真 task（items.jsonl 的 task_id），B = 2000，
      seed 固定；两子集之差用**同一组重抽 task** 联合计算（各批共享 task，独立重抽会高估方差）。
    · 公式全部调 lib：α = `stats.krippendorff_alpha_nominal`（名义三类：满足/不满足/无法判定），
      均值 CI = `stats.bootstrap_mean_ci`，任意统计量 CI = `stats.bootstrap_stat_ci`，
      错误归因 = `formulas.error_attribution_shares`，条件错误率与 RR = `stats.conditional_error_rates`，
      单标注员基线 = `formulas.single_annotator_baseline`；AME 走 46 的 `analyse_main`（65 的 `ame_block`）
      与 65 的 `Fitter`（`formulas.ame_pp`），批间异质性 Wald 用 46 的 `boot_wald`（bootstrap 协方差）。
    · 报告与产出不含标注员真名（96 合并件本身不含 annotator 字段）。

产出
    results/analysis/97_f11_ame_<tag>.json            compute 阶段（逐批 AME、异质性、旧/新批差）
    results/analysis/97_f11_stats_<tag>.json          report 阶段的全部数字（报告里的数都从这里出）
    Project/experiment_reports/2026-10-09-F1.1-G1至G6标注与judge一致性.html   报告（--out 可改）

用法（工作区根目录）
    .venv/bin/python experiments/analysis/97_report_f11.py [--stage compute|report] [--groups G1,...]
"""
from __future__ import annotations

import argparse
import base64
import html
import importlib.util
import io as _io
import json
import re
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas, grid as libgrid, io as libio, labels as lib, stats as libstats  # noqa: E402

LABEL_D = REPO / "data/human_labels"
ITEMS_F = REPO / "data/items.jsonl"
OUT_D = REPO / "results/analysis"
PAPER46 = OUT_D / "46_mixed_effects_v12.json"          # 论文当前所用的 876+G1–G4 口径（v1.2 面板）
REPORT_DEFAULT = ROOT / "Project/experiment_reports/2026-10-09-F1.1-G1至G6标注与judge一致性.html"
AUTHOR = "develop agent（主 session 派发）"
OLD = ["G1", "G2", "G3", "G4"]                          # 已进论文当前口径的四组
MUTS = ["base", "M1", "M2", "M3", "M4", "M5"]
MUTS5 = MUTS[1:]
B = 2000
SEED = 20260909
PANEL = "v1.2"
LABS3 = [lib.ZH_MET, lib.ZH_UNMET, lib.ZH_CA]

FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                     "axes.unicode_minus": False, "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})
C_OLD, C_NEW, C_ALL, C_PAPER, C_GREY = "#3b6ea8", "#d9822b", "#2f2f2f", "#8a8a8a", "#c9c9c9"
C_CONS = {5: "#2f6f4f", 4: "#8fbf9f", 3: "#e3c27a"}
C_LAB = {lib.ZH_MET: "#4c78a8", lib.ZH_UNMET: "#e45756", lib.ZH_CA: "#bab0ac"}


def load_module(name: str, rel: str):
    """importlib 加载数字开头的脚本（main() 均有 __main__ 守卫，不会写盘）。"""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mut_label(m: str) -> str:
    return "gold" if m == "base" else f"{m} {formulas_name(m)}"


def formulas_name(m: str) -> str:
    from lib import ids
    return ids.MUT_NAME_ZH["gold" if m == "base" else m]


def rng_for(name: str):
    """每个统计量一个由名字派生的固定种子：增删别的统计量不改变它的 CI。"""
    return np.random.default_rng([SEED, zlib.crc32(name.encode("utf-8"))])


def _nan(x):
    return float("nan") if x is None else float(x)


# ------------------------------------------------------------------ 上下文
class Ctx:
    """批次、合并终标、item 表与 judge 长表。"""

    def __init__(self, groups=None):
        self.m96 = load_module("p96", "experiments/analysis/96_merge_g1g6.py")
        self.m46 = load_module("m46", "experiments/analysis/46_mixed_effects.py")
        self.m65 = load_module("p65", "experiments/analysis/65_ame_by_subbatch.py")
        self.files = libio.latest_batch_files(LABEL_D, groups)
        self.G = list(self.files)
        self.tag = self.m96.tag_of(self.G)
        self.P = self.m96.out_paths(self.tag)
        if not self.P["main"].exists():
            sys.exit(f"[错误] 缺合并件 {self.P['main']}，先跑 96_merge_g1g6.py")
        self.merge = json.loads(self.P["report"].read_text(encoding="utf-8"))
        if self.merge.get("groups") != self.G:
            sys.exit(f"[错误] 合并报告的组 {self.merge.get('groups')} ≠ 当前发现的 {self.G}，先重跑 96")
        self.NEW = [g for g in self.G if g not in OLD]
        self.name_old = "G1–G4"
        # 批次名用 96.span_name（缺组时为 G1–G6+G8，不误称 G1–G8）
        self.name_new = self.m96.span_name(self.NEW) if self.NEW else None
        self.name_all = self.m96.span_name(self.G)
        self.models = libgrid.panel(PANEL)
        items = libio.load_items(ITEMS_F, add_strength=False)
        rows = libio.read_jsonl(self.P["main"])
        self.H = pd.DataFrame([{
            "item_id": r["item_id"], "group": f"G{r['batch'] - 100}", "mutation": r["mutation"],
            "variant": r["variant"], "final_label": r["final_label"], "n_agree": int(r["n_agree"]),
            "task": items[r["item_id"]]["task_id"], "labels": [a["判定"] for a in r["annotations"]]}
            for r in rows])
        assert self.H["item_id"].is_unique
        human, _, df = self.m65.load_df(self.m46, self.P["main"])
        assert self.m46.MODELS == self.models
        df["group"] = df["source"]
        self.df = df
        self.dropped_nonok = df.attrs.get("nonok", {})

    def subsets(self) -> dict:
        s = {g: {g} for g in self.G}
        s[self.name_old] = set(OLD)
        if self.NEW:
            s[self.name_new] = set(self.NEW)
        s[self.name_all] = set(self.G)
        return s

    @property
    def p_ame(self) -> Path:
        return OUT_D / f"97_f11_ame_{self.tag}.json"

    @property
    def p_stats(self) -> Path:
        return OUT_D / f"97_f11_stats_{self.tag}.json"

    @property
    def p46(self) -> Path:
        return OUT_D / f"46_mixed_effects_{self.tag}.json"

    @property
    def p46_dedup(self) -> Path:
        return OUT_D / f"46_mixed_effects_{self.tag}_excl-dup.json"


# ================================================================ compute 阶段
def stage_compute(c: Ctx) -> None:
    """逐子集 AME（46 主规格，经 65.ame_block）+ 联合任务簇重抽：批间异质性 Wald、旧/新批差。"""
    t0 = time.time()
    m46, m65, df = c.m46, c.m65, c.df
    sub = lambda srcs: df[df["source"].isin(srcs)].reset_index(drop=True)  # noqa: E731
    out = {"meta": {"script": "experiments/analysis/97_report_f11.py --stage compute", "author": AUTHOR,
                    "generated_at": time.strftime("%Y-%m-%d %H:%M"), "tag": c.tag, "groups": c.G,
                    "human_file": str(c.P["main"].relative_to(ROOT)), "panel": PANEL, "B": B, "seed": SEED,
                    "cluster": "task"},
           "per_subset": {}}
    for name, srcs in c.subsets().items():
        out["per_subset"][name] = m65.ame_block(m46, sub(srcs), B, SEED)
        m65._log(name, out["per_subset"][name])

    # 联合任务簇重抽：同一组 task 下逐组重拟合，得每组 AME 的联合分布
    names = list(c.G) + [c.name_old] + ([c.name_new] if c.NEW else [])
    pu = m65.panel_unanimity(df)
    F = {n: m65.Fitter(m46, sub(c.subsets()[n]), pu) for n in names}
    point = {n: F[n].ame(F[n].fit()) for n in names}
    tasks = sorted(df["task"].unique())
    rng = np.random.default_rng(SEED + 97)
    draws, fails = {n: [] for n in names}, Counter()
    for b in range(B):
        picked = [tasks[j] for j in rng.choice(len(tasks), size=len(tasks), replace=True)]
        for n in names:
            ii, _ = F[n].resample(picked)
            try:
                p = F[n].fit(ii)
                a = F[n].ame(p) if np.all(np.isfinite(p)) else None
            except Exception:
                a = None
            fails[n] += a is None
            draws[n].append(a)
        if (b + 1) % 200 == 0:
            print(f"  联合重抽 {b + 1}/{B}（{time.time() - t0:.0f}s）", flush=True)
    ok = [b for b in range(B) if all(draws[n][b] is not None for n in names)]

    def mat(n, m):
        return np.array([draws[n][b][m] for b in ok])

    het = {}
    ref = c.G[0]
    for m in MUTS5 + ["全部突变"]:
        ms = MUTS5 if m == "全部突变" else [m]
        cols = [(g, mm) for mm in ms for g in c.G[1:]]
        D = np.column_stack([mat(g, mm) - mat(ref, mm) for g, mm in cols])
        d0 = np.array([point[g][mm] - point[ref][mm] for g, mm in cols])
        w = m46.boot_wald(D, d0, list(range(D.shape[1])))
        het[m] = {"df": D.shape[1], "contrast": f"各组 − {ref}", **w}
    diff = {}
    if c.NEW:
        for m in MUTS5:
            v = mat(c.name_old, m) - mat(c.name_new, m)
            diff[m] = {"diff": point[c.name_old][m] - point[c.name_new][m],
                       "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                       "p_boot_2sided": float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))),
                       "n_valid": int(len(v))}
    out |= {"joint": {"B": B, "n_valid": len(ok), "fails": dict(fails), "point": point},
            "heterogeneity": het, "old_minus_new": {"pair": f"{c.name_old} − {c.name_new}", "by_mutation": diff}}
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    libio.atomic_write_json(c.p_ame, out, indent=1, default=float)
    print(f"[产出] {c.p_ame}（{out['meta']['runtime_sec']}s）")


# ================================================================ report 阶段：统计
def ci_mean(vals, clusters, name):
    lo, hi = libstats.bootstrap_mean_ci(vals, clusters, b=B, rng=rng_for(name))
    return {"est": float(np.mean(vals)) if len(vals) else float("nan"), "ci": [lo, hi], "n": int(len(vals))}


def ci_stat(task, stat, name, nan_policy="omit"):
    """任意统计量（行级下标 → 标量）的任务簇 bootstrap。"""
    cl = libstats.build_clusters(np.asarray(task), order="sorted")
    lo, hi = libstats.bootstrap_stat_ci(cl, stat, b=B, rng=rng_for(name), nan_policy=nan_policy)
    return {"est": float(stat(np.arange(len(task)))), "ci": [lo, hi], "n": int(len(task))}


def alpha3(labels_rows) -> float:
    return _nan(libstats.krippendorff_alpha_nominal(labels_rows))


def alpha2(labels_rows) -> float:
    """MET/UNMET 两类、无法判定按缺失（= 59/60 的口径）。"""
    return _nan(libstats.krippendorff_alpha_nominal(
        [[x for x in u if x != lib.ZH_CA] for u in labels_rows]))


def stats_human(c: Ctx) -> dict:
    H = c.H
    S = c.subsets()
    out = {"counts": {}, "label": {}, "ann_label": {}, "consensus": {}, "alpha3": {}, "alpha2": {},
           "met_rate": {}, "consensus_by_mut": {}, "unan_diff_vs_gold": {}}
    for name, srcs in S.items():
        h = H[H["group"].isin(srcs)].reset_index(drop=True)
        out["counts"][name] = {m: int((h["mutation"] == m).sum()) for m in MUTS} | {"合计": len(h),
                                                                                  "task": int(h["task"].nunique())}
        out["label"][name] = {k: int((h["final_label"] == k).sum()) for k in (lib.ZH_MET, lib.ZH_UNMET)}
        allann = Counter(x for u in h["labels"] for x in u)
        out["ann_label"][name] = {k: int(allann[k]) for k in LABS3}
        out["consensus"][name] = {f"{k}/5": int((h["n_agree"] == k).sum()) for k in (5, 4, 3)}
        U = list(h["labels"])
        out["alpha3"][name] = ci_stat(h["task"], lambda ix, U=U: alpha3([U[i] for i in ix]), f"a3|{name}")
        out["alpha2"][name] = ci_stat(h["task"], lambda ix, U=U: alpha2([U[i] for i in ix]), f"a2|{name}")
        out["met_rate"][name] = {}
        for m in MUTS:
            x = h[h["mutation"] == m]
            out["met_rate"][name][m] = ci_mean((x["final_label"] == lib.ZH_MET).to_numpy(float),
                                               x["task"].to_numpy(), f"met|{name}|{m}")
    h = H.reset_index(drop=True)
    is_gold = (h["mutation"] == "base").to_numpy()
    unan = (h["n_agree"] == 5).to_numpy(float)
    for m in MUTS:
        x = h[h["mutation"] == m]
        out["consensus_by_mut"][m] = {f"{k}/5": int((x["n_agree"] == k).sum()) for k in (5, 4, 3)} | {
            "unan": ci_mean((x["n_agree"] == 5).to_numpy(float), x["task"].to_numpy(), f"unan|{m}"),
            "alpha3": ci_stat(x["task"].to_numpy(), lambda ix, U=list(x["labels"]): alpha3([U[i] for i in ix]),
                              f"a3mut|{m}")}
        if m != "base":
            is_m = (h["mutation"] == m).to_numpy()

            def d(ix, is_m=is_m):
                a, b_ = ix[is_m[ix]], ix[is_gold[ix]]
                return unan[a].mean() - unan[b_].mean() if len(a) and len(b_) else np.nan
            out["unan_diff_vs_gold"][m] = ci_stat(h["task"].to_numpy(), d, f"unandiff|{m}")
    return out


def stats_judge(c: Ctx) -> dict:
    df = c.df
    S = c.subsets()
    out = {"cell": {}, "judge_overall": {}, "panel_by_mut": {}, "batch_mut": {}, "by_consensus": {},
           "by_consensus_judge": {}, "single_baseline": {}, "attr": {}, "attr_pooled": {},
           "cond_err": {}, "attr_by_group": {}}
    for md in c.models:
        x = df[df["model"] == md]
        out["judge_overall"][md] = ci_mean(x["agree"].to_numpy(float), x["task"].to_numpy(), f"jo|{md}")
        out["cell"][md] = {m: float(x.loc[x["mutation"] == m, "agree"].mean()) for m in MUTS}
        out["by_consensus_judge"][md] = {f"{k}/5": float(x.loc[x["n_agree"] == k, "agree"].mean()) for k in (5, 4, 3)}
        cor = x["agree"].to_numpy(bool)
        con = (x["n_agree"] == 5).to_numpy()
        sh = formulas.error_attribution_shares(cor, con)
        out["attr"][md] = sh | {"ci_llm": ci_stat(
            x["task"].to_numpy(), lambda ix, cor=cor, con=con: formulas.error_attribution_shares(
                cor[ix], con[ix])["share_llm_specific"], f"attr|{md}")["ci"]}
        out["cond_err"][md] = libstats.conditional_error_rates(cor, con)
    for m in MUTS:
        x = df[df["mutation"] == m]
        out["panel_by_mut"][m] = ci_mean(x["agree"].to_numpy(float), x["task"].to_numpy(), f"pm|{m}")
    for name, srcs in S.items():
        x0 = df[df["source"].isin(srcs)]
        out["batch_mut"][name] = {m: float(x0.loc[x0["mutation"] == m, "agree"].mean()) for m in MUTS} | {
            "全部": ci_mean(x0["agree"].to_numpy(float), x0["task"].to_numpy(), f"bm|{name}")}
        cor, con = x0["agree"].to_numpy(bool), (x0["n_agree"] == 5).to_numpy()
        out["attr_by_group"][name] = formulas.error_attribution_shares(cor, con) | {"ci_llm": ci_stat(
            x0["task"].to_numpy(), lambda ix, cor=cor, con=con: formulas.error_attribution_shares(
                cor[ix], con[ix])["share_llm_specific"], f"attrg|{name}")["ci"],
            "share_unanimous_items": float(con.mean())}
    for k in (5, 4, 3):
        x = df[df["n_agree"] == k]
        out["by_consensus"][f"{k}/5"] = ci_mean(x["agree"].to_numpy(float), x["task"].to_numpy(), f"bc|{k}")
        out["single_baseline"][f"{k}/5"] = formulas.single_annotator_baseline(k)
    cor, con = df["agree"].to_numpy(bool), (df["n_agree"] == 5).to_numpy()
    task = df["task"].to_numpy()
    ce = libstats.conditional_error_rates(cor, con)
    out["attr_pooled"] = formulas.error_attribution_shares(cor, con) | {
        "ci_llm": ci_stat(task, lambda ix: formulas.error_attribution_shares(cor[ix], con[ix])["share_llm_specific"],
                          "attr|pooled")["ci"],
        "share_unanimous_obs": float(con.mean()), **{f"cond_{k}": v for k, v in ce.items()},
        "ci_rr": ci_stat(task, lambda ix: libstats.conditional_error_rates(cor[ix], con[ix])["rr"], "rr|pooled")["ci"],
        "ci_err_in": ci_stat(task, lambda ix: libstats.conditional_error_rates(cor[ix], con[ix])["err_in"],
                             "errin|pooled")["ci"],
        "ci_err_out": ci_stat(task, lambda ix: libstats.conditional_error_rates(cor[ix], con[ix])["err_out"],
                              "errout|pooled")["ci"]}
    return out


def stats_drift(c: Ctx) -> dict:
    """旧批 − 新批的主要指标差，**同一组重抽 task** 联合计算。

    两组对比：G1–G4 − 新批；以及去掉有近重复标注员对的批（96 报告 is_dup，G2/G3）后的旧批 − 新批，
    用来区分"新批一致性低"与"旧批被近重复对虚高"。"""
    if not c.NEW:
        return {}
    dup_g = [g for g, r in c.merge["近重复双计权项"]["逐组"].items() if r["is_dup"]]
    old_nd = [g for g in OLD if g not in dup_g]
    out = {"pair": f"{c.name_old} − {c.name_new}", "metrics": drift_metrics(c, OLD, "drift")}
    if dup_g:
        out |= {"dup_groups": dup_g, "pair_nodup": f"{'、'.join(old_nd)} − {c.name_new}",
                "metrics_nodup": drift_metrics(c, old_nd, "driftnd")}
    return out


def drift_metrics(c: Ctx, old: list, tag: str) -> dict:
    H0, df0 = c.H, c.df
    keep_h = H0["group"].isin(set(old) | set(c.NEW))
    H = H0[keep_h].reset_index(drop=True)
    df = df0[df0["source"].isin(set(old) | set(c.NEW))].reset_index(drop=True)
    old_h = H["group"].isin(old).to_numpy()
    met = (H["final_label"] == lib.ZH_MET).to_numpy(float)
    unan = (H["n_agree"] == 5).to_numpy(float)
    U = list(H["labels"])
    old_j = df["source"].isin(old).to_numpy()
    agree = df["agree"].to_numpy(float)
    gold_j = (df["mutation"] == "base").to_numpy()
    con_j = (df["n_agree"] == 5).to_numpy()
    cor_j = df["agree"].to_numpy(bool)
    # 两张表的行都映射到同一个 task 编号，联合重抽时同一 task 的 item 行与 judge 行一起进出
    tasks = sorted(set(H["task"]) | set(df["task"]))
    tid = {t: k for k, t in enumerate(tasks)}
    th, tj = H["task"].map(tid).to_numpy(), df["task"].map(tid).to_numpy()
    nh = len(H)
    rows_task = np.concatenate([th, tj])

    def split(ix):
        ih, ij = ix[ix < nh], ix[ix >= nh] - nh
        return ih, ij

    def diff_mean(v, mask_old, use_j, extra=None):
        def f(ix):
            ih, ij = split(ix)
            ii = ij if use_j else ih
            if extra is not None:
                ii = ii[extra[ii]]
            a, b_ = ii[mask_old[ii]], ii[~mask_old[ii]]
            return v[a].mean() - v[b_].mean() if len(a) and len(b_) else np.nan
        return f

    def diff_alpha(ix):
        ih, _ = split(ix)
        a, b_ = ih[old_h[ih]], ih[~old_h[ih]]
        return alpha3([U[i] for i in a]) - alpha3([U[i] for i in b_])

    def diff_attr(ix):
        _, ij = split(ix)
        a, b_ = ij[old_j[ij]], ij[~old_j[ij]]
        return (formulas.error_attribution_shares(cor_j[a], con_j[a])["share_llm_specific"]
                - formulas.error_attribution_shares(cor_j[b_], con_j[b_])["share_llm_specific"])

    specs = {"人类终标满足率": diff_mean(met, old_h, False),
             "人类 5/5 全票占比": diff_mean(unan, old_h, False),
             "Krippendorff α（三类）": diff_alpha,
             "面板一致率（全部）": diff_mean(agree, old_j, True),
             "面板一致率（gold）": diff_mean(agree, old_j, True, gold_j),
             "面板一致率（突变）": diff_mean(agree, old_j, True, ~gold_j),
             "judge 错误落在全票项的份额": diff_attr}
    return {k: ci_stat(rows_task, f, f"{tag}|{k}") for k, f in specs.items()}


# ================================================================ 作图
def fig_png(fig) -> str:
    for t in fig.findobj(matplotlib.text.Text):          # Hiragino 无 U+2212，统一换成 ASCII 连字符
        if "−" in t.get_text():
            t.set_text(t.get_text().replace("−", "-"))
    buf = _io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heat(ax, M, rows, cols, fmt, cmap, vmin=None, vmax=None, title=""):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    lo, hi = np.nanmin(M), np.nanmax(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isfinite(v):
                dark = (v - (vmin if vmin is not None else lo)) / (((vmax if vmax is not None else hi)
                                                                     - (vmin if vmin is not None else lo)) or 1)
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.5,
                        color="white" if (dark > 0.6 if cmap != "RdBu" else abs(dark - .5) > .3) else "#222")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def gcolor(c: Ctx, g: str) -> str:
    return C_OLD if g in OLD else (C_NEW if g in c.NEW else C_ALL)


def figs_overview(c: Ctx, hs: dict) -> dict:
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    M = np.array([[hs["counts"][g][m] for m in MUTS] for g in c.G], float)
    heat(axes[0], M, c.G, [mut_label(m).split()[0] for m in MUTS], lambda v: f"{v:.0f}", "Blues",
         title="(a) 逐批 × 变体项数")
    lab = np.array([[hs["label"][g][lib.ZH_MET], hs["label"][g][lib.ZH_UNMET]] for g in c.G], float)
    sh = lab / lab.sum(1, keepdims=True)
    y = np.arange(len(c.G))
    axes[1].barh(y, sh[:, 0], color=C_LAB[lib.ZH_MET], label="终标 满足")
    axes[1].barh(y, sh[:, 1], left=sh[:, 0], color=C_LAB[lib.ZH_UNMET], label="终标 不满足")
    for i in range(len(c.G)):
        axes[1].text(0.02, i, f"{sh[i, 0]:.1%}", va="center", color="white", fontsize=8)
    axes[1].set_yticks(y, c.G)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1)
    axes[1].set_title("(b) 逐批终标分布（多数票）", loc="left")
    axes[1].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False)
    cons = np.array([[hs["consensus"][g][f"{k}/5"] for k in (5, 4, 3)] for g in c.G], float)
    cs = cons / cons.sum(1, keepdims=True)
    left = np.zeros(len(c.G))
    for j, k in enumerate((5, 4, 3)):
        axes[2].barh(y, cs[:, j], left=left, color=C_CONS[k], label=f"{k}/5")
        for i in range(len(c.G)):
            if cs[i, j] > .06:
                axes[2].text(left[i] + cs[i, j] / 2, i, f"{cs[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                             color="white" if k == 5 else "#222")
        left += cs[:, j]
    axes[2].set_yticks(y, c.G)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, 1)
    axes[2].set_title("(c) 逐批共识强度占比", loc="left")
    axes[2].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False)
    fig.tight_layout()
    out["overview"] = fig_png(fig)
    return out


def errpoint(ax, ys, est, ci, color, marker="o", label=None, size=5):
    est, ci = np.asarray(est, float), np.asarray(ci, float)
    ax.errorbar(est, ys, xerr=[est - ci[:, 0], ci[:, 1] - est], fmt=marker, color=color, ms=size,
                capsize=2, lw=1.1, label=label)


def figs_human(c: Ctx, hs: dict) -> dict:
    out = {}
    names = c.G + [c.name_old] + ([c.name_new] if c.NEW else []) + [c.name_all]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    y = np.arange(len(names))[::-1]
    for key, ax, ttl in (("alpha3", axes[0], "(a) Krippendorff α（三类：满足/不满足/无法判定）"),
                         ("alpha2", axes[1], "(b) Krippendorff α（两类；无法判定按缺失）")):
        for k, n in enumerate(names):
            r = hs[key][n]
            errpoint(ax, [y[k]], [r["est"]], [r["ci"]], gcolor(c, n) if n in c.G else C_ALL,
                     marker="o" if n in c.G else "D")
            ax.text(r["ci"][1] + .006, y[k], f"{r['est']:.3f}", va="center", fontsize=7.5)
        ax.set_yticks(y, names)
        ax.axhline(y[len(c.G) - 1] - .5, color=C_GREY, lw=.6)
        ax.set_title(ttl, loc="left")
        ax.set_xlabel("α（95% 任务簇 bootstrap CI）")
    fig.tight_layout()
    out["alpha"] = fig_png(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    yy = np.arange(len(MUTS))
    left = np.zeros(len(MUTS))
    tot = np.array([sum(hs["consensus_by_mut"][m][f"{k}/5"] for k in (5, 4, 3)) for m in MUTS], float)
    for k in (5, 4, 3):
        v = np.array([hs["consensus_by_mut"][m][f"{k}/5"] for m in MUTS]) / tot
        axes[0].barh(yy, v, left=left, color=C_CONS[k], label=f"{k}/5")
        for i in range(len(MUTS)):
            if v[i] > .06:
                axes[0].text(left[i] + v[i] / 2, i, f"{v[i]:.0%}", ha="center", va="center", fontsize=7.5,
                             color="white" if k == 5 else "#222")
        left += v
    axes[0].set_yticks(yy, [f"{mut_label(m)} (n={int(t)})" for m, t in zip(MUTS, tot)])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.08), frameon=False)
    axes[0].set_title(f"(c) 按变体的共识强度（{c.name_all} 合并）", loc="left")
    ms = MUTS5
    d = [hs["unan_diff_vs_gold"][m] for m in ms]
    yd = np.arange(len(ms))[::-1]
    errpoint(axes[1], yd, [x["est"] * 100 for x in d], [np.array(x["ci"]) * 100 for x in d], C_ALL)
    for k, x in enumerate(d):
        axes[1].text(x["ci"][1] * 100 + .6, yd[k], f"{x['est'] * 100:+.1f}", va="center", fontsize=7.5)
    axes[1].axvline(0, color=C_GREY, lw=.8)
    axes[1].set_yticks(yd, [mut_label(m) for m in ms])
    axes[1].set_xlabel("5/5 全票占比：突变 − gold（pp，95% CI）")
    axes[1].set_title("(d) 突变是否降低人类一致", loc="left")
    M = np.array([[hs["met_rate"][g][m]["est"] for m in MUTS] for g in c.G + [c.name_all]]) * 100
    heat(axes[2], M, c.G + [c.name_all], [mut_label(m).split()[0] for m in MUTS], lambda v: f"{v:.1f}",
         "Blues", vmin=60, vmax=100, title="(e) 逐批 × 变体 人类终标“满足”率（%）")
    fig.tight_layout()
    out["human_var"] = fig_png(fig)
    return out


def figs_judge(c: Ctx, js: dict) -> dict:
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    order = sorted(c.models, key=lambda m: -js["judge_overall"][m]["est"])
    M = np.array([[js["cell"][md][m] for m in MUTS] + [js["judge_overall"][md]["est"]] for md in order]) * 100
    heat(axes[0], M, order, [mut_label(m).split()[0] for m in MUTS] + ["全部"], lambda v: f"{v:.1f}", "viridis",
         vmin=80, vmax=100, title=f"(a) judge × 变体 一致率（%，{c.name_all}）")
    rows = c.G + [c.name_old] + ([c.name_new] if c.NEW else []) + [c.name_all]
    M2 = np.array([[js["batch_mut"][g][m] for m in MUTS] + [js["batch_mut"][g]["全部"]["est"]] for g in rows]) * 100
    heat(axes[1], M2, rows, [mut_label(m).split()[0] for m in MUTS] + ["全部"], lambda v: f"{v:.1f}", "viridis",
         vmin=80, vmax=100, title="(b) 逐批 × 变体 面板平均一致率（%，9 judge 池化）")
    fig.tight_layout()
    out["judge_heat"] = fig_png(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ks = ["5/5", "4/5", "3/5"]
    x = np.arange(3)
    for md in c.models:
        ax.plot(x, [js["by_consensus_judge"][md][k] * 100 for k in ks], color=C_GREY, lw=.8, alpha=.8)
    est = [js["by_consensus"][k]["est"] * 100 for k in ks]
    ci = np.array([js["by_consensus"][k]["ci"] for k in ks]) * 100
    ax.errorbar(x, est, yerr=[np.array(est) - ci[:, 0], ci[:, 1] - np.array(est)], color=C_ALL, marker="o",
                capsize=3, lw=1.8, label="9 judge 池化（95% CI）")
    ax.plot(x, [js["single_baseline"][k] * 100 for k in ks], ls="--", color=C_NEW, marker="s", ms=4,
            label="单标注员基线 n_agree/5")
    for i, k in enumerate(ks):
        ax.text(i + .06, est[i], f"{est[i]:.1f}", fontsize=8)
    ax.plot([], [], color=C_GREY, lw=.8, label="逐 judge")
    ax.set_xticks(x, [f"{k}\n(n={js['by_consensus'][k]['n'] // len(c.models)} 项)" for k in ks])
    ax.set_ylabel("与人类多数票一致率（%）")
    ax.set_title("(c) 按人类共识强度分层的 judge 一致率", loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    out["by_consensus"] = fig_png(fig)
    return out


def ame_rows(res46: dict) -> dict:
    return {r["mutation"]: (r["ame_pp"], r["ame_ci_pp"], r["n_items"]) for r in res46["primary"]["mutation_effects"]}


def ame_rows_blk(blk: dict) -> dict:
    return {m: (e["ame_pp"], e["ame_ci_pp"], e["n_items"]) for m, e in blk["mutation_effects"].items()}


def figs_ame(c: Ctx, A: dict, ame: dict | None) -> dict:
    """A：{口径名: {M: (ame, ci, n)}}；ame：compute 阶段产出（逐批）。"""
    out = {}
    if A:
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        names = list(A)
        cols = [C_ALL, C_GREY, C_PAPER, C_OLD, C_NEW][:len(names)]
        marks = ["o", "s", "D", "^", "v"]
        n = len(names)
        for k, nm in enumerate(names):
            ys = np.arange(len(MUTS5))[::-1] + (n - 1) / 2 * .16 - k * .16
            e = [A[nm][m][0] for m in MUTS5]
            ci = np.array([A[nm][m][1] for m in MUTS5])
            errpoint(ax, ys, e, ci, cols[k], marks[k], nm, size=4.5)
        ax.axvline(0, color=C_GREY, lw=.8)
        ax.set_yticks(np.arange(len(MUTS5))[::-1], [mut_label(m) for m in MUTS5])
        ax.set_xlabel("AME：突变 − gold 的 judge–人类一致率差（pp，95% 任务簇 CI）")
        ax.set_title("(a) 价目表森林图", loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)  # 图外，避免压住 M5 行（2026-10-12）
        fig.tight_layout()
        out["forest"] = fig_png(fig)
    if ame:
        fig, axes = plt.subplots(1, len(MUTS5), figsize=(13.5, 3.2), sharey=True)
        rows = c.G + [c.name_old] + ([c.name_new] if c.NEW else []) + [c.name_all]
        y = np.arange(len(rows))[::-1]
        for ax, m in zip(axes, MUTS5):
            for k, g in enumerate(rows):
                e = ame["per_subset"][g]["mutation_effects"][m]
                errpoint(ax, [y[k]], [e["ame_pp"]], [e["ame_ci_pp"]], gcolor(c, g) if g in c.G else C_ALL,
                         "o" if g in c.G else "D", size=4)
            ax.axvline(0, color=C_GREY, lw=.8)
            ax.axhline(y[len(c.G) - 1] - .5, color=C_GREY, lw=.5)
            h = ame["heterogeneity"][m]
            ax.set_title(f"{mut_label(m)}\n异质性 p={h['p_bootcov']:.3f}" if h.get("p_bootcov") is not None
                         else mut_label(m), fontsize=9)
            ax.set_xlabel("AME（pp）")
        axes[0].set_yticks(y, rows)
        fig.tight_layout()
        out["by_batch"] = fig_png(fig)
    return out


def figs_attr(c: Ctx, js: dict) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    order = sorted(c.models, key=lambda m: -js["attr"][m]["share_llm_specific"])
    y = np.arange(len(order) + 1)[::-1]
    names = order + ["9 judge 池化"]
    vals = [js["attr"][m] for m in order] + [js["attr_pooled"]]
    s1 = np.array([v["share_llm_specific"] for v in vals])
    axes[0].barh(y, s1, color=C_CONS[5], label="人类 5/5 全票项（LLM 特有缺陷）")
    axes[0].barh(y, 1 - s1, left=s1, color=C_CONS[3], label="人类分歧项 4/5、3/5（判据本质歧义）")
    ci = np.array([v["ci_llm"] for v in vals])
    axes[0].errorbar(s1, y, xerr=[s1 - ci[:, 0], ci[:, 1] - s1], fmt="none", color="#111", capsize=2, lw=.9)
    for i, v in enumerate(vals):
        axes[0].text(.02, y[i], f"{v['share_llm_specific']:.0%}  (错 {v['n_err']})", va="center", fontsize=7.5,
                     color="white")
    axes[0].axvline(js["attr_pooled"]["share_unanimous_obs"], color="#111", ls=":", lw=1)
    axes[0].text(js["attr_pooled"]["share_unanimous_obs"], y[0] + .7,
                 f"全票项在观测中的占比 {js['attr_pooled']['share_unanimous_obs']:.0%}", fontsize=7, ha="center")
    axes[0].set_yticks(y, names)
    axes[0].set_xlim(0, 1)
    axes[0].set_title("(a) judge 错误的归属份额", loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2)
    p = js["attr_pooled"]
    e = [p["cond_err_in"] * 100, p["cond_err_out"] * 100]
    ci2 = np.array([p["ci_err_in"], p["ci_err_out"]]) * 100
    axes[1].bar([0, 1], e, color=[C_CONS[5], C_CONS[3]], yerr=[np.array(e) - ci2[:, 0], ci2[:, 1] - np.array(e)],
                capsize=4)
    for i in range(2):
        axes[1].text(i, ci2[i, 1] + .4, f"{e[i]:.2f}%", ha="center", fontsize=8)
    axes[1].set_xticks([0, 1], [f"人类 5/5\n(n={p['cond_n_in']} 观测)", f"人类分歧\n(n={p['cond_n_out']} 观测)"])
    axes[1].set_ylabel("judge 错误率（%，95% CI）")
    axes[1].set_title(f"(b) 条件错误率；RR = {p['cond_rr']:.2f} [{p['ci_rr'][0]:.2f}, {p['ci_rr'][1]:.2f}]",
                      loc="left")
    fig.tight_layout()
    return {"attr": fig_png(fig)}


def figs_drift(c: Ctx, dr: dict, ame: dict | None) -> dict:
    if not dr:
        return {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    ks = list(dr["metrics"])
    y = np.arange(len(ks))[::-1]
    sets = [(dr["pair"], dr["metrics"], C_ALL, "o", .12)]
    if dr.get("metrics_nodup"):
        sets.append((dr["pair_nodup"], dr["metrics_nodup"], C_OLD, "s", -.12))
    for name, M, col, mk, off in sets:
        est = [M[k]["est"] * 100 for k in ks]
        ci = np.array([M[k]["ci"] for k in ks]) * 100
        errpoint(axes[0], y + off, est, ci, col, mk, name, size=4.5)
        for i in range(len(ks)):
            axes[0].text(ci[i, 1] + .3, y[i] + off, f"{est[i]:+.1f}", va="center", fontsize=7)
    axes[0].axvline(0, color=C_GREY, lw=.8)
    axes[0].set_yticks(y, [k.replace("α（三类）", "α（三类）×100") for k in ks])
    axes[0].set_xlabel("旧批 − 新批（pp；α 为 ×100 后的差；95% 联合任务簇 CI）")
    axes[0].set_title("(a) 旧批 − 新批：主要指标差", loc="left")
    axes[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    if ame and ame.get("old_minus_new", {}).get("by_mutation"):
        d = ame["old_minus_new"]["by_mutation"]
        yy = np.arange(len(MUTS5))[::-1]
        errpoint(axes[1], yy, [d[m]["diff"] for m in MUTS5], [d[m]["ci"] for m in MUTS5], C_ALL)
        for i, m in enumerate(MUTS5):
            axes[1].text(d[m]["ci"][1] + .3, yy[i], f"{d[m]['diff']:+.2f}  p={d[m]['p_boot_2sided']:.2f}",
                         va="center", fontsize=7.5)
        axes[1].axvline(0, color=C_GREY, lw=.8)
        axes[1].set_yticks(yy, [mut_label(m) for m in MUTS5])
        axes[1].set_xlabel(f"AME 差 {ame['old_minus_new']['pair']}（pp，联合任务簇 CI）")
        axes[1].set_title("(b) 旧批 − 新批：逐突变 AME 差", loc="left")
    else:
        axes[1].axis("off")
        axes[1].text(.5, .5, "逐突变 AME 差：待 compute 阶段完成", ha="center", va="center", color=C_PAPER)
    fig.tight_layout()
    return {"drift": fig_png(fig)}


# ================================================================ html
def ci_txt(est, ci, pp=False, d=1, sign=False):
    f = (lambda v: f"{v:+.{d}f}") if sign else (lambda v: f"{v:.{d}f}")
    u = " pp" if pp else ""
    return f"{f(est)}{u} [{f(ci[0])}, {f(ci[1])}]"


def pct_ci(r, d=1):
    return f"{r['est'] * 100:.{d}f}% [{r['ci'][0] * 100:.{d}f}, {r['ci'][1] * 100:.{d}f}]"


def excludes0(ci) -> bool:
    return ci[0] > 0 or ci[1] < 0


def table(head, rows, cls="") -> str:
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def figure(src: str, cap: str) -> str:
    return f'<figure><img src="{src}" alt=""><figcaption>{cap}</figcaption></figure>'


CSS = """
:root{--fg:#1f2328;--muted:#5d6670;--bg:#ffffff;--card:#f6f8fa;--line:#d8dee4;--accent:#3b6ea8;--warn:#9a6700}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--fg:#e6edf3;--muted:#9da7b1;--bg:#0d1117;--card:#161b22;--line:#30363d;--accent:#79a6dc;--warn:#d4a72c}
 :root:not([data-theme="light"]) figure img{background:#fff;border-radius:4px}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"PingFang SC","Hiragino Sans GB",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:36px 0 8px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:16px;margin:20px 0 6px}.meta{color:var(--muted);font-size:13px}
.summary{background:var(--card);border-left:4px solid var(--accent);padding:10px 18px;margin:16px 0}
.summary li{margin:6px 0}.pending{background:var(--card);border-left:4px solid var(--warn);padding:8px 14px;color:var(--fg)}
figure{margin:14px 0;overflow-x:auto}figure img{max-width:100%;height:auto;display:block}
figcaption{color:var(--muted);font-size:13px;margin-top:4px}
table{border-collapse:collapse;font-size:13px;margin:8px 0;display:block;overflow-x:auto;max-width:100%}
th,td{border:1px solid var(--line);padding:3px 8px;text-align:right;white-space:nowrap}
th{background:var(--card)}td:first-child,th:first-child{text-align:left}
code{background:var(--card);padding:0 4px;border-radius:3px;font-size:12.5px}
.read{margin:4px 0 0 0;padding-left:20px}.read li{margin:3px 0}
"""


def read_vlog(path: Path) -> list:
    """报告内嵌的版本记录原样读出（无则 []）；供 review_vlog 判断本次是否已新增一版。"""
    if not path.exists():
        return []
    m = re.search(r'<script type="application/json" id="version-log">(.*?)</script>', path.read_text("utf-8"), re.S)
    return json.loads(m.group(1)) if m else []


def version_log(path: Path, entry: dict) -> list:
    """读旧报告里内嵌的版本记录（json）并按需追加。

    · 数据范围变了，或已有的关键数字变了 → 新版本（v+1），"变化"列出逐项旧 → 新；
    · 只是补上此前缺的数字（如 46 跑完后补价目表）→ 同一版本，"变化"追加"补齐 …"；
    · 都没变 → 只刷新更新时间。
    """
    old = []
    if path.exists():
        m = re.search(r'<script type="application/json" id="version-log">(.*?)</script>',
                      path.read_text("utf-8"), re.S)
        if m:
            old = json.loads(m.group(1))
    if not old:
        return [entry | {"版本": "v1", "变化": "首版"}]
    prev = old[-1]
    changed = [f"{k} {prev['key'][k]} → {v}" for k, v in entry["key"].items()
               if k in prev["key"] and prev["key"][k] != v]
    filled = [k for k in entry["key"] if k not in prev["key"]]
    if prev["数据范围"] != entry["数据范围"] or changed:
        diff = ([f"数据范围 {prev['数据范围']} → {entry['数据范围']}"] if prev["数据范围"] != entry["数据范围"] else [])
        return old + [entry | {"版本": f"v{int(prev['版本'][1:]) + 1}", "变化": "；".join(diff + changed)}]
    prev["更新时间"] = entry["更新时间"]
    if filled:
        prev["key"] = entry["key"]
        prev["变化"] += f"；补齐 {'、'.join(filled)}"
    return old


def key_numbers(c, hs, js, A) -> dict:
    k = {"唯一 item": c.merge["唯一键计数"]["合并唯一 item_id"],
         "α(三类)": round(hs["alpha3"][c.name_all]["est"], 3),
         "面板一致率%": round(js["batch_mut"][c.name_all]["全部"]["est"] * 100, 2),
         "全票项错误份额%": round(js["attr_pooled"]["share_llm_specific"] * 100, 1)}
    main = A.get(f"{c.name_all} 主口径")
    if main:
        k |= {f"AME {m}": round(main[m][0], 2) for m in MUTS5}
    return k


# ================================================================ report 阶段：主流程
def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pending(what: str, path: Path, how: str) -> str:
    return (f'<div class="pending">待完成：{html.escape(what)}。产出 <code>{path.relative_to(ROOT)}</code> '
            f'尚不存在；{html.escape(how)}完成后重跑 <code>97_report_f11.py</code> 即自动补齐本节。</div>')


def stage_report(c: Ctx, out_html: Path) -> None:
    t0 = time.time()
    hs, js, dr = stats_human(c), stats_judge(c), stats_drift(c)
    print(f"[统计] 人类 / judge / 漂移 完成（{time.time() - t0:.0f}s）", flush=True)
    r46, r46d, rpaper, ame = load_json(c.p46), load_json(c.p46_dedup), load_json(PAPER46), load_json(c.p_ame)
    A = {}
    if r46:
        A[f"{c.name_all} 主口径"] = ame_rows(r46)
    if r46d:
        A[f"{c.name_all} 去近重复"] = ame_rows(r46d)
    A["论文当前所用 876+G1–G4"] = ame_rows(rpaper)
    if ame:
        A[f"{c.name_old}（逐批 AME）"] = ame_rows_blk(ame["per_subset"][c.name_old])
        if c.NEW:
            A[f"{c.name_new}（逐批 AME）"] = ame_rows_blk(ame["per_subset"][c.name_new])
    F = {}
    for f in (figs_overview(c, hs), figs_human(c, hs), figs_judge(c, js),
              figs_ame(c, A if r46 else {}, ame), figs_attr(c, js), figs_drift(c, dr, ame)):
        F |= f
    stats = {"meta": {"script": "experiments/analysis/97_report_f11.py", "author": AUTHOR,
                      "generated_at": time.strftime("%Y-%m-%d %H:%M"), "tag": c.tag, "groups": c.G,
                      "human_file": str(c.P["main"].relative_to(ROOT)), "panel": PANEL, "models": c.models,
                      "B": B, "seed": SEED, "cluster": "task", "dropped_nonok_judge": c.dropped_nonok,
                      "inputs_46": {k: (str(p.relative_to(ROOT)) if p.exists() else None)
                                    for k, p in (("main", c.p46), ("excl-dup", c.p46_dedup), ("paper", PAPER46),
                                                 ("97_ame", c.p_ame))}},
             "human": hs, "judge": js, "drift": dr, "ame_tables": {k: {m: list(v) for m, v in t.items()}
                                                                    for k, t in A.items()}}
    libio.atomic_write_json(c.p_stats, stats, indent=1, default=float)
    doc = render(c, hs, js, dr, A, r46, r46d, rpaper, ame, F, out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {c.p_stats}")
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB，{time.time() - t0:.0f}s）")


def summary_items(c, hs, js, dr, A, r46, ame) -> list:
    """结论摘要：全部由数字生成；CI 含 0 的一律写"不可分辨"。"""
    N, ALL = c.merge["唯一键计数"]["合并唯一 item_id"], c.name_all
    a3 = hs["alpha3"][ALL]
    unan = hs["consensus"][ALL]["5/5"] / N
    out = [f"数据：{ALL} 共 {N:,} 个唯一 item（{hs['counts'][ALL]['task']} 个 task，5 人/项），"
           f"5/5 全票占 {unan:.1%}；人类 Krippendorff α（三类）= {ci_txt(a3['est'], a3['ci'], d=3)}。"]
    low = [m for m in MUTS5 if hs["unan_diff_vs_gold"][m]["ci"][1] < 0]
    nd = [m for m in MUTS5 if not excludes0(hs["unan_diff_vs_gold"][m]["ci"])]
    out.append("突变对人类一致的影响：" + (
        "、".join(f"{m} 的 5/5 占比比 gold 低 {ci_txt(-hs['unan_diff_vs_gold'][m]['est'] * 100, sorted(-np.array(hs['unan_diff_vs_gold'][m]['ci']) * 100), pp=True)}" for m in low)
        if low else "无一项显著降低 5/5 占比") + (f"；{'、'.join(nd)} 与 gold 不可分辨" if nd else "") + "。")
    p = js["batch_mut"][ALL]["全部"]
    b5, b3 = js["by_consensus"]["5/5"], js["by_consensus"]["3/5"]
    out.append(f"judge–人类一致率：9 judge 池化 {pct_ci(p)}；人类 5/5 项 {pct_ci(b5)}，3/5 项降到 {pct_ci(b3)}"
               f"（单标注员基线 3/5 = {js['single_baseline']['3/5']:.0%}）。")
    if r46:
        main = A[f"{ALL} 主口径"]
        sig = [f"{m} {ci_txt(main[m][0], main[m][1], pp=True, d=2, sign=True)}" for m in MUTS5 if excludes0(main[m][1])]
        ns = [m for m in MUTS5 if not excludes0(main[m][1])]
        out.append(f"价目表（{ALL} 合并终标，46 主规格）：" + ("；".join(sig) if sig else "无显著突变效应")
                   + (f"；{'、'.join(ns)} 的 CI 含 0，不可分辨" if ns else "") + "。")
    else:
        out.append(f"价目表：46 仍在 tmux 运行，待完成（见第 4 节）。")
    ap = js["attr_pooled"]
    out.append(f"错误归因：judge 错误中 {ap['share_llm_specific']:.1%} [{ap['ci_llm'][0]:.1%}, {ap['ci_llm'][1]:.1%}] "
               f"落在人类 5/5 全票项（全票项占观测 {ap['share_unanimous_obs']:.1%}）；"
               f"分歧项上的错误率是全票项的 RR = {ap['cond_rr']:.2f} [{ap['ci_rr'][0]:.2f}, {ap['ci_rr'][1]:.2f}] 倍。")
    if dr:
        sigd = [k for k, v in dr["metrics"].items() if excludes0(v["ci"])]
        txt = f"批次漂移（{dr['pair']}，联合任务簇 CI）：" + (
            "、".join(f"{k} {ci_txt(dr['metrics'][k]['est'] * (1 if 'α' in k else 100), np.array(dr['metrics'][k]['ci']) * (1 if 'α' in k else 100), pp='α' not in k, d=3 if 'α' in k else 2, sign=True)}" for k in sigd)
            + " 的 CI 不含 0" if sigd else "7 项主要指标的差值 CI 均含 0，不可分辨")
        if dr.get("metrics_nodup"):
            k5 = "人类 5/5 全票占比"
            m2 = dr["metrics_nodup"][k5]
            txt += (f"；去掉近重复批 {'、'.join(dr['dup_groups'])} 后 {dr['pair_nodup']} 的 5/5 占比差为 "
                    f"{ci_txt(m2['est'] * 100, np.array(m2['ci']) * 100, pp=True, d=2, sign=True)}"
                    + ("，仍不含 0（新批人类分歧更多不是近重复对造成的）" if excludes0(m2["ci"]) else "，含 0（旧批更一致主要来自近重复对）"))
        if ame:
            d = ame["old_minus_new"]["by_mutation"]
            sa = [m for m in MUTS5 if excludes0(d[m]["ci"])]
            h = ame["heterogeneity"]["全部突变"]
            txt += (f"；逐突变 AME 差 {'、'.join(sa) + ' 显著' if sa else '均不可分辨'}，"
                    f"{len(c.G)} 批 AME 异质性 Wald（bootstrap 协方差，df={h['df']}）p = {h['p_bootcov']:.3f}")
        out.append(txt + "。")
    return out


def ul(items) -> str:
    return '<ul class="read">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def render(c, hs, js, dr, A, r46, r46d, rpaper, ame, F, out_html) -> str:
    ALL, OLDN, NEWN = c.name_all, c.name_old, c.name_new
    N = c.merge["唯一键计数"]["合并唯一 item_id"]
    now = time.strftime("%Y-%m-%d %H:%M")
    rng = f"{ALL}（{N:,} 唯一 item）"
    vlog = version_log(out_html, {"更新时间": now, "数据范围": rng, "key": key_numbers(c, hs, js, A),
                                  "批次文件": {g: p.name for g, p in c.files.items()}})
    prev_log = read_vlog(out_html)
    vlog = review_vlog(vlog, prev_log, {"更新时间": now, "数据范围": rng, "key": key_numbers(c, hs, js, A),
                                        "批次文件": {g: p.name for g, p in c.files.items()}})
    vrows = [[v["版本"], v["更新时间"], html.escape(v["数据范围"]), html.escape(v["变化"])] for v in vlog]
    drop = c.merge["无严格多数剔除"]
    dup = c.merge["近重复双计权项"]
    nlong = len(c.df)
    S = []
    S.append(f"""<h1>F1.1 正式批 {ALL} 人类标注与 judge 一致性</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　生成脚本 <code>experiments/analysis/97_report_f11.py</code>
（数字全部从产出文件现读）　本报告为活文档，新批次回收后重跑脚本即更新。</p>
<h3>版本记录</h3>{table(["版本", "更新时间", "数据范围", "变化"], vrows)}
<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>
<div class="summary"><b>结论摘要</b><ol>{"".join(f"<li>{x}</li>" for x in summary_items(c, hs, js, dr, A, r46, ame))}</ol></div>
<p class="meta">口径：人类终标 = 5 人多数票（质检不改标注）；无严格多数（三向分裂）的 {len(drop)} 题剔除；
不并入 876 旧批。judge = grid v1.2 分析面板 9 个，主网格 percriterion_cot_zh_v1 / temp=0 / k=1；
judge 的非 ok / 无法判定判定丢弃（{sum(c.dropped_nonok.values())} 条：{html.escape(json.dumps(c.dropped_nonok, ensure_ascii=False))}），
长表 {nlong:,} 行。CI 一律为 95% 百分位 cluster bootstrap，簇 = task，B = {B}，seed {SEED}；
两子集之差用同一组重抽 task 联合计算。</p>""")

    # 1 数据概览
    cnt = hs["counts"]
    S.append(f"""<h2>1 数据概览</h2>{figure(F["overview"], f"数据范围：{ALL} 合并终标 {N:,} 项（各批 "
             + "、".join(f"{g} {cnt[g]['合计']}" for g in c.G) + "）。(a) 项数按 items.jsonl 的变体；(b) 多数票终标；(c) n_agree 占比。")}""")
    gold_share = cnt[ALL]["base"] / N
    met_all = hs["label"][ALL][lib.ZH_MET] / N
    ca_ann = hs["ann_label"][ALL][lib.ZH_CA] / sum(hs["ann_label"][ALL].values())
    cs = {g: hs["consensus"][g]["5/5"] / cnt[g]["合计"] for g in c.G}
    S.append(ul([
        f"{len(c.G)} 批变体构成几乎相同：gold 占 {gold_share:.1%}，M3 最少（{cnt[ALL]['M3']} 项），其余突变各 {min(cnt[ALL][m] for m in ('M1', 'M2', 'M4', 'M5'))}–{max(cnt[ALL][m] for m in ('M1', 'M2', 'M4', 'M5'))} 项；"
        f"批间唯一键两两零交集，但 {hs['counts'][ALL]['task']} 个 task 被各批共享，因此一切 CI 都以 task 为簇。",
        f"终标严重偏向“满足”（{met_all:.1%}）；逐份标注中“无法判定”只占 {ca_ann:.2%}，因此终标几乎都是二值。",
        f"5/5 全票占比各批在 {min(cs.values()):.1%}（{min(cs, key=cs.get)}）到 {max(cs.values()):.1%}（{max(cs, key=cs.get)}）之间。",
        f"剔除：无严格多数 {len(drop)} 题（{'、'.join(d['group'] + ' ' + d['item_id'] for d in drop)}）。"]))

    # 2 人类一致性
    a3, a2 = hs["alpha3"], hs["alpha2"]
    S.append(f"""<h2>2 人类一致性</h2>{figure(F["alpha"], f"逐批与合并的 Krippendorff α（名义尺度，lib.stats.krippendorff_alpha_nominal），95% 任务簇 bootstrap CI，B={B}。每项 5 份标注。")}""")
    lo_g = min(c.G, key=lambda g: a3[g]["est"])
    hi_g = max(c.G, key=lambda g: a3[g]["est"])
    S.append(ul([
        f"合并 α（三类）= {ci_txt(a3[ALL]['est'], a3[ALL]['ci'], d=3)}，两类口径 {ci_txt(a2[ALL]['est'], a2[ALL]['ci'], d=3)}；"
        f"在终标约九成“满足”的强偏斜分布下，α 对少数类的分歧非常敏感，绝对值偏低不等于标注员随机作答。",
        f"批间：最低 {lo_g} {a3[lo_g]['est']:.3f}，最高 {hi_g} {a3[hi_g]['est']:.3f}。G2、G3 各有一对近重复标注员（r = "
        f"{dup['逐组']['G2']['r']} / {dup['逐组']['G3']['r']}），会虚高这两批的 α，读批间差时须扣除这一点。",
        (f"{OLDN} α = {ci_txt(a3[OLDN]['est'], a3[OLDN]['ci'], d=3)}，{NEWN} α = {ci_txt(a3[NEWN]['est'], a3[NEWN]['ci'], d=3)}；"
         f"差值的联合 CI 见第 6 节。") if NEWN else ""]))
    ud = hs["unan_diff_vs_gold"]
    S.append(figure(F["human_var"], f"数据范围：{ALL} 合并（c、d）与逐批（e）。(d) 为突变臂 − gold 的 5/5 占比差，"
                    "同一组重抽 task 下两臂一起算；(e) 每格 = 该批该变体终标为“满足”的比例。"))
    worst = min(MUTS5, key=lambda m: ud[m]["est"])
    S.append(ul([
        f"突变后人类全票率下降最大的是 {mut_label(worst)}：{ci_txt(ud[worst]['est'] * 100, np.array(ud[worst]['ci']) * 100, pp=True, sign=True)}。",
        "逐突变（pp，突变 − gold）：" + "；".join(
            f"{m} {ci_txt(ud[m]['est'] * 100, np.array(ud[m]['ci']) * 100, sign=True)}" + ("" if excludes0(ud[m]["ci"]) else "（不可分辨）")
            for m in MUTS5) + "。",
        (lambda lo2: f"“满足”率最低的两个变体是 {mut_label(lo2[0])}（{pct_ci(hs['met_rate'][ALL][lo2[0]])}）与 "
                     f"{mut_label(lo2[1])}（{pct_ci(hs['met_rate'][ALL][lo2[1]])}）；突变改写判据会改变其真值，"
                     "满足率差异本身不说明标注员更严或更松。")(sorted(MUTS, key=lambda m: hs["met_rate"][ALL][m]["est"]))]))

    # 3 judge–人类一致率
    jo = js["judge_overall"]
    best = max(c.models, key=lambda m: jo[m]["est"])
    worstj = min(c.models, key=lambda m: jo[m]["est"])
    pm = js["panel_by_mut"]
    S.append(f"""<h2>3 judge–人类一致率</h2>{figure(F["judge_heat"], f"数据范围：{ALL} {N:,} 项 × 9 judge（长表 {nlong:,} 行）。一致 = judge 的 MET/UNMET 等于 5 人多数票。(b) 为 9 judge 池化。")}""")
    S.append(ul([
        f"逐 judge 总一致率从 {worstj} {pct_ci(jo[worstj])} 到 {best} {pct_ci(jo[best])}。",
        "按变体池化：" + "；".join(f"{mut_label(m)} {pct_ci(pm[m])}" for m in MUTS) + "。",
        "逐批 × 变体的格子内项数约 40–100，单格差异不宜单独引用；批间比较看第 4 节逐批 AME 与第 6 节联合检验。"]))
    bc = js["by_consensus"]
    S.append(figure(F["by_consensus"], f"数据范围：{ALL}，9 judge 池化（粗线，95% CI）与逐 judge（细线）；橙色虚线为单标注员基线 n_agree/5（formulas.single_annotator_baseline）。"))
    S.append(ul([
        f"一致率随人类共识单调下降：5/5 {pct_ci(bc['5/5'])}，4/5 {pct_ci(bc['4/5'])}，3/5 {pct_ci(bc['3/5'])}。",
        "与“随机抽一名标注员”的基线（n_agree/5）相比：" + "；".join(
            f"{k} 档 judge {bc[k]['est']:.1%} vs 基线 {js['single_baseline'][k]:.0%}"
            + ("（judge 更高）" if bc[k]["ci"][0] > js["single_baseline"][k] else
               "（judge 更低）" if bc[k]["ci"][1] < js["single_baseline"][k] else "（CI 含基线，不可分辨）")
            for k in ("5/5", "4/5", "3/5")) + "。",
        "这说明 judge 的“错误”很大一部分发生在人类自身也不一致的题上（第 5 节量化）。"]))

    # 4 价目表
    S.append("<h2>4 价目表：突变的 AME</h2>")
    if r46:
        main = A[f"{ALL} 主口径"]
        paper = A["论文当前所用 876+G1–G4"]
        rows = [[mut_label(m)] + [f"{ci_txt(A[k][m][0], A[k][m][1], d=2, sign=True)}<br><span class=meta>n={A[k][m][2]}</span>"
                                  for k in A] for m in MUTS5]
        S.append(figure(F["forest"], f"AME = 把全部观测的突变类型设为该突变 vs 设为 gold 时预测一致率之差（formulas.ame_pp），"
                        f"GLM 固定效应（突变 + judge + 强/弱回答），95% 任务簇 bootstrap CI，B={r46['primary']['boot_B']}。"
                        f"主口径 {r46['data']['n_items']:,} 项 / {r46['data']['n_tasks']} task；论文当前所用口径 = "
                        f"<code>46_mixed_effects_v12.json</code>（876+G1–G4，{rpaper['data']['n_items']:,} 项）。"))
        S.append(table(["突变"] + list(A), rows))
        sig = [m for m in MUTS5 if excludes0(main[m][1])]
        same_sign = [m for m in MUTS5 if np.sign(main[m][0]) == np.sign(paper[m][0])]
        S.append(ul([
            f"{ALL} 主口径下 CI 不含 0 的突变：{'、'.join(mut_label(m) + ' ' + ci_txt(main[m][0], main[m][1], pp=True, d=2, sign=True) for m in sig) or '无'}；"
            f"其余（{'、'.join(m for m in MUTS5 if m not in sig)}）不可分辨。",
            f"与论文当前所用 876+G1–G4 口径对照：{len(same_sign)}/5 个突变点估计同号；两口径共享 G1–G4 的 1,999 项，不独立，"
            "差值不做显著性检验，只读方向与量级。",
            (f"去近重复双计权项（剔除 {dup['敏感性口径剔除数']} 项）后：" + "；".join(
                f"{m} {A[f'{ALL} 去近重复'][m][0]:+.2f}" for m in MUTS5) + "，与主口径差别在 CI 内。") if r46d
            else "去近重复敏感性口径（46 excl-dup）待完成。"]))
        it = r46["interaction"]["test_full"]
        S.append(f'<p class="meta">附：mutation × judge 全交互块检验（df={it["df"]}）bootstrap 协方差 Wald p = '
                 f'{_nan(it.get("p_bootcov")):.3f}；cluster-robust Wald p = {it["p_cluster"]:.3g}（46 注释：后者在 df 大而簇少时过度拒绝，以前者为准）。</p>')
    else:
        S.append(pending(f"{c.name_all} 合并口径的 46 主规格价目表", c.p46,
                         "46 在 tmux 会话 f11_46（主口径）/ f11_46dd（去近重复）中运行，单跑约 40 分钟；"))
    if ame:
        h = ame["heterogeneity"]
        S.append(figure(F["by_batch"], f"逐批 AME（46 主规格经 65.ame_block，B={B}）；标题里的异质性 p = 各批 AME 相对 {c.G[0]} 之差全为 0 的 Wald 检验，"
                        f"协方差取联合任务簇重抽（有效重抽 {ame['joint']['n_valid']}/{B}，46.boot_wald）。蓝 = G1–G4，橙 = 新批，菱形 = 合并子集。"))
        S.append(ul([
            "逐突变批间异质性：" + "；".join(f"{m} p={h[m]['p_bootcov']:.3f}（df={h[m]['df']}）" for m in MUTS5)
            + f"；全部突变联合 p = {h['全部突变']['p_bootcov']:.3f}（df={h['全部突变']['df']}）。",
            (lambda hs_: (f"批间异质性显著（p<0.05）的突变：{'、'.join(mut_label(m) for m in hs_)}；"
                          + "；".join(f"{m} 逐批 AME 从 {min(ame['per_subset'][g]['mutation_effects'][m]['ame_pp'] for g in c.G):+.1f} 到 "
                                      f"{max(ame['per_subset'][g]['mutation_effects'][m]['ame_pp'] for g in c.G):+.1f} pp" for m in hs_)
                          + "。批次（≈ 一组 5 名标注员）本身会改变突变效应的点估计，价目表应以合并口径与任务簇 CI 为准，单批数字不可单独引用。")
             if hs_ else "各突变的批间异质性均不显著（p≥0.05）；这只表示“批间差异不可分辨”，不等于证明相同。")(
                [m for m in MUTS5 if (h[m].get("p_bootcov") or 1) < .05]),
            "单批约 500 项，逐批 AME 的 CI 宽度普遍 > 8 pp。"]))
    else:
        S.append(pending("逐批 AME 与批间异质性检验", c.p_ame, "在 tmux 中运行 `97_report_f11.py --stage compute`（约 20 分钟），"))

    S.append(r2_section())

    # 5 错误归因
    ap = js["attr_pooled"]
    S.append(f"""<h2>5 错误归因</h2>{figure(F["attr"], f"数据范围：{ALL} 长表 {nlong:,} 行，judge 错误 {ap['n_err']:,} 次。份额 = formulas.error_attribution_shares，条件错误率与 RR = stats.conditional_error_rates；95% 任务簇 CI。虚线 = 人类 5/5 项在观测中的占比（若错误与共识无关，份额应落在虚线处）。")}""")
    ag = js["attr_by_group"]
    S.append(ul([
        f"池化：{ap['share_llm_specific']:.1%} [{ap['ci_llm'][0]:.1%}, {ap['ci_llm'][1]:.1%}] 的 judge 错误发生在人类 5/5 全票项上（“LLM 特有缺陷”），"
        f"其余 {ap['share_intrinsic_ambiguity']:.1%} 落在人类分歧项。",
        f"全票项占观测 {ap['share_unanimous_obs']:.1%}，错误份额低于这一占比，说明错误向分歧项集中：分歧项错误率 "
        f"{ap['cond_err_out']:.2%} vs 全票项 {ap['cond_err_in']:.2%}，RR = {ap['cond_rr']:.2f} [{ap['ci_rr'][0]:.2f}, {ap['ci_rr'][1]:.2f}]。",
        f"但仍有约 {ap['share_llm_specific']:.0%} 的错误无法用“题本身有歧义”解释；逐 judge 份额见左图。",
        "逐批份额：" + "；".join(f"{g} {ag[g]['share_llm_specific']:.1%}" for g in c.G) + "。"]))

    # 6 批次漂移
    S.append("<h2>6 批次漂移：能否合并</h2>")
    if dr:
        S.append(figure(F["drift"], f"{dr['pair']}；所有差值都在同一组重抽 task 上联合计算（item 表与 judge 长表按 task 一同进出），B={B}。"
                        "α 以 ×100 作图（正文为原值差），其余为 pp；蓝色方块 = 去掉近重复批后的旧批 − 新批。"))
        def fmt_sig(M):
            sg = [k for k, v in M.items() if excludes0(v["ci"])]
            return sg, ("；".join(f"{k} {ci_txt(M[k]['est'] * (1 if 'α' in k else 100), np.array(M[k]['ci']) * (1 if 'α' in k else 100), d=3 if 'α' in k else 2, sign=True)}"
                                  for k in sg) or "无")
        sigd, t1 = fmt_sig(dr["metrics"])
        items_ = [f"{dr['pair']}：CI 不含 0 的指标 —— {t1}；其余不可分辨。"]
        if dr.get("metrics_nodup"):
            sg2, t2 = fmt_sig(dr["metrics_nodup"])
            items_.append(f"去掉有近重复标注员对的 {'、'.join(dr['dup_groups'])} 后（{dr['pair_nodup']}）：CI 不含 0 的指标 —— {t2}。"
                          "两组对比都显著的差异不能归因于近重复对的虚高。")
        items_.append("judge 侧（面板一致率）与终标满足率的旧/新批差都小；差异集中在人类一致性（5/5 占比、α）上："
                      "新批的标注员分歧更多，而 judge 与多数票的一致率几乎不变。"
                      if not any(excludes0(dr["metrics"][k]["ci"]) for k in dr["metrics"] if k.startswith("面板") or k.startswith("人类终标"))
                      else "judge 侧或终标满足率也出现可分辨的旧/新批差，见图。")
        if ame:
            d = ame["old_minus_new"]["by_mutation"]
            sa = [m for m in MUTS5 if excludes0(d[m]["ci"])]
            items_.append("逐突变 AME 差：" + "；".join(f"{m} {ci_txt(d[m]['diff'], d[m]['ci'], d=2, sign=True)}" for m in MUTS5)
                          + ("。" if not sa else f"；其中 {'、'.join(sa)} 显著。"))
        ame_sig = bool(ame and any(excludes0(ame["old_minus_new"]["by_mutation"][m]["ci"]) for m in MUTS5))
        items_.append("合并判断：" + (
            "主要指标与 AME 均无可分辨的旧/新批差异，按同一口径合并在统计上站得住（这只是“未检出差异”，CI 宽度即可排除的漂移上限）。"
            if not sigd and not ame_sig else
            ("价目表关心的量（AME）" + ("在旧/新批间不可分辨" if ame and not ame_sig else "见上" if ame else "待 compute 阶段")
             + (f"（但各批之间的 AME 异质性 p = {ame['heterogeneity']['全部突变']['p_bootcov']:.3f}，批间波动来自单批内部而非旧/新两段的系统差）"
                if ame and (ame["heterogeneity"]["全部突变"].get("p_bootcov") or 1) < .05 else "")
             + "；但人类一致性在旧/新批间有可分辨差异 —— 合并做价目表可行，凡是依赖人类共识强度的分析"
               "（第 3 节分层、第 5 节归因）须分批报告或把批次作为协变量。")))
        S.append(ul(items_))

    S.append(r7_section())

    # 生成脚本与产出
    files = [("96_merge_g1g6.py", f"合并 {c.name_all} 终标（自动发现批次）", [c.P["main"], c.P["dedup"], c.P["report"]]),
             ("46_mixed_effects.py", "价目表 AME（tmux 运行，见更新流程）", [c.p46, c.p46_dedup]),
             ("97_report_f11.py --stage compute", "逐批 AME、批间异质性、旧/新批 AME 差", [c.p_ame]),
             ("97_report_f11.py", "本报告的全部统计与图", [c.p_stats, out_html]),
             ("124_review_price_pool.py", "第 4b 节：价目表的池效应与适用子集（评审复算 R2）", [P124]),
             ("125_exclusion_rates.py", "第 7 节：剔除率（评审复算 R7）", [P125])]
    rows = [[f"<code>experiments/analysis/{s}</code>", d, "<br>".join(
        f"<code>{p.relative_to(ROOT)}</code>" + ("" if p.exists() or p == out_html else "（尚未生成）") for p in ps)]
        for s, d, ps in files]
    rows.append(["对照", "论文当前所用的 876+G1–G4 口径", f"<code>{PAPER46.relative_to(ROOT)}</code>"])
    rows.append(["输入", "53 解析件（每组最新）", "<br>".join(f"<code>{p.relative_to(ROOT)}</code>" for p in c.files.values())])
    S.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], rows)
             + '<p class="meta">更新流程：新批次经 53 解析落盘 → 96 → tmux 跑 46（主口径、excl-dup）与 97 --stage compute → 97。'
               "批次列表由 lib.io.latest_batch_files 自动发现，合并件 tag 由 96.tag_of 生成（从 G1 连续为 g1g&lt;N&gt;，有缺组时为显式段列表，如 G7 未回时的 g1-6_8），不覆盖旧件。</p>")
    return (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>F1.1 标注与judge一致性</title>'
            f"<style>{CSS}</style></head><body><main>{''.join(S)}</main></body></html>")


# ================================================================ 评审复算 R2 / R7（v0.4 第 1 轮）
#: 撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:55
#: 工单 openspec/changes/paper-rewrite/review-r1-recompute.md；只读 124 / 125 的产出 json，不重算；主口径（第 4 节）不动
REVIEW_TAG = "2026-10-19 评审复算 R1–R7"
REVIEW_AUTHOR = "develop agent（评审复算 R1–R7）"
P124 = OUT_D / "124_review_price_pool.json"
P125 = OUT_D / "125_exclusion_rates.json"
R2_ARMS = [("main", "主口径（46 主规格，复现）", C_ALL, "o"), ("pool", "(a) + 标注池固定效应", "#4c78a8", "s"),
           ("sub", "(b1) 适用子集：只用母判据金标准", "#59a14f", "^"), ("subpool", "(b1) + 池固定效应", "#9c755f", "v"),
           ("pair", "(b2) 单元内配对差（无模型）", "#e15759", "D"), ("own", "(c) judge 自身偏差项（F1.1.1 分解第三项；G1–G8 项，同 46）", "#b07aa1", "P"),
           ("ownall", "(c′) 同 (c)，876 + G1–G8 项（F1.1.1 主口径）", "#d4a6c8", "X")]


def r2_rows(R: dict) -> dict:
    """{口径: {算子: {"est", "ci"}}}；(c) 取 98 的 down_b4k（只用 G1–G8 项，与 46 同一批人类项），(c′) 取 down（876 + G1–G8），×100。"""
    St, out = R["stats"], {}
    for k, *_ in R2_ARMS:
        if k == "own":
            out[k] = {m: R["own"][f"down_b4k|{m}"] for m in MUTS5}
        elif k == "ownall":
            out[k] = {m: R["own"][f"down|{m}"] for m in MUTS5}
        else:
            out[k] = {m: St[f"{k}|{m}"] for m in MUTS5}
    return out


def fig_r2(R: dict) -> str:
    rows = r2_rows(R)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, m in enumerate(MUTS5):
        y0 = len(MUTS5) - 1 - i
        for j, (k, lab, col, mk) in enumerate(R2_ARMS):
            e = rows[k][m]
            y = y0 + .36 - j * .72 / (len(R2_ARMS) - 1)
            ax.errorbar(e["est"], y, xerr=[[e["est"] - e["ci"][0]], [e["ci"][1] - e["est"]]], fmt=mk, color=col,
                        ms=4.5, lw=1, capsize=2, label=lab if i == 0 else None)
    ax.axvline(0, color=C_GREY, lw=.8)
    ax.set_yticks(range(len(MUTS5)), [mut_label(m) for m in MUTS5][::-1])
    ax.set_xlabel("Mk − 金标准：judge 与人类多数票一致率之差（pp，95% 任务簇 CI）")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    fig.tight_layout()
    return fig_png(fig)


def robust_txt(rows: dict, sig, own: dict) -> str:
    """哪些算子在全部口径下都显著为负 / 只在模型口径下显著（(c) 与 (a)(b) 分开读）。"""
    model_arms = [k for k, *_ in R2_ARMS if not k.startswith("own")]
    allneg = [m for m in MUTS5 if all(sig(rows[k][m]) and rows[k][m]["est"] < 0 for k, *_ in R2_ARMS)]
    modneg = [m for m in MUTS5 if m not in allneg and all(sig(rows[k][m]) and rows[k][m]["est"] < 0 for k in model_arms)]
    rng = lambda m, ks: f"{min(rows[k][m]['est'] for k in ks):+.1f}…{max(rows[k][m]['est'] for k in ks):+.1f} pp"  # noqa: E731
    out = []
    if allneg:
        out.append("、".join(mut_label(m) for m in allneg) + f" 的代价在全部 {len(R2_ARMS)} 种口径下都显著为负（"
                   + "、".join(f"{m} {rng(m, [k for k, *_ in R2_ARMS])}" for m in allneg) + "）。")
    if modneg:
        out.append("、".join(mut_label(m) for m in modneg) + f" 的代价在 (a)(b) 的 {len(model_arms)} 种一致率口径下都显著为负（"
                   + "、".join(f"{m} {rng(m, model_arms)}" for m in modneg) + "）；只算 judge 自身偏差项时，(c) G1–G8 项 "
                   + "、".join(f"{m} {ci_txt(rows['own'][m]['est'], rows['own'][m]['ci'], d=2, sign=True)}" for m in modneg)
                   + "，(c′) 876 + G1–G8 项 "
                   + "、".join(f"{m} {ci_txt(rows['ownall'][m]['est'], rows['ownall'][m]['ci'], d=2, sign=True)}" for m in modneg)
                   + "——占同一分解里一致率差 ΔA 的 " + "、".join(f"{m} {own[f'down_b4k|{m}']['est'] / own[f'dA_b4k|{m}']['est']:.0%}（c）/ {own[f'down|{m}']['est'] / own[f'dA|{m}']['est']:.0%}（c′）" for m in modneg)
                   + "，显著性取决于人类项集。一致率代价里另一块是“改写后人也更拿不准”（人类清晰度下降与人类抽样成分），不能全记在 judge 头上。")
    return "".join(out)


def r2_section() -> str:
    R = load_json(P124)
    if not R:
        return pending("评审复算 R2：价目表的池效应与适用子集", P124, "运行 `124_review_price_pool.py`（约 15 分钟），")
    St, n, rows = R["stats"], R["n"], r2_rows(R)
    sig = lambda e: excludes0(e["ci"])  # noqa: E731
    cell = lambda e: (f"{'<b>' if sig(e) else ''}{ci_txt(e['est'], e['ci'], d=2, sign=True)}{'</b>' if sig(e) else ''}")  # noqa: E731
    head = ["算子"] + [lab for _, lab, *_ in R2_ARMS] + ["选择效应：母判据金标准 − 全体金标准"]
    trs = [[mut_label(m)] + [cell(rows[k][m]) for k, *_ in R2_ARMS] + [cell(St[f"sel|{m}"])] for m in MUTS5]
    # 结论层变化：相对主口径，显著性翻转或符号翻转
    chg = []
    for k, lab, *_ in R2_ARMS[1:]:
        for m in MUTS5:
            a, b = rows["main"][m], rows[k][m]
            if sig(a) != sig(b) or (sig(a) and sig(b) and np.sign(a["est"]) != np.sign(b["est"])):
                chg.append(f"{mut_label(m)} 在 {lab.split('：')[0].split('（')[0]} 下"
                           f"{'由不显著变为显著' if sig(b) else '由显著变为 CI 含 0'}（{ci_txt(b['est'], b['ci'], d=2, sign=True)} pp）")
    m46 = R["ref46"]
    rec = max(abs(St[f"main|{m}"]["est"] - m46[m]["est"]) for m in MUTS5)
    dpool = max(abs(St[f"d_pool|{m}"]["est"]) for m in MUTS5)
    dsub = {m: St[f"d_sub|{m}"] for m in MUTS5}
    out = [f"<h2>4b 评审复算 R2：价目表的池效应与适用子集（新口径并排，主口径不动）</h2>",
           f'<p class="meta">撰写者：{REVIEW_AUTHOR}　时间：{R["meta"]["generated_at"]}　工单 '
           "<code>openspec/changes/paper-rewrite/review-r1-recompute.md</code> R2（白队 B1/M1、红队·数学 RM-17）。"
           f"计算 <code>experiments/analysis/124_review_price_pool.py</code> → <code>{P124.relative_to(ROOT)}</code>；"
           f"同一份长表（{n['rows']:,} 行 = {n['items']:,} 项 × 9 judge，{n['tasks']} task，G1–G8 终标），"
           f"95% 百分位任务簇 bootstrap，B = {R['meta']['B']}，一组重抽同时用于全部口径。</p>",
           figure(fig_r2(R), f"每个算子 {len(R2_ARMS)} 种口径，点估计 ± 95% CI。(a)(b1) 仍是 46 的 GLM（算子 + judge + 回答档位）+ AME，"
                  "(b1) 在适用子集上拟合并评估；(b2) 不用模型：单元 = 判据族 × 回答档位 × judge（M5 为 任务 × 回答档位 × judge），"
                  "Mk 行减去同单元金标准行的均值后平均（formulas.family_paired_diff）；(c) 取 F1.1.1 一致率分解中扣掉人类抽样成分后的 judge 自身项"
                  "（98_three_layer_g1g8.json 的 down_b4k / down：(c) 只用 G1–G8 项、与 46 同一批人类项，(c′) 再加 876 定版；Beta 先验在重抽中固定，CI 来自 98 自己的任务簇重抽）。"),
           table(head, trs),
           ul([f"对账：主口径复现 46_mixed_effects_g1g8.json 的 AME，最大差 {rec:.2g} pp。",
               f"<b>(a) 池效应</b>：池 = 标注批次 G1…G8（每批固定 5 人；每个 task 平均跨 {n['pool_tasks_per_task']:.1f} 个池，池效应可识别）。"
               f"加池固定效应后 AME 最多移动 {dpool:.2f} pp（" + "、".join(f"{m} {ci_txt(St[f'd_pool|{m}']['est'], St[f'd_pool|{m}']['ci'], d=2, sign=True)}" for m in MUTS5)
               + "，同一组重抽上的配对差）。这与各池内算子构成几乎相同（第 1 节）一致：池间宽严差对金标准与改写项大致同等作用，进不了算子差。",
               "<b>(b) 适用子集</b>：母判据金标准项 = " + "、".join(f"{m} {n['parent_gold_items'][m]}" for m in MUTS5)
               + f" 项（全体金标准 {n['items_by_mut']['base']}）。(b1) − 主口径："
               + "、".join(f"{m} {ci_txt(dsub[m]['est'], dsub[m]['ci'], d=2, sign=True)}" for m in MUTS5) + " pp。"
               "选择效应（母判据金标准一致率 − 全体金标准）：" + "、".join(f"{m} {ci_txt(St[f'sel|{m}']['est'], St[f'sel|{m}']['ci'], d=2, sign=True)}" for m in MUTS5)
               + " pp——正值表示算子挑中的判据本来就更容易判，主口径把这部分难度差算进了算子效应（使代价被低估），负值相反。",
               "(b2) 配对单元：" + "、".join(f"{m} {n['pair'][m]['n']:,} 行 / {n['pair'][m]['n_units']:,} 单元（未配上 {n['pair'][m]['n_unmatched']}）" for m in MUTS5) + "。",
               "<b>(c) judge 自身偏差项</b>：一致率差 = 人类清晰度差 + judge 项差，judge 项再扣人类抽样成分（F1.1.1 第 4 节）；"
               "它回答“judge 自己的偏离让一致率掉了多少”，不把“改写后人也更拿不准”算在 judge 头上。",
               "<b>结论层变化</b>（相对主口径）：" + ("；".join(chg) if chg else "无（显著性与符号在全部新口径下不变）") + "。",
               "读法：主口径（第 4 节）原样保留。" + robust_txt(rows, sig, R["own"]) + f"池固定效应对价目表的影响不超过 {dpool:.2f} pp。"
               + (("限于母判据（b1）后点估计的移动方向在全部算子上都与选择效应相反" if all(np.sign(dsub[m]["est"]) == -np.sign(St[f"sel|{m}"]["est"]) for m in MUTS5)
                 else "限于母判据（b1）后点估计的移动与选择效应的方向不全相反") + "：价目表里“相对全体金标准”的读法应改为“相对母判据”，"
               "两者之差就是算子适用子集本身的难易（选择效应）。")])]
    return "".join(out)


def r7_section() -> str:
    R = load_json(P125)
    if not R:
        return pending("评审复算 R7：剔除率", P125, "运行 `125_exclusion_rates.py`（约 10 秒），")
    pan, fin, hist, H, sens = R["judge_panel"], R["judge_final"], R["judge_history"], R["human"], R["sensitivity_m3"]
    models = R["meta"]["models"]
    vers = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]
    trs = []
    for v in vers + ["all"]:
        a, h = pan.get(f"all|{v}"), pan.get(f"human|{v}")
        if not a:
            continue
        trs.append([("全部" if v == "all" else v), f"{a['n']:,}", f"{a['error']:.3%}", f"{a['ca']:.3%}（{a['n_ca']}）",
                    (f"{h['n']:,}" if h else "—"), (f"{h['error']:.3%}" if h else "—"), (f"{h['ca']:.3%}（{h['n_ca']}）" if h else "—")])
    caj = {md: fin[f"human|{md}|all"]["ca"] * fin[f"human|{md}|all"]["n"] for md in models}
    g = H["G1-G8"]
    dS = {m: sens["as_disagree"]["ame_pp"][m] - sens["drop"]["ame_pp"][m] for m in MUTS5}
    rec = sum(x["recovered_ok"] for x in hist.values())
    r46 = load_json(OUT_D / "46_mixed_effects_g1g8.json")
    R46_HALF = {r["mutation"]: (r["ame_ci_pp"][1] - r["ame_ci_pp"][0]) / 2 for r in r46["primary"]["mutation_effects"]} if r46 else {}
    out = ["<h2>7 评审复算 R7：剔除率与“无法判定”的处理</h2>",
           f'<p class="meta">撰写者：{REVIEW_AUTHOR}　时间：{R["meta"]["generated_at"]}　工单 R7（白队 M10）。'
           f"计算 <code>experiments/analysis/125_exclusion_rates.py</code> → <code>{P125.relative_to(ROOT)}</code>；"
           f"主网格 {R['meta']['prompt']}，9 judge，同 item 取最后一行（同 46 / 98）；比例的分母 = 发出的判定（含失败）。</p>",
           table(["版本", "全部判定项 × judge", "非 ok（解析失败 / 拒答 / 超时）", "CANNOT_ASSESS（条）",
                  "其中带人类标注", "非 ok", "CANNOT_ASSESS（条）"], trs),
           ul([f"最终口径下非 ok 为 0：主网格历史上有 {sum(x['items_ever_nonok'] for x in hist.values()):,} 个 judge × 项出现过非 ok 记录"
               f"（{sum(x['nonok_records'] for x in hist.values()):,} 条，集中在 "
               + "、".join(f"{md} {hist[md]['items_ever_nonok']}" for md in models if hist[md]["items_ever_nonok"] >= 50)
               + f"），{rec:,} 个全部经重试得到 ok；没有永久缺失。",
               "judge 输出 CANNOT_ASSESS 的极少：带人类标注的分析项上共 " + f"{pan['human|all']['n_ca']} 条（{pan['human|all']['ca']:.3%}），"
               + "按 judge：" + "、".join(f"{md} {int(round(caj[md]))}" for md in models if caj[md] > 0)
               + "；按版本见上表（去自包含 M3 最多）。这些条目在 46 / 98 中丢弃。",
               f"敏感性：把 judge 的 CANNOT_ASSESS 当作“与人类不一致”保留（46.build_long 的 nonok_as_disagree），G1–G8 主规格 GLM 的 AME 点估计变化："
               + "、".join(f"{m} {dS[m]:+.2f}" for m in MUTS5) + " pp（主口径 → 敏感性："
               + "、".join(f"{m} {sens['drop']['ame_pp'][m]:+.2f} → {sens['as_disagree']['ame_pp'][m]:+.2f}" for m in MUTS5)
               + "）。" + (lambda mx, hw: f"移动最大的是 {mut_label(mx)}（{dS[mx]:+.2f} pp），为主口径 CI 半宽（{hw:.2f} pp）的 {abs(dS[mx]) / hw:.0%}：剔除不足以扭曲价目表。")(
                   max(MUTS5, key=lambda m: abs(dS[m])), R46_HALF.get(max(MUTS5, key=lambda m: abs(dS[m])), float("nan"))),
               f"人类“无法判定”票：876 定版 {H['876']['ca_votes']} 票；G1–G8 {g['votes']:,} 票中 {g['ca_votes']} 票（{g['ca_vote_rate']:.2%}），"
               f"分布在 {sum(v for k, v in g['items_by_n_ca'].items() if k != '0')} 项、每项至多 1 票"
               f"（按版本 {', '.join(f'{k} {v}' for k, v in sorted(g['items_with_ca_by_version'].items()))}）。",
               f"处理：q̂ = 满足票 / m，m 只计二值票；有一票“无法判定”的项 m = 4（共 {g['m_dist'].get('4', 0)} 项，即论文里 m = 4 的项的来源），"
               f"m = 4 且 2:2 的无严格多数项 {g['items_tie_no_majority']} 个（96 / 98 口径下剔除）。多数票终标同样只在二值票中取。",
               f"α：第 2 节报三类 α 与两类 α 两种口径，二者差别只来自上述 {g['ca_votes'] + H['876']['ca_votes']} 票“无法判定”。"])]
    return "".join(out)


def review_vlog(vlog: list, prev: list, entry: dict) -> list:
    """把评审复算的说明记进版本记录（只记一次；规则同 98.once_note）。"""
    m98 = load_module("m98_once", "experiments/analysis/98_three_layer.py")
    txt = (f"{REVIEW_TAG}（{REVIEW_AUTHOR}，工单 review-r1-recompute.md R2 / R7）：新增第 4b 节（价目表的池固定效应、"
           "母判据适用子集、单元内配对差与 judge 自身偏差项四种口径并排，读 124_review_price_pool.json）与第 7 节"
           "（judge 剔除率、人类“无法判定”票的处理，读 125_exclusion_rates.json）；第 1–6 节主口径数字不变")
    return m98.once_note(vlog, prev, entry, REVIEW_TAG, txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report"])
    ap.add_argument("--groups", default="", help="逗号分隔；缺省 = 自动发现全部组")
    ap.add_argument("--out", default=str(REPORT_DEFAULT))
    a = ap.parse_args()
    c = Ctx([g for g in a.groups.split(",") if g] or None)
    print(f"[批次] {c.G} → tag {c.tag}；长表 {len(c.df)} 行 / {c.df['item_id'].nunique()} item", flush=True)
    if a.stage == "compute":
        stage_compute(c)
    else:
        stage_report(c, Path(a.out))


if __name__ == "__main__":
    main()
