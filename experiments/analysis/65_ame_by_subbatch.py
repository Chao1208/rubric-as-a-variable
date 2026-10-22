#!/usr/bin/env python3
"""按来源子批拆解合并口径（876g1g4）的突变 AME：M1 / M5 点估计为什么比 876 口径小。

撰写者：develop agent（数字冻结）　时间：2026-09-23 21:50

问题
    876 口径 M1 −5.68 / M5 −8.15 pp，合并口径（876 + G1–G4，2,875 item）降到 −4.08 / −5.35。
    合并口径的 item 集合是 876 与 G1–G4 的无交并集，缩小只能来自"G1–G4 的效应本身更小"
    或"两批的构成不同"。本脚本逐项检验，不做推测：
      ame   各来源子批（776 / trial100 / 876 / G1 / G2 / G3 / G4 / G1–G4 / 776+G1–G4 / 合并）
            分别跑 46 的主规格（GLM 固定效应 + task 级 cluster bootstrap AME + GEE p）；
            另对 876 与 G1–G4 各跑两个调整：+任务域固定效应（同 46 的 A5）、只留人工全票
            item（同 46 的 A2）；以及 876 逐组累加 G1..G4 的轨迹。
      diff  联合 task 级 cluster bootstrap：每次重抽 240 个 task，**同一组 task** 下分别在
            两个子批上重拟合、算 AME，得到差值分布 → 差值的百分位 CI 与双侧 bootstrap p。
            两批共享 task，独立 bootstrap 再相减会高估差值方差，所以必须联合重抽。
      comp  构成描述：逐来源 × 逐突变臂的 n、人工共识分布、人工满足率、judge 池化对齐率、
            两类错误率（judge 判不满足而人工满足 / 反之）、面板全票率、弱回答占比、任务域占比，
            以及逐共识档的对齐率。只数数，不含推断。
      icc   零模型方差分解：合并口径上 (1|task)+(1|family) 与 (1|task)+(1|family)+(1|item)
            两个 VB GLMM，回答"family 与 item 不再一一对应后，family 截距是否可解读"；
            另数 family 结构（family 规模分布、同 family 内是否同时有 base 与突变 item）。
      dup4  G2 / G3（有近重复标注员对的两组）各去掉对中一人，用 4 人多数票重算 AME，
            检验近重复对是否造成这两组的零效应。

口径
    全部直接调 46 的函数（build_long / make_design / analyse_main / glmm_fit / glmm_vc），
    AME 用 `lib.formulas.ame_pp`，簇用 `lib.stats.build_clusters(order="sorted")`，
    不就地重写任何公式。B 缺省 2000、seed 20260909（与 46 主规格相同）。
    来源由合并文件的 `batch` 字段划分：0 = trial100、1–6 = 776、101–104 = G1–G4。
    零 API 调用；只读 `results/judge/` 已有判定。

输出（每个 part 一个文件，允许并行跑）
    results/analysis/65_ame_by_subbatch_{ame,diff,comp,icc,dup4}.json

用法（工作区根目录）
    .venv/bin/python experiments/analysis/65_ame_by_subbatch.py --part ame [--B 2000]
    ame / diff / icc 单次各需十余分钟到数十分钟，按项目规则用 tmux 发射。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas, io as libio, labels as lib, stats as libstats  # noqa: E402

HUMAN_F = REPO / "results/human/rubric_sensitivity_876g1g4_final.jsonl"
OUT_D = REPO / "results/analysis"
MUTS5 = ["M1", "M2", "M3", "M4", "M5"]
MAIN10_EXCL = "Kimi_K3"          # 已移出主网格；面板全票率只看其余 10 个


def load_script(name: str, fname: str):
    """importlib 加载数字开头的分析脚本（其 main() 有 __main__ 守卫，不会写盘）。"""
    spec = importlib.util.spec_from_file_location(name, REPO / "experiments/analysis" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load46():
    return load_script("m46", "46_mixed_effects.py")


def source_of(batch: int) -> str:
    if batch == 0:
        return "trial100"
    if 1 <= batch <= 6:
        return "776"
    return f"G{batch - 100}"


#: 子批定义：名字 → 包含的来源
SUBSETS = {
    "776": {"776"}, "trial100": {"trial100"}, "876": {"776", "trial100"},
    "G1": {"G1"}, "G2": {"G2"}, "G3": {"G3"}, "G4": {"G4"},
    "G1+G2": {"G1", "G2"}, "G3+G4": {"G3", "G4"}, "G1–G4": {"G1", "G2", "G3", "G4"},
    "776+G1–G4": {"776", "G1", "G2", "G3", "G4"},
    "876g1g4": {"776", "trial100", "G1", "G2", "G3", "G4"},
}
CUMUL = [("876", {"776", "trial100"}), ("876+G1", {"776", "trial100", "G1"}),
         ("876+G1+G2", {"776", "trial100", "G1", "G2"}),
         ("876+G1+G2+G3", {"776", "trial100", "G1", "G2", "G3"}),
         ("876g1g4", {"776", "trial100", "G1", "G2", "G3", "G4"})]
#: diff 的对比：(A, B) → 报 AME_A − AME_B（以及逐臂原始对齐率、面板全票率之差）
PAIRS = [("876", "G1–G4"), ("trial100", "776"), ("776", "G1–G4"), ("G1+G2", "G3+G4"),
         ("G1", "G2"), ("G1", "G3"), ("G1", "G4"), ("G2", "G3"), ("G2", "G4"), ("G3", "G4")]
ARMS = ["base"] + MUTS5


def load_df(m46, human_f: Path):
    m46.HUMAN_F = human_f
    human, items = m46.load_human(), m46.load_items()
    df = m46.build_long(human, items, m46.MODELS)
    src = {i: source_of(r["batch"]) for i, r in human.items()}
    df["source"] = df["item_id"].map(src)
    return human, items, df


def sub(df, srcs: set) -> pd.DataFrame:
    return df[df["source"].isin(srcs)].reset_index(drop=True)


def ame_block(m46, d: pd.DataFrame, B: int, seed: int, with_category=False) -> dict:
    t0 = time.time()
    try:
        r = m46.analyse_main(d, m46.MODELS, B, seed, with_category=with_category, do_glmm=False)
    except Exception as e:                                   # 小子批上 GEE 可能不收敛
        return {"error": f"{type(e).__name__}: {e}", "n_obs": len(d)}
    keep = ("mutation", "n_obs", "n_items", "agree_rate", "ame_pp", "ame_ci_pp", "ame_ci_width_pp",
            "or_gee", "p_gee", "small_cell", "wide_ci")
    return {"n_obs": r["n_obs"], "n_items": r["n_items"], "n_tasks": r["n_tasks"],
            "n_families": r["n_families"], "agree_overall": r["agree_overall"],
            "boot_B": r["boot_B"], "boot_fails": r["boot_fails"],
            "base_agree_rate": float(d.loc[d["mutation"] == "base", "agree"].mean()),
            "mutation_effects": {x["mutation"]: {k: x[k] for k in keep} for x in r["mutation_effects"]},
            "seconds": round(time.time() - t0, 1)}


def part_ame(m46, df, B, seed) -> dict:
    out = {"per_subset": {}, "adjusted": {}, "cumulative": {}}
    for name, srcs in SUBSETS.items():
        out["per_subset"][name] = ame_block(m46, sub(df, srcs), B, seed)
        _log(name, out["per_subset"][name])
    for name in ("876", "G1–G4"):
        d = sub(df, SUBSETS[name])
        out["adjusted"][f"{name}|+category"] = ame_block(m46, d, B, seed, with_category=True)
        _log(f"{name}|+category", out["adjusted"][f"{name}|+category"])
        du = d[d["n_agree"] == 5].reset_index(drop=True)
        out["adjusted"][f"{name}|unanimous_only"] = ame_block(m46, du, B, seed)
        _log(f"{name}|unanimous_only", out["adjusted"][f"{name}|unanimous_only"])
    for name, srcs in CUMUL:
        if name in ("876", "876g1g4"):
            out["cumulative"][name] = out["per_subset"][name]
        else:
            out["cumulative"][name] = ame_block(m46, sub(df, srcs), B, seed)
            _log(name, out["cumulative"][name])
    return out


def _log(name, blk):
    if "error" in blk:
        print(f"  {name:<22} 失败：{blk['error']}", flush=True)
        return
    s = "  ".join(f"{m} {e['ame_pp']:+6.2f} [{e['ame_ci_pp'][0]:+.2f},{e['ame_ci_pp'][1]:+.2f}] n{e['n_items']}"
                  for m, e in blk["mutation_effects"].items())
    print(f"  {name:<22} item {blk['n_items']:>5} base对齐 {blk['base_agree_rate']:.4f} | {s} ({blk['seconds']}s)",
          flush=True)


# ------------------------------------------------------------------ diff：联合 task bootstrap
class Fitter:
    """一个子批的 GLM 主规格（与 46.analyse_main 同设计矩阵与反事实），供联合重抽反复拟合。

    顺带携带两个不需拟合的描述量，随同一组重抽 task 一起算：
      raw   逐臂原始对齐率（行 = item × 模型）
      pu    逐臂面板全票率（item 级；10 个主网格模型判定全同，**只依赖 judge、与人工无关**）
    """

    def __init__(self, m46, d: pd.DataFrame, panel_unan: dict):
        self.y = d["agree"].to_numpy(float)
        self.arm = d["mutation"].to_numpy()
        self.X = np.asarray(m46.make_design(d, m46.MODELS, False), float)
        self.cf = {lv: np.asarray(m46.make_design(d.assign(mutation=lv), m46.MODELS, False), float)
                   for lv in m46.MUTS}
        tasks = d["task"].to_numpy()
        self.keys = sorted(set(tasks))
        self.rows = dict(zip(self.keys, libstats.build_clusters(tasks, order="sorted")))
        it = d.drop_duplicates("item_id")
        self.i_arm = it["mutation"].to_numpy()
        self.i_pu = np.array([panel_unan[i] for i in it["item_id"]], float)
        i_tasks = it["task"].to_numpy()
        self.i_rows = dict(zip(sorted(set(i_tasks)), libstats.build_clusters(i_tasks, order="sorted")))

    def ame(self, params) -> dict:
        return {m: formulas.ame_pp(params, self.cf[m], self.cf["base"]) for m in MUTS5}

    def fit(self, ii=None):
        y, X = (self.y, self.X) if ii is None else (self.y[ii], self.X[ii])
        return sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=200).params

    def desc(self, ii=None, jj=None) -> dict:
        y, arm = (self.y, self.arm) if ii is None else (self.y[ii], self.arm[ii])
        pu, iarm = (self.i_pu, self.i_arm) if jj is None else (self.i_pu[jj], self.i_arm[jj])
        return {**{f"raw_{a}": float(y[arm == a].mean()) if (arm == a).any() else np.nan for a in ARMS},
                **{f"pu_{a}": float(pu[iarm == a].mean()) if (iarm == a).any() else np.nan for a in ARMS}}

    @staticmethod
    def _cat(rows, picked):
        parts = [rows[t] for t in picked if t in rows]
        return np.concatenate(parts) if parts else np.array([], int)

    def resample(self, picked_tasks):
        return self._cat(self.rows, picked_tasks), self._cat(self.i_rows, picked_tasks)


def panel_unanimity(df) -> dict:
    main = df[df["model"] != MAIN10_EXCL]
    return (main.groupby("item_id")["verdict"].nunique() == 1).to_dict()


def part_diff(m46, df, B, seed) -> dict:
    names = sorted({x for p in PAIRS for x in p})
    pu = panel_unanimity(df)
    F = {n: Fitter(m46, sub(df, SUBSETS[n]), pu) for n in names}
    point = {n: {**F[n].ame(F[n].fit()), **F[n].desc()} for n in names}
    tasks = sorted(df["task"].unique())
    rng = np.random.default_rng(seed)
    draws = {n: [] for n in names}
    fails = Counter()
    t0 = time.time()
    for b in range(B):
        pick = rng.choice(len(tasks), size=len(tasks), replace=True)
        picked = [tasks[j] for j in pick]
        for n in names:
            ii, jj = F[n].resample(picked)
            try:
                p = F[n].fit(ii)
                a = {**F[n].ame(p), **F[n].desc(ii, jj)} if np.all(np.isfinite(p)) else None
            except Exception:
                a = None
            if a is None:
                fails[n] += 1
            draws[n].append(a)
        if (b + 1) % 200 == 0:
            print(f"  diff 重抽 {b + 1}/{B}（{time.time() - t0:.0f}s）", flush=True)
    out = {"B": B, "seed": seed, "n_tasks_pool": len(tasks), "fails": dict(fails),
           "point": point, "pairs": {}}
    keys = MUTS5 + [f"raw_{a}" for a in ARMS] + [f"pu_{a}" for a in ARMS]
    for a, b in PAIRS:
        rec = {}
        for k in keys:
            v = np.array([x[k] - y[k] for x, y in zip(draws[a], draws[b]) if x is not None and y is not None])
            v = v[np.isfinite(v)]
            lo, hi = np.percentile(v, 2.5), np.percentile(v, 97.5)
            p2 = float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
            rec[k] = {"diff": point[a][k] - point[b][k], "ci": [float(lo), float(hi)],
                      "p_boot_2sided": p2, "n_valid": int(len(v))}
        out["pairs"][f"{a} − {b}"] = rec
        print(f"  {a} − {b}: " + "  ".join(
            f"{k} {rec[k]['diff']:+.3f} [{rec[k]['ci'][0]:+.3f},{rec[k]['ci'][1]:+.3f}] p={rec[k]['p_boot_2sided']:.3f}"
            for k in MUTS5 + ["raw_base", "pu_base"]), flush=True)
    return out


# ------------------------------------------------------------------ comp：构成描述
def part_comp(df, human) -> dict:
    panel_unan = panel_unanimity(df)
    fam_of = df.drop_duplicates("item_id").set_index("item_id")["family"].to_dict()
    mut_fams = {fam_of[i] for i, r in human.items() if r["mutation"] != "base"}
    out = {"base_sibling": {}}
    for name in ("876", "G1–G4"):
        d = sub(df, SUBSETS[name])
        x = d[d["mutation"] == "base"]
        sib = x["family"].isin(mut_fams)
        out["base_sibling"][name] = {
            "n_item": int(x["item_id"].nunique()),
            "n_item_with_mut_sibling_in_merged": int(x.loc[sib, "item_id"].nunique()),
            "agree_with_sibling": float(x.loc[sib, "agree"].mean()) if sib.any() else None,
            "agree_without_sibling": float(x.loc[~sib, "agree"].mean()) if (~sib).any() else None,
            "panel10_unanimous_with_sibling": float(np.mean([panel_unan[i] for i in x.loc[sib, "item_id"].unique()]))
            if sib.any() else None,
            "panel10_unanimous_without_sibling": float(np.mean([panel_unan[i] for i in x.loc[~sib, "item_id"].unique()]))
            if (~sib).any() else None}
    order = ["776", "trial100", "876", "G1", "G2", "G3", "G4", "G1–G4"]
    for name in order:
        d = sub(df, SUBSETS[name])
        blk = {}
        for arm in ["base"] + MUTS5:
            x = d[d["mutation"] == arm]
            ids_ = sorted(x["item_id"].unique())
            h = [human[i] for i in ids_]
            hm = x["human_label"] == "满足"
            na = Counter(r["n_agree"] for r in h)
            cat = Counter(r["category"] for r in h)
            by_tier = {f"{k}/5": {"n_item": na[k],
                                  "agree": float(x.loc[x["n_agree"] == k, "agree"].mean()) if na[k] else None}
                       for k in (5, 4, 3)}
            blk[arm] = {
                "n_item": len(ids_), "n_obs": len(x),
                "share_5of5": na[5] / len(ids_), "share_4of5": na[4] / len(ids_), "share_3of5": na[3] / len(ids_),
                "human_met_rate": sum(r["final_label"] == "满足" for r in h) / len(ids_),
                "judge_agree_pooled": float(x["agree"].mean()),
                "judge_met_rate_pooled": float((x["verdict"] == "MET").mean()),
                "err_judge_unmet_given_human_met": float(1 - x.loc[hm, "agree"].mean()) if hm.any() else None,
                "err_judge_met_given_human_unmet": float(1 - x.loc[~hm, "agree"].mean()) if (~hm).any() else None,
                "n_human_unmet": int(sum(r["final_label"] == "不满足" for r in h)),
                "panel10_unanimous_share": float(np.mean([panel_unan[i] for i in ids_])),
                "weak_share": sum(r["variant"] == "weak" for r in h) / len(ids_),
                "category_share": {k: v / len(ids_) for k, v in sorted(cat.items())},
                "agree_by_consensus_tier": by_tier,
            }
        out[name] = blk
    return out


# ------------------------------------------------------------------ icc：方差分解与 family 结构
def family_structure(human, items, srcs: set) -> dict:
    ids_ = [i for i, r in human.items() if source_of(r["batch"]) in srcs]
    fam = {}
    for i in ids_:
        fam.setdefault(items[i]["family_id"], []).append(i)
    size = Counter(len(v) for v in fam.values())
    mixed = [f for f, v in fam.items()
             if any(human[i]["mutation"] == "base" for i in v) and any(human[i]["mutation"] != "base" for i in v)]
    mut_with_base = sum(1 for f in mixed for i in fam[f] if human[i]["mutation"] != "base")
    n_mut = sum(1 for i in ids_ if human[i]["mutation"] != "base")
    return {"n_item": len(ids_), "n_family": len(fam),
            "items_per_family_mean": len(ids_) / len(fam),
            "family_size_dist": {str(k): v for k, v in sorted(size.items())},
            "n_family_singleton": size[1], "share_items_in_multi_item_family":
                sum(len(v) for v in fam.values() if len(v) > 1) / len(ids_),
            "n_family_with_base_and_mut": len(mixed),
            "n_mut_items": n_mut, "n_mut_items_sharing_family_with_base": mut_with_base}


def part_icc(m46, df, human, items) -> dict:
    out = {"family_structure": {k: family_structure(human, items, SUBSETS[k])
                                for k in ("876", "G1–G4", "876g1g4")}}
    print(json.dumps(out["family_structure"], ensure_ascii=False, indent=1), flush=True)
    X0 = pd.DataFrame({"Intercept": np.ones(len(df))})
    specs = {"task+family": {"task": "0 + C(task)", "family": "0 + C(family)"},
             "task+family+item": {"task": "0 + C(task)", "family": "0 + C(family)", "item": "0 + C(item_id)"}}
    out["null_models"] = {}
    for name, vc in specs.items():
        m, r, secs = m46.glmm_fit(df, X0, vc)
        v = m46.glmm_vc(m, r)
        v["seconds"] = secs
        v["vb_success"] = bool(r.optim_retvals.get("success", False))
        out["null_models"][name] = v
        print(f"  {name}: ICC {json.dumps({k: round(x, 4) for k, x in v['icc'].items()})} "
              f"合计 {v['icc_random_total']:.4f}（{secs}s）", flush=True)
    return out


# ------------------------------------------------------------------ dup4：近重复对去掉一人后重算
#: 59 查出的近重复对（逐对 Pearson > 0.85，见 60_dup_slot_ablation.py）
#: 近重复对（组内匿名代号，53.anon_codes；2026-10-12 由真名改为代号，同一对人）
DUP_PAIRS = {"G2": ("G2-A3", "G2-A4"), "G3": ("G3-A3", "G3-A4")}


def part_dup4(m46, human, items, B, seed) -> dict:
    """G2 / G3 各去掉近重复对中的一人，用剩余 4 人多数票（2:2 平票 → 无严格多数，按 46 口径剔除）重算 AME。

    与 64 的 excl-dup 敏感性口径不同：那里只删"3 票里 2 票实为一人"的 38 条终标，
    其余题的终标仍含双计权；这里整组换成 4 人终标，回答"近重复对是否造成 G2/G3 的零效应"。
    """
    m53 = load_script("p53", "53_parse_batch4k.py")
    out = {}
    for g, pair in DUP_PAIRS.items():
        raw = {r["item_id"]: r for r in libio.read_jsonl(m53.out_path(g))}
        ids_g = [i for i, r in human.items() if source_of(r["batch"]) == g]
        base = {i: human[i] for i in ids_g}
        runs = {"5人（合并口径原终标）": base}
        for drop in pair:
            h4 = {}
            for i in ids_g:
                votes = [a["label"] for a in raw[i]["annotations"] if a["annotator"] != drop]
                assert len(votes) == 4, (g, i, drop)
                lab = lib.V2ZH[lib.majority_vote(votes, tie="sentinel")]
                h4[i] = {**human[i], "final_label": lab, "n_agree": lib.n_agree(votes)}
            runs[f"4人（去掉{drop}）"] = h4
        out[g] = {}
        for name, h in runs.items():
            hb = {i: r for i, r in h.items() if r["final_label"] in m46.V_MAP.values()}
            d = m46.build_long(hb, items, m46.MODELS)
            blk = ame_block(m46, d, B, seed)
            blk["n_tied_dropped"] = len(h) - len(hb)
            blk["n_label_changed_vs_5"] = sum(h[i]["final_label"] != base[i]["final_label"] for i in hb)
            out[g][name] = blk
            _log(f"{g}|{name}", blk)
            print(f"      平票剔除 {blk['n_tied_dropped']}，终标与 5 人不同 {blk['n_label_changed_vs_5']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["ame", "diff", "comp", "icc", "dup4"])
    ap.add_argument("--human", default=str(HUMAN_F))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    m46 = load46()
    human, items, df = load_df(m46, Path(a.human))
    print(f"[数据] {a.human}：{df['item_id'].nunique()} item / {len(df)} obs；来源 "
          f"{dict(Counter(source_of(r['batch']) for r in human.values()))}", flush=True)
    if a.part == "ame":
        res = part_ame(m46, df, a.B, a.seed)
    elif a.part == "diff":
        res = part_diff(m46, df, a.B, a.seed)
    elif a.part == "comp":
        res = part_comp(df, human)
    elif a.part == "dup4":
        res = part_dup4(m46, human, items, a.B, a.seed)
    else:
        res = part_icc(m46, df, human, items)
    meta = {"script": "experiments/analysis/65_ame_by_subbatch.py", "part": a.part,
            "author": "develop agent（数字冻结）", "generated_at": time.strftime("%Y-%m-%d %H:%M"),
            "human_file": a.human, "B": a.B, "seed": a.seed, "cluster": "task",
            "subsets": {k: sorted(v) for k, v in SUBSETS.items()},
            "runtime_sec": round(time.time() - t0, 1)}
    out = Path(a.out) if a.out else OUT_D / f"65_ame_by_subbatch_{a.part}.json"
    libio.atomic_write_json(out, {"meta": meta, "result": res}, indent=1)
    print(f"[产出] {out}（{meta['runtime_sec']}s）")


if __name__ == "__main__":
    main()
