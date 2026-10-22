#!/usr/bin/env python3
"""不跟随能否直接测量：同一回答上配对 base↔突变两版判据，分方向统计人类与 judge 谁改了判。

撰写者：develop agent（不跟随可行性）　时间：2026-09-24 16:15

问题
    引言把 judge 对判据改动的反应拆成抖动 / 不跟随 / 真语义依赖。第 4 章还没有对"不跟随"
    （判据改了、按人类读法结论也该变，judge 却照旧）的直接测量。本脚本核查它在已落盘数据上
    是否可行、样本够不够、初步结果如何。零 API 调用。

配对口径（从 items.jsonl 核实，不凭命名）
    一对 = 同一 `response_id`、同一 `family_id` 下的 gold item 与某 Mk item（M1–M4），
    两侧都有合并口径人工终标（二值）。M1–M4 的 family_id = 原判据 criterion_id；
    **M5 不可配对**：22_mutate.py 把一个 task 的整组 gold 判据改写成 1–2 条整体评语，
    family_id = `<task>_grp`，没有记录每条粗评语对应哪些原判据（同 37 / 52 的处理）。
    每对内 base 与突变的 polarity 已核对一致（M4 负向化也是 positive→positive），
    故"满足/不满足"可直接比较、翻转无需按极性对齐。

量（公式全部在 lib/formulas.py，本脚本不就地重写）
    pair_direction_table   人类翻/不翻 × judge 翻/不翻；不跟随率、跟随率、反向率、多余翻转率、
                           跟随增益；按人类方向（down 满足→不满足 / up 反向）细分。
    delta_flip             多余翻转率 − judge 抖动地板。地板两档，复用 52 的 build_units/per_unit：
                           重测地板 d_self（noisefloor_t0 同判据 5 次重跑）与
                           改写地板 d_cross(gold, M0)（M0 同义改写）；按每格 (模型, 算子) 的
                           人类不翻对数加权，使地板与被比较的格子同构成。
    beta_binomial_fit /    人类侧抖动（偶然改判）：在 base item 的 5 票上拟合 Beta 先验，逐对算
    majority_flip_chance   "语义不变、换 5 人重标，多数票与 base 不同"的概率，求和得期望偶然改判数；
                           强翻转口径要求新一侧也 ≥4 票。另用 G1–G4 质检探针的**跨组重标**直接测。
    deconvolve_nonfollow   扣掉偶然改判后的不跟随率（敏感性，不作主口径）。

人类翻转口径
    any     任意多数票翻转（两侧 n_agree ≥ 3）
    strong  两侧 n_agree ≥ 4
    unan    两侧 5/5 全票

不确定性
    task 级 cluster bootstrap，B=2000，seed 20260909；配对、judge 行与抖动地板的单元
    **同一组重抽 task** 联合重抽（簇的键全集 = 配对 task ∪ 地板 task）。95% 百分位 CI。

标注组隐患
    记录每对两侧的 batch（0 = trial100，1–6 = 776 各子批，101–104 = G1–G4）。实测**没有一对
    两侧同批**（派发时同 family 的不同变体被分到不同组），故无法做同批/跨批对照；改为
    876-G（跨轮次）与 G-G（正式批不同组）分层，G-G 对再用标注员姓名数两侧重合人数；
    并把配对上的人类翻转率与"未改动 gold 探针的跨组重标翻转率""5 票模型的偶然改判率"同口径并排。

输出
    results/analysis/66_nonfollow_pairs.json

用法（工作区根目录）
    .venv/bin/python -I experiments/analysis/66_nonfollow_pairs.py [--B 2000]
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas, grid as libgrid, ids as libids, io as libio, labels as lib, stats as libstats  # noqa: E402

HUMAN_F = REPO / "results/human/rubric_sensitivity_876g1g4_final.jsonl"
HUMAN_DUP_F = REPO / "results/human/rubric_sensitivity_876g1g4_excl-dup_final.jsonl"
HUMAN_876_F = REPO / "results/human/rubric_sensitivity_876_final.jsonl"
ITEMS_F = REPO / "data/items.jsonl"
RESP_F = REPO / "data/responses.jsonl"
JUDGE_D = REPO / "results/judge"
OUT = REPO / "results/analysis/66_nonfollow_pairs.json"

MUTS4 = ["M1", "M2", "M3", "M4"]
EXCL = "Kimi_K3"                      # 已移出主网格：只做逐模型补充，不进面板汇总
TIERS = {"any": 3, "strong": 4, "unan": 5}
REPORT_HALF_WIDTH = 0.10              # 不跟随率 CI 半宽 ≤ 10pp 视为可单独报告
MIN_HFLIP_PAIRS = 20                  # 且人类翻转对 ≥ 20：更少时 task 级百分位 CI 会退化（1 对 → 半宽 0）
MET = lib.ZH_MET                     # 人工终标的"满足"；judge 判定用 lib.MET


def load_script(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "experiments/analysis" / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def source_of(batch: int) -> str:
    if batch == 0:
        return "trial100"
    if 1 <= batch <= 6:
        return "776"
    return f"G{batch - 100}"


def k_met(rec: dict) -> int:
    return sum(a["判定"] == MET for a in rec["annotations"])


# ------------------------------------------------------------------ 1. 配对
def build_pairs(human: dict, items: dict) -> tuple[list, dict]:
    base_at = {}
    for i, r in human.items():
        if r["mutation"] == "base":
            d = items[i]
            assert d["variant_type"] == "gold", i
            key = (d["family_id"], d["response_id"])
            assert key not in base_at, f"同 family×response 有两个 gold：{key}"
            base_at[key] = i
    pairs, audit = [], Counter()
    for i, r in sorted(human.items()):
        mu = r["mutation"]
        if mu == "base":
            continue
        if mu == "M5":
            audit["M5_不可配对"] += 1
            continue
        d = items[i]
        b = base_at.get((d["family_id"], d["response_id"]))
        if b is None:
            other = any(k[0] == d["family_id"] for k in base_at)
            audit[f"{mu}_无base" + ("(同family另一回答有)" if other else "")] += 1
            continue
        hb, hm = human[b], r
        assert hb["variant"] == hm["variant"] and items[b]["task_id"] == d["task_id"]
        audit["命名推断一致" if b == f"{d['family_id']}__{r['variant']}" else "命名推断不一致"] += 1
        pairs.append(dict(
            base=b, mut=i, mutation=mu, task=d["task_id"], family=d["family_id"],
            response=d["response_id"], variant=r["variant"], category=r["category"],
            hb=hb["final_label"] == MET, hm=hm["final_label"] == MET,
            nb=hb["n_agree"], nm=hm["n_agree"], kb=k_met(hb), km=k_met(hm),
            batch_b=hb["batch"], batch_m=hm["batch"],
            src_b=source_of(hb["batch"]), src_m=source_of(hm["batch"])))
    return pairs, dict(audit)


def g_annotators() -> dict:
    """G1–G4 真题 item → 5 名标注员姓名（876 定版不带身份）。"""
    m53 = load_script("p53", "53_parse_batch4k.py")
    out = {}
    for g in m53.GROUPS:
        for r in libio.read_jsonl(m53.out_path(g)):
            out[r["item_id"]] = frozenset(a.get("annotator") for a in r["annotations"] if a.get("annotator"))
    return out


# ------------------------------------------------------------------ 2. judge
def load_judges(pairs: list, models: list) -> dict:
    keep = {p["base"] for p in pairs} | {p["mut"] for p in pairs}
    return {m: libio.load_judge_verdicts(JUDGE_D / libids.model_slug(m) / "results.jsonl", keep=keep,
                                         on_error="skip", drop_ca=True) for m in models}


# ------------------------------------------------------------------ 3. judge 抖动地板
def floor_records(m52, models: list) -> list:
    """judge 抖动地板。models 须与主表同一面板 —— 原先取 52 的硬编码 10 模型清单（含两个
    v1.2 退出的循环 judge），地板与被比较的格子不同面板。"""
    units, natural = m52.build_units()
    D_gold, D_m0 = {}, {}
    for m in models:
        pg = m52.RES / m52.GOLD_ARM / libids.model_slug(m) / "results.jsonl"
        p0 = m52.RES / m52.M0_ARM / libids.model_slug(m) / "results.jsonl"
        D_gold[m] = libio.draws_by_item(pg) if pg.is_file() else {}
        D_m0[m] = libio.draws_by_item(p0) if p0.is_file() else {}
    pu = m52.per_unit(units, natural, D_gold, D_m0, models=models)
    return [dict(model=libids.model_slug(m), mutation=mk, task=libids.task_id_of(r["family"]),
                 family=r["family"], d_self=r["d_self"], d_cross_m0=r["d_cross_m0"])
            for m in models for mk in m52.MUT for r in pu[m][mk]]


# ------------------------------------------------------------------ 4. 人类侧抖动
def human_chance(pairs: list, human: dict) -> dict:
    kb = [k_met(r) for r in human.values() if r["mutation"] == "base"]
    a, b = formulas.beta_binomial_fit(kb, [5] * len(kb))
    for p in pairs:
        p["chance_any"] = formulas.majority_flip_chance(p["kb"], 5, a, b)
        p["chance_strong"] = formulas.majority_flip_chance(p["kb"], 5, a, b, min_agree=4) if p["nb"] >= 4 else 0.0
        p["chance_unan"] = formulas.majority_flip_chance(p["kb"], 5, a, b, min_agree=5) if p["nb"] >= 5 else 0.0
    return {"alpha": a, "beta": b, "n_base_items": len(kb), "prior_mean_p_met": a / (a + b)}


def probe_retest(a: float, b: float) -> dict:
    """G1–G4 质检探针（取自试点 gold）在多个标注组 / 876 定版上各有一套 5 票 → 跨组重标。"""
    m53 = load_script("p53b", "53_parse_batch4k.py")
    man = json.loads(m53.MANIFEST.read_text(encoding="utf-8"))["batch4k_20260907"]["groups"]
    h876 = {r["item_id"]: r for r in libio.read_jsonl(HUMAN_876_F)}
    src = defaultdict(dict)
    names = {}
    for g in m53.GROUPS:
        qc = set(man[int(g[1:]) - 1]["qc_items"])
        for r in m53.read_group(m53.PKG / m53.XLSX[g]):
            if r["item_id"] in qc:
                src[r["item_id"]][g] = [a_["label"] for a_ in r["annotations"]]
                names[(r["item_id"], g)] = {a_.get("annotator") for a_ in r["annotations"]}
    for i in src:
        if i in h876:
            src[i]["876"] = [lib.ZH2V[x["判定"]] for x in h876[i]["annotations"]]
    comps = []
    for i, s in src.items():
        for (ga, va), (gb, vb) in itertools.combinations(sorted(s.items()), 2):
            ma, mb = lib.majority_vote(va, tie="sentinel"), lib.majority_vote(vb, tie="sentinel")
            if ma not in lib.LAB2_EN or mb not in lib.LAB2_EN:
                continue
            na, nb_ = lib.n_agree(va), lib.n_agree(vb)
            pred, ordered = None, []
            if len(va) == 5 and len(vb) == 5:
                ka, kb_ = va.count(lib.MET), vb.count(lib.MET)
                pred = 0.5 * (formulas.majority_flip_chance(ka, 5, a, b)
                              + formulas.majority_flip_chance(kb_, 5, a, b))
                # 有序口径（同配对的 strong_ordered）：以一侧为条件（≥4 票），看另一侧是否强翻转
                for kx, nx, ny in ((ka, na, nb_), (kb_, nb_, na)):
                    if nx >= 4:
                        ordered.append((ma != mb and ny >= 4,
                                        formulas.majority_flip_chance(kx, 5, a, b, min_agree=4)))
            ov = (len(names[(i, ga)] & names[(i, gb)]) if (i, ga) in names and (i, gb) in names else None)
            comps.append(dict(item=i, task=libids.task_id_of(i), a=ga, b=gb, flip=ma != mb,
                              strong=na >= 4 and nb_ >= 4, pred=pred, ordered=ordered, annot_overlap=ov,
                              maj_a=ma, maj_b=mb, n_a=na, n_b=nb_))
    n_multi = sum(1 for s in src.values() if len(s) >= 2)
    return {"n_probe_items": len(src), "n_items_with_2plus_sources": n_multi, "comparisons": comps}


# ------------------------------------------------------------------ 5. 统计（逐次重抽共用）
class Stats:
    def __init__(self, pairs, verd, floors, models10, models_all, resp_len):
        P = pairs
        self.models10, self.models_all = models10, models_all
        self.mcode = {m: k for k, m in enumerate(models_all)}
        n = len(P)
        g = lambda k, dt=None: np.array([p[k] for p in P], dtype=dt)  # noqa: E731
        self.P = {k: g(k) for k in ("hb", "hm", "nb", "nm", "chance_any", "chance_strong", "chance_unan")}
        self.P["mut"] = g("mutation")
        self.P["same_batch"] = g("batch_b") == g("batch_m")
        self.P["xtype"] = np.array(["G-G" if p["batch_b"] >= 101 and p["batch_m"] >= 101 else "876-G" for p in P])
        self.P["variant"] = g("variant")
        L = defaultdict(list)
        for m in models_all:
            v = verd[m]
            for j, p in enumerate(P):
                if p["base"] in v and p["mut"] in v:
                    L["pair"].append(j)
                    L["model"].append(self.mcode[m])
                    L["jb"].append(v[p["base"]] == lib.MET)
                    L["jm"].append(v[p["mut"]] == lib.MET)
        self.L = {k: np.array(x) for k, x in L.items()}
        both10 = np.zeros(n, int)
        for m in models10:
            both10[self.L["pair"][self.L["model"] == self.mcode[m]]] += 1
        self.P["panel"] = both10 == len(models10)
        # 10 模型多数票（只在 panel 对上定义；5:5 平票记 -1）
        vb, vm = np.zeros(n), np.zeros(n)
        in10 = np.isin(self.L["model"], [self.mcode[m] for m in models10])
        np.add.at(vb, self.L["pair"][in10], self.L["jb"][in10])
        np.add.at(vm, self.L["pair"][in10], self.L["jm"][in10])
        k = len(models10)
        self.P["pm_b"] = np.where(vb * 2 > k, 1, np.where(vb * 2 < k, 0, -1))
        self.P["pm_m"] = np.where(vm * 2 > k, 1, np.where(vm * 2 < k, 0, -1))
        # 回答长度三分位（按 panel 对）
        ln = np.array([resp_len[p["response"]] for p in P], float)
        q = np.quantile(ln[self.P["panel"]], [1 / 3, 2 / 3])
        self.len_cut = [float(x) for x in q]
        self.P["len_t"] = np.digitize(ln, q)                 # 0 短 / 1 中 / 2 长
        self.P["len"] = ln
        self.F = {"model": np.array([self.mcode.get(f["model"], -1) for f in floors]),
                  "mut": np.array([f["mutation"] for f in floors]),
                  "d_self": np.array([f["d_self"] for f in floors], float),
                  "d_cross_m0": np.array([f["d_cross_m0"] for f in floors], float)}
        self.tasks = {"P": np.array([p["task"] for p in P]), "F": np.array([f["task"] for f in floors])}
        self.tasks["L"] = self.tasks["P"][self.L["pair"]]

    # -------------------------------------------------------------- 工具
    def _tier(self, nb, nm, t):
        return (nb >= TIERS[t]) & (nm >= TIERS[t])

    def _floor_tab(self, Fi):
        """{(model, mk): (mean d_self, mean d_cross_m0)}；空格为 NaN。"""
        mo, mu = self.F["model"][Fi], self.F["mut"][Fi]
        ds, dc = self.F["d_self"][Fi], self.F["d_cross_m0"][Fi]
        out = {}
        for m in self.models10:
            c = self.mcode[m]
            for mk in MUTS4:
                s = (mo == c) & (mu == mk)
                out[(c, mk)] = (ds[s].mean(), dc[s].mean()) if s.any() else (np.nan, np.nan)
        return out

    def _matched_floor(self, ftab, model_codes, muts, stay_mask):
        """按格内人类不翻对数加权的地板（地板与被比较的格子同构成）。"""
        w = Counter(zip(model_codes[stay_mask].tolist(), muts[stay_mask].tolist()))
        tot = sum(w.values())
        if not tot:
            return np.nan, np.nan
        fs = sum(n * ftab.get(k, (np.nan, np.nan))[0] for k, n in w.items()) / tot
        fm = sum(n * ftab.get(k, (np.nan, np.nan))[1] for k, n in w.items()) / tot
        return fs, fm

    @staticmethod
    def _put(out, prefix, t, keys=("n_hflip", "n_hstay", "n_hflip_down", "n_hflip_up", "human_flip_rate",
                                  "nonfollow", "follow", "reverse", "nonfollow_base_anchor",
                                  "nonfollow_mut_anchor", "nonfollow_down", "follow_down",
                                  "nonfollow_up", "follow_up", "extra", "extra_to_unmet",
                                  "extra_to_met", "follow_lift")):
        for k in keys:
            out[f"{prefix}|{k}"] = float(t[k])

    # -------------------------------------------------------------- 主计算
    def compute(self, Pi=None, Li=None, Fi=None) -> dict:
        Pi = np.arange(len(self.P["hb"])) if Pi is None else Pi
        Li = np.arange(len(self.L["pair"])) if Li is None else Li
        Fi = np.arange(len(self.F["model"])) if Fi is None else Fi
        out = {}
        ftab = self._floor_tab(Fi)
        lp = self.L["pair"][Li]
        l = {"model": self.L["model"][Li], "jb": self.L["jb"][Li], "jm": self.L["jm"][Li]}
        for k in ("hb", "hm", "nb", "nm", "mut", "panel", "xtype", "variant", "len_t"):
            l[k] = self.P[k][lp]
        in10 = np.isin(l["model"], [self.mcode[m] for m in self.models10])

        def table(mask):
            return formulas.pair_direction_table(l["hb"][mask], l["hm"][mask], l["jb"][mask], l["jm"][mask])

        # A. 逐模型
        for m in self.models_all:
            c = self.mcode[m]
            for t in ("any", "strong"):
                mask = (l["model"] == c) & self._tier(l["nb"], l["nm"], t)
                tab = table(mask)
                self._put(out, f"model|{m}|{t}", tab)
                if m in self.models10:
                    fs, fm = self._matched_floor(ftab, l["model"][mask], l["mut"][mask],
                                                 l["hb"][mask] == l["hm"][mask])
                    out[f"model|{m}|{t}|floor_retest"] = fs
                    out[f"model|{m}|{t}|floor_m0"] = fm
                    out[f"model|{m}|{t}|net_extra_retest"] = formulas.delta_flip(tab["extra"], fs)
                    out[f"model|{m}|{t}|net_extra_m0"] = formulas.delta_flip(tab["extra"], fm)
        # B. 面板汇总（10 模型 × 10 模型都有判定的对）+ C. 面板多数票
        p = {k: self.P[k][Pi] for k in self.P}
        for t in TIERS:
            for mk in ["all"] + MUTS4:
                mm = np.ones(len(l["mut"]), bool) if mk == "all" else (l["mut"] == mk)
                mask = in10 & l["panel"] & self._tier(l["nb"], l["nm"], t) & mm
                tab = table(mask)
                pre = f"pooled|{t}|{mk}"
                self._put(out, pre, tab)
                fs, fm = self._matched_floor(ftab, l["model"][mask], l["mut"][mask],
                                             l["hb"][mask] == l["hm"][mask])
                out[f"{pre}|floor_retest"], out[f"{pre}|floor_m0"] = fs, fm
                out[f"{pre}|net_extra_retest"] = formulas.delta_flip(tab["extra"], fs)
                out[f"{pre}|net_extra_m0"] = formulas.delta_flip(tab["extra"], fm)
                # 人类偶然改判（pair 级，按 base 侧条件）→ 去卷积
                pm = p["panel"] & (np.ones(len(p["mut"]), bool) if mk == "all" else (p["mut"] == mk))
                basecond = pm & (p["nb"] >= TIERS[t])
                exp_sp = float(p[f"chance_{t}"][basecond].sum())
                n_hf = int((pm & self._tier(p["nb"], p["nm"], t) & (p["hb"] != p["hm"])).sum())
                s = exp_sp / n_hf if n_hf else np.nan
                out[f"{pre}|human_expected_spurious_flips"] = exp_sp
                out[f"{pre}|human_spurious_share"] = s
                out[f"{pre}|nonfollow_deconv"] = (formulas.deconvolve_nonfollow(tab["nonfollow"], s, tab["extra"])
                                                  if n_hf else np.nan)
                # 面板多数票
                pmask = pm & self._tier(p["nb"], p["nm"], t) & (p["pm_b"] >= 0) & (p["pm_m"] >= 0)
                tabm = formulas.pair_direction_table(p["hb"][pmask], p["hm"][pmask],
                                                     p["pm_b"][pmask] == 1, p["pm_m"][pmask] == 1)
                self._put(out, f"panelmaj|{t}|{mk}", tabm)
        # D. 分层（面板汇总；any / strong）。全部配对都是跨批，故按跨批类型分：
        #    876-G = 试点批与正式批之间（跨轮次），G-G = 正式批两个不同组之间（标注员零重合）
        strata = {"xtype": ("xtype", ["G-G", "876-G"]),
                  "variant": ("variant", ["strong", "weak"]), "len_tercile": ("len_t", [0, 1, 2])}
        for t in ("any", "strong"):
            base = in10 & l["panel"] & self._tier(l["nb"], l["nm"], t)
            for name, (col, levels) in strata.items():
                for lv in levels:
                    tab = table(base & (l[col] == lv))
                    self._put(out, f"strata|{t}|{name}={lv}", tab)
            for col, a_, b_ in (("xtype", "G-G", "876-G"), ("variant", "strong", "weak")):
                for k in ("nonfollow", "human_flip_rate", "extra", "nonfollow_down"):
                    out[f"strata|{t}|diff:{col}={a_}-{b_}|{k}"] = (
                        out[f"strata|{t}|{col}={a_}|{k}"] - out[f"strata|{t}|{col}={b_}|{k}"])
        # E. 人类翻转率与 5 票模型的偶然改判率（pair 级、panel 对）。
        #    strong 用"有序"口径：分母 = base 侧 ≥4 票的对，分子 = 翻转且突变侧也 ≥4 票，
        #    与 majority_flip_chance(min_agree=4) 的定义逐项对应。
        pp = p["panel"]
        flip = p["hb"] != p["hm"]
        n_all = int(pp.sum())
        out["humanjit|pairs|any|obs"] = float(flip[pp].mean()) if n_all else np.nan
        out["humanjit|pairs|any|model"] = float(p["chance_any"][pp].mean()) if n_all else np.nan
        b4 = pp & (p["nb"] >= 4)
        out["humanjit|pairs|strong_ordered|obs"] = float((flip & (p["nm"] >= 4))[b4].mean()) if b4.any() else np.nan
        out["humanjit|pairs|strong_ordered|model"] = float(p["chance_strong"][b4].mean()) if b4.any() else np.nan
        for kk in ("any", "strong_ordered"):
            out[f"humanjit|pairs|{kk}|obs_minus_model"] = (out[f"humanjit|pairs|{kk}|obs"]
                                                          - out[f"humanjit|pairs|{kk}|model"])
        return out


# ------------------------------------------------------------------ 6. 描述表
def sample_tables(pairs: list, st: Stats, g_names: dict) -> dict:
    P = pairs

    def summ(sel):
        s = [p for p, k in zip(P, sel) if k]
        hf = lambda t: sum(1 for p in s if p["hb"] != p["hm"] and p["nb"] >= TIERS[t] and p["nm"] >= TIERS[t])  # noqa: E731
        return {"n_pairs": len(s), "n_tasks": len({p["task"] for p in s}),
                "n_responses": len({p["response"] for p in s}),
                "n_base_items": len({p["base"] for p in s}),
                "n_pairs_strong_tier": sum(1 for p in s if p["nb"] >= 4 and p["nm"] >= 4),
                "n_hflip_any": hf("any"), "n_hflip_strong": hf("strong"), "n_hflip_unan": hf("unan"),
                "n_hflip_down_any": sum(1 for p in s if p["hb"] and not p["hm"]),
                "n_hflip_up_any": sum(1 for p in s if not p["hb"] and p["hm"])}

    panel = st.P["panel"]
    out = {"all_pairs": summ([True] * len(P)), "panel10_pairs": summ(panel)}
    for key, f in (("mutation", lambda p: p["mutation"]), ("variant", lambda p: p["variant"]),
                   ("category", lambda p: p["category"]),
                   ("same_batch", lambda p: str(p["batch_b"] == p["batch_m"])),
                   ("xtype", lambda p: "G-G" if p["batch_b"] >= 101 and p["batch_m"] >= 101 else "876-G"),
                   ("source_pair", lambda p: f"{p['src_b']}|{p['src_m']}")):
        levels = sorted({f(p) for p in P})
        out[f"by_{key}"] = {lv: summ([f(p) == lv and pn for p, pn in zip(P, panel)]) for lv in levels}
    ov = Counter()
    for p in P:
        if p["batch_b"] >= 101 and p["batch_m"] >= 101:
            nb_, nm_ = g_names.get(p["base"]), g_names.get(p["mut"])
            ov[len(nb_ & nm_) if nb_ and nm_ else "未知"] += 1
    out["GG_pair_annotator_overlap"] = {str(k): v for k, v in sorted(ov.items(), key=lambda x: str(x[0]))}
    # M1 = 原判据 ∧ 新增条件：按人类读法只可能 满足→不满足；反向翻转是人类噪声的直接指示
    m1 = [p for p, pn in zip(P, panel) if pn and p["mutation"] == "M1"]
    out["M1_direction_check"] = {
        "n_pairs": len(m1), "n_base_unmet": sum(1 for p in m1 if not p["hb"]),
        "n_up_flip": sum(1 for p in m1 if not p["hb"] and p["hm"]),
        "n_up_flip_strong": sum(1 for p in m1 if not p["hb"] and p["hm"] and p["nb"] >= 4 and p["nm"] >= 4),
        "expected_up_flip_chance": float(sum(p["chance_any"] for p in m1 if not p["hb"])),
        "n_down_flip": sum(1 for p in m1 if p["hb"] and not p["hm"])}
    return out


def group_leniency(human: dict) -> dict:
    """各标注来源的宽严：终标不满足率与全票率（base 与突变分开，只数数）。组间宽严差会制造有方向的偶然改判。"""
    out = {}
    for s in ("trial100", "776", "G1", "G2", "G3", "G4"):
        blk = {}
        for arm in ("base", "mut"):
            rs = [r for r in human.values() if source_of(r["batch"]) == s
                  and ((r["mutation"] == "base") == (arm == "base"))]
            if rs:
                blk[arm] = {"n": len(rs), "unmet_rate": sum(r["final_label"] != MET for r in rs) / len(rs),
                            "unanimous_rate": sum(r["n_agree"] == 5 for r in rs) / len(rs)}
        out[s] = blk
    return out


def probe_summary(pr: dict, B: int, seed: int) -> dict:
    comps = pr["comparisons"]
    out = {k: v for k, v in pr.items() if k != "comparisons"}
    flips = np.array([c["flip"] for c in comps], float)
    lo, hi = libstats.bootstrap_mean_ci(flips, [c["task"] for c in comps], b=B,
                                        rng=np.random.default_rng(seed), cluster_order="sorted",
                                        nan_policy="omit")
    preds = [c["pred"] for c in comps if c["pred"] is not None]
    out["any"] = {"n_comparisons": len(comps), "n_items": len({c["item"] for c in comps}),
                  "n_tasks": len({c["task"] for c in comps}), "n_flip": int(flips.sum()),
                  "obs": float(flips.mean()), "ci": [lo, hi],
                  "model": float(np.mean(preds)) if preds else None,
                  "by_source_pair": dict(Counter(f"{c['a']}|{c['b']}" for c in comps))}
    od = [(o, pd_, c["task"]) for c in comps for o, pd_ in c["ordered"]]
    ob = np.array([x[0] for x in od], float)
    lo, hi = libstats.bootstrap_mean_ci(ob, [x[2] for x in od], b=B, rng=np.random.default_rng(seed),
                                        cluster_order="sorted", nan_policy="omit")
    out["strong_ordered"] = {"n_ordered": len(od), "n_flip": int(ob.sum()), "obs": float(ob.mean()),
                             "ci": [lo, hi], "model": float(np.mean([x[1] for x in od]))}
    out["n_both_ge4"] = sum(c["strong"] for c in comps)
    out["n_flip_both_ge4"] = sum(c["strong"] and c["flip"] for c in comps)
    out["annotator_overlap_between_groups"] = dict(Counter(str(c["annot_overlap"]) for c in comps))
    out["flip_examples"] = [{k: c[k] for k in ("item", "a", "b", "maj_a", "maj_b", "n_a", "n_b")}
                            for c in comps if c["flip"]]
    return out


# ------------------------------------------------------------------ 7. bootstrap
def bootstrap(st: Stats, B: int, seed: int) -> dict:
    keys = sorted(set(st.tasks["P"]) | set(st.tasks["F"]))
    cl = {}
    for nm in ("P", "L", "F"):
        tk = st.tasks[nm]
        present = sorted(set(tk))
        cl[nm] = dict(zip(present, libstats.build_clusters(tk, order="sorted")))
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    empty = np.array([], int)
    t0 = time.time()
    for b in range(B):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = {}
        for nm in ("P", "L", "F"):
            parts = [cl[nm][keys[j]] for j in pick if keys[j] in cl[nm]]
            idx[nm] = np.concatenate(parts) if parts else empty
        r = st.compute(idx["P"], idx["L"], idx["F"])
        for k, v in r.items():
            draws[k].append(v)
        if (b + 1) % 250 == 0:
            print(f"  bootstrap {b + 1}/{B}（{time.time() - t0:.0f}s）", flush=True)
    return {"n_task_keys": len(keys), "draws": {k: np.array(v, float) for k, v in draws.items()}}


def summarize(point: dict, boot: dict) -> dict:
    out = {}
    for k, v in point.items():
        d = boot["draws"][k]
        d = d[np.isfinite(d)]
        rec = {"est": None if not np.isfinite(v) else float(v)}
        if not k.split("|")[-1].startswith("n_") and len(d) >= 0.5 * len(boot["draws"][k]):
            lo, hi = np.percentile(d, libstats.QUANTILES)
            rec.update(ci=[float(lo), float(hi)], half_width=float((hi - lo) / 2), n_valid=int(len(d)))
        out[k] = rec
    return out


# ------------------------------------------------------------------ 8. 汇总判断
def adequacy(res: dict) -> dict:
    out = {"threshold_half_width": REPORT_HALF_WIDTH, "min_hflip_pairs": MIN_HFLIP_PAIRS, "cells": {}}
    for t in TIERS:
        for mk in ["all"] + MUTS4:
            for scope in ("pooled", "panelmaj"):
                k = f"{scope}|{t}|{mk}"
                nf, n = res.get(f"{k}|nonfollow", {}), res.get(f"{k}|n_hflip", {}).get("est")
                hw = nf.get("half_width")
                n_pairs_flip = (n / 10.0 if scope == "pooled" else n) if n is not None else 0
                cell = {"n_hflip": n, "n_hflip_pairs": n_pairs_flip, "nonfollow": nf.get("est"),
                        "ci": nf.get("ci"), "half_width": hw,
                        "reportable": bool(hw is not None and hw <= REPORT_HALF_WIDTH
                                           and n_pairs_flip >= MIN_HFLIP_PAIRS)}
                # 功效外推：半宽 ∝ 1/√(人类翻转对数)，求达到阈值所需的翻转对数与总配对数
                if scope == "pooled" and hw and n_pairs_flip >= 5:   # pooled 行 = 对 × 10 模型
                    need = max(n_pairs_flip * (hw / REPORT_HALF_WIDTH) ** 2, MIN_HFLIP_PAIRS)
                    rate = res.get(f"{k}|human_flip_rate", {}).get("est")
                    cell.update(need_hflip_pairs=float(need),
                                need_total_pairs_in_tier=float(need / rate) if rate else None)
                out["cells"][k] = cell
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--panel", default="v1.2", choices=libgrid.PANEL_VERSIONS,
                    help="judge 面板（lib/grid.py 从 grid_config.yaml 解析）")
    a = ap.parse_args()
    t0 = time.time()
    m46 = load_script("m46", "46_mixed_effects.py")
    m52 = load_script("m52", "52_m0_net_sensitivity.py")
    models_all = libgrid.panel(a.panel)
    models10 = [m for m in models_all if m != EXCL]
    items = libio.load_items(ITEMS_F, add_strength=False)

    def load_human(path):
        m46.HUMAN_F = path
        return m46.load_human()

    human = load_human(HUMAN_F)
    pairs, audit = build_pairs(human, items)
    print(f"[配对] {len(pairs)} 对；{audit}", flush=True)
    chance = human_chance(pairs, human)
    print(f"[人类抖动] Beta 先验 α={chance['alpha']:.3f} β={chance['beta']:.3f}", flush=True)
    verd = load_judges(pairs, models_all)
    floors = floor_records(m52, models_all)
    print(f"[地板] {len(floors)} 条 (模型×单元×算子) 记录；task {len({f['task'] for f in floors})}", flush=True)
    need = {p["response"] for p in pairs}
    resp_len = {r["response_id"]: len(r["text"]) for r in libio.iter_jsonl(RESP_F) if r["response_id"] in need}
    g_names = g_annotators()

    st = Stats(pairs, verd, floors, models10, models_all, resp_len)
    point = st.compute()
    tables = sample_tables(pairs, st, g_names)
    print(f"[样本] {json.dumps(tables['panel10_pairs'], ensure_ascii=False)}", flush=True)
    boot = bootstrap(st, a.B, a.seed)
    res = summarize(point, boot)

    pr = probe_retest(chance["alpha"], chance["beta"])
    probes = probe_summary(pr, a.B, a.seed)

    # 地板覆盖：地板单元所在 task 与配对 task 的重叠
    ft, pt = {f["task"] for f in floors}, {p["task"] for p in pairs}
    ff, pf = {f["family"] for f in floors}, {p["family"] for p in pairs}

    # 消融：去近重复双计权项口径（只报点估计）
    human_d = load_human(HUMAN_DUP_F)
    pairs_d, audit_d = build_pairs(human_d, items)
    human_chance(pairs_d, human_d)
    st_d = Stats(pairs_d, load_judges(pairs_d, models_all), floors, models10, models_all, resp_len)
    pt_d = st_d.compute()
    keep_k = [k for k in pt_d if k.startswith(("pooled|any|", "pooled|strong|", "panelmaj|any|all", "panelmaj|strong|all"))]

    out = {
        "meta": {"script": "experiments/analysis/66_nonfollow_pairs.py",
                 "author": "develop agent（不跟随可行性）", "generated_at": time.strftime("%Y-%m-%d %H:%M"),
                 "human_file": str(HUMAN_F.relative_to(ROOT)), "B": a.B, "seed": a.seed, "cluster": "task",
                 "n_task_keys_bootstrap": boot["n_task_keys"], "models_panel": models10,
                 "model_supplementary": EXCL, "tiers_min_n_agree": TIERS,
                 "judge_recipe": "percriterion_cot_zh_v1 / temp=0 / sample_idx=0（主网格）",
                 "floors": "52.per_unit：d_self（noisefloor_t0 重跑 5 次）/ d_cross(gold,M0)（m0_t0）",
                 "runtime_sec": None},
        "pairing": {"audit": audit, "n_pairs": len(pairs),
                    "note": "M5 为整组粗粒化（family=<task>_grp），无单条 base 可配，不可识别不跟随"},
        "sample": tables,
        "human_jitter": {"beta_binomial": chance, "probe_retest": probes,
                         "group_leniency": group_leniency(human)},
        "floor_coverage": {"n_floor_records": len(floors), "n_floor_tasks": len(ft),
                           "n_pair_tasks": len(pt), "n_task_overlap": len(ft & pt),
                           "n_floor_families": len(ff), "n_pair_families": len(pf),
                           "n_family_overlap": len(ff & pf)},
        "length_tercile_cut_chars": st.len_cut,
        "results": res,
        "adequacy": adequacy(res),
        "ablation_excl_dup": {"n_pairs": len(pairs_d), "audit": audit_d,
                              "point": {k: pt_d[k] for k in keep_k}},
    }
    out["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    out_p = OUT.with_name(f"66_nonfollow_pairs_{a.panel.replace('.', '')}.json")
    out["meta"]["panel"] = a.panel
    libio.atomic_write_json(out_p, out, indent=1)
    r = res
    for t in TIERS:
        k = f"pooled|{t}|all"
        print(f"  [{t}] 人类翻 {r[k + '|n_hflip']['est']:.0f}  不跟随 {r[k + '|nonfollow']['est']:.3f} "
              f"{r[k + '|nonfollow'].get('ci')}  多余翻转 {r[k + '|extra']['est']:.3f}  "
              f"净(重测) {r[k + '|net_extra_retest']['est']:+.3f} {r[k + '|net_extra_retest'].get('ci')}", flush=True)
    print(f"[产出] {out_p}（{out['meta']['runtime_sec']}s）")


if __name__ == "__main__":
    main()
