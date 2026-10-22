#!/usr/bin/env python3
"""论文（Rubric-as-a-Variable）原附录 E「结果数值表」导出：从 results/analysis/*.json 现读，生成 paper_tables/<表号>.md / .csv。

撰写者：develop agent（论文 v0.10 压缩·paper_tables 子任务）　时间：2026-10-20 19:10

背景
----
v0.10 起附录 E 整体移出论文正文，改放 companion repo（工单 openspec/changes/paper-rewrite，v0.10 正文压缩）。
- E1b–E1f：取数与格式沿用 v0.9 附录表生成逻辑（原 Project/develop/v09/tables_e1.py），此处抽成函数、改出纯文本；
- E1、E2、E3、E3b、E4、E5：v0.9 及以前为手写进 html，此处按论文"数字出处"注释找到 json 字段后程序化生成。
不做新分析、不重算统计量：每格 = json 中已落盘的点估计 / 区间，按论文的小数位与单位格式化（不手抄数字）。

用法
----
    .venv/bin/python experiments/figures/export_paper_tables.py              # 全部 13 张表（v1.0 新增 E1g，v1.1 新增 E6）
    .venv/bin/python experiments/figures/export_paper_tables.py --only E1 E4 # 指定表
    .venv/bin/python experiments/figures/export_paper_tables.py --out /tmp/x # 另指输出目录

格式约定（与 paper_tables/README.md 一致）
------------------------------------------
- 负号一律 ASCII "-"；正数带 "+" 的列为"差 / 增量"类量（与论文一致）；
- 区间格为 "点 [下, 上]"（95% 任务簇 bootstrap 百分位区间）；只有区间的格为 "[下, 上]"；
- 单位见各表标题（×10^-2、百分点、% 等），格内数字已乘好单位；"—" 表示该格无定义；"不可行" 表示识别集为空；
- CSV 与 MD 的格逐字相同（CSV 为 UTF-8、逗号分隔、首行表头）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]          # 
ANALYSIS = ROOT / "results" / "analysis"
OUT = ROOT / "paper_tables"

V = ["gold", "M1", "M2", "M3", "M4", "M5"]
NAME = {"gold": "金标准", "M0": "M0 同义改写", "M1": "M1 复合化", "M2": "M2 主观化", "M3": "M3 去自包含",
        "M4": "M4 负向化", "M5": "M5 粗粒化", "all": "全部版本合并", "noM1": "去掉复合化的合并"}
ETA = "σ̂²_η"


class Table(NamedTuple):
    """一张导出表：表号、标题（md 首行）、表头、行、表注、来源说明（json:字段）。"""
    name: str
    title: str
    header: List[str]
    rows: List[List[str]]
    caption: str
    source: str


# ---------------------------------------------------------------- 读 json
_CACHE: Dict[str, dict] = {}


def load(name: str, base: Optional[Path] = None) -> dict:
    """读 results/analysis/<name>（带缓存）；name 可含子目录，如 136_n8/126_...json。"""
    p = (base or ANALYSIS) / name
    key = str(p)
    if key not in _CACHE:
        with open(p, encoding="utf-8") as fh:
            _CACHE[key] = json.load(fh)
    return _CACHE[key]


def clear_cache() -> None:
    _CACHE.clear()


# ---------------------------------------------------------------- 格式化
def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def fmt(x, d: int = 2, sign: bool = False, k: float = 100) -> str:
    """x·k 保留 d 位；sign=True 时正数带 "+"。缺失 / NaN 为 "—"。"""
    if _bad(x):
        return "—"
    return f"{x * k:+.{d}f}" if sign else f"{x * k:.{d}f}"


def ci(r: dict, d: int = 2, sign: bool = False, k: float = 100) -> str:
    """{'est', 'ci': [lo, hi]} → "点 [下, 上]"。"""
    return f"{fmt(r['est'], d, sign, k)} [{fmt(r['ci'][0], d, sign, k)}, {fmt(r['ci'][1], d, sign, k)}]"


def iv(lo_hi: Optional[Sequence], d: int = 2, sign: bool = False, k: float = 100) -> str:
    """只有区间的格 "[下, 上]"；区间缺失（识别集为空）为 "不可行"。"""
    if lo_hi is None or any(_bad(x) for x in lo_hi):
        return "不可行"
    return f"[{fmt(lo_hi[0], d, sign, k)}, {fmt(lo_hi[1], d, sign, k)}]"


def pct(x, d: int = 1, k: float = 100) -> str:
    """比例 → 百分数字符串（带 %）。"""
    return "—" if _bad(x) else f"{x * k:.{d}f}%"


def pct_ci(r: dict, d: int = 0, k: float = 100) -> str:
    return f"{pct(r['est'], d, k)} [{pct(r['ci'][0], d, k)}, {pct(r['ci'][1], d, k)}]"


def count(n) -> str:
    """计数加千分位逗号。"""
    return f"{int(n):,}"


# ---------------------------------------------------------------- E1 四层分解
def table_e1() -> Table:
    """E1：四层分解（100_four_layer_g1g8.json；面板平均键 J*，共享占比取 Jshev，与图 2(a) 的 panels.four_layers 同键）。"""
    d = load("100_four_layer_g1g8.json")
    S, n = d["stats"], d["n"]["J_items"]
    rows = []
    for v in V:
        g = lambda k: S[f"{k}|{v}"]
        rows.append([NAME[v], count(n[v]), fmt(g("Jev1")["est"]), fmt(g("Jmu2")["est"]), ci(g("etaJ")),
                     fmt(g("Jxi")["est"]), pct_ci(g("Jshev"))])
    return Table(
        "E1", "表 E1　四层分解（×10^-2，9 个 judge 的面板平均，主批次（每项 4–5 人）为参照）",
        ["版本", "项数", "重跑抖动 e1", "整体偏差 μ²", f"共享偏差 σ²_η [95% CI]", "特有偏差 σ²_ξ", "共享占比 s_η [95% CI]"],
        rows,
        "s_η 按论文的共享占比公式计算，不依赖重复判定子集，含二值化地板（表 E1b）。重复判定子集不满足 A3，"
        "重跑抖动与特有偏差的划分借用其上的 ê1，逐版本只作近似读。区间为 95% 任务簇区间。",
        "100_four_layer_g1g8.json: n.J_items[v]（项数）；stats Jev1|v、Jmu2|v、etaJ|v（est, ci）、Jxi|v、Jshev|v（est, ci）")


# ---------------------------------------------------------------- E1b–E1f（逻辑沿用 v0.9 tables_e1.py）
def _n134(v: str) -> int:
    D134 = load("134_coerror_null_sigma0.json")
    N, S = D134["n"], D134["stats"]
    return int(N["unan_items"][v]) if v in N["unan_items"] else int(S[f"n_items|{v}"]["est"])


def table_e1b() -> Table:
    """E1b：全部项上 σ̂²_η 的地板分解与真多数地板。"""
    S135 = load("135_floor_decomp.json")["stats"]
    S132 = load("132_floor_reference_compare.json")["stats"]
    L136 = load("136_review_r2_misc.json")["lp"]["floor"]
    S138 = load("138_majority_kcurve_null3.json")["stats"]
    rows = []
    for v in V:
        g = lambda k: S135[f"{k}|all|{v}"]
        lp = L136["all"][v]
        rows.append([NAME[v], ci(g("eta")), fmt(g("floor")["est"]), ci(g("cross"), sign=True), ci(g("cov")),
                     ci(g("dcov"), sign=True), ci(S138[f"dcov_n3|{v}"], sign=True), fmt(S132[f"Fe|all|{v}"]["est"]),
                     iv(lp["z0"]), iv(lp["z196"])])
    return Table(
        "E1b", f"表 E1b　全部项上 {ETA} 的地板分解与真多数地板（×10^-2）",
        ["版本", f"实测 {ETA}", "样本多数地板", "交叉项", "同错协方差", "同错协方差超出零点 I", "超出零点 III", "EB 真多数地板",
         "真多数地板：锐识别集", "真多数地板：放宽集"],
        rows,
        "实测 = 样本多数地板 + 交叉项 + 同错协方差（逐位恒等）；零点 I：给定判定项条件独立、p_j = q（EB 先验）；"
        "零点 III：条件独立面板，单个 judge 的一致率校准到实测（logit 形状）。真多数地板以人类总体的真多数为准：EB 按版本拟合的 Beta 先验；"
        "锐识别集要求票数分布恰为二项混合（去自包含不可行）；放宽集把每个票数的频率放宽 1.96 倍标准误、不重抽，含一部分抽样误差，不是识别集。"
        "区间为 95% 任务簇区间。",
        "135_floor_decomp.json: stats eta/floor/cross/cov/dcov|all|v；138_majority_kcurve_null3.json: stats dcov_n3|v；"
        "132_floor_reference_compare.json: stats Fe|all|v；136_review_r2_misc.json: lp.floor.all[v].z0 / z196")


def _out_of(q: str, side: str) -> List[str]:
    """137 t1：EB 点估计落在锐识别集哪一侧（用于 E1c / E1d 表注）。"""
    T1 = {t["group"]: t for t in load("137_majority_calibrated_null.json")["t1"]}
    return [NAME[g] for g in V + ["all", "noM1"] if g in T1 and T1[g].get(q, {}).get("side") == side]


def table_e1c() -> Table:
    """E1c：人类 5 人全票项上的 σ̂²_η 与零点 I / III。"""
    D134 = load("134_coerror_null_sigma0.json")
    S134, LP134 = D134["stats"], D134["lp"]
    S138 = load("138_majority_kcurve_null3.json")["stats"]
    rows = []
    for v in V + ["all", "noM1"]:
        lp = LP134[v].get("z0") if LP134.get(v) else None
        rows.append([NAME[v], count(_n134(v)), ci(S134[f"eta|{v}"]), fmt(S134[f"eta0|{v}"]["est"]),
                     ci(S134[f"eta_ex|{v}"], sign=True), iv(lp["eta_ex_ident"] if lp else None, sign=True),
                     iv(lp["eta_ex_outer"] if lp else None, sign=True), fmt(S138[f"eta0u_n3|{v}"]["est"]),
                     ci(S138[f"exu_n3|{v}"], sign=True)])
    return Table(
        "E1c", f"表 E1c　人类 5 人全票项上的 {ETA} 与各零点（×10^-2）",
        ["版本", "全票项数", f"实测 {ETA}", "零点 I（EB）", "超出零点 I", "超出零点 I：锐识别集", "锐识别集 × 抽样误差",
         "零点 III", "超出零点 III"],
        rows,
        f"这些项上样本多数地板与交叉项为 0，{ETA} 即同错协方差。零点 I 为 E[ν² | 全票] 减去其均值平方（EB 先验）；"
        "锐识别集为不设先验、票数分布恰为二项混合时超出零点 I 的范围，其后一列为它与 bootstrap 区间的外包；"
        "零点 III 为单个 judge 的一致率在全票项上校准到实测后的期望（每次重抽重新校准）。去自包含的锐识别集不可行，两种合并的锐识别集不含它。"
        f"超出零点 I 的 EB 点估计在{'、'.join(_out_of('eta_ex', 'below'))}上低于锐识别集的下端（EB 零点偏大）。",
        "134_coerror_null_sigma0.json: n.unan_items[v]（或 stats n_items|v）、stats eta/eta0/eta_ex|v、lp[v].z0.eta_ex_ident / eta_ex_outer；"
        "138_majority_kcurve_null3.json: stats eta0u_n3|v、exu_n3|v；表注 137_majority_calibrated_null.json: t1[*].eta_ex.side")


def table_e1d() -> Table:
    """E1d：全票项上 judge 两两同错频率及其相对各零点的倍数。"""
    D134 = load("134_coerror_null_sigma0.json")
    S134, LP134 = D134["stats"], D134["lp"]
    S138 = load("138_majority_kcurve_null3.json")["stats"]
    rows = []
    for v in V + ["all", "noM1"]:
        lp = LP134[v].get("z0") if LP134.get(v) else None
        rows.append([NAME[v], count(_n134(v)), ci(S134[f"coerr|{v}"]), fmt(S134[f"null_q|{v}"]["est"]),
                     ci(S134[f"ratio_q|{v}"], k=1), ci(S134[f"ratio_mu|{v}"], k=1), ci(S138[f"ratio_n3|{v}"], k=1),
                     iv(lp["ratio_ident"], k=1) if lp else "不可行", fmt(S134[f"ratio_indep|{v}"]["est"], k=1)])
    sim = D134["sim"]["ratio_indep|all"]["mean"]
    return Table(
        "E1d", "表 E1d　人类全票项上 judge 两两同时与全票相反的频率（×10^-2）及其相对各零点的倍数",
        ["版本", "全票项数", "两两同错频率", "零点 I", "零点 I 倍数", "零点 II 倍数", "零点 III 倍数", "零点 I 倍数：锐识别集",
         "原比值（对照）"],
        rows,
        "零点 I：给定判定项条件独立、p_j = q；零点 II：另允许各 judge 的整体宽严，按格校准；零点 III：条件独立面板，"
        "各 judge 的单次一致率校准到实测（logit 形状）；锐识别集为不设先验时零点 I 倍数的范围。"
        f"零点 I 倍数的 EB 点估计在{'、'.join(_out_of('ratio_q', 'below'))}上低于锐识别集的下端：Beta 先验在这几行使零点偏大、倍数偏保守。"
        "原比值以\"全票即真值、两个 judge 的边际错误率之积\"为零点，只作对照：没有共享偏差的仿真面板在这一口径下也有约 "
        f"{sim:.1f} 倍（合并）。区间为 95% 任务簇区间。",
        "134_coerror_null_sigma0.json: stats coerr/null_q|v（×100）、ratio_q/ratio_mu/ratio_indep|v（倍数，不乘 100）、lp[v].z0.ratio_ident、"
        "sim.ratio_indep|all.mean（表注）；138_majority_kcurve_null3.json: stats ratio_n3|v；表注 137: t1[*].ratio_q.side")


def _k138(v: str) -> str:
    return {"all": "pool"}.get(v, v)


def table_e1e() -> Table:
    """E1e：9 个 judge 的多数票相对单个 judge 的消除比例（138 收敛求积版本）。"""
    S138 = load("138_majority_kcurve_null3.json")["stats"]
    rows = []
    for s, lab in (("all", "全部项"), ("unan", "人类全票项")):
        for v in V + ["all", "noM1"]:
            g = lambda x: S138[f"{x}|{s}|{_k138(v)}"]
            rows.append([(lab + "：" if v == "gold" else "") + NAME[v], count(g("n")["est"]),
                         f"{fmt(g('d1_obs')['est'])} / {fmt(g('d1_n1')['est'])}", fmt(g("d9_obs")["est"]),
                         ci(g("elim_obs"), d=1), fmt(g("elim_n1")["est"], 1), fmt(g("elim_n3")["est"], 1),
                         ci(g("delim_n3"), d=1, sign=True)])
    return Table(
        "E1e", "表 E1e　9 个 judge 的多数票相对单个 judge 消掉的与人类样本多数不一致的比例 (D1 − D9)/D1",
        ["项集与版本", "项数", "单 judge 不一致率：实测 / 零点 I（%）", "9 票不一致率（%）", "消除比例：实测（%）",
         "零点 I 预期（%）", "零点 III 预期（%）", "实测 - 零点 III"],
        rows,
        "9 个 judge 判定齐全、m ≥ 2 的项；预期在同一批项上逐项计算后平均，合并为各版本项数加权；零点 III 在每次重抽内对该版本、"
        "该项集重新校准，单 judge 不一致率因此与实测相同。末列为同一组重抽上的差（百分点）。区间为 95% 任务簇区间。",
        "138_majority_kcurve_null3.json: stats n/d1_obs/d1_n1/d9_obs/elim_obs/elim_n1/elim_n3/delim_n3|s|k"
        "（s ∈ {all, unan}；k = 版本，合并为 pool / noM1）")


def table_e1f() -> Table:
    """E1f：K 曲线 D_K 与再降 5→9（138 dk_* / drop_* / u5 dexcess）。"""
    D138 = load("138_majority_kcurve_null3.json")
    S138, U5 = D138["stats"], D138["u5"]
    rows = []
    for s, lab in (("unan", "人类全票项"), ("all", "全部项")):
        for v in V + ["all", "noM1"]:
            k = _k138(v)
            g = lambda x, K=None: S138[f"{x}|{s}|{k}" + (f"|{K}" if K is not None else "")]
            dk = lambda tt: " / ".join(fmt(g(f"dk_{tt}", K)["est"]) for K in (1, 3, 5, 7, 9))
            rows.append([(lab + "：" if v == "gold" else "") + NAME[v], count(g("n")["est"]), dk("obs"), dk("n3"),
                         ci(g("drop_obs", "5-9"), d=1), ci(g("drop_n3", "5-9"), d=1),
                         ci(g("ddrop_n3", "5-9"), d=1, sign=True), ci(U5[f"dexcess|{s}|{k}|5-9"], sign=True)])
    return Table(
        "E1f", "表 E1f　K 个 judge 的多数票与人类样本多数不一致的比例 D_K（K 曲线）",
        ["项集与版本", "项数", "D_K 实测（K = 1/3/5/7/9，%）", "D_K 零点 III（%）", "再降 5→9：实测（%）",
         "再降 5→9：零点 III（%）", "差", "多出的不一致 5→9 的变化"],
        rows,
        "子集与 K 曲线图（论文图 2(c)）相同（组合数不超过 36 时全取，否则固定种子抽 36 个）；零点 III 在每次重抽内重新校准，"
        "K = 1 时与实测按构造相等。再降 5→9 为 1 − D9/D5；末列为多出的不一致（实测 − 零点 III，百分点）从 K = 5 到 9 的变化。"
        "再降比例的零点值依赖零点的响应曲线形状（论文 §4.2）。区间为 95% 任务簇区间、同一组重抽。",
        "138_majority_kcurve_null3.json: stats n|s|k、dk_obs / dk_n3|s|k|K、drop_obs / drop_n3 / ddrop_n3|s|k|5-9；u5 dexcess|s|k|5-9")


def sharp(pair: Optional[Sequence], d: int = 1, k: float = 100) -> str:
    """确界格：141 的确界存为 [严格界, 可行值]（或反之）；两端在显示精度下相同只写一个数，否则写 "a–b"。

    v1.0 新增（撰写者：develop agent（论文 v1.0 改稿）　时间：2026-10-20 23:55）。"""
    if pair is None or any(_bad(x) for x in pair):
        return "不可行"
    a, b = (fmt(x, d, k=k) for x in sorted(pair))
    return a if a == b else f"{a}–{b}"


SETS141 = (("A", "三层精确"), ("B", "4:1 取 95% 区间上端"), ("C", "4:1 取 95% 区间下端"),
           ("D", "5:0 精确，4:1、3:2 在 95% 区间内"))


def table_e1g() -> Table:
    """E1g：不设形状时全票项零点的确界（141 主网格；第五轮复审 v2，F1.1.2 技术版第 15 节）。

    v1.0 新增（撰写者：develop agent（论文 v1.0 改稿）　时间：2026-10-20 23:55）。字段键固定在本函数内：
    消除比例取 bounds[g|set]["elim|inf/sup"]（不是 D9 或 ratio）、同错倍数取 "ratio|inf/sup"、
    D9 取 "D9|inf/sup".lo/hi、再降比例只有可行例子 "drop|inf/sup".primal（不是确界）。"""
    D = load("141_shape_free_null_bounds.json")
    g, B, obs = D["meta"]["main_grid"], D["bounds"], D["data"]["elim_obs"]["est"]
    rows = []
    for s, lab in SETS141:
        b = B[f"{g}|{s}"]
        if "elim|inf" not in b:              # 约束集不可行（C）
            rows.append([s, lab] + ["不可行"] * 5)
            continue
        d9 = lambda side: (b[f"D9|{side}"]["lo"], b[f"D9|{side}"]["hi"])
        dr = lambda side: fmt(b[f"drop|{side}"]["primal"], 1)
        rows.append([s, lab, f"{sharp(b['elim|inf'])} / {sharp(b['elim|sup'])}",
                     f"{sharp(b['ratio|inf'], 2, 1)} / {sharp(b['ratio|sup'], 2, 1)}",
                     f"[{sharp(d9('inf'), 2)}, {sharp(d9('sup'), 2)}]",
                     f"≤ {dr('inf')} / ≥ {dr('sup')}",
                     "是" if obs < min(b["elim|inf"]) else "否"])
    fz = D["feasible_z1"]
    return Table(
        "E1g", "表 E1g　不设形状时人类全票项零点的确界（全部版本合并）",
        ["约束集", "约束（按票数分层的单 judge 不一致率）", "预期消除比例 inf / sup（%）", "同错倍数 inf / sup",
         "D_9 零点范围（%）", "5→9 再降比例：可行例子（%，不是确界）", "实测消除比例低于下确界"],
        rows,
        "面板类：全部 judge 共用一条单调不减、与人类同侧（q < ½ 时 ≤ ½，q > ½ 时 ≥ ½）的响应曲线 g(q)，给定判定项条件独立；"
        "g 取 q 网格上的分段常数（主网格 " + str(D["meta"]["n_segments"][g]) + " 段），后验与零点 III 相同（逐版本 EB）。"
        "约束为 m = 5 项按少数票数分层（5:0 / 4:1 / 3:2）的单 judge 不一致率，5:0 层（全票项）在四个约束集里都精确等于实测，"
        "区间取 138 st_obs|pool|z 的 95% 任务簇区间。确界由空间分支定界给出（可行值与严格界在显示精度下相同时只写一个数），"
        "只对该网格上的分段常数单调曲线类成立；约束集 A、D 在网格加密（388 → 748 → 1508 段）后不变，这是数值证据，不是对连续曲线类的证明。"
        "同错倍数 = 实测同错 / 零点。再降比例 1 − D9/D5 的比值分支定界未收敛，只报可行例子取到的值。"
        f"5:0、3:2 精确时 4:1 层的可行范围为 [{fmt(fz['min'][0], 2)}, {fmt(fz['max'][0], 2)}]%（C 因此不可行）。"
        f"实测消除比例 {fmt(obs, 1)}%。",
        "141_shape_free_null_bounds.json: bounds[g2|A–D] elim|inf/sup、ratio|inf/sup、D9|inf/sup、drop|inf/sup.primal；"
        "data.elim_obs；feasible_z1；meta.main_grid / n_segments")


# ---------------------------------------------------------------- E2 改写前后单个 judge 的改判
def table_e2() -> Table:
    """E2：改判率、Δflip、相对 M0 增量、倾向移动（102 pr_*）+ 同单元两侧扣抖动的增量（126 r5c_two，136_n8 universe240 版本）。"""
    D102 = load("102_judge_instability.json")
    S102, P = D102["stats"], D102["n"]["P_by_version"]
    D126 = load("136_n8/126_review_invariance_jitter__universe240.json")
    S126, N126 = D126["stats"], D126["n"]["r5_rep"]
    rows = []
    for v in ["M0", "M1", "M2", "M3", "M4"]:
        g = lambda k: S102[f"{k}|{v}"]
        inc = "—" if v == "M0" else ci(g("pr_j1flip_vs0"), d=1, sign=True, k=100)
        two = "—" if v == "M0" else f"{ci(S126[f'r5c_two|{v}'], sign=True)}（{N126[v]['unit']}）"
        rows.append([NAME[v], count(P[v]), pct(g("pr_j1flip")["est"]), ci(g("pr_dflip"), d=1, sign=True), inc,
                     ci(g("pr_dp"), d=1, sign=True), two])
    return Table(
        "E2", "表 E2　同一单元改写前后单个 judge 的改判（9 个 judge 平均，百分点）",
        ["算子", "配对", "单个 judge 改判率", "Δflip [95% CI]", "相对 M0 的增量 [95% CI]", "倾向移动 Δp（pp）",
         "同单元、两侧扣抖动的增量 [95% CI]"],
        rows,
        "Δflip 为改判率减去金标准判定项上的重跑不一致率；增量为 Δflip_k − Δflip_0。前五列只作描述：重跑不一致率取自金标准重复判定项，"
        "与配对单元不是同一批；Mk 取主网格单次判定，M0 取同义改写重复判定的第一次判定；增量在不同单元集之间相减。"
        "末列为论文的主口径，只在同一 judge 同时具有金标准、Mk 与 M0 重复判定的单元上相减（括号内为单元数），等于 V̂_k − V̂_0。"
        "区间为 95% 任务簇区间。",
        "102_judge_instability.json: n.P_by_version[v]（配对）、stats pr_j1flip / pr_dflip / pr_j1flip_vs0 / pr_dp|v；"
        "136_n8/126_review_invariance_jitter__universe240.json: stats r5c_two|v（est, ci）、n.r5_rep[v].unit（括号内单元数）")


# ---------------------------------------------------------------- E3 / E3b 价目表
MUT5 = ["M1", "M2", "M3", "M4", "M5"]


def table_e3() -> Table:
    """E3：价目表（46 主口径 AME、97 全票占比之差、98 一致率差分解 dclarity / down）。"""
    D46 = load("46_mixed_effects_g1g8.json")
    me = {m["mutation"]: m for m in D46["primary"]["mutation_effects"]}
    U = load("97_f11_stats_g1g8.json")["human"]["unan_diff_vs_gold"]
    D98 = load("98_three_layer_g1g8.json")
    S98 = D98["stats"]
    rows = []
    for v in MUT5:
        m = me[v]
        ame = {"est": m["ame_pp"], "ci": m["ame_ci_pp"]}
        rows.append([NAME[v], count(m["n_items"]), ci(ame, sign=True, k=1), ci(U[v], d=1, sign=True),
                     ci(S98[f"dclarity|{v}"], sign=True), ci(S98[f"down|{v}"], sign=True)])
    n46 = D46["primary"]["n_items"]
    n98 = sum(D98["n"]["J_items_by_version"].values())
    return Table(
        "E3", "表 E3　价目表（9 个 judge）",
        ["算子", "项数", "AME（pp） [95% CI]", "人类 5/5 全票占比之差（pp）", "人类清晰度（pp）", "judge 自身偏差（pp）"],
        rows,
        f"AME 与全票占比之差在 8 池子集的 {n46:,} 项上计算；后两列为原始一致率之差的分解，在含更早一批的 {n98:,} 项上计算，"
        "第三项（人类多数票的抽样成分）未列出。区间为 95% 任务簇区间。",
        "46_mixed_effects_g1g8.json: primary.mutation_effects[*].n_items / ame_pp / ame_ci_pp（已为 pp）、primary.n_items（表注）；"
        "97_f11_stats_g1g8.json: human.unan_diff_vs_gold[v]（×100）；98_three_layer_g1g8.json: stats dclarity|v、down|v（×100）、"
        "n.J_items_by_version（表注项数之和）")


def table_e3b() -> Table:
    """E3b：价目表的并排口径（124 一组重抽同时用于全部口径）。"""
    D = load("124_review_price_pool.json")
    S, OWN = D["stats"], D["own"]
    rows = []
    for v in MUT5:
        rows.append([NAME[v], ci(S[f"main|{v}"], sign=True, k=1), ci(S[f"pool|{v}"], sign=True, k=1),
                     ci(S[f"sub|{v}"], sign=True, k=1), ci(S[f"pair|{v}"], sign=True, k=1),
                     ci(OWN[f"down_b4k|{v}"], sign=True, k=1), ci(S[f"sel|{v}"], sign=True, k=1)])
    return Table(
        "E3b", f"表 E3b　价目表的并排口径（pp，{D['n']['items']:,} 项 × 9 judge）",
        ["算子", "主口径（复现）", "+ 标注池固定效应", "母判据金标准", "单元内配对差", "judge 自身偏差项（G1–G8）", "选择效应"],
        rows,
        "一组重抽同时用于全部口径，故主口径的区间与表 E3 略有出入。母判据金标准：只用各算子所作用的母判据的金标准项拟合与评估；"
        "单元内配对差：不用模型，同单元改写行减金标准行后平均；judge 自身偏差项：一致率差中扣除人类清晰度与人类多数票抽样成分后的余项，"
        "只用 8 池子集的项（含更早一批的口径见表 E3 末列）；选择效应：母判据金标准相对全体金标准的一致率差。区间为 95% 任务簇区间。",
        "124_review_price_pool.json: stats main / pool / sub / pair / sel|v（已为 pp）、own.down_b4k|v（已为 pp）、n.items（标题）")


# ---------------------------------------------------------------- E4 排名影响
def _p3(p: float) -> str:
    return f"{p:.3f}"


def table_e4() -> Table:
    """E4：写法对 8 个被评模型排名的影响（108_ranking_shift.json 的 m8 口径，4 个代表 judge 集成 = mean）。"""
    M8 = load("108_ranking_shift.json")["m8"]
    n_pairs = len(M8["models"]) * (len(M8["models"]) - 1) // 2
    rows = []
    for v in MUT5:
        c = lambda stat: M8["contrast"][f"{v}|{stat}|mean"]
        ft, sd, fc = c("flip_task"), c("sd"), c("flip_task_cov")
        lb = M8["versions"][f"{v}|swap|mean"]["lb"]
        flips = f"{round(lb['flip_test']['est'] * n_pairs)} / {round(lb['flip_noise']['est'] * n_pairs)}"
        rows.append([NAME[v], count(ft["n_tasks"]), ci(ft["delta"], sign=True), _p3(M8["holm"][f"{v}|flip_task"]),
                     ci(sd["delta"], sign=True), _p3(M8["holm"][f"{v}|sd"]),
                     ci(fc["delta"], sign=True), _p3(M8["holm_cov"][f"{v}|flip_task"]), flips])
    return Table(
        "E4", f"表 E4　写法对 {len(M8['models'])} 个被评模型排名的影响（4 个代表 judge 集成）",
        ["算子", "共同任务", "题内翻转增量（pp）", "Holm p", "得分平移 SD 增量（pp）", "Holm p", "覆盖率归一的题内翻转增量（pp）",
         "Holm p", f"榜单翻转（改写 / 重跑，{n_pairs} 对）"],
        rows,
        "增量 = 改写的超额量 − 同义改写的超额量，超额量以原样重判为零点；Holm 校正在 10 个事先设定的对比之内，p 为任务内置换检验（双侧）。"
        "增量列在两个版本的共同任务上计算；榜单翻转列在该版本自己的全部任务上计算，与增量列不是同一任务集。"
        "覆盖率归一的增量依赖线性放大假设，Holm 校正在归一口径的 10 个对比之内另做。区间为未校正的百分位区间，"
        "SD 的百分位区间系统性偏上，只作描述，显著性以置换检验的 Holm p 为准。",
        "108_ranking_shift.json: m8.contrast[\"v|flip_task|mean\"] / [\"v|sd|mean\"] / [\"v|flip_task_cov|mean\"] 的 n_tasks、delta（est, ci，×100）；"
        "m8.holm[\"v|flip_task\"] / [\"v|sd\"]、m8.holm_cov[\"v|flip_task\"]；"
        "榜单翻转 = m8.versions[\"v|swap|mean\"].lb.flip_test.est / flip_noise.est × 对数（对数 = C(len(m8.models), 2)）")


# ---------------------------------------------------------------- E5 三组参照人群
def table_e5() -> Table:
    """E5：三组互不重叠的标注员作参照时的共享偏差（118 x_*|x3；末两行 123 universe240 版本 eta1c / x23）。"""
    S118 = load("118_m0_human.json")["stats"]
    D123 = load("136_n8/123_review_select_pools__universe240.json")
    S123, N123 = D123["stats"], D123["n"]
    labs = ["第一组：主批次（每项 5 人）", "第二组：同人配对（每项 4–5 人）", "第三组：同义改写对照（每项 5 人）"]
    rows = []
    for k, lab in enumerate(labs, 1):
        g = lambda x: S118[f"x_{x}{k}|x3"]
        rows.append([lab, ci(g("eta")), fmt(g("cov")["est"]), fmt(g("vq")["est"]), pct(g("q")["est"])])
    rows.append(["第一组，扣除选题偏差", ci(S123["eta1c"]), "—", "—", "—"])
    rows.append(["第二 × 第三组交叉（不扣二项噪声）", ci(S123["x23"]), "—", "—", "—"])
    sb = ci(S123["sb1"], sign=True)
    return Table(
        "E5", f"表 E5　三组人都覆盖的 {N123['items']} 个金标准判定项（{N123['tasks']} 个任务）上，三组互不重叠的标注员作参照时的共享偏差"
              "（×10^-2，9 个 judge）",
        ["参照人群", f"{ETA} [95% CI]", "Cov(ȳ, q̂)", "Var(q̂) - h̄", "满足率"],
        rows,
        f"ȳ 为 judge 面板均值，各量在版本内去均值。{N123['items']} 项按第一组金标准票的共识强度分层选出，"
        f"第一组的噪声扣除项因此有选择偏差（{sb}），扣除后见倒数第二行；末行用两组与选择无关的人交叉估计。"
        "末两行出自 123_review_select_pools.json 簇全集固定为 240 个任务的重算版本，其区间来自只重抽这一张表的 bootstrap。区间为 95% 任务簇区间。",
        "118_m0_human.json: stats x_eta{k}|x3（est, ci）、x_cov{k}|x3、x_vq{k}|x3（×100）、x_q{k}|x3（%）；"
        "136_n8/123_review_select_pools__universe240.json: stats eta1c、x23（末两行）、sb1（表注）、n.items / n.tasks（标题）")


# ---------------------------------------------------------------- E6 人类锚点（F3.7）
# 撰写者：develop agent（论文 v1.1）　时间：2026-10-21 22:40
def table_e6() -> Table:
    """E6：复合化下人与 judge 集成的排名变化（140_rank_anchor_human.json：pooled 与 main[u] 的 shift / perm / pool / agree）。"""
    D = load("140_rank_anchor_human.json")
    units = D["meta"]["closed_units"]
    blocks = [("合并", D["pooled"], None)] + [(f"单元 {i}", D["main"][u], D["main"][u]["pool"]["pool"]) for i, u in enumerate(units, 1)]
    rows = []
    for lab, b, pool in blocks:
        sh, pm = b["shift"], b["perm"]
        rows.append([lab, f"{b['n_tasks_in']} / {b['n_tasks']}",
                     ci(sh["human"]["tau"], k=1), ci(sh["judge"]["tau"], k=1), ci(sh["diff"]["tau"], sign=True, k=1),
                     _p3(pm["human"]["tau"]["p"]), _p3(pm["judge"]["tau"]["p"]),
                     ci(sh["human"]["sd"], d=1), ci(sh["judge"]["sd"], d=1), ci(sh["diff"]["sd"], d=1, sign=True),
                     ci(sh["human"]["dmean"], d=1, sign=True), ci(sh["judge"]["dmean"], d=1, sign=True),
                     ci(sh["diff"]["dmean"], d=1, sign=True), "—" if pool is None else ci(pool, d=1, sign=True)])
    ag = D["pooled"]["agree"]
    return Table(
        "E6", f"表 E6　复合化下 {len(D['meta']['models'])} 个被评模型的排名变化：人（5 人多数票）与 4 个代表 judge 集成"
              f"（{len(D['meta']['groups'])} 组 × 5 人，{D['n']['votes_unique']:,} 票）",
        ["块", "任务（配对 / 有效）", "人 τ", "judge τ", "人 − judge Δτ", "置换 p（人 τ）", "置换 p（judge τ）",
         "人 SD（pp）", "judge SD（pp）", "人 − judge ΔSD（pp）", "人 整体平移（pp）", "judge 整体平移（pp）",
         "人 − judge 整体平移（pp）", "池效应（pp）"],
        rows,
        "τ 为 Kendall τ(金标准, 复合化)，SD 为得分平移的跨模型标准差，整体平移为 mean_m[S_m(复合化) − S_m(金标准)]（不影响排名的那部分）；"
        "每个单元由两组人交叉平衡地标注两份任务的两个版本，合并时把各单元的任务并成一个任务簇集合重抽，人与 judge 同一组重抽相减。"
        "置换 p 为任务内以 1/2 概率交换两版本的单侧检验（τ 取更小）。池效应为单元内两组人整体宽严之差的一半"
        "（交叉平衡下的判\"满足\"票占比，不经正负向换算），它只平移同一任务上全部模型的得分，不进 τ 与 SD。"
        "有效任务少于配对任务是因为 DeepSeek-V4-Flash 在该任务有判定缺失，集成按共同任务剔除。"
        f"同一份金标准判据上人与 judge 的排名 τ 为 {ci(ag['gold']['tau'], k=1)}，复合化上为 {ci(ag['M1']['tau'], k=1)}。区间为 95% 任务簇区间。",
        "140_rank_anchor_human.json: pooled / main[u]（u ∈ meta.closed_units）的 n_tasks_in、n_tasks、shift.human/judge/diff 的 tau / sd / dmean（sd、dmean ×100）、"
        "perm.human/judge.tau.p、main[u].pool.pool（×100）；pooled.agree.gold/M1.tau（表注）；meta.models / groups、n.votes_unique（标题）")


# ---------------------------------------------------------------- 汇总与输出
TABLES: Dict[str, Callable[[], Table]] = {
    "E1": table_e1, "E1b": table_e1b, "E1c": table_e1c, "E1d": table_e1d, "E1e": table_e1e, "E1f": table_e1f, "E1g": table_e1g,
    "E2": table_e2, "E3": table_e3, "E3b": table_e3b, "E4": table_e4, "E5": table_e5, "E6": table_e6,
}


def _md_cell(s: str) -> str:
    return s.replace("|", "\\|")


def to_markdown(t: Table) -> str:
    """一行标题 + Markdown 表 + 表注 + 来源。"""
    lines = [f"**{t.title}**", "",
             "| " + " | ".join(_md_cell(h) for h in t.header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(t.header) - 1)) + "|"]
    lines += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in t.rows]
    lines += ["", f"注：{t.caption}", "", f"来源（results/analysis/）：{t.source}", "",
              "由 `experiments/figures/export_paper_tables.py` 从 json 现读生成，勿手改。", ""]
    return "\n".join(lines)


def write_table(t: Table, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{t.name}.md").write_text(to_markdown(t), encoding="utf-8")
    with open(out / f"{t.name}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(t.header)
        w.writerows(t.rows)


def build(names: Optional[Sequence[str]] = None) -> List[Table]:
    return [TABLES[n]() for n in (names or TABLES)]


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", choices=list(TABLES), help="只导出这些表（默认全部）")
    ap.add_argument("--out", type=Path, default=OUT, help="输出目录（默认 paper_tables/）")
    a = ap.parse_args(argv)
    for t in build(a.only):
        write_table(t, a.out)
        print(f"{t.name}: {len(t.rows)} 行 × {len(t.header)} 列 → {a.out / (t.name + '.md')}, .csv")


if __name__ == "__main__":
    main()
