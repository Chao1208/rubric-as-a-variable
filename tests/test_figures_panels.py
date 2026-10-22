"""`experiments/figures/panels.py` 的最小单测：给小 json，断言画出的标注 / 数据点与输入字段一致。

撰写者：develop agent（绘图统一与 F3.5 第 2 遍）　时间：2026-10-19 12:10

重点防"取错字段"：图 2(a) 曾把共享占比误取成 Jshtot（分母含 μ²），统一后由 `four_layers` 固定取 Jshev。
各测试给相近字段（Jshev / Jshtot、*_share / within÷between 等）不同的值，只有取对键才能通过。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "experiments/figures"
if str(FIG) not in sys.path:
    sys.path.insert(0, str(FIG))
import style  # noqa: E402
import panels as P  # noqa: E402


def r(est, lo=None, hi=None):
    return {"est": est, "ci": [est - .001 if lo is None else lo, est + .001 if hi is None else hi]}


@pytest.fixture
def ps():
    style.set_lang("zh")
    return style.paper_ps()


@pytest.fixture
def ax():
    fig, a = plt.subplots()
    yield a
    plt.close(fig)


def _errbar_xy(ax):
    """每次 errorbar 调用的数据点（ErrorbarContainer[0] 是点那条线）→ [(x 数组, y 数组)]。"""
    return [(np.asarray(c[0].get_xdata(), float), np.asarray(c[0].get_ydata(), float)) for c in ax.containers
            if hasattr(c, "has_xerr")]


# ---------------------------------------------------------------- 图 2(a) 共享占比取 Jshev
def test_four_layers_share_label_uses_jshev(ax, ps):
    V = ["gold", "M1"]
    st = {}
    for v, (e1, mu, eta, xi, shev, shtot) in zip(V, [(.016, .0002, .014, .008, .3714, .2201), (.024, .0016, .027, .018, .4123, .1999)]):
        st |= {f"Jev1rs|{v}": r(e1), f"Jmu2|{v}": r(mu), f"etaJ|{v}": r(eta), f"Jxirs|{v}": r(xi),
               f"Jshev|{v}": r(shev), f"Jshtot|{v}": r(shtot)}
    P.four_layers(ax, st, V, ps)
    assert [t.get_text() for t in ax.texts] == ["37%", "41%"]           # Jshev，不是 Jshtot 的 22% / 20%
    # 堆叠总高 = 四层之和（×100）
    tops = sorted({round(b.get_y() + b.get_height(), 6) for b in ax.patches})
    assert pytest.approx(max(tops), abs=1e-6) == (.024 + .0016 + .027 + .018) * 100
    assert P.SHARE_KEY == "Jshev"


def test_four_layers_ignores_fixed_keys(ax, ps):
    """缺 Jshtot / Jev1 / Jxi（固定口径键）也能画：函数只读 LAYER_KEYS 与 SHARE_KEY。"""
    st = {"Jev1rs|gold": r(.01), "Jmu2|gold": r(0), "etaJ|gold": r(.01), "Jxirs|gold": r(.01), "Jshev|gold": r(.5)}
    P.four_layers(ax, st, ["gold"], ps)
    assert ax.texts[0].get_text() == "50%"


# ---------------------------------------------------------------- 图 7(a) 之比取 *_share
def test_self_vs_other_ratio_from_share_keys(ax, ps):
    hum = {"bt_within": r(.0965), "bt_between": r(.1542), "bt_share": r(.6258)}
    jud = {"rp_within|all": r(.0361), "rp_between|all": r(.0722), "rp_share|all": r(.5009),
           "rp_within|gold": r(.9), "rp_between|gold": r(.9)}
    P.self_vs_other(ax, hum, jud, ps)
    assert [t.get_text() for t in ax.texts] == ["之比 63%", "之比 50%"]
    ys = sorted(round(float(y[0]), 4) for _, y in _errbar_xy(ax))
    assert ys == [3.61, 7.22, 9.65, 15.42]                               # 取 *|all，不是 *|gold


# ---------------------------------------------------------------- 图 7(b) 三组人参照
def test_reference_groups_eta_keys(ax, ps):
    st = {"x_eta1|x3": r(.0139), "x_eta2|x3": r(.0293), "x_eta3|x3": r(.0292), "x_eta1|all": r(.5)}
    P.reference_groups_eta(ax, st, ps)
    assert [round(float(y[0]), 4) for _, y in _errbar_xy(ax)] == [1.39, 2.93, 2.92]


# ---------------------------------------------------------------- 图 8 提示稳健性
def test_prompt_increment_and_eta(ps):
    st = {f"inc|{p}|panel|{k}": r(v) for p, base in (("cot", .05), ("direct", .04), ("intent", .03))
          for k, v in zip(("M1", "M2", "M3", "M4"), (base, base + .001, base + .002, -.01))}
    st |= {f"inc|cot|gpt-6-astra|M1": r(.9)}
    fig, a = plt.subplots(1, 2)
    P.prompt_increment(a[0], st, ps)
    xs = [x for x, _ in _errbar_xy(a[0])]
    assert np.allclose(xs[0], [5, 5.1, 5.2, -1]) and np.allclose(xs[2], [3, 3.1, 3.2, -1])
    st2 = {f"eta|{p}|{v}": r(.01 * (i + 1)) for i, p in enumerate(("cot", "direct", "intent")) for v in ("gold", "all")}
    P.prompt_eta(a[1], st2, ps, ["gold", "all"])
    ys = [y for _, y in _errbar_xy(a[1])]
    assert np.allclose(ys[0], [1, 1]) and np.allclose(ys[2], [3, 3])
    plt.close(fig)


# ---------------------------------------------------------------- 图 5(b) 三项分解
def test_agreement_decomp_stack_and_total(ax, ps):
    st = {"dclarity|M1": r(-.03), "dhnoise|M1": r(-.01), "down|M1": r(.005), "dA|M1": r(-.035),
          "dclarity|M5": r(-.02), "dhnoise|M5": r(-.005), "down|M5": r(-.02), "dA|M5": r(-.045)}
    P.agreement_decomp(ax, st, ["M1", "M5"], ps)
    # 负向堆叠的底 = 负项之和；合计菱形 = dA
    bottoms = {}
    for b in ax.patches:
        x = round(b.get_x() + b.get_width() / 2, 3)
        bottoms[x] = min(bottoms.get(x, 0), b.get_y() + min(b.get_height(), 0))
    assert bottoms[0.0] == pytest.approx(-4.0) and bottoms[1.0] == pytest.approx(-4.5)
    (_, y), = _errbar_xy(ax)
    assert np.allclose(y, [-3.5, -4.5])


# ---------------------------------------------------------------- 图 4 β 区间读数
def test_beta_rows_maps_unpooled_fields():
    bm = {"M1": {"frisch_lo_all": .4, "frisch_hi_all": 1.9, "beta": None, "omega_mean": 0., "identifiable": False, "n_unit": 233,
                 "fieller_sign": {"unpooled": {"pieces": [[1.2, None]]}, "pooled": {"pieces": [[9, 9]]}}},
          "M2": {"frisch_lo_all": .55, "frisch_hi_all": 1.88, "beta": 1.13, "omega_mean": .01, "identifiable": True, "n_unit": 230,
                 "fieller_sign": {"unpooled": {"pieces": [[.68, 2.1]]}, "pooled": {"pieces": [[9, 9]]}}}}
    b = P.beta_rows(bm)
    assert b["M1"]["frisch"] == (.4, 1.9) and b["M1"]["fs"] == [[1.2, None]] and b["M1"]["beta"] is None
    assert b["M2"]["beta"] == 1.13 and b["M2"]["fs"] == [[.68, 2.1]]


# ---------------------------------------------------------------- 图 6 主检验：Holm 显著 → 实心
def test_ranking_contrast_holm_fill(ax, ps):
    x = {"contrast": {"M1|sd|mean": {"delta": r(.02)}, "M2|sd|mean": {"delta": r(.01)}},
         "holm": {"M1|sd": .01, "M2|sd": .3}}
    P.ranking_contrast(ax, x, "sd", ["M1", "M2"], ps)
    fills = [c[0].get_markerfacecolor() for c in ax.containers if hasattr(c, "has_xerr")]
    assert fills[0] != "white" and fills[1] == "white"
    assert [round(float(xx[0]), 4) for xx, _ in _errbar_xy(ax)] == [2.0, 1.0]


# ---------------------------------------------------------------- 图 2(c)(d) 二值化地板与全票项同错（v0.5）
def test_binarization_floor_keys(ax, ps):
    """实测取 real|all、地板取 oracle|all、全票项取 real|unan；近名键 real|split / null|all / oracle|unan 给不同值。"""
    st = {}
    for v, (a, o, u) in zip(["gold", "M1"], [(.0144, .0068, .0071), (.0268, .0095, .0213)]):
        st |= {f"real|all|{v}|eta": r(a), f"oracle|all|{v}|eta": r(o), f"real|unan|{v}|eta": r(u),
               f"real|split|{v}|eta": r(.9), f"null|all|{v}|eta": r(.8), f"oracle|unan|{v}|eta": r(.7)}
    P.binarization_floor(ax, st, ["gold", "M1"], ps)
    xs = [round(float(x[0]), 4) for x, _ in _errbar_xy(ax)]
    assert xs == [1.44, 0.71, 2.68, 2.13]                                # 每个版本：全部项、全票项
    ticks = sorted(round(float(l.get_xdata()[0]), 4) for l in ax.lines if l.get_marker() == "|" and l.get_markersize() == 8)
    assert ticks == [0.68, 0.95]
    assert P.FLOOR_KEYS["unan"] == "real|unan|{v}|eta"


def test_coerror_ratio_uses_unanimous_key(ax, ps):
    st = {"ceu_ratio|gold": r(17.9, 14.4, 22.1), "ce_ratio|gold": r(2.0), "ceu_ratio|M1": r(9.8, 8.0, 12.5), "ce_ratio|M1": r(2.0)}
    P.coerror_ratio(ax, st, ["gold", "M1"], ps)
    assert [round(float(x[0]), 1) for x, _ in _errbar_xy(ax)] == [17.9, 9.8]
    assert ax.get_xscale() == "log"


# ---------------------------------------------------------------- 图 9 算子 × 因变量汇总（v0.5）
def test_summary_cells_keys_and_units():
    j126 = {"r5c_two|M1": r(.0442, .0249, .0668), "r5c_one|M1": r(.9)}
    h101 = {"pv_xflip|M1": r(.0701, .0416, .0995), "pp_vs0|M1": r(.9)}
    # v0.9：第 3 栏取全票项超出零点 III 的 exu_n3|v（138，源名 c138）；近名 exu_n1 / exu_n3c / eta_u 与 v0.7 的 134 eta_ex 给不同值
    c138 = {"exu_n3|M1": r(.0131, .0065, .0204), "exu_n1|M1": r(.0154), "exu_n3c|M1": r(.8), "eta_u|M1": r(.7), "eta_ex|M1": r(.6)}
    e46 = {"M1": {"ame_pp": -3.70, "ame_ci_pp": [-5.58, -1.79]}}
    r108 = {"contrast": {"M1|flip_task|mean": {"delta": r(.0555, .0394, .0720)}, "M1|flip_task|gpt-6-astra": {"delta": r(.9)}}}
    c = P.summary_cells({"j126": j126, "h101": h101, "c138": c138, "e46": e46, "r108": r108}, ["M1", "M5"])
    assert c["flip"]["M1"]["est"] == pytest.approx(4.42) and c["human"]["M1"]["est"] == pytest.approx(7.01)
    assert c["eta"]["M1"]["est"] == pytest.approx(1.31) and c["eta"]["M1"]["ci"] == pytest.approx([.65, 2.04])
    assert c["ame"]["M1"]["est"] == -3.70
    assert c["rank"]["M1"]["ci"] == pytest.approx([3.94, 7.20])
    assert c["flip"]["M5"] is None and c["ame"]["M5"] is None          # 缺键 → 该格不估计


# ---------------------------------------------------------------- 图 2(b)(c) v0.6：三种地板、三种零模型
def test_floor_three_keys(ax, ps):
    """实测取 eta|s|v、样本地板 Fs|all|v（只画全部项）、EB 地板 Fe|s|v、LP 取 lp.floor；近名 exs / exe / D 给不同值。"""
    st, lp = {}, {"floor": {"all": {}, "unan": {}}}
    vals = {"gold": dict(ea=.0144, eu=.0071, fs=.0068, fea=.0182, feu=.0017, la=(.0074, .0325), lu=(0, .0051)),
            "M1": dict(ea=.0268, eu=.0213, fs=.0095, fea=.0244, feu=.0022, la=(.0081, .0443), lu=(0, .0074))}
    for v, d in vals.items():
        st |= {f"eta|all|{v}": r(d["ea"]), f"eta|unan|{v}": r(d["eu"]), f"Fs|all|{v}": r(d["fs"]), f"Fs|unan|{v}": r(0),
               f"Fe|all|{v}": r(d["fea"]), f"Fe|unan|{v}": r(d["feu"]),
               f"exs|all|{v}": r(.9), f"exe|all|{v}": r(.8), f"D|all|{v}": r(.7), f"exe|unan|{v}": r(.6)}
        lp["floor"]["all"][v], lp["floor"]["unan"][v] = list(d["la"]), list(d["lu"])
    P.floor_three(ax, st, lp, ["gold", "M1"], ps)
    xs = [round(float(x[0]), 4) for x, _ in _errbar_xy(ax)]
    assert xs == [1.44, 0.71, 2.68, 2.13]                                # 每个版本：全部项、全票项
    ticks = sorted(round(float(l.get_xdata()[0]), 4) for l in ax.lines if l.get_marker() == "|" and l.get_markersize() == 8)
    assert ticks == [0.68, 0.95]                                         # 样本多数地板只在全部项
    ebs = sorted(round(float(l.get_xdata()[0]), 4) for l in ax.lines if l.get_marker() == "x")
    assert ebs == [0.17, 0.22, 1.82, 2.44]
    bars = sorted(tuple(round(float(t), 4) for t in l.get_xdata()) for l in ax.lines if l.get_linewidth() > 4)
    assert bars == [(0.0, 0.51), (0.0, 0.74), (0.74, 3.25), (0.81, 4.43)]


def test_coerror_ratio3_keys(ax, ps):
    st = {"ratio_indep|gold": r(17.9, 14.4, 22.1), "ratio_eb|gold": r(3.70, 2.39, 5.00), "ratio_lp|gold": r(1.41, .89, 1.99),
          "ratio_indep|all": r(12.4), "ratio_eb|all": r(4.00, 3.26, 4.73), "ratio_lp|all": r(1.53, 1.17, 1.88),
          "infl_eb|gold": r(9.0), "pair_eb|0|1": r(9.0), "ceu_ratio|gold": r(9.0)}
    P.coerror_ratio3(ax, st, ["gold", "all"], ps)
    got = [[round(float(t), 2) for t in x] for x, _ in _errbar_xy(ax)]
    assert got == [[17.9, 12.4], [3.7, 4.0], [1.41, 1.53]]              # 原比值 / EB / LP
    assert P.COERR3_KEYS["eb"] == "ratio_eb|{v}" and ax.get_xscale() == "log"


# ---------------------------------------------------------------- 图 2(b)(c) v0.7：地板分解、多数票消除比例、N1 零点（复审 NB1 / NM1）
def test_floor_decomp_keys_and_sum(ax, ps):
    """地板 / 同错协方差 / 交叉项取 135 floor|cov|cross|all|v，实测点取 eta|all|v，竖线 = floor + cov0；
    近名 floor0 / cross0 / eta0 / dcov 与全票项 |unan| 给不同值。"""
    st = {}
    vals = {"gold": (.0144, .0068, -.0276, .0352, .0282), "M1": (.0269, .0095, -.0388, .0562, .0369)}
    for v, (eta, fl, cr, cv, c0) in vals.items():
        st |= {f"eta|all|{v}": r(eta), f"floor|all|{v}": r(fl), f"cross|all|{v}": r(cr), f"cov|all|{v}": r(cv),
               f"cov0|all|{v}": r(c0), f"floor0|all|{v}": r(.9), f"cross0|all|{v}": r(.9), f"eta0|all|{v}": r(.9),
               f"dcov|all|{v}": r(.9), f"eta|unan|{v}": r(.8), f"cov|unan|{v}": r(.8)}
    P.floor_decomp(ax, st, ["gold", "M1"], ps)
    assert [round(float(x[0]), 2) for x, _ in _errbar_xy(ax)] == [1.44, 2.69]
    w = sorted(round(b.get_width(), 2) for b in ax.patches)
    assert w == sorted([.68, 3.52, -2.76, .95, 5.62, -3.88])
    lefts = sorted(round(b.get_x(), 2) for b in ax.patches if b.get_width() > 3)
    assert lefts == [.68, .95]                                           # 同错协方差堆在地板之上
    ticks = sorted(round(float(l.get_xdata()[0]), 2) for l in ax.lines if l.get_marker() == "|" and l.get_markersize() == 9)
    assert ticks == [3.50, 4.64]                                         # floor + cov0
    for v, (eta, fl, cr, cv, _) in vals.items():                         # 恒等式：三项之和 = σ̂²_η
        assert fl + cr + cv == pytest.approx(eta, abs=1e-12)


def test_majority_elimination_keys_and_flip(ax, ps):
    """消除比例 = 1 − keep（keep_obs / keep_n1 |s|k，合并后缀 pool），区间端点对调；近名 keep_n2 / gain_* 给不同值。"""
    st = {"keep_obs|all|gold": r(.81, .73, .88), "keep_n1|all|gold": r(.557, .535, .578),
          "keep_obs|all|pool": r(.79, .743, .836), "keep_n1|all|pool": r(.561, .545, .576),
          "keep_n2|all|gold": r(.1), "keep_n2|all|pool": r(.1), "gain_obs|all|gold": r(.1), "keep_obs|unan|gold": r(.2)}
    P.majority_elimination(ax, st, ["gold", "all", "noM1"], ps, s="all")
    got = [round(float(x[0]), 1) for x, _ in _errbar_xy(ax)]
    assert got == [19.0, 44.3, 21.0, 43.9]                               # gold 实测 / N1，合并 实测 / N1
    c = [c for c in ax.containers if hasattr(c, "has_xerr")][0]
    seg = c[2][0].get_segments()[0]
    assert sorted(round(float(t), 1) for t in (seg[0][0], seg[1][0])) == [12.0, 27.0]   # [1 − .88, 1 − .73]
    assert [t.get_text() for t in ax.texts] == ["—"]                     # json 无 noM1 的多数票行


def test_coerror_null_uses_ratio_q(ax, ps):
    st = {"ratio_q|gold": r(1.54, .94, 2.26), "ratio_q|all": r(1.86, 1.43, 2.36), "ratio_q|noM1": r(1.46, 1.06, 1.95),
          "ratio_mu|gold": r(9.0), "ratio_eb|gold": r(9.0), "ratio_indep|all": r(9.0), "ratio_lp0|noM1": r(9.0)}
    P.coerror_null(ax, st, ["gold", "all", "noM1"], ps)
    assert [round(float(x[0]), 2) for x, _ in _errbar_xy(ax)] == [1.54, 1.86, 1.46]
    assert P.COERR_N1_KEY == "ratio_q|{v}" and ax.get_xscale() == "log"


# ---------------------------------------------------------------- 图 2(c) v0.8：全票项、零点 III（137；第三轮复审 TB1 / TM2）
def test_majority_elimination3_keys(ax, ps):
    """取 elim_obs / elim_n3 |unan|·（合并后缀 pool / noM1）；近名 elim_n1 / elim_n3c / red_* / 全部项行给不同值。"""
    st = {}
    for k, o, n3 in (("gold", .538, .823), ("pool", .497, .830), ("noM1", .563, .832)):
        st |= {f"elim_obs|unan|{k}": r(o, o - .1, o + .1), f"elim_n3|unan|{k}": r(n3),
               f"elim_n1|unan|{k}": r(.11), f"elim_n3c|unan|{k}": r(.22), f"red_obs|unan|{k}": r(.33),
               f"red_n3|unan|{k}": r(.44), f"elim_obs|all|{k}": r(.55), f"elim_n3|all|{k}": r(.66)}
    P.majority_elimination3(ax, st, ["gold", "all", "noM1"], ps, s="unan")
    assert [round(float(x[0]), 1) for x, _ in _errbar_xy(ax)] == [53.8, 82.3, 49.7, 83.0, 56.3, 83.2]
    c = [c for c in ax.containers if hasattr(c, "has_xerr")][0]
    seg = c[2][0].get_segments()[0]
    assert sorted(round(float(t), 1) for t in (seg[0][0], seg[1][0])) == [43.8, 63.8]
    assert P.ELIM3_KEYS == {"obs": "elim_obs|{s}|{k}", "n3": "elim_n3|{s}|{k}"}


def test_coerror_null3_keys(ax, ps):
    """先画零点 III（ratio_n3），再画零点 I（ratio_q）；近名 ratio_mu / ratio_n3c / ratio_indep 给不同值。"""
    st = {}
    for v, n3, n1 in (("M1", 2.54, 3.74), ("all", 2.15, 1.86), ("noM1", 1.98, 1.46)):
        st |= {f"ratio_n3|{v}": r(n3), f"ratio_q|{v}": r(n1), f"ratio_mu|{v}": r(9.0), f"ratio_n3c|{v}": r(8.0),
               f"ratio_indep|{v}": r(7.0)}
    P.coerror_null3(ax, st, ["M1", "all", "noM1"], ps)
    assert [round(float(x[0]), 2) for x, _ in _errbar_xy(ax)] == [2.54, 3.74, 2.15, 1.86, 1.98, 1.46]
    assert ax.get_xscale() == "log"


# ---------------------------------------------------------------- 图 2(b)(e) v0.9：零点 III 竖线、K 曲线（138；第四轮复审 u7 / UM1）
# 撰写者：develop agent（论文 v0.9 改稿）　时间：2026-10-20 18:25
def test_floor_decomp_null3_tick(ax, ps):
    """st3 给出时另画 floor + cov0_n3（138）；近名 cov0_n1 / cov0_n3c / dcov_n3 给不同值；全票项调用报错。"""
    st = {}
    for v, (eta, fl, cr, cv, c0) in {"gold": (.0144, .0068, -.0276, .0352, .0282)}.items():
        st |= {f"eta|all|{v}": r(eta), f"floor|all|{v}": r(fl), f"cross|all|{v}": r(cr), f"cov|all|{v}": r(cv),
               f"cov0|all|{v}": r(c0)}
    st3 = {"cov0_n3|gold": r(.0249), "cov0_n1|gold": r(.9), "cov0_n3c|gold": r(.8), "dcov_n3|gold": r(.7)}
    P.floor_decomp(ax, st, ["gold"], ps, st3=st3)
    ticks = sorted(round(float(l.get_xdata()[0]), 2) for l in ax.lines if l.get_marker() == "|" and l.get_markersize() == 9)
    assert ticks == [3.17, 3.50]                                         # 零点 III：.68 + 2.49；零点 I：.68 + 2.82
    labs = ax.get_legend_handles_labels()[1]
    assert "地板 + 零点 I 下的同错协方差" in labs and "地板 + 零点 III 下的同错协方差" in labs
    with pytest.raises(ValueError):
        P.floor_decomp(ax, {k.replace("|all|", "|unan|"): x for k, x in st.items()}, ["gold"], ps, s="unan", st3=st3)


def test_kcurve_keys(ax, ps):
    """取 dk_obs / dk_n3 |s|k|K 与 dinf|s|k；近名 dk_n3c / ddk_n3 / rk_n3 / 全部项行 / logit 族给不同值。"""
    Ks = (1, 3, 5, 7, 9)
    obs, n3 = (2.56, 1.68, 1.47, 1.40, 1.29), (2.56, 1.08, .69, .54, .45)
    st = {"dinf|unan|pool": r(.0018), "dinf|all|pool": r(.9)}
    fam = {}
    for K, o, n in zip(Ks, obs, n3):
        st |= {f"dk_obs|unan|pool|{K}": r(o / 100, o / 100 - .003, o / 100 + .003), f"dk_n3|unan|pool|{K}": r(n / 100),
               f"dk_n3c|unan|pool|{K}": r(.5), f"ddk_n3|unan|pool|{K}": r(.4), f"rk_n3|unan|pool|{K}": r(.3),
               f"dk_obs|all|pool|{K}": r(.2)}
        fam |= {f"lapse|unan|pool|{K}": .0018 + .001 / K, f"coin|unan|pool|{K}": .0256, f"logit|unan|pool|{K}": .7}
    P.kcurve(ax, st, ps, s="unan", k="pool", fam=fam)
    got = [[round(float(t), 2) for t in y] for _, y in _errbar_xy(ax)]
    assert got == [list(obs), list(n3)]
    xs = [[round(float(t), 2) for t in x] for x, _ in _errbar_xy(ax)]
    assert xs[0][0] < 1 < xs[1][0]                                       # 实测左偏、零点右偏
    c = [c for c in ax.containers if hasattr(c, "has_xerr")][0]
    seg = c[2][0].get_segments()[0]
    assert sorted(round(float(t[1]), 2) for t in seg) == [2.26, 2.86]    # 竖直误差棒（%）
    ys = {l.get_linestyle(): [round(float(t), 3) for t in l.get_ydata()] for l in ax.lines if l.get_linestyle() in ("--", ":", "-.")}
    assert ys[":"] == [2.56] * 5 and ys["--"][0] == pytest.approx(.28, abs=1e-3) and ys["-."][0] == pytest.approx(.18)
    assert P.KCURVE_KEYS["n3"] == "dk_n3|{s}|{k}|{K}"


def test_prompt_increment_own_two(ax, ps):
    st = {f"own_two|{p}|panel|{k}": r(v) for p, base in (("cot", .06), ("direct", .055), ("intent", .05))
          for k, v in zip(("M1", "M2", "M3", "M4"), (base, base, base, -.0005))}
    st |= {f"inc|{p}|panel|{k}": r(.9) for p in ("cot", "direct", "intent") for k in ("M1", "M2", "M3", "M4")}
    P.prompt_increment(ax, st, ps, kind="own_two")
    xs = [x for x, _ in _errbar_xy(ax)]
    assert np.allclose(xs[2], [5, 5, 5, -.05])


def test_operator_summary_fill_and_na(ps):
    cells = {col: {"M1": {"est": 1.0, "ci": [.5, 1.5]}, "M4": {"est": .1, "ci": [-.5, .7]}} for col, *_ in P.SUMMARY_COLS}
    cells["flip"]["M5"] = None
    for col, *_ in P.SUMMARY_COLS:
        cells[col].setdefault("M5", {"est": -2.0, "ci": [-3.0, -1.0]})
    fig, axs = plt.subplots(1, len(P.SUMMARY_COLS))
    P.operator_summary(axs, cells, ["M1", "M4", "M5"], ps, titles={c: c for c, *_ in P.SUMMARY_COLS})
    fills = [c[0].get_markerfacecolor() for c in axs[0].containers if hasattr(c, "has_xerr")]
    assert fills[1] == "white" and fills[0] != "white"                   # M4 区间含 0 → 空心
    assert [t.get_text() for t in axs[0].texts] == ["—"]                 # M5 不估计 flip
    plt.close(fig)


# ---------------------------------------------------------------- v1.1 附图 C2(d)(e) 人类锚点（140）
# 撰写者：develop agent（论文 v1.1）　时间：2026-10-21 22:45
def _anchor_shift(d_tau, d_dm):
    return {"human": {"tau": r(.86), "dmean": r(-.015), "sd": r(.5)},
            "judge": {"tau": r(.93), "dmean": r(-.055), "sd": r(.6)},
            "diff": {"tau": r(d_tau), "dmean": r(d_dm), "sd": r(.7)}}


def test_anchor_diff_reads_diff_key(ax, ps):
    """(d) 只取 shift.diff[key]：human / judge 的近名字段给不同值不应出现；合并实心、逐单元空心。"""
    blocks = [("合并", _anchor_shift(-.07, .04), True), ("单元 1", _anchor_shift(-.46, .05), False)]
    P.anchor_diff(ax, blocks, ps, key="tau")
    xs = [round(float(x[0]), 4) for x, _ in _errbar_xy(ax)]
    assert xs == [-.07, -.46]
    fills = [c[0].get_markerfacecolor() for c in ax.containers if hasattr(c, "has_xerr")]
    assert fills[0] != "white" and fills[1] == "white"
    with pytest.raises(ValueError):
        P.anchor_diff(ax, blocks, ps, key="flip")


def test_anchor_shift_three_rows_scaled(ax, ps):
    """(e) 人、judge、人 − judge 三行依次取 shift[who][dmean] ×100。"""
    P.anchor_shift(ax, _anchor_shift(-.07, .04), ps, key="dmean")
    assert [round(float(x[0]), 4) for x, _ in _errbar_xy(ax)] == [-1.5, -5.5, 4.0]


# ---------------------------------------------------------------- style.font_family（2026-10-22 develop agent（公开仓库导出））
def test_font_family_prefers_original_then_falls_back(monkeypatch):
    import style as ST
    monkeypatch.delenv("PAPER_CJK_FONT", raising=False)
    # 原机器：首选组可用 → 与改动前完全相同的列表（SVG 逐字节不变）
    assert ST.font_family({"Hiragino Sans GB", "Arial Unicode MS", "Noto Sans CJK SC"}) == \
        ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    # Linux：回退到第一个可用的 CJK 字体
    assert ST.font_family({"Noto Sans CJK SC", "WenQuanYi Zen Hei"}) == ["Noto Sans CJK SC", "DejaVu Sans"]
    assert ST.font_family(set()) == ["DejaVu Sans"]
    monkeypatch.setenv("PAPER_CJK_FONT", "SimHei")
    assert ST.font_family(set()) == ["SimHei", "DejaVu Sans"]
