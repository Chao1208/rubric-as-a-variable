"""`experiments/figures/export_paper_tables.py` 单测：导出表的格与 results/analysis json 字段一致。

撰写者：develop agent（论文 v0.10 压缩·paper_tables 子任务）　时间：2026-10-20 19:24

重点防"取错字段"：E1 共享偏差取面板平均键 etaJ（不是逐人键 eta）、共享占比取 Jshev（不是 Jshtot / Jshare）；
E1e / E1f 取 138 收敛求积版本；E2 末列取 136_n8 universe240 版本的 126。
另有离线小例（不依赖 results/）检验格式化函数。results/ 不入库，缺 json 时相关用例跳过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "experiments/figures"
if str(FIG) not in sys.path:
    sys.path.insert(0, str(FIG))
import export_paper_tables as X  # noqa: E402

A = REPO / "results/analysis"


def need(*names):
    return pytest.mark.skipif(not all((A / n).exists() for n in names), reason="results/analysis json 不在（results/ 不入库）")


def J(name):
    return json.load(open(A / name, encoding="utf-8"))


def test_format_helpers_hand_checked():
    r = {"est": -0.0276, "ci": [-0.0329, -0.0224]}
    assert X.ci(r, sign=True) == "-2.76 [-3.29, -2.24]"
    assert X.ci({"est": 0.0069, "ci": [0.0013, 0.013]}, sign=True) == "+0.69 [+0.13, +1.30]"
    assert X.iv(None) == "不可行" and X.iv([0.012, float("nan")]) == "不可行"
    assert X.iv([0.012, 0.0244]) == "[1.20, 2.44]"
    assert X.fmt(float("nan")) == "—"
    assert X.pct_ci({"est": 0.3705, "ci": [0.3104, 0.4292]}) == "37% [31%, 43%]"
    assert X.count(1911.0) == "1,911"


def test_markdown_and_csv_roundtrip(tmp_path):
    t = X.Table("T", "标题", ["a", "b|c"], [["x", "1 [0, 2]"]], "注", "来源")
    X.write_table(t, tmp_path)
    md = (tmp_path / "T.md").read_text(encoding="utf-8")
    assert md.splitlines()[0] == "**标题**" and "b\\|c" in md and "来源（results/analysis/）：来源" in md
    assert (tmp_path / "T.csv").read_text(encoding="utf-8").splitlines() == ["a,b|c", "x,\"1 [0, 2]\""]


@need("100_four_layer_g1g8.json")
def test_e1_gold_shared_bias_matches_100_json():
    X.clear_cache()
    S = J("100_four_layer_g1g8.json")["stats"]
    t = X.table_e1()
    gold = t.rows[0]
    assert gold[0] == "金标准"
    e = S["etaJ|gold"]
    assert gold[4] == f"{e['est'] * 100:.2f} [{e['ci'][0] * 100:.2f}, {e['ci'][1] * 100:.2f}]"
    assert gold[6].startswith(f"{S['Jshev|gold']['est'] * 100:.0f}%")       # 共享占比取 Jshev
    assert gold[1] == f"{J('100_four_layer_g1g8.json')['n']['J_items']['gold']:,}"


@need("138_majority_kcurve_null3.json")
def test_e1e_e1f_cells_match_138_json():
    X.clear_cache()
    S = J("138_majority_kcurve_null3.json")["stats"]
    e = X.table_e1e()
    row = next(r for r in e.rows if r[0] == "人类全票项：金标准")
    el = S["elim_obs|unan|gold"]
    assert row[4] == f"{el['est'] * 100:.1f} [{el['ci'][0] * 100:.1f}, {el['ci'][1] * 100:.1f}]"
    assert row[6] == f"{S['elim_n3|unan|gold']['est'] * 100:.1f}"
    f = X.table_e1f()
    pool = next(r for r in f.rows if r[0] == "全部版本合并" and r[1] == f"{int(S['n|unan|pool']['est']):,}")
    assert pool[2] == " / ".join(f"{S[f'dk_obs|unan|pool|{K}']['est'] * 100:.2f}" for K in (1, 3, 5, 7, 9))


@need("136_n8/126_review_invariance_jitter__universe240.json", "102_judge_instability.json")
def test_e2_last_column_reads_universe240_126():
    X.clear_cache()
    d = J("136_n8/126_review_invariance_jitter__universe240.json")
    r = d["stats"]["r5c_two|M1"]
    m1 = X.table_e2().rows[1]
    assert m1[0] == "M1 复合化"
    assert m1[6] == (f"{r['est'] * 100:+.2f} [{r['ci'][0] * 100:+.2f}, {r['ci'][1] * 100:+.2f}]"
                     f"（{d['n']['r5_rep']['M1']['unit']}）")


@pytest.mark.skipif(not A.exists(), reason="results/analysis 不在")
def test_all_tables_build_rectangular():
    X.clear_cache()
    for t in X.build():
        assert t.rows and all(len(r) == len(t.header) for r in t.rows), t.name


def test_sharp_cell_hand_checked():
    """v1.0（develop agent（论文 v1.0 改稿）2026-10-20 23:58）：确界格两端显示相同只写一个数，否则写区间；nan / None 为不可行。"""
    assert X.sharp([0.6487, 0.64867]) == "64.9"
    assert X.sharp([0.124, 0.131]) == "12.4–13.1"
    assert X.sharp([1.9575, 1.95753], 2, 1) == "1.96"
    assert X.sharp(None) == "不可行" and X.sharp([float("nan"), 0.1]) == "不可行"


def test_e1g_reads_elim_not_near_named_fields(monkeypatch):
    """近名字段给不同值：E1g 的消除比例只能取 elim|inf/sup，同错倍数取 ratio|*，再降取 drop|*.primal（不是 lo/hi）。"""
    box = lambda lo, hi: {"lo": lo, "hi": hi, "status": "optimal"}
    b = {"elim|inf": [0.649, 0.649], "elim|sup": [0.840, 0.840], "ratio|inf": [1.96, 1.96], "ratio|sup": [3.14, 3.14],
         "D9|inf": box(0.0041, 0.0041), "D9|sup": box(0.0090, 0.0090), "D5|inf": box(0.111, 0.111),
         "drop|inf": {"lo": -0.78, "hi": 0.0091, "primal": 0.0091}, "drop|sup": {"lo": 0.219, "hi": 0.55, "primal": 0.219},
         "drop|outer": [-0.9, 0.9], "co|inf": box(0.77, 0.77)}
    inf_c = {k: {"lo": float("nan"), "hi": float("nan"), "status": "infeasible"} for k in ("D9|inf", "drop|inf")}
    fake = {"meta": {"main_grid": "g2", "n_segments": {"g2": 748}},
            "bounds": {"g2|A": b, "g2|B": b, "g2|C": inf_c, "g2|D": b, "g1|A": {**b, "elim|inf": [0.11, 0.11]}},
            "data": {"elim_obs": {"est": 0.497}}, "feasible_z1": {"min": [0.1458, 0.1458], "max": [0.1922, 0.1922]}}
    monkeypatch.setattr(X, "load", lambda name, base=None: fake)
    t = X.table_e1g()
    a = t.rows[0]
    assert a[2] == "64.9 / 84.0" and a[3] == "1.96 / 3.14" and a[4] == "[0.41, 0.90]"
    assert a[5] == "≤ 0.9 / ≥ 21.9" and a[6] == "是"
    assert t.rows[2][2:] == ["不可行"] * 5
    assert "[14.58, 19.22]" in t.caption


@need("141_shape_free_null_bounds.json")
def test_e1g_cells_match_141_json():
    X.clear_cache()
    D = J("141_shape_free_null_bounds.json")
    b = D["bounds"]["g2|A"]
    a = X.table_e1g().rows[0]
    assert a[2].split(" / ")[0] == f"{min(b['elim|inf']) * 100:.1f}"
    assert a[3].split(" / ")[0] == f"{min(b['ratio|inf']):.2f}"


# ---------------------------------------------------------------- v1.1 E6 人类锚点（140）
# 撰写者：develop agent（论文 v1.1）　时间：2026-10-21 22:45
def _blk(tau_d, dm_d, pool=None, n_in=20, n=20):
    r = lambda e: {"est": e, "ci": [e - .01, e + .01]}
    sh = {w: {"tau": r(t), "sd": r(.01), "dmean": r(dm), "flip": r(.9), "maxshift": r(9.)}
          for w, t, dm in (("human", .8, -.01), ("judge", .9, -.05), ("diff", tau_d, dm_d))}
    b = {"n_tasks_in": n_in, "n_tasks": n, "shift": sh,
         "perm": {w: {"tau": {"p": .5}, "sd": {"p": .01}} for w in ("human", "judge")},
         "agree": {"gold": {"tau": r(.7)}, "M1": {"tau": r(.6)}}}
    if pool is not None:
        b["pool"] = {"pool": r(pool), "shift": r(-.99)}
    return b


def test_e6_reads_diff_and_pool_not_near_named_fields(monkeypatch):
    """近名字段给不同值：Δτ 取 shift.diff.tau（不是 human / judge），池效应取 pool.pool（不是 pool.shift），p 取 tau.p（不是 sd.p）。"""
    fake = {"meta": {"closed_units": ["A+B"], "models": list("abcdefgh"), "groups": list("AB")}, "n": {"votes_unique": 5050},
            "pooled": _blk(-.07, .04, n_in=60, n=58), "main": {"A+B": _blk(-.46, .05, pool=.015)}}
    monkeypatch.setattr(X, "load", lambda name, base=None: fake)
    t = X.table_e6()
    p, u = t.rows
    assert p[1] == "60 / 58" and p[4] == "-0.07 [-0.08, -0.06]" and p[5] == "0.500" and p[-1] == "—"
    assert p[12] == "+4.0 [+3.0, +5.0]" and p[10] == "-1.0 [-2.0, +0.0]"
    assert u[4] == "-0.46 [-0.47, -0.45]" and u[-1] == "+1.5 [+0.5, +2.5]"
    assert "5,050 票" in t.title and "0.70 [0.69, 0.71]" in t.caption


@need("140_rank_anchor_human.json")
def test_e6_cells_match_140_json():
    X.clear_cache()
    D = J("140_rank_anchor_human.json")
    rows = X.table_e6().rows
    assert len(rows) == 1 + len(D["meta"]["closed_units"])
    assert rows[0][4].split(" ")[0] == f"{D['pooled']['shift']['diff']['tau']['est']:+.2f}"
    assert rows[0][12].split(" ")[0] == f"{D['pooled']['shift']['diff']['dmean']['est'] * 100:+.1f}"
