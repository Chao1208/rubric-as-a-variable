"""`lib.package` 单元测试。撰写者：develop agent（线 B 人类锚点）　时间：2026-10-12 14:55

全部离线。与 91（G9/G10）原实现的等价性测试依赖项目内数据文件，缺失时跳过。
"""
from __future__ import annotations

import importlib.util
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from lib import package as pkg

REPO = Path(__file__).resolve().parents[1]
B91 = REPO / "experiments/data_construction/91_build_g9g10_package.py"


def _load_91():
    if not B91.exists():                      # 公开仓库不含 91（派发脚本读外层标注包）→ 等价性测试跳过
        pytest.skip("91_build_g9g10_package.py 不在本仓库")
    spec = importlib.util.spec_from_file_location("b91", B91)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ----------------------------------------------------- stratified_round_robin
def test_round_robin_hand_case():
    # 两层：a 层 3 个、b 层 3 个，k=3 → 每层每份 1 个；offset 在层间累进
    strata = {"a": ["x1", "x2", "x3"], "b": ["y1", "y2", "y3"]}
    out = pkg.stratified_round_robin(strata, ["T1", "T2", "T3"], random.Random(0))
    assert set(out) == {"x1", "x2", "x3", "y1", "y2", "y3"}
    for layer in strata.values():
        assert sorted(out[x] for x in layer) == ["T1", "T2", "T3"]


def test_round_robin_balanced_with_remainders():
    rng = random.Random(7)
    strata = {c: [f"{c}{i}" for i in range(n)] for c, n in zip("abcdef", (7, 5, 4, 9, 1, 2))}
    out = pkg.stratified_round_robin(strata, ["T1", "T2", "T3", "T4"], rng)
    tot = Counter(out.values())
    assert max(tot.values()) - min(tot.values()) <= 1
    for c, xs in strata.items():
        per = Counter(out[x] for x in xs)
        assert max(per.values()) - (min(per.values()) if len(per) == 4 else 0) <= 1


def test_round_robin_deterministic_and_input_order_free():
    s1 = {"b": ["q", "p"], "a": ["z", "y", "x"]}
    s2 = {"a": ["x", "y", "z"], "b": ["p", "q"]}
    assert (pkg.stratified_round_robin(s1, ["A", "B"], random.Random(3))
            == pkg.stratified_round_robin(s2, ["A", "B"], random.Random(3)))


def test_round_robin_rejects_duplicates_and_empty_labels():
    with pytest.raises(ValueError):
        pkg.stratified_round_robin({"a": ["x"], "b": ["x"]}, ["A", "B"], random.Random(0))
    with pytest.raises(ValueError):
        pkg.stratified_round_robin({"a": ["x"]}, [], random.Random(0))


def test_round_robin_equals_91_split_families():
    b91 = _load_91()
    rng = random.Random(11)
    units = {}
    for i in range(57):
        f = f"zh_{rng.choice(['factqa', 'summ', 'reason'])}_{i:02d}_c01"
        for s in rng.choice([["strong"], ["weak"], ["strong", "weak"]]):
            units[(f, s)] = {"category": f.split("_")[1]}
    want = b91.split_families(units)
    fam_str, fam_cat = {}, {}
    for (f, s), u in units.items():
        fam_str.setdefault(f, set()).add(s)
        fam_cat[f] = u["category"]
    strata = {}
    for f in sorted(fam_str):
        strata.setdefault((fam_cat[f], "+".join(sorted(fam_str[f]))), []).append(f)
    got = pkg.stratified_round_robin(strata, ("F1", "F2"), random.Random(b91.SEED))
    assert got == want


# ------------------------------------------------------------- pick_probes
def test_pick_probes_hand_case():
    pool = [f"p{i}" for i in range(10)]
    core, rot = pkg.pick_probes(pool, ["p3", "zz", "p1"], {"p9": 5, "p8": 4}, ["A", "B"],
                                n_qc=4, n_core=3, rng=random.Random(0))
    # 优先核心按序取池内的 p3、p1；第三个按使用组数取最高的 p9
    assert core == ["p1", "p3", "p9"]
    assert len(rot["A"]) == len(rot["B"]) == 1 and rot["A"] != rot["B"]
    assert not (set(rot["A"] + rot["B"]) & set(core))


def test_pick_probes_pool_too_small():
    with pytest.raises(ValueError):
        pkg.pick_probes(["a", "b"], [], {}, ["A", "B"], n_qc=2, n_core=1, rng=random.Random(0))


def test_pick_probes_equals_91():
    b91 = _load_91()
    if not (b91.QC_GOLD.exists() and b91.KEY49.exists()):
        pytest.skip("G 组质检金标 / 49 包分配表不在本机")
    key = [json.loads(l) for l in open(b91.KEY49, encoding="utf-8")]
    stab = {k["family_id"] for k in key if k["condition"] != "QC"}
    core91, rot91, gold = b91.pick_probes(stab)
    from lib import ids
    pool = [i for i in gold if i not in b91.QC_EXCLUDED and ids.family_id_of(i) not in stab]
    v2 = json.loads(b91.QC_ASSIGN_V2.read_text(encoding="utf-8"))["core_items"]
    used = Counter()
    for g in json.loads(b91.G_MANIFEST.read_text(encoding="utf-8"))["batch4k_20260907"]["groups"]:
        used.update(g["qc_items"])
    core, rot = pkg.pick_probes(pool, v2, used, ["G9", "G10"], n_qc=b91.N_QC, n_core=b91.N_CORE,
                                rng=random.Random(b91.SEED + 1))
    assert core == core91 and rot == rot91


# ------------------------------------------------- 配对分组计划与前缀完整性
PARTS6 = [f"T{i}" for i in range(1, 7)]
GROUPS6 = [f"G{i}" for i in range(11, 17)]


def test_paired_group_plan_hand_case():
    plan = pkg.paired_group_plan(PARTS6, GROUPS6)
    assert plan == {"G11": {"gold": "T1", "M1": "T2"}, "G12": {"gold": "T2", "M1": "T1"},
                    "G13": {"gold": "T3", "M1": "T4"}, "G14": {"gold": "T4", "M1": "T3"},
                    "G15": {"gold": "T5", "M1": "T6"}, "G16": {"gold": "T6", "M1": "T5"}}


def test_paired_group_plan_pairs_are_closed_and_swapped():
    """每对内部：两组覆盖的份集合相同，且同一份的 gold 与 M1 分落两组。"""
    plan = pkg.paired_group_plan(PARTS6, GROUPS6)
    for a, b in zip(GROUPS6[0::2], GROUPS6[1::2]):
        assert set(plan[a].values()) == set(plan[b].values())
        assert plan[a]["gold"] == plan[b]["M1"] and plan[a]["M1"] == plan[b]["gold"]
    # 每个 (份, 版本) 恰属一组；全部份都被覆盖
    loc = {}
    for g, p in plan.items():
        for v, part in p.items():
            assert (part, v) not in loc
            loc[(part, v)] = g
    assert len(loc) == 2 * len(PARTS6)


def test_paired_group_plan_rejects_bad_shapes():
    with pytest.raises(ValueError):
        pkg.paired_group_plan(PARTS6[:5], GROUPS6)          # 份数 ≠ 组数
    with pytest.raises(ValueError):
        pkg.paired_group_plan(PARTS6[:3], GROUPS6[:3])      # 奇数份
    with pytest.raises(ValueError):
        pkg.paired_group_plan([], [])                       # 空
    with pytest.raises(ValueError):
        pkg.paired_group_plan(["T1", "T1"], GROUPS6[:2])    # 份重复


def test_pair_prefix_completeness_even_stops_lose_nothing():
    plan = pkg.paired_group_plan(PARTS6, GROUPS6)
    done = pkg.pair_prefix_completeness(plan, GROUPS6)
    assert done[0] == [] and done[2] == ["T1", "T2"]
    assert done[4] == ["T1", "T2", "T3", "T4"] and done[6] == PARTS6
    for n in range(len(GROUPS6) + 1):            # 偶数停点 n 份齐；奇数停点 n-1 份齐
        assert len(done[n]) == (n if n % 2 == 0 else n - 1)


def test_pair_prefix_completeness_cyclic_wastes_a_part():
    """旧环形设计：做完 4 组只有 3 份齐（浪费 25%），做完 2 组只有 1 份。"""
    plan = pkg.cyclic_group_plan(PARTS6, GROUPS6)
    done = pkg.pair_prefix_completeness(plan, GROUPS6)
    assert [len(done[n]) for n in range(7)] == [0, 0, 1, 2, 3, 4, 6]
    assert done[4] == ["T2", "T3", "T4"]


def test_pair_prefix_completeness_two_parts_degenerate():
    """k=2 时配对与环形一致（G9/G10 的交叉区组）。"""
    p2 = pkg.paired_group_plan(["F1", "F2"], ["G9", "G10"])
    c2 = pkg.cyclic_group_plan(["F1", "F2"], ["G9", "G10"])
    assert p2 == c2
    assert pkg.pair_prefix_completeness(p2, ["G9", "G10"]) == {0: [], 1: [], 2: ["F1", "F2"]}


# --------------------------------------------------------------- opaque_id
def test_opaque_id_known_value_and_salt():
    import hashlib
    want = "ra" + hashlib.sha256(b"s|zh_x_01_c01__kimi-k2.5").hexdigest()[:12]
    assert pkg.opaque_id("zh_x_01_c01__kimi-k2.5", salt="s", prefix="ra") == want
    assert pkg.opaque_id("a", salt="s1") != pkg.opaque_id("a", salt="s2")
    assert len(pkg.opaque_id("a", salt="s", n_hex=8)) == 8
    with pytest.raises(ValueError):
        pkg.opaque_id("", salt="s")


# ------------------------------------------------------- scan_self_identity
@pytest.mark.parametrize("text,tier", [
    ("你好！我是Claude，由Anthropic开发的AI助手。", "self_named"),
    ("我是豆包，很高兴为你服务", "self_named"),
    ("作为 Kimi，我建议……", "self_named"),
    ("I'm ChatGPT, a large language model.", "self_named"),
    ("这是由 OpenAI 训练的语言模型给出的回答", "self_named"),
    ("作为AI助手，我没有真实感受", "self_generic"),
    ("比如字节跳动的 OKR 按季度迭代", "name_only"),
    ("今天天气不错，适合跑步。", "none"),
    ("He googled it and found nothing.", "none"),    # Google 不在词中间误命中
])
def test_identity_tiers(text, tier):
    assert pkg.identity_tier(pkg.scan_self_identity(text)) == tier


def test_identity_name_in_query_is_not_name_only():
    sc = pkg.scan_self_identity("GPT 系列模型的发展历程如下……", query="介绍一下 GPT 的发展")
    assert sc["names_in_query"] == ["gpt"]
    assert pkg.identity_tier(sc) == "none"


# ------------------------------------------------------------ length_summary
def test_length_summary_hand_case():
    s = pkg.length_summary([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert s["n"] == 10 and s["sum"] == 55 and s["median"] == 5.5 and s["max"] == 10
    assert s["p90"] == pytest.approx(9.1)              # numpy.percentile([1..10], 90) = 9.1
    assert pkg.length_summary([]) == {"n": 0, "sum": 0, "mean": 0.0, "median": 0.0,
                                      "p90": 0.0, "max": 0}
    assert pkg.length_summary([42])["p90"] == 42.0


# ------------------------------------------------------- split_anchor_models
# 撰写者：develop agent（线 B 人类锚点·去除改写作者）　时间：2026-10-13 20:55
def test_split_anchor_models_hand_case():
    ms = [{"id": "a"}, {"id": "b", "exclude_from_anchor": True},
          {"id": "c", "exclude_from_anchor": False}, {"id": "d"}]
    assert pkg.split_anchor_models(ms) == (["a", "c", "d"], ["b"])     # 保持清单顺序
    assert pkg.split_anchor_models([{"id": "x"}]) == (["x"], [])       # 无字段 → 全保留


@pytest.mark.parametrize("ms", [
    [{"id": "a", "exclude_from_anchor": "true"}, {"id": "b"}],        # 字符串不是 bool → 拒收
    [{"id": "a"}, {"id": "a"}],                                        # id 重复
    [{"id": "a", "exclude_from_anchor": True}],                        # 全部被排除
])
def test_split_anchor_models_rejects(ms):
    with pytest.raises(ValueError):
        pkg.split_anchor_models(ms)


def test_policy_yaml_excludes_rubric_author():
    """policy_models.yaml：判据改写生成模型 gpt-5.2 被排出锚点名单，其余 8 个保留。"""
    import yaml
    cfg = yaml.safe_load((REPO / "experiments/data_construction/policy_models.yaml").read_text(encoding="utf-8"))
    keep, drop = pkg.split_anchor_models(cfg["models"])
    assert drop == ["gpt-5.2"] and len(keep) == 8 and len(cfg["models"]) == 9
