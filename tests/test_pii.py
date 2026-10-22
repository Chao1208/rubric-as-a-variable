"""lib/pii.py 单测（只用虚构名字）。

撰写者：develop agent（匿名化）　时间：2026-10-12 15:50
"""
import json
import urllib.parse

from lib.pii import NameMatcher, encodings, group_codes, is_candidate, names_from_user_info, split_names


def test_group_codes_sorted_and_stable():
    m = group_codes(["丙", "甲", "乙", "甲"], "G3")
    assert m == {"丙": "G3-A1", "乙": "G3-A2", "甲": "G3-A3"}          # 按 Unicode 排序编号
    assert group_codes([], "P") == {}


def test_group_codes_matches_53_anon_codes_definition():
    # 53.anon_codes 的定义：sorted(set(names)) 依次编号
    names = ["zz", "aa", "mm"]
    assert group_codes(names, "G8") == {n: f"G8-A{i + 1}" for i, n in enumerate(sorted(names))}


def test_split_and_user_info():
    assert split_names("甲甲、 乙乙 、") == ["甲甲", "乙乙"]
    assert split_names(None) == []
    raw = json.dumps([{"passport_name": "甲甲", "uuap_name": "jiajia01", "id": 3}])
    assert sorted(names_from_user_info(raw)) == ["jiajia01", "甲甲"]
    assert names_from_user_info("not json") == []


def test_is_candidate_excludes_codes_and_short():
    for s in ["G3-A2", "G8-R1", "P-A4", "a07", "r12", "s05", "aXX", "x", "123", "None"]:
        assert not is_candidate(s), s
    assert is_candidate("甲甲") and is_candidate("jiajia01")


def test_encodings_cover_json_escape_and_url():
    f = encodings("甲乙")
    assert json.dumps("甲乙")[1:-1] in f                      # \\u7532\\u4e59
    assert urllib.parse.quote("甲乙") in f
    assert encodings("abc12") == ["abc12"]


def test_count_all_forms_and_ascii_word_boundary():
    m = NameMatcher(["甲乙丙", "jiajia01"])
    text = ("甲乙丙 说" + json.dumps({"n": "甲乙丙"}, ensure_ascii=True)
            + urllib.parse.quote("甲乙丙") + " JiaJia01 xjiajia01 jiajia012")
    assert m.count(text) == 4                                  # 原文 + 转义 + URL + 大小写不敏感词
    assert m.count("毫无关系") == 0


def test_longest_name_wins():
    m = NameMatcher(["张三", "张三丰"], codes={"张三": "G1-A1", "张三丰": "G1-A2"})
    assert m.count("张三丰来了") == 1
    assert m.replace("张三丰和张三") == "G1-A2和G1-A1"


def test_replace_fallback_and_escaped_form():
    m = NameMatcher(["甲乙丙"], codes={})
    assert m.replace("x甲乙丙y") == "x[匿名]y"
    m2 = NameMatcher(["甲乙丙"], codes={"甲乙丙": "G2-A3"})
    esc = json.dumps("甲乙丙")[1:-1]
    assert m2.replace(f"a{esc}b") == "aG2-A3b"


def test_empty_matcher():
    m = NameMatcher([])
    assert len(m) == 0 and m.count("任何文本") == 0 and m.replace("t") == "t"
