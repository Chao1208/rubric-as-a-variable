"""`lib/grid.py` 的单测：面板名单只能有一处来源，这里把那一处钉死。

撰写者：主 session（Ducc）　时间：2026-09-25 16:04

这些测试防的是一类具体的回归：有人为了某次实验在 yaml 里改动标记或顺序，
导致论文里两个章节的数字出自不同面板。故断言到具体成员与顺序，而不只是个数。
"""
from __future__ import annotations

import pytest

from lib import grid


def test_both_panels_have_nine_members():
    """论文两个口径都是 9 个 judge —— v1.2 换血是等量替换，不是扩容。"""
    assert len(grid.panel("v1.2")) == 9
    assert len(grid.panel("v1.1")) == 9


def test_v12_excludes_circular_and_low_coverage_models():
    p = grid.panel("v1.2")
    assert "gpt-5.6-sol" not in p          # 起草了 442 条金标准判据
    assert "Gemini 3.7 Flash" not in p     # 做了候选判据预筛
    assert "MiniMax-M3" not in p           # 冻结集覆盖不全
    assert "gpt-6-astra" in p and "doubao-seed-2-1-pro-260628" in p


def test_v11_is_the_pre_replacement_panel():
    p = grid.panel("v1.1")
    assert "gpt-5.6-sol" in p and "Gemini 3.7 Flash" in p
    assert "gpt-6-astra" not in p and "doubao-seed-2-1-pro-260628" not in p


def test_reference_model_stays_first():
    """46 号脚本的交互项以首位模型为参照水平，顺序是接口的一部分。"""
    for v in grid.PANEL_VERSIONS:
        assert grid.panel(v)[0] == "claude-opus-5"


def test_two_panels_share_seven_models():
    """换血只动两个位置：交集应为 7 个，各自独有 2 个。"""
    a, b = set(grid.panel("v1.1")), set(grid.panel("v1.2"))
    assert len(a & b) == 7
    assert len(a - b) == len(b - a) == 2


def test_unknown_version_raises():
    with pytest.raises(ValueError):
        grid.panel("v9.9")


def test_grid_version_matches_default_panel():
    """yaml 声明的 grid_version 必须与本模块的默认面板一致，否则默认口径是旧的。"""
    assert grid.load_grid()["grid_version"] == "v1.2"
