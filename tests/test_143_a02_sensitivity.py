"""143_stability_a02_sensitivity 的纯函数单测（不读项目数据）。

撰写者：develop agent（稳定性臂 a02 敏感性）　时间：2026-10-21 19:10
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_sp = importlib.util.spec_from_file_location("m143", REPO / "experiments/analysis/143_stability_a02_sensitivity.py")
m143 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(m143)


def test_fieller_contains_three_types():
    assert m143.fieller_contains({"type": "bounded", "lo": 1.16, "hi": 2.89}, 1.0) is False
    assert m143.fieller_contains({"type": "bounded", "lo": 0.74, "hi": 1.70}, 1.0) is True
    assert m143.fieller_contains({"type": "bounded", "lo": 1.0, "hi": 2.0}, 1.0) is True        # 端点算含
    u = {"type": "union", "lo": -0.5, "hi": 1.4}                                                 # (−∞, −0.5] ∪ [1.4, ∞)
    assert m143.fieller_contains(u, 1.0) is False and m143.fieller_contains(u, 2.0) is True
    assert m143.fieller_contains({"type": "whole", "lo": None, "hi": None}, 1.0) is True


def test_sig_null_and_missing():
    assert m143._sig({"est": 0.1, "ci": [0.01, 0.2]}, 0.0) is True
    assert m143._sig({"est": 0.1, "ci": [-0.01, 0.2]}, 0.0) is False
    assert m143._sig({"est": 2.5, "ci": [1.9, 3.3]}, 1.0) is True                               # 倍数：不含 1
    assert m143._sig({"est": 2.5, "ci": [None, 3.3]}, 0.0) is None
    assert m143._sig(None, 0.0) is None


def test_strip_volatile_nested():
    o = {"meta": {"generated_at": "x", "runtime_sec": 1, "B": 2000}, "n": [{"runtime_sec": 2, "k": 1}]}
    assert m143.strip_volatile(o) == {"meta": {"B": 2000}, "n": [{"k": 1}]}


def test_variants_definition():
    assert m143.VARIANTS["main"] == []
    assert m143.VARIANTS["a"] == [("a02", 4)]
    assert m143.VARIANTS["b"] == [("a02", w) for w in (1, 2, 3, 4)]
