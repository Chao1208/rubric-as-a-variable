"""`22_mutate.py` 的 F3.6 最小改动：--gateway-order 走 lib.gateway、--min-max-tokens 下限、永久性失败快速失败。

撰写者：develop agent（改写生成模型稳健性）　时间：2026-10-19 14:20

**零网络**：Gateways 用假 client 注入。缺省路径（AsyncOpenAI 客户端、无下限）行为不变也一并锁住。
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from lib import gateway as G

PATH = Path(__file__).resolve().parents[1] / "experiments/data_construction/22_mutate.py"
_spec = importlib.util.spec_from_file_location("mutate22", PATH)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


class _FakeCompletions:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    async def create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, BaseException):
            raise r
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r))])


def _gateways(replies):
    comp = _FakeCompletions(replies)
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    gw = G.Gateways([("primary", "https://p.invalid/v1", "K")],
                    client_factory=lambda u, k: client, verbose=False)
    return gw, comp


def test_gateway_route_applies_max_tokens_floor_and_temperature(monkeypatch):
    gw, comp = _gateways(['{"text": "x"}'])
    monkeypatch.setattr(M, "MIN_MAX_TOKENS", 16384)
    out = asyncio.run(M.complete(gw, "qwen3.8-max", asyncio.Semaphore(1), "p", 500))
    assert out == '{"text": "x"}'
    assert comp.calls[0]["max_tokens"] == 16384          # 500 被抬到下限
    assert comp.calls[0]["temperature"] == 0.7           # 与原管线同温度
    assert comp.calls[0]["model"] == "qwen3.8-max"


def test_floor_zero_keeps_legacy_max_tokens(monkeypatch):
    gw, comp = _gateways(['{"text": "x"}'])
    monkeypatch.setattr(M, "MIN_MAX_TOKENS", 0)
    asyncio.run(M.complete(gw, "m", asyncio.Semaphore(1), "p"))
    assert comp.calls[0]["max_tokens"] == 2000           # 缺省 = 原值


def test_permanent_error_drops_unit_without_three_retries(monkeypatch):
    # 内容过滤 → lib.gateway 抛 RefusedError → mutate_one 立即放弃，不再消耗第 2、3 次
    gw, comp = _gateways([RuntimeError("blocked by content_filter")] * 3)
    monkeypatch.setattr(M, "MIN_MAX_TOKENS", 16384)
    task = {"category": "c", "query": "q"}
    r = {"criterion_id": "zh_x_01_c01", "task_id": "zh_x_01", "family_id": "zh_x_01_c01",
         "text": "回答提到退款期限为 30 天", "polarity": "positive"}
    assert asyncio.run(M.mutate_one(gw, "m", asyncio.Semaphore(1), task, r, "M1")) is None
    assert len(comp.calls) == 1


def test_is_permanent_matches_lib_gateway():
    assert M._is_permanent(G.RefusedError("x"))
    assert M._is_permanent(G.PermanentError("x"))
    assert not M._is_permanent(ValueError("json"))


def test_successful_unit_row_unchanged_schema(monkeypatch):
    gw, _ = _gateways(['{"text": "回答提到退款期限为 30 天，并且说明了申请流程"}'])
    monkeypatch.setattr(M, "MIN_MAX_TOKENS", 16384)
    task = {"category": "c", "query": "q"}
    r = {"criterion_id": "zh_x_01_c01", "task_id": "zh_x_01", "family_id": "zh_x_01_c01",
         "text": "回答提到退款期限为 30 天", "polarity": "positive"}
    row = asyncio.run(M.mutate_one(gw, "m", asyncio.Semaphore(1), task, r, "M1"))
    assert set(row) == {"mutation_id", "criterion_id", "task_id", "family_id", "variant_type",
                        "text", "polarity", "gen_attempts"}
    assert row["mutation_id"] == "zh_x_01_c01_M1" and row["gen_attempts"] == 1


# ---- 44_gen_m0.py 的 --gateway-only（同一轮最小改动）
_spec44 = importlib.util.spec_from_file_location(
    "gen44", Path(__file__).resolve().parents[1] / "experiments/data_construction/44_gen_m0.py")
M44 = importlib.util.module_from_spec(_spec44)
_spec44.loader.exec_module(M44)


def test_44_gateway_only_filters_fallbacks():
    specs = [("primary", "u1", "k"), ("backup", "u2", "k"), ("env_primary", "u3", "k")]
    assert M44.select_gateways(specs, "primary", False) == specs          # 缺省 = 原行为
    assert M44.select_gateways(specs, "primary", True) == [("primary", "u1", "k")]
    assert M44.select_gateways(specs, "primary,backup", True) == specs[:2]
