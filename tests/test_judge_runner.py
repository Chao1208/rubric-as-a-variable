"""`experiments/judge_runner/runner.py` 的离线单测（F3.5 判定提示稳健性臂新增的三处改动）。

撰写者：develop agent（判定提示稳健性）　时间：2026-10-16 11:48

覆盖：
  1. `--prompt-version` 覆盖 config 的 prompt_version：缓存键随之变化，缺省时行为不变；
  2. 服务方固定拒答（DeepSeek-V4-Flash "抱歉，没有找到相关的结果。"）→ refused 终态、只调 1 次；
  3. `verify(..., fail_on={"error"})`：error 记录不再被当作完成；
  4. P1 / P2 提示与底本 P0 的正文只差一行，占位符齐全。
**零网络**：网关用本地假对象。
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("judge_runner", REPO / "experiments/judge_runner/runner.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

ITEM = {"item_id": "zh_x_01_c01__strong", "query": "Q", "response": "A", "criterion": "C"}
MCONF = {"id": "DeepSeek-V4-Flash", "family": "deepseek", "max_tokens": 8000, "concurrency": 1}


class FakeGW:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def chat(self, model, prompt, temperature, max_tokens, slot=0):
        self.calls += 1
        return self.replies.pop(0), {"prompt_tokens": 1, "completion_tokens": 5}


def _run_job(gw):
    out = []

    class F:
        def write(self, s): out.append(json.loads(s))
        def flush(self): pass

    async def go():
        slots: asyncio.Queue = asyncio.Queue()
        slots.put_nowait(0)
        meta = {"prompt_version": "percriterion_cot_zh_v1", "grid_version": "t",
                "template": "{query}{response}{criterion}"}
        await R.run_job(gw, slots, MCONF, ITEM, 0, 0.0, meta, F(), asyncio.Lock(), {"_total": 1})
    asyncio.run(go())
    return out[0]


# ------------------------------------------------------------- 固定拒答
def test_canned_refusal_exact_only():
    assert R.is_canned_refusal("抱歉，没有找到相关的结果。")
    assert R.is_canned_refusal("  <think>x</think>\n抱歉，没有找到相关的结果。\n")
    assert not R.is_canned_refusal('抱歉，没有找到相关的结果。\n{"verdict": "MET", "evidence": "e"}')
    assert not R.is_canned_refusal("")


def test_canned_refusal_is_terminal_refused_single_call():
    gw = FakeGW(["抱歉，没有找到相关的结果。"])
    rec = _run_job(gw)
    assert rec["status"] == "refused" and rec["error"] == "canned_refusal"
    assert gw.calls == 1                       # 不做解析重试
    assert rec["verdict"] is None


def test_unparsable_still_invalid_after_one_retry():
    gw = FakeGW(["胡言乱语", "还是胡言乱语"])
    rec = _run_job(gw)
    assert rec["status"] == "invalid" and gw.calls == 2   # 既有语义不变


def test_ok_unchanged():
    rec = _run_job(FakeGW(['分析……\n{"verdict": "UNMET", "evidence": "没提"}']))
    assert rec["status"] == "ok" and rec["verdict"] == "UNMET"


# ------------------------------------------------------------- verify / --prompt-version
def _write(tmp_path, model, prompt_ver, status, sample_idx=0):
    d = tmp_path / R.model_slug(model)
    d.mkdir(parents=True, exist_ok=True)
    key = R.cache_key(model, prompt_ver, ITEM["item_id"], sample_idx)
    with open(d / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "status": status}) + "\n")


def test_verify_fail_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    _write(tmp_path, MCONF["id"], "p", "error")
    assert R.verify([MCONF], [ITEM], 1, "p")                        # 缺省：只看缺键
    assert not R.verify([MCONF], [ITEM], 1, "p", fail_on={"error"})
    _write(tmp_path, MCONF["id"], "p", "ok")                        # redo 后最新为 ok
    assert R.verify([MCONF], [ITEM], 1, "p", fail_on={"error"})


def test_refused_counts_as_done_under_fail_on(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    _write(tmp_path, MCONF["id"], "p", "refused")
    assert R.verify([MCONF], [ITEM], 1, "p", fail_on={"error"})     # 永久缺失不阻塞完成


def _main(argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner.py", *argv])
    with pytest.raises(SystemExit) as e:
        R.main()
    return e.value.code


def test_prompt_version_override_changes_key(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(R, "load_env", lambda p: None)
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(ITEM, ensure_ascii=False) + "\n", encoding="utf-8")
    _write(tmp_path, MCONF["id"], "percriterion_direct_zh_v1", "ok")
    base = ["--items", str(items), "--models", MCONF["id"], "--verify-only"]
    assert _main(base + ["--prompt-version", "percriterion_direct_zh_v1"], monkeypatch) == 0
    assert _main(base, monkeypatch) == 1                              # 缺省仍是 config 的 cot 版本
    assert _main(base + ["--prompt-version", "percriterion_intent_zh_v1"], monkeypatch) == 1


# ------------------------------------------------------------- 提示文件
@pytest.mark.parametrize("ver", ["percriterion_direct_zh_v1", "percriterion_intent_zh_v1"])
def test_ablation_prompts_differ_from_base_by_one_line(ver):
    base = R.load_prompt_template("percriterion_cot_zh_v1").splitlines()
    new = R.load_prompt_template(ver).splitlines()          # 自带占位符断言
    assert len(base) == len(new)
    diff = [i for i, (a, b) in enumerate(zip(base, new)) if a != b]
    assert len(diff) == 1
    assert '{"verdict": "MET" 或 "UNMET" 或 "CANNOT_ASSESS"' in new[-1]   # JSON 格式不变


def test_intent_prompt_is_generic():
    body = R.load_prompt_template("percriterion_intent_zh_v1")
    for w in ("复合", "自包含", "粗粒", "主观", "负向", "M1", "M5"):
        assert w not in body
