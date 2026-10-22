#!/usr/bin/env python3
"""Generate the 2-response set per task (Spec 02 §3).

Per task: one strong-tier response (flagship model) + one weak-tier response
(small open-weights model, thinking disabled), temperature 0.7, one sample
each. The tier gap is what guarantees criteria get both True and False
judgments (no ceiling effect); pilot annotation will verify pass rates land
in 10-90% and the weak tier gets rebalanced if not.

Refusals/empty replies are resampled once; a task whose resample also fails
is written with "GEN_FAILED" text and reported at the end for author
decision (spec says swap the task; the pool is frozen, so that is an
author call, not an automatic one).

Model/version/params/timestamp are recorded per response for reproducibility.

Usage:
    python 16_gen_responses.py --tasks ../../data/tasks.jsonl \
        --out ../../data/responses.jsonl
"""

import argparse
import asyncio
import datetime
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

# Tier update 2026-07-30 (author decision): both tiers pinned to the newest
# release of their class at generation time -- reviewers read stale model
# versions as a dated paper. Strong stays a flagship (on the secondary
# gateway), weak stays a small open MoE with thinking disabled so the
# quality gap that powers True/False variance is preserved.
TIERS = {
    "strong": {"model": "claude-opus-5", "gateway": "secondary", "extra": {}},
    # ~3B active params ~= 7B-dense capability; thinking disabled so the tier
    # stays weak (thinking mode spends ~1k reasoning tokens even on trivial
    # asks and lifts quality above tier target).
    "weak": {"model": "qwen3.6-35b-a3b", "gateway": "primary",
             "extra": {"enable_thinking": False}},
}
TEMPERATURE = 0.7
MAX_TOKENS = 12000

# A refusal is short and OPENS with the apology; responses that merely contain
# 抱歉 (polite-tone rewrites, emotional support) must not be flagged --
# zh_ifollow_13 asks to polish a customer message that itself says 抱歉.
REFUSAL = re.compile(r"抱歉|无法(协助|帮助|提供|完成)|不能(协助|帮助|提供)|"
                     r"I('m| am) sorry|I can(no|')t", re.IGNORECASE)


def is_bad(text: str) -> bool:
    t = (text or "").strip()
    return len(t) < 10 or (len(t) < 200 and bool(REFUSAL.search(t[:20])))


async def gen_one(clients, sem, task, tier):
    cfg = TIERS[tier]
    client = clients[cfg["gateway"]]
    rec = {
        "response_id": f"{task['task_id']}_{tier}",
        "task_id": task["task_id"],
        "model": cfg["model"],
        "tier": tier,
        "params": {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                   **cfg["extra"]},
    }
    async with sem:
        for attempt in (1, 2):
            try:
                # Streamed: multi-thousand-token generations (exam papers,
                # 3000-char essays) exceed the gateway's non-streaming
                # timeout and 504; streaming keeps the connection alive.
                stream = await client.chat.completions.create(
                    model=cfg["model"],
                    messages=[{"role": "user", "content": task["query"]}],
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    extra_body=cfg["extra"] or None,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                parts, finish, ctokens = [], None, None
                async for chunk in stream:
                    if chunk.choices:
                        parts.append(chunk.choices[0].delta.content or "")
                        finish = chunk.choices[0].finish_reason or finish
                    if chunk.usage:
                        ctokens = chunk.usage.completion_tokens
                text = "".join(parts).strip()
                if not is_bad(text):
                    return {**rec, "text": text,
                            "finish_reason": finish,
                            "completion_tokens": ctokens,
                            "gen_attempts": attempt,
                            "ts": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")}
                err = f"refusal/empty: {text[:80]!r}"
            except Exception as e:  # noqa: BLE001 -- transient API errors count as a failed attempt
                err = f"{type(e).__name__}: {e}"
    return {**rec, "text": "GEN_FAILED", "error": err, "gen_attempts": 2,
            "ts": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    clients = {
        "primary": AsyncOpenAI(),
        "secondary": AsyncOpenAI(
            base_url=os.environ["SECONDARY_OPENAI_BASE_URL"],
            api_key=os.environ["SECONDARY_OPENAI_API_KEY"]),
    }

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    done = set()
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            if r["text"] != "GEN_FAILED":
                done.add(r["response_id"])

    todo = [(t, tier) for t in tasks for tier in TIERS
            if f"{t['task_id']}_{tier}" not in done]
    print(f"responses total={len(tasks) * len(TIERS)} done={len(done)} "
          f"todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    failed = []
    with args.out.open("a", encoding="utf-8") as f:
        coros = [gen_one(clients, sem, t, tier) for t, tier in todo]
        for i, coro in enumerate(asyncio.as_completed(coros), 1):
            r = await coro
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if r["text"] == "GEN_FAILED":
                failed.append(r)
            if i % 20 == 0:
                print(f"{i}/{len(todo)}", flush=True)

    print(f"DONE: {len(todo) - len(failed)} ok, {len(failed)} failed")
    for r in failed:
        print(f"  FAILED {r['response_id']}: {r.get('error', '')[:120]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
