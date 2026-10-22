#!/usr/bin/env python3
"""Screen scored candidates on two axes the initial selector (07) missed:

  - china_context_ok: the correct answer does NOT depend on foreign
    (e.g. US-state) law / regulation / administrative procedure / custom that
    a Chinese annotator pool cannot verify and that does not generalize.
  - fluent: the query is clear and well-formed, free of typos / garbling /
    stilted term-stacking that would make it read as broken.

Adds these fields to every scored record. Resumable via screen cache.

Usage:
    python 10_screen_context.py --scores ../../data/tasks.scores.jsonl \
        --out ../../data/tasks.screen.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在为一个**面向中文用户、由中文标注员判定回答质量**的评测研究筛查任务。请判断下面这条 query，输出 JSON。

1. china_context_ok：该问题的正确答案是否**不依赖**外国（如美国某州）特有的法律、法规、行政制度、办事流程或文化习俗。
   - 依赖外国特定司法/行政/文化知识（例："康州虚假陈述的诉讼时效""美国德州老人重考驾照规定""美国小孩怎么称呼陌生人"）→ false：中文标注员无法核实评分标准，知识也不通用。
   - 普适知识（科学、通用编程、数学、不限国别的概念解释、跨文化通用的生活/情感问题）→ true。仅仅提到某国但答案通用（如"美国有哪些名校"）也算 true。
2. fluent：query 是否表达清晰通顺，没有明显错别字、漏字、残缺，或生硬拗口到不像正常书写的表述。真实用户的口语化可接受；有错别字/漏字（如"js"写成"s"）、重复字（如"过期后后"）、术语堆砌读着别扭的判 false。

只输出 JSON：{"china_context_ok": true/false, "fluent": true/false, "reason": "一句话"}

用户 query：
<<<
{query}
>>>"""


async def screen(client, model, sem, rec):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.replace("{query}", rec["query"][:1500])}],
                max_tokens=2000,
            )
            content = resp.choices[0].message.content.strip()
            obj = json.loads(content[content.find("{"):content.rfind("}") + 1])
            return {**rec,
                    "china_context_ok": bool(obj.get("china_context_ok")),
                    "fluent": bool(obj.get("fluent")),
                    "screen_reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001
            # fail-closed: unknown → drop from eligibility
            return {**rec, "china_context_ok": False, "fluent": False,
                    "screen_reason": f"err:{type(e).__name__}"}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()

    records = [json.loads(l) for l in args.scores.open(encoding="utf-8")]
    done = {}
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["source_id"]] = r
    todo = [r for r in records if r["source_id"] not in done]
    print(f"total={len(records)} done={len(done)} todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    with args.out.open("a", encoding="utf-8") as f:
        tasks = [screen(client, args.model, sem, r) for r in todo]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            r = await coro
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                f.flush()
                print(f"{i}/{len(todo)}", flush=True)

    # summary over the full screen output
    allrecs = [json.loads(l) for l in args.out.open(encoding="utf-8")]
    bad_ctx = sum(1 for r in allrecs if not r["china_context_ok"])
    bad_flu = sum(1 for r in allrecs if not r["fluent"])
    print(f"screened={len(allrecs)} not_china_ok={bad_ctx} not_fluent={bad_flu}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
