#!/usr/bin/env python3
"""Categorize candidate queries into the 6 task types via the LLM gateway.

Reads candidates.jsonl, classifies each query, appends results to the output
JSONL. Resumable: already-classified source_ids are skipped on rerun.

Usage:
    python 02_categorize.py --in ../../data/candidates.jsonl \
        --out ../../data/candidates_categorized.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

CATEGORIES = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持", "其他"]

PROMPT = """你是数据分类员。请把用户 query 分到且仅分到下面一个类别：

- 事实问答：询问客观事实、知识、概念解释（有可核对的答案）
- 指令遵循：要求按明确的格式/约束/步骤完成任务（如"用三句话""列表格""不要用英文"）
- 推理：需要多步逻辑推理、数学、分析才能回答
- 摘要：给定一段文本要求概括、压缩、提炼
- 创意写作：写故事、文案、诗歌、剧本等开放式创作
- 情感支持：倾诉、安慰、情感陪伴、人生建议类
- 其他：不属于以上任何一类（如纯代码请求、角色扮演设定、无法理解的碎片、作业原题堆砌）

只输出 JSON：{"category": "<类别>"}

用户 query：
<<<
{query}
>>>"""


async def classify(client, model, sem, rec):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": PROMPT.replace("{query}", rec["query"][:1500])}],
                max_tokens=2000,
            )
            content = resp.choices[0].message.content.strip()
            start, end = content.find("{"), content.rfind("}")
            category = json.loads(content[start:end + 1]).get("category", "")
            if category not in CATEGORIES:
                category = "解析失败"
        except Exception as e:  # noqa: BLE001 — 单条失败不拖垮批次，重跑时补
            category = f"错误:{type(e).__name__}"
        return {**rec, "category": category}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()  # reads OPENAI_BASE_URL / OPENAI_API_KEY from env

    records = [json.loads(l) for l in args.infile.open(encoding="utf-8")]
    done = set()
    if args.out.exists():
        done = {json.loads(l)["source_id"] for l in args.out.open(encoding="utf-8")}
    todo = [r for r in records if r["source_id"] not in done]
    print(f"total={len(records)} done={len(done)} todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    stats = {}
    with args.out.open("a", encoding="utf-8") as f:
        tasks = [classify(client, args.model, sem, r) for r in todo]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            result = await coro
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            stats[result["category"]] = stats.get(result["category"], 0) + 1
            if i % 200 == 0:
                f.flush()
                print(f"{i}/{len(todo)} {stats}", flush=True)

    print(json.dumps(stats, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
