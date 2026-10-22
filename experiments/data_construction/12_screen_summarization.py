#!/usr/bin/env python3
"""Screen 摘要 candidates on what makes a summarization task judgable.

The 02 categorizer labels by surface intent, so 摘要 collects three kinds of
impostor:
  - no source text at all ("帮我写关于X的文献综述") -> open-ended generation;
  - source text present but the ask is paraphrase, not compression
    ("换种说法", "降重", "make it easier to understand") -> output is about as
    long as the input, so there is no key-information selection to judge;
  - source too thin for the ask (two sentences of section preface containing no
    conclusion, yet the ask is "总结这段话的结论").

Emits three booleans; 11_finalize requires all three for 摘要.

Usage:
    python 12_screen_summarization.py --screen ../../data/tasks.screen.jsonl \
        --out ../../data/tasks.summscreen.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在筛选**摘要/总结**类评测任务。请对下面这条 query 做三个判断，输出 JSON。

1. has_source_text：query 里是否**内嵌了待处理的原文材料**（一段文字、公告、故事、问题列表、材料清单等）。
   - true 例："总结下面的公告：证券代码002410……"、"帮我根据下面文字起标题：5月10日……"
   - false 例："帮我写关于'汇率对人民币国际化的影响'的文献综述"、"写一段软骨组织工程研究进展的摘要"（只给主题，需从无到有生成）

2. is_compression：任务要求是否是把原文**压缩变短**（概括、提炼、总结要点、写梗概、起标题、提关键词）。
   - true 例："提炼成一句话"、"写一个精彩的梗概"、"给出重点信息"、"起一个概括性的标题"、"提取关键信息"
   - false 例："换种说法说一下"、"降重"、"make it easier to understand"、"改写这段话"、"对上述内容进行总结修改调整"——这些是同等长度的改写/复述，不是压缩

3. source_adequate：原文材料是否**足够充实**，能支撑所要求的产出。
   - false 例：原文只有一两句引言、并无实质结论，却要求"总结这段话的结论"；原文明显残缺。
   - 材料有实质内容（多个要点、完整段落、成篇公告/故事）即为 true。

只输出 JSON：{"has_source_text": true/false, "is_compression": true/false, "source_adequate": true/false, "reason": "一句话"}

用户 query：
<<<
{query}
>>>"""


async def screen(client, model, sem, rec):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user",
                           "content": PROMPT.replace("{query}", rec["query"][:2500])}],
                max_tokens=2000,
            )
            content = resp.choices[0].message.content.strip()
            obj = json.loads(content[content.find("{"):content.rfind("}") + 1])
            return {**rec,
                    "has_source_text": bool(obj.get("has_source_text")),
                    "is_compression": bool(obj.get("is_compression")),
                    "source_adequate": bool(obj.get("source_adequate")),
                    "summ_reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001 — fail-closed: unknown drops out
            return {**rec, "has_source_text": False, "is_compression": False,
                    "source_adequate": False,
                    "summ_reason": f"err:{type(e).__name__}"}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()

    records = [json.loads(l) for l in args.screen.open(encoding="utf-8")]
    todo_all = [r for r in records if r["category"] == "摘要"]
    done = {}
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            if "is_compression" in r:  # ignore stale single-field cache entries
                done[r["source_id"]] = r
    todo = [r for r in todo_all if r["source_id"] not in done]
    print(f"摘要 total={len(todo_all)} done={len(done)} todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    with args.out.open("a", encoding="utf-8") as f:
        tasks = [screen(client, args.model, sem, r) for r in todo]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            r = await coro
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                f.flush()
                print(f"{i}/{len(todo)}", flush=True)

    allrecs = {}
    for l in args.out.open(encoding="utf-8"):
        r = json.loads(l)
        if "is_compression" in r:
            allrecs[r["source_id"]] = r
    vals = list(allrecs.values())
    ok = [r for r in vals if r["has_source_text"] and r["is_compression"]
          and r["source_adequate"]]
    passing = [r for r in ok if r.get("suitable") and r.get("china_context_ok")
               and r.get("fluent")]
    print(f"screened={len(vals)} all_three_ok={len(ok)} "
          f"(and passing earlier screens: {len(passing)})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
