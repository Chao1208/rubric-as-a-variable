#!/usr/bin/env python3
"""Screen 推理 candidates: is there a derivable answer, or just open discussion?

The 02 categorizer routes anything analytical into 推理, so the bucket collects
open-ended advisory/planning/commentary asks ("怎么写论文的研究思路",
"分析某市场的需求与前景", "给出旅游安排") alongside genuine reasoning tasks.
Those have no derivation to check and no determinate answer, so a criterion
about them collapses into taste — exactly the subjectivity the study is
measuring, not a task property we want to hold constant.

`has_derivation` marks queries whose answer follows from given premises or
domain rules by a checkable chain (math, physics, law application to a fact
pattern, algorithm design, logic critique of a stated argument, computation from
supplied data). 11_finalize requires it for 推理.

Usage:
    python 13_screen_reasoning.py --screen ../../data/tasks.screen.jsonl \
        --out ../../data/tasks.reasonscreen.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在筛选**推理**类评测任务。请判断下面这条 query 是否要求**可检验的推导**，输出 JSON。

has_derivation = true：回答需要从给定的前提、数据或公认的领域规则出发，经过一条可核对的推理链得到结论。答案对错可判。
  - 例：数学/物理/统计计算与证明；给定案情适用法条做定性；算法题设计解法；对给定论点做逻辑谬误鉴别；根据给出的实验数据做预测；根据给定材料反推研究不足。

has_derivation = false：开放式的建议、规划、市场判断、现象评论、思路启发。没有可核对的推理链，不同回答难分对错。
  - 例："怎么围绕X写论文的研究思路"、"分析某产品的市场需求与前景"、"给我一份旅游安排"、"分析某类小说的体系结构"、"为什么大家选择躺平"、"AI 会不会造成失业"、"写出某产品的 SWOT 分析"。
  - 注意：即使要求"分析""说明理由"，只要结论取决于主观取舍而非可核对的推导，也判 false。

只输出 JSON：{"has_derivation": true/false, "reason": "一句话"}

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
            return {**rec, "has_derivation": bool(obj.get("has_derivation")),
                    "reason_reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001 — fail-closed: unknown drops out
            return {**rec, "has_derivation": False,
                    "reason_reason": f"err:{type(e).__name__}"}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()

    records = [json.loads(l) for l in args.screen.open(encoding="utf-8")]
    todo_all = [r for r in records if r["category"] == "推理"]
    done = {}
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["source_id"]] = r
    todo = [r for r in todo_all if r["source_id"] not in done]
    print(f"推理 total={len(todo_all)} done={len(done)} todo={len(todo)}", flush=True)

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
        allrecs[r["source_id"]] = r
    vals = list(allrecs.values())
    ok = [r for r in vals if r["has_derivation"]]
    passing = [r for r in ok if r.get("suitable") and r.get("china_context_ok")
               and r.get("fluent")]
    print(f"screened={len(vals)} has_derivation={len(ok)} "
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
