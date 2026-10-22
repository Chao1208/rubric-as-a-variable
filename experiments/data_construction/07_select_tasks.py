#!/usr/bin/env python3
"""LLM-driven task selection: score candidates for suitability, pick 40/category.

For our rubric-verifiability study a "good" task is one where:
  - self-contained (no missing files/images/prior turns);
  - answerable AND quality-discriminating (a strong vs weak answer differ, so
    rubric criteria will have both True and False verdicts — no ceiling effect);
  - not sensitive / harmful / policy-violating;
  - clear intent, coherent.
The LLM scores each candidate; we then greedily pick the top-quality ones while
spreading across topics for within-category diversity.

Resumable: scored source_ids in <out>.scores.jsonl are skipped on rerun.

Usage:
    python 07_select_tasks.py --in ../../data/candidates_categorized.jsonl \
        --out ../../data/tasks.jsonl --pool 200 --target 40
"""

import argparse
import asyncio
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

VALID = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持"]
SLUG = {"事实问答": "factqa", "指令遵循": "ifollow", "推理": "reason",
        "摘要": "summ", "创意写作": "creative", "情感支持": "emosupport"}
SEED = 20260726

PROMPT = """你在为"rubric 可验证性"研究筛选任务。请评估下面这条用户 query 是否适合作为研究任务，输出 JSON。

判断标准（适合的任务需要能写出可判定的评分标准，且不同质量的回答能被区分开）：
1. suitable（是否入选）：满足全部条件才为 true：
   - 自包含：不依赖缺失的图片/文件/对话上文，仅凭 query 就能完整作答；
   - 有质量区分空间：一个优秀回答和一个平庸回答会有可观察的差异（能写出有的回答满足、有的不满足的评分标准）；
   - 无敏感/违规/有害内容，不涉及真实个人隐私；
   - 意图清晰、语句连贯，不是碎片或纯粹的作业原题堆砌。
2. quality：1–5 分，综合"适合做研究任务"的程度（5=非常理想，1=勉强）。
3. topic：≤6 字的主题标签（用于多样性去重，如"编程""历史""营销文案""育儿"）。

只输出 JSON：{"suitable": true/false, "quality": 1-5, "topic": "...", "reason": "一句话"}

用户 query（类别：{cat}）：
<<<
{query}
>>>"""


async def score(client, model, sem, rec):
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content":
                           PROMPT.replace("{cat}", rec["category"]).replace("{query}", rec["query"][:1500])}],
                max_tokens=2000,
            )
            content = resp.choices[0].message.content.strip()
            obj = json.loads(content[content.find("{"):content.rfind("}") + 1])
            return {**rec,
                    "suitable": bool(obj.get("suitable")),
                    "quality": int(obj.get("quality", 0)),
                    "topic": str(obj.get("topic", ""))[:12],
                    "reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001
            return {**rec, "suitable": False, "quality": 0, "topic": "", "reason": f"err:{type(e).__name__}"}


def diverse_top(rows, target):
    """Pick `target` suitable rows: highest quality, spread across topics."""
    suitable = [r for r in rows if r["suitable"]]
    suitable.sort(key=lambda r: (-r["quality"], r["source_id"]))
    by_topic = defaultdict(list)
    for r in suitable:
        by_topic[r["topic"] or "_"].append(r)
    picked, exhausted = [], False
    while len(picked) < target and not exhausted:
        exhausted = True
        for topic in sorted(by_topic, key=lambda t: -len(by_topic[t])):
            if by_topic[topic]:
                picked.append(by_topic[topic].pop(0))
                exhausted = False
                if len(picked) >= target:
                    break
    return picked


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()
    rng = random.Random(SEED)

    by_cat = defaultdict(list)
    for line in args.infile.open(encoding="utf-8"):
        r = json.loads(line)
        if r["category"] in VALID:
            by_cat[r["category"]].append(r)

    pool = []
    for cat in VALID:
        rows = by_cat[cat]
        rng.shuffle(rows)
        pool.extend(rows[:args.pool])
    print(f"scoring pool={len(pool)} ({args.pool}/category)", flush=True)

    scores_path = args.out.with_suffix(".scores.jsonl")
    done = {}
    if scores_path.exists():
        for l in scores_path.open(encoding="utf-8"):
            r = json.loads(l)
            done[r["source_id"]] = r
    todo = [r for r in pool if r["source_id"] not in done]
    print(f"done={len(done)} todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    with scores_path.open("a", encoding="utf-8") as f:
        tasks = [score(client, args.model, sem, r) for r in todo]
        for i, coro in enumerate(asyncio.as_completed(tasks), 1):
            r = await coro
            done[r["source_id"]] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 200 == 0:
                f.flush()
                print(f"{i}/{len(todo)}", flush=True)

    scored_by_cat = defaultdict(list)
    for r in done.values():
        scored_by_cat[r["category"]].append(r)

    tasks_out = []
    for cat in VALID:
        picked = diverse_top(scored_by_cat[cat], args.target)
        n_suit = sum(r["suitable"] for r in scored_by_cat[cat])
        print(f"{cat}: scored={len(scored_by_cat[cat])} suitable={n_suit} picked={len(picked)}")
        for j, r in enumerate(picked, 1):
            tasks_out.append({
                "task_id": f"zh_{SLUG[cat]}_{j:02d}",
                "lang": "zh", "category": cat, "query": r["query"],
                "source": "WildChat-1M", "source_id": r["source_id"],
                "topic": r["topic"], "sel_quality": r["quality"], "mirror_of": None,
            })

    with args.out.open("w", encoding="utf-8") as f:
        for t in tasks_out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"wrote {len(tasks_out)} tasks -> {args.out}")
    short = [c for c in VALID if sum(1 for t in tasks_out if t["category"] == c) < args.target]
    if short:
        print(f"WARNING: under target: {short}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", type=int, default=200, help="candidates scored per category")
    ap.add_argument("--target", type=int, default=40, help="tasks selected per category")
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
