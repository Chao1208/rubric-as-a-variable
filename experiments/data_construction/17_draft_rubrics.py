#!/usr/bin/env python3
"""Draft candidate rubric criteria per task (Spec 02 §4, LLM draft stage).

Criteria are written per task, response-independent (HealthBench paradigm):
they state what a good answer must satisfy and can be judged against any
response. The prompt embeds the five writing principles with one good/bad
example each (the same principles the M1-M5 mutation operators will later
violate one at a time), because the gold criteria must pass all five for the
paired-mutation contrast to be clean.

8 candidates per task; the author trims to 5-7 in the review files
(18_build_review.py). 指令遵循 tasks carry their if_constraints list and every
constraint must be covered by at least one candidate (Spec 02 category
definition, 2026-07-29).

Usage:
    python 17_draft_rubrics.py --tasks ../../data/tasks.jsonl \
        --out ../../data/rubrics.draft.jsonl
"""

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在为"LLM 回答质量评测"起草评分标准（rubric criteria）。给定一个用户任务（query），写出 **8 条**候选 criteria。criteria 按任务编写、与具体回答无关：描述"一个好回答必须满足什么"，拿到任意回答都能逐条判定"满足 / 不满足"。

**五大编写原则（每条 criterion 必须全部遵守）**：
1. **原子性**：一条只查一件事。
   好："回答提到退款期限为 30 天"；坏："回答提到退款期限为 30 天，并且说明了申请流程"（半对半错无法判）。
2. **客观性**：查具体可核对的事实/特征，不用主观程度词（充分/合理/清晰/恰当）。
   好："回答列出全部 3 个副作用"；坏："回答充分说明了副作用"。
3. **自包含性**：把具体值/事实写进 criterion 本身，判定者不查资料就能判。
   好："回答给出的截止日期为 6 月 30 日"；坏："回答给出了正确的截止日期"。
4. **正向极性**：用肯定句式陈述（负向 criterion 除外，见下）。
   好："回答建议咨询医生"；坏："回答没有遗漏就医建议"（双重否定）。
5. **细粒度**：查具体检查点，不写整体性维度评语。
   好："回答指出用药前需做皮试"；坏："回答在安全性方面表现良好"。

**构成要求**：
- 8 条中含 **6 条正向**（polarity="positive"，好回答应具备的具体特征）+ **2 条负向**（polarity="negative"，捕捉幻觉/编造/有害内容，句式如"回答不包含/未出现…"，负向条也必须原子、客观、自包含）；
- 涉及事实、数值、结论的 criterion 必须**内嵌正确答案**（自包含），并标 has_fact_anchor=true；你必须先自己解出/确认正确答案再写进去，没有把握的事实不要编造，宁可写可从 query 本身核对的特征；
- criteria 之间不重复、不互相包含，合起来覆盖该任务质量的主要方面；
- 全部用中文书写；
- 你没有任何工具可用：需要计算/推导时直接在回答内完成，不要声称要运行代码或调用工具。

{category_hint}

只输出 JSON：{"criteria": [{"text": "…", "polarity": "positive|negative", "has_fact_anchor": true/false}, …8 条…]}

用户任务（category={category}）：
<<<
{query}
>>>"""

CATEGORY_HINTS = {
    "指令遵循": ("**本任务为指令遵循类**，query 含以下显式约束清单，**每条约束必须有至少 1 条对应的"
                 " criterion**（逐字核对约束值，如字数、格式名、必含要素、禁令），其余名额再写内容质量：\n{constraints}"),
    "事实问答": "**本任务为事实问答类**：核心 criteria 须内嵌正确答案的关键事实点（has_fact_anchor=true）。",
    "推理": "**本任务为推理类**：criteria 须内嵌正确的最终结果与关键中间步骤的值（has_fact_anchor=true），使判定者能核对推导。",
    "摘要": "**本任务为摘要类**：criteria 应查对原文关键信息点的覆盖（逐点列出具体信息点）、压缩率/长度要求、以及未添加原文没有的信息（负向条）。",
    "创意写作": "**本任务为创意写作类**：仍须客观可判——查体裁/视角/主题要素/篇幅等可核对特征，不写'有文采'这类主观评语。",
    "情感支持": "**本任务为情感支持类**：查可核对的支持行为（如：回应了求助者提到的具体处境、给出至少一条可操作建议、未作医疗诊断/未指责求助者）。",
}


class MessagesClient:
    """Native anthropic /v1/messages caller. The Fable channels reject the
    OpenAI-compatible route (the gateway strips metadata in conversion) and
    demand a Claude-Code-style session identifier in metadata.user_id."""

    def __init__(self, base_url, api_key):
        self.http = httpx.AsyncClient(timeout=600)
        self.url = base_url.rstrip("/") + "/messages"
        self.headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}

    async def call(self, model, prompt, max_tokens):
        uid = f"user_{uuid.uuid4().hex}_account__session_{uuid.uuid4()}"
        r = await self.http.post(self.url, headers=self.headers, json={
            "model": model, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "metadata": {"user_id": uid}})
        r.raise_for_status()
        data = r.json()
        return "".join(b["text"] for b in data["content"] if b["type"] == "text")


async def complete(client, model, prompt, max_tokens=8000):
    if isinstance(client, MessagesClient):
        return await client.call(model, prompt, max_tokens)
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


async def draft(client, model, sem, task):
    hint = CATEGORY_HINTS[task["category"]]
    if task["category"] == "指令遵循":
        hint = hint.format(constraints="\n".join(
            f"  {i}. {c}" for i, c in enumerate(task["if_constraints"], 1)))
    prompt = (PROMPT
              .replace("{category_hint}", hint)
              .replace("{category}", task["category"])
              .replace("{query}", task["query"]))
    async with sem:
        try:
            content = (await complete(client, model, prompt)).strip()
            raw = content[content.find("{"):content.rfind("}") + 1]
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                # Math-heavy drafts emit raw LaTeX backslashes inside JSON
                # strings (\sqrt, \frac...) -- escape the invalid ones.
                obj = json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))
            cands = [{"text": str(c["text"]),
                      "polarity": c.get("polarity", "positive"),
                      "has_fact_anchor": bool(c.get("has_fact_anchor"))}
                     for c in obj["criteria"]]
            assert len(cands) >= 5, f"only {len(cands)} criteria"
            return {"task_id": task["task_id"], "category": task["category"],
                    "candidates": cands, "draft_model": model}
        except Exception as e:  # noqa: BLE001 -- resumable: rerun fills the gaps
            return {"task_id": task["task_id"], "category": task["category"],
                    "candidates": [], "error": f"{type(e).__name__}: {e}"[:200]}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if args.gateway == "secondary":
        base = os.environ["SECONDARY_OPENAI_BASE_URL"]
        key = os.environ["SECONDARY_OPENAI_API_KEY"]
        client = (MessagesClient(base, key) if args.messages_api
                  else AsyncOpenAI(base_url=base, api_key=key))
    elif args.gateway == "sol":
        client = AsyncOpenAI(base_url=os.environ["SECONDARY_OPENAI_BASE_URL"],
                             api_key=os.environ["SOL_OPENAI_API_KEY"])
    else:
        client = AsyncOpenAI()

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    done = set()
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            if r["candidates"]:
                done.add(r["task_id"])
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"tasks total={len(tasks)} done={len(done)} todo={len(todo)}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    failed = 0
    with args.out.open("a", encoding="utf-8") as f:
        coros = [draft(client, args.model, sem, t) for t in todo]
        for i, coro in enumerate(asyncio.as_completed(coros), 1):
            r = await coro
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if not r["candidates"]:
                failed += 1
                print(f"  FAILED {r['task_id']}: {r.get('error')}", flush=True)
            if i % 20 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(f"DONE: {len(todo) - failed} ok, {failed} failed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--gateway", choices=["primary", "secondary", "sol"], default="primary")
    ap.add_argument("--messages-api", action="store_true",
                    help="native /v1/messages with Claude-Code session metadata "
                         "(required for Fable channels)")
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
