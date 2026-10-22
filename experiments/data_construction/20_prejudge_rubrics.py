#!/usr/bin/env python3
"""Third-model pre-adjudication of the merged rubric candidate pool.

Author request 2026-07-30: many tasks are outside the author's expertise, so
a third independent model family (Gemini; drafts are fable=Anthropic and
sol=OpenAI) pre-judges every candidate following the same strategy given to
the author: verify fact anchors independently, check the five writing
principles, and recommend a 5-7 pick set. The candidate list is presented
flat -- no source attribution, no pair info -- so the signal stays
independent of the two drafters.

Output feeds 19_build_review_html.py --prejudge as per-row badges; the
author still makes every final call.

Usage:
    python 20_prejudge_rubrics.py --tasks ../../data/tasks.jsonl \
        --responses ../../data/responses.jsonl \
        --drafts ../../data/rubrics.draft.jsonl \
        --refdrafts ../../data/rubrics.draft.gpt56sol.jsonl \
        --out ../../data/rubrics.prejudge.jsonl
"""

import argparse
import asyncio
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

# merged pool must be byte-identical to the review page -> reuse its builder
_spec = importlib.util.spec_from_file_location(
    "builder", Path(__file__).parent / "19_build_review_html.py")
_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)
merge_candidates = _builder.merge_candidates

# Gateway channel status (probed 2026-07-30, key group "default"):
# gemini-3.5-flash / 3.1-pro-preview -> 503 no channel; 3-pro-preview -> 404
# upstream; live gemini: 2.5-pro, 3-flash-preview, 3.1-flash-lite-preview.
DEFAULT_MODEL = "gemini-2.5-pro"
RESP_CAP = 8000

PROMPT = """你是评分标准（rubric criteria）的独立审核者。给定一个用户任务、两份匿名参考回答（质量不一、仅供交叉验证事实，不是标准答案）、以及一组候选 criteria，请逐条预判并推荐定稿集合。

**逐条审核要点**：
1. **事实核查**：凡内嵌具体事实/数值/结论的条目，先独立解出或回忆正确答案再比对；参考回答只作旁证（两份回答与你三方一致则更可信；矛盾时以你的推导为准）。fact 取值：
   - "verified"=事实正确；"wrong"=事实有误（reason 里给正确值）；"cannot_verify"=无法核实；"na"=不含需核查的事实。
2. **编写原则**：原子性（一条只查一件事）、客观性（无主观程度词）、自包含性（判定者不查资料能判）、正向极性（除负向条外不用双重否定）、细粒度（不写整体评语）。违反则在 reason 指出。
3. **verdict 取值**："keep"=事实与写法都过关；"drop"=事实错误或写法硬伤；"unsure"=无法核实或可判性存疑。

**推荐定稿集（picks）**：从 verdict=keep 的条目中选 **5–7 条**编号：
- 若任务给出显式约束清单，每条约束至少被一条入选 criterion 覆盖；
- 语义重复/互相包含的条目只选一条（选更精确、含等价形式说明的）；
- 至少含 1 条负向（"回答不包含…"）；优先选含事实锚点且 verified 的。

只输出 JSON（idx 为候选编号，从 1 开始）：
{{"items": [{{"idx": 1, "verdict": "keep|drop|unsure", "fact": "verified|wrong|cannot_verify|na", "reason": "≤40字"}}, …每条一项…], "picks": [编号…]}}

你没有任何工具可用：需要计算/推导时直接完成，不要声称要运行代码。reason 字符串内禁止使用英文双引号 "，引用词语时用『』。

用户任务（category={category}）：
<<<
{query}
>>>
{constraints}
参考回答甲：
<<<
{resp_a}
>>>
参考回答乙：
<<<
{resp_b}
>>>
候选 criteria：
{cands}
"""


def cap(text: str) -> str:
    return text if len(text) <= RESP_CAP else text[:RESP_CAP] + "\n…[截断]"


async def judge(client, model, sem, task, cands, resp_a, resp_b):
    lines = []
    for i, c in enumerate(cands, 1):
        pol = "正向" if c["polarity"] == "positive" else "负向"
        anc = "，含事实锚点" if c["anchor"] else ""
        lines.append(f"{i}. [{pol}{anc}] {c['text']}")
    cons = ""
    if task.get("if_constraints"):
        cons = ("显式约束清单：\n" +
                "\n".join(f"- {c}" for c in task["if_constraints"]) + "\n")
    prompt = PROMPT.format(category=task["category"], query=task["query"],
                           constraints=cons, resp_a=cap(resp_a),
                           resp_b=cap(resp_b), cands="\n".join(lines))
    async with sem:
        for attempt in range(3):
            try:
                extra = {"enable_thinking": True} if "kimi" in model else {}
                # stream to dodge the gateway's 298s non-streaming response cap
                stream = await client.chat.completions.create(
                    model=model, temperature=0.2, max_tokens=24000,
                    messages=[{"role": "user", "content": prompt}],
                    extra_body=extra, stream=True)
                parts = []
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        parts.append(chunk.choices[0].delta.content)
                content = "".join(parts).strip()
                raw = content[content.find("{"):content.rfind("}") + 1]
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    try:
                        obj = json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))
                    except json.JSONDecodeError:
                        # unescaped quotes inside reason strings break the JSON;
                        # salvage items/picks with a tolerant per-field regex
                        items = [
                            {"idx": int(m[0]), "verdict": m[1], "fact": m[2],
                             "reason": m[3].replace('"', "'")}
                            for m in re.findall(
                                r'"idx"\s*:\s*(\d+)\s*,\s*"verdict"\s*:\s*"(keep|drop|unsure)"'
                                r'\s*,\s*"fact"\s*:\s*"(\w+)"\s*,\s*"reason"\s*:\s*"(.*?)"\s*\}',
                                raw, re.S)]
                        pm = re.search(r'"picks"\s*:\s*\[([\d,\s]*)\]', raw)
                        picks = [int(x) for x in pm.group(1).split(",") if x.strip()] if pm else []
                        obj = {"items": items, "picks": picks}
                items = obj["items"]
                assert len(items) == len(cands), f"{len(items)} != {len(cands)}"
                assert all(i["verdict"] in ("keep", "drop", "unsure") for i in items)
                return {"task_id": task["task_id"], "judge_model": model,
                        "items": items, "picks": obj.get("picks", [])}
            except Exception as e:
                if attempt == 2:
                    print(f"  FAIL {task['task_id']}: {e}", flush=True)
                    return None
                await asyncio.sleep(3 * (attempt + 1))


async def run(args):
    load_dotenv(Path(__file__).parents[2] / ".env")
    client = AsyncOpenAI(timeout=300, max_retries=1)

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    resp = {}
    for l in args.responses.open(encoding="utf-8"):
        r = json.loads(l)
        if r["text"] != "GEN_FAILED":
            resp[(r["task_id"], r["tier"])] = r["text"]
    def load_drafts(p):
        return {json.loads(l)["task_id"]: json.loads(l) for l in p.open(encoding="utf-8")}
    fable, sol = load_drafts(args.drafts), load_drafts(args.refdrafts)

    done = set()
    if args.out.exists():
        done = {json.loads(l)["task_id"] for l in args.out.open(encoding="utf-8")}
        print(f"resuming: {len(done)} already judged")

    todo = [t for t in tasks if t["task_id"] not in done]
    if args.limit:
        tasks = [t for t in tasks if t["task_id"] not in done][:args.limit] + \
                [t for t in tasks if t["task_id"] in done]
    sem = asyncio.Semaphore(args.concurrency)
    jobs = []
    for t in tasks:
        if t["task_id"] in done:
            continue
        cands = merge_candidates(fable[t["task_id"]]["candidates"],
                                 sol[t["task_id"]]["candidates"])
        jobs.append(judge(client, args.model, sem, t, cands,
                          resp[(t["task_id"], "strong")],
                          resp[(t["task_id"], "weak")]))
    print(f"judging {len(jobs)} tasks with {args.model}")
    n_ok = 0
    with args.out.open("a", encoding="utf-8") as f:
        for coro in asyncio.as_completed(jobs):
            res = await coro
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
                if n_ok % 20 == 0:
                    print(f"  {n_ok}/{len(jobs)}", flush=True)
    print(f"done: {n_ok}/{len(jobs)} ok -> {args.out}")
    return 0 if n_ok == len(jobs) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--drafts", type=Path, required=True)
    ap.add_argument("--refdrafts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
