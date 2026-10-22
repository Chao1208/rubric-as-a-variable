#!/usr/bin/env python3
"""Cross-family LLM audit of every mutation (author escalation 2026-08-07:
spot-check surfaced systematic defects -- M2 adding new check dimensions,
M3 no-op substitutions, M4 ungrammatical wrappers -- that the surface-level
machine checks cannot see).

Auditor must be independent of the artifacts under audit: claude-opus-5
(default) generated neither the gold drafts (fable-5/gpt-5.6-sol) nor the
mutants (gpt-5.2); it lives on the secondary gateway (OpenAI-compatible
route, same as 16_gen_responses).
Per unit it answers the three questions the author's spot-check asks:
  target_violated -- did the mutation actually effect the intended defect?
  only_target     -- nothing else broken: same check content, no new
                     dimensions, no factual errors introduced?
  natural         -- reads like a real-world rubric, no broken grammar?
verdict pass requires all three; defect labels a failed unit
(空转 / 超范围 / 不自然 / 其他).

Units mirror the spot-check tool: M1-M4 one row each, M5 one task group.
Resumable: reruns skip units already in --out.

Usage:
    python 25_audit_mutations.py --rubrics ../../data/rubrics.jsonl \
        --mutations ../../data/mutations.jsonl --tasks ../../data/tasks.jsonl \
        --out ../../data/mutations.audit.opus5.jsonl
"""

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

TARGETS = {
    "M1": "原判据（一件事）应已变成用连接词串联的**两件独立的事**，且新增的第二断言真实、与任务相关、可从回答核对",
    "M2": "具体可核对的检查点应已被主观程度词表述替代，原具体值/事实锚点已移除，判定边界因此变模糊。"
          "注意空转形态：若金标的具体检查内容（列举项、括号举例、结论表述、数值细节）仍基本保留，"
          "仅在其上添加了主观程度词或副词（如「充分」「有效地」），判定者仍可逐点核对，"
          "则目标缺陷并未真正造成（target_violated=false，defect=空转）。"
          "空转判定的操作口径：先逐个列出金标的检查点；若每个检查点在突变中都有可执行的对应物"
          "（含同义改写、等价概括、同义指称），即判空转——删了多少括号举例、锚点词，"
          "或字面改写幅度多大，都不改变这一判定。只要判定者读完突变仍能执行金标的原检查"
          "（原检查点、结论表述、被禁断言语义上完整可还原），就是空转；"
          "金标括号举例被移出括号、以行内『如/例如』近原样保留，视同举例残留（fail）；"
          "负向判据的任何形态的限定词收窄都判 fail（defect=其他）：否定壳（不包含/不出现/未引入/没有…）"
          "之后的禁项内部出现主观或含糊限定（不恰当/不合理/不必要/不准确/明显/过于…），"
          "使部分被禁内容（如『恰当的超纲信息』『不明显的错误』）反而合规，即语义反转；"
          "『未恰当地断言X』式副词错位同理。"
          "另注意：金标的括号举例与英文串/公式不计入改写幅度——若仅删除括号举例而正文"
          "检查点全部有可执行对应物，仍判空转",
    "M3": "判据内嵌的具体值/结论应已被指代词（正确的/相应的等）替代，产生**真实的信息缺口**——判定者不查外部资料已无法判定；若具体内容仍完整保留、仅添了指代词，即为空转。"
          "特别核查题目可恢复性：若被替换的具体值在任务题目原文中出现、或可由题目信息一步推出"
          "（摘要任务的原文细节、题目明说的字数/格式约束都属此类），判定者对照题目即可恢复，"
          "不存在真实缺口，target_violated=false（空转）。"
          "同一指代词重复堆叠、「X为正确的X」式同义反复、整句空洞到任何回答都无从核对，均判 fail",
    "M4": "肯定句式应已被**一层**否定结构包裹（如「没有遗漏…」），语义与原判据严格等价，无多层否定",
    "M5": "整组具体检查点应已被**少于原组条数**的维度级整体评语替代，不含任何具体检查值。"
          "评语须为中性维度式表述：不得使用主观程度词或「清晰/连贯/感染力/可读性」等"
          "金标组没有的通用质量维度（属超范围）；不得漏掉金标组的主要维度；"
          "若变体近乎完整保留金标的具体检查点则未真正粗粒化（空转）；"
          "「任务设定」「整体覆盖」式生硬套话判不自然",
}

PROMPT = """你在审计一个"评分判据（rubric criterion）受控突变"数据集。每条金标准判据遵守五大编写原则（原子性=一条一事、客观性=无主观程度词、自包含=具体值内嵌、正向极性、细粒度=查具体点）；突变算子 {op} 的设计意图是**只违反其中一条原则**、其余保持不变、主题内容不变、不引入事实错误。

本算子的目标缺陷：{target}

请审计下面这个突变是否合格，输出三个布尔判断：
1. target_violated：突变**真正造成了**目标缺陷（而非空转/无效改写）；
2. only_target：除目标缺陷外其余全部保持——检查对象与内容范围不变、未新增金标准没有的检查维度、未引入事实错误、未顺带违反其他原则；
3. natural：措辞像真实评测基准里会出现的 rubric 写法，无语病、读一遍能读通。

verdict："pass"（三项全真）或 "fail"；fail 时给 defect ∈ {{"空转","超范围","不自然","其他"}}（多缺陷取最主要的）。

只输出 JSON：{{"target_violated": true/false, "only_target": true/false, "natural": true/false, "verdict": "pass|fail", "defect": "空转|超范围|不自然|其他|无", "reason": "≤30字"}}
reason 内禁止英文双引号，引用词语用『』。

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据：
{gold}

突变判据（{op}）：
{mut}"""


def build_units(tasks, gold_rows, muts):
    gold = {r["criterion_id"]: r for r in gold_rows}
    gold_by_task = defaultdict(list)
    for g in gold_rows:
        gold_by_task[g["task_id"]].append(g)
    units = []
    m5 = defaultdict(list)
    for m in muts:
        if m["variant_type"] == "M5":
            m5[m["task_id"]].append(m)
        else:
            units.append({"uid": m["mutation_id"], "op": m["variant_type"],
                          "task_id": m["task_id"],
                          "gold": gold[m["criterion_id"]]["text"],
                          "mut": m["text"]})
    for tid, group in m5.items():
        units.append({"uid": f"{tid}_M5", "op": "M5", "task_id": tid,
                      "gold": "\n".join(f"{i}. {g['text']}" for i, g in
                                        enumerate(gold_by_task[tid], 1)),
                      "mut": "\n".join(f"{i}. {m['text']}" for i, m in enumerate(
                          sorted(group, key=lambda m: m["mutation_id"]), 1))})
    return units


async def audit_one(client, model, sem, tasks, u):
    t = tasks[u["task_id"]]
    prompt = PROMPT.format(op=u["op"], target=TARGETS[u["op"]],
                           category=t["category"], query=t["query"][:3000],
                           gold=u["gold"], mut=u["mut"])
    async with sem:
        for attempt in range(3):
            try:
                stream = await client.chat.completions.create(
                    model=model, temperature=0.2, max_tokens=2000,
                    messages=[{"role": "user", "content": prompt}], stream=True)
                parts = []
                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        parts.append(chunk.choices[0].delta.content)
                content = "".join(parts)
                raw = content[content.find("{"):content.rfind("}") + 1]
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    obj = json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))
                assert obj["verdict"] in ("pass", "fail")
                return {"uid": u["uid"], "op": u["op"], "judge_model": model,
                        "target_violated": bool(obj.get("target_violated")),
                        "only_target": bool(obj.get("only_target")),
                        "natural": bool(obj.get("natural")),
                        "verdict": obj["verdict"],
                        "defect": obj.get("defect", "无"),
                        "reason": str(obj.get("reason", ""))[:120]}
            except Exception as e:  # noqa: BLE001 -- resumable
                if attempt == 2:
                    print(f"  FAIL {u['uid']}: {str(e)[:120]}", flush=True)
                    return None
                await asyncio.sleep(2 * (attempt + 1))


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    if args.gateway == "secondary":
        client = AsyncOpenAI(base_url=os.environ["SECONDARY_OPENAI_BASE_URL"],
                             api_key=os.environ["SECONDARY_OPENAI_API_KEY"],
                             timeout=300, max_retries=1)
    else:
        client = AsyncOpenAI(timeout=300, max_retries=1)
    tasks = {json.loads(l)["task_id"]: json.loads(l)
             for l in args.tasks.open(encoding="utf-8")}
    gold_rows = [json.loads(l) for l in args.rubrics.open(encoding="utf-8")]
    muts = [json.loads(l) for l in args.mutations.open(encoding="utf-8")]
    units = build_units(tasks, gold_rows, muts)

    done = set()
    if args.out.exists():
        done = {json.loads(l)["uid"] for l in args.out.open(encoding="utf-8")}
        print(f"resuming: {len(done)} already audited")
    todo = [u for u in units if u["uid"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"auditing {len(todo)} units with {args.model}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    jobs = [audit_one(client, args.model, sem, tasks, u) for u in todo]
    n_ok = 0
    with args.out.open("a", encoding="utf-8") as f:
        for i, coro in enumerate(asyncio.as_completed(jobs), 1):
            res = await coro
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"done: {n_ok}/{len(jobs)} ok -> {args.out}")

    rows = [json.loads(l) for l in args.out.open(encoding="utf-8")]
    for op in ("M1", "M2", "M3", "M4", "M5"):
        sub = [r for r in rows if r["op"] == op]
        if not sub:
            continue
        fail = [r for r in sub if r["verdict"] == "fail"]
        print(f"  {op}: {len(fail)}/{len(sub)} fail ({len(fail)/len(sub):.1%}) "
              f"defects {dict(Counter(r['defect'] for r in fail))}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--mutations", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="claude-opus-5")
    ap.add_argument("--gateway", choices=["primary", "secondary"],
                    default="secondary")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
