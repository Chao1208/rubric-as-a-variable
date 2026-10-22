#!/usr/bin/env python3
"""Screen 指令遵循 candidates: does the query carry explicit checkable constraints?

The 02 categorizer's 指令遵循 definition said "按明确的格式/约束/步骤完成任务";
the word "步骤" pulled in whole genres that have no constraints to follow:
  - bare how-tos (如何把pdf转可搜索, matlab怎么画等高线, 如何构建测试平台);
  - debugging pleas (数据库报错求助);
  - tasks a text model cannot perform (用midjourney画头像, 用3ds max建楼);
  - unconstrained judgment calls (分析这对名字怎么样).
Per the academic definition (IFEval, FollowBench, ComplexBench, CFBench),
instruction following is measured by explicit verifiable constraints attached
to a base task — the base task's genre (essay, summary, translation) does not
matter, the constraints do. A rubric for this category checks constraint
compliance, so a query without constraints has nothing to check.

`has_explicit_constraint` marks queries with ≥1 explicit, output-checkable
constraint (length / format / language / required elements / prohibition).
11_finalize requires it for 指令遵循.

Usage:
    python 15_screen_ifollow.py --screen ../../data/tasks.screen.jsonl \
        --out ../../data/tasks.ifollowscreen.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在筛选**指令遵循**类评测任务。请判断下面这条 query 是否含有**至少一条显式的、只看回答就能客观核查的约束**，输出 JSON。

约束 = 对"回答必须怎么交付"的显式限定，常见五种：
  - 长度：字数/句数/段数/时长（"3000字""不少于三千字""100字以内""三分钟及以上"）；
  - 格式：列表/表格/特定文体（"改成小红书的格式""标出修改内容""符合论文章节小结格式"）；
  - 语言：用指定语言作答，且非默认即满足（中文 query 要求"用日语写出"算；要求"用中文"回答本来就会用中文的问题**不算**）；
  - 要素：必须包含/覆盖的内容清单（"附带参考文献""框架包括调研背景、现状分析…""包括课程学习、科研进展、专业实践…"）；
  - 禁令：不得出现某类内容（"禁止输出任何AI写作提示""不要用英文"）。

has_explicit_constraint = true 例：
  - "写一篇关于金融风险的论文，2500字"（长度）
  - "请扮演新闻编辑改写下面的新闻，禁止输出任何AI写作提示"（禁令）
  - "将以下文字简写到100字以内，并改成小红书的格式"（长度+格式）
  - "用日语写出：这个账号是我与姥姥的唯一联系方式"（语言，非平凡）
  - "润色下面这段话，并标出修改内容"（格式）
  - "写一篇阿莫西林临床效果综述并附带参考文献"（要素）

has_explicit_constraint = false（**属于下列任一种即判 false**）：
  - 纯 how-to 提问：问方法、步骤、怎么做（"如何把pdf转为可搜索的版本""matlab怎么画点目标等高线""如何构建嵌入式测试平台"）——这是求知识，没有交付约束；
  - 报错/调试求助：贴报错信息求解决（"OperationError: Update failed…"）；
  - 文本模型无法执行的任务：要求操作外部软件产出非文本结果（"使用midjourney绘制真人卡通头像""用3ds max为我建一栋建筑物"）；
  - 无约束的开放请求或评价：只说"帮我写X""介绍X""分析X怎么样"而没有任何长度/格式/要素/禁令限定（"帮我写一份培训报告""分析下周时浩、周时宜这对名字怎么样"）——单纯指定产出物类型（写报告/写提纲）不算约束；
  - 只有平凡满足的约束：如对中文 query 要求"用中文"。

只输出 JSON：{"has_explicit_constraint": true/false, "constraints": ["每条约束一句话"], "reason": "一句话"}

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
                    "has_explicit_constraint": bool(obj.get("has_explicit_constraint")),
                    "if_constraints": [str(c) for c in obj.get("constraints", [])],
                    "if_reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001 — fail-closed: unknown drops out
            return {**rec, "has_explicit_constraint": False, "if_constraints": [],
                    "if_reason": f"err:{type(e).__name__}"}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()

    records = [json.loads(l) for l in args.screen.open(encoding="utf-8")]
    todo_all = [r for r in records if r["category"] == args.category]
    done = {}
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            if not r.get("if_reason", "").startswith("err:"):
                done[r["source_id"]] = r
    todo = [r for r in todo_all if r["source_id"] not in done]
    print(f"{args.category} total={len(todo_all)} done={len(done)} todo={len(todo)}", flush=True)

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
        if not r.get("if_reason", "").startswith("err:"):
            allrecs[r["source_id"]] = r
    vals = list(allrecs.values())
    ok = [r for r in vals if r["has_explicit_constraint"]]
    passing = [r for r in ok if r.get("suitable") and r.get("china_context_ok")
               and r.get("fluent")]
    print(f"screened={len(vals)} has_explicit_constraint={len(ok)} "
          f"(and passing earlier screens: {len(passing)})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5-mini")
    ap.add_argument("--category", default="指令遵循",
                    help="which category's candidates to screen (e.g. 创意写作 when hunting recategorization donors)")
    ap.add_argument("--concurrency", type=int, default=32)
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
