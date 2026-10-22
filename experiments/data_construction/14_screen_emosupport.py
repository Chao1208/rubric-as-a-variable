#!/usr/bin/env python3
"""Screen 情感支持 candidates: is this a person seeking support, or advice-writing?

The 02 categorizer's 情感支持 definition included "人生建议", which pulled in
whole genres that share nothing with emotional support:
  - ideology/essay prompts (党员如何提高政治判断力, 大学生如何坚持文化自信);
  - business & professional consulting (短视频转型, 外贸业绩, 客服话术, 股票亏损);
  - practical dispute how-tos (邻居家狗在电梯大小便怎么处理);
  - impersonal essay requests (社恐怎么办，需要1000字);
  - divination / novelty role-play (塔罗牌解读).
Those need domain advice or composition, not empathy, so a support-quality
rubric (共情、不评判、给出可行的情绪应对) cannot be judged against them.

`is_personal_support` marks queries where a person describes their own (or a
close relation's) predicament with real affective stakes and wants
understanding, comfort, or help coping. 11_finalize requires it for 情感支持.

Usage:
    python 14_screen_emosupport.py --screen ../../data/tasks.screen.jsonl \
        --out ../../data/tasks.emoscreen.jsonl
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

PROMPT = """你在筛选**情感支持**类评测任务。请判断下面这条 query 是否真的是"求助者带着**自身的情绪困扰**来寻求理解、安慰或情绪疏导"，输出 JSON。

判定要看两点，缺一不可：
(a) 有**明确的负面情绪或关系困扰**（难过、焦虑、自卑、委屈、隔阂、被排挤、失落、恐惧等）；
(b) 求助者希望被理解/被安抚，或希望获得处理这份情绪与关系的办法。

is_personal_support = true 例：
  - "我和父母一直有隔阂，遇到问题总是逃避、不敢告诉他们，现在遇到困难该怎么办"（关系创伤 + 求疏导）
  - "我一想到要睡觉就焦虑得难以入眠怎么办"（焦虑症状 + 求应对）
  - "我是失去了孩子的母亲，请对我说些话让我好受一些"（丧亲 + 求安慰）
  - "我很享受被说有天赋，又怕自己其实不行，我真的能掌握数学吗"（自我怀疑 + 求肯定）
  - "我是个自私的爱人，我一直都知道自己为什么不值得被爱"（自我否定 + 求接纳）

is_personal_support = false（**只要属于下列任一种就判 false，即使 query 用第一人称讲了自己的处境**）：
  - 决策/规划咨询：在几个选项间权衡、要方案要策略（如"考研 or 创业 or 发论文，三选一你会怎么选"、"父母富有但自己赚钱能力低，最佳人生策略是什么"、"一年内可实行的改变现状方案"）；
  - 实务准备与技巧：如何准备答辩/面试/考试、如何搭配服装、送什么礼物、写什么寄语；
  - **社交话术与人际技巧**：问某种场合"该怎么说/怎么回复/怎么应对/怎么相处"，重点在得体的说法或与人打交道的方法，而不在提问者自己的情绪（如"同事挖苦我该怎么回""对方话多插不上话怎么办""如何委婉提醒同事""让座被说不漂亮如何化解尴尬""不知道怎么和老朋友相处"）；
  - **评价他人 / 让我远离某类人**：请求点评某类人的人品性格、或索要"远离/对付这种人"的办法（如"怎样评价这种爱炫耀又嘲笑别人的人，并给出远离方法"）——重点在评判对象而非自身情绪；
  - 事务性安排与纠纷：家庭照护责任分配（谁来照顾老人）、邻里纠纷处理；
  - 专业/医学/发育问题咨询：幼儿语言发育迟缓怎么办、症状是什么病；
  - 释义解读类：梦境解析、塔罗算命、性格分析；
  - 思想政治/意识形态命题写作；商业运营咨询；命题作文（"社恐怎么办，需要1000字"）；
  - 单纯的写作代笔（用法语写一封慰问信）。
  仅仅表达一句感慨或情绪（如"六一儿童节到了但我们却长大了"）而没有具体困扰与求助意图的，也判 false。

只输出 JSON：{"is_personal_support": true/false, "reason": "一句话"}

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
                    "is_personal_support": bool(obj.get("is_personal_support")),
                    "emo_reason": str(obj.get("reason", ""))}
        except Exception as e:  # noqa: BLE001 — fail-closed: unknown drops out
            return {**rec, "is_personal_support": False,
                    "emo_reason": f"err:{type(e).__name__}"}


async def run(args):
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    client = AsyncOpenAI()

    records = [json.loads(l) for l in args.screen.open(encoding="utf-8")]
    todo_all = [r for r in records if r["category"] == "情感支持"]
    done = {}
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            if not r.get("emo_reason", "").startswith("err:"):
                done[r["source_id"]] = r
    todo = [r for r in todo_all if r["source_id"] not in done]
    print(f"情感支持 total={len(todo_all)} done={len(done)} todo={len(todo)}", flush=True)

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
        if not r.get("emo_reason", "").startswith("err:"):
            allrecs[r["source_id"]] = r
    vals = list(allrecs.values())
    ok = [r for r in vals if r["is_personal_support"]]
    passing = [r for r in ok if r.get("suitable") and r.get("china_context_ok")
               and r.get("fluent")]
    print(f"screened={len(vals)} is_personal_support={len(ok)} "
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
