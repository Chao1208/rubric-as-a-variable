#!/usr/bin/env python3
"""Rebuild tasks.jsonl from all quality signals — no new LLM calls.

Eligibility for a candidate = suitable (07) AND china_context_ok AND fluent (10)
AND source_id not in the author blocklist. Then per category: dedup by
trigram-Jaccard plus a normalized-prefix rule and pick top-quality, cross-topic,
up to target. Author-approved source_ids are seated first so reviewed tasks
keep their slot across reruns.

Consumes the screen file (which already carries the 07 score fields) so this
is the single source of truth for final selection.

Usage:
    python 11_finalize_tasks.py --screen ../../data/tasks.screen.jsonl \
        --blocklist ../../data/task_blocklist.json \
        --approved ../../data/task_approved.json \
        --overrides ../../data/query_overrides.json \
        --summscreen ../../data/tasks.summscreen.jsonl \
        --reasonscreen ../../data/tasks.reasonscreen.jsonl \
        --emoscreen ../../data/tasks.emoscreen.jsonl \
        --ifollowscreen ../../data/tasks.ifollowscreen.jsonl \
        --out ../../data/tasks.jsonl --target 40 --threshold 0.35
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from opencc import OpenCC

VALID = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持"]

# WildChat mixes Traditional-script queries into the Chinese pool. Annotators
# are mainland Simplified readers, so normalize both script and the
# Taiwan-specific vocabulary that would otherwise read as gibberish to them.
# OpenCC's tw2sp is not used: it also rewrites innocuous words (什么→什幺,
# 文字→文本) across already-Simplified queries. Instead t2s handles the script
# and this explicit table handles only vocabulary the author flagged.
_T2S = OpenCC("t2s")

# Longer terms first so 资料库 wins over 资料夹.
# Bare 资料 / 资讯 / 品质 / 邮件 are NOT listed: they are ordinary mainland words
# here ("查找资料", "巨潮资讯网" is a proper noun) and replacing them would
# corrupt meaning.
TW_VOCAB = [
    ("资料库", "数据库"), ("资料夹", "文件夹"),
    ("软体", "软件"), ("硬体", "硬件"), ("韧体", "固件"),
    ("网际网路", "互联网"), ("网路", "网络"), ("伺服器", "服务器"),
    ("排程", "调度"), ("字串", "字符串"),
    ("程式语言", "编程语言"), ("程式设计", "编程"), ("程式", "程序"),
    ("记忆体", "内存"), ("硬碟", "硬盘"), ("光碟", "光盘"),
    ("滑鼠", "鼠标"), ("萤幕", "屏幕"), ("印表机", "打印机"),
    ("解析度", "分辨率"), ("频宽", "带宽"),
    ("阵列", "数组"), ("函式", "函数"), ("回圈", "循环"),
    ("作业系统", "操作系统"), ("智慧型手机", "智能手机"),
    ("部落格", "博客"), ("简讯", "短信"), ("过身", "去世"),
]


def to_simplified(text: str) -> str:
    text = _T2S.convert(text)
    for tw, cn in TW_VOCAB:
        text = text.replace(tw, cn)
    return text

# Template-batch giveaways. WildChat contains thousands of queries where users
# mass-generated article outlines/chapters from numbered topic lists; they are
# disguised near-duplicate families (~13 copies per title, 38% of eligible
# 指令遵循 candidates). Two signatures:
#   1. a 《...》 title starting with a 1-2 digit list index, with or without a
#      separator (《3 xxx研究》《50. xxx方案》《3智慧教室...》); 4-digit years
#      (《2023年...》) don't match the (?!\d) lookahead. Legit short-number
#      titles (《7号房的礼物》) are sacrificed — pool is ample.
#   2. role-play expert prefix co-occurring with a 《...》 title
#      ("你是IT解决方案专家,提供简报PPT《...》"; generation verbs vary too
#      much to enumerate) or with the batch-seed ask that produces those
#      numbered lists ("请生成...40个热门研究主题名称"). Bare expert prefix is
#      NOT enough: it also appears on genuine queries (取名大师, 职场专家倾诉).
LIST_NUMBERED_TITLE = re.compile(r"《\s*\d{1,2}(?!\d)")
EXPERT_PREFIX = re.compile(r"你是[^，,。]{0,20}(专家|大师|顾问)")
BOOK_TITLE = re.compile(r"《[^》]{2,60}》")
BATCH_SEED = re.compile(r"请生成.{0,30}(主题|提纲|章节)")

# Pasted web pages: users copy stock-news pages wholesale, bringing tags and
# inline styles along with the text.
RAW_HTML = re.compile(r'(<a href|<img src|<br\s*/?>|style="|&nbsp;)')


def template_batch(query: str) -> bool:
    if LIST_NUMBERED_TITLE.search(query):
        return True
    return bool(EXPERT_PREFIX.search(query)
                and (BOOK_TITLE.search(query) or BATCH_SEED.search(query)))


SLUG = {"事实问答": "factqa", "指令遵循": "ifollow", "推理": "reason",
        "摘要": "summ", "创意写作": "creative", "情感支持": "emosupport"}


def trigrams(text: str) -> set:
    t = re.sub(r"\s+", "", text)
    return {t[i:i + 3] for i in range(max(len(t) - 2, 1))}


# WildChat users restate the same ask many times (外婆去世/中考鼓励/不想上班…)
# with only a few characters or whitespace changed; those pairs score 0.1-0.45
# trigram similarity and slipped past the 0.5 threshold 7 times in author
# review. The restatements share their opening almost verbatim, so an exact
# match on the first 30 whitespace-stripped chars catches them cheaply.
def norm_prefix(text: str, n: int = 30) -> str:
    return re.sub(r"\s+", "", text)[:n]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def eligible(r, blocked) -> bool:
    if not (r.get("suitable") and r.get("china_context_ok") and r.get("fluent")):
        return False
    if r["source_id"] in blocked or template_batch(r["query"]):
        return False
    # Pasted web pages carry raw markup that annotators would have to read
    # around; the judgable content is buried in tags (10 of 111 eligible 摘要).
    if RAW_HTML.search(r["query"]):
        return False
    # 摘要 must supply adequate source text AND ask for compression; open-ended
    # generation and equal-length paraphrase are not summarization
    # (see 12_screen_summarization.py).
    if r["category"] == "摘要" and not (r.get("has_source_text")
                                      and r.get("is_compression")
                                      and r.get("source_adequate")):
        return False
    # 推理 must have a checkable derivation; open-ended advisory/commentary asks
    # have no determinate answer (see 13_screen_reasoning.py).
    if r["category"] == "推理" and not r.get("has_derivation"):
        return False
    # 情感支持 must be a person seeking support, not ideology essays, business
    # consulting or divination (see 14_screen_emosupport.py).
    if r["category"] == "情感支持" and not r.get("is_personal_support"):
        return False
    # 指令遵循 must carry >=2 explicit checkable constraints (IFEval-style;
    # author decision 2026-07-29: single-constraint tasks make the rubric
    # drift to content quality). Bare how-tos and unconstrained asks have
    # nothing for an IF rubric to check (see 15_screen_ifollow.py).
    if r["category"] == "指令遵循" and not (r.get("has_explicit_constraint")
                                        and len(r.get("if_constraints", [])) >= 2):
        return False
    return True


def select(pool, target, threshold, approved=frozenset()):
    """pool: eligible score records for one category. Cross-topic, top-quality,
    near-dup-free pick up to target.

    Author-approved source_ids are seated first, in the order they were
    approved, so a task the author has already reviewed keeps its place when
    other tasks get blocked. Near-dup suppression still applies among the
    remainder, but never evicts an approved task.
    """
    by_id = {r["source_id"]: r for r in pool}
    kept = [by_id[sid] for sid in approved if sid in by_id][:target]
    kept_tris = [trigrams(r["query"]) for r in kept]
    kept_prefixes = {norm_prefix(r["query"]) for r in kept}
    seated = {r["source_id"] for r in kept}

    rest = sorted((r for r in pool if r["source_id"] not in seated),
                  key=lambda r: (-r.get("quality", 0), r["source_id"]))
    by_topic = defaultdict(list)
    for r in rest:
        by_topic[r.get("topic") or "_"].append(r)
    exhausted = False
    while len(kept) < target and not exhausted:
        exhausted = True
        for topic in sorted(by_topic, key=lambda t: -len(by_topic[t])):
            if not by_topic[topic]:
                continue
            r = by_topic[topic].pop(0)
            exhausted = False
            tri = trigrams(r["query"])
            prefix = norm_prefix(r["query"])
            if prefix in kept_prefixes or any(jaccard(tri, k) >= threshold for k in kept_tris):
                continue
            kept.append(r)
            kept_tris.append(tri)
            kept_prefixes.add(prefix)
            if len(kept) >= target:
                break
    return kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", type=Path, required=True)
    ap.add_argument("--blocklist", type=Path, required=True)
    ap.add_argument("--overrides", type=Path, default=None,
                    help="query_overrides.json: source_id -> disambiguated query")
    ap.add_argument("--summscreen", type=Path, default=None,
                    help="tasks.summscreen.jsonl: adds has_source_text for 摘要")
    ap.add_argument("--reasonscreen", type=Path, default=None,
                    help="tasks.reasonscreen.jsonl: adds has_derivation for 推理")
    ap.add_argument("--emoscreen", type=Path, default=None,
                    help="tasks.emoscreen.jsonl: adds is_personal_support for 情感支持")
    ap.add_argument("--ifollowscreen", type=Path, action="append", default=None,
                    help="tasks.ifollowscreen*.jsonl: adds has_explicit_constraint; repeatable "
                         "(donor categories are screened into separate files)")
    ap.add_argument("--catoverrides", type=Path, default=None,
                    help="category_overrides.json: source_id -> category, author-directed recategorization")
    ap.add_argument("--approved", type=Path, default=None,
                    help="task_approved.json: source_ids the author reviewed and kept")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, default=40)
    ap.add_argument("--threshold", type=float, default=0.35)
    args = ap.parse_args()

    blocked = set(json.loads(args.blocklist.read_text(encoding="utf-8"))["blocked"])
    approved = []
    if args.approved and args.approved.exists():
        approved = [sid for sid in
                    json.loads(args.approved.read_text(encoding="utf-8"))["approved"]
                    if sid not in blocked]
    overrides = {}
    if args.overrides and args.overrides.exists():
        overrides = json.loads(args.overrides.read_text(encoding="utf-8"))["overrides"]
    summ_flags = {}
    if args.summscreen and args.summscreen.exists():
        for line in args.summscreen.open(encoding="utf-8"):
            r = json.loads(line)
            summ_flags[r["source_id"]] = {
                k: r.get(k, False)
                for k in ("has_source_text", "is_compression", "source_adequate")
            }
    reason_flags = {}
    if args.reasonscreen and args.reasonscreen.exists():
        for line in args.reasonscreen.open(encoding="utf-8"):
            r = json.loads(line)
            reason_flags[r["source_id"]] = {"has_derivation": r.get("has_derivation", False)}
    emo_flags = {}
    if args.emoscreen and args.emoscreen.exists():
        for line in args.emoscreen.open(encoding="utf-8"):
            r = json.loads(line)
            emo_flags[r["source_id"]] = {
                "is_personal_support": r.get("is_personal_support", False)}
    ifollow_flags = {}
    for path in (args.ifollowscreen or []):
        if not path.exists():
            continue
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            ifollow_flags[r["source_id"]] = {
                "has_explicit_constraint": r.get("has_explicit_constraint", False),
                "if_constraints": r.get("if_constraints", [])}
    cat_overrides = {}
    if args.catoverrides and args.catoverrides.exists():
        cat_overrides = json.loads(args.catoverrides.read_text(encoding="utf-8"))["overrides"]
    by_cat = defaultdict(list)
    for line in args.screen.open(encoding="utf-8"):
        r = json.loads(line)
        r.update(summ_flags.get(r["source_id"], {}))
        r.update(reason_flags.get(r["source_id"], {}))
        r.update(emo_flags.get(r["source_id"], {}))
        r.update(ifollow_flags.get(r["source_id"], {}))
        r["category"] = cat_overrides.get(r["source_id"], r["category"])
        if r["category"] in VALID and eligible(r, blocked):
            by_cat[r["category"]].append(r)

    out = []
    n_simplified = 0
    for cat in VALID:
        kept = select(by_cat[cat], args.target, args.threshold, approved)
        n_seated = sum(1 for r in kept if r["source_id"] in set(approved))
        print(f"{cat}: eligible={len(by_cat[cat])} picked={len(kept)} "
              f"(approved seated: {n_seated})")
        for j, r in enumerate(kept, 1):
            query = overrides.get(r["source_id"]) or r["query"]
            simplified = to_simplified(query)
            if simplified != query:
                n_simplified += 1
            rec = {
                "task_id": f"zh_{SLUG[cat]}_{j:02d}",
                "lang": "zh", "category": cat, "query": simplified,
                "source": "WildChat-1M", "source_id": r["source_id"],
                "topic": r.get("topic", ""), "sel_quality": r.get("quality", 0),
                "mirror_of": None,
            }
            if simplified != r["query"]:
                rec["orig_query"] = r["query"]
            if cat == "指令遵循":
                rec["n_constraints"] = len(r.get("if_constraints", []))
                rec["if_constraints"] = r.get("if_constraints", [])
            out.append(rec)
    print(f"traditional->simplified applied to {n_simplified} tasks")

    with args.out.open("w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} tasks -> {args.out}")
    short = [c for c in VALID if sum(1 for t in out if t["category"] == c) < args.target]
    if short:
        print(f"WARNING: under target: {short}")
    return 1 if short else 0


if __name__ == "__main__":
    sys.exit(main())
