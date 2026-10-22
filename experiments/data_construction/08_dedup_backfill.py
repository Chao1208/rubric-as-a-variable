#!/usr/bin/env python3
"""Remove near-duplicate / same-template tasks and backfill from scored pool.

The LLM selector (07) can pick multiple near-identical template queries (e.g.
"你是...专家,请提供简报PPT《X》..." with only X differing). Those inflate
apparent diversity. This step, per category:
  1. greedily drops a picked task if it is too similar to an already-kept one;
  2. backfills from the remaining suitable, scored candidates (highest quality,
     cross-topic), also skipping near-dups, until back to `target`.

Similarity = token-trigram Jaccard on the normalized query (cheap, dependency-
free, robust to the "same skeleton, different noun" case).

Usage:
    python 08_dedup_backfill.py --tasks ../../data/tasks.jsonl \
        --scores ../../data/tasks.scores.jsonl --target 40 --threshold 0.5
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

VALID = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持"]
SLUG = {"事实问答": "factqa", "指令遵循": "ifollow", "推理": "reason",
        "摘要": "summ", "创意写作": "creative", "情感支持": "emosupport"}


def trigrams(text: str) -> set:
    t = re.sub(r"\s+", "", text)
    return {t[i:i + 3] for i in range(max(len(t) - 2, 1))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def is_dup(cand_tri, kept_tris, threshold) -> bool:
    return any(jaccard(cand_tri, k) >= threshold for k in kept_tris)


def dedup_backfill(picked, pool, target, threshold):
    """picked/pool: lists of score records. Returns kept list (<= target)."""
    kept, kept_tris = [], []
    picked_ids = {r["source_id"] for r in picked}

    def try_add(rows):
        for r in rows:
            if len(kept) >= target:
                return
            if r["source_id"] in {k["source_id"] for k in kept}:
                continue
            tri = trigrams(r["query"])
            if is_dup(tri, kept_tris, threshold):
                continue
            kept.append(r)
            kept_tris.append(tri)

    # 1. keep de-duplicated originals (preserve selector order)
    try_add(picked)
    # 2. backfill from suitable pool candidates not originally picked, best first
    backfill = sorted(
        (r for r in pool if r.get("suitable") and r["source_id"] not in picked_ids),
        key=lambda r: (-r.get("quality", 0), r["source_id"]),
    )
    try_add(backfill)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--target", type=int, default=40)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    scores = [json.loads(l) for l in args.scores.open(encoding="utf-8")]
    scores_by_id = {r["source_id"]: r for r in scores}

    picked_by_cat = defaultdict(list)
    for t in tasks:
        rec = scores_by_id.get(t["source_id"], {**t, "suitable": True, "quality": t.get("sel_quality", 3)})
        picked_by_cat[t["category"]].append(rec)
    pool_by_cat = defaultdict(list)
    for r in scores:
        if r["category"] in VALID:
            pool_by_cat[r["category"]].append(r)

    out = []
    for cat in VALID:
        kept = dedup_backfill(picked_by_cat[cat], pool_by_cat[cat], args.target, args.threshold)
        dropped = args.target - len(picked_by_cat[cat]) + 0  # informational only
        print(f"{cat}: kept={len(kept)} (from {len(picked_by_cat[cat])} picked "
              f"+ {len(pool_by_cat[cat])} pool)")
        for j, r in enumerate(kept, 1):
            out.append({
                "task_id": f"zh_{SLUG[cat]}_{j:02d}",
                "lang": "zh", "category": cat, "query": r["query"],
                "source": "WildChat-1M", "source_id": r["source_id"],
                "topic": r.get("topic", ""), "sel_quality": r.get("quality", 0),
                "mirror_of": None,
            })

    with args.tasks.open("w", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} tasks -> {args.tasks}")
    short = [c for c in VALID if sum(1 for t in out if t["category"] == c) < args.target]
    if short:
        print(f"WARNING: under target after backfill: {short}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
