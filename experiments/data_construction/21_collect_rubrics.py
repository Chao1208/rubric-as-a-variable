#!/usr/bin/env python3
"""Collect the final gold rubrics into data/rubrics.jsonl.

Two sources, in priority order (author decision 2026-08-07):
1. Tasks the author marked done in annotation/rubric_review.html --
   the exported/extracted localStorage state (rubric_review_result.json).
   Criteria with keep=true enter verbatim (edits and manual rows included).
2. Every other task falls back to the multi-model consensus default --
   the exact pre-check set the review page shows: strict-majority picks
   across the prejudge judges, pair-deduped (higher votes wins, tie ->
   first/fable), capped at 7 by votes.  If that leaves < 5 criteria
   (prejudge gaps), top up by votes then pool order, skipping pair
   duplicates.

Every output row keeps orig_text (the draft wording) so the LLM-draft vs
final edit rate is computable for the paper appendix.

Usage:
    python 21_collect_rubrics.py --tasks ../../data/tasks.jsonl \
        --drafts ../../data/rubrics.draft.jsonl \
        --refdrafts ../../data/rubrics.draft.gpt56sol.jsonl \
        --prejudge ../../data/rubrics.prejudge.kimik3.jsonl \
                   ../../data/rubrics.prejudge.gemini3flash.jsonl \
                   ../../data/rubrics.prejudge.glm52.jsonl \
        --review ../../data/rubric_review_result.json \
        --out ../../data/rubrics.jsonl
"""

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

# the consensus default must match the review page byte-for-byte -> reuse
# its pool builder
_spec = importlib.util.spec_from_file_location(
    "builder", Path(__file__).parent / "19_build_review_html.py")
_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_builder)
merge_candidates = _builder.merge_candidates


def consensus_default(cands: list, pj_list: list) -> list:
    """Replicate the review page's pre-check: strict-majority picks,
    pair-dedup, cap 7; then top up to >= 5 for prejudge-gap tasks."""
    for i, c in enumerate(cands):
        votes = nj = 0
        for r in pj_list:
            if any(x["idx"] == i + 1 for x in r["items"]):
                nj += 1
                if (i + 1) in set(r.get("picks", [])):
                    votes += 1
        c["votes"], c["nj"] = votes, nj

    eligible = [c for c in cands if c["votes"] * 2 > c["nj"] > 0]
    by_pair = {}
    for c in eligible:
        if c["pair"] >= 0:
            by_pair.setdefault(c["pair"], []).append(c)
    drop = set()
    for members in by_pair.values():
        if len(members) > 1:
            keep_c = max(members, key=lambda c: c["votes"])
            drop.update(id(c) for c in members if c is not keep_c)
    chosen = [c for c in eligible if id(c) not in drop]
    chosen.sort(key=lambda c: -c["votes"])
    chosen = chosen[:7]

    if len(chosen) < 5:
        have = {id(c) for c in chosen}
        pairs_used = {c["pair"] for c in chosen if c["pair"] >= 0}
        rest = [c for c in cands if id(c) not in have]
        rest.sort(key=lambda c: (-c["votes"], cands.index(c)))
        for c in rest:
            if c["pair"] >= 0 and c["pair"] in pairs_used:
                continue
            chosen.append(c)
            if c["pair"] >= 0:
                pairs_used.add(c["pair"])
            if len(chosen) >= 5:
                break
    # stable output order: pool order, not vote order
    order = {id(c): i for i, c in enumerate(cands)}
    chosen.sort(key=lambda c: order[id(c)])
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--drafts", type=Path, required=True)
    ap.add_argument("--refdrafts", type=Path, required=True)
    ap.add_argument("--prejudge", type=Path, nargs="+", required=True)
    ap.add_argument("--review", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    def load_drafts(p):
        return {json.loads(l)["task_id"]: json.loads(l)
                for l in p.open(encoding="utf-8")}
    fable, sol = load_drafts(args.drafts), load_drafts(args.refdrafts)
    prejudge = {}
    for pj_path in args.prejudge:
        for l in pj_path.open(encoding="utf-8"):
            r = json.loads(l)
            prejudge.setdefault(r["task_id"], []).append(r)
    review = json.loads(args.review.read_text(encoding="utf-8"))

    rows, stats = [], Counter()
    warn = []
    for t in tasks:
        tid = t["task_id"]
        s = review.get(tid)
        if s and s.get("done"):
            origin = "author"
            final = [c for c in s["criteria"] if c.get("keep")]
        else:
            origin = "consensus"
            cands = merge_candidates(fable[tid]["candidates"],
                                     sol[tid]["candidates"])
            final = consensus_default(cands, prejudge.get(tid, []))
        if not (5 <= len(final) <= 7):
            warn.append((tid, origin, len(final)))
        for n, c in enumerate(final, 1):
            rows.append({
                "criterion_id": f"{tid}_c{n:02d}",
                "task_id": tid,
                "family_id": f"{tid}_c{n:02d}",
                "text": c["text"].strip(),
                "polarity": c["polarity"],
                "has_fact_anchor": bool(c["anchor"]),
                "draft_source": c.get("source", ""),
                "origin": origin,
                "orig_text": (c.get("orig") or "").strip(),
            })
        stats[origin] += 1
        stats[f"n_{len(final)}"] += 1

    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_pos = sum(1 for r in rows if r["polarity"] == "positive")
    n_anc = sum(1 for r in rows if r["has_fact_anchor"])
    edited = sum(1 for r in rows if r["origin"] == "author"
                 and r["orig_text"] and r["text"] != r["orig_text"])
    manual = sum(1 for r in rows if r["draft_source"] == "manual")
    print(f"wrote {len(rows)} criteria over {len(tasks)} tasks -> {args.out}")
    print(f"  origin: author {stats['author']} tasks / "
          f"consensus {stats['consensus']} tasks")
    print(f"  per-task count: " + ", ".join(
        f"{k[2:]}条×{v}" for k, v in sorted(stats.items()) if k.startswith("n_")))
    print(f"  polarity: {n_pos} pos / {len(rows) - n_pos} neg "
          f"({n_pos / len(rows):.0%} pos); anchors: {n_anc}")
    print(f"  author edits: {edited} rows edited, {manual} manual rows")
    if warn:
        print(f"  WARN out-of-range tasks: {warn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
