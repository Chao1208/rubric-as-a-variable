#!/usr/bin/env python3
"""Expand judgment items and pack annotation batches (Spec 02 §6).

Expansion: (response x criterion-variant) -> items.jsonl. Variants are the
gold criteria (variant_type="gold") plus all mutations (M1-M5). family_id
groups a gold criterion with its mutants (M5 rows share a per-task group
family); the same annotator must never judge two items of one family
(memory contamination of the paired design).

Packing (platform contract: raw_data per item, JSONL; the platform
distributes each item to 5 annotators):
- pilot batch = 10% of items, but at most ONE item per family (so the pilot
  needs no sub-batching) and stratified over variant_type to cover all six
  operators-plus-gold cells; used for the Krippendorff-alpha gate.
- the remaining items are split into the minimum number of groups such that
  no family repeats inside a group (round-robin over each family's items,
  group sizes balanced). Each group must be assigned to a disjoint annotator
  pool on the platform.
raw_data carries {item_id, query, response, criterion, category} only --
variant_type/family_id stay out of annotators' sight (blind design).

Usage:
    python 23_expand_pack.py --tasks ../../data/tasks.jsonl \
        --responses ../../data/responses.jsonl \
        --rubrics ../../data/rubrics.jsonl \
        --mutations ../../data/mutations.jsonl \
        --items ../../data/items.jsonl \
        --batchdir ../../data/annotation_batches
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20260807
PILOT_FRAC = 0.10


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--mutations", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--batchdir", type=Path, required=True)
    args = ap.parse_args()

    tasks = {json.loads(l)["task_id"]: json.loads(l)
             for l in args.tasks.open(encoding="utf-8")}
    responses = defaultdict(list)   # task_id -> [response rows]
    resp_text = {}
    for l in args.responses.open(encoding="utf-8"):
        r = json.loads(l)
        if r["text"] != "GEN_FAILED":
            responses[r["task_id"]].append(r)
            resp_text[r["response_id"]] = r["text"]

    # variants: gold criteria first, then mutations
    variants = []   # {variant_id, task_id, family_id, variant_type, text}
    for l in args.rubrics.open(encoding="utf-8"):
        r = json.loads(l)
        variants.append({"variant_id": r["criterion_id"], "task_id": r["task_id"],
                         "family_id": r["family_id"], "variant_type": "gold",
                         "text": r["text"]})
    for l in args.mutations.open(encoding="utf-8"):
        r = json.loads(l)
        variants.append({"variant_id": r["mutation_id"], "task_id": r["task_id"],
                         "family_id": r["family_id"],
                         "variant_type": r["variant_type"], "text": r["text"]})

    items = []
    for v in variants:
        for resp in sorted(responses[v["task_id"]], key=lambda r: r["tier"]):
            items.append({
                "item_id": f"{v['variant_id']}__{resp['tier']}",
                "response_id": resp["response_id"],
                "criterion_id": v["variant_id"],
                "task_id": v["task_id"],
                "family_id": v["family_id"],
                "variant_type": v["variant_type"],
            })
    assert len({it["item_id"] for it in items}) == len(items)
    with args.items.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"items.jsonl: {len(items)} items "
          f"({len(variants)} variants x 2 responses)")
    print("  by variant_type:", dict(Counter(i["variant_type"] for i in items)))

    # ---- pilot: 10%, stratified by variant_type, <=1 item per family ----
    rng = random.Random(SEED)
    by_type = defaultdict(list)
    for it in items:
        by_type[it["variant_type"]].append(it)
    pilot, pilot_fams = [], set()
    for vt, group in sorted(by_type.items()):
        want = round(len(group) * PILOT_FRAC)
        pool = group[:]
        rng.shuffle(pool)
        got = 0
        for it in pool:
            if got >= want:
                break
            if it["family_id"] in pilot_fams:
                continue
            pilot_fams.add(it["family_id"])
            pilot.append(it)
            got += 1
        if got < want:
            print(f"  WARN pilot {vt}: wanted {want}, family cap allowed {got}")

    # ---- full phase: the rest, grouped so no family repeats in a group ----
    pilot_ids = {it["item_id"] for it in pilot}
    rest = [it for it in items if it["item_id"] not in pilot_ids]
    fams = defaultdict(list)
    for it in rest:
        fams[it["family_id"]].append(it)
    n_groups = max(len(v) for v in fams.values())
    groups = [[] for _ in range(n_groups)]
    fam_order = sorted(fams)
    rng.shuffle(fam_order)
    for fam in fam_order:
        members = fams[fam]
        rng.shuffle(members)
        # start each family at the currently smallest group to balance sizes
        order = sorted(range(n_groups), key=lambda g: len(groups[g]))
        for k, it in enumerate(members):
            groups[order[k]].append(it)

    # ---- write platform packages (raw_data rows, blind fields only) ----
    args.batchdir.mkdir(parents=True, exist_ok=True)

    vtext = {v["variant_id"]: v["text"] for v in variants}

    def write_batch(path, batch_items):
        with path.open("w", encoding="utf-8") as f:
            for it in batch_items:
                f.write(json.dumps({"item_id": it["item_id"],
                                    "query": tasks[it["task_id"]]["query"],
                                    "response": resp_text[it["response_id"]],
                                    "criterion": vtext[it["criterion_id"]],
                                    "category": tasks[it["task_id"]]["category"]},
                                   ensure_ascii=False) + "\n")

    write_batch(args.batchdir / "pilot.jsonl", pilot)
    for g, batch in enumerate(groups, 1):
        write_batch(args.batchdir / f"full_g{g:02d}.jsonl", batch)
    manifest = {
        "seed": SEED,
        "pilot": {"file": "pilot.jsonl", "n": len(pilot),
                  "by_type": dict(Counter(i["variant_type"] for i in pilot))},
        "full_groups": [{"file": f"full_g{g:02d}.jsonl", "n": len(b)}
                        for g, b in enumerate(groups, 1)],
        "note": ("each full_g* group must go to a disjoint annotator pool "
                 "(no annotator may work on two groups); every item is to be "
                 "answered by 5 annotators (platform-side redundancy)"),
    }
    (args.batchdir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"pilot: {len(pilot)} items ({len(pilot) / len(items):.1%}), "
          f"by type {manifest['pilot']['by_type']}")
    print(f"full: {len(rest)} items in {n_groups} groups "
          f"({', '.join(str(len(b)) for b in groups)})")

    # ---- invariants ----
    for g, batch in enumerate([pilot] + groups):
        seen = Counter(it["family_id"] for it in batch)
        dup = {k: v for k, v in seen.items() if v > 1}
        assert not dup, f"group {g}: family repeats {list(dup)[:3]}"
    assert len(pilot) + len(rest) == len(items)
    print("invariants OK: no family repeats within any group; counts add up")
    return 0


if __name__ == "__main__":
    sys.exit(main())
