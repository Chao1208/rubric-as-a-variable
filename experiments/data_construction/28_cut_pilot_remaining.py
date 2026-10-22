#!/usr/bin/env python3
"""Cut the pilot batch down to the items that still need annotation (Spec 02 §6).

trial_100 was drawn from pilot.jsonl as a process rehearsal and has already come
back with 5 annotations per item (data/human_labels/trial100.jsonl). Per the
dispatch README those 100 items are merged into the pilot data and must NOT be
re-annotated, so the batch that actually ships is pilot minus trial_100.

Filters pilot.jsonl by item_id (blind fields preserved verbatim, original order
kept) and patches manifest.json with a pilot_remaining entry. Re-running
23_expand_pack.py regenerates manifest.json and drops that entry; re-run this
script afterwards.

Usage:
    python 28_cut_pilot_remaining.py
"""
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
BATCHDIR = REPO / "data/annotation_batches"
DONE = REPO / "data/human_labels/trial100.jsonl"
ITEMS = REPO / "data/items.jsonl"
OUT = BATCHDIR / "pilot_remaining.jsonl"


def ids(path: Path) -> set[str]:
    return {json.loads(l)["item_id"] for l in path.open(encoding="utf-8") if l.strip()}


def main() -> None:
    done = ids(DONE)
    vt = {json.loads(l)["item_id"]: json.loads(l)["variant_type"]
          for l in ITEMS.open(encoding="utf-8")}

    rows = [l for l in (BATCHDIR / "pilot.jsonl").open(encoding="utf-8") if l.strip()]
    keep = [l for l in rows if json.loads(l)["item_id"] not in done]
    dropped = len(rows) - len(keep)
    assert dropped == len(done), f"pilot 中命中已标注 {dropped} 条，预期 {len(done)}"

    OUT.write_text("".join(keep), encoding="utf-8")

    kept_ids = {json.loads(l)["item_id"] for l in keep}
    by_type = dict(Counter(vt[i] for i in kept_ids).most_common())

    mpath = BATCHDIR / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    man["pilot_remaining"] = {
        "file": OUT.name,
        "n": len(keep),
        "by_type": by_type,
        "note": ("pilot.jsonl minus the 100 trial_100 items already annotated "
                 "(5 annotations each, 2026-08-30); ship this file, not pilot.jsonl"),
    }
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"pilot {len(rows)} − 已标注 {dropped} → {len(keep)} 条 → {OUT}")
    print(f"variant 分布: {by_type}")
    print(f"判定数（×5 人）: {5 * len(keep)}")
    print(f"manifest 已补 pilot_remaining 条目 → {mpath}")


if __name__ == "__main__":
    main()
