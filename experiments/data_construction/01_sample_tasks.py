#!/usr/bin/env python3
"""Sample candidate Chinese queries from WildChat-1M (ODC-BY).

Streams the dataset, keeps single-turn non-toxic non-redacted Chinese
conversations, applies length / dedupe / PII filters, and writes a candidate
pool for LLM categorization (02) and author curation.

Usage:
    python 01_sample_tasks.py --target 5000 --out ../../data/candidates.jsonl
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MIN_LEN = 20
MAX_LEN = 2000

# Conservative PII patterns: better to drop a good query than leak PII.
PII_PATTERNS = [
    re.compile(r"1[3-9]\d{9}"),                          # CN mobile
    re.compile(r"\b\d{17}[\dXx]\b"),                     # CN national ID
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),              # email
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),               # card-like digit runs
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def has_pii(text: str) -> bool:
    return any(p.search(text) for p in PII_PATTERNS)


def first_user_message(conv) -> str | None:
    for msg in conv:
        if msg.get("role") == "user":
            return (msg.get("content") or "").strip()
    return None


def keep(record) -> str | None:
    """Return the query text if the record passes all filters, else None."""
    if record.get("language") != "Chinese":
        return None
    if record.get("turn") != 1:
        return None
    if record.get("toxic") or record.get("redacted"):
        return None
    query = first_user_message(record.get("conversation") or [])
    if not query or not (MIN_LEN <= len(query) <= MAX_LEN):
        return None
    if has_pii(query):
        return None
    return query


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000, help="candidate pool size")
    ap.add_argument("--max-scan", type=int, default=2_000_000, help="max records to scan")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--local-dir", type=Path, default=None,
                    help="dir with pre-downloaded WildChat parquet shards (much faster than streaming)")
    args = ap.parse_args()

    from datasets import load_dataset  # deferred: slow import

    if args.local_dir:
        files = sorted(str(p) for p in args.local_dir.glob("*.parquet"))
        if not files:
            print(f"no parquet files in {args.local_dir}", file=sys.stderr)
            return 1
        stream = load_dataset("parquet", data_files=files, split="train", streaming=True)
    else:
        stream = load_dataset("allenai/WildChat-1M", split="train", streaming=True)

    seen: set[str] = set()
    stats = {"scanned": 0, "kept": 0, "dup": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8") as f:
        for record in stream:
            stats["scanned"] += 1
            if stats["scanned"] > args.max_scan or stats["kept"] >= args.target:
                break
            query = keep(record)
            if query is None:
                continue
            digest = hashlib.sha256(normalize(query).encode()).hexdigest()
            if digest in seen:
                stats["dup"] += 1
                continue
            seen.add(digest)
            stats["kept"] += 1
            f.write(json.dumps({
                "source_id": record.get("conversation_hash"),
                "query": query,
                "lang": "zh",
                "source": "WildChat-1M",
                "wildchat_ts": str(record.get("timestamp")),
            }, ensure_ascii=False) + "\n")
            if stats["kept"] % 500 == 0:
                print(f"kept={stats['kept']} scanned={stats['scanned']}", flush=True)

    print(json.dumps(stats, ensure_ascii=False))
    return 0 if stats["kept"] >= args.target else 1


if __name__ == "__main__":
    sys.exit(main())
