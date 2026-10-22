#!/usr/bin/env python3
"""Build a read-only overview HTML of the 240 selected tasks for author review.

Grouped by category, shows query + topic + quality. No selection UI — just a
10-minute scan to flag anything unsuitable. Author reports task_ids to replace.

Usage:
    python 09_build_overview.py --tasks ../../data/tasks.jsonl \
        --out ../../annotation/tasks_overview.html
"""

import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

VALID = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    by_cat = defaultdict(list)
    for line in args.tasks.open(encoding="utf-8"):
        t = json.loads(line)
        by_cat[t["category"]].append(t)

    blocks = []
    for cat in VALID:
        rows = by_cat[cat]
        cards = "\n".join(
            f'<div class="card"><div class="id">{html.escape(t["task_id"])} '
            f'<span class="meta">· {html.escape(t.get("topic",""))} · q{t.get("sel_quality","")}</span></div>'
            f'<div class="q">{html.escape(t["query"])}</div></div>'
            for t in rows
        )
        blocks.append(f'<section id="{cat}"><h2>{cat}（{len(rows)}）</h2>{cards}</section>')

    nav = " ".join(f'<a href="#{c}">{c}</a>' for c in VALID)
    doc = TEMPLATE.replace("__NAV__", nav).replace("__BODY__", "\n".join(blocks))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc, encoding="utf-8")
    print(f"wrote {sum(len(v) for v in by_cat.values())} tasks -> {args.out}")
    return 0


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>任务总览（240）</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"
      integrity="sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"
        integrity="sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
        integrity="sha384-43gviWU0YVjaDtb/GhzOouOXtZMP/7XUzwPTstBeZFe/+rCMvRwr4yROQP43s0Xk" crossorigin="anonymous"
        onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});"></script>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", Arial, sans-serif; color: #1f2937; background: #f4f6f8; }
  .nav { position: sticky; top: 0; background: #fff; border-bottom: 1px solid #e2e8f0; padding: 10px 18px; display: flex; gap: 12px; flex-wrap: wrap; }
  .nav a { color: #2563eb; text-decoration: none; font-size: 14px; }
  .page { max-width: 900px; margin: 0 auto; padding: 8px 20px 60px; }
  h2 { margin: 22px 0 10px; font-size: 17px; border-left: 4px solid #2563eb; padding-left: 8px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; margin-bottom: 6px; }
  .id { font-size: 12px; color: #2563eb; font-family: ui-monospace, monospace; }
  .meta { color: #94a3b8; }
  .q { white-space: pre-wrap; line-height: 1.6; font-size: 14px; margin-top: 4px; }
</style></head>
<body>
<div class="nav">__NAV__</div>
<div class="page">__BODY__</div>
</body></html>
"""


if __name__ == "__main__":
    sys.exit(main())
