#!/usr/bin/env python3
"""Build a self-contained task-picker HTML from categorized candidates.

Selects up to N candidates per category (light near-dup removal, length
diversity), embeds them as JSON into a single double-clickable HTML file where
the author checks 40 per category and exports a selection JSON.

Usage:
    python 06_build_picker.py --in ../../data/candidates_categorized.jsonl \
        --out ../../annotation/task_picker.html --per-category 120
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

VALID = ["事实问答", "指令遵循", "推理", "摘要", "创意写作", "情感支持"]
SEED = 20260726


def norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text)[:30].lower()


def pick_diverse(rows, n):
    """Light near-dup removal by normalized prefix, then length-stratified sample."""
    seen, uniq = set(), []
    for r in rows:
        k = norm_key(r["query"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    if len(uniq) <= n:
        return uniq
    uniq.sort(key=lambda r: len(r["query"]))
    idx = [round(i * (len(uniq) - 1) / (n - 1)) for i in range(n)]
    return [uniq[i] for i in sorted(set(idx))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-category", type=int, default=120)
    ap.add_argument("--target", type=int, default=40, help="tasks to pick per category")
    args = ap.parse_args()

    rng = random.Random(SEED)
    by_cat = {c: [] for c in VALID}
    for line in args.infile.open(encoding="utf-8"):
        r = json.loads(line)
        if r["category"] in by_cat:
            by_cat[r["category"]].append(r)

    selected = {}
    for cat, rows in by_cat.items():
        rng.shuffle(rows)
        chosen = pick_diverse(rows, args.per_category)
        selected[cat] = [{"source_id": r["source_id"], "query": r["query"]} for r in chosen]
        print(f"{cat}: pool={len(rows)} shown={len(selected[cat])}")

    html = build_html(selected, args.target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def build_html(selected: dict, target: int) -> str:
    data_json = json.dumps(selected, ensure_ascii=False)
    return HTML_TEMPLATE.replace("__DATA__", data_json).replace("__TARGET__", str(target))


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>任务挑选</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", Arial, sans-serif; color: #1f2937; background: #f4f6f8; }
  .topbar { position: sticky; top: 0; z-index: 10; background: #fff; border-bottom: 1px solid #e2e8f0; padding: 10px 18px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .tab { padding: 6px 12px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; cursor: pointer; font-size: 14px; }
  .tab.active { background: #2563eb; color: #fff; border-color: #2563eb; }
  .tab .cnt { font-size: 12px; opacity: .8; }
  .tab.full { border-color: #16a34a; }
  .tab.full .cnt { color: #16a34a; font-weight: 700; }
  .tab.active.full .cnt { color: #dcfce7; }
  .spacer { flex: 1; }
  button.export { background: #16a34a; color: #fff; border: 0; border-radius: 6px; padding: 8px 16px; cursor: pointer; font-size: 14px; }
  .page { max-width: 960px; margin: 0 auto; padding: 16px 20px 80px; }
  .card { display: flex; gap: 10px; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; margin-bottom: 8px; cursor: pointer; }
  .card.checked { border-color: #16a34a; background: #f0fdf4; }
  .card input { margin-top: 3px; width: 18px; height: 18px; flex-shrink: 0; }
  .card .q { white-space: pre-wrap; line-height: 1.6; font-size: 14px; }
  .hint { color: #64748b; font-size: 13px; margin: 0 0 12px; }
</style>
</head>
<body>
<div class="topbar" id="tabs"></div>
<div class="page">
  <p class="hint" id="hint"></p>
  <div id="list"></div>
</div>
<script>
'use strict';
const DATA = __DATA__;
const TARGET = __TARGET__;
const CATS = Object.keys(DATA);
const LS_KEY = 'task_picker_selection_v1';
let active = CATS[0];
let picked = load();

function load() {
  try { return JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch { return {}; }
}
function persist() { localStorage.setItem(LS_KEY, JSON.stringify(picked)); }
function pickedSet(cat) { return new Set(picked[cat] || []); }

function renderTabs() {
  const bar = document.getElementById('tabs');
  bar.innerHTML = '';
  CATS.forEach(cat => {
    const n = (picked[cat] || []).length;
    const tab = document.createElement('div');
    tab.className = 'tab' + (cat === active ? ' active' : '') + (n >= TARGET ? ' full' : '');
    tab.innerHTML = cat + ' <span class="cnt">' + n + '/' + TARGET + '</span>';
    tab.onclick = () => { active = cat; render(); };
    bar.appendChild(tab);
  });
  const spacer = document.createElement('div'); spacer.className = 'spacer'; bar.appendChild(spacer);
  const btn = document.createElement('button'); btn.className = 'export'; btn.textContent = '导出 selection.json';
  btn.onclick = exportJson; bar.appendChild(btn);
}

function render() {
  renderTabs();
  const sel = pickedSet(active);
  document.getElementById('hint').textContent =
    active + '：候选 ' + DATA[active].length + ' 条，已选 ' + sel.size + '/' + TARGET + '（点整行切换；超过 ' + TARGET + ' 也可，导出后自行取舍）';
  const list = document.getElementById('list');
  list.innerHTML = '';
  DATA[active].forEach(item => {
    const card = document.createElement('div');
    card.className = 'card' + (sel.has(item.source_id) ? ' checked' : '');
    const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = sel.has(item.source_id);
    const q = document.createElement('div'); q.className = 'q'; q.textContent = item.query;
    card.append(cb, q);
    card.onclick = () => toggle(item.source_id);
    list.appendChild(card);
  });
  window.scrollTo(0, 0);
}

function toggle(id) {
  const arr = picked[active] || [];
  const i = arr.indexOf(id);
  if (i >= 0) arr.splice(i, 1); else arr.push(id);
  picked[active] = arr;
  persist();
  render();
}

function exportJson() {
  const blob = new Blob([JSON.stringify(picked, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'selection.json';
  a.click();
}

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
