#!/usr/bin/env python3
"""Build the single-file HTML tool for the author's mutation spot-check
(Spec 02 §5): stratified 20% per operator, two checks per sampled unit --
(a) does it violate ONLY the target principle, (b) does it read like a
real-world rubric. Any operator with fail rate > 10% goes back for a prompt
fix and a full regeneration of that operator.

Units: M1-M4 -> one mutation row (shown against its gold criterion);
M5 -> one task group (coarse variants shown against the full gold set).

Same conventions as annotation/rubric_review.html: localStorage autosave
(key mutation_check_v1), 导出 mutation_check_result.json, 导入 restore.

Usage:
    python 24_build_mutcheck.py --rubrics ../../data/rubrics.jsonl \
        --mutations ../../data/mutations.jsonl --tasks ../../data/tasks.jsonl \
        --out ../../annotation/mutation_check.html
"""

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20260807
FRAC = 0.20
# bump when M5 texts are regenerated: old localStorage judgments for
# *_M5 uids would otherwise mis-attach to the new mutant texts
M5_RESET_ID = "m5fix-20260810"

OP_LABELS = {
    "M1": "M1 复合化（应仅违反原子性：连接词串联两件事，第二断言须真实相关）",
    "M2": "M2 主观化（应仅违反客观性：主观程度词替代具体值，主题不变）",
    "M3": "M3 去自包含（应仅违反自包含性：具体值换成『正确的/相应的』等指代）",
    "M4": "M4 负向化（应仅违反正向极性：一层双重否定包裹，语义严格等价）",
    "M5": "M5 粗粒化（应仅违反细粒度：少于原组的维度级整体评语，无具体值）",
}

TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"
      integrity="sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"
        integrity="sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
        integrity="sha384-43gviWU0YVjaDtb/GhzOouOXtZMP/7XUzwPTstBeZFe/+rCMvRwr4yROQP43s0Xk" crossorigin="anonymous"></script>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.6 -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background: #f5f6f8; color: #1f2328; }
  #app { display: flex; height: 100vh; }
  #side { width: 250px; overflow-y: auto; background: #fff; border-right: 1px solid #e2e5e9; padding: 12px; flex-shrink: 0; }
  .opitem { padding: 8px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 6px; border: 1px solid transparent; }
  .opitem:hover { background: #f0f2f5; }
  .opitem.cur { background: #dbeafe; border-color: #93c5fd; }
  .opitem b { display: block; }
  .opitem .st { font-size: 12px; color: #6b7280; }
  .failrate { font-weight: 700; }
  .failrate.bad { color: #dc2626; }
  .failrate.ok { color: #16a34a; }
  #main { flex: 1; overflow-y: auto; padding: 0 24px 120px; }
  #topbar { position: sticky; top: 0; background: #f5f6f8; padding: 12px 0; display: flex; gap: 10px; align-items: center; border-bottom: 1px solid #e2e5e9; margin-bottom: 12px; z-index: 5; }
  #progress { font-weight: 600; }
  button { border: 0; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; background: #e5e7eb; }
  button.export { background: #16a34a; color: #fff; }
  .opdef { background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 8px; padding: 8px 14px; margin-bottom: 12px; font-size: 13px; color: #3730a3; }
  .card { background: #fff; border: 1px solid #e2e5e9; border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; }
  .card.judged-pass { box-shadow: inset 3px 0 0 #22c55e; }
  .card.judged-fail { box-shadow: inset 3px 0 0 #dc2626; }
  .meta { color: #6b7280; font-size: 12px; margin-bottom: 6px; }
  .gold, .mut { padding: 8px 12px; border-radius: 8px; margin: 4px 0; }
  .gold { background: #f0fdf4; border: 1px solid #bbf7d0; }
  .mut { background: #fff7ed; border: 1px solid #fed7aa; }
  .gold::before { content: 'GOLD '; font-size: 11px; font-weight: 700; color: #15803d; }
  .mut::before { content: 'MUT '; font-size: 11px; font-weight: 700; color: #c2410c; }
  details { margin: 6px 0; }
  details > summary { cursor: pointer; font-size: 12px; color: #6b7280; }
  details pre { white-space: pre-wrap; word-break: break-word; font: inherit; background: #fafbfc; border: 1px solid #eef0f3; border-radius: 8px; padding: 8px 10px; font-size: 13px; max-height: 260px; overflow-y: auto; }
  .verdicts { display: flex; gap: 8px; margin-top: 8px; align-items: center; flex-wrap: wrap; }
  .vbtn { border: 1px solid #d7dade; background: #fff; }
  .vbtn.on.pass { background: #16a34a; color: #fff; border-color: #15803d; }
  .vbtn.on.fail { background: #dc2626; color: #fff; border-color: #b91c1c; }
  .verdicts input { flex: 1; min-width: 220px; border: 1px solid #d7dade; border-radius: 6px; padding: 6px 9px; font: inherit; }
</style>
</head>
<body>
<div id="app">
  <nav id="side"></nav>
  <div id="main">
    <div id="topbar">
      <span id="progress"></span>
      <span style="flex:1"></span>
      <label style="cursor:pointer;color:#2563eb;font-size:13px">导入<input type="file" id="imp" accept=".json" style="display:none"></label>
      <button class="export" id="exp">导出 __EXPORT_NAME__</button>
    </div>
    <div id="opdef" class="opdef"></div>
    <div id="cards"></div>
  </div>
</div>
<script>
const DATA = __DATA__;
const OP_LABELS = __OP_LABELS__;
const OPS = Object.keys(OP_LABELS).filter(op => DATA.some(u => u.op === op));
const LS_KEY = '__LS_KEY__';
const M5_RESET = '__M5_RESET__';
let state = {};
try { state = JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch {}
try {
  const done = JSON.parse(localStorage.getItem(LS_KEY + '_resets')) || [];
  if (M5_RESET && !done.includes(M5_RESET)) {
    let n = 0;
    for (const k of Object.keys(state)) if (k.endsWith('_M5')) { delete state[k]; n++; }
    done.push(M5_RESET);
    localStorage.setItem(LS_KEY + '_resets', JSON.stringify(done));
    localStorage.setItem(LS_KEY, JSON.stringify(state));
    if (n) alert('M5 突变已全量重生成（' + M5_RESET + '），你此前的 ' + n + ' 条 M5 判定已作废清除，请重新抽检 M5；M1–M4 判定不受影响。');
  }
} catch {}
let curOp = OPS[0];
function persist() { localStorage.setItem(LS_KEY, JSON.stringify(state)); renderSide(); renderProgress(); }
function opUnits(op) { return DATA.filter(u => u.op === op); }
function opStats(op) {
  const units = opUnits(op);
  let judged = 0, fail = 0;
  for (const u of units) {
    const s = state[u.uid];
    if (s && s.verdict) { judged++; if (s.verdict !== 'pass') fail++; }
  }
  return { total: units.length, judged, fail };
}
function renderSide() {
  const el = document.getElementById('side');
  el.innerHTML = '<div style="font-size:12px;color:#6b7280;margin-bottom:8px">抽检口径：(a) 是否只违反目标原则；(b) 是否像真实 rubric 写法。任一不满足 → 不合格。<b>任一算子不合格率 &gt; 10% → 修 prompt 全量重跑该算子。</b></div>';
  for (const op of OPS) {
    const st = opStats(op);
    const rate = st.judged ? (st.fail / st.judged) : 0;
    const d = document.createElement('div');
    d.className = 'opitem' + (op === curOp ? ' cur' : '');
    d.innerHTML = `<b>${op}</b><span class="st">${st.judged}/${st.total} 已判 · ` +
      `<span class="failrate ${rate > 0.1 ? 'bad' : 'ok'}">不合格 ${st.judged ? (rate * 100).toFixed(1) + '%' : '—'}</span></span>`;
    d.onclick = () => { curOp = op; renderMain(); renderSide(); document.getElementById('main').scrollTop = 0; };
    el.appendChild(d);
  }
}
function renderProgress() {
  let judged = 0;
  for (const u of DATA) if (state[u.uid] && state[u.uid].verdict) judged++;
  document.getElementById('progress').textContent = `已判 ${judged} / ${DATA.length}`;
}
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function verdictRow(u) {
  const s = state[u.uid] || {};
  const btn = (v, label, cls) =>
    `<button class="vbtn ${cls} ${s.verdict === v ? 'on ' + cls : ''}" data-v="${v}">${label}</button>`;
  return `<div class="verdicts">` +
    btn('pass', '合格', 'pass') +
    btn('fail_scope', '不合格·超范围', 'fail') +
    btn('fail_real', '不合格·不真实', 'fail') +
    `<input type="text" placeholder="备注（可选）" value="${esc(s.note || '')}"></div>`;
}
function renderMain() {
  document.getElementById('opdef').textContent = OP_LABELS[curOp];
  const el = document.getElementById('cards');
  el.innerHTML = '';
  for (const u of opUnits(curOp)) {
    const s = state[u.uid] || {};
    const card = document.createElement('div');
    card.className = 'card' + (s.verdict ? (s.verdict === 'pass' ? ' judged-pass' : ' judged-fail') : '');
    card.innerHTML = `
      <div class="meta">${u.uid} · ${u.category}</div>
      <details><summary>任务 query</summary><pre class="math">${esc(u.query)}</pre></details>
      ${u.gold.map(g => `<div class="gold math">${esc(g)}</div>`).join('')}
      ${u.mut.map(m => `<div class="mut math">${esc(m)}</div>`).join('')}
      ${verdictRow(u)}`;
    card.querySelectorAll('.vbtn').forEach(b => b.onclick = () => {
      state[u.uid] = state[u.uid] || {};
      state[u.uid].verdict = state[u.uid].verdict === b.dataset.v ? null : b.dataset.v;
      persist();
      card.className = 'card' + (state[u.uid].verdict ? (state[u.uid].verdict === 'pass' ? ' judged-pass' : ' judged-fail') : '');
      card.querySelectorAll('.vbtn').forEach(x => x.classList.toggle('on', x.dataset.v === state[u.uid].verdict));
    });
    card.querySelector('input[type=text]').oninput = e => {
      state[u.uid] = state[u.uid] || {};
      state[u.uid].note = e.target.value; persist();
    };
    el.appendChild(card);
  }
  if (window.renderMathInElement) {
    el.querySelectorAll('.math').forEach(n => renderMathInElement(n, {
      delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false},
                   {left: '\\(', right: '\\)', display: false}, {left: '\\[', right: '\\]', display: true}],
      throwOnError: false }));
  }
}
document.getElementById('exp').onclick = () => {
  const blob = new Blob([JSON.stringify(state, null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = '__EXPORT_NAME__';
  a.click();
};
document.getElementById('imp').onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  f.text().then(txt => { state = JSON.parse(txt); persist(); renderMain(); alert('已导入并覆盖本地进度'); });
};
renderSide(); renderProgress(); renderMain();
window.addEventListener('load', () => { renderMain(); });
</script>
</body>
</html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--mutations", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ops", default="M1,M2,M3,M4,M5",
                    help="comma list of operators to include")
    ap.add_argument("--frac", type=float, default=FRAC,
                    help="sampling fraction per operator (1.0 = full)")
    ap.add_argument("--exclude", type=Path, default=None,
                    help="file with unit uids to exclude (one per line, or a "
                         "mutation_check_result.json whose keys are uids)")
    ap.add_argument("--ls-key", default="mutation_check_v1",
                    help="localStorage key; use a fresh key for a new review "
                         "round so judgments do not mix")
    ap.add_argument("--title", default="突变抽检 · 20% 分层")
    ap.add_argument("--export-name", default="mutation_check_result.json")
    args = ap.parse_args()

    sel_ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    excluded: set = set()
    if args.exclude:
        txt = args.exclude.read_text(encoding="utf-8").strip()
        if txt.startswith("{"):
            excluded = set(json.loads(txt))
        else:
            excluded = {l.split("\t")[0].strip() for l in txt.splitlines()
                        if l.strip() and not l.startswith("#")}

    tasks = {json.loads(l)["task_id"]: json.loads(l)
             for l in args.tasks.open(encoding="utf-8")}
    gold = {json.loads(l)["criterion_id"]: json.loads(l)
            for l in args.rubrics.open(encoding="utf-8")}
    gold_by_task = defaultdict(list)
    for g in gold.values():
        gold_by_task[g["task_id"]].append(g)
    muts = [json.loads(l) for l in args.mutations.open(encoding="utf-8")]

    rng = random.Random(SEED)
    units = []
    by_op = defaultdict(list)
    for m in muts:
        by_op[m["variant_type"]].append(m)
    for op in ("M1", "M2", "M3", "M4"):
        if op not in sel_ops:
            continue
        pool = [m for m in by_op[op] if m["mutation_id"] not in excluded]
        rng.shuffle(pool)
        for m in pool[:math.ceil(len(pool) * args.frac)]:
            t = tasks[m["task_id"]]
            units.append({"uid": m["mutation_id"], "op": op,
                          "category": t["category"], "query": t["query"],
                          "gold": [gold[m["criterion_id"]]["text"]],
                          "mut": [m["text"]]})
    m5_by_task = defaultdict(list)
    for m in by_op["M5"]:
        m5_by_task[m["task_id"]].append(m)
    tids = [t for t in sorted(m5_by_task) if f"{t}_M5" not in excluded] \
        if "M5" in sel_ops else []
    rng.shuffle(tids)
    for tid in tids[:math.ceil(len(tids) * args.frac)]:
        t = tasks[tid]
        units.append({"uid": f"{tid}_M5", "op": "M5",
                      "category": t["category"], "query": t["query"],
                      "gold": [g["text"] for g in gold_by_task[tid]],
                      "mut": [m["text"] for m in
                              sorted(m5_by_task[tid], key=lambda m: m["mutation_id"])]})

    units.sort(key=lambda u: (u["op"], u["uid"]))
    payload = json.dumps(units, ensure_ascii=False).replace("</", "<\\/")
    args.out.write_text(
        TEMPLATE.replace("__DATA__", payload)
                .replace("__OP_LABELS__", json.dumps(OP_LABELS, ensure_ascii=False))
                .replace("__M5_RESET__",
                         M5_RESET_ID if args.ls_key == "mutation_check_v1" else "")
                .replace("__TITLE__", args.title)
                .replace("__LS_KEY__", args.ls_key)
                .replace("__EXPORT_NAME__", args.export_name),
        encoding="utf-8")
    n_by_op = defaultdict(int)
    for u in units:
        n_by_op[u["op"]] += 1
    print(f"wrote {len(units)} spot-check units -> {args.out}")
    print("  by op:", dict(n_by_op))
    return 0


if __name__ == "__main__":
    sys.exit(main())
