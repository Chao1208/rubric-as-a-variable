#!/usr/bin/env python3
"""Build the single-file HTML rubric review tool (replaces the markdown
review files -- author request 2026-07-29: HTML is easier to operate).

Embeds all 240 tasks + both responses + both draft sets, merged into ONE
candidate pool per task (author request 2026-07-30): fable and sol criteria
that state the same thing are paired adjacent (bigram overlap >= 0.35)
so the author picks the better wording; a pair is also a two-model consensus
signal for tasks outside the author's expertise. All rows start unchecked;
the author checks 5-7 into the final set, edits text in place, adds manual
rows, and marks each task done. State autosaves to localStorage
(same convention as task_picker.html); 导出 downloads rubric_review_result.json
which the recovery script turns into rubrics.jsonl (orig text kept per row
for the draft-vs-final edit-rate stat).

Usage:
    python 19_build_review_html.py --tasks ../../data/tasks.jsonl \
        --responses ../../data/responses.jsonl \
        --drafts ../../data/rubrics.draft.jsonl \
        --refdrafts ../../data/rubrics.draft.gpt56sol.jsonl \
        --out ../../annotation/rubric_review.html
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Rubric 审校 · 240 任务</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css"
      integrity="sha384-nB0miv6/jRmo5UMMR1wu3Gz6NLsoTkbqJghGIsx//Rlm+ZU03BU6SQNC66uf4l5+" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"
        integrity="sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
        integrity="sha384-43gviWU0YVjaDtb/GhzOouOXtZMP/7XUzwPTstBeZFe/+rCMvRwr4yROQP43s0Xk" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js"
        integrity="sha256-Ffq85bZYmLMrA/XtJen4kacprUwNbYdxEKd0SqhHqJQ=" crossorigin="anonymous"></script>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.6 -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; background: #f5f6f8; color: #1f2328; }
  #app { display: flex; height: 100vh; }
  #side { width: 230px; overflow-y: auto; background: #fff; border-right: 1px solid #e2e5e9; padding: 8px; flex-shrink: 0; }
  #side h3 { font-size: 12px; color: #6b7280; margin: 12px 4px 4px; }
  .titem { display: flex; align-items: center; gap: 6px; padding: 3px 6px; border-radius: 5px; cursor: pointer; font-size: 12px; }
  .titem:hover { background: #f0f2f5; }
  .titem.cur { background: #dbeafe; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: #d1d5db; flex-shrink: 0; }
  .dot.touched { background: #f59e0b; }
  .dot.done { background: #16a34a; }
  #main { flex: 1; display: flex; flex-direction: column; overflow: hidden; padding: 0 24px; }
  #task { flex: 1; overflow: hidden; }
  .cols { display: flex; gap: 4px; height: 100%; }
  .col { flex: 1; min-width: 0; overflow-y: auto; padding: 2px 6px 120px 0; }
  #leftcol { flex: 1.12; }
  .splitter { flex: 0 0 6px; cursor: col-resize; background: transparent; position: relative; }
  .splitter::after { content: ''; position: absolute; left: 2px; top: 0; bottom: 0; width: 2px; background: #e2e5e9; border-radius: 2px; }
  .splitter:hover::after, .splitter.drag::after { background: #93c5fd; }
  body.resizing { cursor: col-resize; user-select: none; }
  mark.srchl { background: #fdba74; color: #7c2d12; border-radius: 3px; padding: 0 1px; }
  .hlbtn { font-size: 11px; padding: 2px 7px; border-radius: 999px; border: 1px solid #d7dade; background: #fff; cursor: pointer; white-space: nowrap; margin-top: 6px; }
  .hlbtn.on { background: #fdba74; border-color: #fb923c; color: #7c2d12; }
  #topbar { flex-shrink: 0; background: #f5f6f8; padding: 12px 0; display: flex; gap: 10px; align-items: center; border-bottom: 1px solid #e2e5e9; margin-bottom: 12px; }
  #progress { font-weight: 600; }
  button { border: 0; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; background: #e5e7eb; }
  button.primary { background: #2563eb; color: #fff; }
  button.export { background: #16a34a; color: #fff; }
  button.ghost { background: transparent; color: #2563eb; }
  .card { background: #fff; border: 1px solid #e2e5e9; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; }
  .meta { color: #6b7280; font-size: 12px; }
  pre.qtext { white-space: pre-wrap; word-break: break-word; font: inherit; margin: 6px 0 0; }
  details > summary { cursor: pointer; font-weight: 600; color: #374151; }
  details pre { white-space: pre-wrap; word-break: break-word; font: inherit; background: #fafbfc; border: 1px solid #eef0f3; border-radius: 8px; padding: 10px 12px; }
  .md { background: #fafbfc; border: 1px solid #eef0f3; border-radius: 8px; padding: 10px 14px; overflow-x: auto; }
  .md h1, .md h2, .md h3, .md h4 { font-size: 15px; margin: 12px 0 4px; }
  .md h1 { font-size: 17px; } .md h2 { font-size: 16px; }
  .md ul, .md ol { margin: 4px 0; padding-left: 22px; }
  .md li { margin: 2px 0; }
  .md table { border-collapse: collapse; margin: 8px 0; }
  .md th, .md td { border: 1px solid #dfe3e8; padding: 4px 10px; }
  .md pre { background: #f1f2f4; border: none; padding: 8px 10px; border-radius: 6px; overflow-x: auto; white-space: pre; }
  .md code { background: #f1f2f4; padding: 1px 4px; border-radius: 4px; font-size: 13px; }
  .md pre code { background: none; padding: 0; }
  .md blockquote { border-left: 3px solid #dfe3e8; margin: 8px 0; padding: 2px 12px; color: #555; }
  .md p { margin: 6px 0; }
  .cons { background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 8px 12px; margin-top: 8px; font-size: 13px; }
  .crow { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-start; padding: 8px 6px; border-bottom: 1px dashed #eceef1; }
  .crow.on { background: #f0fdf4; box-shadow: inset 3px 0 0 #22c55e; }
  .pgroup { border: 1px solid #dbe3ff; background: #f8faff; border-radius: 8px; margin: 8px 0; padding: 0 4px; }
  .pglabel { font-size: 11px; color: #6366f1; padding: 5px 6px 0; }
  .src.sol { color: #0d9488; font-weight: 600; }
  .src.fable { color: #7c3aed; font-weight: 600; }
  .tag.gj { cursor: help; }
  .tag.gj.k { background: #dcfce7; color: #15803d; border-color: #86efac; }
  .tag.gj.d { background: #fee2e2; color: #b91c1c; border-color: #fca5a5; }
  .tag.gj.u { background: #fef3c7; color: #b45309; border-color: #fcd34d; }
  .crow textarea { flex: 1; resize: none; overflow: hidden; border: 1px solid #d7dade; border-radius: 6px; padding: 6px 9px; font: inherit; min-height: 34px; }
  .crow textarea:focus { outline: 2px solid #93c5fd; border-color: transparent; }
  .tag { font-size: 11px; padding: 2px 7px; border-radius: 999px; cursor: pointer; user-select: none; white-space: nowrap; border: 1px solid transparent; margin-top: 7px; }
  .tagcol { display: flex; flex-direction: column; gap: 4px; align-items: stretch; flex-shrink: 0; }
  .tagcol .tag, .tagcol .hlbtn { margin-top: 0; text-align: center; }
  .tag.pol.pos { background: #dcfce7; color: #15803d; }
  .tag.pol.neg { background: #fee2e2; color: #b91c1c; }
  .tag.anc { background: #f3f4f6; color: #9ca3af; }
  .tag.anc.on { background: #1d4ed8; color: #fff; font-weight: 700; border-color: #1e3a8a; }
  .anchint { flex-basis: 100%; margin-left: 74px; font-size: 12px; color: #6b7280; line-height: 1.9; }
  .anchint mark { background: #fef08a; color: #713f12; padding: 0 5px; border-radius: 4px; margin-right: 2px; }
  .anchint.warn { color: #b45309; }
  .refrow .anchint { margin-left: 40px; }
  .src { font-size: 11px; color: #9ca3af; margin-top: 9px; width: 42px; flex-shrink: 0; }
  .keep { margin-top: 10px; }
  .refrow { display: flex; flex-wrap: wrap; gap: 8px; align-items: flex-start; padding: 6px; border-bottom: 1px dashed #eceef1; font-size: 13px; color: #4b5563; }
  .refrow .txt { flex: 1; }
  #cnt { font-weight: 600; }
  #cnt.ok { color: #16a34a; } #cnt.bad { color: #dc2626; }
  .donebtn { margin-top: 10px; }
</style>
</head>
<body>
<div id="app">
  <nav id="side"></nav>
  <div class="splitter" id="sp-side"></div>
  <div id="main">
    <div id="topbar">
      <span id="progress"></span>
      <button id="prev">← 上一条</button>
      <button id="next" class="primary">下一条 →</button>
      <span style="flex:1"></span>
      <label class="ghost" style="cursor:pointer;color:#2563eb;font-size:13px">导入<input type="file" id="imp" accept=".json" style="display:none"></label>
      <button class="export" id="exp">导出 rubric_review_result.json</button>
    </div>
    <div id="task"></div>
  </div>
</div>
<script>window.JUDGES = __JUDGES__;
const DATA = __DATA__;</script>
<script>
const LS_KEY = 'rubric_review_v1';
let state = {};
try { state = JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch {}
let cur = 0;
const byId = Object.fromEntries(DATA.map((t, i) => [t.task_id, i]));

function ensure(t) {
  // migrate untouched states to the current pool defaults; anything the
  // author edited, checked, or marked done is left alone.
  // old format: fable-only list, all pre-checked, no pair field.
  // pristine merged-pool format: nothing checked, nothing edited.
  const s0 = state[t.task_id];
  if (s0 && !s0.done && s0.criteria.length && (
      s0.criteria.every(c => c.pair === undefined && c.keep && c.text === c.orig) ||
      s0.criteria.every(c => !c.keep && c.text === c.orig && c.source !== 'manual'))) {
    delete state[t.task_id];
  }
  if (!state[t.task_id]) {
    state[t.task_id] = { done: false, criteria: t.cands.map(c => (
      { text: c.text, polarity: c.polarity, anchor: c.anchor, source: c.source,
        pair: c.pair, orig: c.text, keep: !!c.pre })) };
  }
  return state[t.task_id];
}
function persist() { localStorage.setItem(LS_KEY, JSON.stringify(state)); renderSide(); renderProgress(); }
function status(t) {
  const s = state[t.task_id];
  if (!s) return '';
  return s.done ? 'done' : 'touched';
}
function renderProgress() {
  const done = DATA.filter(t => state[t.task_id] && state[t.task_id].done).length;
  document.getElementById('progress').textContent = `已定稿 ${done} / ${DATA.length}`;
}
function renderSide() {
  const el = document.getElementById('side');
  el.innerHTML = '';
  let lastCat = null;
  DATA.forEach((t, i) => {
    if (t.category !== lastCat) {
      lastCat = t.category;
      const h = document.createElement('h3'); h.textContent = t.category; el.appendChild(h);
    }
    const d = document.createElement('div');
    d.className = 'titem' + (i === cur ? ' cur' : '');
    d.innerHTML = `<span class="dot ${status(t)}"></span>${t.task_id}`;
    d.onclick = () => { cur = i; renderTask(); renderSide(); };
    el.appendChild(d);
  });
}
function autosize(ta) { ta.style.height = 'auto'; ta.style.height = ta.scrollHeight + 'px'; }
function gjBadge(t, c) {
  const g = t.gj && t.gj[c.orig];
  if (!g) return '';
  const cls = g.verdict === 'keep' ? 'k' : (g.verdict === 'drop' ? 'd' : 'u');
  const names = {keep: '荐', drop: '弃', unsure: '疑', split: '分歧'};
  const lbl = (g.pick ? '★' : '') + 'G·' + (names[g.verdict] || g.verdict);
  const fact = {verified: '事实已核', wrong: '事实有误', cannot_verify: '无法核实', na: ''}[g.fact] || '';
  const tip = [fact, g.reason || ''].filter(Boolean).join('；');
  return `<span class="tag gj ${cls}" title="${esc(tip)}">${lbl}</span>`;
}
function srcName(c) {
  const s = c.source || '';
  return s.includes('sol') ? 'sol' : (s.includes('fable') ? 'fable' : '手写');
}
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
// extract checkable fact fragments, in priority order: math delimiters, quoted
// strings, enumerated lists (x、y、z), Chinese numeral + measure word, and runs
// of math-ish characters that carry a digit / math symbol / capitalized name
const FRAG_RE = /\$\$[\s\S]+?\$\$|\$[^\n$]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|[「“][^」”\n]{1,40}[」”]|"[^"\n]{2,40}"|《[^》\n]{1,30}》|(?:[^\s，。;；：、()（）]{2,10}、){2,}[^\s，。;；：、()（）]{2,10}|[一二三四五六七八九十百千两]+(?:个|条|项|部分|章|段|点|步|类|种|款|方面|要素|字|句|行)|[0-9()\[\]{}^_+\-*\/=.,:%‰°℃℉a-zA-Z√πΣ∫≈≤≥≠±·⁄−×÷⋅′″⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉ ]{1,50}/g;
const CJK_UNIT = /^(?:字|个|条|项|部分|章|段|点|步|类|种|款|人|天|年|月|日|元|万|亿|米|页|句|行|分钟|小时|秒|倍|名|只|台|辆|吨|克|升|届|岁|次)/;
function factFragments(text) {
  const seen = new Set(), out = [];
  for (const m of (text || '').matchAll(FRAG_RE)) {
    let f = m[0];
    if (!/[一-龥「“《$\\]/.test(f)) {
      // generic math-ish run: trim edge punctuation, attach CJK unit suffix,
      // then require a checkable core (number, math symbol, or proper name)
      f = f.replace(/^[\s.,:;*+\-\/=)\]}]+/, '').replace(/[\s.,:;*+\-\/=(\[{]+$/, '');
      if (/[\d%]$/.test(f)) f += (text.slice(m.index + m[0].length).match(CJK_UNIT) || [''])[0];
      if (!/\d|[√πΣ∫≈≤≥≠±−×÷⁰¹²³⁴⁵⁶⁷⁸⁹]|[A-Z]{2}|^[A-Z][a-z]+|[a-z][A-Z]|[A-Za-z]_[A-Za-z]|[A-Za-z]\.[A-Za-z]|\w\(/.test(f)) continue;
    }
    f = f.trim();
    // bare small integers with no unit/decimal carry no guidance value
    if (!f || seen.has(f) || /^[-+]?\d{1,2}$/.test(f) || /^一/.test(f)) continue;
    seen.add(f); out.push(f);
    if (out.length >= 6) break;
  }
  return out;
}
function ancHint(c) {
  if (!c.anchor) return '';
  const frags = factFragments(c.text);
  return frags.length
    ? `<div class="anchint math">可核对片段：${frags.map(f => '<mark>' + esc(f) + '</mark>').join(' ')}</div>`
    : `<div class="anchint warn">⚠ 未自动检出可核对片段（专名/定性事实可能识别不到）——请确认锚点属性是否恰当</div>`;
}
function clearHighlight() {
  document.querySelectorAll('mark.srchl').forEach(m => {
    m.replaceWith(document.createTextNode(m.textContent));
  });
  document.querySelectorAll('#mdA, #mdB').forEach(n => n.normalize());
}
const nfkc = s => s.normalize('NFKC');
function applyHighlight(t) {
  clearHighlight();
  if (!hl || hl.taskId !== t.task_id) { hl = null; return; }
  const frags = factFragments(hl.text).map(f =>
    f.replace(/^[$「“《"]|[$」”》"]$/g, '').trim()).filter(f => f.length >= 2);
  if (!frags.length) return;
  let first = null;
  for (const box of document.querySelectorAll('#mdA, #mdB')) {
    const walker = document.createTreeWalker(box, NodeFilter.SHOW_TEXT, {
      acceptNode: n => n.parentElement.closest('.katex, mark') ?
        NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT });
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    for (const node of nodes) {
      const raw = node.textContent, folded = nfkc(raw);
      for (const f of frags) {
        const i = raw.indexOf(f) >= 0 ? raw.indexOf(f) : folded.indexOf(nfkc(f));
        if (i < 0) continue;
        const m = document.createElement('mark');
        m.className = 'srchl';
        const range = document.createRange();
        range.setStart(node, i); range.setEnd(node, Math.min(i + f.length, raw.length));
        try { range.surroundContents(m); } catch { continue; }
        if (!first) first = m;
        break;
      }
    }
  }
  if (first) first.scrollIntoView({ block: 'center', behavior: 'smooth' });
  return document.querySelectorAll('mark.srchl').length;
}
function mdRender(text) {
  if (!window.marked) return '<pre style="white-space:pre-wrap">' + esc(text) + '</pre>';
  // shield math from the markdown parser, restore escaped afterwards
  const store = [];
  const prot = text.replace(/(\$\$[\s\S]+?\$\$|\$[^\n$]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\])/g,
    m => { store.push(m); return 'MATHSLOT' + (store.length - 1) + 'TOLSHTAM'; });
  const out = marked.parse(prot, {breaks: true});
  return out.replace(/MATHSLOT(\d+)TOLSHTAM/g, (_, i) => esc(store[+i]));
}

let hl = null;  // {taskId, key} of the criterion highlighted in the source

const LAYOUT_KEY = 'rubric_review_layout';
let layout = {};
try { layout = JSON.parse(localStorage.getItem(LAYOUT_KEY) || '{}'); } catch {}
function saveLayout() { localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); }
function applyLayout() {
  if (layout.side) document.getElementById('side').style.width = layout.side + 'px';
  const lc = document.getElementById('leftcol');
  if (lc && layout.left) { lc.style.flex = 'none'; lc.style.width = layout.left + 'px'; }
}
function bindSplitter(sp, getWidth, setWidth, min, max) {
  if (!sp || sp._bound) return;
  sp._bound = true;
  sp.addEventListener('mousedown', e => {
    e.preventDefault();
    const x0 = e.clientX, w0 = getWidth();
    sp.classList.add('drag'); document.body.classList.add('resizing');
    const move = ev => setWidth(Math.max(min, Math.min(max, w0 + ev.clientX - x0)));
    const up = () => {
      sp.classList.remove('drag'); document.body.classList.remove('resizing');
      document.removeEventListener('mousemove', move);
      document.removeEventListener('mouseup', up);
      saveLayout();
    };
    document.addEventListener('mousemove', move);
    document.addEventListener('mouseup', up);
  });
}
function bindSplitters() {
  const side = document.getElementById('side');
  bindSplitter(document.getElementById('sp-side'),
    () => side.getBoundingClientRect().width,
    w => { side.style.width = w + 'px'; layout.side = Math.round(w); },
    140, 480);
  const lc = document.getElementById('leftcol');
  if (lc) bindSplitter(document.getElementById('sp-cols'),
    () => lc.getBoundingClientRect().width,
    w => { lc.style.flex = 'none'; lc.style.width = w + 'px'; layout.left = Math.round(w); },
    280, window.innerWidth - 420);
}
function renderTask(keepScroll) {
  const lc = document.getElementById('leftcol'), rc = document.getElementById('rightcol');
  const scrollL = lc ? lc.scrollTop : 0, scrollR = rc ? rc.scrollTop : 0;
  const t = DATA[cur];
  const s = ensure(t);
  const el = document.getElementById('task');
  const kept = s.criteria.filter(c => c.keep).length;
  el.innerHTML = `
  <div class="cols">
  <div class="col" id="leftcol">
  <div class="card">
    <div class="meta">${t.task_id} · ${t.category} · ${esc(t.topic || '')}</div>
    <pre class="qtext math">${esc(t.query)}</pre>
    ${t.if_constraints && t.if_constraints.length ? `<div class="cons"><b>显式约束</b>（每条须有对应 criterion）：<ol style="margin:4px 0 0;padding-left:20px">${t.if_constraints.map(c => `<li>${esc(c)}</li>`).join('')}</ol></div>` : ''}
  </div>
  <div class="card">
    <details open><summary>Response A（strong · ${esc(t.strong_model)}）</summary><div class="md math" id="mdA">${mdRender(t.resp_strong)}</div></details>
    <details open style="margin-top:8px"><summary>Response B（weak · ${esc(t.weak_model)}）</summary><div class="md math" id="mdB">${mdRender(t.resp_weak)}</div></details>
  </div>
  </div>
  <div class="splitter" id="sp-cols"></div>
  <div class="col" id="rightcol">
  <div class="card">
    <b>候选池 · fable + sol 合并</b>（已入选 <span id="cnt" class="${kept >= 5 && kept <= 7 ? 'ok' : 'bad'}">${kept}</span> / 目标 5–7 条；勾选 = 入选定稿；蓝框内两条为两模型的近似判据——互为佐证，择优勾选一条即可；文字可直接改）${t.gj ? '<div style="font-size:12px;color:#6b7280;margin-top:4px">G = 多模型预判共识（${(window.JUDGES||[]).join(' / ')}）：<span class="tag gj k">G·荐</span> <span class="tag gj d">G·弃</span> = 多数一致，<span class="tag gj u">G·分歧</span> = 无多数（悬停看各家理由），★ = 多数推荐入选（已按此预勾选：配对去重、按票数截到 ≤7 条，可自由增删）。预判仅供参考，定稿以你为准。</div>' : ''}
    <div id="crows"></div>
    <button id="addrow" style="margin-top:8px">＋ 手写新增</button>
    <button id="markdone" class="donebtn ${s.done ? '' : 'primary'}">${s.done ? '✓ 已定稿（点击取消）' : '标记定稿，下一条'}</button>
  </div>
  </div>
  </div>`;

  const rows = el.querySelector('#crows');
  let host = rows, lastPair = -1;
  s.criteria.forEach((c, idx) => {
    const p = (c.pair === undefined || c.pair === null) ? -1 : c.pair;
    if (p >= 0 && p !== lastPair) {
      host = document.createElement('div');
      host.className = 'pgroup';
      host.innerHTML = '<div class="pglabel">两模型近似判据 · 双模一致，择优选一</div>';
      rows.appendChild(host);
    } else if (p < 0) host = rows;
    lastPair = p;
    const r = document.createElement('div');
    r.className = 'crow' + (c.keep ? ' on' : '');
    r.innerHTML = `
      <input type="checkbox" class="keep" ${c.keep ? 'checked' : ''} title="入选">
      <span class="src ${srcName(c) === '手写' ? 'manual' : srcName(c)}">${srcName(c)}</span>
      <textarea>${esc(c.text)}</textarea>
      <span class="tagcol">
      <span class="tag pol ${c.polarity === 'positive' ? 'pos' : 'neg'}">${c.polarity === 'positive' ? '正向' : '负向'}</span>
      <span class="tag anc ${c.anchor ? 'on' : ''}">${c.anchor ? '⚓ ' : ''}锚点</span>${c.anchor ? `<button class="hlbtn ${hl && hl.taskId === t.task_id && hl.key === c.orig ? 'on' : ''}" title="在左侧原文中高亮该锚点的可核对片段">原文</button>` : ''}${gjBadge(t, c)}
      </span>${ancHint(c)}`;
    const keep = r.children[0], ta = r.children[2],
          pol = r.querySelector('.tag.pol'), anc = r.querySelector('.tag.anc');
    const hlb = r.querySelector('.hlbtn');
    if (hlb) hlb.onclick = () => {
      const on = hl && hl.taskId === t.task_id && hl.key === c.orig;
      hl = on ? null : { taskId: t.task_id, key: c.orig, text: c.text };
      const n = applyHighlight(t) || 0;
      document.querySelectorAll('#crows .hlbtn').forEach(b => { b.classList.remove('on'); b.textContent = '原文'; });
      if (!on) { hlb.classList.add('on'); if (n) { hlb.textContent = `原文·${n}处`; } else { hlb.textContent = '原文·未命中'; hlb.title = '未找到可匹配文本(公式经渲染后无法文本匹配,请肉眼定位)'; } }
    };
    keep.onchange = () => { c.keep = keep.checked; persist(); renderTask(true); };
    ta.oninput = () => {
      c.text = ta.value; autosize(ta); persist();
      const old = r.querySelector('.anchint');
      if (old) { const w = document.createElement('div'); w.innerHTML = ancHint(c); old.replaceWith(w.firstElementChild); }
    };
    pol.onclick = () => { c.polarity = c.polarity === 'positive' ? 'negative' : 'positive'; persist(); renderTask(true); };
    anc.onclick = () => { c.anchor = !c.anchor; persist(); renderTask(true); };
    host.appendChild(r);
    autosize(ta);
  });

  el.querySelector('#addrow').onclick = () => {
    s.criteria.push({ text: '', polarity: 'positive', anchor: false, source: 'manual', pair: -1, orig: '', keep: true });
    persist(); renderTask(true);
    const tas = el.querySelectorAll('#crows textarea'); tas[tas.length - 1].focus();
  };
  el.querySelector('#markdone').onclick = () => {
    if (!s.done) {
      const k = s.criteria.filter(c => c.keep).length;
      if (k < 5 || k > 7) { if (!confirm(`当前保留 ${k} 条（目标 5–7）。仍标记定稿？`)) return; }
      s.done = true; persist();
      const nxt = DATA.findIndex((t2, i2) => i2 > cur && !(state[t2.task_id] && state[t2.task_id].done));
      cur = nxt >= 0 ? nxt : cur; renderTask(); renderSide();
    } else { s.done = false; persist(); renderTask(true); }
  };
  if (window.renderMathInElement) {
    el.querySelectorAll('.math').forEach(n => renderMathInElement(n, {
      delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false},
                   {left: '\\(', right: '\\)', display: false}, {left: '\\[', right: '\\]', display: true}],
      throwOnError: false }));
  }
  applyLayout(); bindSplitters();
  const lc2 = document.getElementById('leftcol'), rc2 = document.getElementById('rightcol');
  if (keepScroll) { lc2.scrollTop = scrollL; rc2.scrollTop = scrollR; }
  if (hl && hl.taskId === t.task_id) applyHighlight(t); else hl = null;
}
document.getElementById('prev').onclick = () => { cur = Math.max(0, cur - 1); renderTask(); renderSide(); };
document.getElementById('next').onclick = () => { cur = Math.min(DATA.length - 1, cur + 1); renderTask(); renderSide(); };
document.getElementById('exp').onclick = () => {
  const blob = new Blob([JSON.stringify(state, null, 1)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'rubric_review_result.json';
  a.click();
};
document.getElementById('imp').onchange = (e) => {
  const f = e.target.files[0];
  if (!f) return;
  f.text().then(txt => {
    state = JSON.parse(txt);
    persist(); renderTask(); renderSide();
    alert('已导入并覆盖本地进度');
  });
};
renderSide(); renderProgress(); renderTask();
// initial render runs before the deferred marked/katex scripts execute;
// re-render once everything is loaded so markdown and math show on first paint
window.addEventListener('load', () => { renderTask(); });
</script>
</body>
</html>"""


def _bigrams(text: str) -> set:
    # NFKC folds the full-width =, + etc. that sol favours into ASCII
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"[\s，。；：、,.;:()（）\"\u201c\u201d「」*_`]+", "", t)
    return {t[i:i + 2] for i in range(len(t) - 1)}


def merge_candidates(fable: list, sol: list) -> list:
    """Interleave the two draft sets: each fable criterion is followed by the
    most similar unused sol criterion (bigram overlap coeff >= 0.35) as a pair;
    unmatched sol criteria are appended at the end."""
    fb = [_bigrams(c["text"]) for c in fable]
    sb = [_bigrams(c["text"]) for c in sol]
    used, match = set(), {}
    for i, b in enumerate(fb):
        best, bj = -1, 0.0
        for j, b2 in enumerate(sb):
            if j in used or not b or not b2:
                continue
            # overlap coefficient: robust to the length gap between the two
            # drafts (fable avg 46 chars vs sol 39)
            v = len(b & b2) / min(len(b), len(b2))
            if v > bj:
                best, bj = j, v
        if bj >= 0.35:
            used.add(best)
            match[i] = best
    out, gid = [], 0
    def row(c, source, pair):
        return {"text": c["text"], "polarity": c["polarity"],
                "anchor": c["has_fact_anchor"], "source": source, "pair": pair}
    for i, c in enumerate(fable):
        if i in match:
            out.append(row(c, "fable", gid))
            out.append(row(sol[match[i]], "sol", gid))
            gid += 1
        else:
            out.append(row(c, "fable", -1))
    for j, c in enumerate(sol):
        if j not in used:
            out.append(row(c, "sol", -1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--drafts", type=Path, required=True)
    ap.add_argument("--refdrafts", type=Path, required=True)
    ap.add_argument("--prejudge", type=Path, nargs="+", default=[],
                    help="one or more prejudge jsonl files; with several, "
                         "badges show the consensus (agree -> verdict, "
                         "disagree -> split; star = picked by all)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in args.tasks.open(encoding="utf-8")]
    resp = {}
    for l in args.responses.open(encoding="utf-8"):
        r = json.loads(l)
        if r["text"] != "GEN_FAILED":
            resp[(r["task_id"], r["tier"])] = r
    def load_drafts(p):
        return {json.loads(l)["task_id"]: json.loads(l)
                for l in p.open(encoding="utf-8") if json.loads(l)["candidates"]}
    main_d, ref_d = load_drafts(args.drafts), load_drafts(args.refdrafts)
    prejudge = {}
    for pj_path in args.prejudge:
        for l in pj_path.open(encoding="utf-8"):
            r = json.loads(l)
            prejudge.setdefault(r["task_id"], []).append(r)

    def short_model(m):
        if "kimi" in m: return "k3"
        if "2.5" in m: return "2.5pro"
        if "flash" in m: return "3flash"
        if "glm" in m: return "glm5.2"
        return m

    judge_names = sorted({r["judge_model"] for rs in prejudge.values() for r in rs})

    data = []
    for t in tasks:
        tid = t["task_id"]
        d, rd = main_d[tid], ref_d[tid]
        rs, rw = resp[(tid, "strong")], resp[(tid, "weak")]
        data.append({
            "task_id": tid, "category": t["category"], "topic": t.get("topic", ""),
            "query": t["query"], "if_constraints": t.get("if_constraints", []),
            "resp_strong": rs["text"], "strong_model": rs["model"],
            "resp_weak": rw["text"], "weak_model": rw["model"],
            "main_model": d["draft_model"], "ref_model": rd["draft_model"],
            "cands": merge_candidates(d["candidates"], rd["candidates"]),
        })
        pj_list = prejudge.get(tid, [])
        if pj_list:
            cands = data[-1]["cands"]
            gj = {}
            for i, cand in enumerate(cands):
                entries = []
                for r in pj_list:
                    it = next((x for x in r["items"] if x["idx"] == i + 1), None)
                    if it:
                        entries.append((short_model(r["judge_model"]), it,
                                        (i + 1) in set(r.get("picks", []))))
                if not entries:
                    continue
                # strict majority across judges; no majority -> split
                from collections import Counter as _C
                top, n_top = _C(e[1]["verdict"] for e in entries).most_common(1)[0]
                verdict = top if n_top * 2 > len(entries) else "split"
                fact = ("wrong" if any(e[1].get("fact") == "wrong" for e in entries)
                        else entries[0][1].get("fact", "na"))
                if len(entries) > 1:
                    reason = "；".join(f"[{m}] {it.get('reason', '')}" for m, it, _ in entries)
                else:
                    reason = entries[0][1].get("reason", "")
                gj[cand["text"]] = {"verdict": verdict, "fact": fact,
                                    "reason": reason,
                                    "pick": sum(p for _, _, p in entries) * 2 > len(entries)}
                cand["votes"] = sum(p for _, _, p in entries)
                cand["nj"] = len(entries)
            data[-1]["gj"] = gj
            # pre-check the majority pick set (author request 2026-07-31):
            # dedupe within pairs (higher votes wins, tie -> fable/first),
            # then cap at 7 by votes so the default lands in the 5-7 target
            eligible = [c for c in cands
                        if c.get("votes", 0) * 2 > c.get("nj", 0) > 0]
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
            for c in chosen[:7]:
                c["pre"] = True

    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    args.out.write_text(
        TEMPLATE.replace("__DATA__", payload)
                .replace("__JUDGES__", json.dumps(judge_names, ensure_ascii=False)),
        encoding="utf-8")
    print(f"wrote {len(data)} tasks -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
