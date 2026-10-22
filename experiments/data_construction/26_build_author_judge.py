#!/usr/bin/env python3
"""Build single-file HTML tools for the author to judge annotation items
under the SAME information condition as crowd annotators (query + response
+ criterion only; variant_type/family stay hidden). Two packs:

- qc pack: candidates for platform attention-check items (质检题). Sampled
  from gold-variant items whose criterion has a fact anchor (most likely to
  be unambiguous), stratified category x tier. Author verdicts 满足/不满足
  become the expected answers; ambiguous ones get 弃用. Final mixing into
  full_g* groups must avoid family collisions per group (done at mix time).
- expert pack: the expert-vs-crowd comparison subset. Proportional to the
  variant_type mix of items.jsonl, at most one item per family, tiers
  balanced within type, QC-selected items excluded. Verdict options mirror
  the crowd task exactly (满足/不满足/无法判定).

localStorage autosave + export/import, same conventions as the other tools.

Usage:
    python 26_build_author_judge.py --pack qc --n 160 \
        --out ../../annotation/qc_author.html \
        --idlist ../../data/provenance/qc_candidate_items_20260826.txt
    python 26_build_author_judge.py --pack expert --n 300 \
        --exclude ../../data/provenance/qc_candidate_items_20260826.txt \
        --out ../../annotation/expert_subset.html \
        --idlist ../../data/provenance/expert_subset_items_20260826.txt
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20260826

PACKS = {
    "qc": {
        "title": "质检题候选 · 作者定标",
        "ls_key": "author_qc_v1",
        "export": "qc_author_result.json",
        "confidence": False,
        "verdicts": [("sat", "满足", "pass"), ("unsat", "不满足", "fail"),
                     ("discard", "弃用·有争议", "skip")],
        "banner": ("给每题定标准答案：你能毫不犹豫判「满足/不满足」的才配当质检题；"
                   "凡是需要斟酌、两可、或答案取决于口径的一律「弃用」。"
                   "备注可写判定依据（回传后会跟质检题一起存档）。"),
    },
    "expert": {
        "title": "专家判定子集 · 作者标注",
        "ls_key": "author_expert_v1",
        "export": "expert_subset_result.json",
        # crowd annotators record a 1-3 confidence per judgment; the expert
        # subset mirrors the crowd task, so the author records it too
        "confidence": True,
        "verdicts": [("sat", "满足", "pass"), ("unsat", "不满足", "fail"),
                     ("unsure", "无法判定", "skip")],
        "banner": ("与标注员完全相同的任务与选项：判断回答是否满足该判据，"
                   "并给出置信度（1 没把握 / 2 一般 / 3 很确定）。"
                   "请独立作答，不要回看任何设计文档——这份判定要与众包结果做"
                   "专家–众包一致性对比，口径必须和你发给标注员的说明一致。"),
    },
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
  #side { width: 230px; overflow-y: auto; background: #fff; border-right: 1px solid #e2e5e9; padding: 12px; flex-shrink: 0; }
  .catitem { padding: 8px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 6px; border: 1px solid transparent; }
  .catitem:hover { background: #f0f2f5; }
  .catitem.cur { background: #dbeafe; border-color: #93c5fd; }
  .catitem b { display: block; }
  .catitem .st { font-size: 12px; color: #6b7280; }
  #main { flex: 1; overflow-y: auto; padding: 0 24px 120px; }
  #topbar { position: sticky; top: 0; background: #f5f6f8; padding: 12px 0; display: flex; gap: 10px; align-items: center; border-bottom: 1px solid #e2e5e9; margin-bottom: 12px; z-index: 5; }
  #progress { font-weight: 600; }
  button { border: 0; border-radius: 6px; padding: 7px 14px; cursor: pointer; font-size: 13px; background: #e5e7eb; }
  button.export { background: #16a34a; color: #fff; }
  .banner { background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 8px; padding: 8px 14px; margin-bottom: 12px; font-size: 13px; color: #3730a3; }
  .card { background: #fff; border: 1px solid #e2e5e9; border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; }
  .card.j-pass { box-shadow: inset 3px 0 0 #22c55e; }
  .card.j-fail { box-shadow: inset 3px 0 0 #dc2626; }
  .card.j-skip { box-shadow: inset 3px 0 0 #9ca3af; }
  .meta { color: #6b7280; font-size: 12px; margin-bottom: 6px; }
  .crit { background: #fefce8; border: 1px solid #fde68a; border-radius: 8px; padding: 8px 12px; margin: 8px 0; }
  .crit::before { content: '判据 '; font-size: 11px; font-weight: 700; color: #a16207; }
  .resp { background: #fafbfc; border: 1px solid #eef0f3; border-radius: 8px; padding: 8px 12px; margin: 6px 0; }
  .resp::before { content: '回答 '; font-size: 11px; font-weight: 700; color: #475569; }
  .resp pre, details pre { white-space: pre-wrap; word-break: break-word; font: inherit; margin: 4px 0 0; max-height: 480px; overflow-y: auto; }
  details > summary { cursor: pointer; font-size: 12px; color: #6b7280; }
  .verdicts { display: flex; gap: 8px; margin-top: 8px; align-items: center; flex-wrap: wrap; }
  .vbtn { border: 1px solid #d7dade; background: #fff; }
  .vbtn.on.pass { background: #16a34a; color: #fff; border-color: #15803d; }
  .vbtn.on.fail { background: #dc2626; color: #fff; border-color: #b91c1c; }
  .vbtn.on.skip { background: #6b7280; color: #fff; border-color: #4b5563; }
  .cbtn { border: 1px solid #d7dade; background: #fff; padding: 7px 10px; }
  .cbtn.on { background: #2563eb; color: #fff; border-color: #1d4ed8; }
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
    <div class="banner">__BANNER__</div>
    <div id="cards"></div>
  </div>
</div>
<script>
const DATA = __DATA__;
const VERDICTS = __VERDICTS__;
const WITH_CONF = __WITH_CONF__;
const LS_KEY = '__LS_KEY__';
const CATS = [...new Set(DATA.map(u => u.category))];
let state = {};
try { state = JSON.parse(localStorage.getItem(LS_KEY)) || {}; } catch {}
let curCat = CATS[0];
const CLS = Object.fromEntries(VERDICTS.map(v => [v[0], v[2]]));
function persist() { localStorage.setItem(LS_KEY, JSON.stringify(state)); renderSide(); renderProgress(); }
function catUnits(c) { return DATA.filter(u => u.category === c); }
function renderSide() {
  const el = document.getElementById('side');
  el.innerHTML = '';
  for (const c of CATS) {
    const units = catUnits(c);
    const judged = units.filter(u => state[u.item_id] && state[u.item_id].verdict).length;
    const d = document.createElement('div');
    d.className = 'catitem' + (c === curCat ? ' cur' : '');
    d.innerHTML = `<b>${c}</b><span class="st">${judged}/${units.length} 已判</span>`;
    d.onclick = () => { curCat = c; renderMain(); renderSide(); document.getElementById('main').scrollTop = 0; };
    el.appendChild(d);
  }
}
function renderProgress() {
  const judged = DATA.filter(u => state[u.item_id] && state[u.item_id].verdict).length;
  document.getElementById('progress').textContent = `已判 ${judged} / ${DATA.length}`;
}
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function cardCls(u) {
  const s = state[u.item_id] || {};
  return 'card' + (s.verdict ? ' j-' + CLS[s.verdict] : '');
}
function renderMain() {
  const el = document.getElementById('cards');
  el.innerHTML = '';
  for (const u of catUnits(curCat)) {
    const s = state[u.item_id] || {};
    const card = document.createElement('div');
    card.className = cardCls(u);
    card.innerHTML = `
      <div class="meta">${u.item_id} · ${u.category} · ${u.tier === 'strong' ? '强档回答' : '弱档回答'}</div>
      <details><summary>任务 query</summary><pre class="math">${esc(u.query)}</pre></details>
      <div class="resp"><pre class="math">${esc(u.response)}</pre></div>
      <div class="crit math">${esc(u.criterion)}</div>
      <div class="verdicts">` +
      VERDICTS.map(([v, label, cls]) =>
        `<button class="vbtn ${cls} ${s.verdict === v ? 'on ' + cls : ''}" data-v="${v}">${label}</button>`).join('') +
      (WITH_CONF ? `<span style="color:#6b7280;font-size:12px;margin-left:6px">置信</span>` +
        ['1','2','3'].map(c =>
          `<button class="cbtn skip ${String(s.conf) === c ? 'on skip' : ''}" data-c="${c}">${c}</button>`).join('') : '') +
      `<input type="text" placeholder="备注（可选）" value="${esc(s.note || '')}"></div>`;
    card.querySelectorAll('.vbtn').forEach(b => b.onclick = () => {
      state[u.item_id] = state[u.item_id] || {};
      state[u.item_id].verdict = state[u.item_id].verdict === b.dataset.v ? null : b.dataset.v;
      persist();
      card.className = cardCls(u);
      card.querySelectorAll('.vbtn').forEach(x =>
        x.classList.toggle('on', x.dataset.v === (state[u.item_id].verdict || '')));
    });
    card.querySelectorAll('.cbtn').forEach(b => b.onclick = () => {
      state[u.item_id] = state[u.item_id] || {};
      state[u.item_id].conf = String(state[u.item_id].conf) === b.dataset.c ? null : Number(b.dataset.c);
      persist();
      card.querySelectorAll('.cbtn').forEach(x =>
        x.classList.toggle('on', x.dataset.c === String(state[u.item_id].conf)));
    });
    card.querySelector('input[type=text]').oninput = e => {
      state[u.item_id] = state[u.item_id] || {};
      state[u.item_id].note = e.target.value; persist();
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


def load_corpus(args):
    tasks = {json.loads(l)["task_id"]: json.loads(l)
             for l in args.tasks.open(encoding="utf-8")}
    resp = {json.loads(l)["response_id"]: json.loads(l)
            for l in args.responses.open(encoding="utf-8")}
    vtext = {}
    anchor = {}
    for l in args.rubrics.open(encoding="utf-8"):
        r = json.loads(l)
        vtext[r["criterion_id"]] = r["text"]
        anchor[r["criterion_id"]] = r["has_fact_anchor"]
    for l in args.mutations.open(encoding="utf-8"):
        r = json.loads(l)
        vtext[r["mutation_id"]] = r["text"]
    items = [json.loads(l) for l in args.items.open(encoding="utf-8")]
    return tasks, resp, vtext, anchor, items


def sample_qc(items, anchor, tasks, n, rng):
    """Gold + fact-anchor only, stratified category x tier (largest remainder)."""
    pool = [it for it in items if it["variant_type"] == "gold"
            and anchor[it["criterion_id"]]]
    cells = defaultdict(list)
    for it in pool:
        tier = it["item_id"].rsplit("__", 1)[1]
        cells[(tasks[it["task_id"]]["category"], tier)].append(it)
    quota = {c: len(v) * n / len(pool) for c, v in cells.items()}
    take = {c: int(q) for c, q in quota.items()}
    for c, _ in sorted(quota.items(), key=lambda kv: kv[1] - int(kv[1]),
                       reverse=True)[:n - sum(take.values())]:
        take[c] += 1
    out = []
    for c, k in take.items():
        out += rng.sample(cells[c], k)
    return out


def sample_expert(items, tasks, n, exclude_ids, rng):
    """Proportional to variant_type mix, <=1 item per family, tiers balanced
    within each type by alternating picks."""
    pool = [it for it in items if it["item_id"] not in exclude_ids]
    by_type = defaultdict(list)
    for it in pool:
        by_type[it["variant_type"]].append(it)
    quota = {t: len(v) * n / len(pool) for t, v in by_type.items()}
    take = {t: int(q) for t, q in quota.items()}
    for t, _ in sorted(quota.items(), key=lambda kv: kv[1] - int(kv[1]),
                       reverse=True)[:n - sum(take.values())]:
        take[t] += 1
    out, used_fams = [], set()
    for t, k in take.items():
        tiers = defaultdict(list)
        for it in by_type[t]:
            tiers[it["item_id"].rsplit("__", 1)[1]].append(it)
        for lst in tiers.values():
            rng.shuffle(lst)
        order = sorted(tiers)
        got, i = 0, 0
        while got < k and any(tiers.values()):
            lst = tiers[order[i % len(order)]]
            i += 1
            while lst:
                it = lst.pop()
                if it["family_id"] in used_fams:
                    continue
                used_fams.add(it["family_id"])
                out.append(it)
                got += 1
                break
        if got < k:
            print(f"  WARN expert {t}: wanted {k}, family cap allowed {got}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", choices=list(PACKS), required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tasks", type=Path, default=Path("../../data/tasks.jsonl"))
    ap.add_argument("--responses", type=Path,
                    default=Path("../../data/responses.jsonl"))
    ap.add_argument("--rubrics", type=Path, default=Path("../../data/rubrics.jsonl"))
    ap.add_argument("--mutations", type=Path,
                    default=Path("../../data/mutations.jsonl"))
    ap.add_argument("--items", type=Path, default=Path("../../data/items.jsonl"))
    ap.add_argument("--exclude", type=Path, default=None,
                    help="file with item_ids to exclude (one per line)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--idlist", type=Path, required=True,
                    help="where to write the sampled item_id list")
    args = ap.parse_args()

    tasks, resp, vtext, anchor, items = load_corpus(args)
    exclude_ids = set()
    if args.exclude:
        exclude_ids = {l.split("\t")[0].strip()
                       for l in args.exclude.read_text(encoding="utf-8").splitlines()
                       if l.strip() and not l.startswith("#")}

    rng = random.Random(SEED)
    if args.pack == "qc":
        sel = sample_qc(items, anchor, tasks, args.n, rng)
    else:
        sel = sample_expert(items, tasks, args.n, exclude_ids, rng)
    sel.sort(key=lambda it: it["item_id"])

    units = []
    for it in sel:
        t = tasks[it["task_id"]]
        units.append({
            "item_id": it["item_id"],
            "category": t["category"],
            "tier": it["item_id"].rsplit("__", 1)[1],
            "query": t["query"],
            "response": resp[it["response_id"]]["text"],
            "criterion": vtext[it["criterion_id"]],
        })

    cfg = PACKS[args.pack]
    payload = json.dumps(units, ensure_ascii=False).replace("</", "<\\/")
    args.out.write_text(
        TEMPLATE.replace("__DATA__", payload)
                .replace("__VERDICTS__", json.dumps(cfg["verdicts"], ensure_ascii=False))
                .replace("__TITLE__", cfg["title"])
                .replace("__BANNER__", cfg["banner"])
                .replace("__WITH_CONF__", "true" if cfg.get("confidence") else "false")
                .replace("__LS_KEY__", cfg["ls_key"])
                .replace("__EXPORT_NAME__", cfg["export"]),
        encoding="utf-8")
    with args.idlist.open("w", encoding="utf-8") as f:
        f.write(f"# {cfg['title']} sampled item_ids (seed {SEED}, n={len(sel)})\n")
        for it in sel:
            f.write(it["item_id"] + "\n")

    print(f"wrote {len(units)} units -> {args.out}")
    print("  by category:",
          dict(Counter(u["category"] for u in units)))
    print("  by tier:", dict(Counter(u["tier"] for u in units)))
    print("  by variant_type:",
          dict(Counter(it["variant_type"] for it in sel)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
