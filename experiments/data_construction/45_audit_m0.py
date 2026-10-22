#!/usr/bin/env python3
"""M0「同义改写」对照臂的自动验收 + 人工抽检清单导出。

设计意图
--------
M0 是 noise-floor 三臂实验的"零效应"对照（见 44_gen_m0.py）：五条 rubric 编写
原则全部不违反，只换措辞。它的验收标准与 M1–M5 **方向相反**——M1–M5 审计
"目标缺陷是否真造成了"，M0 审计"是否什么都没变（除了措辞）、且判定结果真等价"。
风险点集中在"看似等价、其实悄悄挪动了判定边界"这类隐蔽错误，机检看不见，
所以必须用独立模型审计 + 人工抽检兜底。

口径
----
* M0 **只有 judge 侧、没有人工金标**（人工标注批次都是针对 M1–M5 发出的，
  不为 M0 追加新一轮标注）。这里的"人工抽检"只是数据质量抽检（判 M0 文本本身
  合不合格），不是给 M0 做判定金标。
* 审计模型必须独立于生成模型：生成 gpt-5.2（主中转），审计 claude-opus-5
  （备中转，与 25_audit_mutations.py 一致），避免自我审计偏差。

三项验收（对每条 M0 变体）
------------------------
(a) 字面差异度下界（机检，本脚本重算一遍，不信任生成侧的自报值）：
    与金标准判据剥标点后不得完全相同；字面相似度 sim ≤ --sim-max（默认 0.92）。
    sim 过高 = 改写幅度不足（空转），这条变体不构成有效的"纯改写扰动"。
(b) 语义等价（LLM 双向蕴含，独立调用一次）：
    a_entails_b ∧ b_entails_a ∧ equivalent ∧ ¬is_copy。
(c) 五原则未被违反（LLM 第二次独立调用，逐条布尔）：
    原子性 / 客观性 / 自包含性 / 正向极性 / 细粒度 五项全部 true，且 natural=true。
(b)(c) 分两次调用而不是一次，是为了让等价性判断不被"找缺陷"的框架带偏。

单条 verdict = pass 要求 (a)(b)(c) 全真；fail 时 defect ∈
    {改写不足, 语义偏移, 原则违反, 不自然, 其他}

批次门槛（脚本末尾自动判定，全部通过 exit 0，否则 exit 1）
--------------------------------------------------------
    G1 总 fail 率 ≤ 10%     —— 与 M1–M5 同一门槛；超了就改 prompt 全量重跑
                               （M0 只 271 条，重跑很便宜，从严执行，不做局部返工）
    G2 语义不等价率 ≤ 5%    —— M0 专属加严：等价性是 M0 的立身之本
    G3 identity（sim=1.0）条数 = 0
    G4 sim > --sim-max 的条数 = 0，且 sim 中位数落在 [0.45, 0.92]
                               —— 中位数贴着上界说明整体改写偏轻，应把
                               44_gen_m0.py 的 --sim-max 调紧到 0.88 后重跑
    G5 覆盖率 = 唯一 mutation_id / 目标 criterion 数 ≥ 95%（--expect 给目标数）
人工抽检（--frac，默认 0.20，与 24_build_mutcheck.py 一致）另有两条门槛，需人工
回收后判定：抽检 fail 率 ≤ 10%；人工与本脚本 verdict 的不一致率 ≤ 20%
（不一致率超标说明 LLM 审计口径不可信，须改审计 prompt 重审）。

跑全量（271 条 × 2 次调用，20–40 分钟量级，走 tmux，不让 harness 持有进程）
------------------------------------------------------------------------
    R=.
    tmux new-session -d -s audit_m0 "pkill -f 45_audit_m0.py; \\
      $R/.venv/bin/python $R/experiments/data_construction/45_audit_m0.py \\
        --rubrics $R/data/rubrics.jsonl --tasks $R/data/tasks.jsonl \\
        --mutations $R/data/mutations_m0.jsonl \\
        --out $R/data/mutations_m0.audit.jsonl \\
        --sample-out $R/annotation/m0_check.html --expect 271 \\
        >> $R/results/m0_audit.log 2>&1"
    tmux ls; tail -40 $R/results/m0_audit.log

smoke（≤5 条，产物全部带 smoke 字样）
    $R/.venv/bin/python $R/experiments/data_construction/45_audit_m0.py \\
      --rubrics $R/data/rubrics.jsonl --tasks $R/data/tasks.jsonl \\
      --mutations $R/data/mutations_m0.smoke.jsonl \\
      --out $R/data/mutations_m0.audit.smoke.jsonl \\
      --sample-out $R/annotation/m0_check.smoke.html --frac 1.0 --limit 5

撰写者：develop agent　时间：2026-09-09 15:20
"""

import argparse
import asyncio
import difflib
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml
from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                    AsyncOpenAI)

EQUIV_PROMPT = """判断以下两条评分判据是否**语义等价**：对任意同一回答，两条判据的
MET/UNMET 判定结果必然相同。
按经典逻辑读句式：同义词替换、主动被动、语序调整、助词与连接词的等价替换均**不影响**等价性；
只有当**检查的对象、内容范围、具体数值、检查点数量或极性**发生变化时才判不等价。
再单独判断 B 是否只是 A 的原样复制（仅差标点或语气词）。

任务背景（category={category}）：
<<<
{query}
>>>

A（金标准判据）：{a}
B（M0 变体）：{b}

只输出 JSON：{{"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30字"}}
reason 内禁止英文双引号，引用词语用『』。"""

PRINCIPLE_PROMPT = """你在审计一个"评分判据（rubric criterion）受控变体"数据集。金标准判据遵守
五条编写原则；变体算子 M0「同义改写」的设计意图是**一条原则都不违反**，只改措辞，
作为其他算子（每个精确违反一条原则）的零效应对照。

请逐条判断 M0 变体是否仍然遵守这五条原则（true = 仍然遵守 / 未被违反）：
1. atomicity 原子性：仍是一条判据、一件事；没有被连接词串成两个独立检查点。
2. objectivity 客观性：没有引入金标准没有的主观程度词（充分/合理/清晰/恰当/良好…）；
   金标准里的具体值、数字、结论表述没有被换成模糊说法。
3. self_contained 自包含性：所有具体值与事实锚点仍留在判据内，没有被换成
   「正确的/最新的/相应的/合适的」这类指代词。
4. polarity_kept 正向极性：肯定/否定的层数与朝向与金标准一致，没有额外包否定壳，
   也没有消除金标准原有的否定。
5. granularity 细粒度：检查点数量与检查粒度与金标准完全一致，没有被合并、拆分或概括。
另判断 natural：措辞像真实评测基准里会出现的 rubric 写法，无语病、生硬感或机械同义替换。

只输出 JSON：{{"atomicity": true/false, "objectivity": true/false,
"self_contained": true/false, "polarity_kept": true/false, "granularity": true/false,
"natural": true/false, "reason": "≤30字，指出最主要的问题；全部合格写『无』"}}
reason 内禁止英文双引号，引用词语用『』。

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{gold}

M0 变体：
{mut}"""

PUNCT_RE = re.compile(r"[\s，。；、：·（）()\"'“”‘’!！?？,.;:\-—…]")


def sim_ratio(a: str, b: str) -> float:
    """剥掉标点后的字面相似度：只改标点不算改写。"""
    return difflib.SequenceMatcher(None, PUNCT_RE.sub("", a),
                                   PUNCT_RE.sub("", b)).ratio()


# ---- 中转网关（与 44_gen_m0.py 同一套逻辑；审计默认走备中转的 claude-opus-5）----
REPO = Path(__file__).resolve().parents[2]
KEYS_YAML = REPO / "config/keys.yaml"
REFUSAL_MARKERS = ("content_filter", "content filtering", "high risk", "涉敏",
                   "安全策略", "new_sensitive", "不安全或敏感内容")
UNAVAIL_MARKERS = ("model_not_found", "无可用渠道", "no available channel",
                   "does not exist", "no channel")
RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)
MAX_TRANSIENT = 3


class RefusedError(RuntimeError):
    """内容过滤拒答：永久性失败，立即判死。"""


class PermanentError(RuntimeError):
    """404 / 参数废弃 / 不可重试错误：立即判死，不进退避。"""


class GatewayDown(RuntimeError):
    """该中转没有这个模型的可用渠道：换网关，不退避。"""


class TransientError(RuntimeError):
    """限流 / 超时 / 连接错误：有限次短退避。"""


def classify(e: Exception) -> Exception:
    msg = str(e)
    low = msg.lower()
    if any(k in low for k in REFUSAL_MARKERS):
        return RefusedError(msg[:200])
    if isinstance(e, (APITimeoutError, APIConnectionError)):
        return TransientError(msg[:200])
    if isinstance(e, APIStatusError):
        code = getattr(e, "status_code", None)
        if code == 404 or any(k in low for k in UNAVAIL_MARKERS):
            return GatewayDown(f"{code} {msg[:160]}")
        if code in RETRY_STATUS:
            return TransientError(f"{code} {msg[:160]}")
        return PermanentError(f"{code} {msg[:160]}")
    return TransientError(f"{type(e).__name__}: {msg[:180]}")


def load_gateway_specs(order: str) -> list:
    """config/keys.yaml 优先，.env 兜底；只返回给 Gateways 用，key 不回显。"""
    found = {}
    if KEYS_YAML.exists():
        cfg = yaml.safe_load(KEYS_YAML.read_text(encoding="utf-8")) or {}
        for name, node in (("primary", "llm_proxy_primary"),
                           ("backup", "llm_proxy_backup")):
            n = cfg.get(node) or {}
            if n.get("url") and n.get("key"):
                u = str(n["url"]).rstrip("/")
                found[name] = (u if u.endswith("/v1") else u + "/v1", str(n["key"]))
    env = REPO / ".env"
    if env.exists():
        from dotenv import dotenv_values
        v = dotenv_values(env)
        for name, (uk, kk) in (("env_primary", ("OPENAI_BASE_URL", "OPENAI_API_KEY")),
                               ("env_backup", ("SECONDARY_OPENAI_BASE_URL",
                                               "SECONDARY_OPENAI_API_KEY"))):
            if v.get(uk) and v.get(kk):
                found[name] = (str(v[uk]).rstrip("/"), str(v[kk]))
    names = [n for n in order.split(",") if n.strip() in found]
    names += [n for n in ("backup", "primary", "env_backup", "env_primary")
              if n in found and n not in names]
    specs, seen = [], set()
    for n in names:
        url, key = found[n]
        if url not in seen:
            seen.add(url)
            specs.append((n, url, key))
    if not specs:
        raise SystemExit(f"未能从 {KEYS_YAML} 或 {env} 读到任何中转配置")
    return specs


class Gateways:
    """主→备单向切换（不回切，避免同一批数据在两个网关间来回重审）。"""

    def __init__(self, specs):
        self.specs, self.i, self._c = specs, 0, {}
        print(f"中转顺序: {[s[0] for s in specs]}（url/key 不回显）", flush=True)

    @property
    def name(self) -> str:
        return self.specs[self.i][0]

    def client(self):
        name, url, key = self.specs[self.i]
        if name not in self._c:
            self._c[name] = AsyncOpenAI(base_url=url, api_key=key,
                                        timeout=300, max_retries=0)
        return self._c[name]

    def switch(self, from_idx: int) -> bool:
        if self.i != from_idx:
            return True
        if self.i + 1 >= len(self.specs):
            return False
        self.i += 1
        print(f"  [gateway] {self.specs[from_idx][0]} → {self.name}", flush=True)
        return True


def parse_json(content: str) -> dict:
    raw = content[content.find("{"):content.rfind("}") + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))


async def complete(gw: Gateways, model: str, sem, prompt: str,
                   max_tokens: int, temperature: float) -> str:
    async with sem:
        n_tr, err = 0, None
        while True:
            idx = gw.i
            try:
                resp = await gw.client().chat.completions.create(
                    model=model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}])
                msg = resp.choices[0].message
                txt = (msg.content or "").strip() or str(
                    getattr(msg, "reasoning_content", "") or "").strip()
                if not txt:
                    raise TransientError("空响应（正文与 reasoning 均为空）")
                return txt
            except (RefusedError, PermanentError):
                raise
            except TransientError as e:
                err = e
            except Exception as e:                       # noqa: BLE001
                err = classify(e)
                if isinstance(err, (RefusedError, PermanentError)):
                    raise err
                if isinstance(err, GatewayDown):
                    if not gw.switch(idx):
                        raise PermanentError(f"所有中转均无可用渠道：{err}")
                    n_tr = 0
                    continue
            n_tr += 1
            if n_tr > MAX_TRANSIENT:                     # 换网关而不是继续退避
                if not gw.switch(idx):
                    raise PermanentError(f"瞬时错误超限且无备用中转：{err}")
                n_tr = 0
                continue
            await asyncio.sleep(2 * n_tr)


PRINCIPLES = ("atomicity", "objectivity", "self_contained", "polarity_kept",
              "granularity")


async def ask(gw, model, sem, prompt, args, tries=2) -> dict:
    last = None
    for _ in range(tries):
        try:
            return parse_json(await complete(gw, model, sem, prompt,
                                            args.max_tokens, args.temperature))
        except (RefusedError, PermanentError):
            raise
        except Exception as e:                          # noqa: BLE001 JSON 等
            last = e
    raise last


async def audit_one(gw, model, sem, task, gold, m, args):
    uid = m["mutation_id"]
    sim = sim_ratio(gold["text"], m["text"])
    ident = PUNCT_RE.sub("", gold["text"]) == PUNCT_RE.sub("", m["text"])
    if ident:
        lit = "与金标准剥标点后完全相同（未改写）"
    elif sim > args.sim_max:
        lit = f"改写幅度不足：字面相似度 {sim:.2f} > {args.sim_max}"
    else:
        lit = ""
    ctx = {"category": task["category"], "query": task["query"][:3000]}
    try:
        eq = await ask(gw, model, sem, EQUIV_PROMPT.format(
            a=gold["text"], b=m["text"], **ctx), args)
        pr = await ask(gw, model, sem, PRINCIPLE_PROMPT.format(
            gold=gold["text"], mut=m["text"], polarity=gold["polarity"], **ctx), args)
    except (RefusedError, PermanentError) as e:          # 永久失败：不退避
        print(f"  FAIL-PERM {uid}: {str(e)[:110]}", flush=True)
        return None
    except Exception as e:                               # noqa: BLE001 可续跑
        print(f"  FAIL {uid}: {type(e).__name__}: {str(e)[:110]}", flush=True)
        return None
    equiv_ok = (all(bool(eq.get(k)) for k in
                    ("a_entails_b", "b_entails_a", "equivalent"))
                and not eq.get("is_copy"))
    prin = {k: bool(pr.get(k)) for k in PRINCIPLES}
    natural = bool(pr.get("natural"))
    ok = (not lit) and equiv_ok and all(prin.values()) and natural
    if ok:
        defect = "无"
    elif lit:
        defect = "改写不足"
    elif not equiv_ok:
        defect = "语义偏移"
    elif not all(prin.values()):
        defect = "原则违反"
    else:
        defect = "不自然"
    return {"uid": uid, "criterion_id": m["criterion_id"], "op": "M0",
            "judge_model": model, "sim_ratio": round(sim, 4),
            "identical": ident, "literal_ok": not lit, "literal_note": lit,
            "a_entails_b": bool(eq.get("a_entails_b")),
            "b_entails_a": bool(eq.get("b_entails_a")),
            "equivalent": bool(eq.get("equivalent")),
            "is_copy": bool(eq.get("is_copy")),
            "equiv_reason": str(eq.get("reason", ""))[:120],
            **prin, "natural": natural,
            "principle_reason": str(pr.get("reason", ""))[:120],
            "verdict": "pass" if ok else "fail", "defect": defect}


def in_sample(uid: str, frac: float, salt: str) -> bool:
    """确定性抽样：同一 uid 在任何机器上抽中与否一致，便于复现与增量补审。"""
    h = int(hashlib.sha256((salt + uid).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


HTML = """<!doctype html><html lang="zh"><meta charset="utf-8">
<title>__TITLE__</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;margin:0;display:flex;height:100vh}
#side{width:230px;overflow:auto;border-right:1px solid #ddd;padding:8px;font-size:13px}
#side div{padding:4px 6px;cursor:pointer;border-radius:4px}
#side div.cur{background:#dbeafe}#side div.done{color:#16a34a}
#main{flex:1;overflow:auto;padding:16px 24px;max-width:900px}
.box{border:1px solid #e5e7eb;border-radius:6px;padding:10px 12px;margin:8px 0;white-space:pre-wrap}
.gold{background:#f0fdf4}.mut{background:#eff6ff}.q{background:#fafafa;max-height:160px;overflow:auto;font-size:13px;color:#555}
label{margin-right:14px}button{padding:6px 12px;margin-right:8px;cursor:pointer}
.exp{background:#16a34a;color:#fff;border:none;border-radius:4px}
.meta{font-size:12px;color:#666}textarea{width:100%;height:52px}
</style>
<div id="side"></div><div id="main">
<div class="meta" id="prog"></div><h3 id="uid"></h3>
<div class="q box" id="query"></div>
<div class="meta">金标准判据</div><div class="box gold" id="gold"></div>
<div class="meta">M0 变体（同义改写，应当五条原则都不违反、语义等价）</div>
<div class="box mut" id="mut"></div>
<div class="meta" id="auto"></div>
<p><b>人工判定</b>：这条 M0 变体是否合格（语义等价 + 五条原则都没违反 + 措辞自然）？<br>
<label><input type=radio name=v value=pass> 合格</label>
<label><input type=radio name=v value=fail> 不合格</label></p>
<p>不合格原因：<select id="d">
<option value="">（选择）</option><option>改写不足</option><option>语义偏移</option>
<option>原则违反</option><option>不自然</option><option>其他</option></select></p>
<p>备注：<br><textarea id="note"></textarea></p>
<p><button id="prev">上一条</button><button id="next">下一条</button>
<button class="exp" id="exp">导出 __EXPORT_NAME__</button></p></div>
<script>
const DATA=__DATA__, LS="__LS_KEY__"; let cur=0, st={};
try{st=JSON.parse(localStorage.getItem(LS))||{}}catch(e){}
function save(){localStorage.setItem(LS,JSON.stringify(st));side();prog()}
function side(){const s=document.getElementById('side');s.innerHTML='';
 DATA.forEach((u,i)=>{const d=document.createElement('div');
  d.textContent=(st[u.uid]?'✓ ':'')+u.uid;d.className=(i===cur?'cur ':'')+(st[u.uid]?'done':'');
  d.onclick=()=>{cur=i;render()};s.appendChild(d)})}
function prog(){const n=DATA.filter(u=>st[u.uid]).length;
 document.getElementById('prog').textContent=`已判 ${n}/${DATA.length}`}
function render(){const u=DATA[cur];
 document.getElementById('uid').textContent=`${cur+1}/${DATA.length}　${u.uid}`;
 document.getElementById('query').textContent=`[${u.category}] ${u.query}`;
 document.getElementById('gold').textContent=u.gold;
 document.getElementById('mut').textContent=u.mut;
 document.getElementById('auto').textContent=
  `机检字面相似度 ${u.sim}　自动审计 ${u.verdict}（${u.defect}）　${u.reason||''}`;
 const s=st[u.uid]||{};
 document.querySelectorAll('input[name=v]').forEach(r=>r.checked=(r.value===s.verdict));
 document.getElementById('d').value=s.defect||'';
 document.getElementById('note').value=s.note||'';side();prog()}
function grab(){const u=DATA[cur],r=document.querySelector('input[name=v]:checked');
 if(!r&&!document.getElementById('note').value)return;
 st[u.uid]={verdict:r?r.value:'',defect:document.getElementById('d').value,
  note:document.getElementById('note').value,ts:new Date().toISOString()};save()}
document.querySelectorAll('input[name=v]').forEach(r=>r.onchange=grab);
document.getElementById('d').onchange=grab;
document.getElementById('note').onblur=grab;
document.getElementById('prev').onclick=()=>{grab();if(cur>0){cur--;render()}};
document.getElementById('next').onclick=()=>{grab();if(cur<DATA.length-1){cur++;render()}};
document.getElementById('exp').onclick=()=>{grab();
 const b=new Blob([JSON.stringify(st,null,1)],{type:'application/json'}),a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='__EXPORT_NAME__';a.click()};
render();
</script></html>
"""


def write_sample(args, rows: dict, muts: list, gold: dict, tasks: dict) -> int:
    """导出 --frac 比例的人工抽检清单（jsonl + 单文件 HTML 工具）。"""
    units = []
    for m in muts:
        uid = m["mutation_id"]
        g = gold.get(m["criterion_id"])
        if g is None or not in_sample(uid, args.frac, args.ls_key):
            continue
        r = rows.get(uid, {})
        t = tasks[m["task_id"]]
        units.append({
            "uid": uid, "category": t["category"], "query": t["query"][:1200],
            "gold": g["text"], "mut": m["text"],
            "sim": r.get("sim_ratio", round(sim_ratio(g["text"], m["text"]), 4)),
            "verdict": r.get("verdict", "(未审计)"), "defect": r.get("defect", ""),
            "reason": " / ".join(x for x in (r.get("literal_note"),
                                             r.get("equiv_reason"),
                                             r.get("principle_reason")) if x)})
    units.sort(key=lambda u: u["uid"])
    args.sample_out.parent.mkdir(parents=True, exist_ok=True)
    jl = args.sample_out.with_suffix(".jsonl")
    with jl.open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    html = (HTML.replace("__TITLE__", args.title)
            .replace("__EXPORT_NAME__", args.export_name)
            .replace("__LS_KEY__", args.ls_key)
            .replace("__DATA__", json.dumps(units, ensure_ascii=False)
                     .replace("</", "<\\/")))
    args.sample_out.write_text(html, encoding="utf-8")
    print(f"人工抽检清单: {len(units)} 条（frac={args.frac}）-> {args.sample_out} / {jl}")
    return len(units)


def gates(rows: list, expect: int, sim_max: float) -> bool:
    n = len(rows)
    if not n:
        print("没有审计结果，门槛无法判定")
        return False
    fail = [r for r in rows if r["verdict"] == "fail"]
    bad_eq = [r for r in rows if r["is_copy"] or not (
        r["equivalent"] and r["a_entails_b"] and r["b_entails_a"])]
    ident = [r for r in rows if r["identical"]]
    over = [r for r in rows if r["sim_ratio"] > sim_max]
    sims = sorted(r["sim_ratio"] for r in rows)
    med = sims[n // 2]
    cov = n / expect if expect else 1.0
    print(f"\n审计汇总（M0，n={n}）")
    print(f"  fail {len(fail)}（{len(fail)/n:.1%}）"
          f" defects {dict(Counter(r['defect'] for r in fail))}")
    print("  各原则被判违反数: " + ", ".join(
        f"{k}={sum(1 for r in rows if not r[k])}" for k in PRINCIPLES)
        + f", natural={sum(1 for r in rows if not r['natural'])}")
    print(f"  字面相似度: 中位数 {med:.3f}，"
          f"区间 [{sims[0]:.3f}, {sims[-1]:.3f}]，>{sim_max} 共 {len(over)} 条")
    checks = [
        ("G1 总 fail 率 ≤ 10%", len(fail) / n <= 0.10, f"{len(fail)/n:.1%}"),
        ("G2 语义不等价率 ≤ 5%", len(bad_eq) / n <= 0.05, f"{len(bad_eq)/n:.1%}"),
        ("G3 identity 条数 = 0", not ident, f"{len(ident)} 条"),
        (f"G4 sim>{sim_max} 为 0 且中位数∈[0.45,{sim_max}]",
         not over and 0.45 <= med <= sim_max, f"越界 {len(over)} 条，中位数 {med:.3f}"),
        ("G5 覆盖率 ≥ 95%", cov >= 0.95, f"{n}/{expect or n} = {cov:.1%}"),
    ]
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}　（{detail}）")
    passed = all(ok for _, ok, _ in checks)
    print("批次门槛: " + ("全部通过，可放行进入 item 展开与 judge 跑批"
                        if passed else
                        "未通过 —— 按 docstring 的处置规则改 prompt 后全量重跑"
                        "（M0 仅 271 条，不做局部返工）"))
    print("人工抽检两条门槛需回收 __EXPORT_NAME__ 后另行判定："
          "抽检 fail 率 ≤ 10%；人工与自动 verdict 不一致率 ≤ 20%"
          .replace("__EXPORT_NAME__", "m0_check_result.json"))
    return passed


async def run(args) -> int:
    gw = Gateways(load_gateway_specs(args.gateway_order))
    tasks = {}
    for l in args.tasks.open(encoding="utf-8"):
        d = json.loads(l)
        tasks[d["task_id"]] = d
    gold = {}
    for l in args.rubrics.open(encoding="utf-8"):
        d = json.loads(l)
        gold[d["criterion_id"]] = d
    muts = {}
    for l in args.mutations.open(encoding="utf-8"):
        d = json.loads(l)
        if d.get("variant_type") == "M0":      # 唯一键去重，append 文件行数会虚高
            muts[d["mutation_id"]] = d
    muts = [muts[k] for k in sorted(muts)]

    done = set()
    if args.out.exists():
        done = {json.loads(l)["uid"] for l in args.out.open(encoding="utf-8")}
    todo = [m for m in muts if m["mutation_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"待审计 {len(todo)} / 共 {len(muts)} 条 M0（续跑跳过 {len(done)}），"
          f"审计模型 {args.model}（独立于生成模型），max_tokens={args.max_tokens}",
          flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    jobs = [audit_one(gw, args.model, sem, tasks[m["task_id"]],
                      gold[m["criterion_id"]], m, args)
            for m in todo if m["criterion_id"] in gold]
    n_ok = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for i, coro in enumerate(asyncio.as_completed(jobs), 1):
            res = await coro
            if res:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}（落盘 {n_ok}）", flush=True)
    print(f"本轮审计成功 {n_ok}/{len(jobs)} -> {args.out}")

    rows = {}
    for l in args.out.open(encoding="utf-8"):
        d = json.loads(l)
        rows[d["uid"]] = d
    if args.sample_out:
        write_sample(args, rows, muts, gold, tasks)
    return 0 if gates(list(rows.values()), args.expect or len(muts),
                      args.sim_max) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--mutations", type=Path, required=True,
                    help="44_gen_m0.py 的产出（只读 variant_type=M0 的行）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample-out", type=Path, default=None,
                    help="人工抽检 HTML 路径（同名 .jsonl 一并导出）")
    ap.add_argument("--frac", type=float, default=0.20,
                    help="人工抽检比例，与 24_build_mutcheck.py 一致")
    ap.add_argument("--ls-key", default="m0_check_v1",
                    help="HTML 的 localStorage key，兼作抽样盐；换批次要换 key")
    ap.add_argument("--export-name", default="m0_check_result.json")
    ap.add_argument("--title", default="M0 同义改写抽检 · 20%")
    ap.add_argument("--model", default="claude-opus-5",
                    help="审计模型，必须独立于生成模型 gpt-5.2")
    ap.add_argument("--gateway-order", default="backup,primary")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke 用：只审前 N 条")
    ap.add_argument("--sim-max", type=float, default=0.92,
                    help="字面相似度上界（= 改写幅度下界），超过判改写不足")
    ap.add_argument("--expect", type=int, default=0,
                    help="目标条数（默认按 --mutations 的 M0 条数），用于 G5 覆盖率")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
