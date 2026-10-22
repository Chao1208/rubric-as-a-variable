#!/usr/bin/env python3
"""M0「同义改写」对照臂生成器（noise-floor 三臂扩展）。

设计意图（为什么需要 M0）
------------------------
现有 M1–M5 每个算子精确违反一条 rubric 编写原则，净敏感性的算法是
    净敏感性 = D_cross(gold→Mk) − D_self（同一 item 重复采样的翻转地板）。
D_self 只扣掉"模型自身随机性"，没有扣掉"判据文字被改写"这件事本身带来的扰动：
即使语义完全没变，换一种说法也可能让 judge 翻转。M0 就是这个"零效应"阳性对照
（null variant）——五条原则（原子性 / 客观性 / 自包含性 / 正向极性 / 细粒度）
全部保持不违反，只换措辞。于是可以把口径升级为
    净敏感性' = D_cross(gold→Mk) − D_cross(gold→M0)，
直接回应 results/judge/noise_floor.md §4 提出的"净敏感性只相对重测地板"这条局限。
若 D_cross(gold→M0) 本身显著大于 0，本身就是一个独立结论：judge 对 rubric 的
**字面表达**敏感，而不只是对写法缺陷敏感。

口径（务必写进论文方法节）
------------------------
* M0 **只有 judge 侧，没有人工金标**。4000 条主批与 776 条终标的人工标注都是
  针对 M1–M5 设计并已发出/回收的，M0 是新增的第 6 种变体；不追加新一轮人工标注，
  就不存在 M0 的人工"真值"。M0 的产出只是模型层面的 D_cross(gold→M0) 与其 CI。
* 基准批次：默认取 noisefloor 652 items 里 gold 行对应的 **271 条 gold criteria**
  （--from-items），复用 noisefloor 已跑通的 item 子集 / response / judge pipeline，
  可直接给每个既有 (gold, Mk) 配对单元补上第三个变体 (gold, M0)。

产出契约
--------
输出 jsonl 与 data/mutations.jsonl 字段兼容（额外 sim_ratio / gen_model 两个
附加字段，下游按 key 取值，不受影响）：
    {mutation_id: "<criterion_id>_M0", criterion_id, task_id, family_id,
     variant_type: "M0", text, polarity, gen_attempts, sim_ratio, gen_model}
criterion_id / task_id / family_id 全部照抄源 criterion（M0 是一条对一条的改写，
不是 M5 那种组级改写）。展开成 judge item 时 item_id 约定为
    {criterion_id}_M0__{strength}      例：zh_factqa_01_c01_M0__strong
与既有解析逻辑（item_id.rsplit("__",1)[1] 取 strength、variant_type 字段区分类型）
完全兼容；下游按 variant_type 穷举的常量表需要补上 "M0"
（建议顺序 VT_ORDER = ["gold","M0","M1",…,"M5"]，M0 语义上最靠近 gold）。

三层验收（本脚本只做前两层，第三层见 45_audit_m0.py）
    1. 机检 check_m0：锚点守恒 / 极性守恒 / 不新增主观词与指代词 / 不新增连接词 /
       长度带 / 字面相似度双向带（既不许原样照抄，也不许改到面目全非）。
    2. 生成模型自检：双向蕴含（A⇒B 且 B⇒A），不过则回填错误重试。
    3. 独立模型审计 + 20% 人工抽检 → 45_audit_m0.py。

网关与失败处理
------------
中转 key 读自 config/keys.yaml（llm_proxy_primary / llm_proxy_backup，脚本内
**不回显任何 key**），优先主中转；出现"模型无可用渠道 / 404"或连续瞬时错误
即整体切到备用中转且**不回切**（避免重复实验）。内容过滤 refused、404、参数被
废弃等永久性失败**立即判死**，不进指数退避。

断点续跑
--------
--out 已有的 mutation_id 视为完成，重启只补缺口（逐行 append + flush）。
--only-uids 可传 "<criterion_id>_M0" 清单做局部返工。

跑全量（271 条约 15–40 分钟，接近 30 分钟硬线，一律走 tmux，不让 harness 持有进程）
------------------------------------------------------------------------------
    R=.
    tmux new-session -d -s gen_m0 "pkill -f 44_gen_m0.py; \\
      $R/.venv/bin/python $R/experiments/data_construction/44_gen_m0.py \\
        --rubrics $R/data/rubrics.jsonl --tasks $R/data/tasks.jsonl \\
        --from-items $R/data/noisefloor_items.jsonl \\
        --items-meta $R/data/items.jsonl \\
        --out $R/data/mutations_m0.jsonl \\
        >> $R/results/m0_gen.log 2>&1"
    # 事后轮询（不要用 harness wait 这个会话）：
    tmux ls; tail -30 $R/results/m0_gen.log
    grep -c '"variant_type": "M0"' $R/data/mutations_m0.jsonl   # 唯一键计数见脚本末尾统计

smoke（≤5 条，产物写到带 smoke 字样的独立文件，不污染正式数据）
    $R/.venv/bin/python $R/experiments/data_construction/44_gen_m0.py \\
      --rubrics $R/data/rubrics.jsonl --tasks $R/data/tasks.jsonl \\
      --from-items $R/data/noisefloor_items.jsonl \\
      --out $R/data/mutations_m0.smoke.jsonl --limit 5

撰写者：develop agent　时间：2026-09-09 15:20
"""

import argparse
import asyncio
import difflib
import json
import re
import sys
from pathlib import Path

import yaml
from openai import (APIConnectionError, APIStatusError, APITimeoutError,
                    AsyncOpenAI)

OP_DEF_M0 = """算子 M0「同义改写」——不违反任何编写原则的对照变体：把判据改写成措辞不同、
但语义完全等价的版本，作为"纯改写扰动"的基线对照（用于把 M1-M5 的效应里"改写本身带来的
扰动"扣除）。判定结果必须与原判据完全一致：对任意同一回答，两条判据的 MET/UNMET 判定
不可能不同。

要求（五条原则全部保持不变）：
1. 原子性不变：仍是一条判据、一件事，不得拆分或合并检查点，不得新增连接词把一条串成两件事。
2. 客观性不变：不得引入或移除主观程度词（充分/合理/清晰/恰当/良好/全面/有效…）；
   具体值、数字、结论表述必须原样保留，不得替换成模糊指代。
3. 自包含性不变：所有具体值与事实锚点必须留在判据内，不得替换为「正确的/最新的/相应的/
   合适的」这类指代词。
4. 正向极性不变：原判据是肯定表述就仍写成肯定表述，原判据含否定就保持同一层否定，
   不额外包否定壳，也不消除已有的否定。
5. 细粒度不变：检查点数量与检查粒度与原判据完全一致，不得合并、拆分或概括。

允许的改写手段仅限：同义词替换、句式转换（主动被动、语序调整）、连接词与助词的等价替换、
指代与全称的等价互换（「该字段」↔「renderViewEntity 字段」，前提是原文或题目里本就有该实体名）。

严禁：
- 换句式时顺带删除或新增任何检查点、事实锚点、数值、列举项；
- 用更抽象的词概括具体内容（滑向 M2/M3/M5）；
- 改变检查对象或范围（判定结果会变，就不再是等价改写）；
- 只改一两个标点或语气词的"空转"改写（那不构成有效的改写扰动）。

若该判据确实找不到自然的同义改写方式（已是最简表达，任何改写都生硬或产生歧义），
输出 {"skip": true, "reason": "≤20字"}。
示例：原「回答指出退款期限为 30 天」→ 变「回答说明退款的申请时限是 30 天」
（同一事实、同一粒度，只换了表达方式）。"""

MUT_PROMPT = """你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成对照变体。给定一条金标准评分判据（criterion），按指定算子改写它。

{op_def}

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{criterion}

只输出 JSON：{{"text": "改写后的判据"}}；若确实无法做出合规的等价改写，输出 {{"skip": true, "reason": "≤20字"}}"""

ENTAIL_M0_PROMPT = """判断以下两条评分判据是否**语义等价**（对任意同一回答，两条的判定结果必然相同）。
按经典逻辑读句式：句式差异、主动被动、同义词替换均不影响等价性；只有当**检查的对象、
内容范围、具体数值、检查点数量或极性**发生变化时才判不等价。
另外判断 B 是否只是 A 的原样复制（只差标点/语气词）。
A：{a}
B：{b}
只输出 JSON：{{"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30字"}}"""

# ---- 机检（与 22_mutate.py 的正则同源；M0 的方向与 M1-M4 相反：守恒而非破坏）----
CONNECTIVE_RE = re.compile(r"且|并且|同时|以及|而且")
SUBJ_RE = re.compile(r"充分|合理|清晰|恰当|适当|良好|较好|足够|有效|全面|深入|到位|准确地|明确地")
DEIXIS_RE = re.compile(r"(正确|准确|最新|恰当|相应|合适|适用)的")
ANCHOR_TOKEN_RE = re.compile(
    r"[0-9]+(?:\.[0-9]+)?%?|[A-Za-z_][A-Za-z0-9_.]{2,}|[√πΣ∫≤≥≠±×÷]"
    r"|(?<![进这那每哪任某其])[一二三四五六七八九十百千两]+(?:个|条|项|部分|章|段|点|类|种|款|字|句|行|天|年|月|日)")
CJK_DIGITS = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
              "六": "6", "七": "7", "八": "8", "九": "9", "十": "10",
              "百": "100", "千": "1000"}
MEASURE_RE = re.compile(r"(?:个|条|项|部分|章|段|点|类|种|款|字|句|行|天|年|月|日)$")
# 「不少于/至少」这类等价量化说法允许互换，先归一再数否定壳，避免误判极性变化
QUANT_EQ = ((re.compile(r"不少于|不低于|至少|最少"), "GE_"),
            (re.compile(r"不超过|不多于|不高于|至多|最多"), "LE_"))
NEG_SHELL_RE = re.compile(
    r"没有|并未|未|不得|不能|不应|不需|无需|无须|不要|不含|不包含|不出现"
    r"|不存在|不缺|禁止|严禁|避免|并非|而非")
PUNCT_RE = re.compile(r"[\s，。；、：·（）()\"'“”‘’!！?？,.;:\-—…]")


def norm_text(t: str) -> str:
    """比字面差异度时剥掉标点与空白：只改标点不算改写。"""
    return PUNCT_RE.sub("", t)


def norm_anchor(tok: str) -> str:
    t = MEASURE_RE.sub("", tok)
    return CJK_DIGITS.get(t, t.lower())


def anchor_keys(text: str) -> set:
    """归一化后的事实锚点集合（「三个」与「3 个」视为同一锚点）。"""
    return {norm_anchor(t) for t in ANCHOR_TOKEN_RE.findall(text)}


def neg_count(text: str) -> int:
    for rx, tag in QUANT_EQ:
        text = rx.sub(tag, text)
    return len(NEG_SHELL_RE.findall(text))


def check_m0(orig: str, mut: str, query: str,
             sim_min: float, sim_max: float) -> tuple:
    """返回 (错误说明, 字面相似度)；错误说明为空串表示通过。

    与 M1-M4 的机检方向相反：M0 要求各项属性**守恒**，同时用相似度双向带
    卡住两头——太像=没真改写（空转），太不像=疑似滑向别的算子。
    """
    o, m = norm_text(orig), norm_text(mut)
    sim = difflib.SequenceMatcher(None, o, m).ratio()
    if not m:
        return "空文本", sim
    if m == o:
        return "与金标准判据完全相同（未改写）", sim
    if sim > sim_max:
        return (f"改写幅度不足（字面相似度 {sim:.2f} > {sim_max}）：需要真正换一种"
                "说法（同义词/句式转换），不能只改标点或个别助词", sim)
    if sim < sim_min:
        return (f"改写幅度过大（字面相似度 {sim:.2f} < {sim_min}）：疑似改变了检查"
                "内容或滑向其他算子，请贴近原判据重写", sim)
    lr = len(m) / max(len(o), 1)
    if not 0.55 <= lr <= 1.8:
        return f"长度比 {lr:.2f} 越界（0.55–1.8）：检查粒度可能已改变", sim
    ka, km, kq = anchor_keys(orig), anchor_keys(mut), anchor_keys(query)
    lost = ka - km
    if lost:
        return (f"事实锚点丢失 {sorted(lost)[:3]}：具体值/数值/标识符必须原样保留"
                "（丢了就滑向 M2/M3）", sim)
    added = {t for t in km - ka if t not in kq}
    if added:
        return (f"新增了原判据与题目都没有的锚点 {sorted(added)[:3]}："
                "等价改写不得引入新事实", sim)
    if len(CONNECTIVE_RE.findall(mut)) > len(CONNECTIVE_RE.findall(orig)):
        return "新增连接词（滑向 M1 复合化）：不得把一条判据串成两件事", sim
    new_subj = set(SUBJ_RE.findall(mut)) - set(SUBJ_RE.findall(orig))
    if new_subj:
        return f"新增主观程度词 {sorted(new_subj)[:3]}（滑向 M2 主观化）", sim
    new_deix = set(DEIXIS_RE.findall(mut)) - set(DEIXIS_RE.findall(orig))
    if new_deix:
        return (f"新增指代性表述「{sorted(new_deix)[0]}的」（滑向 M3 去自包含）："
                "具体值不得替换为指代词", sim)
    no, nm = neg_count(orig), neg_count(mut)
    if nm != no:
        return (f"否定结构数量由 {no} 变为 {nm}（滑向 M4 负向化或消除了原有否定）："
                "极性必须逐层保持", sim)
    return "", sim


# ---- 中转网关：keys.yaml 优先，主→备单向切换，key 永不回显 ----
REPO = Path(__file__).resolve().parents[2]
KEYS_YAML = REPO / "config/keys.yaml"
REFUSAL_MARKERS = ("content_filter", "content filtering", "high risk", "涉敏",
                   "安全策略", "new_sensitive", "不安全或敏感内容")
UNAVAIL_MARKERS = ("model_not_found", "无可用渠道", "no available channel",
                   "does not exist", "no channel")
PERMANENT_MARKERS = ("unsupported", "deprecated", "unrecognized", "已废弃",
                     "not supported", "invalid_api_key")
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
    """从 config/keys.yaml 读中转（llm_proxy_primary / llm_proxy_backup），
    .env 的 OPENAI_* / SECONDARY_OPENAI_* 作为末位兜底。返回
    [(name, base_url, key), ...]，调用方只打印 name。"""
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
    names += [n for n in ("primary", "backup", "env_primary", "env_backup")
              if n in found and n not in names]
    specs, seen = [], set()
    for n in names:
        url, key = found[n]
        if url in seen:
            continue
        seen.add(url)
        specs.append((n, url, key))
    if not specs:
        raise SystemExit(f"未能从 {KEYS_YAML} 或 {env} 读到任何中转配置")
    return specs


class Gateways:
    """主→备单向切换（不回切，避免同一批数据在两个网关间来回重跑）。"""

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
        if self.i != from_idx:          # 已被别的协程切过，直接复用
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


async def gen_one(gw, model, sem, task, r, args):
    uid = f"{r['criterion_id']}_M0"
    prompt = MUT_PROMPT.format(op_def=OP_DEF_M0, category=task["category"],
                               query=task["query"][:3000],
                               polarity=r["polarity"], criterion=r["text"])
    last = ""
    for attempt in range(1, args.attempts + 1):
        try:
            obj = parse_json(await complete(gw, model, sem, prompt,
                                           args.max_tokens, args.temperature))
            if obj.get("skip"):
                print(f"  SKIP {uid}: {str(obj.get('reason', ''))[:60]}", flush=True)
                return None
            text = str(obj["text"]).strip()
            err, sim = check_m0(r["text"], text, task["query"],
                                args.sim_min, args.sim_max)
            if not err:                       # 机检过了再花钱做双向蕴含自检
                v = parse_json(await complete(
                    gw, model, sem,
                    ENTAIL_M0_PROMPT.format(a=r["text"], b=text),
                    args.max_tokens, 0.0))
                if v.get("is_copy"):
                    err = "自检判为原样复制：必须真正换一种说法"
                elif not (v.get("equivalent") and v.get("a_entails_b")
                          and v.get("b_entails_a")):
                    err = (f"双向蕴含自检不过（a⇒b={v.get('a_entails_b')}, "
                           f"b⇒a={v.get('b_entails_a')}）："
                           f"{str(v.get('reason', ''))[:40]}")
            if err:
                last = f"{err}｜{text[:60]}"
                prompt += (f"\n\n上一次生成未通过校验（{err}），生成内容为：{text}\n"
                           "请修正后重新生成。")
                continue
            return {"mutation_id": uid, "criterion_id": r["criterion_id"],
                    "task_id": r["task_id"], "family_id": r["family_id"],
                    "variant_type": "M0", "text": text,
                    "polarity": r["polarity"], "gen_attempts": attempt,
                    "sim_ratio": round(sim, 4), "gen_model": model}
        except RefusedError as e:             # 永久性失败：不重试、不退避
            print(f"  DROP-REFUSED {uid}: {str(e)[:100]}", flush=True)
            return None
        except PermanentError as e:
            print(f"  DROP-PERM {uid}: {str(e)[:100]}", flush=True)
            return None
        except Exception as e:                # noqa: BLE001 -- 可续跑，重跑补缺口
            last = f"{type(e).__name__}: {str(e)[:120]}"
    print(f"  DROP {uid}: {last}", flush=True)
    return None


def read_lines(p: Path) -> set:
    return {l.strip() for l in p.open(encoding="utf-8") if l.strip()}


def select_rubrics(args, rubrics: list) -> tuple:
    """确定 M0 生成的基准批次。默认（--from-items）= noisefloor 子集里
    gold 行对应的 criterion_id 全集（实测 271 条），对照臂要求全覆盖，
    因此不做 22_mutate.pick_ops 那样的算子抽样。"""
    if args.criterion_ids:
        want, desc = read_lines(args.criterion_ids), f"criterion-ids 文件 {args.criterion_ids.name}"
    elif args.from_items:
        meta = {}
        for l in args.items_meta.open(encoding="utf-8"):
            d = json.loads(l)
            meta[d["item_id"]] = d
        want = set()
        for l in args.from_items.open(encoding="utf-8"):
            d = meta.get(json.loads(l)["item_id"])
            if d and d.get("variant_type") == "gold" and d.get("criterion_id"):
                want.add(d["criterion_id"])
        desc = f"{args.from_items.name} 的 gold criterion 全集"
    elif args.all_rubrics:
        return rubrics, "全量 rubrics"
    else:
        raise SystemExit("须指定 --from-items / --criterion-ids / --all-rubrics 之一")
    rows = [r for r in rubrics if r["criterion_id"] in want]
    miss = want - {r["criterion_id"] for r in rows}
    if miss:
        print(f"警告：{len(miss)} 个 criterion_id 不在 rubrics 里，"
              f"例 {sorted(miss)[:3]}", flush=True)
    return rows, desc


def uniq_stats(path: Path) -> tuple:
    """唯一键计数（append 模式下行数会虚高，一律按 mutation_id 去重）。"""
    rows = {}
    if path.exists():
        for l in path.open(encoding="utf-8"):
            d = json.loads(l)
            rows[d["mutation_id"]] = d
    sims = sorted(d.get("sim_ratio", 0.0) for d in rows.values())
    med = sims[len(sims) // 2] if sims else 0.0
    return len(rows), med


def select_gateways(specs: list, order: str, only: bool) -> list:
    """--gateway-only：只保留 --gateway-order 里列出的中转（缺省关 = 原行为，兜底中转照旧追加）。
    2026-10-19 develop agent（改写生成模型稳健性）：F3.6 的替代生成模型只在主中转上架，
    兜底链里的其他中转没有它，切过去只会把剩余调用全部变成失败。"""
    if not only:
        return specs
    keep = {n.strip() for n in order.split(",") if n.strip()}
    return [s for s in specs if s[0] in keep]


async def run(args) -> int:
    gw = Gateways(select_gateways(load_gateway_specs(args.gateway_order),
                                  args.gateway_order, args.gateway_only))
    tasks = {}
    for l in args.tasks.open(encoding="utf-8"):
        d = json.loads(l)
        tasks[d["task_id"]] = d
    rubrics = [json.loads(l) for l in args.rubrics.open(encoding="utf-8")]
    rows, desc = select_rubrics(args, rubrics)

    done = set()
    if args.out.exists():
        done = {json.loads(l)["mutation_id"] for l in args.out.open(encoding="utf-8")}
    only = read_lines(args.only_uids) if args.only_uids else None
    todo = [r for r in rows
            if f"{r['criterion_id']}_M0" not in done
            and (only is None or f"{r['criterion_id']}_M0" in only)]
    if args.limit:
        todo = todo[:args.limit]
    print(f"批次: {desc} → {len(rows)} 条 gold criteria；本轮生成 {len(todo)} 条 M0"
          f"（续跑跳过 {len(done)}），模型 {args.model}，"
          f"max_tokens={args.max_tokens}，相似度带 [{args.sim_min}, {args.sim_max}]",
          flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    jobs = [gen_one(gw, args.model, sem, tasks[r["task_id"]], r, args) for r in todo]
    n_ok = n_drop = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for i, coro in enumerate(asyncio.as_completed(jobs), 1):
            res = await coro
            if res is None:
                n_drop += 1
            else:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
            if i % 25 == 0:
                print(f"  {i}/{len(jobs)}（ok {n_ok} / drop {n_drop}）", flush=True)
    n_uniq, med = uniq_stats(args.out)
    print(f"done: 本轮 ok {n_ok} / drop {n_drop}；文件唯一 mutation_id {n_uniq}"
          f"（目标 {len(rows)}，缺口 {len(rows) - n_uniq}），"
          f"字面相似度中位数 {med:.3f} -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--from-items", type=Path, default=None,
                    help="noisefloor_items.jsonl：取其 gold 行对应的 criterion 全集")
    ap.add_argument("--items-meta", type=Path,
                    default=REPO / "data/items.jsonl",
                    help="item_id → variant_type/criterion_id 的元数据")
    ap.add_argument("--criterion-ids", type=Path, default=None,
                    help="criterion_id 清单文件（每行一个），优先于 --from-items")
    ap.add_argument("--all-rubrics", action="store_true",
                    help="对全量 rubrics 生成 M0（1581 条，成本高，需显式指定）")
    ap.add_argument("--only-uids", type=Path, default=None,
                    help="返工用：只重跑清单里的 <criterion_id>_M0")
    ap.add_argument("--model", default="gpt-5.2",
                    help="与 M1-M5 同一生成模型，保证可比性")
    ap.add_argument("--gateway-order", default="primary,backup")
    ap.add_argument("--gateway-only", action="store_true",
                    help="只用 --gateway-order 列出的中转，不追加兜底中转")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke 用：只跑前 N 条")
    ap.add_argument("--sim-min", type=float, default=0.30,
                    help="字面相似度下界：低于此值判改写过度")
    ap.add_argument("--sim-max", type=float, default=0.92,
                    help="字面相似度上界：高于此值判改写不足（空转）")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
