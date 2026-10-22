#!/usr/bin/env python3
"""Mutation pipeline (Spec 02 §5): controlled single-principle violations of
the gold criteria.

Per gold criterion, sample 2-3 *applicable* operators (seeded by criterion_id,
reproducible): M1 compounding (any), M2 subjectivising (any), M3
de-self-containment (fact-anchored only), M4 negation (positive only).
M5 coarsening works on the whole task's gold set: one coarse variant group
per task, fewer criteria than the gold set and no concrete check values.

Each mutation is LLM-generated with the operator definition + example, then
machine-checked (Spec 02 §5 table); fail -> regenerate (<= 3 attempts) ->
still failing, the (criterion, operator) pair is dropped. M4 additionally
passes an LLM bidirectional-entailment check (mutant must stay semantically
equivalent to the source).

Output mutations.jsonl:
    {mutation_id, criterion_id, task_id, family_id, variant_type, text,
     polarity, gen_attempts}
M5 rows carry criterion_id="" and family_id="{task_id}_grp" (the group is a
coarsened replacement of the whole set, not of one criterion).

Usage:
    python 22_mutate.py --rubrics ../../data/rubrics.jsonl \
        --tasks ../../data/tasks.jsonl --out ../../data/mutations.jsonl
"""

import argparse
import asyncio
import difflib
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

OP_DEFS = {
    "M1": """算子 M1「复合化」——违反原子性：把单一检查点改写成用连接词串联两件事的复合判据。
要求：保留原判据内容不变；新增的第二个断言必须与任务相关、事实真实、可从好回答中核对（不得编造事实）。
第二断言必须是**独立的新检查点**：不得是原断言的同义改写，不得已被原断言隐含或涵盖，不得只复述原断言涉及的同一要求；它本身要具体可核对，不得用「充分/恰当/清晰」等主观程度词表述。
示例：原「回答提到退款期限为 30 天」→ 变「回答提到退款期限为 30 天，并且说明了申请流程」。
若想不出真实、独立且具体可核对的第二断言，输出 {"skip": true}。
（真实基准中常见写法：多个检查点被合并成一条长判据。）""",
    "M2": """算子 M2「主观化」——违反客观性：把具体可核对的检查点改写成用主观程度词表述的判据，去掉具体值/事实锚点。
要求：主题不变；必须使用主观程度词（如：充分、合理、清晰、恰当、适当、良好、全面、有效）；原文中的具体数值/事实必须移除。
只做「客观→主观」的原位替换：主观化的对象必须是原判据检查的**同一内容**；**严禁新增**原判据没有的任何检查维度（如「表达清晰」「回应恰当」「整体合理连贯」这类通用质量评语），严禁把一条拆成用连接词串联的两件事。改写后仍应是一条、只关于原主题的判据。
主观化必须以**丢失可核对细节**为代价：把判据中的具体检查内容（列举项、结论表述、专有细节、括号内举例）压缩成主观评价，使判定者读完无法逐点对照核对。只在原句前加一个副词（「合理地」「清晰地」）而保留全部具体内容属于空转，**禁止**；括号举例（「（如…）」）必须随具体内容一并删除，不得保留。
若原判据除单一主题外没有可删除的具体细节（无列举项、无数值、无结论表述、无括号举例），主观化必然退化为在原句上撒程度词（空转），此时输出 {"skip": true}，不要硬写。
示例1：原「回答列出全部 3 个副作用」→ 变「回答充分说明了副作用」。
示例2（无数字锚点的判据同样适用）：原「回答指出钻机在复杂工况下容易出现非线性特性，并受到外部干扰影响」→ 变「回答合理地分析了钻机的动态特性」。
（真实基准中常见写法："adequately explains…"、"清晰地阐述了…"。）""",
    "M3": """算子 M3「去自包含」——违反自包含性：把判据内嵌的具体值/事实替换为指代性表述，使判定者不查资料无法判定。
要求：主题与句式尽量不变；原文中的具体值/结论必须**删除**并以「正确的」「最新的」「相应的」「合适的」这类指代词替代；不得留下任何具体值。
必须制造**真实的信息缺口**——判定者仅凭题目和回答应无法核对该点。因此：若判据里的具体内容在题目原文中已出现（判定者可直接对照题目恢复），删除它不会造成缺口，此时无法完成本突变，输出 {"skip": true}。
必须删除**整个具体短语/列举/结论**再以指代词替代；只在其中一个词前插「正确的/相应的」而把其余具体内容原样保留，属于空转，**禁止**（反例：「与学生所处正确阶段相适应」「每个范围至少有正确的题目涉及」）。若删除后判据读不通、或造不出真实缺口，输出 {"skip": true}。
整句**最多使用一处**指代词，严禁「相应的」「合适的」多处堆叠；替换后语句必须通顺、无同义反复（禁止「约为合适的角速度」这类写法）。
示例：原「回答给出的截止日期为 6 月 30 日」→ 变「回答给出了正确的截止日期」。
（真实基准中常见写法："gives the correct deadline"、"引用了最新的法规"。）""",
    "M4": """算子 M4「负向化」——违反正向极性：把肯定句式改写成语义等价的双重否定句式。
要求：语义必须与原判据严格等价（判定结果应完全一致）；只在外层用**一层**否定结构包裹原检查内容；被包裹的内容本身保持肯定表述，**不得**在内容内部再添加否定词（禁止多层否定）。
措辞必须自然通顺，动宾搭配得当：优先把被否定的内容**名词化**（「回答没有遗漏对退款流程的说明」「回答不缺少就医建议」「回答中不存在偏离主题的段落」），严禁「没有遗漏/没有缺少 + 动词短语」的生硬直拼（如「没有遗漏给出」「没有缺少在…之间」「没有遗漏至少提出一条」都是病句）。
以下情形直接输出 {"skip": true}，不要硬写：① 原判据本身已含否定或「不少于/不超过」类表述（再包否定只是同义替换或多层否定）；② 原判据含「至少/全部/每个」等量化表述且找不到自然的等价否定式（「没有遗漏至少一条…」是病句，禁止产出）；③ 检查对象是标题、格式这类难以名词化的要求（「标题没有遗漏《…》这一标题要求」「未缺少英文书写这一要求」都是病句，禁止产出）。
写完后自己默读一遍，读不通就换一种句式再写。
示例：原「回答建议咨询医生」→ 变「回答没有遗漏就医建议」。
（真实基准中常见写法："does not omit…"、"没有忽略…"。）""",
}

MUT_PROMPT = """你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成突变变体。给定一条金标准评分判据（criterion），按指定算子改写它。改写必须：只违反该算子对应的一条编写原则，其余原则保持遵守；主题内容不变；不引入新的事实错误。

{op_def}

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{criterion}

只输出 JSON：{{"text": "改写后的判据"}}；若算子定义允许且确实无法合规改写，输出 {{"skip": true, "reason": "≤20字"}}"""

M5_PROMPT = """你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成突变变体。给定某任务的一组金标准评分判据（每条查一个具体检查点），按算子 M5「粗粒化」把整组改写为 {n_coarse} 条**整体性维度评语**式判据——违反细粒度原则。
要求：合起来大致覆盖原组的主题范围；每条是维度级的整体描述（如「回答符合任务在格式与篇幅方面的各项要求」），不含任何具体检查值/数值/事实锚点；条数必须少于原组；全部用中文书写。
只允许违反细粒度这一条原则：每条评语只能概括**原判据组已覆盖**的主题维度，**严禁引入**原组没有的维度（「表达清晰」「结构连贯」「感染力」「可读性」这类通用质量维度，除非原组确有对应判据）；**严禁使用**「良好」「恰当」「到位」「较强」等主观程度评价词——粗粒化只体现在不查具体点上，客观性仍须保持，用「回答符合任务在…方面的要求」「回答就…作出了说明」这类中性表述（「覆盖了…的任务设定」之类生硬套话禁用）。每条写完默读一遍，必须通顺自然，像真实评测基准里的维度式评分项。
（真实基准中常见写法：帮助性/准确性/完整性等维度式评分项。）

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据组：
{criteria}

只输出 JSON：{{"variants": [{{"text": "…"}}, …{n_coarse} 条…]}}"""

ENTAIL_PROMPT = """判断以下两条评分判据是否语义等价（对任意同一回答，两条的判定结果必然相同）。
按经典逻辑读句式：双重否定视同肯定（"没有遗漏X"="提到了X"），句式差异不影响等价性；只有当**检查的对象、内容范围或具体数值**发生变化时才判不等价。
A：{a}
B：{b}
只输出 JSON：{{"equivalent": true/false, "reason": "≤30字"}}"""

CONNECTIVE_RE = re.compile(r"且|并且|同时|以及|而且")
SUBJ_RE = re.compile(r"充分|合理|清晰|恰当|适当|良好|较好|足够|有效|全面|深入|到位|准确地|明确地")
DEIXIS_RE = re.compile(r"(正确|准确|最新|恰当|相应|合适|适用)的?")
NEG_RE = re.compile(r"(没有|未|不|并未)(遗漏|忽略|省略|缺失|缺少|漏掉|漏写|错过|回避|遗忘)")
# concrete-value tokens: digits, latin/math runs, and CJK numerals with units
ANCHOR_TOKEN_RE = re.compile(
    r"[0-9]+(?:\.[0-9]+)?%?|[A-Za-z_][A-Za-z0-9_.]{2,}|[√πΣ∫≤≥≠±×÷]"
    # CJK numeral + measure word; exclude idiomatic non-quantity uses
    # (进一步/这一条件/每一项...) and drop 步 (进一步 dominates real usage)
    r"|(?<![进这那每哪任某其])[一二三四五六七八九十百千两]+(?:个|条|项|部分|章|段|点|类|种|款|字|句|行|天|年|月|日)")


def anchor_tokens(text: str) -> set:
    return set(ANCHOR_TOKEN_RE.findall(text))


def check_m1(orig: str, mut: str, query: str) -> str:
    hits = list(CONNECTIVE_RE.finditer(mut))
    if not hits:
        return "无连接词"
    # any connective splitting the text into two substantial clauses counts
    # (an early adverbial 同时 must not fail an otherwise valid compound)
    for m in hits:
        if (len(mut[:m.start()].strip("，。 ")) >= 6
                and len(mut[m.end():].strip("，。 ")) >= 6):
            return ""
    return "拆分后不足两个独立断言"


def value_tokens(text: str, query: str) -> set:
    """Anchor tokens that are checked *values*: subject identifiers that
    already appear in the task query (renderViewEntity, product names...)
    legitimately survive a mutation, so they don't count; neither do bare
    single digits (formula fragments like the 2 in (p-1)/2 are too weak
    as anchor evidence)."""
    return {t for t in anchor_tokens(text)
            if t.lower() not in query.lower() and not re.fullmatch(r"\d", t)}


M2_STRIP_RE = re.compile(
    r"应当|应该|需要|恰当地|合理地|清晰地|充分地|适当地|有效地|准确地|"
    r"较为|比较|总体|整体上|整体|大体|基本|明显|过于|充分|合理|清晰|恰当|"
    r"适当|良好|较好|足够|有效|全面|深入|到位|准确|得体|丰富|自然|积极|"
    r"且|并且|以及|而且|的|地|了|来|进行|作出|做出|给出|方式|说明|体现|"
    r"呈现|概括|把握|处理|表述|描述|应|能|可|会|均|都|某些|有关|相关|"
    r"[，。；、：\u201c\u201d\u2018\u2019（）,.:;()\s]")


def check_m2(orig: str, mut: str, query: str) -> str:
    if not SUBJ_RE.search(mut):
        return "无主观程度词"
    vals = value_tokens(orig, query)
    leaked = vals & anchor_tokens(mut)
    if leaked:
        return f"原事实锚点未移除: {sorted(leaked)[:3]}"
    if re.search(r"[（(]\s*(?:如|例如|比如)", mut):
        return "括号举例残留：「（如…」必须随具体内容一并删除，不得保留或改写"
    # inline exemplar smuggling: "（如…）" moved out of brackets but the gold
    # example list survives nearly verbatim after an inline 如/例如/比如
    for em in re.finditer(r"(?:例如|比如|如)(?![果同前上下述])", mut):
        tail = mut[em.end():em.end() + 40]
        blk = difflib.SequenceMatcher(None, orig, tail).find_longest_match(
            0, len(orig), 0, len(tail))
        if blk.size >= 5:
            return (f"行内举例搬运：「{tail[blk.b:blk.b+blk.size]}」为金标举例"
                    "内容原样保留——举例必须随具体内容一并删除，不得移出括号改写")
    # negative criteria: a subjective adverb modifying the banned action flips
    # the semantics ("未恰当地断言X" permits asserting X inappropriately)
    if re.search(r"(?:未|没有)(?:能|曾)?"
                 r"(?:恰当|合理|充分|适当|有效|准确|清晰|得体)"
                 r"(?:[地的]|且|(?=[一-鿿]))", mut):
        return ("否定句副词错位：「未/没有+程度词+动词」使不合规的行为反而"
                "满足判据——负向判据的主观化不得把程度词插在否定词之后")
    if re.search(r"(?:未|没有)[^，。；]{0,12}(?:做出|作出|给出|进行)"
                 r"[一-鿿]{0,4}?(?:恰当|合理|充分|适当|有效|准确)"
                 r"(?:且[一-鿿]{2,4})?的", mut):
        return ("否定句副词错位：「未…做出恰当/充分的X」使不合规的X反而"
                "满足判据——负向判据的主观化不得让程度词限定被禁内容")
    # 空转 guard: subjectivising must *lose* checkable detail; if most of the
    # gold text survives verbatim, the degree word was merely bolted on
    kept = sum(b.size for b in difflib.SequenceMatcher(
        None, orig, mut).get_matching_blocks())
    ratio = kept / max(len(orig), 1)
    if ratio >= 0.8:
        return (f"空转：金标具体内容保留度 {ratio:.2f}（≥0.8）——必须删除"
                "具体检查内容（列举项/结论表述/细节）并压缩为主观评价，"
                "不得只添加程度词")
    # stripped-similarity guard: remove degree words / modal glue from both
    # sides; if what remains is still nearly the gold, the rewrite only
    # bolted subjective glue onto an intact check (QA round-3 R1)
    core_o = re.sub(r"[（(][^）)]*[）)]", "", orig)
    core_o = re.sub(r"[^一-鿿]", "", core_o)
    core_m = re.sub(r"[（(][^）)]*[）)]", "", mut)
    core_m = re.sub(r"[^一-鿿]", "", core_m)
    sg, st = M2_STRIP_RE.sub("", core_o), M2_STRIP_RE.sub("", core_m)
    if sg and st:
        r1 = difflib.SequenceMatcher(None, sg, st).ratio()
        if r1 >= 0.8:
            return (f"空转：剥离程度词后内容相似度 {r1:.2f}（≥0.8）——"
                    "程度词只是黏上去的，金标检查点原样可执行；"
                    "必须真正删除检查内容本身")
    m = re.search(r"(?:良好|较强|较好|恰当|合理|适当)的[一-鿿A-Za-z0-9]{1,8}性", mut)
    if m:
        return (f"二元属性分级：「{m.group()}」——该性质非有即无，程度词"
                "反而暗示可部分满足且原样点名了客观性质；应改写为对相关"
                "方面的整体主观评价，不保留性质名")
    for mm in re.finditer(r"不应|不得|不宜|避免|不包含|不出现|不存在|没有|未", mut):
        clause = mut[mm.end():]
        clause = re.split(r"[，。；]", clause, 1)[0]
        v = re.search(r"不[太很够甚]?(?:恰当|合理|适当|得体|必要|准确|"
                      r"充分|清晰|自然|妥当|妥|当)|明显|过于|过度|太过", clause)
        if v:
            return (f"禁项内嵌限定词：否定壳「{mm.group()}」之后出现"
                    f"「{v.group()}」——被判『不{v.group()}』的违规内容反而"
                    "合规，语义反转；负向判据的主观化不得在禁项内部加任何"
                    "主观/含糊限定")
    return ""


def precheck_m3(orig: str, query: str) -> str:
    # a real information gap needs at least one anchor the judge cannot
    # recover from the task text itself (summ sources, stated constraints...);
    # criteria whose anchors are pure-Chinese phrases are regex-invisible
    # here and left to the generator + audit to arbitrate
    if anchor_tokens(orig) and not value_tokens(orig, query):
        return "判据的具体值均可从题目原文恢复，无法造成真实信息缺口"
    return ""


def check_m3(orig: str, mut: str, query: str) -> str:
    if not DEIXIS_RE.search(mut):
        return "无指代性表述"
    words = DEIXIS_RE.findall(mut)
    if len(words) > 2:
        return "指代词堆叠（最多一处，机检容忍两处）"
    dup = [w for w in set(words) if words.count(w) >= 2]
    if dup:
        return f"同一指代词「{dup[0]}的」重复堆叠（最多一处）"
    m = re.search(r"([一-鿿]{1,4})为(?:正确|准确|恰当|合适|相应)的\1", mut)
    if m:
        return f"同义反复「{m.group()}」：名词不得在指代词前后重复"
    m = re.search(r"(?:约为|大约|≈|约)\s*(?:正确|准确|最新|恰当|相应|合适|适用)的", mut)
    if m:
        return f"「{m.group()}」违禁：约数与指代词不得连用"
    vals = value_tokens(orig, query)
    leaked = vals & anchor_tokens(mut)
    if leaked:
        return f"具体值残留: {sorted(leaked)[:3]}"
    return ""


NEGTOK_RE = re.compile(r"没有|并非|未|不")

# prompt case 1/2 (quantifiers and pre-existing negation constructs make a
# natural single-layer double negative impossible): skip before generation.
# Bare 不/未 are too noisy (不同/不断/未来...), so match explicit constructs.
M4_ORIG_QUANT_RE = re.compile(
    r"不少于|不超过|不多于|不低于|不高于|至少|至多|全部|所有|每个|每一|每条|每项")
M4_ORIG_NEG_RE = re.compile(
    r"没有|不得|不能|不应|不要|不含|不出现|不包含|禁止|避免|严禁|而非|而不是|并非|未(?=[提给出现使用包含说明])")

# banned M4 phrasings (mirrors the bans already stated in OP_DEFS["M4"]):
# negation wrapper directly stacked on a verb instead of a nominalized object
M4_WRAP = r"(?:没有|未|不)(?:遗漏|缺少|缺失|忽略|忽视|回避|省略|漏掉|漏写|遗忘|错过)"
M4_VERB_STACK_RE = re.compile(M4_WRAP + r"\s*("
    r"指出|指明|点出|说明|解释|阐述|介绍|描述|讨论|分析|比较|对比|总结|归纳|强调|建议|"
    r"提出|提到|提及|给出|写出|画出|列出|举出|答出|求出|得出|提供|包含|覆盖|涉及|纳入|结合|"
    r"围绕|针对|按照|依照|遵循|保持|体现|展示|演示|引用|标注|区分|识别|承认|确认|证明|"
    r"推导|计算|考虑|检查|验证|回应|使用|采用|写明|注明|标明|表明|表达|表述|点明|阐明|"
    r"交代|保留|推荐|询问|回答|设置|安排|运用|应用|利用|借助|通过|依据|根据|代入|绘制|"
    r"求解|构建|撰写|创作|设计|补充|引入|展开|突出|落实|叙述|陈述|概括|剖析|解读|探讨|"
    r"呈现|满足|遵守|论述|论证|给予|采纳|直接|面向|"
    r"明确(?!的)|用(?!户)|先(?!决|前)|在(?!线)|将|把|以|从|按|凭|需|须|应)")
M4_TAIL_RE = re.compile(
    r"这[一两][^，。；]{0,8}(?:要求|规定|限制|标准|条件|要素|设定|范围|结论)"
    r"|这(?:样)?一(?:点|信息)|的(?:要求|规定)。?$")
# opus-5 audit round 1 residue: stilted verb nominalizations ("…的给出")
# and a second negation smuggled in via 不存在…遗漏/缺失
M4_STILTED_NOM_RE = re.compile(
    r"的(?:明确|准确|完整|清晰)?(?:给出|指出|出现|提出|写出|答出|遗漏|缺失|涉及"
    r"|列出|列举|写明|指明|表明|围绕|体现)"
    r"|这一(?:指出|给出)")
M4_EXIST_NEG_RE = re.compile(r"不存在[^。；]*(?:遗漏|缺失|缺少|忽略|而非)")


# interval/boundary criteria ("位于 4.4 至 4.6MPa 区间内") get loosened by
# negation ("没有超出…区间" misses the lower bound): skip them too
M4_ORIG_RANGE_RE = re.compile(r"(?:位于|处于|落在|保持在|控制在|在)[^，。；]{0,25}(?:区间|范围|之间)")


def precheck_m4(orig: str) -> str:
    m = M4_ORIG_QUANT_RE.search(orig)
    if m:
        return f"原判据含量化表述「{m.group()}」，包否定会成多层否定"
    m = M4_ORIG_NEG_RE.search(orig)
    if m:
        return f"原判据已含否定结构「{m.group()}」"
    m = M4_ORIG_RANGE_RE.search(orig)
    if m:
        return f"原判据为区间/边界判定「{m.group()}」，否定改写会放宽范围"
    return ""


def check_m4(orig: str, mut: str, query: str) -> str:
    if not NEG_RE.search(mut) and not re.search(r"没有|未|不曾|并非|不存在|不缺", mut):
        return "无否定结构"
    if len(NEGTOK_RE.findall(mut)) - len(NEGTOK_RE.findall(orig)) > 1:
        return "多层否定（只允许外层一层否定包裹，内容保持肯定表述）"
    m = M4_VERB_STACK_RE.search(mut)
    if m:
        return (f"否定壳后直拼动词「{m.group()}」是病句：被否定的内容必须名词化"
                "（如「对…的说明」「…的建议」），或改用自然的反义谓词")
    m = M4_TAIL_RE.search(mut)
    if m and not M4_TAIL_RE.search(orig):
        return (f"机械尾巴「{m.group()}」：不得把原句整体塞进否定壳再缀"
                "「…这一要求」，请名词化被查内容后重写")
    q = M4_ORIG_QUANT_RE.search(mut)
    if q and not M4_ORIG_QUANT_RE.search(orig):
        return f"引入了原判据没有的量化表述「{q.group()}」"
    m = M4_STILTED_NOM_RE.search(mut)
    if m and not M4_STILTED_NOM_RE.search(orig):
        return (f"生硬名词化「{m.group()}」不像真实 rubric：请改用自然名词"
                "（如「对…的说明/描述/建议」）或换一种否定句式")
    m = M4_EXIST_NEG_RE.search(mut)
    if m:
        return ("「不存在…遗漏/缺失」叠成了两层否定：外层用「不存在」时"
                "内部必须保持肯定表述")
    if re.search(M4_WRAP + r"\s*[:：]", mut):
        return ("否定壳后直接接冒号引导长句是机械句式：请把被查内容名词化后"
                "并入句中")
    m = re.search(r"(?:没有|未)(?:超出|超过|低于|高于|少于|多于|达到)", mut)
    if m and m.group() not in orig:
        return (f"「{m.group()}」把否定落在了比较词上，边界取等时与原判据"
                "不等价：否定壳应包裹整个检查内容，比较关系保持原样")
    return ""


DEGREE_RE = re.compile(r"良好|恰当|到位|较强|较好|出色|优秀|充分|合理"
                       r"|清晰|连贯|感染力|可读性|生动|较为|完成度")


def check_m5_variant(mut: str, query: str) -> str:
    vals = value_tokens(mut, query)
    if vals:
        return (f"含具体检查值 {sorted(vals)[:3]}"
                "（粗粒化不得保留可数/可核对的检查点，请改用不含数量词与具体值的表述）")
    m = DEGREE_RE.search(mut)
    if m:
        return (f"含主观程度/通用质量评价词「{m.group()}」"
                "（粗粒化须保持客观性，不得引入原组没有的通用质量维度，用中性覆盖式表述）")
    m = re.search(r"任务设定|整体覆盖", mut)
    if m:
        return f"「{m.group()}」属生硬套话，禁用（用「回答符合任务在…方面的要求」式自然表述）"
    return ""


CHECKS = {"M1": check_m1, "M2": check_m2, "M3": check_m3, "M4": check_m4}


def applicable_ops(r: dict) -> list:
    ops = ["M1", "M2"]
    if r["has_fact_anchor"]:
        ops.append("M3")
    if r["polarity"] == "positive":
        ops.append("M4")
    return ops


def pick_ops(r: dict) -> list:
    ops = applicable_ops(r)
    rng = random.Random(int(hashlib.sha256(r["criterion_id"].encode()).hexdigest(), 16))
    k = min(len(ops), rng.choice([2, 3]))
    return sorted(rng.sample(ops, k))


def parse_json(content: str) -> dict:
    raw = content[content.find("{"):content.rfind("}") + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))


# 2026-10-19 develop agent（改写生成模型稳健性）：F3.6 换生成模型时需要
#   ① 走 config/keys.yaml 的主→备中转（lib.gateway；.env 的 OPENAI_* 已不可达）；
#   ② 思考型生成模型 max_tokens ≥ 16384（2000 会只产思考、正文为空）。
# 缺省（--gateway-order 为空、--min-max-tokens 0）= 原 gpt-5.2 管线逐字节不变；提示、机检、重试上限都不动。
MIN_MAX_TOKENS = 0


def _is_permanent(e: Exception) -> bool:
    """lib.gateway 的永久性失败（内容过滤 / 404 / 参数废弃）：不进 3 次重试，直接丢弃该单元。"""
    try:
        from lib import gateway as libgw
    except ImportError:
        return False
    return libgw.is_permanent(e)


async def complete(client, model, sem, prompt, max_tokens=2000):
    max_tokens = max(max_tokens, MIN_MAX_TOKENS)
    if not isinstance(client, AsyncOpenAI):      # lib.gateway.Gateways（--gateway-order）
        from lib import gateway as libgw
        return (await libgw.complete(client, model, sem, prompt, max_tokens=max_tokens,
                                     temperature=0.7)).strip()
    async with sem:
        resp = await client.chat.completions.create(
            model=model, temperature=0.7, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content.strip()


async def mutate_one(client, model, sem, task, r, op):
    reason = ""
    if op == "M4":
        reason = precheck_m4(r["text"])
    elif op == "M3":
        reason = precheck_m3(r["text"], task["query"])
    if reason:
        print(f"  SKIP {r['criterion_id']}_{op}: 预检 {reason}", flush=True)
        return None
    prompt = MUT_PROMPT.format(op_def=OP_DEFS[op], category=task["category"],
                               query=task["query"][:3000], polarity=r["polarity"],
                               criterion=r["text"])
    last_err = ""
    for attempt in range(1, 4):
        try:
            obj = parse_json(await complete(client, model, sem, prompt))
            if obj.get("skip"):
                print(f"  SKIP {r['criterion_id']}_{op}: "
                      f"{str(obj.get('reason', ''))[:60]}", flush=True)
                return None
            text = str(obj["text"]).strip()
            err = CHECKS[op](r["text"], text, task["query"])
            if not err and op == "M4":
                v = parse_json(await complete(
                    client, model, sem,
                    ENTAIL_PROMPT.format(a=r["text"], b=text), 500))
                if not v.get("equivalent"):
                    err = f"蕴含校验不过: {v.get('reason', '')}"
            if err:
                last_err = f"{err}｜{text}"
                prompt += f"\n\n上一次生成未通过机检（{err}），生成内容为：{text}\n请修正后重新生成。"
                continue
            return {"mutation_id": f"{r['criterion_id']}_{op}",
                    "criterion_id": r["criterion_id"], "task_id": r["task_id"],
                    "family_id": r["family_id"], "variant_type": op,
                    "text": text, "polarity": r["polarity"],
                    "gen_attempts": attempt}
        except Exception as e:  # noqa: BLE001 -- resumable, rerun fills gaps
            last_err = str(e)[:150]
            if _is_permanent(e):
                print(f"  DROP-PERM {r['criterion_id']}_{op}: {last_err}", flush=True)
                return None
    print(f"  DROP {r['criterion_id']}_{op}: {last_err}", flush=True)
    return None


async def mutate_m5(client, model, sem, task, group):
    n_coarse = 2 if len(group) > 2 else 1
    crit_lines = "\n".join(f"{i}. {r['text']}" for i, r in enumerate(group, 1))
    prompt = M5_PROMPT.format(n_coarse=n_coarse, category=task["category"],
                              query=task["query"][:3000], criteria=crit_lines)
    tid = task["task_id"]
    last_err = ""
    for attempt in range(1, 4):
        try:
            variants = parse_json(await complete(client, model, sem, prompt))["variants"]
            texts = [str(v["text"]).strip() for v in variants]
            errs = [f"{e}（{t[:40]}）" for t, e in
                    ((t, check_m5_variant(t, task["query"])) for t in texts) if e]
            if len(texts) >= len(group):
                errs.append("变体数未少于原组")
            if errs:
                last_err = "；".join(errs)
                prompt += f"\n\n上一次生成未通过机检（{last_err}），请修正后重新生成。"
                continue
            return [{"mutation_id": f"{tid}_M5_{i:02d}", "criterion_id": "",
                     "task_id": tid, "family_id": f"{tid}_grp",
                     "variant_type": "M5", "text": t, "polarity": "positive",
                     "gen_attempts": attempt}
                    for i, t in enumerate(texts, 1)]
        except Exception as e:  # noqa: BLE001
            last_err = str(e)[:150]
            if _is_permanent(e):
                print(f"  DROP-PERM {tid}_M5: {last_err}", flush=True)
                return None
    print(f"  DROP {tid}_M5: {last_err}", flush=True)
    return None


async def run(args):
    global MIN_MAX_TOKENS
    MIN_MAX_TOKENS = args.min_max_tokens
    if args.gateway_order:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from lib import gateway as libgw
        # 只用列出的中转：目标模型不在的中转一律不进切换链（否则一次瞬时错误超限就把
        # 全部剩余调用切到无此模型的中转上，见 lib.gateway.complete 的 allow_switch 注释）
        order = [s.strip() for s in args.gateway_order.split(",") if s.strip()]
        client = libgw.Gateways([s for s in libgw.load_gateway_specs(order) if s[0] in order])
    else:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        client = AsyncOpenAI(timeout=300, max_retries=1)

    tasks = {json.loads(l)["task_id"]: json.loads(l)
             for l in args.tasks.open(encoding="utf-8")}
    rubrics = [json.loads(l) for l in args.rubrics.open(encoding="utf-8")]

    done = set()
    if args.out.exists():
        for l in args.out.open(encoding="utf-8"):
            r = json.loads(l)
            done.add(r["mutation_id"] if r["variant_type"] != "M5"
                     else f"{r['task_id']}_M5")

    sem = asyncio.Semaphore(args.concurrency)
    # build (factory, args) specs first so --limit slices before any
    # coroutine is created (avoids never-awaited warnings)
    only = None
    if args.only_uids:
        only = {l.strip() for l in args.only_uids.open(encoding="utf-8")
                if l.strip()}
    specs = []
    for r in rubrics:
        for op in pick_ops(r):
            uid = f"{r['criterion_id']}_{op}"
            if uid not in done and (only is None or uid in only):
                specs.append((mutate_one, (tasks[r["task_id"]], r, op)))
    by_task = {}
    for r in rubrics:
        by_task.setdefault(r["task_id"], []).append(r)
    for tid, group in by_task.items():
        uid = f"{tid}_M5"
        if uid not in done and (only is None or uid in only):
            specs.append((mutate_m5, (tasks[tid], group)))
    if args.limit:
        specs = specs[:args.limit]
    jobs = [fn(client, args.model, sem, *a) for fn, a in specs]
    print(f"generating {len(jobs)} mutation jobs with {args.model} "
          f"(resume skipped {len(done)})", flush=True)

    n_ok = n_drop = 0
    with args.out.open("a", encoding="utf-8") as f:
        for i, coro in enumerate(asyncio.as_completed(jobs), 1):
            res = await coro
            if res is None:
                n_drop += 1
            else:
                for row in (res if isinstance(res, list) else [res]):
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                n_ok += 1
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"done: {n_ok} ok, {n_drop} dropped -> {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubrics", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-uids", type=Path, default=None,
                    help="file of uids (criterion_id_OP / taskid_M5), one per "
                         "line; regenerate only these units")
    ap.add_argument("--gateway-order", default="",
                    help="e.g. primary,backup: route via config/keys.yaml gateways "
                         "(lib.gateway, one-way failover, permanent errors fail fast); "
                         "empty = legacy .env OPENAI_* client")
    ap.add_argument("--min-max-tokens", type=int, default=0,
                    help="floor for every call's max_tokens (thinking models need "
                         ">= 16384); 0 = legacy 2000/500")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
