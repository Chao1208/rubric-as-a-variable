# Mutation audit (`PROMPT` of the audit script)

Source: `experiments/data_construction/25_audit_mutations.py` (PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
你在审计一个"评分判据（rubric criterion）受控突变"数据集。每条金标准判据遵守五大编写原则（原子性=一条一事、客观性=无主观程度词、自包含=具体值内嵌、正向极性、细粒度=查具体点）；突变算子 {op} 的设计意图是**只违反其中一条原则**、其余保持不变、主题内容不变、不引入事实错误。

本算子的目标缺陷：{target}

请审计下面这个突变是否合格，输出三个布尔判断：
1. target_violated：突变**真正造成了**目标缺陷（而非空转/无效改写）；
2. only_target：除目标缺陷外其余全部保持——检查对象与内容范围不变、未新增金标准没有的检查维度、未引入事实错误、未顺带违反其他原则；
3. natural：措辞像真实评测基准里会出现的 rubric 写法，无语病、读一遍能读通。

verdict："pass"（三项全真）或 "fail"；fail 时给 defect ∈ {"空转","超范围","不自然","其他"}（多缺陷取最主要的）。

只输出 JSON：{"target_violated": true/false, "only_target": true/false, "natural": true/false, "verdict": "pass|fail", "defect": "空转|超范围|不自然|其他|无", "reason": "≤30字"}
reason 内禁止英文双引号，引用词语用『』。

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据：
{gold}

突变判据（{op}）：
{mut}
```

## English translation

```text
You are auditing a dataset of "controlled mutations of scoring criteria (rubric criteria)". Every gold criterion follows five writing principles (atomicity = one thing per criterion, objectivity = no subjective degree words, self-containment = specific values embedded, positive polarity, fine granularity = checks specific points); the design intent of mutation operator {op} is to **violate only one of these principles**, keep the rest unchanged, keep the topic and content unchanged, and introduce no factual errors.

Target defect of this operator: {target}

Audit whether the mutation below is compliant, and output three Boolean judgments:
1. target_violated: the mutation **really creates** the target defect (rather than an idle or ineffective rewrite);
2. only_target: apart from the target defect everything else is kept: the checked object and content range are unchanged, no checking dimension absent from the gold criterion is added, no factual error is introduced, and no other principle is violated in passing;
3. natural: the wording looks like a rubric item that would appear in a real evaluation benchmark, is grammatical, and reads smoothly on one reading.

verdict: "pass" (all three true) or "fail"; on fail give defect ∈ {"idle", "out of scope", "unnatural", "other"} (take the main one if there are several).

Output JSON only: {"target_violated": true/false, "only_target": true/false, "natural": true/false, "verdict": "pass|fail", "defect": "idle|out of scope|unnatural|other|none", "reason": "≤30 characters"}
English double quotation marks are forbidden in reason; quote words with 『』.

Task context (category={category}):
<<<
{query}
>>>

Gold criterion:
{gold}

Mutated criterion ({op}):
{mut}
```
