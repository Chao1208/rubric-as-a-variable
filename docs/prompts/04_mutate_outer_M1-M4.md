# Mutation generation, outer template for M1–M4 (`MUT_PROMPT`)

Source: `experiments/data_construction/22_mutate.py` (MUT_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成突变变体。给定一条金标准评分判据（criterion），按指定算子改写它。改写必须：只违反该算子对应的一条编写原则，其余原则保持遵守；主题内容不变；不引入新的事实错误。

{op_def}

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{criterion}

只输出 JSON：{"text": "改写后的判据"}；若算子定义允许且确实无法合规改写，输出 {"skip": true, "reason": "≤20字"}
```

## English translation

```text
You are generating mutated variants for a controlled experiment on "the effect of rubric-writing properties on evaluation reliability". Given a gold scoring criterion, rewrite it according to the specified operator. The rewrite must violate only the one writing principle that corresponds to the operator and keep all other principles; keep the topic and content unchanged; and introduce no new factual errors.

{op_def}

Task context (category={category}):
<<<
{query}
>>>

Gold criterion (polarity={polarity}):
{criterion}

Output JSON only: {"text": "the rewritten criterion"}; if the operator definition allows it and a compliant rewrite is truly impossible, output {"skip": true, "reason": "≤20 characters"}
```
