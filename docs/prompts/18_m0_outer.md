# Paraphrase generation, outer template (`MUT_PROMPT` of the M0 script)

Source: `experiments/data_construction/44_gen_m0.py` (MUT_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成对照变体。给定一条金标准评分判据（criterion），按指定算子改写它。

{op_def}

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{criterion}

只输出 JSON：{"text": "改写后的判据"}；若确实无法做出合规的等价改写，输出 {"skip": true, "reason": "≤20字"}
```

## English translation

```text
You are generating control variants for a controlled experiment on "the effect of rubric-writing properties on evaluation reliability". Given a gold scoring criterion, rewrite it according to the specified operator.

{op_def}

Task context (category={category}):
<<<
{query}
>>>

Gold criterion (polarity={polarity}):
{criterion}

Output JSON only: {"text": "the rewritten criterion"}; if a compliant equivalent rewrite is truly impossible, output {"skip": true, "reason": "≤20 characters"}
```
