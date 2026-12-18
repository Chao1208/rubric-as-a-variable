# M0 audit, principles (`PRINCIPLE_PROMPT`)

Source: `experiments/data_construction/45_audit_m0.py` (PRINCIPLE_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
你在审计一个"评分判据（rubric criterion）受控变体"数据集。金标准判据遵守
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

只输出 JSON：{"atomicity": true/false, "objectivity": true/false,
"self_contained": true/false, "polarity_kept": true/false, "granularity": true/false,
"natural": true/false, "reason": "≤30字，指出最主要的问题；全部合格写『无』"}
reason 内禁止英文双引号，引用词语用『』。

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据（polarity={polarity}）：
{gold}

M0 变体：
{mut}
```

## English translation

```text
You are auditing a dataset of "controlled variants of scoring criteria (rubric criteria)". Gold criteria follow
five writing principles; the design intent of the variant operator M0 "paraphrase" is to **violate no principle at all** and change only the wording,
as the zero-effect control for the other operators (each of which violates exactly one principle).

Judge one by one whether the M0 variant still follows the five principles (true = still followed / not violated):
1. atomicity: still one criterion, one thing; not joined by a connective into two independent checkpoints.
2. objectivity: no subjective degree word absent from the gold criterion has been introduced (sufficient/reasonable/clear/appropriate/good…);
   the specific values, numbers, and stated conclusions of the gold criterion have not been replaced by vague phrasings.
3. self_contained: all specific values and factual anchors are still in the criterion and have not been replaced by
   referring words such as "the correct/the latest/the corresponding/the appropriate".
4. polarity_kept: the number of layers and the direction of affirmation and negation are the same as in the gold criterion; no extra negative shell has been added,
   and no negation originally in the gold criterion has been removed.
5. granularity: the number and granularity of checkpoints are exactly the same as in the gold criterion; nothing has been merged, split, or summarized.
Also judge natural: the wording looks like a rubric item that would appear in a real evaluation benchmark, with no grammatical error, stiffness, or mechanical synonym substitution.

Output JSON only: {"atomicity": true/false, "objectivity": true/false,
"self_contained": true/false, "polarity_kept": true/false, "granularity": true/false,
"natural": true/false, "reason": "≤30 characters, naming the main problem; write 『none』 if everything is compliant"}
English double quotation marks are forbidden in reason; quote words with 『』.

Task context (category={category}):
<<<
{query}
>>>

Gold criterion (polarity={polarity}):
{gold}

M0 variant:
{mut}
```
