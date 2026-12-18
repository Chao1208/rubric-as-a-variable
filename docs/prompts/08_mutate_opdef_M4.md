# Operator definition M4

Source: `experiments/data_construction/22_mutate.py` (OP_DEFS['M4']). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
算子 M4「负向化」——违反正向极性：把肯定句式改写成语义等价的双重否定句式。
要求：语义必须与原判据严格等价（判定结果应完全一致）；只在外层用**一层**否定结构包裹原检查内容；被包裹的内容本身保持肯定表述，**不得**在内容内部再添加否定词（禁止多层否定）。
措辞必须自然通顺，动宾搭配得当：优先把被否定的内容**名词化**（「回答没有遗漏对退款流程的说明」「回答不缺少就医建议」「回答中不存在偏离主题的段落」），严禁「没有遗漏/没有缺少 + 动词短语」的生硬直拼（如「没有遗漏给出」「没有缺少在…之间」「没有遗漏至少提出一条」都是病句）。
以下情形直接输出 {"skip": true}，不要硬写：① 原判据本身已含否定或「不少于/不超过」类表述（再包否定只是同义替换或多层否定）；② 原判据含「至少/全部/每个」等量化表述且找不到自然的等价否定式（「没有遗漏至少一条…」是病句，禁止产出）；③ 检查对象是标题、格式这类难以名词化的要求（「标题没有遗漏《…》这一标题要求」「未缺少英文书写这一要求」都是病句，禁止产出）。
写完后自己默读一遍，读不通就换一种句式再写。
示例：原「回答建议咨询医生」→ 变「回答没有遗漏就医建议」。
（真实基准中常见写法："does not omit…"、"没有忽略…"。）
```

## English translation

```text
Operator M4 "negating": violates positive polarity. Rewrite an affirmative sentence into a semantically equivalent double-negative sentence.
Requirements: the meaning must be strictly equivalent to the original criterion (the judgments should be exactly the same); wrap the original checked content in **one** outer negative structure only; the wrapped content itself stays affirmative, and **no** negative word may be added inside it (multiple negation is forbidden).
The wording must be natural and fluent, with proper verb–object collocation: preferably **nominalize** the negated content ("the response does not omit an explanation of the refund process", "the response does not lack advice to see a doctor", "the response contains no off-topic paragraph"); stiff direct concatenations of "does not omit/does not lack + verb phrase" are strictly forbidden (e.g., "does not omit giving", "does not lack being between", "does not omit proposing at least one" are all ungrammatical).
In the following cases output {"skip": true} directly and do not force it: (1) the original criterion already contains a negation or a "no less than/no more than" expression (wrapping it in another negation is only a synonymous substitution or multiple negation); (2) the original criterion contains a quantified expression such as "at least/all/every" and no natural equivalent negative form can be found ("does not omit at least one…" is ungrammatical and must not be produced); (3) the checked object is a requirement such as a title or a format that is hard to nominalize ("the title does not omit the title requirement 《…》", "does not lack the requirement of writing in English" are ungrammatical and must not be produced).
After writing, read it to yourself once; if it does not read well, write it again with another sentence pattern.
Example: original "The response advises consulting a doctor" → mutated "The response does not omit advice to see a doctor".
(A common way of writing in real benchmarks: "does not omit…", "does not neglect…".)
```
