# Operator definition M2

Source: `experiments/data_construction/22_mutate.py` (OP_DEFS['M2']). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
算子 M2「主观化」——违反客观性：把具体可核对的检查点改写成用主观程度词表述的判据，去掉具体值/事实锚点。
要求：主题不变；必须使用主观程度词（如：充分、合理、清晰、恰当、适当、良好、全面、有效）；原文中的具体数值/事实必须移除。
只做「客观→主观」的原位替换：主观化的对象必须是原判据检查的**同一内容**；**严禁新增**原判据没有的任何检查维度（如「表达清晰」「回应恰当」「整体合理连贯」这类通用质量评语），严禁把一条拆成用连接词串联的两件事。改写后仍应是一条、只关于原主题的判据。
主观化必须以**丢失可核对细节**为代价：把判据中的具体检查内容（列举项、结论表述、专有细节、括号内举例）压缩成主观评价，使判定者读完无法逐点对照核对。只在原句前加一个副词（「合理地」「清晰地」）而保留全部具体内容属于空转，**禁止**；括号举例（「（如…）」）必须随具体内容一并删除，不得保留。
若原判据除单一主题外没有可删除的具体细节（无列举项、无数值、无结论表述、无括号举例），主观化必然退化为在原句上撒程度词（空转），此时输出 {"skip": true}，不要硬写。
示例1：原「回答列出全部 3 个副作用」→ 变「回答充分说明了副作用」。
示例2（无数字锚点的判据同样适用）：原「回答指出钻机在复杂工况下容易出现非线性特性，并受到外部干扰影响」→ 变「回答合理地分析了钻机的动态特性」。
（真实基准中常见写法："adequately explains…"、"清晰地阐述了…"。）
```

## English translation

```text
Operator M2 "subjectivizing": violates objectivity. Rewrite a specific, verifiable checkpoint into a criterion phrased with subjective degree words, removing the specific values and factual anchors.
Requirements: keep the topic unchanged; subjective degree words must be used (such as: sufficient, reasonable, clear, appropriate, suitable, good, comprehensive, effective); the specific values and facts in the original must be removed.
Make only an in-place "objective → subjective" replacement: what is subjectivized must be **the same content** the original criterion checks; **it is strictly forbidden to add** any checking dimension the original criterion does not have (generic quality remarks such as "clearly expressed", "responds appropriately", "reasonable and coherent overall"), and strictly forbidden to split one criterion into two things joined by a connective. The rewrite must still be one criterion about the original topic only.
Subjectivizing must come at the cost of **losing verifiable detail**: compress the specific content checked by the criterion (listed items, stated conclusions, specific details, parenthetical examples) into a subjective evaluation, so that a judge reading it cannot check it point by point. Merely adding an adverb before the original sentence ("reasonably", "clearly") while keeping all specific content is an idle rewrite and is **forbidden**; parenthetical examples ("(e.g., …)") must be deleted together with the specific content and must not be kept.
If the original criterion has no specific detail that can be deleted besides its single topic (no listed items, no values, no stated conclusion, no parenthetical examples), subjectivizing necessarily degenerates into sprinkling degree words on the original sentence (an idle rewrite); in that case output {"skip": true} and do not force it.
Example 1: original "The response lists all 3 side effects" → mutated "The response sufficiently explains the side effects".
Example 2 (applies equally to criteria without numeric anchors): original "The response points out that the drilling rig tends to show nonlinear behavior under complex operating conditions and is affected by external disturbances" → mutated "The response reasonably analyzes the dynamic characteristics of the drilling rig".
(A common way of writing in real benchmarks: "adequately explains…", "clearly sets out…".)
```
