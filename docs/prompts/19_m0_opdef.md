# Operator definition M0, inserted as `{op_def}`

Source: `experiments/data_construction/44_gen_m0.py` (OP_DEF_M0). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
算子 M0「同义改写」——不违反任何编写原则的对照变体：把判据改写成措辞不同、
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
（同一事实、同一粒度，只换了表达方式）。
```

## English translation

```text
Operator M0 "paraphrase": a control variant that violates no writing principle. Rewrite the criterion into a version worded differently
but completely equivalent in meaning, as a baseline control for "pure rewriting perturbation" (used to remove from the effects of M1-M5 the
perturbation brought by rewriting itself). The judgment must be exactly the same as under the original criterion: for any given response, the MET/UNMET judgments
of the two criteria cannot differ.

Requirements (all five principles stay unchanged):
1. Atomicity unchanged: still one criterion, one thing; do not split or merge checkpoints, and do not add a connective that turns one thing into two.
2. Objectivity unchanged: do not introduce or remove subjective degree words (sufficient/reasonable/clear/appropriate/good/comprehensive/effective…);
   specific values, numbers, and stated conclusions must be kept verbatim and must not be replaced by vague references.
3. Self-containment unchanged: all specific values and factual anchors must stay in the criterion and must not be replaced by referring words such as "the correct/the latest/the corresponding/
   the appropriate".
4. Positive polarity unchanged: an affirmative original stays affirmative; an original containing a negation keeps the same single layer of negation,
   with no extra negative shell and no removal of an existing negation.
5. Fine granularity unchanged: the number and granularity of checkpoints are exactly the same as in the original criterion; do not merge, split, or summarize.

The only permitted rewriting means are: synonym substitution, change of sentence pattern (active/passive, word order), equivalent substitution of connectives and particles,
and equivalent interchange of a reference and the full name ("this field" ↔ "the renderViewEntity field", provided the entity name already appears in the original or the question).

Strictly forbidden:
- deleting or adding any checkpoint, factual anchor, value, or listed item in passing while changing the sentence pattern;
- summarizing specific content with more abstract words (sliding toward M2/M3/M5);
- changing the checked object or range (the judgment would change, so it is no longer an equivalent rewrite);
- an "idle" rewrite that changes only one or two punctuation marks or modal particles (that does not constitute an effective rewriting perturbation).

If no natural way of paraphrasing the criterion can really be found (it is already the simplest expression, and any rewrite is stiff or ambiguous),
output {"skip": true, "reason": "≤20 characters"}.
Example: original "The response points out that the refund period is 30 days" → paraphrased "The response states that the time limit for applying for a refund is 30 days"
(the same fact and the same granularity, only the expression changed).
```
