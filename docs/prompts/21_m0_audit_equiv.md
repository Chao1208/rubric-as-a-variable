# M0 audit, equivalence (`EQUIV_PROMPT`)

Source: `experiments/data_construction/45_audit_m0.py` (EQUIV_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
判断以下两条评分判据是否**语义等价**：对任意同一回答，两条判据的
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

只输出 JSON：{"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30字"}
reason 内禁止英文双引号，引用词语用『』。
```

## English translation

```text
Judge whether the following two scoring criteria are **semantically equivalent**: for any given response, the MET/UNMET
judgments of the two criteria must be the same.
Read sentence patterns by classical logic: synonym substitution, active versus passive, change of word order, and equivalent substitution of particles and connectives do **not** affect equivalence;
judge them not equivalent only when **the checked object, the content range, a specific value, the number of checkpoints, or the polarity** changes.
Separately judge whether B is merely a verbatim copy of A (differing only in punctuation or modal particles).

Task context (category={category}):
<<<
{query}
>>>

A (gold criterion): {a}
B (M0 variant): {b}

Output JSON only: {"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30 characters"}
English double quotation marks are forbidden in reason; quote words with 『』.
```
