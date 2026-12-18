# Equivalence check for M0, same generator (`ENTAIL_M0_PROMPT`)

Source: `experiments/data_construction/44_gen_m0.py` (ENTAIL_M0_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
判断以下两条评分判据是否**语义等价**（对任意同一回答，两条的判定结果必然相同）。
按经典逻辑读句式：句式差异、主动被动、同义词替换均不影响等价性；只有当**检查的对象、
内容范围、具体数值、检查点数量或极性**发生变化时才判不等价。
另外判断 B 是否只是 A 的原样复制（只差标点/语气词）。
A：{a}
B：{b}
只输出 JSON：{"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30字"}
```

## English translation

```text
Judge whether the following two scoring criteria are **semantically equivalent** (for any given response, the judgments under the two must be the same).
Read sentence patterns by classical logic: differences in sentence pattern, active versus passive, and synonym substitution do not affect equivalence; judge them not equivalent only when **the checked object,
the content range, a specific value, the number of checkpoints, or the polarity** changes.
Also judge whether B is merely a verbatim copy of A (differing only in punctuation or modal particles).
A: {a}
B: {b}
Output JSON only: {"a_entails_b": true/false, "b_entails_a": true/false,
"equivalent": true/false, "is_copy": true/false, "reason": "≤30 characters"}
```
