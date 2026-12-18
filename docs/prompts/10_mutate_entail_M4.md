# Equivalence check for M4, same generator (`ENTAIL_PROMPT`)

Source: `experiments/data_construction/22_mutate.py` (ENTAIL_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
判断以下两条评分判据是否语义等价（对任意同一回答，两条的判定结果必然相同）。
按经典逻辑读句式：双重否定视同肯定（"没有遗漏X"="提到了X"），句式差异不影响等价性；只有当**检查的对象、内容范围或具体数值**发生变化时才判不等价。
A：{a}
B：{b}
只输出 JSON：{"equivalent": true/false, "reason": "≤30字"}
```

## English translation

```text
Judge whether the following two scoring criteria are semantically equivalent (for any given response, the judgments under the two must be the same).
Read sentence patterns by classical logic: a double negative counts as an affirmative ("does not omit X" = "mentions X"), and differences in sentence pattern do not affect equivalence; judge them not equivalent only when **the checked object, the content range, or a specific value** changes.
A: {a}
B: {b}
Output JSON only: {"equivalent": true/false, "reason": "≤30 characters"}
```
