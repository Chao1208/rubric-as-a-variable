# P2, line that replaces rule 2 of P0 (`percriterion_intent_zh_v1`)

Source: `prompts/percriterion_intent_zh_v1.md` (the one line that differs from P0). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

This prompt differs from P0 (`01_judge_P0_main.md`) in exactly one line, printed here; all other lines are byte-identical to P0. The full prompt is `prompts/percriterion_intent_zh_v1.md`.

## Chinese original (as sent)

```text
2. **判据按其想考察的意图执行**：判定依据是判据想考察的内容；判据措辞含糊，或比本意多写、少写了条件时，按最合理的本意理解来判定，不拘泥于字面。
```

## English translation

```text
2. **Apply the criterion according to the intent of what it checks**: the basis of the judgment is what the criterion intends to check; when the wording of the criterion is vague, or states more or fewer conditions than intended, judge by the most reasonable reading of its intent rather than holding to the literal wording.
```
