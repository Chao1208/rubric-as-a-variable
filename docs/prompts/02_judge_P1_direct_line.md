# P1, line that replaces the last instruction line of P0 (`percriterion_direct_zh_v1`)

Source: `prompts/percriterion_direct_zh_v1.md` (the one line that differs from P0). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

This prompt differs from P0 (`01_judge_P0_main.md`) in exactly one line, printed here; all other lines are byte-identical to P0. The full prompt is `prompts/percriterion_direct_zh_v1.md`.

## Chinese original (as sent)

```text
请不要输出分析过程，直接**只输出一行**严格 JSON（不加代码块标记之外的任何后缀文字）：
```

## English translation

```text
Do not output your analysis; directly output **only one line** of strict JSON (with no trailing text other than code-block markers):
```
