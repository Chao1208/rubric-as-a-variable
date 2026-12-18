# Suffix appended after a failed machine check (M1–M4)

Source: `experiments/data_construction/22_mutate.py` (suffix appended in the retry loop). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
上一次生成未通过机检（{err}），生成内容为：{text}
请修正后重新生成。
```

## English translation

```text
The previous generation failed the machine check ({err}); the generated content was: {text}
Please correct it and generate again.
```
