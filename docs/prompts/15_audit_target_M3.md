# Audit target `{target}` for M3

Source: `experiments/data_construction/25_audit_mutations.py` (TARGETS['M3']). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
判据内嵌的具体值/结论应已被指代词（正确的/相应的等）替代，产生**真实的信息缺口**——判定者不查外部资料已无法判定；若具体内容仍完整保留、仅添了指代词，即为空转。特别核查题目可恢复性：若被替换的具体值在任务题目原文中出现、或可由题目信息一步推出（摘要任务的原文细节、题目明说的字数/格式约束都属此类），判定者对照题目即可恢复，不存在真实缺口，target_violated=false（空转）。同一指代词重复堆叠、「X为正确的X」式同义反复、整句空洞到任何回答都无从核对，均判 fail
```

## English translation

```text
The specific values or conclusions embedded in the criterion should have been replaced by referring words (the correct/the corresponding, etc.), creating a **real information gap**: the judge can no longer decide without consulting outside sources; if the specific content is still fully kept and only a referring word is added, it is idle. Check recoverability from the question in particular: if the replaced specific value appears in the original task question, or can be inferred from the question in one step (details of the source text in summarization tasks and word-count or format constraints stated in the question all belong here), the judge can recover it from the question, there is no real gap, and target_violated=false (idle). Repeated stacking of the same referring word, tautologies of the form 「X is the correct X」, and sentences so empty that no response could be checked against them are all judged fail
```
