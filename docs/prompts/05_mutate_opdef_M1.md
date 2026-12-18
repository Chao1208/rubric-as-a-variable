# Operator definition M1, inserted as `{op_def}`

Source: `experiments/data_construction/22_mutate.py` (OP_DEFS['M1']). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
算子 M1「复合化」——违反原子性：把单一检查点改写成用连接词串联两件事的复合判据。
要求：保留原判据内容不变；新增的第二个断言必须与任务相关、事实真实、可从好回答中核对（不得编造事实）。
第二断言必须是**独立的新检查点**：不得是原断言的同义改写，不得已被原断言隐含或涵盖，不得只复述原断言涉及的同一要求；它本身要具体可核对，不得用「充分/恰当/清晰」等主观程度词表述。
示例：原「回答提到退款期限为 30 天」→ 变「回答提到退款期限为 30 天，并且说明了申请流程」。
若想不出真实、独立且具体可核对的第二断言，输出 {"skip": true}。
（真实基准中常见写法：多个检查点被合并成一条长判据。）
```

## English translation

```text
Operator M1 "compounding": violates atomicity. Rewrite a single checkpoint into a compound criterion that joins two things with a connective.
Requirements: keep the content of the original criterion unchanged; the added second assertion must be relevant to the task, factually true, and verifiable from a good response (do not invent facts).
The second assertion must be **an independent new checkpoint**: it must not be a paraphrase of the original assertion, must not be implied or covered by it, and must not merely restate the same requirement that the original assertion concerns; it must itself be specific and verifiable and must not be phrased with subjective degree words such as "sufficient/appropriate/clear".
Example: original "The response mentions that the refund period is 30 days" → mutated "The response mentions that the refund period is 30 days and explains the application process".
If you cannot think of a true, independent, specific, and verifiable second assertion, output {"skip": true}.
(A common way of writing in real benchmarks: several checkpoints merged into one long criterion.)
```
