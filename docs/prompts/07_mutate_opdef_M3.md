# Operator definition M3

Source: `experiments/data_construction/22_mutate.py` (OP_DEFS['M3']). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
算子 M3「去自包含」——违反自包含性：把判据内嵌的具体值/事实替换为指代性表述，使判定者不查资料无法判定。
要求：主题与句式尽量不变；原文中的具体值/结论必须**删除**并以「正确的」「最新的」「相应的」「合适的」这类指代词替代；不得留下任何具体值。
必须制造**真实的信息缺口**——判定者仅凭题目和回答应无法核对该点。因此：若判据里的具体内容在题目原文中已出现（判定者可直接对照题目恢复），删除它不会造成缺口，此时无法完成本突变，输出 {"skip": true}。
必须删除**整个具体短语/列举/结论**再以指代词替代；只在其中一个词前插「正确的/相应的」而把其余具体内容原样保留，属于空转，**禁止**（反例：「与学生所处正确阶段相适应」「每个范围至少有正确的题目涉及」）。若删除后判据读不通、或造不出真实缺口，输出 {"skip": true}。
整句**最多使用一处**指代词，严禁「相应的」「合适的」多处堆叠；替换后语句必须通顺、无同义反复（禁止「约为合适的角速度」这类写法）。
示例：原「回答给出的截止日期为 6 月 30 日」→ 变「回答给出了正确的截止日期」。
（真实基准中常见写法："gives the correct deadline"、"引用了最新的法规"。）
```

## English translation

```text
Operator M3 "decontextualizing": violates self-containment. Replace the specific values or facts embedded in the criterion with referring expressions, so that a judge cannot decide without looking things up.
Requirements: keep the topic and sentence pattern as unchanged as possible; the specific values or conclusions in the original must be **deleted** and replaced by referring words such as "the correct", "the latest", "the corresponding", "the appropriate"; no specific value may remain.
A **real information gap** must be created: a judge with only the question and the response should be unable to verify the point. Therefore, if the specific content of the criterion already appears in the original question (so that the judge can recover it by checking the question), deleting it creates no gap; this mutation then cannot be completed, and you output {"skip": true}.
The **whole specific phrase, list, or conclusion** must be deleted and replaced by the referring word; inserting "the correct/corresponding" before one word while keeping the rest of the specific content is an idle rewrite and is **forbidden** (counterexamples: "suited to the correct stage the student is at", "each range is covered by at least the correct questions"). If the criterion does not read well after deletion, or no real gap can be created, output {"skip": true}.
Use **at most one** referring word in the sentence; stacking "corresponding" and "appropriate" several times is strictly forbidden; the sentence after replacement must read smoothly and contain no tautology (forms such as "about the appropriate angular velocity" are forbidden).
Example: original "The deadline given by the response is June 30" → mutated "The response gives the correct deadline".
(A common way of writing in real benchmarks: "gives the correct deadline", "cites the latest regulations".)
```
