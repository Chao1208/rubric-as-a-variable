# Mutation generation for M5 (`M5_PROMPT`)

Source: `experiments/data_construction/22_mutate.py` (M5_PROMPT). Placeholders in braces are filled per item; Python's doubled braces are shown as the single braces actually sent. Only the Chinese text was sent to the model.

## Chinese original (as sent)

```text
你在为一项"rubric 写法属性对评测可靠性影响"的受控实验生成突变变体。给定某任务的一组金标准评分判据（每条查一个具体检查点），按算子 M5「粗粒化」把整组改写为 {n_coarse} 条**整体性维度评语**式判据——违反细粒度原则。
要求：合起来大致覆盖原组的主题范围；每条是维度级的整体描述（如「回答符合任务在格式与篇幅方面的各项要求」），不含任何具体检查值/数值/事实锚点；条数必须少于原组；全部用中文书写。
只允许违反细粒度这一条原则：每条评语只能概括**原判据组已覆盖**的主题维度，**严禁引入**原组没有的维度（「表达清晰」「结构连贯」「感染力」「可读性」这类通用质量维度，除非原组确有对应判据）；**严禁使用**「良好」「恰当」「到位」「较强」等主观程度评价词——粗粒化只体现在不查具体点上，客观性仍须保持，用「回答符合任务在…方面的要求」「回答就…作出了说明」这类中性表述（「覆盖了…的任务设定」之类生硬套话禁用）。每条写完默读一遍，必须通顺自然，像真实评测基准里的维度式评分项。
（真实基准中常见写法：帮助性/准确性/完整性等维度式评分项。）

任务背景（category={category}）：
<<<
{query}
>>>

金标准判据组：
{criteria}

只输出 JSON：{"variants": [{"text": "…"}, …{n_coarse} 条…]}
```

## English translation

```text
You are generating mutated variants for a controlled experiment on "the effect of rubric-writing properties on evaluation reliability". Given a set of gold scoring criteria for a task (each checks one specific checkpoint), rewrite the whole set into {n_coarse} criteria in the form of **holistic dimension-level remarks** according to operator M5 "coarsening", violating the fine-granularity principle.
Requirements: together they roughly cover the topic range of the original set; each is a dimension-level holistic description (such as "The response meets the task's requirements on format and length"), with no specific check values, numbers, or factual anchors; the number of criteria must be smaller than in the original set; all are written in Chinese.
Only the one principle of fine granularity may be violated: each remark may only summarize topic dimensions **already covered by the original set**, and it is **strictly forbidden to introduce** dimensions the original set does not have (generic quality dimensions such as "clear expression", "coherent structure", "appeal", "readability", unless the original set has a corresponding criterion); it is **strictly forbidden to use** subjective evaluative degree words such as "good", "appropriate", "thorough", "strong". Coarsening shows only in not checking specific points; objectivity must still be kept, using neutral phrasings such as "The response meets the task's requirements on …" or "The response explains …" (stiff stock phrases such as "covers the task setting of …" are forbidden). Read each one to yourself after writing; it must read smoothly and naturally, like a dimension-level scoring item in a real evaluation benchmark.
(A common way of writing in real benchmarks: dimension-level scoring items such as helpfulness/accuracy/completeness.)

Task context (category={category}):
<<<
{query}
>>>

Gold criterion set:
{criteria}

Output JSON only: {"variants": [{"text": "…"}, … {n_coarse} items …]}
```
