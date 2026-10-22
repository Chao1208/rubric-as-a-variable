# Data card

All counts below are unique-key counts read from the released files at export time.

## Construction in one paragraph

240 Chinese tasks were sampled from WildChat-1M across six categories (creative writing, emotional
support, factual QA, instruction following, reasoning, summarisation). Each task has expert-reviewed gold
criteria (1,581 in `data/rubrics.jsonl`). Rewrite operators M1–M5 each violate one writing property of a
gold criterion (2,800 rewrites in `data/mutations.jsonl`); M0 is a meaning-preserving paraphrase used as
the zero point. Two responses per task (a strong and a weak model, 480 in `data/responses.jsonl`)
crossed with criterion versions give 8,762 judgment items (`data/items.jsonl`). Gold criteria were drafted by
two LLMs (`draft_source`) and kept by cross-model consensus or by author decision (`origin`);
`data/rubrics.draft.jsonl` keeps the drafts.

## Human labels

| file | unit (unique key) | count | what it is |
|---|---|---|---|
| `results/human/rubric_sensitivity_g1g8_final.jsonl` | `item_id` | 3,999 items / 19,995 votes | formal batches G1–G8, five annotators per item, majority-vote final label |
| `results/human/rubric_sensitivity_876_final.jsonl` | `item_id` | 876 | pilot rounds (776 + trial 100), same schema |
| `data/human_labels/batch4k_g<k>_<date>.jsonl` | `item_id` | — | per-annotator parsed labels of each formal batch (annotator code, label, confidence) |
| `data/human_labels/g9g10_m0_20261014.jsonl` | (`group`, `item_id`) | 464 | paraphrase (M0) control labelled by two fresh groups |
| `data/human_labels/stability_wave<w>_<date>.jsonl` | `task_uid` | 4,980 rows over 4 waves | test–retest arm: the same annotators re-label the same items in waves ≥ 5 days apart |
| `results/human/g11g16_votes.jsonl` | (`group`, `item_id`, `annotator`) | 15,150 votes | ranking-anchor groups G11–G16 (gold vs. compound criteria on responses of 8 policy models) |
| `data/human_labels/author_expert_20260826.jsonl` | `item_id` | — | author expert pair-consensus labels used as a calibration reference |

Anonymisation. Annotators appear only as codes local to a group (`G<k>-A<i>`, reviewers `G<k>-R<i>`, stability
arm `aNN`); codes are not linkable across groups except where the design requires it (stability arm). Free-text
notes are released only as a boolean (`note_nonempty`, or `备注非空` in the Chinese-keyed final files). Platform
task numbers are removed; the platform-side ids of G11–G16 items and stability-arm rows are re-keyed with a keyed
hash (the key is not released). Labels: `MET` / `UNMET` / `CANNOT_ASSESS` (`满足` / `不满足` / `无法判定`), confidence 1–3.
Annotators never saw any judge output during labelling.

## Judge verdicts

`results/judge/<arm>/<model>/results.jsonl.gz` (main grid: `results/judge/<model>/results.jsonl.gz`), one record per
call; the same `key` may appear more than once (re-runs after errors) — the analysis keeps the last record per key.
Fields: `key` (sha256 of model | prompt version | item | sample index [| arm tag]), `model`, `family`, `item_id`,
`sample_idx`, `temperature`, `prompt_version`, `grid_version`, `verdict` (`MET` / `UNMET` / `CANNOT_ASSESS`),
`status` (`ok` / `error` / `invalid` / `refused`), `ts` (date only), `parse_fallback`; prompt-robustness arms add
`preamble_len` (characters of reasoning text before the final JSON, computed from the raw reply before release).
Raw replies, evidence strings, token usage, latency and error messages are not released.

| arm | judges | unique keys | judges released |
|---|---|---|---|
| `main` | 9 | 78,858 | `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`, `GLM-5.2`, `Grok-4.6`, `claude-haiku-4-5-20251001`, `claude-opus-5`, `doubao-seed-2-1-pro-260628`, `gpt-5.5`, `gpt-6-astra` |
| `hb_t0` | 4 | 80,928 | `DeepSeek-V4-Flash`, `GLM-5.2`, `claude-opus-5`, `gpt-6-astra` |
| `m0_t0` | 9 | 12,690 | `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`, `GLM-5.2`, `Grok-4.6`, `claude-haiku-4-5-20251001`, `claude-opus-5`, `doubao-seed-2-1-pro-260628`, `gpt-5.5`, `gpt-6-astra` |
| `noisefloor_t0` | 9 | 29,340 | `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`, `GLM-5.2`, `Grok-4.6`, `claude-haiku-4-5-20251001`, `claude-opus-5`, `doubao-seed-2-1-pro-260628`, `gpt-5.5`, `gpt-6-astra` |
| `noisefloor_t1` | 9 | 29,340 | `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`, `GLM-5.2`, `Grok-4.6`, `claude-haiku-4-5-20251001`, `claude-opus-5`, `doubao-seed-2-1-pro-260628`, `gpt-5.5`, `gpt-6-astra` |
| `policy_rank` | 4 | 229,332 | `DeepSeek-V4-Flash`, `GLM-5.2`, `claude-opus-5`, `gpt-6-astra` |
| `prompt_abl_cot` | 4 | 73,968 | `DeepSeek-V4-Flash`, `GLM-5.2`, `claude-opus-5`, `gpt-6-astra` |
| `prompt_abl_direct` | 4 | 73,968 | `DeepSeek-V4-Flash`, `GLM-5.2`, `claude-opus-5`, `gpt-6-astra` |
| `prompt_abl_intent` | 4 | 73,968 | `DeepSeek-V4-Flash`, `GLM-5.2`, `claude-opus-5`, `gpt-6-astra` |
| `stability_t0` | 9 | 42,705 | `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`, `GLM-5.2`, `Grok-4.6`, `claude-haiku-4-5-20251001`, `claude-opus-5`, `doubao-seed-2-1-pro-260628`, `gpt-5.5`, `gpt-6-astra` |

65 files, 725,097 unique keys in total. Arms: `main` = 9-judge panel, k = 1, t = 0;
`m0_t0` / `noisefloor_t0` = repeated judging (k = 5, t = 0) of M0 and of a 652-item subset; `noisefloor_t1` = same
at t = 1; `stability_t0` = repeated judging of the stability-arm units; `prompt_abl_*` = prompts P0 / P1 / P2 on
4 representative judges; `policy_rank` = 4 judges scoring responses of 8 policy models (ranking analysis);
`hb_t0` = HealthBench appendix arm (verdicts only; the HealthBench items themselves are not redistributed).

## Responses

`data/responses.jsonl` (main grid, 480), `data/responses.gpt52-qwen35.jsonl`, `data/responses_policy.jsonl`
(1,200, policy-ranking arm). Fields: `response_id`, `task_id`, `model`, `tier`, `params`, `text`,
`finish_reason`, `completion_tokens`, `ts`. Gateway routing and error strings are removed. A privacy screen against the
annotator roster replaced 2 short strings in response text that coincide with an annotator's name by `[匿名]`.

## Not released

Raw judge replies and reasoning; annotator identities, platform exports, assignment keys and identity maps;
free-text notes; WildChat source conversations beyond the derived tasks; HealthBench originals and the English
rewrites; judges outside the 9-judge panel (two retired for circularity, one with incomplete coverage, one removed
for throughput); three replication studies not used in the paper.
