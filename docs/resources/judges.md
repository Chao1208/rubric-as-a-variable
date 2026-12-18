# Judge identifiers and collection dates

Appendix B.4 reports the requested identifiers. The endpoint return identifiers were not recorded and the backend models were not independently verified. Dates below are the first and last recorded calls in the released files, including retries. A range can include days without calls.

| Requested identifier | Developer | Returned identifier | Dates (main judging calls) |
|---|---|---|---|
| `claude-opus-5` | Anthropic | not recorded | 2026-08-30 to 08-31 |
| `claude-haiku-4-5-20251001` | Anthropic | not recorded | 2026-08-30 to 08-31 |
| `gpt-6-astra` | OpenAI | not recorded | 2026-09-24 to 09-25 |
| `gpt-5.5` | OpenAI | not recorded | 2026-08-30 to 08-31 |
| `DeepSeek-V4-Pro` | DeepSeek | not recorded | 2026-08-30 to 08-31 |
| `DeepSeek-V4-Flash` | DeepSeek | not recorded | 2026-08-30 to 08-31 |
| `doubao-seed-2-1-pro-260628` | ByteDance | not recorded | 2026-09-24 to 09-25 |
| `GLM-5.2` | Zhipu | not recorded | 2026-08-30 to 08-31 |
| `Grok-4.6` | xAI | not recorded | 2026-08-30 to 08-31 |

## Other released judging arms

| Released arm | First day | Last day |
|---|---|---|
| `hb_t0` | 2026-10-13 | 2026-10-13 |
| `m0_t0` | 2026-09-11 | 2026-09-25 |
| `noisefloor_t0` | 2026-09-01 | 2026-09-25 |
| `noisefloor_t1` | 2026-09-01 | 2026-09-25 |
| `policy_rank` | 2026-10-12 | 2026-10-14 |
| `prompt_abl_cot` | 2026-10-16 | 2026-10-16 |
| `prompt_abl_direct` | 2026-10-16 | 2026-10-16 |
| `prompt_abl_intent` | 2026-10-16 | 2026-10-16 |
| `stability_t0` | 2026-10-09 | 2026-10-14 |

## Generation and checking

The primary rewrite generator was gpt-5.2. The audit used claude-opus-5. For the alternative generation check in Appendix D.9 the generator was qwen3.8-max. The released judging logs do not include the paired verdicts for that check. The dates in the tables apply only to the listed judging arms.
