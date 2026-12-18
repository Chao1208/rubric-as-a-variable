# Prompts for Appendix B.4

The Chinese templates were used for judging, generation and auditing. The English translations are for readers. P1 and P2 show only the line that changes from P0. The final column locates each template or component in its source file.

| file | template | source | constant / part |
|---|---|---|---|
| [`01_judge_P0_main.md`](01_judge_P0_main.md) | P0, main judging prompt (`percriterion_cot_zh_v1`) | `prompts/percriterion_cot_zh_v1.md` | body after the version header |
| [`02_judge_P1_direct_line.md`](02_judge_P1_direct_line.md) | P1, line that replaces the last instruction line of P0 (`percriterion_direct_zh_v1`) | `prompts/percriterion_direct_zh_v1.md` | the one line that differs from P0 |
| [`03_judge_P2_intent_line.md`](03_judge_P2_intent_line.md) | P2, line that replaces rule 2 of P0 (`percriterion_intent_zh_v1`) | `prompts/percriterion_intent_zh_v1.md` | the one line that differs from P0 |
| [`04_mutate_outer_M1-M4.md`](04_mutate_outer_M1-M4.md) | Mutation generation, outer template for M1–M4 (`MUT_PROMPT`) | `experiments/data_construction/22_mutate.py` | MUT_PROMPT |
| [`05_mutate_opdef_M1.md`](05_mutate_opdef_M1.md) | Operator definition M1, inserted as `{op_def}` | `experiments/data_construction/22_mutate.py` | OP_DEFS['M1'] |
| [`06_mutate_opdef_M2.md`](06_mutate_opdef_M2.md) | Operator definition M2 | `experiments/data_construction/22_mutate.py` | OP_DEFS['M2'] |
| [`07_mutate_opdef_M3.md`](07_mutate_opdef_M3.md) | Operator definition M3 | `experiments/data_construction/22_mutate.py` | OP_DEFS['M3'] |
| [`08_mutate_opdef_M4.md`](08_mutate_opdef_M4.md) | Operator definition M4 | `experiments/data_construction/22_mutate.py` | OP_DEFS['M4'] |
| [`09_mutate_M5.md`](09_mutate_M5.md) | Mutation generation for M5 (`M5_PROMPT`) | `experiments/data_construction/22_mutate.py` | M5_PROMPT |
| [`10_mutate_entail_M4.md`](10_mutate_entail_M4.md) | Equivalence check for M4, same generator (`ENTAIL_PROMPT`) | `experiments/data_construction/22_mutate.py` | ENTAIL_PROMPT |
| [`11_mutate_retry_suffix.md`](11_mutate_retry_suffix.md) | Suffix appended after a failed machine check (M1–M4) | `experiments/data_construction/22_mutate.py` | suffix appended in the retry loop |
| [`12_audit_mutation.md`](12_audit_mutation.md) | Mutation audit (`PROMPT` of the audit script) | `experiments/data_construction/25_audit_mutations.py` | PROMPT |
| [`13_audit_target_M1.md`](13_audit_target_M1.md) | Audit target `{target}` for M1 | `experiments/data_construction/25_audit_mutations.py` | TARGETS['M1'] |
| [`14_audit_target_M2.md`](14_audit_target_M2.md) | Audit target `{target}` for M2 | `experiments/data_construction/25_audit_mutations.py` | TARGETS['M2'] |
| [`15_audit_target_M3.md`](15_audit_target_M3.md) | Audit target `{target}` for M3 | `experiments/data_construction/25_audit_mutations.py` | TARGETS['M3'] |
| [`16_audit_target_M4.md`](16_audit_target_M4.md) | Audit target `{target}` for M4 | `experiments/data_construction/25_audit_mutations.py` | TARGETS['M4'] |
| [`17_audit_target_M5.md`](17_audit_target_M5.md) | Audit target `{target}` for M5 | `experiments/data_construction/25_audit_mutations.py` | TARGETS['M5'] |
| [`18_m0_outer.md`](18_m0_outer.md) | Paraphrase generation, outer template (`MUT_PROMPT` of the M0 script) | `experiments/data_construction/44_gen_m0.py` | MUT_PROMPT |
| [`19_m0_opdef.md`](19_m0_opdef.md) | Operator definition M0, inserted as `{op_def}` | `experiments/data_construction/44_gen_m0.py` | OP_DEF_M0 |
| [`20_m0_entail.md`](20_m0_entail.md) | Equivalence check for M0, same generator (`ENTAIL_M0_PROMPT`) | `experiments/data_construction/44_gen_m0.py` | ENTAIL_M0_PROMPT |
| [`21_m0_audit_equiv.md`](21_m0_audit_equiv.md) | M0 audit, equivalence (`EQUIV_PROMPT`) | `experiments/data_construction/45_audit_m0.py` | EQUIV_PROMPT |
| [`22_m0_audit_principle.md`](22_m0_audit_principle.md) | M0 audit, principles (`PRINCIPLE_PROMPT`) | `experiments/data_construction/45_audit_m0.py` | PRINCIPLE_PROMPT |

## Run settings

The judging templates omit the file header. Braces indicate fields filled for each item. Doubled Python braces appear as single braces in the message. Each main prompt used one user message and no system message. Generation and audit prompts used the first 3,000 characters of the request. The judge received the full request.

The main judging runs used temperature 0 with an 8,000-token output cap. Generation used 0.7 and audits used 0.2. The caps were 2,000 tokens for M1–M5 and 16,384 for M0. See Appendix B.2 for machine checks, B.4 for judging and D.9 for the alternative generator. The English HealthBench prompt is in [the English template](../../prompts/percriterion_cot_en_v1.md).
