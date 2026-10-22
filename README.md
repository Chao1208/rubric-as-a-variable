# Rubric-as-a-Variable

Code and data for *Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and
LLM-Judge Reliability* (Li & Yu, 2026; arXiv: **TBD**).

Rubric wording is an uncontrolled variable in LLM-judge evaluation. Five mutation operators each violate one
writing property of a gold criterion (M1 compound, M2 subjective, M3 de-contextualised, M4 negated, M5 coarsened;
M0 is a meaning-preserving paraphrase used as the zero point). On 240 Chinese tasks, 8,762 judgment
items (response × criterion version) were judged by a 9-judge panel, and 4,875 of them additionally by
five trained annotators each (3,999 in the formal batches G1–G8, 876 in the pilot rounds). This repository holds everything needed to recompute the paper's numbers and figures
from per-vote human labels and per-call judge verdicts, without any model call.

For a non-technical walkthrough (in Chinese), see [给普通人的图解讲稿](docs/explainer_zh.html).

## What is here

```
data/                      tasks, gold criteria, rewrites, judged responses, item tables, human labels
  human_labels/            per-annotator labels (formal batches G1–G8, M0 control G9/G10, stability arm waves 1–4)
results/human/             majority-vote finals per item; per-vote labels of the ranking-anchor groups G11–G16
results/judge/             judge verdicts, one results.jsonl.gz per (arm, judge) — verdict fields only
results/analysis/          the analysis outputs (json) that every figure and table of the paper reads
paper_tables/              appendix E tables (md + csv), regenerated from results/analysis/
figures/                   paper figures (svg + pdf), regenerated from results/analysis/
lib/                       shared functions; every formula of the paper lives in lib/formulas.py (with tests)
experiments/analysis/      analysis scripts (compute stage → results/analysis/*.json)
experiments/figures/       fig_paper.py (all figures), export_paper_tables.py (appendix E)
experiments/judge_runner/  resumable judge runner (OpenAI-compatible endpoint) and grid configs
experiments/data_construction/  task sampling, response generation, rubric drafting, rewrite pipeline
experiments/release/151_reproduce.py   one entry point for the three reproduction levels
prompts/                   judge prompt templates (P0 original, P1 no reasoning, P2 intent; English P0)
tests/                     unit tests (offline)
DATA_CARD.md               fields, unique-key counts, provenance and what is *not* released
docs/                      explainer_zh.html — a picture-first walkthrough for non-specialists (Chinese), when present
```

## Setup

Python 3.12 (3.10+ should work).

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python experiments/release/151_reproduce.py prepare     # decompress judge verdicts in place
.venv/bin/python -m pytest -q tests
```

## Reproduction levels

| level | input → output | model calls | time |
|---|---|---|---|
| **L1** | `results/analysis/*.json` → all figures + `paper_tables/` | 0 | ~1 min |
| **L2** | human votes + judge verdicts → the analysis json files in `results/analysis/` | 0 | 1.5–3 h on 10 cores |
| **L3** | re-query the judges on your own endpoint | yes | — |

```bash
# L1: regenerate figures and tables into checks/l1/ and diff them against the released copies
.venv/bin/python experiments/release/151_reproduce.py l1 --check

# L2: recompute the analysis outputs (resumable; runs inside tmux), then diff against the released json
.venv/bin/python experiments/release/151_reproduce.py l2 launch --jobs 3
.venv/bin/python experiments/release/151_reproduce.py l2 status
.venv/bin/python experiments/release/151_reproduce.py l2 check

# L3: judge a released item file again (any OpenAI-compatible endpoint)
export OPENAI_BASE_URL=https://your-endpoint/v1 OPENAI_API_KEY=...
.venv/bin/python experiments/judge_runner/runner.py --items data/noisefloor_items.jsonl \
    --models DeepSeek-V4-Flash --k 5 --out-subdir rerun_noisefloor_t0
```

L1 and L2 compare byte for byte (figures: except the embedded creation date; json: except
`generated_at` / `runtime_*` / timestamps). L2 does not cover `116_hb_audit.json` (the HealthBench
appendix needs the HealthBench originals and the English rewrites, which are not redistributed; see below).
Two documented exceptions in `46_mixed_effects_g1g8.json`: the ablation `A4_strategy_temp_k` pooled three judges
that are outside the 9-judge panel and whose verdicts are not released, so it is not compared; and the Bayesian
GLMM blocks (`glmm`, `null_model`, `*_glmm`) come from a variational fit (`statsmodels` `fit_vb`) that is not
bitwise reproducible even on one machine, so they are compared at relative tolerance 1e-4; the paper uses none
of them (it reports the cluster-bootstrap AME, which is compared bit for bit, as are GLM and GEE). In
`141_shape_free_null_bounds.json` the ratio branch-and-bound for the 5→9 further drop stops at a wall-clock limit
without converging, so its strict outer bounds (`drop|sup/hi`, `drop|inf/lo`) depend on machine load and are not
compared; the feasible examples the paper reports (`primal`) and every other field are compared bit for bit. `l2 check`
prints every exception.

L3 re-runs are not expected to match call for call: model aliases behind an endpoint drift over time, and
model identities were not independently verified. `grid_config.yaml` names the environment variables an arm
reads (`base_url_env` / `api_key_env`); when they are unset the runner falls back to `OPENAI_BASE_URL` /
`OPENAI_API_KEY`. The item files `data/m0_items.jsonl`, `data/noisefloor_items.jsonl` and
`data/stability_judge_items_with_m0.jsonl` are ready to judge; the main-grid items are the join of
`data/items.jsonl` with tasks, responses, gold criteria and rewrites.

## What is not here

- **Raw judge replies and reasoning text**: only verdict fields are released (`DATA_CARD.md`).
- **Annotator identities**: annotators appear only as group-local codes (`G<k>-A<i>`, `aNN`); free-text notes
  are reduced to a boolean "note was non-empty"; platform task numbers and platform-side item ids are removed or
  re-keyed. Scripts that ingest raw annotation-platform exports are not included (their parsed, anonymised output is).
- **Third-party originals**: WildChat-1M source conversations, HealthBench (download it with
  `experiments/data_construction/109_prep_healthbench.py`), and the English rewrites of HealthBench criteria.
- Judges outside the analysis panel, and three replication studies that the paper does not use.

## Licensing and terms of use

Code: **MIT** (`LICENSE-CODE`). Data: **CC BY 4.0** (`LICENSE`), subject to the third-party terms below.

- Tasks are derived from **WildChat-1M** (AI2), distributed under **ODC-BY**; cite WildChat when you use `data/tasks.jsonl`.
- Judged responses and judge verdicts are outputs of third-party models obtained through API endpoints. They are
  released **for research purposes only**; their reuse may be subject to each model provider's terms. Model names are
  the requested model strings; backend identity and version were **not independently verified**.

## Citing

```bibtex
@misc{rubric-as-a-variable-2026,
  title         = {Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability},
  author        = {Li, Chao and Yu, Yingying},
  year          = {2026},
  eprint        = {TBD},
  archivePrefix = {arXiv}
}
```

[`CITATION.cff`](CITATION.cff) carries the machine-readable form. Pin a commit sha for whatever you used.
