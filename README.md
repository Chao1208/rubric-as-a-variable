# Rubric-as-a-Variable

Code and data for *Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and
LLM-Judge Reliability* (Li et al., 2026, [arXiv:2612.22475v1](https://arxiv.org/abs/2612.22475v1)).

Rubric wording can affect LLM-judge evaluation. The study compares five specified rewrites with the
gold criteria and with paraphrase where the design permits. It constructed 8,762 judgment items from
240 Chinese tasks. All nine judges gave binary verdicts on 8,752 items. Of the 4,875 items with primary
human labels (3,999 formal and 876 pilot), 4,867 also have nine binary judge verdicts. On the 3,722
items with five valid and unanimous primary votes, the nine-judge majority removed 49.7% of the
single-judge disagreement with the human majority. The logit model fitted to the single-judge rates
predicted 82.5% removal, giving a paired difference of −32.8 [−43.5, −22.8] percentage points.

## Correction and reproduction coverage

The [correction note](docs/arxiv-correction.md) records the tie-handling change in the ranking analysis
and identifies the updated outputs. It also distinguishes the publicly reproducible analyses from the
follow-up results that use restricted inputs. The original public snapshot remains available at commit
[`a633f60`](https://github.com/Chao1208/rubric-as-a-variable/tree/a633f606703a61d10283cb0ffcad8510b657f0ca).

Start with the [resources cited in Appendix B](docs/resources/README.md) and the
[figure reproduction guide](experiments/figures/ARXIV_V1.md). L1 covers the earlier
`figures/` and `paper_tables/` exports. L2 checks the 35 outputs enumerated in the release script.
The separate paper figure command renders the 12 English figures for either version.

For a non-technical walkthrough (in Chinese), see [给普通人的图解讲稿](docs/explainer_zh.html).

## What is here

```
data/                      tasks, gold criteria, rewrites, judged responses, item tables, human labels
  human_labels/            per-annotator labels (formal batches G1–G8, M0 control G9/G10, stability arm waves 1–4)
results/human/             majority-vote finals per item; per-vote labels of the ranking-anchor groups G11–G16
results/judge/             judge verdicts, one results.jsonl.gz per (arm, judge) — verdict fields only
results/analysis/          analysis outputs (JSON) used by this release
paper_tables/              13 supplementary tables from an earlier draft (md + csv), regenerated from results/analysis/
figures/                   earlier figures (svg + pdf), regenerated from results/analysis/
lib/                       shared functions, including tested formulas in lib/formulas.py
experiments/analysis/      analysis scripts (compute stage → results/analysis/*.json)
experiments/figures/       released table and figure exports, plus the paper figure renderer
experiments/judge_runner/  resumable judge runner (OpenAI-compatible endpoint) and grid configs
experiments/data_construction/  task sampling, response generation, rubric drafting, rewrite pipeline
experiments/release/151_reproduce.py   one entry point for the three reproduction levels
prompts/                   judge prompt templates (P0 original, P1 no reasoning, P2 intent; English P0)
tests/                     unit tests (offline)
DATA_CARD.md               fields, unique-key counts, provenance and what is *not* released
docs/                      prompts, protocols, correction notes and a Chinese walkthrough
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
| **L1** | `results/analysis/*.json` → released figures + `paper_tables/` | 0 | ~1 min |
| **L2** | human votes + judge verdicts → 35 target JSON files in `results/analysis/` | 0 | several hours, depending on hardware and load |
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

L1 compares released copies after normalizing time-dependent SVG and PDF fields, including PDF
cross-reference data. L2 checks 35 JSON outputs. Other files include auxiliary or earlier results and
`116_hb_audit.json`, which needs HealthBench originals and English rewrites excluded from this release.
Run L2 to completion before checking. The work directory initially contains copies of the references.
The checker removes volatile fields and ignores path-dependent character counts in the self-checks
of `143_stability_a02_sensitivity.json`. It reports changes in the variational optimizer's success flag.
In `46_mixed_effects_g1g8.json`, the ablation `A4_strategy_temp_k` pooled three judges
that are outside the 9-judge panel and whose verdicts are not released, so it is not compared. The Bayesian
GLMM blocks (`glmm`, `null_model`, `*_glmm`) come from a variational fit (`statsmodels` `fit_vb`) that is not
bitwise reproducible even on one machine, so they are compared at relative tolerance 1e-4. The paper uses none
of them (it reports the cluster-bootstrap AME, which is compared bit for bit, as are GLM and GEE). In
`141_shape_free_null_bounds.json` the ratio branch-and-bound for the 5→9 further drop stops at a wall-clock limit
without converging, so its strict outer bounds (`drop|sup/hi`, `drop|inf/lo`) depend on machine load and are not
compared. The feasible examples (`primal`) and the remaining nonvolatile fields are compared exactly. `l2 check`
prints every exception.

Re-running L3 may yield different answers. Model aliases behind an endpoint drift over time, and
model identities were not independently verified. `grid_config.yaml` names the environment variables an arm
reads (`base_url_env` / `api_key_env`); when they are unset the runner falls back to `OPENAI_BASE_URL` /
`OPENAI_API_KEY`. The item files `data/m0_items.jsonl`, `data/noisefloor_items.jsonl` and
`data/stability_judge_items_with_m0.jsonl` are ready to judge; the main-grid items are the join of
`data/items.jsonl` with tasks, responses, gold criteria and rewrites.

## Material excluded from this release

- Additional human votes and paired alternative-generator judgments used in the follow-up analyses.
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

Please cite the paper below and credit Chao Li and Yingying Yu for the repository.

```bibtex
@misc{rubric-as-a-variable-2026,
  title         = {Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability},
  author        = {Li, Chao and Yu, Yingying and Sheng, Ruixia and Wang, Tao and Wu, Bengu},
  year          = {2026},
  eprint        = {2612.22475v1},
  archivePrefix = {arXiv}
}
```

[`CITATION.cff`](CITATION.cff) carries the machine-readable form. Pin a commit sha for whatever you used.
