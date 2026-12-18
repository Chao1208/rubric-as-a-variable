# Paper figure reproduction

Install the pinned requirements from the repository root and run

```sh
python experiments/figures/arxiv_v1.py --version v1 --verify
python experiments/figures/arxiv_v1.py --version 1.1 --verify
```

Each command renders 12 English PDFs and 12 SVGs into its own directory under
`checks/`. Use `--list` for the printed figure numbers and original file names.
The renderer uses shipped analysis summaries. It needs no model calls, external
datasets or LaTeX. The L1 figure and table exports are separate.

The `v1` setting reproduces the first arXiv submission. Figure D2(d) reads four
archived estimates and intervals from `results/analysis/arxiv-v1/d2_panel_d.json`.
Those values come from the original public snapshot's analysis 140. Figure D3(b)
retains the historical equation label.

The `1.1` setting reproduces the correction. Figure D2(d) uses the corrected
ranking output, Figure D3(b) labels ensemble MSE, and Figures 1 and D8 clarify
the human subset and the shared deviation. The remaining eight figure files have
the same reference hashes after masking the PDF creation time.

The reference PDF comparison ignores only `CreationDate`. It was checked on
macOS using Arial, the pinned requirements and the Asia/Shanghai time zone.
Fonts or rendering libraries on a different platform can change the hashes.
Omit `--verify` to render and inspect a report of any hash differences.
A matching hash confirms the rendered figure for the provided results.

## Figure index

| Figure | File | Inputs in results/analysis |
| --- | --- | --- |
| 1 | fig1_en.pdf | Schematic |
| 2 | fig4_en.pdf | 94_fidelity_v12_w1234.json, 94_fidelity_v12_w1234_points.json |
| 3 | fig2_en.pdf | 100_four_layer_g1g8.json |
| C1 | figB1_en.pdf | 104_identifiability.json |
| D1 | fig3_en.pdf | 102_judge_instability.json, 93_invariance_v12.json |
| D2 | figC2_en.pdf | 108_ranking_shift.json, 140_rank_anchor_human.json, arxiv-v1/d2_panel_d.json (v1 only) |
| D3 | figC1_en.pdf | 100_four_layer_g1g8.json, 135_floor_decomp.json, 138_majority_kcurve_null3.json |
| D4 | fig5_en.pdf | 46_mixed_effects_g1g8.json, 97_f11_stats_g1g8.json, 98_three_layer_g1g8.json |
| D5 | figVP_en.pdf | 97_f11_stats_g1g8.json |
| D6 | fig2co_en.pdf | 138_majority_kcurve_null3.json |
| D7 | fig2k_en.pdf | 138_majority_kcurve_null3.json |
| D8 | figC3_en.pdf | 133_prompt_inc_dejitter.json, 136_n8/121_prompt_robustness__universe240.json |

Codex /root · 2026-12-17 03:08 Shanghai
