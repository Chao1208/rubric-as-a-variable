# Companion repository correction for arXiv 2612.22475

This update prepares the companion materials for manuscript revision 1.1. The
[original preprint](https://arxiv.org/abs/2612.22475v1) and the
[original repository snapshot](https://github.com/Chao1208/rubric-as-a-variable/tree/a633f606703a61d10283cb0ffcad8510b657f0ca)
remain available.

## Ranking correction

Floating-point accumulation split some mathematically tied mean scores. The
ranking code now groups computed ties before assigning ranks and evaluating
Kendall's τ-b. The grouping agrees with a separate integer-score calculation on
the reported human-anchor estimates and intervals.

On the 58-task human anchor, the gold-criterion rank correlation between humans
and the judge panel changes from 0.79 [0.43, 0.98] to 0.93 [0.44, 0.98]. The
paired human-minus-panel difference in rank stability from gold to compounding
changes from −0.07 [−0.53, 0.21] to −0.10 [−0.50, 0.24]. Both difference
intervals include zero. The corresponding mean score changes are unchanged.
The corrected estimates are in
[analysis 108](../results/analysis/108_ranking_shift.json),
[analysis 140](../results/analysis/140_rank_anchor_human.json), and
[the ranking-anchor table](../paper_tables/E6.md). The table retains its
number from the earlier companion release.

## Reproduction and data scope

- [Appendix B resources](resources/README.md) provide the documented templates,
  rewrite examples, requested judge identifiers, collection dates and annotation
  procedures. The update preserves the previously released label and verdict files.
- The [reproduction entry point](../experiments/release/151_reproduce.py) checks
  whether registered L2 steps completed and their outputs match their recorded
  hashes before comparing values. The [README](../README.md#reproduction-levels)
  describes the comparison rules and the inputs outside its scope.
- The [paper figure renderer](../experiments/figures/ARXIV_V1.md) supports both
  figure sets. It preserves the original Figure D2(d) estimates in a small
  historical summary copied from already public results.
- The primary majority-vote result is unchanged. Follow-up sensitivity estimates
  depend on the choice of weights and do not identify the mechanism behind the
  gap. The additional votes, dispatch and assignment records, alternative-generator
  verdicts and private model replies remain outside this release.

The existing [data license](../LICENSE) and [code license](../LICENSE-CODE)
remain in place. The [data card](../DATA_CARD.md) describes attribution,
anonymization and third-party restrictions.
