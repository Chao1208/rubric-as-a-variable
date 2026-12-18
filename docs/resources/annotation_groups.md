# Annotator groups: instructions, protocol, and checks on record

Companion to Appendix B.6 of arXiv 2612.22475v1.

Instructions, protocol, and checks on record for each annotator group. “Interface reminder”: judge only from the text of the response. “Three rules”: do not look up outside sources, do not consult any LLM, do not confer with other annotators. Every group was told nothing about where the items came from, how they were grouped, or that some criteria had been rewritten, and used only the annotation stage, with no second-pass correction.

| Group | Task instructions | Platform protocol | Checks on record |
|---|---|---|---|
| Primary group, pilot round incl. trial batch (876 items) | Interface reminder and the field rules (confidence required, reason required for cannot assess); the literal-application rule and the three rules not in the task description | 5 different annotators per item; one pool, disjoint from the 8 pools below | Trial batch used to check the procedure, interface, and export; platform quality checkers reviewed part of the items; no known-answer items; compliance with the rules: not recorded |
| Primary group, fixed-pool subset (3,999 items) | As the pilot round | 8 mutually disjoint pools of 5 annotators; each annotator in one pool only | 25 known-answer items per pool; near-duplicate annotator pairs identified after collection (Appendix D.4); compliance with the rules: not recorded |
| Retest group (25 annotators) | Interface reminder, field rules, literal-application rule, and the three rules | Each annotator keeps one anonymous code across waves; each wave released after the previous one was collected, item order shuffled per wave, annotators not told that waves repeat items; the annotators of one item not in the same session or at the same workstation; nobody from the primary group | Known-answer items in every wave; compliance with the rules: not recorded |
| Paraphrase-control group (2 pools of 5) | As the retest group | Two disjoint pools, gold and M0 counterbalanced across criterion families; nobody from the primary or retest group | 25 known-answer items per pool; compliance with the rules: not recorded |
| Ranking-anchor group (6 pools of 5) | As the retest group, plus two rules on the repeated queries and criteria of this design (judge each item on its own) | Six disjoint pools of exactly 5; each annotator labels all items of the pool; not told which model wrote a response; nobody from the earlier groups | 25 known-answer items per pool; compliance with the rules: not recorded |
