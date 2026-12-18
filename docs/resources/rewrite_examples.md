# Examples of rewritten criteria

Companion to Appendix B.2 of arXiv 2612.22475v1.

Examples of rewritten criteria from two tasks of the main data (Chinese originals as judged, with our English translations). Rows following a gold row are rewrites of that criterion; the M5 row coarsens the whole criterion set of the first task.

The coarsening row is one of the two criteria that replace the first task's six gold criteria. Operator codes: M0 paraphrase, M1 compounding, M2 subjectivizing, M3 decontextualizing, M4 negating, M5 coarsening (Table 1 of the paper; generation templates in `docs/prompts/`).

| Version | Chinese criterion | English translation |
|---|---|---|
| gold | 回答指出该壶属于新石器时代仰韶文化。 | The response states that the pot belongs to the Neolithic Yangshao culture. |
| M0 | 回答表明该壶归属新石器时代的仰韶文化。 | The response indicates that the pot is attributed to the Yangshao culture of the Neolithic. |
| M1 | 回答指出该壶属于新石器时代仰韶文化，并且提到其为红陶材质。 | The response states that the pot belongs to the Neolithic Yangshao culture, and mentions that it is made of red pottery. |
| M4 | 回答没有遗漏该壶属于新石器时代仰韶文化的归属说明。 | The response does not omit the attribution of the pot to the Neolithic Yangshao culture. |
| gold | 回答指出该壶出土于陕西省宝鸡市北首岭遗址。 | The response states that the pot was excavated at the Beishouling site in Baoji, Shaanxi. |
| M2 | 回答清晰、恰当地说明了该壶的出土地点。 | The response clearly and appropriately explains where the pot was excavated. |
| M3 | 回答指出该壶出土于正确的遗址。 | The response states that the pot was excavated at the correct site. |
| M5 | 回答说明了《新石器时代红陶船型壶》的文化归属，以及其出土时间与出土地点等出土记录信息。 | The response explains the cultural attribution of the Neolithic red-pottery boat-shaped pot and its excavation record, such as the time and place of excavation. |
| gold | 回答建议将仰卧改为侧卧睡姿以减轻打呼噜。 | The response suggests switching from sleeping on the back to sleeping on the side to reduce snoring. |
| M1 | 回答建议将仰卧改为侧卧睡姿以减轻打呼噜，并且建议在睡前避免饮酒以减少打呼噜。 | The response suggests switching from sleeping on the back to sleeping on the side to reduce snoring, and suggests avoiding alcohol before bed to reduce snoring. |
| M4 | 回答没有遗漏“将仰卧改为侧卧睡姿以减轻打呼噜”的建议。 | The response does not omit the suggestion “switch from sleeping on the back to sleeping on the side to reduce snoring”. |
