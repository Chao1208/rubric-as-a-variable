# paper_tables：论文原附录 E 的数值表

撰写者：develop agent（论文 v0.10 压缩·paper_tables 子任务）　时间：2026-10-20 19:30

这些表是论文 *Rubric-as-a-Variable* 在 v0.9 及以前附录 E「结果数值表」中的全部 11 张表，以及 v1.0 新增的 E1g（不设形状时零点的确界，第五轮数学复审 v2）与 v1.1 新增的 E6（排名的人类锚点，2026-10-21 develop agent（论文 v1.1）补）。v0.10 起附录 E 不再放进论文，
论文正文以图报告结果，图对应的数值统一放在这里。每张表都是从 `results/analysis/*.json` 现读、由脚本生成的，
没有手抄数字；不做新分析，每个格都是 json 里已落盘的点估计或区间，只按论文的小数位和单位排版。

## 重新生成

```bash
.venv/bin/python experiments/figures/export_paper_tables.py               # 全部 13 张表 → paper_tables/
.venv/bin/python experiments/figures/export_paper_tables.py --only E1 E4  # 只生成指定的表
.venv/bin/python -m pytest tests/test_export_paper_tables.py -q            # 检查各格与 json 字段一致
```

输入 json 由 `experiments/analysis/` 下同编号的分析脚本产出（例如 `100_four_layer.py` → `100_four_layer_g1g8.json`），
`results/` 不入库，要先跑对应的分析脚本。每张表输出两个文件：

- `<表号>.md`：第一行是标题，下面是 Markdown 表，表后是表注（统计口径）和"来源：json:字段"；
- `<表号>.csv`：UTF-8、逗号分隔，第一行是表头，表体各格和 `.md` 逐字相同。

## CSV / MD 格式约定

| 约定 | 说明 |
|---|---|
| 区间格 | `点 [下, 上]`，95% 任务簇 bootstrap 百分位区间（E4 的区间未做多重校正）；只有区间的格写 `[下, 上]` |
| 负号 | 一律用 ASCII `-` |
| 正号 | "差 / 增量 / 超出"类的列，正数带 `+`（与论文一致），其他列不带 |
| 单位 | 写在标题或表头里（×10^-2、pp、%、倍数），格里的数字已经换算好单位；计数加千分位逗号 |
| 特殊值 | `—` 表示该格没有定义；`不可行` 表示识别集为空（票数分布不能写成二项混合） |
| 版本名 | 金标准 = gold；M0 同义改写、M1 复合化、M2 主观化、M3 去自包含、M4 负向化、M5 粗粒化；"全部版本合并"在 json 中键为 `pool`（138）或 `all`（134），"去掉复合化的合并"为 `noM1` |

字段写法：`stats eta|all|v` 表示 `json["stats"]["eta|all|<版本>"]`，它的 `est` 是点估计，`ci` 是区间；
除非另有注明，比例类字段在表中都 ×100。

## 对照表

| 表号 | 文件 | 来源 json:字段（`results/analysis/`） | 对应论文位置（v0.10） |
|---|---|---|---|
| E1 | `E1.md` / `E1.csv` | `100_four_layer_g1g8.json`: `n.J_items[v]`；`stats` `Jev1`、`Jmu2`、`etaJ`、`Jxi`、`Jshev`（`\|v`） | 图 2(a)、§4.2、附录 C.1 |
| E1b | `E1b.md` / `E1b.csv` | `135_floor_decomp.json`: `stats` `eta/floor/cross/cov/dcov\|all\|v`；`138_majority_kcurve_null3.json`: `stats dcov_n3\|v`；`132_floor_reference_compare.json`: `stats Fe\|all\|v`；`136_review_r2_misc.json`: `lp.floor.all[v].z0/z196` | 附录图 C1(a)（原图 2(b)）、附录 C.1 |
| E1c | `E1c.md` / `E1c.csv` | `134_coerror_null_sigma0.json`: `n.unan_items`、`stats eta/eta0/eta_ex\|v`、`lp[v].z0.eta_ex_ident/eta_ex_outer`；`138`: `stats eta0u_n3/exu_n3\|v`；表注 `137_majority_calibrated_null.json`: `t1` | 图 2(b)（原图 2(c)）、§4.2、附录 C.1 |
| E1d | `E1d.md` / `E1d.csv` | `134`: `stats coerr/null_q/ratio_q/ratio_mu/ratio_indep\|v`、`lp[v].z0.ratio_ident`、`sim.ratio_indep\|all.mean`；`138`: `stats ratio_n3\|v`；表注 `137`: `t1` | 图 2(b)（原图 2(c)）、§4.2、附录 C.1 |
| E1e | `E1e.md` / `E1e.csv` | `138`: `stats n/d1_obs/d1_n1/d9_obs/elim_obs/elim_n1/elim_n3/delim_n3\|s\|k`（s ∈ all/unan） | 图 2(b)（原图 2(c)）、§4.2、附录 C.1 |
| E1f | `E1f.md` / `E1f.csv` | `138`: `stats dk_obs/dk_n3\|s\|k\|K`、`drop_obs/drop_n3/ddrop_n3\|s\|k\|5-9`；`u5 dexcess\|s\|k\|5-9` | 图 2(c)（原图 2(e)，K 曲线）、§4.2、附录 C.1 |
| E1g | `E1g.md` / `E1g.csv` | `141_shape_free_null_bounds.json`: `bounds[g2\|A–D]` `elim\|inf/sup`、`ratio\|inf/sup`、`D9\|inf/sup`、`drop\|inf/sup.primal`；`data.elim_obs`；`feasible_z1` | §4.2、附录 B.3、附录 C.1（v1.0 新增：不设形状时零点的确界） |
| E2 | `E2.md` / `E2.csv` | `102_judge_instability.json`: `n.P_by_version`、`stats pr_j1flip/pr_dflip/pr_j1flip_vs0/pr_dp\|v`；`136_n8/126_review_invariance_jitter__universe240.json`: `stats r5c_two\|v`、`n.r5_rep[v].unit` | 图 3、§4.3、附录 C.2 |
| E3 | `E3.md` / `E3.csv` | `46_mixed_effects_g1g8.json`: `primary.mutation_effects[*].n_items/ame_pp/ame_ci_pp`；`97_f11_stats_g1g8.json`: `human.unan_diff_vs_gold[v]`；`98_three_layer_g1g8.json`: `stats dclarity\|v`、`down\|v` | 图 5、§4.5、附录 C.4 |
| E3b | `E3b.md` / `E3b.csv` | `124_review_price_pool.json`: `stats main/pool/sub/pair/sel\|v`、`own.down_b4k\|v` | 图 5、§4.5、附录 C.4 |
| E4 | `E4.md` / `E4.csv` | `108_ranking_shift.json`（m8 口径）: `m8.contrast["v\|flip_task\|mean"]`、`["v\|sd\|mean"]`、`["v\|flip_task_cov\|mean"]`；`m8.holm`、`m8.holm_cov`；`m8.versions["v\|swap\|mean"].lb.flip_test/flip_noise` | 附录图 C2（原图 6）、§4.6、附录 C.5 |
| E5 | `E5.md` / `E5.csv` | `118_m0_human.json`: `stats x_eta{k}/x_cov{k}/x_vq{k}/x_q{k}\|x3`；`136_n8/123_review_select_pools__universe240.json`: `stats eta1c`、`x23`、`sb1` | 图 6（原图 7(b)）、§4.7、附录 C.6 |
| E6 | `E6.md` / `E6.csv` | `140_rank_anchor_human.json`: `pooled` / `main[u]`（u ∈ `meta.closed_units`）的 `n_tasks_in`、`n_tasks`、`shift.human/judge/diff.tau/sd/dmean`、`perm.human/judge.tau.p`、`main[u].pool.pool`；表注 `pooled.agree.gold/M1.tau` | 附录图 C2(d)(e)、§4.6、附录 C.5（v1.1 新增：排名的人类锚点） |

各表 `.md` 里的"来源"一行写的是逐列的字段。`136_n8/` 下的 json 是把簇全集固定为 240 个任务后重算的版本，论文从 v0.6 起使用这个版本。

## 与论文旧版 html 的核对

2026-10-20 19:20，导出的 11 张表与 v0.9 冻结稿（`paper/archive/main_zh_2026-10-20_pre-v010.html` 附录 E）逐格比较
（html 实体解码，统一负号和空白后比字符串）：672/672 格一致。

## v1.0 更新

2026-10-20 23:59（develop agent（论文 v1.0 改稿））：新增 E1g，读 `141_shape_free_null_bounds.json`；其余 11 张表用同一脚本重导，与 v0.10 版本逐字节相同（139/140 与 F3.6 的 json 不被任何表读取）。
