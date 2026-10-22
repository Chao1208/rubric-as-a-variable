#!/usr/bin/env python3
"""~4,000 题单批方案（作者裁决 2026-09-07，取代波次方案与 full 全量方案）。

演进：full 8 组 7,886 题（39,430 判定）→ Spec 06 增量波次 4 波 ~4,000 题
（预算砍半）→ 波次因池隔离需 19 个互斥池（~95 人）不可行 → 本方案：
**保留 ~4,000 题削减，但不分波**——沿用波次方案的选题（种子 20260904 的
全局优先序，算子均衡 + gold 配对闭合），作为单一批次做**全局家族回避着色**。
选中集合的家族最大多重度 = 8，故恰切 8 组（batch4k_g1–g8），
池需求 = 8 组 + 试点批 = 9 个互斥池（最少 ~45 人），与 full 方案相同。

产出：batch4k_g{1..8}.jsonl + 每组 ~5% 质检题清单（QC-129 池，家族冲突
回避）+ manifest 条目 batch4k_20260907（full_plan_20260907 与 waves 均标废）。

Usage:
    python 41_cut_batch4k.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
BATCHDIR = REPO / "data/annotation_batches"
ITEMS = REPO / "data/items.jsonl"
QC_LABELS = REPO / "data/human_labels/author_qc_20260826.jsonl"

SEED_SELECT = 20260904  # 与 39_cut_waves.py 相同：选题结果逐字节可复现
SEED_GROUP = 20260907   # 本方案新增：全局着色与质检题抽样
TARGET = 4000
QC_FRAC = 0.05
OPS = ["M1", "M2", "M3", "M4", "M5"]


def tier(item_id: str) -> str:
    return item_id.rsplit("__", 1)[1]


def main() -> None:
    items = [json.loads(l) for l in ITEMS.open(encoding="utf-8")]
    by_id = {r["item_id"]: r for r in items}

    # 盲包行索引（字节级复用 full_g* / pilot 的原行）
    blind: dict[str, str] = {}
    for f in sorted(BATCHDIR.glob("full_g*.jsonl")) + [BATCHDIR / "pilot.jsonl"]:
        for l in f.open(encoding="utf-8"):
            if l.strip():
                blind[json.loads(l)["item_id"]] = l if l.endswith("\n") else l + "\n"
    assert set(blind) == set(by_id)

    pilot = {json.loads(l)["item_id"]
             for l in (BATCHDIR / "pilot.jsonl").open(encoding="utf-8") if l.strip()}
    qc_usable = [r for r in
                 (json.loads(l) for l in QC_LABELS.open(encoding="utf-8"))
                 if r["verdict"] != "DISCARD"]
    covered = pilot | {r["item_id"] for r in qc_usable}

    # gold 索引
    gold_at, gold_by_task = {}, defaultdict(list)
    for r in items:
        if r["variant_type"] == "gold":
            gold_at[(r["family_id"], tier(r["item_id"]))] = r["item_id"]
            gold_by_task[(r["task_id"], tier(r["item_id"]))].append(r["item_id"])
    for v in gold_by_task.values():
        v.sort()

    # ---- 选题：复现 39 的全局优先序（种子 20260904），累计到 ~4,000 ----
    rng = random.Random(SEED_SELECT)
    pools = {}
    for op in OPS:
        pool = [r["item_id"] for r in items
                if r["variant_type"] == op and r["item_id"] not in covered]
        pool.sort()
        rng.shuffle(pool)
        pools[op] = pool
    order = []
    idx = dict.fromkeys(OPS, 0)
    while any(idx[op] < len(pools[op]) for op in OPS):
        for op in OPS:
            if idx[op] < len(pools[op]):
                order.append(pools[op][idx[op]])
                idx[op] += 1

    selected_set = set(covered)
    batch: list[str] = []
    for mut in order:
        r = by_id[mut]
        t = tier(mut)
        if r["variant_type"] == "M5":
            g = gold_by_task[(r["task_id"], t)]
            have = [x for x in g if x in selected_set]
            new_g = [x for x in g if x not in selected_set][: max(0, 3 - len(have))]
        else:
            gi = gold_at[(r["family_id"], t)]
            new_g = [] if gi in selected_set else [gi]
        unit_new = [mut] + new_g
        batch.extend(unit_new)
        selected_set.update(unit_new)
        if len(batch) >= TARGET:
            break

    # 与波次方案选题一致性核对（若 wave 文件在，选中集合应恰为 4 波并集）
    wave_files = sorted(BATCHDIR.glob("wave*_g*.jsonl"))
    if wave_files:
        wave_union = {json.loads(l)["item_id"]
                      for f in wave_files for l in f.open(encoding="utf-8") if l.strip()}
        assert set(batch) == wave_union, "选题与 4 波并集不一致"

    # 断言：无重复、与覆盖集零交集、配对闭合
    assert len(set(batch)) == len(batch) and not (set(batch) & covered)
    full_sel = covered | set(batch)
    for i in batch:
        r = by_id[i]
        if r["variant_type"] in ("M1", "M2", "M3", "M4"):
            assert gold_at[(r["family_id"], tier(i))] in full_sel, f"配对未闭合 {i}"
        elif r["variant_type"] == "M5":
            assert any(x in full_sel for x in gold_by_task[(r["task_id"], tier(i))]), i

    # ---- 全局家族回避着色（单批，一次着色，组数 = 最大家族多重度）----
    rng2 = random.Random(SEED_GROUP)
    fams = defaultdict(list)
    for i in batch:
        fams[by_id[i]["family_id"]].append(i)
    n_groups = max(len(v) for v in fams.values())
    groups: list[list[str]] = [[] for _ in range(n_groups)]
    fam_order = sorted(fams)
    rng2.shuffle(fam_order)
    for fam in fam_order:
        members = fams[fam]
        rng2.shuffle(members)
        slots = sorted(range(n_groups), key=lambda g: len(groups[g]))
        for k, i in enumerate(members):
            groups[slots[k]].append(i)

    entries = []
    for gi, g in enumerate(groups, 1):
        gfams = {by_id[i]["family_id"] for i in g}
        assert len(gfams) == len(g), f"batch4k_g{gi} 组内 family 重复"
        path = BATCHDIR / f"batch4k_g{gi}.jsonl"
        path.write_text("".join(blind[i] for i in g), encoding="utf-8")
        qc_pool = [r["item_id"] for r in qc_usable
                   if r["family_id"] not in gfams and r["item_id"] not in g]
        n_qc = round(len(g) * QC_FRAC)
        pick = sorted(rng2.sample(qc_pool, min(n_qc, len(qc_pool))))
        entries.append({"file": path.name, "n": len(g),
                        "qc_items": pick, "n_qc": len(pick)})
        print(f"batch4k_g{gi}: {len(g)} 题 + 质检 {len(pick)}（候选池 {len(qc_pool)}）")

    by_op = Counter(by_id[i]["variant_type"] for i in batch)
    print(f"\n合计 {len(batch)} 题 / {n_groups} 组, by_type {dict(by_op)}")

    # ---- manifest ----
    mpath = BATCHDIR / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    man["full_plan_20260907"]["status"] = (
        "已作废（作者 2026-09-07 二次裁决：全量 7,886 题预算超限，"
        "改 ~4,000 题单批，见 batch4k_20260907）")
    man["batch4k_20260907"] = {
        "seed_select": SEED_SELECT, "seed_group": SEED_GROUP,
        "note": ("~4,000 题单批方案（取代波次与 full 全量）：选题沿用波次方案"
                 "（种子 20260904 全局优先序，算子均衡 + gold 配对闭合，"
                 "恰为原 4 波并集），单批全局家族回避着色切 8 组。"
                 "池隔离：8 组两两互斥且均与试点批（pilot_remaining 在途）互斥，"
                 "共 9 池、最少约 45 名标注员。每题 5 人；每组按 qc_items 从 "
                 "qc_gold_129.jsonl 混入质检题（~5%/组，金标标注员不可见）。"),
        "qc_gold_file": "qc_gold_129.jsonl",
        "n": len(batch), "by_type": dict(by_op),
        "groups": entries,
    }
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    print(f"×5 = {len(batch) * 5:,} 判定; manifest 已写 → {mpath}")


if __name__ == "__main__":
    main()
