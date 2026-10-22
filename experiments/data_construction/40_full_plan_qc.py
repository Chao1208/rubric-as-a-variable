#!/usr/bin/env python3
"""full 全量方案回归（作者裁决 2026-09-07，撤销 Spec 06 增量波次）。

裁决理由：波次方案的池隔离要求 5+5+4+4 组 + 试点批 = 19 个互斥标注员池
（最少 ~95 人），源于切波脚本按波独立做家族着色、池无法跨波复用；
full 方案 8 组 + 试点批 = 9 池（最少 ~45 人），运营上可行。故回退：
full_g01–g08 一波发全量，wave*_g* 全部作废存档。

本脚本只做一件事：给 full_g01–g08 补每组质检题清单（沿用波次方案引入的
质检机制，~5%/组，QC-129 金标池，组内家族冲突回避 + 不与本组真题重复），
并更新 manifest（新增 full_plan_20260907 条目、waves_20260904 标废）。

Usage:
    python 40_full_plan_qc.py
"""
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
BATCHDIR = REPO / "data/annotation_batches"
ITEMS = REPO / "data/items.jsonl"
QC_LABELS = REPO / "data/human_labels/author_qc_20260826.jsonl"

SEED = 20260907
QC_FRAC = 0.05


def main() -> None:
    by_id = {r["item_id"]: r for r in
             (json.loads(l) for l in ITEMS.open(encoding="utf-8"))}
    qc_usable = [r for r in
                 (json.loads(l) for l in QC_LABELS.open(encoding="utf-8"))
                 if r["verdict"] != "DISCARD"]
    assert len(qc_usable) == 129

    rng = random.Random(SEED)
    entries = []
    for f in sorted(BATCHDIR.glob("full_g*.jsonl")):
        ids = [json.loads(l)["item_id"] for l in f.open(encoding="utf-8")]
        gfams = {by_id[i]["family_id"] for i in ids}
        assert len(gfams) == len(ids), f"{f.name} 组内 family 重复"
        pool = [r["item_id"] for r in qc_usable
                if r["family_id"] not in gfams and r["item_id"] not in ids]
        n_qc = round(len(ids) * QC_FRAC)
        pick = sorted(rng.sample(pool, min(n_qc, len(pool))))
        # 复核：质检题与本组真题零重叠、家族零冲突
        assert not (set(pick) & set(ids))
        assert not ({by_id[i]["family_id"] for i in pick} & gfams)
        entries.append({"file": f.name, "n": len(ids),
                        "qc_items": pick, "n_qc": len(pick)})
        print(f"{f.name}: {len(ids)} 题 + 质检 {len(pick)}（候选池 {len(pool)}）")

    mpath = BATCHDIR / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    man["waves_20260904"]["status"] = (
        "已作废（作者 2026-09-07 裁决回退 full 全量方案，见 full_plan_20260907）；"
        "wave*_g*.jsonl 仅存档勿发")
    man["full_plan_20260907"] = {
        "seed": SEED,
        "note": ("full_g01–g08 一波发全量（7,886 题 × 5 人 = 39,430 判定），"
                 "撤销增量波次方案。池隔离：8 组两两互斥，且均与试点批"
                 "（pilot_remaining 在途）互斥，共 9 个池、最少约 45 名标注员。"
                 "每组按 qc_items 从 qc_gold_129.jsonl 混入质检题"
                 "（~5%/组，家族冲突回避，标注员不可见金标）。"),
        "qc_gold_file": "qc_gold_129.jsonl",
        "groups": entries,
    }
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    total = sum(e["n"] for e in entries)
    total_qc = sum(e["n_qc"] for e in entries)
    print(f"\n合计 {total} 题（×5 = {total * 5:,} 判定）+ 质检 {total_qc} 条/组次；"
          f"manifest 已写 → {mpath}")


if __name__ == "__main__":
    main()
