#!/usr/bin/env python3
"""F3.5 判定提示稳健性臂的判定项：主网格 + M0 + 稳定性臂 M0，按 item_id 去重。

撰写者：develop agent（判定提示稳健性）　时间：2026-10-16 11:45

为什么
------
F3.5 要在**同一批项**上用 3 个提示（P0 cot / P1 direct / P2 intent）× 4 个代表 judge 重判，
看写法敏感度、共享偏 η 是否为提示产物（设计见 openspec/changes/prompt-robustness/design.md §2）。
项 = 主网格全部判定项 + M0（同义改写）项 + 稳定性臂中不在前两者里的 M0 项。

来源（都是既有臂真实喂给 judge 的字节，不重新拼接）
--------------------------------------------------
    data/judge_items_all.jsonl     主网格 8,762 项（gold + M1–M5）
    data/m0_items.jsonl            M0 282 项（m0_t0 臂）
    data/m0_stability_items.jsonl  稳定性臂 M0 232 项（其中 30 项与 m0_items 同 item_id）
稳定性臂的 gold/M1/M2（stability_judge_items.jsonl）全部是主网格的子集，不需另并。

校验（任一不过 → 退出码 1、不写文件）
------------------------------------
    · 每个来源内 item_id 唯一，且字段齐全（item_id/query/response/criterion/category）
    · 跨来源同 item_id 的五个字段逐字节相同（不同来源只是重叠，不允许内容分叉）
    · 稳定性臂 gold/M1/M2 项全部落在并集内且逐字节一致

输出
----
    data/prompt_abl_items.jsonl          按 item_id 排序，字段/键序同 noisefloor_items.jsonl
    data/prompt_abl_items_report.json    唯一键计数、各来源贡献、按版本/类别分布

冒烟子集（`--smoke N`）：从并集中按版本分层（seed 0）抽 N 项 → data/smoke_prompt_abl.jsonl
（data/smoke_* 已 gitignore），供 run_prompt_abl.sh --smoke 用。

用法
----
    .venv/bin/python experiments/data_construction/120_build_prompt_abl_items.py
    .venv/bin/python experiments/data_construction/120_build_prompt_abl_items.py --smoke 20
"""
import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import ids as libids   # noqa: E402
from lib import io as libio     # noqa: E402

SOURCES = [   # (名称, 路径)；顺序即"首次出现"的来源归属
    ("main_grid", REPO / "data/judge_items_all.jsonl"),
    ("m0", REPO / "data/m0_items.jsonl"),
    ("m0_stability", REPO / "data/m0_stability_items.jsonl"),
]
STABILITY = REPO / "data/stability_judge_items.jsonl"
OUT = REPO / "data/prompt_abl_items.jsonl"
REPORT = REPO / "data/prompt_abl_items_report.json"
SMOKE = REPO / "data/smoke_prompt_abl.jsonl"
FIELDS = ("item_id", "query", "response", "criterion", "category")
EXPECT = 9246   # design §2 的期望值；以实数为准，不等只告警


def smoke_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """按版本（gold/M0–M5）轮转分层抽 n 项，保证每个版本都进冒烟。"""
    rng = random.Random(seed)
    by_v: dict[str, list[dict]] = {}
    for r in rows:
        by_v.setdefault(libids.variant_type_of(r["item_id"]), []).append(r)
    pools = {v: rng.sample(rs, len(rs)) for v, rs in sorted(by_v.items())}
    out: list[dict] = []
    while len(out) < n and any(pools.values()):
        for v in sorted(pools):
            if pools[v] and len(out) < n:
                out.append(pools[v].pop())
    return sorted(out, key=lambda r: r["item_id"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="另写 N 项分层冒烟子集")
    args = ap.parse_args()
    bad: list[str] = []
    merged: dict[str, dict] = {}
    owner: dict[str, str] = {}
    per_source: dict[str, dict] = {}
    for name, path in SOURCES:
        rows = libio.read_jsonl(path)
        ids_ = [r["item_id"] for r in rows]
        if len(ids_) != len(set(ids_)):
            bad.append(f"{name}: item_id 不唯一（{len(ids_)} 行 / {len(set(ids_))} 唯一）")
        new = overlap = 0
        for r in rows:
            if any(f not in r for f in FIELDS):
                bad.append(f"{name}:{r.get('item_id')}: 缺字段")
                continue
            rec = {f: r[f] for f in FIELDS}
            iid = rec["item_id"]
            if iid in merged:
                overlap += 1
                if merged[iid] != rec:
                    bad.append(f"{iid}: {name} 与 {owner[iid]} 内容不一致")
            else:
                merged[iid] = rec
                owner[iid] = name
                new += 1
        per_source[name] = {"path": str(path.relative_to(REPO)), "n_rows": len(rows),
                            "n_new": new, "n_overlap_prior": overlap}

    stab = libio.read_jsonl(STABILITY)
    for r in stab:
        m = merged.get(r["item_id"])
        if m is None or any(m[f] != r[f] for f in FIELDS):
            bad.append(f"{r['item_id']}: 稳定性臂项不在并集内或内容不一致")

    if bad:
        print(f"校验失败 {len(bad)} 条，未写文件：", *bad[:20], sep="\n  ")
        return 1

    rows = [merged[k] for k in sorted(merged)]
    n = libio.write_jsonl(OUT, rows, atomic=True)
    report = {
        "script": "experiments/data_construction/120_build_prompt_abl_items.py",
        "author": "develop agent（判定提示稳健性）",
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_items_unique": len(merged),
        "n_rows_written": n,
        "expected_design": EXPECT,
        "matches_design": len(merged) == EXPECT,
        "sources": per_source,
        "stability_gold_m1_m2_subset_of_main": len(stab),
        "by_variant_type": dict(sorted(Counter(libids.variant_type_of(k) for k in merged).items())),
        "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
        "checks_passed": ["各来源 item_id 唯一且字段齐全", "跨来源同 item_id 五字段逐字节一致",
                          "稳定性臂 gold/M1/M2 全部包含且一致"],
    }
    libio.atomic_write_json(REPORT, report)
    print(f"写出 {OUT.relative_to(REPO)}：{len(merged)} 项（design 期望 {EXPECT}"
          f"{'，一致' if len(merged) == EXPECT else '，不一致——以实数为准'}）")
    print("按版本：", report["by_variant_type"])
    if args.smoke:
        sm = smoke_sample(rows, args.smoke)
        libio.write_jsonl(SMOKE, sm, atomic=True)
        print(f"冒烟子集 {SMOKE.relative_to(REPO)}：{len(sm)} 项",
              dict(Counter(libids.variant_type_of(r["item_id"]) for r in sm)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
