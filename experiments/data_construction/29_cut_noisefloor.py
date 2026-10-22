#!/usr/bin/env python3
"""切噪声地板实验的 item 子集（Spec 04）。

从 10 模型全覆盖的 8,736 项里抽样，构造 data/noisefloor_items.jsonl：
- M1–M4：各抽 N_PAIR 个 (criterion 族 × response 强度) 配对单元，
  每单元同时取 gold 与 Mk 两项 —— 这样同一批 item 既能测重测地板，
  又能在同一子集上重算配对翻转率，两者可直接相减。
- M5：补 N_M5 项（M5 组内无 gold，只用于"变体类型本身是否更吵"的对比）。
按 task 域分层（task_id 的第二段，如 factqa / creative），种子固定。

item 字段与 data/judge_items_all.jsonl 一致（runner 只需要 item_id/query/response/criterion）。

输出 data/noisefloor_items.jsonl 并打印分层统计。
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
ITEMS_META = REPO / "data/items.jsonl"
ITEMS_FULL = REPO / "data/judge_items_all.jsonl"
OUT = REPO / "data/noisefloor_items.jsonl"

MODELS = ["claude-opus-5", "claude-haiku-4-5-20251001", "gpt-5.6-sol", "gpt-5.5",
          "DeepSeek-V4-Pro", "DeepSeek-V4-Flash", "GLM-5.2", "Grok-4.6", "MiniMax-M3",
          "Gemini 3.7 Flash"]
MUT = ["M1", "M2", "M3", "M4"]
N_PAIR = 75      # 每个 Mk 抽多少个 (family, strength) 配对单元
N_M5 = 60        # 额外抽多少 M5 项
SLUG = re.compile(r"[^A-Za-z0-9._-]+")
RNG = np.random.default_rng(20260901)


def ok_items(model_id: str) -> set[str]:
    recs: dict[str, dict] = {}
    for line in (RES / SLUG.sub("_", model_id) / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        recs[r["key"]] = r
    return {r["item_id"] for r in recs.values() if r["status"] == "ok"}


def domain(task_id: str) -> str:
    parts = task_id.split("_")
    return parts[1] if len(parts) > 1 else task_id


def stratified(units: list, n: int, key) -> list:
    """按 key 分层比例抽样，不足则全取；剩余配额随机补。"""
    by = defaultdict(list)
    for u in units:
        by[key(u)].append(u)
    picked = []
    for g, lst in sorted(by.items()):
        take = min(len(lst), max(1, round(n * len(lst) / len(units))))
        idx = RNG.choice(len(lst), take, replace=False)
        picked += [lst[i] for i in idx]
    if len(picked) > n:                      # 四舍五入可能超额
        idx = RNG.choice(len(picked), n, replace=False)
        picked = [picked[i] for i in idx]
    elif len(picked) < n:
        rest = [u for u in units if u not in picked]
        if rest:
            idx = RNG.choice(len(rest), min(n - len(picked), len(rest)), replace=False)
            picked += [rest[i] for i in idx]
    return picked


def main() -> None:
    meta = {}
    for l in ITEMS_META.open(encoding="utf-8"):
        d = json.loads(l)
        d["strength"] = d["item_id"].rsplit("__", 1)[1]
        meta[d["item_id"]] = d
    common = set.intersection(*[ok_items(m) for m in MODELS])
    print(f"10 模型全覆盖 item: {len(common):,}")

    grp: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for d in meta.values():
        grp[(d["family_id"], d["strength"])][d["variant_type"]] = d["item_id"]

    chosen: set[str] = set()
    unit_log = []
    for mk in MUT:
        units = [(key, v["gold"], v[mk]) for key, v in grp.items()
                 if "gold" in v and mk in v and v["gold"] in common and v[mk] in common]
        pick = stratified(units, N_PAIR, lambda u: domain(meta[u[1]]["task_id"]))
        for _key, g, x in pick:
            chosen.add(g)
            chosen.add(x)
        unit_log.append((mk, len(units), len(pick)))
        print(f"  {mk}: 可选配对单元 {len(units):,} → 抽 {len(pick)}（gold+{mk} 各 {len(pick)} 项）")

    m5 = [i for i, d in meta.items() if d["variant_type"] == "M5" and i in common]
    pick5 = stratified(m5, N_M5, lambda i: domain(meta[i]["task_id"]))
    chosen |= set(pick5)
    print(f"  M5: 可选 {len(m5):,} → 抽 {len(pick5)}")

    # 从全量 items 文件取出完整字段（含 query/response/criterion）
    full = {}
    for l in ITEMS_FULL.open(encoding="utf-8"):
        d = json.loads(l)
        full[d["item_id"]] = d
    missing = chosen - set(full)
    assert not missing, f"{len(missing)} 个 item 不在 judge_items_all.jsonl: {sorted(missing)[:3]}"

    with OUT.open("w", encoding="utf-8") as f:
        for i in sorted(chosen):
            f.write(json.dumps(full[i], ensure_ascii=False) + "\n")

    vt = Counter(meta[i]["variant_type"] for i in chosen)
    dom = Counter(domain(meta[i]["task_id"]) for i in chosen)
    st = Counter(meta[i]["strength"] for i in chosen)
    print(f"\n写入 {OUT}：**{len(chosen)} 唯一 item**")
    print("  variant_type:", dict(sorted(vt.items())))
    print("  strength:", dict(st))
    print("  task 域:", dict(sorted(dom.items())))
    print(f"\n调用量预估：{len(chosen)} item × 5 次 × 2 臂 × {len(MODELS)} 模型 "
          f"= {len(chosen) * 5 * 2 * len(MODELS):,} 次")


if __name__ == "__main__":
    main()
