#!/usr/bin/env python3
"""F3.2 线 B · 判定项构造：被评回答 × 该 task 的每条判据 × 各版本（gold / M0 / M1–M5）。

撰写者：develop agent（线 B）　时间：2026-10-12 12:13

单元
----
被评模型清单 = `policy_models.yaml`（唯一来源）。对每个 (task, model) 的回答：
    gold  该 task 的全部 gold 判据（rubrics.jsonl，1,581 条 / 240 task）
    M0    同义改写（mutations_m0.jsonl ∪ mutations_m0_stab.jsonl，411 个 family 有 M0；
          两份 family 不相交，同 mutation_id 文本一致 —— 本脚本断言）
    M1–M4 该 family 存在的突变版本（mutations.jsonl）
    M5    该 task 的粗粒化整组（每 task 2 条，205 个 task 有）
item_id = `<criterion_id 或 mutation_id>__<model_slug>`（与主网格 `__strong/__weak` 不相交，
          runner 的缓存键另混入臂标签 policy_rank，两重隔离）。

输出（results/policy_rank/items/，gitignore；可由本脚本确定性重建；9 模型时约 150 MB，不进 git）
------------------------------------------------------------
    items_gold.jsonl   gold 判定项 → runner k=2（第 2 遍 = 同版本重跑噪声基线）
    items_var.jsonl    M0–M5 判定项 → runner k=1
    items_meta.jsonl   不含长文本的元数据（item_id, model, task_id, criterion_id, family_id,
                       variant_type, polarity, has_fact_anchor）—— 108 分析只读这份
    build_report.json  规模（唯一键计数）、按模型 / 版本分布、缺回答清单
runner 只读 item_id / query / response / criterion 四个字段；其余字段供核对。

缺回答：某 (task, model) 没有 status=ok 的回答（拒答 / 永久失败 / 尚未生成）→ 该 task 在
该模型下不出判定项，记入 build_report；108 在每个版本内只用全部模型都有分数的 task。

写文件用 "临时文件 + rename"，launcher 在判定跑着时重建也不会让 runner 读到半个文件。

用法
----
  .venv/bin/python experiments/data_construction/107_build_policy_judge_items.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib.io import iter_jsonl, atomic_write_text, atomic_write_json   # noqa: E402
from lib.ids import model_slug, category_of                          # noqa: E402

D = REPO / "data"
OUT = REPO / "results/policy_rank/items"
POLICY_YAML = Path(__file__).resolve().parent / "policy_models.yaml"


def load_responses(cfg: dict) -> dict[tuple[str, str], str]:
    """(task_id, model) → 回答正文。同键取最后一条可用记录（GEN_FAILED / 非 ok 不取）。"""
    out: dict = {}
    want = {m["id"] for m in cfg["models"]}
    for src in sorted({m["source"] for m in cfg["models"]}):
        p = REPO / src
        if not p.exists():
            continue
        for r in iter_jsonl(p, on_error="skip"):
            if r.get("model") not in want or r.get("text") in (None, "GEN_FAILED"):
                continue
            if r.get("status", "ok") != "ok":
                continue
            out[(r["task_id"], r["model"])] = r["text"]
    return out


def load_criteria() -> dict[str, list[dict]]:
    """task_id → 判据列表（各版本）。每条 {criterion_id, family_id, variant_type, text, polarity, anchor}。"""
    by_task: dict = defaultdict(list)
    anchor = {}
    for r in iter_jsonl(D / "rubrics.jsonl"):
        anchor[r["criterion_id"]] = bool(r.get("has_fact_anchor"))
        by_task[r["task_id"]].append({"criterion_id": r["criterion_id"], "family_id": r["family_id"],
                                      "variant_type": "gold", "text": r["text"],
                                      "polarity": r["polarity"], "anchor": anchor[r["criterion_id"]]})
    m0: dict = {}
    for f in ("mutations_m0.jsonl", "mutations_m0_stab.jsonl"):
        for r in iter_jsonl(D / f):
            mid = r["mutation_id"]
            assert mid not in m0 or m0[mid]["text"] == r["text"], f"M0 文本冲突 {mid}"
            m0[mid] = r
    muts = list(m0.values()) + list(iter_jsonl(D / "mutations.jsonl"))
    for r in muts:
        cid = r["mutation_id"]          # M5 的 criterion_id 为空串，统一用 mutation_id
        by_task[r["task_id"]].append({"criterion_id": cid, "family_id": r["family_id"],
                                      "variant_type": r["variant_type"], "text": r["text"],
                                      "polarity": r["polarity"],
                                      # M5 无对应 gold family，锚点恒 False（48 口径：权重恒 1）
                                      "anchor": anchor.get(r["family_id"], False)})
    return by_task


def main() -> int:
    cfg = yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))
    tasks = {t["task_id"]: t for t in iter_jsonl(D / "tasks.jsonl")}
    resp = load_responses(cfg)
    crit = load_criteria()
    gold_lines, var_lines, meta_lines = [], [], []
    missing, n_by = [], Counter()
    seen = set()
    # 任务在外层、模型在内层：runner 大致按文件顺序发起调用，按任务排列能让"部分完成"时
    # 已判完的任务尽量覆盖全部模型，108 冒烟可用（顺序不进缓存键，改动不影响已完成判定）
    for tid in sorted(tasks):
        for m in cfg["models"]:
            slug = model_slug(m["id"])
            text = resp.get((tid, m["id"]))
            if text is None:
                missing.append([tid, m["id"]])
                continue
            for c in crit[tid]:
                iid = f"{c['criterion_id']}__{slug}"
                assert iid not in seen, f"item_id 重复 {iid}"
                seen.add(iid)
                row = {"item_id": iid, "query": tasks[tid]["query"], "response": text,
                       "criterion": c["text"], "category": category_of(tid)}
                (gold_lines if c["variant_type"] == "gold" else var_lines).append(
                    json.dumps(row, ensure_ascii=False))
                meta_lines.append(json.dumps(
                    {"item_id": iid, "model": m["id"], "task_id": tid,
                     "criterion_id": c["criterion_id"], "family_id": c["family_id"],
                     "variant_type": c["variant_type"], "polarity": c["polarity"],
                     "has_fact_anchor": c["anchor"]}, ensure_ascii=False))
                n_by[(m["id"], c["variant_type"])] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("items_gold.jsonl", gold_lines), ("items_var.jsonl", var_lines),
                        ("items_meta.jsonl", meta_lines)):
        atomic_write_text(OUT / name, "".join(l + "\n" for l in lines))
    vt_order = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]
    rep = {
        "撰写者": "develop agent（线 B）", "时间": time.strftime("%Y-%m-%d %H:%M"),
        "script": "experiments/data_construction/107_build_policy_judge_items.py",
        "n_models_in_yaml": len(cfg["models"]),
        "n_items_unique": len(seen), "n_gold": len(gold_lines), "n_var": len(var_lines),
        "by_model": {m["id"]: {vt: n_by[(m["id"], vt)] for vt in vt_order} for m in cfg["models"]},
        "n_missing_responses": len(missing), "missing_responses": missing,
        "runner_calls_per_judge": len(gold_lines) * 2 + len(var_lines),
    }
    atomic_write_json(OUT / "build_report.json", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "missing_responses"},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
