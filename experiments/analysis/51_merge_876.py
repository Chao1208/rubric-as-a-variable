#!/usr/bin/env python3
"""把最早回收的 trial-100 与已定版的 776 条终标合并为 876 条统一口径文件。

撰写者：develop agent　时间：2026-09-10 11:15

背景
    两批人工标注来自同一个标注平台、同一份 rubric 敏感性设计，但导出脚本不同，
    schema 不一致：
      · 776 批（results/human/rubric_sensitivity_776_final.jsonl）已是终版口径，
        字段 item_id/category/criterion/mutation/variant/final_label/n_agree/
        unanimous/annotations[5]/qc_verdict/batch/task_id，标注键为中文（判定/置信度/备注）。
      · trial-100 批（data/human_labels/trial100.jsonl，由 30_parse_trial100.py 产出）
        只有 item_id/n_annotations/labels/majority_label/majority_size/unanimous/
        annotations[5]，标注键为英文（label/confidence/note/qc_verdict/annotator_id），
        标签用 MET/UNMET 枚举，且**没有** category / criterion / mutation / variant /
        batch / 平台 task_id。
    本脚本以 776 批为基准口径，把 trial-100 归一到同一 schema，**不改动 776 定版文件**。

归一规则（全部在 776 批上验证过：按下述规则重建 776 的字段，与定版文件逐条一致）
    1. item_id      原样保留。两批的 item_id 都是 items.jsonl 的主键，可直接 join。
    2. category     由 item_id 的任务前缀 zh_<domain>_… 映射：creative→创意写作、
                    ifollow→指令遵循、emosupport→情感支持、reason→推理、
                    factqa→事实问答、summ→摘要。该映射在 776 条上是单值双射（无歧义）。
    3. criterion    判据原文由 items.jsonl 的 criterion_id 反查得到：gold 查
                    rubrics.jsonl[criterion_id]，M1–M5 查 mutations.jsonl[mutation_id]
                    （M5 的 criterion_id 为空，唯一键是 mutation_id，与 items.jsonl 的
                    criterion_id 一致）。校验：用该规则重建 776 条的 criterion 文本，
                    776/776 与定版文件完全相同（含空白），故规则无歧义。
    4. mutation     取 items.jsonl 的 variant_type，其中 gold → "base"。
                    776 定版里 280 条 gold 全部记作 base，M1–M5 原样，故此映射即定版口径。
    5. variant      取 item_id "__" 之后的强弱档后缀（strong/weak）。校验：与 776 定版
                    的 variant 字段 776/776 一致。
    6. final_label  由 majority_label 映射 MET→满足、UNMET→不满足、
                    CANNOT_ASSESS→无法判定（两批实际都未出现第三档）。
    7. n_agree      = majority_size（多数派票数），unanimous 原样。
    8. annotations  逐份标注键改中文：label→判定（同 6 的枚举映射）、confidence→置信度、
                    note→备注，键序与 776 一致。丢弃的两个 trial-100 独有键：
                      · qc_verdict 上提为 item 级字段（见 9），不重复存在标注内；
                      · annotator_id 直接丢弃 —— 776 定版的 annotations 里没有这个字段，
                        保留会破坏 schema 一致性；标注员身份在本轮分析（46–49）中不被使用，
                        原始值仍在 trial100.jsonl 里可追溯。
    9. qc_verdict   item 级。776 定版的取值是 None 或"5 个逐份质检结论的列表"。
                    trial-100 的质检结论挂在每份标注上，且实测按 item 全有或全无
                    （70 条无质检 / 30 条 5 份齐全），故直接聚合成同构的列表或 None。
                    质检**不改标注**（沿用 776 口径），此字段仅作记录。
    10. batch       trial-100 记作 0（776 定版用 1–6 表示 6 个子批）。用 0 而非字符串，
                    保持字段类型为 int，同时保留"早于正式子批"的语义。
    11. task_id     776 定版里这是**标注平台任务号**（776 个唯一值，不是真 task），
                    trial-100 的平台导出没有带出该列，只能填 None。
                    这不影响任何下游分析：46/47/48/49 的真 task / family 一律 join
                    items.jsonl 取得（876 条落在 237 个真 task 上），从不读本字段。

校验（任一项失败 → 失败清单落盘 + exit 1，不静默跳过）
    C1 item_id 唯一（按唯一键计数，不按行数）且两批零重叠
    C2 每条恰好 5 份标注，且 n_agree == 多数派票数、final_label == 多数派标签
    C3 label 空间一致：final_label 与逐份判定都 ⊆ {满足, 不满足, 无法判定}
    C4 每个 item_id 都能在 items.jsonl 命中，且 mutation/variant 与元数据自洽
    C5 criterion 文本非空
    C6 输出的字段集合与 776 定版逐条相同（键集合 + 键序）
    C7 776 部分逐条与定版文件字节级等价（合并不得改动已定版数据）

输入
    results/human/rubric_sensitivity_776_final.jsonl
    data/human_labels/trial100.jsonl
    data/items.jsonl / rubrics.jsonl / mutations.jsonl
输出
    results/human/rubric_sensitivity_876_final.jsonl
    results/human/876_merge_report.json
    results/human/876_merge_failures.json（仅在校验失败时写）

迁移到 lib/（2026-09-10 develop agent）
    原实现 → lib 函数（口径见 lib/DIVERGENCE.md）：
      read_jsonl（list，坏行抛异常）      → io.read_jsonl(p)（默认 on_error="raise"，即本脚本口径，第 7.1 组）
      load_meta 的 items 装载             → io.load_items(F_ITEMS, add_strength=False)（第 7.3 组，本脚本不要 strength 列）
      load_meta 的 crit_text 装载         → io.load_criterion_text(F_RUBRICS, F_MUTATIONS)（第 7.3 组，gold 优先 + setdefault 兜底）
      CATEGORY 字典 + item_id.split("_")  → ids.CATEGORY_ZH / ids.category_of()
      item_id.rsplit("__",1)[1]           → ids.variant_of()
      LAB / LABEL_SPACE                   → labels.V2ZH（含 CANNOT_ASSESS，本脚本即该口径，第 8 组）
      逐行 json.dumps 写出                → io.write_jsonl（非原子，与原实现一致）
      json.dumps + write_text（两个报告） → io.atomic_write_json(indent=1)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import ids, io as libio, labels as liblabels        # noqa: E402
REPO = ROOT
F_776 = REPO / "results/human/rubric_sensitivity_776_final.jsonl"
F_100 = REPO / "data/human_labels/trial100.jsonl"
F_ITEMS = REPO / "data/items.jsonl"
F_RUBRICS = REPO / "data/rubrics.jsonl"
F_MUTATIONS = REPO / "data/mutations.jsonl"
OUT = REPO / "results/human/rubric_sensitivity_876_final.jsonl"
OUT_REPORT = REPO / "results/human/876_merge_report.json"
OUT_FAIL = REPO / "results/human/876_merge_failures.json"

CATEGORY = ids.CATEGORY_ZH        # 原本地字典 → ids.CATEGORY_ZH（内容逐键相同）
LAB = liblabels.V2ZH              # 原 {"MET":"满足",...} → labels.V2ZH（DIVERGENCE 第 8 组，本脚本即该三键口径）
LABEL_SPACE = set(LAB.values())
MUTS = ["base", "M1", "M2", "M3", "M4", "M5"]
KEYS = ["item_id", "category", "criterion", "mutation", "variant", "final_label",
        "n_agree", "unanimous", "annotations", "qc_verdict", "batch", "task_id"]
ANN_KEYS = ["判定", "置信度", "备注"]
TRIAL_BATCH = 0


def read_jsonl(p: Path) -> list[dict]:
    """原本地实现 → io.read_jsonl（默认 on_error="raise"，坏行必须炸，与原实现同口径）。"""
    return libio.read_jsonl(p)


# ------------------------------------------------------------------ 元数据
def load_meta() -> tuple[dict, dict]:
    """items: item_id → 元数据；crit_text: criterion_id → 判据原文。

    原两段本地装载 → io.load_items(add_strength=False) + io.load_criterion_text。
    """
    items = libio.load_items(F_ITEMS, add_strength=False)
    crit_text = libio.load_criterion_text(F_RUBRICS, F_MUTATIONS)
    return items, crit_text


def derive(item_id: str, items: dict, crit_text: dict) -> dict:
    """按归一规则 2–5 从元数据推导 category / criterion / mutation / variant。

    原 CATEGORY[item_id.split("_")[1]] → ids.category_of()；
    原 item_id.rsplit("__",1)[1]       → ids.variant_of()。
    """
    it = items[item_id]
    vt = it["variant_type"]
    return {"category": ids.category_of(item_id),
            "criterion": crit_text[it["criterion_id"]],
            "mutation": "base" if vt == "gold" else vt,
            "variant": ids.variant_of(item_id)}


# -------------------------------------------------- 归一规则自检（在 776 上）
def selfcheck_rules(rows776: list[dict], items: dict, crit_text: dict) -> list[dict]:
    """用归一规则重建 776 的推导字段，与定版逐条比对。不一致即规则有歧义。"""
    bad = []
    for r in rows776:
        d = derive(r["item_id"], items, crit_text)
        for k, v in d.items():
            if str(r[k]).strip() != str(v).strip():
                bad.append({"item_id": r["item_id"], "field": k,
                            "定版": r[k], "规则重建": v})
    return bad


# ------------------------------------------------------------ trial-100 归一
def normalize_trial(r: dict, items: dict, crit_text: dict) -> dict:
    anns, qcs = [], []
    for a in r["annotations"]:
        anns.append({"判定": LAB[a["label"]], "置信度": a.get("confidence"),
                     "备注": a.get("note", "") or ""})
        qcs.append(a.get("qc_verdict"))
    qc = None if all(q is None for q in qcs) else qcs
    d = derive(r["item_id"], items, crit_text)
    out = {"item_id": r["item_id"], "category": d["category"], "criterion": d["criterion"],
           "mutation": d["mutation"], "variant": d["variant"],
           "final_label": LAB[r["majority_label"]], "n_agree": int(r["majority_size"]),
           "unanimous": bool(r["unanimous"]), "annotations": anns, "qc_verdict": qc,
           "batch": TRIAL_BATCH, "task_id": None}
    return {k: out[k] for k in KEYS}


# ------------------------------------------------------------------- 校验
def validate(rows: list[dict], ids776: set[str], ids100: set[str],
             items: dict) -> dict[str, list]:
    fail: dict[str, list] = defaultdict(list)

    # C1 唯一键计数（不用行数）+ 两批零重叠
    cnt = Counter(r["item_id"] for r in rows)
    for iid, c in cnt.items():
        if c > 1:
            fail["C1_duplicate_item_id"].append({"item_id": iid, "n": c})
    for iid in sorted(ids776 & ids100):
        fail["C1_batch_overlap"].append({"item_id": iid})

    for r in rows:
        iid = r["item_id"]
        # C2 5 份标注 + 多数票自洽
        anns = r["annotations"]
        if len(anns) != 5:
            fail["C2_not_5_annotations"].append({"item_id": iid, "n": len(anns)})
            continue
        vote = Counter(a["判定"] for a in anns)
        top_lab, top_n = vote.most_common(1)[0]
        if r["n_agree"] != top_n:
            fail["C2_n_agree_mismatch"].append(
                {"item_id": iid, "n_agree": r["n_agree"], "多数派票数": top_n})
        if r["final_label"] != top_lab and top_n > 5 - top_n:
            fail["C2_final_label_mismatch"].append(
                {"item_id": iid, "final_label": r["final_label"], "多数派": top_lab})
        if bool(r["unanimous"]) != (top_n == 5):
            fail["C2_unanimous_mismatch"].append({"item_id": iid})
        # C3 label 空间
        if r["final_label"] not in LABEL_SPACE:
            fail["C3_bad_final_label"].append({"item_id": iid, "值": r["final_label"]})
        for a in anns:
            if a["判定"] not in LABEL_SPACE:
                fail["C3_bad_annotation_label"].append({"item_id": iid, "值": a["判定"]})
        # C4 元数据命中 + 自洽
        it = items.get(iid)
        if it is None:
            fail["C4_missing_in_items"].append({"item_id": iid})
        else:
            want = "base" if it["variant_type"] == "gold" else it["variant_type"]
            if r["mutation"] != want:
                fail["C4_mutation_mismatch"].append(
                    {"item_id": iid, "文件": r["mutation"], "items.jsonl": want})
            if r["variant"] != ids.variant_of(iid):      # 原 iid.rsplit("__",1)[1] → ids.variant_of
                fail["C4_variant_mismatch"].append({"item_id": iid, "文件": r["variant"]})
        # C5 判据文本非空
        if not (r["criterion"] or "").strip():
            fail["C5_empty_criterion"].append({"item_id": iid})
        # C6 schema 一致（键集合 + 键序）
        if list(r.keys()) != KEYS:
            fail["C6_schema_mismatch"].append({"item_id": iid, "keys": list(r.keys())})
        for a in anns:
            if list(a.keys()) != ANN_KEYS:
                fail["C6_annotation_schema_mismatch"].append(
                    {"item_id": iid, "keys": list(a.keys())})
    return dict(fail)


# ------------------------------------------------------------------ 统计
def describe(ids: set[str], items: dict) -> dict:
    return {"n_item": len(ids),
            "n_task_真": len({items[i]["task_id"] for i in ids if i in items}),
            "n_family": len({items[i]["family_id"] for i in ids if i in items}),
            "n_response": len({items[i]["response_id"] for i in ids if i in items}),
            "n_criterion": len({items[i]["criterion_id"] for i in ids if i in items})}


def main() -> None:
    items, crit_text = load_meta()
    rows776 = read_jsonl(F_776)
    rows100 = read_jsonl(F_100)
    ids776 = {r["item_id"] for r in rows776}
    ids100 = {r["item_id"] for r in rows100}
    print(f"[读入] 776 文件 {len(rows776)} 行 / {len(ids776)} 唯一 item_id；"
          f"trial-100 文件 {len(rows100)} 行 / {len(ids100)} 唯一 item_id")

    # 归一规则自检
    bad_rules = selfcheck_rules(rows776, items, crit_text)
    print(f"[自检] 用归一规则重建 776 的 category/criterion/mutation/variant："
          f"不一致 {len(bad_rules)} 处" + ("（规则无歧义）" if not bad_rules else " ⚠"))

    # 合并：776 定版原样搬运（C7 保证），trial-100 归一后追加
    merged = [{k: r[k] for k in KEYS} for r in rows776]
    c7 = [{"item_id": r["item_id"], "keys": list(r.keys())}
          for r in rows776 if list(r.keys()) != KEYS]
    merged += [normalize_trial(r, items, crit_text) for r in rows100]
    merged.sort(key=lambda r: r["item_id"])

    fail = validate(merged, ids776, ids100, items)
    if bad_rules:
        fail["C0_rule_selfcheck"] = bad_rules
    if c7:
        fail["C7_776_key_order_changed"] = c7
    orig = {r["item_id"]: r for r in rows776}
    for r in merged:
        if r["item_id"] in orig and json.dumps(r, ensure_ascii=False, sort_keys=True) != \
                json.dumps({k: orig[r["item_id"]][k] for k in KEYS},
                           ensure_ascii=False, sort_keys=True):
            fail.setdefault("C7_776_row_changed", []).append({"item_id": r["item_id"]})

    ids = {r["item_id"] for r in merged}
    print(f"[校验] C1 唯一 item_id {len(ids)}（合并行数 {len(merged)}）；"
          f"两批重叠 {len(ids776 & ids100)}")
    for name in ["C2_not_5_annotations", "C2_n_agree_mismatch", "C2_final_label_mismatch",
                 "C2_unanimous_mismatch", "C3_bad_final_label", "C3_bad_annotation_label",
                 "C4_missing_in_items", "C4_mutation_mismatch", "C4_variant_mismatch",
                 "C5_empty_criterion", "C6_schema_mismatch",
                 "C6_annotation_schema_mismatch", "C7_776_row_changed"]:
        print(f"       {name}: {len(fail.get(name, []))}")

    n_ann = sum(len(r["annotations"]) for r in merged)
    dist_mut = Counter(r["mutation"] for r in merged)
    dist_var = Counter(r["variant"] for r in merged)
    dist_na = Counter(r["n_agree"] for r in merged)
    dist_lab = Counter(r["final_label"] for r in merged)
    dist_ann = Counter(a["判定"] for r in merged for a in r["annotations"])
    dist_cat = Counter(r["category"] for r in merged)
    dist_batch = Counter(r["batch"] for r in merged)

    print(f"[分布] 标注总条数 {n_ann}（{len(merged)} × 5）")
    print("       mutation：" + "，".join(f"{m} {dist_mut.get(m, 0)}" for m in MUTS))
    print("       variant：" + "，".join(f"{k} {v}" for k, v in sorted(dist_var.items())))
    print("       mutation × variant：" + "，".join(
        f"{m}/{v} {sum(1 for r in merged if r['mutation'] == m and r['variant'] == v)}"
        for m in MUTS for v in ["strong", "weak"]))
    print("       n_agree：" + "，".join(f"{k}/5 {dist_na[k]}" for k in sorted(dist_na, reverse=True)))
    print("       final_label：" + "，".join(f"{k} {v}" for k, v in dist_lab.most_common()))
    print("       逐份判定：" + "，".join(f"{k} {v}" for k, v in dist_ann.most_common()))
    print("       category：" + "，".join(f"{k} {v}" for k, v in dist_cat.most_common()))
    print("       batch：" + "，".join(f"{k} {dist_batch[k]}" for k in sorted(dist_batch)))

    meta776, meta100, meta876 = (describe(ids776, items), describe(ids100, items),
                                 describe(ids, items))
    print(f"[join items.jsonl] 776：真 task {meta776['n_task_真']}、family {meta776['n_family']}、"
          f"response {meta776['n_response']}")
    print(f"                   +100：真 task {meta100['n_task_真']}、family {meta100['n_family']}、"
          f"response {meta100['n_response']}")
    print(f"                   876：真 task {meta876['n_task_真']}、family {meta876['n_family']}、"
          f"response {meta876['n_response']}、criterion {meta876['n_criterion']}")
    print(f"       两批真 task 重叠 {len({items[i]['task_id'] for i in ids776} & {items[i]['task_id'] for i in ids100})} 个"
          f"（故 cluster bootstrap 的簇数只从 {meta776['n_task_真']} 涨到 {meta876['n_task_真']}）")

    if fail:
        libio.atomic_write_json(OUT_FAIL, fail, indent=1)   # 原 write_text(json.dumps(...,indent=1)) → io.atomic_write_json
        print(f"\n[失败] 校验未通过，清单已写入 {OUT_FAIL}")
        for k, v in fail.items():
            print(f"        {k}: {len(v)} 条")
        sys.exit(1)
    if OUT_FAIL.exists():
        OUT_FAIL.unlink()

    libio.write_jsonl(OUT, merged)      # 原 open("w") 逐行 json.dumps → io.write_jsonl（非原子，字节一致）

    report = {
        "撰写者": "develop agent", "时间": "2026-09-10 11:15",
        "script": "experiments/analysis/51_merge_876.py",
        "输入": {"776": str(F_776.relative_to(ROOT)), "trial100": str(F_100.relative_to(ROOT))},
        "输出": str(OUT.relative_to(ROOT)),
        "唯一键计数": {"776": len(ids776), "trial100": len(ids100),
                       "合并唯一 item_id": len(ids), "合并行数": len(merged),
                       "两批重叠": len(ids776 & ids100)},
        "校验": {"全部通过": True, "规则自检不一致数": len(bad_rules),
                 "标注总条数": n_ann},
        "分布": {"mutation": dict(dist_mut), "variant": dict(dist_var),
                 "n_agree": {str(k): v for k, v in sorted(dist_na.items(), reverse=True)},
                 "final_label": dict(dist_lab), "逐份判定": dict(dist_ann),
                 "category": dict(dist_cat),
                 "batch": {str(k): v for k, v in sorted(dist_batch.items())}},
        "join_items": {"776": meta776, "trial100": meta100, "876": meta876},
        "归一说明": ("trial-100 的 annotator_id 未进入合并文件（776 定版无此字段）；"
                     "trial-100 无平台 task_id，填 None —— 下游真 task 一律 join "
                     "items.jsonl，不读该字段。"),
    }
    libio.atomic_write_json(OUT_REPORT, report, indent=1)   # 原 write_text(json.dumps(...,indent=1)) → io.atomic_write_json
    print(f"\n[产出] {OUT}（{len(merged)} 行 / {len(ids)} 唯一 item_id）")
    print(f"[产出] {OUT_REPORT}")


if __name__ == "__main__":
    main()
