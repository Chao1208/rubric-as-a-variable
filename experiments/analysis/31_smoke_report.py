#!/usr/bin/env python3
"""冒烟报告：judge（results/judge/*）vs 人工（human_labels/trial100.jsonl）首张对比表 + 成本外推。

输出 results/judge/smoke_report.md 并打印到 stdout。
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
RES = REPO / "results/judge"
HUMAN = REPO / "data/human_labels/trial100.jsonl"
ITEMS_META = REPO / "data/items.jsonl"
OUT = RES / "smoke_report.md"

# 全量网格规模（成本外推用）
FULL_ITEMS = 8762
FULL_K_MAIN = 12  # k=1 + k=3 + k=8


def main() -> None:
    human = {json.loads(l)["item_id"]: json.loads(l) for l in open(HUMAN, encoding="utf-8")}
    vt = {}
    for l in open(ITEMS_META, encoding="utf-8"):
        d = json.loads(l)
        vt[d["item_id"]] = d["variant_type"]

    lines = ["# Judge 冒烟报告（trial_100 × 网格 v1，k=1, temp=0）", ""]
    rows = []
    per_model_by_vt: dict[str, dict] = {}
    for d in sorted(RES.iterdir()):
        f = d / "results.jsonl"
        if not f.is_file():
            continue
        recs = {}
        for l in f.read_text().splitlines():
            r = json.loads(l)
            recs[r["item_id"]] = r  # 唯一键去重（同 item 取最后一条）
        n = len(recs)
        st = Counter(r["status"] for r in recs.values())
        ok = [r for r in recs.values() if r["status"] == "ok"]
        agree = agree_unan = n_unan = n_human = ca = 0
        by_vt: dict[str, list] = defaultdict(list)
        for r in ok:
            h = human.get(r["item_id"])
            if not h:
                continue
            hit = r["verdict"] == h["majority_label"]
            n_human += 1
            agree += hit
            if r["verdict"] == "CANNOT_ASSESS":
                ca += 1
            if h["unanimous"]:
                n_unan += 1
                agree_unan += hit
            by_vt[vt.get(r["item_id"], "?")].append(hit)
        lat = sorted(r["latency_ms"] for r in recs.values())
        ctoks = [r["usage"]["completion_tokens"] for r in recs.values()
                 if r.get("usage") and r["usage"].get("completion_tokens")]
        model = next(iter(recs.values()))["model"]
        per_model_by_vt[model] = {k: (sum(v), len(v)) for k, v in by_vt.items()}
        rows.append({
            "model": model, "n": n, "ok": st.get("ok", 0), "invalid": st.get("invalid", 0),
            "refused": st.get("refused", 0), "error": st.get("error", 0),
            # 一致率的分母只能是有人工标注的题（全量跑完后 recs 含 8,762 题，
            # 用 len(ok) 当分母会把 100 题的一致率算成 1%）
            "acc_all": agree / n_human if n_human else 0,
            "acc_unan": agree_unan / n_unan if n_unan else 0,
            "cannot_assess": ca,
            "p50_ms": lat[len(lat) // 2] if lat else 0,
            "mean_ctok": sum(ctoks) / len(ctoks) if ctoks else None,
        })

    rows.sort(key=lambda r: -r["acc_unan"])
    lines.append("## 模型 × 与人类多数票一致率")
    lines.append("")
    lines.append("| 模型 | 完成 | invalid/refused/error | 一致率(全100) | 一致率(78全票题) | CA数 | p50延迟s | 均出token |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        mt = f"{r['mean_ctok']:.0f}" if r["mean_ctok"] else "-"
        lines.append(f"| {r['model']} | {r['ok']}/{r['n']} | {r['invalid']}/{r['refused']}/{r['error']} "
                     f"| {r['acc_all']:.1%} | {r['acc_unan']:.1%} | {r['cannot_assess']} "
                     f"| {r['p50_ms']/1000:.1f} | {mt} |")

    lines.append("")
    lines.append("## 模型 × variant_type 一致率（n 很小，仅看方向）")
    lines.append("")
    vts = ["gold", "M1", "M2", "M3", "M4", "M5"]
    lines.append("| 模型 | " + " | ".join(vts) + " |")
    lines.append("|---|" + "---|" * len(vts))
    for r in rows:
        cells = []
        for v in vts:
            hit_n = per_model_by_vt[r["model"]].get(v)
            cells.append(f"{hit_n[0]}/{hit_n[1]}" if hit_n else "-")
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")

    # 成本外推：主配置 全量 items × (k=1+3+8) × 10 模型
    total_calls = FULL_ITEMS * FULL_K_MAIN * len(rows)
    mean_lat = sum(r["p50_ms"] for r in rows) / len(rows) / 1000 if rows else 0
    lines.append("")
    lines.append("## 全量外推（逐条-CoT 主配置）")
    lines.append("")
    lines.append(f"- 全量 items {FULL_ITEMS} × k(1+3+8)={FULL_K_MAIN} × {len(rows)} 模型 = **{total_calls:,} 次调用**")
    lines.append(f"- 冒烟平均 p50 延迟 {mean_lat:.1f}s；每模型并发 6 → 单模型全量约 "
                 f"{FULL_ITEMS * FULL_K_MAIN * mean_lat / 6 / 3600:.1f} 小时（各模型并行）")
    ctok_all = [r["mean_ctok"] for r in rows if r["mean_ctok"]]
    if ctok_all:
        mean_ctok = sum(ctok_all) / len(ctok_all)
        lines.append(f"- 平均输出 token {mean_ctok:.0f}/次 → 全量输出 ≈ {total_calls * mean_ctok / 1e9:.2f}B tokens"
                     f"（输入未计，约为输出的 2–4 倍）")

    text = "\n".join(lines)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
