#!/usr/bin/env python3
"""把 M0 同义改写（`data/mutations_m0.jsonl`）展开成可直接喂 runner 的 judge item。

口径（与 `data/noisefloor_items.jsonl` 的 gold 项严格对齐，这是全脚本的唯一目的）
--------------------------------------------------------------------------
M0 是"语义等价改写、不违反任何一条设计原则"的对照臂，用来把净敏感性的地板从
**重测**（`D_self`，同一 criterion 重复判定）换成**同义改写**：

    净效应(Mk) = D_cross(gold→Mk) − D_cross(gold→M0)

要让这个减法成立，M0 项必须与 gold 项**共用同一批 response**：
对 noisefloor 里每个 gold item `<criterion_id>__<variant>`，
生成 `<criterion_id>_M0__<variant>`，**query / response / category 逐字节照抄**，
只把 `criterion` 换成 M0 改写文本。response 换了，D_cross 就不可比。

规模：261 条 M0 criterion（覆盖 271 条 gold 的 96.3%），其中 21 条在 noisefloor 里
带 2 个 response（strong + weak），故展开为 **282 个 item**。

未覆盖的 10 条 gold criterion（主体为引语 / 数值 / 公式，同义改写与"保留事实锚点"
自相矛盾）**正式排除**，见 `openspec/changes/m0-paraphrase-control-arm/proposal.md`；
地板因此估自 261 条子集，这一点须写进论文局限。

自检（任一条不过就退出码 1，不写文件）
------------------------------------
1. 每个 M0 item 的 query / response / category 与其 gold 对应项**逐字节相同**
2. criterion 文本与 gold **不同**（否则不是改写）
3. item_id 唯一，且 `ids.variant_type_of` → `M0`、`ids.family_id_of` → gold criterion_id
4. M0 的 criterion_id 全部命中 noisefloor 的 gold criterion（261/261）
5. 输出行数 == 各 M0 criterion 在 noisefloor gold 里的 item 数之和

用法
----
    .venv/bin/python experiments/data_construction/50_expand_m0_items.py

撰写者：主agent　时间：2026-09-11 09:40
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from lib import ids as libids   # noqa: E402  （lib 在 repo 根，须先插 sys.path）
from lib import io as libio     # noqa: E402

NF = REPO / "data/noisefloor_items.jsonl"
M0 = REPO / "data/mutations_m0.jsonl"
OUT = REPO / "data/m0_items.jsonl"
REPORT = REPO / "data/m0_items_report.json"

# runner 只读这 5 个字段，键序与 noisefloor_items.jsonl 一致
FIELDS = ("item_id", "query", "response", "criterion", "category")


def main() -> int:
    nf = libio.read_jsonl(NF)
    m0 = libio.read_jsonl(M0)

    # gold 项按 criterion_id 归组（一个 criterion 可有 1–2 个 response）
    gold: dict[str, list[dict]] = defaultdict(list)
    for r in nf:
        if libids.variant_type_of(r["item_id"]) == "gold":
            gold[libids.criterion_id_of(r["item_id"])].append(r)

    miss = [r["criterion_id"] for r in m0 if r["criterion_id"] not in gold]
    if miss:
        print(f"✗ {len(miss)} 条 M0 的 criterion_id 不在 noisefloor gold 里：{miss[:5]}")
        return 1

    out, bad = [], []
    for mut in m0:
        for g in gold[mut["criterion_id"]]:
            variant = libids.variant_of(g["item_id"])
            iid = f"{mut['mutation_id']}__{variant}"
            if mut["text"].strip() == g["criterion"].strip():
                bad.append(f"{iid}: 改写文本与 gold 相同")
            if libids.variant_type_of(iid) != "M0":
                bad.append(f"{iid}: variant_type 解析为 {libids.variant_type_of(iid)}，非 M0")
            if libids.family_id_of(iid) != mut["criterion_id"]:
                bad.append(f"{iid}: family_id 解析为 {libids.family_id_of(iid)}，"
                           f"应为 {mut['criterion_id']}")
            out.append({"item_id": iid, "query": g["query"], "response": g["response"],
                        "criterion": mut["text"], "category": g["category"]})

    dup = [k for k, v in Counter(r["item_id"] for r in out).items() if v > 1]
    if dup:
        bad.append(f"item_id 重复 {len(dup)} 个：{dup[:5]}")
    expect = sum(len(gold[r["criterion_id"]]) for r in m0)
    if len(out) != expect:
        bad.append(f"行数 {len(out)} != 预期 {expect}")
    if bad:
        print(f"✗ 自检失败 {len(bad)} 条：")
        for b in bad[:10]:
            print("   ", b)
        return 1
    if tuple(out[0]) != FIELDS:
        print(f"✗ 键序 {tuple(out[0])} 与 noisefloor_items.jsonl 的 {FIELDS} 不一致")
        return 1

    libio.write_jsonl(OUT, out, atomic=True)

    n2 = sum(1 for r in m0 if len(gold[r["criterion_id"]]) == 2)
    rep = dict(script="experiments/data_construction/50_expand_m0_items.py",
               author="主agent", generated_at=__import__("time").strftime("%Y-%m-%d %H:%M"),
               n_m0_criterion=len(m0), n_gold_criterion_in_noisefloor=len(gold),
               coverage=round(len(m0) / len(gold), 4),
               n_items=len(out), n_criterion_with_2_responses=n2,
               by_variant=dict(Counter(libids.variant_of(r["item_id"]) for r in out)),
               by_category=dict(Counter(r["category"] for r in out)),
               n_unique_response=len({r["response"] for r in out}),
               checks_passed=["query/response/category 照抄 gold", "改写文本 != gold",
                              "item_id 唯一", "variant_type→M0", "family_id→gold criterion_id",
                              "criterion_id 全部命中 noisefloor gold"])
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✓ {OUT.relative_to(REPO)}  {len(out)} item"
          f"（{len(m0)} criterion，其中 {n2} 条带 2 个 response）")
    print(f"  变体 {rep['by_variant']}")
    print(f"  类目 {rep['by_category']}")
    print(f"  唯一 response {rep['n_unique_response']}　覆盖 {rep['coverage']:.1%}")
    print(f"  报告 {REPORT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
