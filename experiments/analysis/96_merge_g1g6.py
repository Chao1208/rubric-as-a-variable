#!/usr/bin/env python3
"""正式批 G1–G<N> 真题合并为统一终标格式（F1.1 实验报告的数据口径；**不并入 876**）。

撰写者：develop agent（主 session 派发）　时间：2026-10-09 20:25

口径（照 `64_merge_876g1g4.py`，只把 876 换掉、组扩到 G6）
    · 输入为 53 的真题解析件，**批次列表不写死**：`lib.io.latest_batch_files()` 自动发现
      `data/human_labels/batch4k_g<k>_<日期>.jsonl`，每组取日期戳最新的一份
      （2026-10-09 时为 G1 20260915、G2 20260916、G3/G4 20260921、G5/G6 20261008）；
      `--groups G1,G2,...` 可显式指定。G7/G8 回收并经 53 解析落盘后直接重跑本脚本即可。
      探针已由 53 分离，不入合并文件。
    · 终标 = 5 人多数票，质检不改标注；逐行归一直接调 `64.normalize_g()`
      （它内部调 `labels.majority_vote(tie="sentinel")` / `n_agree` / `unanimous` 与 51 的 `derive()`），
      schema 与 876 / 876g1g4 定版逐键相同，下游 46 / 65 可直接 `--human` 消费。
    · **终标非二值的题不入合并文件**（三向分裂无严格多数 → majority_vote 落 CANNOT_ASSESS），
      逐条列在合并报告的 `无严格多数剔除` 并计数。
    · batch = 100 + 组号（G1→101 … G6→106），与 64 一致。
    · annotator / slot 不入库（真名只在 53 的解析件里）；近重复对只记槽位下标与 r。

校验（任一失败 → 失败清单落盘 + exit 1）
    C1–C6  `51.validate()`（唯一键、G1–G4 与 G5–G6 零重叠、5 份标注、多数票自洽、label 空间、
           items.jsonl 命中、判据非空、schema 键序）
    C1b    六组两两零重叠（唯一键）
    C7     G1–G4 部分与论文当前所用的 876+G1–G4 口径（`rubric_sensitivity_876g1g4_final.jsonl`
           batch 101–104）逐条相等
    C9     真题与各组探针清单零交集（G5/G6 的探针按 v2 分配，53 已分离；此处只核 manifest 清单）
    C11    近重复塌缩项（G1–G4）与 64 合并报告逐组的真题清单一致

D  近重复双计权项（`60_dup_slot_ablation.py` 的判据，函数直接 import）：
   每组在 53 真题解析件的全覆盖矩阵上（`59.label_matrix`）取逐对 Pearson 最高的一对，
   r > 0.85 即为近重复；3:2 且该对同在多数侧的项 = "3 票里 2 票实为同一人"，从
   excl-dup 敏感性口径剔除。64 在含探针的 xlsx 矩阵上算对，真题塌缩项按 C11 交叉核对。

输出（<tag> = `tag_of()`：从 G1 起连续为 g1g<最大组号>，如 g1g6；有缺组时为显式段列表，
     如 G7 未回、G8 先回 → g1-6_8；新 tag 不覆盖旧件，已存在则拒绝重跑）
    results/human/rubric_sensitivity_<tag>_final.jsonl            合并终标（主口径）
    results/human/rubric_sensitivity_<tag>_excl-dup_final.jsonl   去近重复双计权项的敏感性口径
    results/human/<tag>_merge_report.json                         合并报告
    results/human/<tag>_merge_failures.json                       （仅校验失败时写）

必须在工作区根目录运行（60 / 59 用相对路径）：
    .venv/bin/python experiments/analysis/96_merge_g1g6.py [--groups G1,...,G6]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import grid as libgrid, ids as libids, io as libio, labels as lib  # noqa: E402

F_PAPER = REPO / "results/human/rubric_sensitivity_876g1g4_final.jsonl"   # 论文当前所用口径
F_PAPER_REPORT = REPO / "results/human/876g1g4_merge_report.json"
HUMAN_D = REPO / "results/human"
LABEL_D = REPO / "data/human_labels"
OLD = ["G1", "G2", "G3", "G4"]          # 已进论文当前口径的四组（C7 / C11 只核这四组）
PANEL = "v1.2"


def _runs(groups) -> list:
    """组号压成连续段：[1..6, 8] → [(1, 6), (8, 8)]。"""
    ns, out = sorted(int(g[1:]) for g in groups), []
    for n in ns:
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def tag_of(groups) -> str:
    """输出文件名的批次后缀（97 也用它定位合并件）。

    从 G1 起连续 → `g1g<最大组号>`（与既有 g1g6 件同名，向后兼容）；
    有缺组 → 显式段列表 `g1-6_8`（2026-10-10：G7 未回、G8 先回，避免把缺 G7 的集合误称 g1g8）。"""
    r = _runs(groups)
    if len(r) == 1 and r[0][0] == 1:
        return f"g1g{r[0][1]}"
    return "g" + "_".join(f"{a}-{b}" if a != b else f"{a}" for a, b in r)


def span_name(groups) -> str:
    """人读的批次名：G1–G6、G1–G6+G8、G5–G6+G8。"""
    return "+".join(f"G{a}–G{b}" if a != b else f"G{a}" for a, b in _runs(groups))


def out_paths(tag: str) -> dict:
    return {"main": HUMAN_D / f"rubric_sensitivity_{tag}_final.jsonl",
            "dedup": HUMAN_D / f"rubric_sensitivity_{tag}_excl-dup_final.jsonl",
            "report": HUMAN_D / f"{tag}_merge_report.json",
            "fail": HUMAN_D / f"{tag}_merge_failures.json"}


def load_module(name: str, rel: str):
    """importlib 加载数字开头的脚本（main() 均有 __main__ 守卫，不会写盘）。"""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dup_collapse(graw: dict, m59, m60, GROUPS: list) -> dict:
    """每组 → {top_pair_slots, r, n_disagree, n_full_coverage, is_dup, collapse_ids}。

    矩阵来自 53 真题解析件（真名只在内存里作行键，产出只留槽位下标）。"""
    out = {}
    for g in GROUPS:
        anns, full, X, _ = m59.label_matrix(graw[g])
        i, j, r, n_dis = m60.dup_pairs(anns, X)[0]
        rec = {"top_pair_slots": [i, j], "r": round(r, 4), "n_disagree": n_dis,
               "n_full_coverage": len(full), "is_dup": r > m60.DUP_THRESHOLD, "collapse_ids": []}
        if rec["is_dup"]:
            units = [tuple(X[:, t]) for t in range(X.shape[1])]
            rec["collapse_ids"] = sorted(full[t] for t in m60.collapse_items(units, len(anns), (i, j)))
        out[g] = rec
    return out


def panel_coverage(ids: set, group_of: dict) -> dict:
    """v1.2 面板 9 个 judge 在主网格上对合并口径的可用判定（status=ok 且 MET/UNMET）。零 API。"""
    per, usable = {}, {}
    for m in libgrid.panel(PANEL):
        p = REPO / "results/judge" / libids.model_slug(m) / "results.jsonl"
        v = libio.load_judge_verdicts(p, keep=ids, on_error="skip", drop_ca=True)
        usable[m] = set(v)
        per[m] = {"可用判定": len(v), "缺口": len(ids) - len(v),
                  "按组": dict(sorted(Counter(group_of[i] for i in v).items()))}
    inter = set.intersection(*usable.values())
    return {"面板": PANEL, "逐模型": per, "9 judge 交集": len(inter),
            "交集_按组": dict(sorted(Counter(group_of[i] for i in inter).items()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="", help="逗号分隔，如 G1,G2,G3；缺省 = 自动发现全部组")
    a = ap.parse_args()
    t0 = time.time()
    files = libio.latest_batch_files(LABEL_D, [g for g in a.groups.split(",") if g] or None)
    GROUPS = list(files)
    if GROUPS[:4] != OLD or len(set(GROUPS)) != len(GROUPS):
        sys.exit(f"[错误] 组须含 G1–G4 且不重复，得到 {GROUPS}")
    NEW = GROUPS[4:]
    TAG = tag_of(GROUPS)
    P = out_paths(TAG)
    if P["main"].exists() or P["report"].exists():
        sys.exit(f"[错误] {P['main'].name} / {P['report'].name} 已存在，不覆盖已有产出")
    OUT, OUT_DEDUP, OUT_REPORT, OUT_FAIL = P["main"], P["dedup"], P["report"], P["fail"]
    m51 = load_module("p51", "experiments/analysis/51_merge_876.py")
    m53 = load_module("p53", "experiments/analysis/53_parse_batch4k.py")
    m64 = load_module("p64", "experiments/analysis/64_merge_876g1g4.py")
    m60 = load_module("p60", "experiments/analysis/60_dup_slot_ablation.py")
    m59 = m60.load_m59()
    items, crit_text = m51.load_meta()

    # ---------------------------------------------------------------- 读入
    graw = {g: libio.read_jsonl(files[g]) for g in GROUPS}
    SG = {g: {r["item_id"] for r in graw[g]} for g in GROUPS}
    man = json.loads(m53.MANIFEST.read_text(encoding="utf-8"))["batch4k_20260907"]["groups"]
    QC = {g: set(man[int(g[1:]) - 1].get("qc_items") or []) for g in GROUPS}
    print(f"[批次] 自动发现 {GROUPS} → tag {TAG}")
    for g in GROUPS:
        print(f"[读入] {g}：{len(graw[g])} 行 / {len(SG[g])} 唯一 item_id　{files[g].name}")

    # ------------------------------------------------------------ 归一
    norm, not5, dup_rows = {}, [], []
    for g in GROUPS:
        for r in graw[g]:
            n = m64.normalize_g(r, g, items, crit_text, m51)
            if len(n["annotations"]) != 5:
                not5.append(r["item_id"])
            if r["item_id"] in norm:
                dup_rows.append(r["item_id"])
            norm[r["item_id"]] = (g, n)
    no_major = [{"item_id": i, "group": g, "逐份判定": [a["判定"] for a in n["annotations"]],
                 "n_agree": n["n_agree"], "多数票": n["final_label"]}
                for i, (g, n) in sorted(norm.items())
                if n["final_label"] not in (lib.ZH_MET, lib.ZH_UNMET)]
    drop = {d["item_id"] for d in no_major}
    print(f"[归一] {len(norm)} 题；终标非二值剔除 {len(drop)} 题："
          f"{[(d['group'], d['item_id'], d['逐份判定']) for d in no_major]}")

    merged = sorted((n for i, (g, n) in norm.items() if i not in drop), key=lambda r: r["item_id"])
    ids = {r["item_id"] for r in merged}
    group_of = {r["item_id"]: f"G{r['batch'] - m64.BATCH_BASE}" for r in merged}

    # ------------------------------------------------------------ 校验
    S_old = set().union(*(SG[g] for g in OLD))
    S_new = set().union(*(SG[g] for g in NEW)) if NEW else set()
    fail = m51.validate(merged, S_old - drop, S_new - drop, items)       # C1–C6
    if dup_rows:
        fail["C1_dup_rows_in_input"] = [{"item_id": i} for i in dup_rows]
    if not5:
        fail["C2_not_5_annotations"] = [{"item_id": i} for i in not5]
    for a in GROUPS:                                                       # C1b
        for b in GROUPS:
            if a < b and SG[a] & SG[b]:
                fail.setdefault("C1b_group_overlap", []).append({"pair": f"{a}∩{b}", "n": len(SG[a] & SG[b])})
    paper = {r["item_id"]: r for r in libio.read_jsonl(F_PAPER) if r["batch"] > m64.BATCH_BASE}
    mine_old = {r["item_id"]: r for r in merged if group_of[r["item_id"]] in OLD}
    c7 = {"论文当前口径 G1–G4 行数": len(paper), "本次 G1–G4 行数": len(mine_old), "逐条不等": 0}
    if set(paper) != set(mine_old):                                        # C7
        fail.setdefault("C7_g1g4_idset", []).append(
            {"论文口径多": len(set(paper) - set(mine_old)), "本次多": len(set(mine_old) - set(paper))})
    for i, r in mine_old.items():
        if i in paper and json.dumps(r, ensure_ascii=False, sort_keys=True) != \
                json.dumps(paper[i], ensure_ascii=False, sort_keys=True):
            c7["逐条不等"] += 1
            fail.setdefault("C7_g1g4_row_changed", []).append({"item_id": i})
    for g in GROUPS:                                                       # C9
        if SG[g] & QC[g]:
            fail.setdefault("C9_probe_in_real", []).append({"group": g, "n": len(SG[g] & QC[g])})

    # ------------------------------------------------------------ D 近重复
    dup = dup_collapse(graw, m59, m60, GROUPS)
    paper_dup = json.loads(F_PAPER_REPORT.read_text(encoding="utf-8"))["近重复双计权项"]["逐组"]
    for g in OLD:                                                          # C11
        if sorted(dup[g]["collapse_ids"]) != sorted(paper_dup[g]["真题"]):
            fail.setdefault("C11_dup_collapse_mismatch", []).append(
                {"group": g, "本次": len(dup[g]["collapse_ids"]), "64": len(paper_dup[g]["真题"])})
    dup_ids = {i for rec in dup.values() for i in rec["collapse_ids"]}
    by_id = {r["item_id"]: r for r in merged}
    bad = [i for i in dup_ids if i not in by_id or by_id[i]["n_agree"] != 3]
    if bad:
        fail["D_collapse_not_3of5"] = [{"item_id": i} for i in sorted(bad)]

    print(f"[校验] 唯一 item_id {len(ids)}（行数 {len(merged)}）；六组两两交集 "
          f"{[len(SG[a] & SG[b]) for a in GROUPS for b in GROUPS if a < b]}；C7 {c7}")
    if fail:
        libio.atomic_write_json(OUT_FAIL, fail, indent=1)
        print(f"\n[失败] 校验未通过，清单已写入 {OUT_FAIL}")
        for k, v in fail.items():
            print(f"        {k}: {len(v)} 条")
        sys.exit(1)
    if OUT_FAIL.exists():
        OUT_FAIL.unlink()
    dedup = [r for r in merged if r["item_id"] not in dup_ids]
    print("[D] 近重复：" + "；".join(f"{g} r={rec['r']} {'是' if rec['is_dup'] else '否'}"
                                    f"（塌缩 {len(rec['collapse_ids'])}）" for g, rec in dup.items())
          + f" → excl-dup 剔除 {len(dup_ids)} 项")

    cov = panel_coverage(ids, group_of)
    print(f"[judge] v1.2 面板 9 judge 交集 {cov['9 judge 交集']}/{len(ids)}　{cov['交集_按组']}")

    # ------------------------------------------------------------ 落盘
    libio.write_jsonl(OUT, merged, atomic=True)
    libio.write_jsonl(OUT_DEDUP, dedup, atomic=True)

    def dist(rows, key):
        return {str(k): v for k, v in sorted(Counter(r[key] for r in rows).items(), key=lambda kv: str(kv[0]))}

    def nagree_block(rows):
        c, n = Counter(r["n_agree"] for r in rows), len(rows)
        return {f"{k}/5": {"n": c[k], "share": round(c[k] / n, 4)} for k in (5, 4, 3)}

    per_group = {}
    for g in GROUPS:
        rs = [r for r in merged if group_of[r["item_id"]] == g]
        per_group[g] = {"n_item": len(rs), "n_agree": nagree_block(rs), "mutation": dist(rs, "mutation"),
                        "final_label": dist(rs, "final_label"),
                        "join_items": m51.describe({r["item_id"] for r in rs}, items)}
    report = {
        "撰写者": "develop agent（主 session 派发）", "时间": time.strftime("%Y-%m-%d %H:%M"),
        "script": "experiments/analysis/96_merge_g1g6.py",
        "tag": TAG, "groups": GROUPS,
        "输入": {g: {"path": str(files[g].relative_to(ROOT)), "sha256_16": m64.sha16(files[g])}
                 for g in GROUPS},
        "输出": {"主口径": str(OUT.relative_to(ROOT)), "去重敏感性": str(OUT_DEDUP.relative_to(ROOT))},
        "唯一键计数": {**{g: len(SG[g]) for g in GROUPS}, "G1–G4": len(S_old),
                       (span_name(NEW) if NEW else "G5+"): len(S_new),
                       "并集(剔除前)": len(S_old | S_new),
                       "两两交集": {f"{a}∩{b}": len(SG[a] & SG[b]) for a in GROUPS for b in GROUPS if a < b},
                       "终标非二值剔除": len(drop), "合并唯一 item_id": len(ids), "合并行数": len(merged),
                       "去重敏感性口径唯一 item_id": len({r['item_id'] for r in dedup})},
        "无严格多数剔除": no_major,
        "合并口径分布": {"n_agree": nagree_block(merged), "mutation": dist(merged, "mutation"),
                         "variant": dist(merged, "variant"), "final_label": dist(merged, "final_label"),
                         "category": dist(merged, "category"), "batch": dist(merged, "batch"),
                         "标注总条数": sum(len(r["annotations"]) for r in merged),
                         "逐份判定": dict(Counter(a["判定"] for r in merged for a in r["annotations"])),
                         "join_items": m51.describe(ids, items)},
        "按组分布": per_group,
        "校验": {"全部通过": True, "C7_与论文当前876g1g4口径G1–G4部分": c7},
        "近重复双计权项": {
            "判据": "60_dup_slot_ablation.py：每组逐对 Pearson 最高的一对 r>0.85；3:2 且该对同在多数侧",
            "逐组": {g: {k: v for k, v in rec.items() if k != "collapse_ids"}
                     | {"真题塌缩项": rec["collapse_ids"]} for g, rec in dup.items()},
            "敏感性口径剔除数": len(dup_ids),
            "剔除项按突变": dict(Counter(by_id[i]["mutation"] for i in dup_ids))},
        "judge覆盖": cov,
        "runtime_sec": round(time.time() - t0, 1),
    }
    libio.atomic_write_json(OUT_REPORT, report, indent=1)
    print(f"\n[产出] {OUT}（{len(merged)} 行 / {len(ids)} 唯一 item_id）")
    print(f"[产出] {OUT_DEDUP}（{len(dedup)} 行）")
    print(f"[产出] {OUT_REPORT}")
    print("[分布] n_agree " + json.dumps(report["合并口径分布"]["n_agree"], ensure_ascii=False))
    print("       mutation " + json.dumps(report["合并口径分布"]["mutation"], ensure_ascii=False))


if __name__ == "__main__":
    main()
