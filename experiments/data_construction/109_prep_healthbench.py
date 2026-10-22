#!/usr/bin/env python3
"""F3.3 线 C · C1：HealthBench meta-eval 下载、结构核查、按任务分层抽样 → `data/hb_items.jsonl`。

撰写者：develop agent（线 C）　时间：2026-10-12 12:40

数据出处（官方公开源，https）
------------------------------
* 代码：`git@github.com:openai/simple-evals.git`（SSH 克隆，commit 号写进 provenance），MIT License。
  README 第 85 行："HealthBench ... reference: https://openai.com/index/healthbench, [MIT License]"。
* 数据：simple-evals 代码里写死的两份 Azure blob（`healthbench_meta_eval.py:20`、
  `healthbench_eval.py:36`），落盘 `data/external/healthbench/`：
    - `2025-05-07-06-14-12_oss_meta_eval.jsonl` —— 医师对 (共识判据, 回答) 的逐条二值判定；
    - `2025-05-07-06-14-12_oss_eval.jsonl`      —— 5,000 个对话及 rubric（取 theme 标签与 points）。
* 引用：Arora et al. 2025, "HealthBench: Evaluating Large Language Models Towards Improved
  Human Health", arXiv:2505.08775。

meta-eval 结构（本脚本核查并写进 `data/provenance/hb_prep_report.json`）
--------------------------------------------------------------------
一行 = (prompt_id, completion_id, rubric) 一个 (判据, 回答) 对；`binary_labels` 与
`anonymized_physician_ids` 等长，即该对有几位医师判定（实测 2–5 位，全部 ≥2）。
判据只有 **30 条不同文本**（34 个共识簇，3 组簇共用同一文本），均为 HealthBench 的
consensus criteria（eval 文件里 `level:cluster` 标签、points=5）。

抽样口径（写死）
----------------
1. 只留 n_physicians ≥ 2 的对（实测即全部）；
2. 每个任务（prompt_id）用种子抽 K_COMP=2 个回答，该回答在 meta-eval 里的全部判据保留
   （同一任务 × 判据下有 2 个回答，便于任务内对照）；
3. 分层变量 = 任务的 theme（eval 文件 `example_tags` 的 `theme:*`，7 层）；
   按层任务数比例分配任务名额（最大余数法），层内用种子抽任务，任务整簇入样；
4. 目标 N_TARGET=1,500 对；实际对数 ≈ 目标（不切开任务凑整）。种子 SEED=20261012。

用法：`.venv/bin/python experiments/data_construction/109_prep_healthbench.py`
（已下载则跳过下载；`--skip-download` 完全离线）
"""
import argparse
import ast
import json
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib import hb, io as libio  # noqa: E402

EXT = REPO / "data/external/healthbench"
CLONE = EXT / "_simple_evals_clone"
OUT = REPO / "data/hb_items.jsonl"
REPORT = REPO / "data/provenance/hb_prep_report.json"
SEED = 20261012
N_TARGET = 1500
K_COMP = 2


def theme_of(tags):
    th = [t.split(":", 1)[1] for t in tags if t.startswith("theme:")]
    if len(th) != 1:
        raise ValueError(f"theme 标签数 {len(th)} ≠ 1：{tags}")
    return th[0]


def git_head(path: Path) -> dict:
    try:
        out = subprocess.run(["git", "-C", str(path), "log", "-1", "--format=%H|%ci|%s"],
                             capture_output=True, text=True, check=True).stdout.strip()
        h, d, s = out.split("|", 2)
        return {"repo": "git@github.com:openai/simple-evals.git", "commit": h, "date": d,
                "subject": s}
    except Exception as e:                                           # noqa: BLE001
        return {"repo": "git@github.com:openai/simple-evals.git", "error": str(e)[:100]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    EXT.mkdir(parents=True, exist_ok=True)

    files = {}
    for k, f in hb.HB_FILES.items():
        p = EXT / f
        if a.skip_download:
            files[k] = {"url": f"{hb.HB_BASE}/{f}", "path": str(p.relative_to(REPO)),
                        "bytes": p.stat().st_size, "sha256": hb.sha256_file(p)}
        else:
            d = hb.download_ranged(f"{hb.HB_BASE}/{f}", p)
            d["path"] = str(p.relative_to(REPO))
            files[k] = d

    meta_raw = libio.read_jsonl(EXT / hb.HB_FILES["meta_eval"])
    ev = {e["prompt_id"]: e for e in libio.read_jsonl(EXT / hb.HB_FILES["eval"])}

    # ---------------- 结构核查 ----------------
    rows = [hb.normalize_meta_row(r) for r in meta_raw]
    keys = [r["pair_key"] for r in rows]
    assert len(set(keys)) == len(keys), "pair_key 不唯一"
    texts = sorted({r["rubric"] for r in rows})
    cid = {t: hb.consensus_criterion_id(t) for t in texts}
    assert len(set(cid.values())) == len(texts), "consensus_criterion_id 冲突"
    # points / axis 从 eval 文件按 (prompt_id, 判据文本) 对上
    pts, axis, n_miss = {}, {}, 0
    for r in rows:
        e = ev.get(r["prompt_id"])
        hit = [it for it in (e["rubrics"] if e else []) if it["criterion"] == r["rubric"]]
        if not hit:
            n_miss += 1
            continue
        pts[r["pair_key"]] = hit[0]["points"]
        axis[r["pair_key"]] = next((t.split(":", 1)[1] for t in hit[0]["tags"]
                                    if t.startswith("axis:")), None)
    assert n_miss == 0, f"{n_miss} 个对在 eval 文件里找不到对应判据"
    prompt_text = {}
    for r0 in meta_raw:                      # meta-eval 的 prompt 字段偶见为 str(list)
        p = r0["prompt"]
        prompt_text[r0["prompt_id"]] = p if isinstance(p, list) else ast.literal_eval(p)

    n_phys = Counter(r["n_physicians"] for r in rows)
    comps_per_prompt = Counter(len(v) for v in _group(rows, "prompt_id", "completion_id").values())
    crit_per_prompt = Counter(len(v) for v in _group(rows, "prompt_id", "rubric").values())
    clusters_per_text = {cid[t]: sorted({r["category"] for r in rows if r["rubric"] == t})
                         for t in texts}
    unanim = sum(len(set(r["physician_labels"])) == 1 for r in rows) / len(rows)
    pos = sum(sum(r["physician_labels"]) for r in rows) / sum(r["n_physicians"] for r in rows)
    structure = {
        "n_rows": len(meta_raw), "n_pairs_unique": len(set(keys)),
        "n_prompts": len({r["prompt_id"] for r in rows}),
        "n_completions": len({r["completion_id"] for r in rows}),
        "n_criterion_texts": len(texts), "n_clusters": len({r["category"] for r in rows}),
        "n_physicians_total": len({p for r in rows for p in r["physician_ids"]}),
        "n_physicians_per_pair": dict(sorted(n_phys.items())),
        "pairs_ge2_physicians": sum(v for k, v in n_phys.items() if k >= 2),
        "completions_per_prompt": dict(sorted(comps_per_prompt.items())),
        "criteria_per_prompt": dict(sorted(crit_per_prompt.items())),
        "points": dict(Counter(pts.values())),
        "physician_unanimous_rate": round(unanim, 4),
        "physician_pos_rate": round(pos, 4),
        "texts_shared_by_clusters": {k: v for k, v in clusters_per_text.items() if len(v) > 1},
        "eval_examples": len(ev),
        "meta_prompts_in_eval": len({r["prompt_id"] for r in rows} & set(ev)),
    }

    # ---------------- 抽样 ----------------
    for r in rows:
        r["theme"] = theme_of(ev[r["prompt_id"]]["example_tags"])
    pool = [r for r in rows if r["n_physicians"] >= 2]
    pool = hb.pick_completions(pool, K_COMP, SEED)
    picked = hb.stratified_task_sample(pool, n_target=N_TARGET, seed=SEED,
                                       stratum=lambda r: r["theme"])

    comp_text = {r["completion_id"]: r["completion"] for r in meta_raw}
    out = []
    for r in picked:
        out.append({
            "pair_key": r["pair_key"],
            "task_id": r["prompt_id"], "completion_id": r["completion_id"],
            "criterion_id": cid[r["rubric"]], "cluster": r["category"],
            "theme": r["theme"], "axis": axis[r["pair_key"]], "points": pts[r["pair_key"]],
            "rubric": r["rubric"],
            "prompt": prompt_text[r["prompt_id"]], "completion": comp_text[r["completion_id"]],
            "n_physicians": r["n_physicians"], "physician_labels": r["physician_labels"],
            "physician_ids": r["physician_ids"],
            "physician_pos_rate": r["physician_pos_rate"],
            "sample_seed": SEED,
        })
    libio.write_jsonl(OUT, out, atomic=True)

    th_pool = Counter(theme_of(ev[p]["example_tags"]) for p in {r["prompt_id"] for r in rows})
    th_pick = Counter(r["theme"] for r in {r["task_id"]: r for r in out}.values())
    sample = {
        "seed": SEED, "n_target": N_TARGET, "k_completions_per_task": K_COMP,
        "stratum": "theme", "n_pairs": len({r["pair_key"] for r in out}),
        "n_tasks": len({r["task_id"] for r in out}),
        "n_completions": len({r["completion_id"] for r in out}),
        "n_criterion_texts": len({r["criterion_id"] for r in out}),
        "n_task_criterion_units": len({(r["task_id"], r["criterion_id"]) for r in out}),
        "n_physician_labels": sum(r["n_physicians"] for r in out),
        "n_physicians_per_pair": dict(sorted(Counter(r["n_physicians"] for r in out).items())),
        "min_physicians": min(r["n_physicians"] for r in out),
        "theme_tasks_pool": dict(sorted(th_pool.items())),
        "theme_tasks_sample": dict(sorted(th_pick.items())),
        "pairs_per_criterion": dict(sorted(Counter(r["criterion_id"] for r in out).items())),
        "physician_pos_rate": round(sum(sum(r["physician_labels"]) for r in out)
                                    / sum(r["n_physicians"] for r in out), 4),
        "physician_unanimous_rate": round(sum(len(set(r["physician_labels"])) == 1
                                              for r in out) / len(out), 4),
        "conv_chars_median": int(statistics.median(
            len(hb.render_conversation(r["prompt"], r["completion"])) for r in out)),
    }
    criteria = [{"criterion_id": cid[t], "text": t, "n_words": len(t.split()),
                 "clusters": clusters_per_text[cid[t]],
                 "applicable_ops": ["M0"] + hb.applicable_ops_en(t),
                 "n_pairs_meta": sum(1 for r in rows if r["rubric"] == t),
                 "n_pairs_sample": sample["pairs_per_criterion"].get(cid[t], 0)}
                for t in texts]
    libio.write_jsonl(REPO / "data/hb_criteria.jsonl", criteria, atomic=True)

    report = {
        "written_by": "develop agent（线 C）", "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "source": {"code": git_head(CLONE), "files": files,
                   "license": "MIT（simple-evals README 第 85 行对 HealthBench 的声明；"
                              "仓库 LICENSE = MIT, Copyright (c) 2024 OpenAI）",
                   "citation": "Arora, R. K., Wei, J., et al. (2025). HealthBench: Evaluating "
                               "Large Language Models Towards Improved Human Health. "
                               "arXiv:2505.08775."},
        "structure": structure, "sample": sample,
        "outputs": {"items": str(OUT.relative_to(REPO)), "criteria": "data/hb_criteria.jsonl"},
    }
    libio.atomic_write_json(REPORT, report)
    print(json.dumps({"structure": structure, "sample": sample}, ensure_ascii=False, indent=1))


def _group(rows, k, v):
    g = defaultdict(set)
    for r in rows:
        g[r[k]].add(r[v])
    return g


if __name__ == "__main__":
    main()
