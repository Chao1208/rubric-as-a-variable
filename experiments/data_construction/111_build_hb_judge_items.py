#!/usr/bin/env python3
"""F3.3 线 C · C3 预备：展开判定项 `data/hb_judge_items.jsonl`（gold + 认证 M0–M5）× 回答，并估算调用量。

撰写者：develop agent（线 C）　时间：2026-10-12 14:10

C3（体检）等线 A 定协议后再跑；本脚本**只构造判定项与估算**，不调任何模型。

判定项口径
----------
* 一个判定项 = (抽样对 pair, 判据版本 v)，v ∈ {gold} ∪ {该判据**认证通过**的 M0_1..3、M1..M5}。
  gold 文本 = HealthBench 原判据（逐字）；改写文本取 `data/hb_mutations.jsonl`（只含 verdict=pass）。
* item_id = `hb_<task8>_<comp8>_<criterion_id>__<variant>`（variant = gold / M0_1 / M1 …；
  `item_id.rsplit("__",1)` 与既有解析口径一致）。唯一性在构造时断言。
* 字段与 `judge_runner/runner.py` 兼容：`query`（对话，不含被评回答；按 simple-evals 拼法
  `role: content` 以空行连接）、`response`（被评回答）、`criterion`（判据文本）；另带
  `variant_type` / `criterion_id` / `task_id` / `pair_key` / `points` / `physician_labels` 等元数据。
  simple-evals 的 GRADER_TEMPLATE 需要的完整对话 = `query + "\\n\\nassistant: " + response`，
  用 `lib.hb.render_conversation` 可逐字还原。
* 医师标签只挂在 gold 行（改写侧没有人类真值，设计文档 §3）；改写行 `physician_labels=None`。

调用量估算（写进 `data/provenance/hb_judge_items_report.json`）
--------------------------------------------------------------
每 judge 调用数 = 判定项数 × R（R=1 单次；R=2 为扣重跑抖动所需的最小重跑数，线 A 的 s1/s2 要用）。
输入 token ≈ (GRADER_TEMPLATE + 对话 + 判据) 字符数 / 4（英文粗估）；输出 token 取该 judge
在本项目中文主网格 `results/judge/<model>/results.jsonl` 的平均 completion_tokens（代理值，留痕）。
"""
import ast
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib import hb, io as libio  # noqa: E402

ITEMS = REPO / "data/hb_items.jsonl"
MUTS = REPO / "data/hb_mutations.jsonl"
OUT = REPO / "data/hb_judge_items.jsonl"
REPORT = REPO / "data/provenance/hb_judge_items_report.json"
GRADER = REPO / "data/external/healthbench/_simple_evals_clone/healthbench_eval.py"
JUDGES = ("gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2")
VT_ORDER = ["gold", "M0", "M1", "M2", "M3", "M4", "M5"]


def grader_template_chars() -> int:
    src = GRADER.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "GRADER_TEMPLATE"
                                                for t in node.targets):
            v = node.value
            while isinstance(v, ast.Call):                       # """...""".strip()
                v = v.func.value
            return len(v.value)
    raise RuntimeError("GRADER_TEMPLATE 未找到")


def mean_completion_tokens(model: str, cap: int = 20000) -> float | None:
    p = REPO / f"results/judge/{model}/results.jsonl"
    if not p.exists():
        return None
    ct = []
    for i, r in enumerate(libio.iter_jsonl(p, on_error="skip")):
        u = r.get("usage") or {}
        if u.get("completion_tokens"):
            ct.append(u["completion_tokens"])
        if i >= cap:
            break
    return round(statistics.mean(ct), 1) if ct else None


def main() -> None:
    pairs = libio.read_jsonl(ITEMS)
    muts = libio.read_jsonl(MUTS) if MUTS.exists() else []
    by_crit = {}
    for m in muts:
        v = m["variant_type"] if m["variant_type"] != "M0" else f"M0_{m['variant_k']}"
        by_crit.setdefault(m["criterion_id"], {})[v] = m
    out = []
    for p in pairs:
        query = hb.render_conversation(p["prompt"])
        base = {"task_id": p["task_id"], "completion_id": p["completion_id"],
                "pair_key": p["pair_key"], "criterion_id": p["criterion_id"],
                "cluster": p["cluster"], "theme": p["theme"], "points": p["points"],
                "query": query, "response": p["completion"]}
        stem = f"hb_{p['task_id'][:8]}_{p['completion_id'][:8]}_{p['criterion_id']}"
        out.append({"item_id": f"{stem}__gold", "variant": "gold", "variant_type": "gold",
                    "criterion": p["rubric"], "mutation_id": None,
                    "physician_labels": p["physician_labels"],
                    "n_physicians": p["n_physicians"], **base})
        for v, m in sorted(by_crit.get(p["criterion_id"], {}).items()):
            out.append({"item_id": f"{stem}__{v}", "variant": v, "variant_type": m["variant_type"],
                        "criterion": m["text"], "mutation_id": m["mutation_id"],
                        "physician_labels": None, "n_physicians": 0, **base})
    ids = [r["item_id"] for r in out]
    assert len(set(ids)) == len(ids), "item_id 不唯一"
    out.sort(key=lambda r: (r["pair_key"], VT_ORDER.index(r["variant_type"]), r["variant"]))
    libio.write_jsonl(OUT, out, atomic=True)

    tpl = grader_template_chars()
    in_tok = [(tpl + len(r["query"]) + len(r["response"]) + len(r["criterion"])) / 4 for r in out]
    n = len(out)
    per_vt = Counter(r["variant_type"] for r in out)
    judges = {}
    for j in JUDGES:
        o = mean_completion_tokens(j)
        judges[j] = {"calls_R1": n, "calls_R2": 2 * n,
                     "input_tokens_R1": int(sum(in_tok)),
                     "output_tokens_mean_proxy": o,
                     "output_tokens_R1": int(n * o) if o else None}
    rep = {
        "written_by": "develop agent（线 C）", "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_items": n, "n_items_unique": len(set(ids)),
        "n_pairs": len({r["pair_key"] for r in out}),
        "items_per_variant_type": {k: per_vt.get(k, 0) for k in VT_ORDER},
        "certified_variants_per_criterion": {c: sorted(v) for c, v in sorted(by_crit.items())},
        "grader_template_chars": tpl,
        "input_tokens_per_item_median": int(statistics.median(in_tok)),
        "judges": judges,
        "total_calls_4_judges_R1": 4 * n, "total_calls_4_judges_R2": 8 * n,
        "total_input_tokens_4_judges_R1": int(4 * sum(in_tok)),
        "note": "输入 token 按 字符/4 粗估；输出 token 用中文主网格同 judge 平均 completion_tokens 作代理",
    }
    libio.atomic_write_json(REPORT, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "certified_variants_per_criterion"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
