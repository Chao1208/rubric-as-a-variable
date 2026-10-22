#!/usr/bin/env python3
"""F3.5 判定提示稳健性臂：按 (提示, judge) 汇总落盘状态——冒烟验收与全量进度核对共用。

撰写者：develop agent（判定提示稳健性）　时间：2026-10-16 11:55

只统计 items × k 的**期望缓存键**（runner.cache_key，含提示版本与臂标签），同键取最新记录
（redo 语义，lib.io.latest_by_key），故重复写入不会虚增计数。每格输出：
    expected / got（唯一键） / status 分布 / 解析率 = ok ÷ (ok+invalid) /
    CANNOT_ASSESS 占 ok 的比例 / 平均输出长度（raw 字符数中位与均值、completion_tokens 均值）/
    含 JSON 之前推理文字的比例（raw 去掉最后一个 JSON 对象后仍 > 40 字符；用于查 P1 是否真的不出推理）。

用法（tag 前缀默认 prompt_abl，冒烟用 prompt_abl_smoke）：
    .venv/bin/python experiments/judge_runner/prompt_abl_status.py \
        --items data/prompt_abl_items.jsonl --k 1 [--tag-prefix prompt_abl] [--json out.json]
"""
import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
from lib import io as libio   # noqa: E402

_spec = importlib.util.spec_from_file_location("judge_runner", HERE / "runner.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

# 臂代号 → 提示版本号；与 run_prompt_abl.sh 的 PV 表保持一致（改版本号两处同改）
PROMPTS = {"cot": "percriterion_cot_zh_v1",
           "direct": "percriterion_direct_zh_v1",
           "intent": "percriterion_intent_zh_v1"}
JUDGES = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]


def preamble_len(raw: str) -> int:
    """raw 去掉 <think> 与最后一个 `{...verdict...}` 对象后剩余文字长度（≈ 推理链长度）。"""
    text = R.THINK_RE.sub("", raw or "")
    pos = text.rfind('"verdict"')
    if pos == -1:
        return len(text.strip())
    start = text.rfind("{", 0, pos)
    return len(text[:start if start != -1 else pos].replace("```json", "").replace("```", "").strip())


def record_preamble_len(r: dict) -> int:
    """判定记录的推理前文长度：公开仓库的瘦身判定件（无 raw）直接带 `preamble_len` 字段（导出时用 `preamble_len(raw)` 算好），
    否则现算。两条路径逐值相同（2026-10-22 develop agent（公开仓库导出））。"""
    return int(r["preamble_len"]) if "preamble_len" in r else preamble_len(r.get("raw"))


def cell(arm: str, model: str, prompt_ver: str, items: list[dict], k: int) -> dict:
    R.RUN_TAG = arm   # 缓存键混入臂标签（= runner --out-subdir）
    expected = {R.cache_key(model, prompt_ver, it["item_id"], s) for it in items for s in range(k)}
    f = REPO / "results/judge" / arm / R.model_slug(model) / "results.jsonl"
    recs = libio.latest_by_key(libio.iter_jsonl(f, on_error="skip")) if f.exists() else {}
    got = [r for key, r in recs.items() if key in expected]
    st: dict[str, int] = {}
    for r in got:
        st[r["status"]] = st.get(r["status"], 0) + 1
    ok = [r for r in got if r["status"] == "ok"]
    n_parse = len(ok) + st.get("invalid", 0)
    lens = [len(r.get("raw") or "") for r in ok]
    toks = [r["usage"]["completion_tokens"] for r in ok
            if r.get("usage") and r["usage"].get("completion_tokens") is not None]
    pre = [preamble_len(r.get("raw")) for r in ok]
    return {
        "arm": arm, "model": model, "prompt_version": prompt_ver,
        "expected": len(expected), "got": len(got), "missing": len(expected) - len(got),
        "status": dict(sorted(st.items())),
        "parse_rate": round(len(ok) / n_parse, 4) if n_parse else None,
        "ca_rate": round(sum(r.get("verdict") == "CANNOT_ASSESS" for r in ok) / len(ok), 4) if ok else None,
        "met_rate": round(sum(r.get("verdict") == "MET" for r in ok) / len(ok), 4) if ok else None,
        "raw_chars_median": int(statistics.median(lens)) if lens else None,
        "raw_chars_mean": round(statistics.mean(lens)) if lens else None,
        "completion_tokens_mean": round(statistics.mean(toks)) if toks else None,
        "reasoning_text_rate": round(sum(p > 40 for p in pre) / len(pre), 4) if pre else None,
        "latency_s_median": round(statistics.median([r["latency_ms"] for r in ok]) / 1000, 1) if ok else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--tag-prefix", default="prompt_abl")
    ap.add_argument("--json", default="", help="另把结果写成 json")
    args = ap.parse_args()
    items = libio.read_jsonl(args.items)
    rows = [cell(f"{args.tag_prefix}_{p}", m, pv, items, args.k)
            for p, pv in PROMPTS.items() for m in JUDGES]
    print(f"items={len(items)} k={args.k} tag={args.tag_prefix}_*")
    print(f"{'prompt':28} {'judge':18} {'got/exp':>13} {'parse':>6} {'CA':>6} {'MET':>6} "
          f"{'chars中位':>8} {'tok均':>6} {'带推理':>6} {'延迟s':>6}  status")
    for r in rows:
        print(f"{r['prompt_version']:28} {r['model']:18} {r['got']:>6}/{r['expected']:<6} "
              f"{r['parse_rate'] if r['parse_rate'] is not None else '-':>6} "
              f"{r['ca_rate'] if r['ca_rate'] is not None else '-':>6} "
              f"{r['met_rate'] if r['met_rate'] is not None else '-':>6} "
              f"{r['raw_chars_median'] or '-':>8} {r['completion_tokens_mean'] or '-':>6} "
              f"{r['reasoning_text_rate'] if r['reasoning_text_rate'] is not None else '-':>6} "
              f"{r['latency_s_median'] or '-':>6}  {r['status']}")
    tot_exp = sum(r["expected"] for r in rows)
    tot_got = sum(r["got"] for r in rows)
    tot_err = sum(r["status"].get("error", 0) for r in rows)
    print(f"合计 got={tot_got}/{tot_exp}（{tot_got / tot_exp:.1%}）error={tot_err}")
    if args.json:
        libio.atomic_write_json(args.json, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
