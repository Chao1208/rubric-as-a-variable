#!/usr/bin/env python3
"""F3.2 线 B · 被评模型（policy）回答生成：在 240 个 task 上让新增被评模型各答一遍。

撰写者：develop agent（线 B）　时间：2026-10-12 12:05

为什么
------
F3.2 要回答"判据写法会不会改变**被评模型的排名**"。已有回答只有 4 个模型
（`responses.jsonl` 的 claude-opus-5 / qwen3.6-35b-a3b，`responses.gpt52-qwen35.jsonl`
的 gpt-5.2 / qwen3.5-35b-a3b），排名只有 6 个两两对，太少。本脚本按
`policy_models.yaml`（被评模型的唯一清单）补齐新增模型的回答，已有 4 个直接复用、不重生成。

生成口径（复用 `16_gen_responses.py`）
--------------------------------------
单轮 user 消息 = `tasks.jsonl` 的 query；temperature 0.7、单样本、流式接收（长文生成
非流式会撞网关 504）；拒答/空回答重采样 1 次（`is_bad` 与 16 同一判定）。
**唯一差异**：max_tokens 12000 → 16384（CLAUDE.md 硬约束：思考型模型给小了只产思考、
正文为空；gemini-3.1-pro / doubao-seed 都是思考型）。finish_reason 与 completion_tokens 落盘，
分析侧可据此排查截断。

中转与失败分类（复用 `lib/gateway.py`）
--------------------------------------
每个模型一个 `Gateways`（主 → 备单向切换，一个模型的渠道故障不把别的模型推到备用中转）。
`classify()` 分四类：内容过滤 → `refused` 终态（不重试，下轮也不碰）；404 / 无渠道 → 换网关，
备用也没有 → `permanent` 终态；400 等不可重试 → `permanent`；限流/超时 → 有限次短退避。
url / key 一律不回显（只打印网关 name）。

断点续跑与进程锁
----------------
续跑键 = (task_id, model)：启动时扫描输出文件，status ∈ {ok, refused, permanent} 的键跳过，
其余（failed）重跑；同键多条时后写覆盖。进程锁 `results/locks/105_gen_policy.pid`
（持锁进程活着 → 本进程退出；已死 → 夺锁）。launcher 负责启动前清孤儿。

用法
----
  # 1) 探测候选模型可用性（写 results/probe/105_policy_probe.json）
  .venv/bin/python experiments/data_construction/105_gen_policy_responses.py --probe
  # 2) 生成（新增模型；≥30 分钟时由 tmux 持有，见 judge_runner/run_policy_rank.sh）
  .venv/bin/python experiments/data_construction/105_gen_policy_responses.py --gen
  # 3) 按唯一键核对（全部 (task, model) 为终态 → 退出码 0）
  .venv/bin/python experiments/data_construction/105_gen_policy_responses.py --verify
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import re
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from lib import gateway as libgw          # noqa: E402
from lib.io import iter_jsonl, atomic_write_json   # noqa: E402
from lib.ids import model_slug            # noqa: E402

HERE = Path(__file__).resolve().parent
POLICY_YAML = HERE / "policy_models.yaml"
TASKS = REPO / "data/tasks.jsonl"
OUT = REPO / "data/responses_policy.jsonl"
LOCK = REPO / "results/locks/105_gen_policy.pid"
PROBE_OUT = REPO / "results/probe/105_policy_probe.json"
TERMINAL = ("ok", "refused", "permanent")

# 与 16_gen_responses.py 逐字相同（拒答 = 短且以道歉开头）
REFUSAL = re.compile(r"抱歉|无法(协助|帮助|提供|完成)|不能(协助|帮助|提供)|"
                     r"I('m| am) sorry|I can(no|')t", re.IGNORECASE)

# 探测候选：policy_models.yaml 之外另试的模型（含不可用的，用于报告"为什么没选"）。
# 排除名单（不探测）：Fable 5 / Kimi K3（项目禁用）；gpt-5.6-sol（起草 gold 判据）；
# Gemini 3.7 Flash / GLM-5.2 / Kimi K3（预筛判据）；4 个代表 judge 本体与九 judge 面板其余成员。
PROBE_EXTRA = ["gemini-3.6-flash", "claude-sonnet-5", "qwen3.8-max", "qwen3.7-plus",
               "doubao-seed-2-0-mini-260215", "deepseek-v3.2", "deepseek-v3.1",
               "deepseek-r1-250528", "deepseek-v4.1-flash", "gpt-5-mini", "gpt-5.4-mini",
               "glm-5", "qwen3.8-flash"]
PROBE_Q = "用三句话解释什么是边际效用递减，并举一个生活中的例子。"


def is_bad(text: str) -> bool:
    """拒答或空回答（与 16_gen_responses.is_bad 相同）。"""
    t = (text or "").strip()
    return len(t) < 10 or (len(t) < 200 and bool(REFUSAL.search(t[:20])))


def now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def load_policy() -> dict:
    return yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))


def new_models(cfg: dict) -> list[dict]:
    """需要本脚本生成的模型（source 指向 responses_policy.jsonl 的那些）。"""
    return [m for m in cfg["models"] if m["source"].endswith("responses_policy.jsonl")]


async def stream_once(client, model: str, prompt: str, temperature: float,
                      max_tokens: int, extra: dict) -> tuple[str, str | None, int | None]:
    """一次流式 chat completion → (正文, finish_reason, completion_tokens)。

    个别网关（MiniMax-M2.7 实测）会发 `delta is None` 的尾块，必须判空。
    """
    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=max_tokens,
        extra_body=extra or None, stream=True, stream_options={"include_usage": True})
    parts, finish, ctok = [], None, None
    async for ch in stream:
        if ch.choices:
            d = ch.choices[0].delta
            if d is not None and d.content:
                parts.append(d.content)
            finish = ch.choices[0].finish_reason or finish
        if getattr(ch, "usage", None):
            ctok = ch.usage.completion_tokens
    return "".join(parts).strip(), finish, ctok


async def call_with_policy(gw: libgw.Gateways, model: str, prompt: str, temperature: float,
                           max_tokens: int, extra: dict) -> tuple[str, str | None, int | None, str]:
    """带失败分类的流式调用：永久性失败立即抛出，GatewayDown 换网关，瞬时错误有限次退避。

    行为与 `lib.gateway.complete()` 一致，区别仅在于流式（长文生成需要）。
    返回值多带一个网关 name（落盘用于溯源，不含 url）。
    """
    n_tr, err = 0, None
    while True:
        idx = gw.i
        try:
            text, fin, ctok = await stream_once(gw.client(), model, prompt, temperature,
                                                max_tokens, extra)
            return text, fin, ctok, gw.name
        except Exception as e:                       # noqa: BLE001
            err = libgw.classify(e)
            if libgw.is_permanent(err):
                raise err
            if isinstance(err, libgw.GatewayDown):
                if not gw.switch(idx):
                    raise libgw.PermanentError(f"所有中转均无可用渠道：{err}")
                n_tr = 0
                continue
        n_tr += 1
        if n_tr > libgw.MAX_TRANSIENT:
            if not gw.switch(idx):
                # 瞬时错误超限 ≠ 永久失败：记 failed，交给下一轮重跑
                raise libgw.TransientError(f"瞬时错误超限：{err}")
            n_tr = 0
            continue
        await asyncio.sleep(2 * n_tr)


async def gen_one(gw, sem, task: dict, m: dict, params: dict) -> dict:
    extra = dict(m.get("extra") or {})
    rec = {"response_id": f"{task['task_id']}__{model_slug(m['id'])}",
           "task_id": task["task_id"], "model": m["id"], "vendor": m["vendor"],
           "tier": m["tier"],
           "params": {"temperature": params["temperature"], "max_tokens": params["max_tokens"],
                      **extra}}
    async with sem:
        err = None
        for attempt in (1, 2):          # 拒答/空回答重采样 1 次（16 口径）
            try:
                text, fin, ctok, gname = await call_with_policy(
                    gw, m["id"], task["query"], params["temperature"], params["max_tokens"], extra)
            except libgw.RefusedError as e:
                return {**rec, "status": "refused", "text": "GEN_FAILED", "error": str(e)[:200],
                        "gen_attempts": attempt, "ts": now_utc()}
            except libgw.PermanentError as e:
                return {**rec, "status": "permanent", "text": "GEN_FAILED", "error": str(e)[:200],
                        "gen_attempts": attempt, "ts": now_utc()}
            except Exception as e:      # noqa: BLE001 — 瞬时错误超限：本轮记 failed
                err = f"{type(e).__name__}: {str(e)[:180]}"
                break
            if not is_bad(text):
                return {**rec, "status": "ok", "text": text, "finish_reason": fin,
                        "completion_tokens": ctok, "gen_attempts": attempt,
                        "gateway": gname, "ts": now_utc()}
            err = f"refusal/empty: {text[:80]!r}"
    return {**rec, "status": "failed", "text": "GEN_FAILED", "error": err,
            "gen_attempts": 2, "ts": now_utc()}


def scan_status(path: Path) -> dict[tuple[str, str], str]:
    """(task_id, model) → 最新 status（同键后写覆盖）。坏行跳过。"""
    st: dict = {}
    if path.exists():
        for r in iter_jsonl(path, on_error="skip"):
            st[(r["task_id"], r["model"])] = r.get("status", "ok" if r["text"] != "GEN_FAILED" else "failed")
    return st


async def run_gen(args) -> int:
    cfg = load_policy()
    params = cfg["gen_params"]
    models = [m for m in new_models(cfg) if not args.models or m["id"] in args.models]
    tasks = list(iter_jsonl(TASKS))
    if args.limit:
        tasks = tasks[: args.limit]
    st = scan_status(OUT)
    todo = [(t, m) for m in models for t in tasks if st.get((t["task_id"], m["id"])) not in TERMINAL]
    print(f"[105] models={[m['id'] for m in models]} tasks={len(tasks)} "
          f"total={len(tasks) * len(models)} todo={len(todo)}", flush=True)
    if not todo:
        return 0
    specs = libgw.load_gateway_specs(libgw.GATEWAY_ORDER_GEN)
    gws, sems = {}, {}
    for m in models:
        # 每模型独立的主→备序：yaml 的 gateway 字段指定首选网关
        pref = m.get("gateway", "primary")
        order = [s for s in specs if s[0] == pref] + [s for s in specs if s[0] != pref]
        gws[m["id"]] = libgw.Gateways(order, verbose=False)
        sems[m["id"]] = asyncio.Semaphore(args.concurrency)
    print(f"[105] 中转顺序（name）: { {k: [s[0] for s in g.specs] for k, g in gws.items()} }", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_stat: dict = {}
    with OUT.open("a", encoding="utf-8") as f:
        coros = [gen_one(gws[m["id"]], sems[m["id"]], t, m, params) for t, m in todo]
        for i, coro in enumerate(asyncio.as_completed(coros), 1):
            r = await coro
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            n_stat[r["status"]] = n_stat.get(r["status"], 0) + 1
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} {n_stat} {time.strftime('%H:%M:%S')}", flush=True)
    print(f"[105] 本轮结束 {n_stat}", flush=True)
    return 0


def verify(args) -> int:
    """按唯一键 (task_id, model) 核对：每个新增模型 × 240 task 都是终态才算完成。"""
    cfg = load_policy()
    tasks = [t["task_id"] for t in iter_jsonl(TASKS)]
    st = scan_status(OUT)
    ok_all = True
    for m in new_models(cfg):
        c: dict = {}
        for t in tasks:
            s = st.get((t, m["id"]), "missing")
            c[s] = c.get(s, 0) + 1
        done = sum(v for k, v in c.items() if k in TERMINAL)
        flag = "OK  " if done == len(tasks) else "MISS"
        ok_all &= done == len(tasks)
        print(f"{flag} {m['id']:30} expected={len(tasks)} terminal={done} {c}")
    return 0 if ok_all else 1


async def probe_one(spec, model: str) -> dict:
    from openai import AsyncOpenAI
    name, url, key = spec
    c = AsyncOpenAI(base_url=url, api_key=key, timeout=180, max_retries=0)
    t0 = time.time()
    try:
        text, fin, ctok = await stream_once(c, model, PROBE_Q, 0.7, 16384, {})
        return {"model": model, "gateway": name, "ok": len(text) > 20,
                "latency_s": round(time.time() - t0, 1), "finish_reason": fin,
                "completion_tokens": ctok, "chars": len(text), "head": text[:60]}
    except Exception as e:      # noqa: BLE001
        cls = type(libgw.classify(e)).__name__
        return {"model": model, "gateway": name, "ok": False,
                "latency_s": round(time.time() - t0, 1), "error_class": cls,
                "error": f"{type(e).__name__}: {str(e)[:100]}"}


async def run_probe(args) -> int:
    cfg = load_policy()
    specs = libgw.load_gateway_specs(libgw.GATEWAY_ORDER_GEN)
    cands = [m["id"] for m in cfg["models"]] + [x for x in PROBE_EXTRA
                                                 if x not in {m["id"] for m in cfg["models"]}]
    jobs = [(s, m) for m in cands for s in specs]
    res = await asyncio.gather(*[probe_one(s, m) for s, m in jobs])
    for r in res:
        print(json.dumps({k: v for k, v in r.items() if k != "head"}, ensure_ascii=False))
    atomic_write_json(PROBE_OUT, {
        "撰写者": "develop agent（线 B）", "时间": time.strftime("%Y-%m-%d %H:%M"),
        "script": "experiments/data_construction/105_gen_policy_responses.py --probe",
        "prompt": PROBE_Q, "params": {"temperature": 0.7, "max_tokens": 16384, "stream": True},
        "gateways": [s[0] for s in specs], "candidates": cands, "results": res})
    print(f"→ {PROBE_OUT.relative_to(REPO)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe", action="store_true")
    g.add_argument("--gen", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--models", nargs="*", help="只跑指定的新增模型 id")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个 task（冒烟）")
    ap.add_argument("--concurrency", type=int, default=8, help="每模型并发")
    args = ap.parse_args()
    if args.probe:
        return asyncio.run(run_probe(args))
    if args.verify:
        return verify(args)
    lock = libgw.ProcessLock(LOCK)
    if not lock.acquire():
        print(f"[105] 锁被活进程 pid={lock.holder} 持有，退出")
        return 0
    try:
        return asyncio.run(run_gen(args))
    finally:
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
