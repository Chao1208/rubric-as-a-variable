#!/usr/bin/env python3
"""Judge 网格 runner（Spec 03）。

用法（示例）：
  python runner.py --items <items.jsonl> --models claude-haiku-4-5-20251001 DeepSeek-V4-Flash --k 1
  python runner.py --items <items.jsonl>                    # 跑 grid_config 全部模型
  python runner.py --items <items.jsonl> --verify-only      # 只做计数核对

设计要点：
- 缓存键 sha256(model_id|prompt_ver|item_id|sample_idx)，重启时扫描 results/ 重建已完成集合，天然断点续跑。
- 全部流式接收（规避网关非流式 298s 上限）。
- 双路由：OpenAI 兼容 /chat/completions 与 Anthropic 原生 /v1/messages（Kimi K3 等）。
- 解析失败原样重试 1 次，仍失败标 invalid 落盘；内容拒绝标 refused 不重试。
- 原始响应全文落盘（审稿 evidence 分析用）。
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import httpx
import yaml
from openai import AsyncOpenAI, APIError, APIStatusError, APITimeoutError, APIConnectionError

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RESULTS_DIR = REPO / "results" / "judge"
PROMPTS_DIR = REPO / "prompts"
# 非空时把结果隔到 results/judge/<RUN_TAG>/ 并混入缓存键，让同一批 item 能在不同协议
# （如噪声地板实验的 temp=0 / temp=1.0 两臂）下各跑一份而互不覆盖。空值 = 主网格，键不变。
RUN_TAG = ""

VERDICT_MAP = {
    "MET": "MET", "UNMET": "UNMET", "CANNOT_ASSESS": "CANNOT_ASSESS",
    "满足": "MET", "不满足": "UNMET", "无法判定": "CANNOT_ASSESS",
}
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def load_env(path: Path) -> None:
    """读 .env（不覆盖已有环境变量）；文件不存在时什么也不做（公开仓库可只用环境变量）。"""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def env_or_generic(name: str, generic: str) -> str:
    """取环境变量 `name`；缺失时退回通用名 `generic`（如 OPENAI_BASE_URL）。两者都缺 → KeyError 点名两者。"""
    v = os.environ.get(name) or os.environ.get(generic)
    if not v:
        raise KeyError(f"缺环境变量 {name}（或通用的 {generic}）")
    return v


def model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)


def cache_key(model_id: str, prompt_ver: str, item_id: str, sample_idx: int) -> str:
    base = f"{model_id}|{prompt_ver}|{item_id}|{sample_idx}"
    if RUN_TAG:
        base += f"|{RUN_TAG}"
    return hashlib.sha256(base.encode()).hexdigest()


def load_prompt_template(prompt_ver: str) -> str:
    text = (PROMPTS_DIR / f"{prompt_ver}.md").read_text()
    # 模板正文在 "---" 分隔线之后（之前是版本说明头）
    body = text.split("\n---\n", 1)[1].strip()
    for ph in ("{query}", "{response}", "{criterion}"):
        assert ph in body, f"prompt 模板缺占位符 {ph}"
    return body


VERDICT_RE = re.compile(r'"verdict"\s*[:：]\s*"?\s*(MET|UNMET|CANNOT_ASSESS|满足|不满足|无法判定)', re.I)
EVIDENCE_RE = re.compile(r'"evidence"\s*[:：]\s*"(.{0,500}?)"\s*[,}\n]', re.S)


def extract_verdict(raw: str) -> dict | None:
    """从响应文本中提取最后一个含 verdict 的 JSON 对象；严格解析失败时正则兜底
    （模型常在 evidence 里引用含未转义引号/LaTeX 反斜杠的原文，JSON 不合法但判定明确）。"""
    text = THINK_RE.sub("", raw)
    pos = text.rfind('"verdict"')
    if pos == -1:
        return None
    start = text.rfind("{", 0, pos)
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        v = str(obj.get("verdict", "")).strip().upper()
                        v = VERDICT_MAP.get(v) or VERDICT_MAP.get(str(obj.get("verdict", "")).strip())
                        if v:
                            return {"verdict": v, "evidence": str(obj.get("evidence", ""))}
                    except (json.JSONDecodeError, AttributeError):
                        pass
                    break
        start = text.rfind("{", 0, start)
    m = None
    for m in VERDICT_RE.finditer(text):
        pass
    if m:
        v = VERDICT_MAP[m.group(1).upper() if m.group(1).isascii() else m.group(1)]
        em = None
        for em in EVIDENCE_RE.finditer(text):
            pass
        return {"verdict": v, "evidence": em.group(1) if em else "", "parse_fallback": True}
    return None


REFUSAL_MARKERS = ("content_filter", "content filtering", "high risk", "涉敏", "安全策略",
                   # 网关/上游输入侧内容过滤（MiniMax 422 new_sensitive、GLM 1301）：重试必败，按 refused 终态
                   "new_sensitive", "不安全或敏感内容")

# 2026-10-13 develop agent（线 C·C3）：上游瞬时过载在流里以**无状态码**的 openai.APIError 抛出
# （"Our servers are currently overloaded"、HTTP/2 流中断），原先落进兜底 except 直接记 error、
# 不退避重试。F3.3 英文臂冒烟实测 gpt-6-astra 该类错误占 38%（120 项 × 并发 16），
# 每轮只靠 launcher 的 redo pass 收敛太慢。故与 429/5xx 同路：指数退避重试，仍失败才记 error。
# 永久性失败（内容过滤、404、参数废弃）不在此列，语义不变。
TRANSIENT_MARKERS = ("overloaded", "upstream http/2 stream failed",
                     "an error occurred while processing your request", "bad gateway",
                     "service unavailable", "timeout")

# 2026-10-16 develop agent（判定提示稳健性）：服务方固定拒答。DeepSeek-V4-Flash 对部分项不判定、
# 正文只回这一句（F3.2 policy_rank 臂 240 个 parse_failed 全是它，温度 0 下重跑不可恢复）。
# 原先落 invalid → 每轮 redo 都会再烧一次；现按 refused 终态落盘（error 注明 canned_refusal），
# 不做解析重试、redo 也不碰。只在**整段正文恰为该句**时生效，含该句的正常判定不受影响。
CANNED_REFUSALS = ("抱歉，没有找到相关的结果。",)


def is_canned_refusal(raw: str) -> bool:
    return THINK_RE.sub("", raw or "").strip() in CANNED_REFUSALS


class Gateway:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.oai = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=600, max_retries=0)
        self.httpx = httpx.AsyncClient(timeout=600)

    async def chat(self, model: str, prompt: str, temperature: float, max_tokens: int,
                   slot: int = 0) -> tuple[str, dict | None]:
        stream = await self.oai.chat.completions.create(
            model=model, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}], stream=True)
        text, rtext, usage = [], [], None
        try:
            async for ch in stream:
                if getattr(ch, "usage", None):
                    usage = {"prompt_tokens": ch.usage.prompt_tokens, "completion_tokens": ch.usage.completion_tokens}
                if not ch.choices or not ch.choices[0].delta:
                    continue
                delta = ch.choices[0].delta
                if delta.content:
                    text.append(delta.content)
                rc = getattr(delta, "reasoning_content", None)  # DeepSeek 等思考模型
                if rc:
                    rtext.append(rc)
        except json.JSONDecodeError:
            # 网关 298s 上限截断流后可能吐非 JSON 尾块；若已有正文则挽救已收内容交给解析，
            # 否则按连接错误重试
            if not text and not rtext:
                raise APIConnectionError(request=httpx.Request("POST", self.base_url)) from None
        # 个别模型（DeepSeek-V4-Pro 偶发）正文为空、全部落在 reasoning：用 reasoning 兜底解析
        return "".join(text) or "".join(rtext), usage

    async def messages(self, model: str, prompt: str, temperature: float, max_tokens: int,
                       slot: int = 0) -> tuple[str, dict | None]:
        payload = {
            "model": model, "max_tokens": max_tokens, "temperature": temperature, "stream": True,
            # 网关要求稳定会话；并发共用同一 user_id 会触发 SESSION_REQUIRED，按并发槽位隔离
            "metadata": {"user_id": f"user_judge_runner_grid_v1_slot{slot:02d}"},
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"x-api-key": self.api_key, "Authorization": f"Bearer {self.api_key}",
                   "anthropic-version": "2023-06-01"}
        text, usage = [], None
        async with self.httpx.stream("POST", f"{self.base_url}/messages", headers=headers, json=payload) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")
                raise APIStatusError(f"messages route {r.status_code}: {body[:300]}",
                                     response=r, body=body)
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                ev = json.loads(data)
                t = ev.get("type")
                if t == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                    text.append(ev["delta"]["text"])
                elif t == "message_delta" and ev.get("usage"):
                    usage = {"prompt_tokens": None, "completion_tokens": ev["usage"].get("output_tokens")}
                elif t == "message_start":
                    u = ev.get("message", {}).get("usage", {})
                    usage = {"prompt_tokens": u.get("input_tokens"), "completion_tokens": None}
                elif t == "error":
                    raise RuntimeError(f"messages stream error: {json.dumps(ev)[:300]}")
        return "".join(text), usage


async def call_once(gw: Gateway, mconf: dict, prompt: str, temperature: float,
                    slot: int, max_tokens: int | None = None) -> tuple[str, dict | None]:
    fn = gw.messages if mconf.get("route") == "messages" else gw.chat
    return await fn(mconf["id"], prompt, temperature, max_tokens or mconf["max_tokens"], slot=slot)


async def run_job(gw: Gateway, slots: asyncio.Queue, mconf: dict, item: dict,
                  sample_idx: int, temperature: float, meta: dict, out_f, lock: asyncio.Lock,
                  stats: dict) -> None:
    key = cache_key(mconf["id"], meta["prompt_version"], item["item_id"], sample_idx)
    prompt = meta["template"].replace("{query}", item["query"]) \
                             .replace("{response}", item["response"]) \
                             .replace("{criterion}", item["criterion"])
    rec = {"key": key, "model": mconf["id"], "family": mconf["family"], "item_id": item["item_id"],
           "sample_idx": sample_idx, "temperature": temperature,
           "prompt_version": meta["prompt_version"], "grid_version": meta["grid_version"]}
    slot = await slots.get()
    try:
        t0 = time.time()
        raw, usage, status, error = "", None, "error", None
        parse_retry_used = False
        mt = mconf["max_tokens"]
        attempt = 0
        while True:
            attempt += 1
            try:
                raw, usage = await call_once(gw, mconf, prompt, temperature, slot, max_tokens=mt)
                parsed = extract_verdict(raw)
                if parsed:
                    rec.update(parsed)
                    status, error = "ok", None
                    break
                if is_canned_refusal(raw):   # 服务方固定拒答：永久失败，快速失败不重试
                    status, error = "refused", "canned_refusal"
                    break
                # 截断检测：字数统计类判据会让思考模型逐字点数、耗尽 completion 预算，
                # 未输出 verdict 就被截断；此时加倍 max_tokens 重试（上限 32k）而非原样重试
                truncated = bool(usage and (usage.get("completion_tokens") or 0) >= mt - 16)
                if truncated and mt < 32000:
                    mt = min(mt * 2, 32000)
                    continue
                if not parse_retry_used:  # 解析失败：原样重试 1 次
                    parse_retry_used = True
                    continue
                status, error = "invalid", "parse_failed"
                break
            except (APITimeoutError, APIConnectionError, httpx.TransportError, httpx.TimeoutException) as e:
                error = f"conn/timeout: {e}"
                if attempt >= 4:
                    status = "error"
                    break
                await asyncio.sleep(min(2 ** attempt, 30) + random.random())
            except APIStatusError as e:
                msg = str(e)
                if any(m in msg.lower() for m in REFUSAL_MARKERS):
                    status, error = "refused", msg[:300]
                    break
                code = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
                retryable = code in (429, 500, 502, 503, 504) or "SESSION_REQUIRED" in msg
                if retryable and attempt < 7:
                    error = f"http {code}: {msg[:80]}"
                    await asyncio.sleep(min(2 ** attempt, 60) + random.random())
                    continue
                status, error = "error", msg[:300]
                break
            except APIError as e:   # 无状态码的瞬时错误（上游过载 / HTTP2 流中断）：退避重试，见 TRANSIENT_MARKERS
                msg = str(e)
                if not any(m in msg.lower() for m in TRANSIENT_MARKERS) or attempt >= 7:
                    status, error = "error", f"{type(e).__name__}: {msg}"[:300]
                    break
                error = f"transient: {msg[:80]}"
                await asyncio.sleep(min(2 ** attempt, 60) + random.random())
            except Exception as e:  # noqa: BLE001 — 落盘后人工分类，不让单条打死整跑
                status, error = "error", f"{type(e).__name__}: {e}"[:300]
                break
        rec.update({"status": status, "error": error, "raw": raw, "usage": usage,
                    "latency_ms": int((time.time() - t0) * 1000), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        rec.setdefault("verdict", None)
    finally:
        slots.put_nowait(slot)
    async with lock:
        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out_f.flush()
        stats[status] = stats.get(status, 0) + 1
        done = sum(v for k_, v in stats.items() if not k_.startswith("_"))
        if done % 20 == 0 or done == stats["_total"]:
            print(f"  [{mconf['id']}] {done}/{stats['_total']}", flush=True)


def scan_records(model_id: str) -> dict[str, str]:
    """key → 最新 status（同键多条时后写覆盖，重跑后以新结果为准）。"""
    d = RESULTS_DIR / model_slug(model_id)
    recs: dict[str, str] = {}
    if d.is_dir():
        for f in sorted(d.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                    recs[r["key"]] = r["status"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return recs


def scan_done(model_id: str, redo_statuses: set[str] | None = None) -> set[str]:
    redo = redo_statuses or set()
    return {k for k, st in scan_records(model_id).items() if st not in redo}


async def run_model(mconf: dict, items: list[dict], k: int, temperature: float, meta: dict,
                    redo_statuses: set[str] | None = None) -> dict:
    done = scan_done(mconf["id"], redo_statuses)
    jobs = [(it, s) for it in items for s in range(k)
            if cache_key(mconf["id"], meta["prompt_version"], it["item_id"], s) not in done]
    stats: dict = {"_total": len(jobs)}
    print(f"[{mconf['id']}] total={len(items) * k} done={len(items) * k - len(jobs)} todo={len(jobs)}", flush=True)
    if not jobs:
        return {"model": mconf["id"], "todo": 0}
    # 网关按模型解析：grid v1.2 起单个模型可用 base_url_env/api_key_env 覆盖网格默认
    # （doubao 只在主网关上架，gpt-6-astra 在主网关要 max_completion_tokens、在备网关正常）。
    # 公开仓库：配置里点名的变量缺失时退回通用 OPENAI_BASE_URL / OPENAI_API_KEY（任一 OpenAI 兼容端点）。
    gw = Gateway(env_or_generic(mconf.get("base_url_env") or meta["base_url_env"], "OPENAI_BASE_URL"),
                 env_or_generic(mconf.get("api_key_env") or meta["api_key_env"], "OPENAI_API_KEY"))
    slots: asyncio.Queue = asyncio.Queue()
    for i in range(mconf["concurrency"]):
        slots.put_nowait(i)
    out_dir = RESULTS_DIR / model_slug(mconf["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = asyncio.Lock()
    with open(out_dir / "results.jsonl", "a", encoding="utf-8") as out_f:
        await asyncio.gather(*[
            run_job(gw, slots, mconf, it, s, temperature, meta, out_f, lock, stats)
            for it, s in jobs])
    await gw.httpx.aclose()
    stats.pop("_total", None)
    print(f"[{mconf['id']}] finished: {stats}", flush=True)
    return {"model": mconf["id"], **stats}


def verify(models: list[dict], items: list[dict], k: int, prompt_ver: str,
           fail_on: set[str] | None = None) -> bool:
    """按唯一键核对。fail_on 非空时，expected 内仍处于这些状态（如 error）的键也判不通过——
    缺省 verify 把 error 记录算作"已落盘"，监控据此会把瞬时失败误当完成。"""
    ok = True
    for m in models:
        expected = {cache_key(m["id"], prompt_ver, it["item_id"], s) for it in items for s in range(k)}
        got = scan_done(m["id"])
        missing, extra = expected - got, got - expected
        # 状态分布（同键取最新记录，重跑后以新结果为准）
        st: dict = {}
        for key, status in scan_records(m["id"]).items():
            if key in expected:
                st[status] = st.get(status, 0) + 1
        bad = sum(st.get(s_, 0) for s_ in (fail_on or ()))
        flag = "OK " if not missing and not bad else ("MISS" if missing else "BAD ")
        print(f"{flag} {m['id']:28} expected={len(expected)} got={len(expected) - len(missing)} "
              f"missing={len(missing)} 其他批次结果={len(extra)} status={st}")
        ok = ok and not missing and not bad
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--config", default=str(HERE / "grid_config.yaml"))
    ap.add_argument("--models", nargs="*", help="只跑指定模型 id（默认全网格）")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--temp", type=float, default=None, help="覆盖温度（k>1 时用 0.7）")
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 个 item（冒烟用）")
    ap.add_argument("--redo", default="", help="重跑指定状态的记录，逗号分隔（如 error,invalid）")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--fail-on", default="",
                    help="verify 时这些状态也算未完成，逗号分隔（如 error）；缺省只看缺键")
    # 2026-10-12 develop agent（线 B）：F3.2 排名臂每 judge ~5.7 万次调用，需临时提并发；
    # 缺省 None = 沿用 grid_config.yaml 的每模型 concurrency，既有调用方行为不变（不参与缓存键）。
    ap.add_argument("--concurrency", type=int, default=None, help="覆盖每模型并发上限")
    ap.add_argument("--out-subdir", default="",
                    help="把结果隔到 results/judge/<子目录>/ 并混入缓存键，"
                         "用于同一批 item 跑多个协议（噪声地板实验的两臂）")
    # 2026-10-16 develop agent（判定提示稳健性）：F3.5 三提示臂按臂覆盖 prompt_version；
    # 缺省 None = 沿用 config 的 prompt_version，既有调用方行为与缓存键不变。版本号照旧进缓存键。
    ap.add_argument("--prompt-version", default=None,
                    help="覆盖 config 的 prompt_version（prompts/<版本号>.md）")
    args = ap.parse_args()

    if args.out_subdir:
        global RESULTS_DIR, RUN_TAG
        RUN_TAG = args.out_subdir
        RESULTS_DIR = RESULTS_DIR / args.out_subdir

    load_env(REPO / ".env")
    cfg = yaml.safe_load(Path(args.config).read_text())
    defaults = cfg["defaults"]
    models = []
    for m in cfg["models"]:
        mm = {**defaults, **m}
        if args.concurrency:
            mm["concurrency"] = args.concurrency
        if not args.models or m["id"] in args.models:
            models.append(mm)
    assert models, f"没有匹配的模型：{args.models}"

    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    temperature = args.temp if args.temp is not None else defaults["temperature"]
    prompt_ver = args.prompt_version or cfg["prompt_version"]
    meta = {"prompt_version": prompt_ver, "grid_version": cfg["grid_version"],
            "base_url_env": cfg["base_url_env"], "api_key_env": cfg["api_key_env"],
            "template": load_prompt_template(prompt_ver)}

    fail_on = {s.strip() for s in args.fail_on.split(",") if s.strip()} or None
    if args.verify_only:
        sys.exit(0 if verify(models, items, args.k, prompt_ver, fail_on) else 1)

    redo_statuses = {s.strip() for s in args.redo.split(",") if s.strip()} or None
    print(f"grid={cfg['grid_version']} prompt={prompt_ver} items={len(items)} "
          f"k={args.k} temp={temperature} redo={redo_statuses} models={[m['id'] for m in models]}", flush=True)

    async def run_all():
        return await asyncio.gather(*[
            run_model(m, items, args.k, temperature, meta, redo_statuses) for m in models])

    summary = asyncio.run(run_all())
    print("\n=== 本次运行汇总 ===")
    for s in summary:
        print(" ", s)
    print("\n=== 计数核对（expected vs 落盘唯一键）===")
    ok = verify(models, items, args.k, prompt_ver, fail_on)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
