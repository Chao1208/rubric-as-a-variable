"""`lib.gateway` 单元测试。**零网络**：所有响应与异常都是本地构造的假对象。

撰写者：develop agent　时间：2026-09-10 19:05
"""
from __future__ import annotations

import asyncio
import json
import os

import pytest

from lib import gateway as G


# --------------------------------------------------- 构造假的 openai 异常对象
def _status_error(code: int, msg: str = "boom"):
    import httpx
    from openai import APIStatusError
    req = httpx.Request("POST", "https://gateway.invalid/v1/chat/completions")
    return APIStatusError(msg, response=httpx.Response(code, request=req), body=None)


def _timeout_error():
    import httpx
    from openai import APITimeoutError
    return APITimeoutError(request=httpx.Request("POST", "https://gateway.invalid/v1"))


# ------------------------------------------------------------ classify 分类
def test_classify_refusal_is_permanent():
    e = G.classify(RuntimeError("blocked by content_filter policy"))
    assert isinstance(e, G.RefusedError)
    assert G.is_permanent(e)
    assert isinstance(G.classify(RuntimeError("命中安全策略")), G.RefusedError)


def test_classify_timeout_is_transient():
    assert isinstance(G.classify(_timeout_error()), G.TransientError)


def test_classify_404_and_unavailable_markers_are_gateway_down():
    assert isinstance(G.classify(_status_error(404)), G.GatewayDown)
    assert isinstance(G.classify(_status_error(400, "无可用渠道")), G.GatewayDown)


def test_classify_retry_status_is_transient():
    for code in (429, 500, 503):
        assert isinstance(G.classify(_status_error(code)), G.TransientError)


def test_classify_other_status_is_permanent():
    e = G.classify(_status_error(401, "unauthorized"))
    assert isinstance(e, G.PermanentError) and G.is_permanent(e)


def test_classify_unknown_exception_is_transient():
    e = G.classify(ValueError("莫名其妙"))
    assert isinstance(e, G.TransientError) and not G.is_permanent(e)


def test_permanent_markers_are_opt_in():
    # 44_gen_m0.py 定义了 PERMANENT_MARKERS 但从未引用；默认关闭 = 保持现状
    msg = RuntimeError("parameter is deprecated")
    assert isinstance(G.classify(msg), G.TransientError)
    assert isinstance(G.classify(msg, permanent_markers=G.PERMANENT_MARKERS),
                      G.PermanentError)


# ------------------------------------------------------------- 网关配置装载
def test_load_gateway_specs_reads_yaml_and_env(tmp_path):
    keys = tmp_path / "keys.yaml"
    keys.write_text("llm_proxy_primary:\n  url: https://p.invalid\n  key: KP\n"
                    "llm_proxy_backup:\n  url: https://b.invalid/v1\n  key: KB\n",
                    encoding="utf-8")
    env = tmp_path / ".env"
    env.write_text("OPENAI_BASE_URL=https://e.invalid/v1\nOPENAI_API_KEY=KE\n",
                   encoding="utf-8")
    specs = G.load_gateway_specs(keys_yaml=keys, env_file=env, environ={})
    assert [s[0] for s in specs] == ["primary", "backup", "env_primary"]
    assert specs[0][1] == "https://p.invalid/v1"        # 自动补 /v1
    assert specs[1][1] == "https://b.invalid/v1"        # 已有 /v1 不重复补


def test_load_gateway_specs_order_and_dedup(tmp_path):
    keys = tmp_path / "keys.yaml"
    keys.write_text("llm_proxy_primary:\n  url: https://same.invalid/v1\n  key: K1\n"
                    "llm_proxy_backup:\n  url: https://same.invalid/v1\n  key: K2\n",
                    encoding="utf-8")
    env = tmp_path / "missing.env"
    specs = G.load_gateway_specs(G.GATEWAY_ORDER_AUDIT, keys_yaml=keys, env_file=env, environ={})
    assert [s[0] for s in specs] == ["backup"]          # 审计序把 backup 放前，同 url 去重


def test_load_gateway_specs_raises_when_nothing_found(tmp_path):
    with pytest.raises(SystemExit):
        G.load_gateway_specs(keys_yaml=tmp_path / "no.yaml", env_file=tmp_path / "no.env", environ={})


def test_load_gateway_specs_reads_process_environ(tmp_path):
    # 公开仓库的通用路径：只给环境变量（无 YAML、无 .env）
    env = {"OPENAI_BASE_URL": "https://e.invalid/v1/", "OPENAI_API_KEY": "KE",
           "SECONDARY_OPENAI_BASE_URL": "https://s.invalid/v1", "SECONDARY_OPENAI_API_KEY": "KS"}
    specs = G.load_gateway_specs(keys_yaml=tmp_path / "no.yaml", env_file=tmp_path / "no.env", environ=env)
    assert specs == [("env_primary", "https://e.invalid/v1", "KE"), ("env_backup", "https://s.invalid/v1", "KS")]


def test_load_gateway_specs_env_file_overrides_environ(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OPENAI_BASE_URL=https://file.invalid/v1\nOPENAI_API_KEY=KF\n", encoding="utf-8")
    specs = G.load_gateway_specs(keys_yaml=tmp_path / "no.yaml", env_file=env,
                                 environ={"OPENAI_BASE_URL": "https://proc.invalid/v1", "OPENAI_API_KEY": "KP"})
    assert specs == [("env_primary", "https://file.invalid/v1", "KF")]


def test_load_gateway_specs_yaml_from_env_var(tmp_path):
    keys = tmp_path / "k.yaml"
    keys.write_text("llm_proxy_primary:\n  url: https://p.invalid\n  key: KP\n", encoding="utf-8")
    specs = G.load_gateway_specs(env_file=tmp_path / "no.env", environ={"LLM_GATEWAY_YAML": str(keys)})
    assert specs == [("primary", "https://p.invalid/v1", "KP")]


def test_gateways_switch_is_one_way_and_never_leaks_key():
    gw = G.Gateways([("primary", "https://p.invalid/v1", "SECRET_P"),
                     ("backup", "https://b.invalid/v1", "SECRET_B")], verbose=False)
    assert gw.name == "primary"
    assert gw.switch(0) is True and gw.name == "backup"
    assert gw.switch(0) is True                          # 已被别的协程切过 → 直接复用
    assert gw.switch(1) is False and gw.name == "backup"  # 没有更多备用
    r = repr(gw)
    assert "SECRET_P" not in r and "SECRET_B" not in r and "invalid" not in r


def test_gateways_rejects_empty_specs():
    with pytest.raises(ValueError):
        G.Gateways([], verbose=False)


# ------------------------------------------------------------------ parse_json
def test_parse_json_extracts_and_repairs():
    assert G.parse_json('前言 {"a": 1} 后记') == {"a": 1}
    # 非法反斜杠转义（模型常见输出）会被加倍后成功解析
    assert G.parse_json(r'{"t": "路径 C:\Users"}')["t"] == r"路径 C:\Users"
    # 嵌套对象：取首个 { 到末个 }
    assert G.parse_json('{"a": {"b": 2}}') == {"a": {"b": 2}}


def test_parse_json_raises_on_hopeless_input():
    with pytest.raises(json.JSONDecodeError):
        G.parse_json("完全没有花括号")


# ---------------------------------------------------------------- 续跑键
def test_cache_key_is_stable_and_tag_sensitive():
    a = G.cache_key("m", "v1", "i1", 0)
    assert a == G.cache_key("m", "v1", "i1", 0)
    assert len(a) == 64
    assert a != G.cache_key("m", "v1", "i1", 1)
    assert a != G.cache_key("m", "v1", "i1", 0, tag="rerun")


def test_plain_key():
    assert G.plain_key("zh_factqa_01_c01", "M0") == "zh_factqa_01_c01_M0"


def test_resume_keys_counts_unique_keys_not_lines(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text("\n".join([
        json.dumps({"key": "a", "status": "ok"}),
        json.dumps({"key": "a", "status": "ok"}),        # 重复写入：行数虚高
        json.dumps({"key": "b", "status": "error"}),
        "{半行",
        json.dumps({"status": "ok"}),                    # 缺 key
    ]) + "\n", encoding="utf-8")
    assert G.resume_keys(p) == {"a"}                     # 唯一键计数 = 1，不是 2
    assert G.resume_keys(p, keep_status=None) == {"a", "b"}
    assert G.resume_keys(tmp_path / "不存在.jsonl") == set()


def test_resume_keys_latest_failure_forces_rerun(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text("\n".join([json.dumps({"key": "a", "status": "ok"}),
                            json.dumps({"key": "a", "status": "error"})]) + "\n",
                 encoding="utf-8")
    assert G.resume_keys(p) == set()                     # 最新一条失败 → 需要重跑


# ---------------------------------------------------------------- 进程锁
def test_pid_alive():
    assert G.pid_alive(os.getpid()) is True
    assert G.pid_alive(4194304) is False                 # 超出 macOS pid 上限，必不存在
    assert G.pid_alive(0) is False


def test_process_lock_skips_when_held_by_live_process(tmp_path):
    p = tmp_path / "job.lock"
    p.write_text(f"{os.getpid() if False else 1}\n", encoding="utf-8")
    # pid 1（launchd）在 macOS 上一定活着，但不属于本进程 → 应当跳过
    lock = G.ProcessLock(p)
    assert lock.acquire() is False
    assert lock.holder == 1
    assert lock.acquired is False


def test_process_lock_steals_from_dead_process(tmp_path):
    p = tmp_path / "job.lock"
    p.write_text("4194304\n2026-09-10T00:00:00\n", encoding="utf-8")
    lock = G.ProcessLock(p)
    assert lock.acquire() is True                        # 死进程 → 夺锁
    assert lock.holder == os.getpid()
    assert p.read_text(encoding="utf-8").startswith(str(os.getpid()))
    lock.release()
    assert not p.exists()


def test_process_lock_steals_from_corrupt_lockfile(tmp_path):
    p = tmp_path / "job.lock"
    p.write_text("这不是 pid\n", encoding="utf-8")
    assert G.ProcessLock(p).acquire() is True


def test_process_lock_release_does_not_delete_someone_elses_lock(tmp_path):
    p = tmp_path / "job.lock"
    lock = G.ProcessLock(p)
    assert lock.acquire() is True
    p.write_text("4194304\n", encoding="utf-8")          # 模拟被别人夺走
    lock.release()
    assert p.exists() and p.read_text(encoding="utf-8").strip() == "4194304"


def test_process_lock_context_manager_raises_when_busy(tmp_path):
    p = tmp_path / "job.lock"
    p.write_text("1\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        with G.ProcessLock(p):
            pass


# ============================ complete()：全部用假 client ============================
class _Msg:
    def __init__(self, content, reasoning=""):
        self.content = content
        self.reasoning_content = reasoning


class _Resp:
    def __init__(self, content, reasoning=""):
        self.choices = [type("C", (), {"message": _Msg(content, reasoning)})()]


class _FakeCompletions:
    def __init__(self, script):
        self.script = list(script)      # 每次调用弹一个：异常实例 → raise；否则当正文
        self.calls = 0

    async def create(self, **kw):
        self.calls += 1
        self.last_kwargs = kw
        item = self.script.pop(0) if self.script else ""
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, tuple):
            return _Resp(item[0], item[1])
        return _Resp(item)


class _FakeClient:
    def __init__(self, script):
        self.chat = type("Chat", (), {"completions": _FakeCompletions(script)})()


def _run(coro):
    return asyncio.run(coro)


def _gw(scripts, names=("primary", "backup")):
    """按网关名给定各自的脚本；client_factory 按 url 分发。"""
    clients = {n: _FakeClient(scripts.get(n, [])) for n in names}
    specs = [(n, f"https://{n}.invalid/v1", f"KEY_{n}") for n in names]
    gw = G.Gateways(specs, client_factory=lambda url, key: clients[url.split("//")[1].split(".")[0]],
                    verbose=False)
    return gw, clients


def test_complete_success_passes_max_tokens():
    gw, clients = _gw({"primary": ["  正文  "]})
    out = _run(G.complete(gw, "m", asyncio.Semaphore(1), "prompt"))
    assert out == "正文"
    assert clients["primary"].chat.completions.last_kwargs["max_tokens"] == 16384


def test_complete_falls_back_to_reasoning_content():
    gw, _ = _gw({"primary": [("", "  思考里的正文 ")]})
    assert _run(G.complete(gw, "m", asyncio.Semaphore(1), "p")) == "思考里的正文"


def test_complete_switches_to_backup_on_gateway_down():
    gw, clients = _gw({"primary": [_status_error(404, "model_not_found")],
                       "backup": ["备用给的正文"]})
    assert _run(G.complete(gw, "m", asyncio.Semaphore(1), "p")) == "备用给的正文"
    assert gw.name == "backup"
    assert clients["primary"].chat.completions.calls == 1     # 主网关只试一次，不退避


def test_complete_permanent_failure_does_not_retry():
    gw, clients = _gw({"primary": [RuntimeError("blocked: content_filter")]})
    with pytest.raises(G.RefusedError):
        _run(G.complete(gw, "m", asyncio.Semaphore(1), "p"))
    assert clients["primary"].chat.completions.calls == 1
    assert gw.name == "primary"                               # 未白白切网关


def test_complete_401_permanent_does_not_retry():
    gw, clients = _gw({"primary": [_status_error(401, "unauthorized")]})
    with pytest.raises(G.PermanentError):
        _run(G.complete(gw, "m", asyncio.Semaphore(1), "p"))
    assert clients["primary"].chat.completions.calls == 1


def test_complete_retries_transient_with_backoff():
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    gw, clients = _gw({"primary": [_status_error(429), _status_error(429), "终于成功"]})
    out = _run(G.complete(gw, "m", asyncio.Semaphore(1), "p", sleep=fake_sleep))
    assert out == "终于成功"
    assert clients["primary"].chat.completions.calls == 3
    assert slept == [2, 4]                                    # 退避 2*n_tr 秒


def test_complete_empty_response_counts_as_transient():
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    gw, clients = _gw({"primary": [("", ""), "补上的正文"]})
    assert _run(G.complete(gw, "m", asyncio.Semaphore(1), "p", sleep=fake_sleep)) == "补上的正文"
    assert clients["primary"].chat.completions.calls == 2
    assert slept == [2]


def test_complete_switches_gateway_after_max_transient():
    async def fake_sleep(s):
        return None

    gw, clients = _gw({"primary": [_status_error(429)] * 4, "backup": ["备用正文"]})
    out = _run(G.complete(gw, "m", asyncio.Semaphore(1), "p", sleep=fake_sleep))
    assert out == "备用正文"
    assert clients["primary"].chat.completions.calls == 4     # 3 次退避后第 4 次触发换网关
    assert gw.name == "backup"


def test_complete_raises_permanent_when_no_backup_left():
    async def fake_sleep(s):
        return None

    gw, _ = _gw({"primary": [_status_error(429)] * 10}, names=("primary",))
    with pytest.raises(G.PermanentError):
        _run(G.complete(gw, "m", asyncio.Semaphore(1), "p", sleep=fake_sleep))


def test_complete_no_channel_anywhere_raises_permanent():
    gw, _ = _gw({"primary": [_status_error(404)]}, names=("primary",))
    with pytest.raises(G.PermanentError):
        _run(G.complete(gw, "m", asyncio.Semaphore(1), "p"))


# ------------------------------------------------------------------ 清孤儿
def test_kill_orphans_matches_nothing_for_bogus_pattern():
    assert G.kill_orphans(r"绝不可能出现的命令行模式_zzz") == []
