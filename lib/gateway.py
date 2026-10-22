"""中转网关调用封装：主备顺序、永久性失败快速失败、断点续跑键、pid 进程锁。

撰写者：develop agent　时间：2026-09-10 18:35

以 `44_gen_m0.py` / `45_audit_m0.py` 里最完整的那份为基准抽取（两者 diff 后只有
5 处差异，见 DIVERGENCE.md 第 9 组；其中 44 的 `PERMANENT_MARKERS` 是**从未被引用的死常量**，
本模块用 `permanent_markers` 参数留口子，默认关闭 = 现状）。

端点与密钥来源（通用 OpenAI 兼容端点；本模块不含任何主机名或渠道名）：
  1. 可选 YAML（`keys_yaml` 参数或环境变量 `LLM_GATEWAY_YAML`；节点 `llm_proxy_primary` / `llm_proxy_backup`，
     各含 `url` / `key`）；
  2. 仓库根目录 `.env` 与进程环境变量的 `OPENAI_BASE_URL` / `OPENAI_API_KEY`（名 `env_primary`）、
     `SECONDARY_OPENAI_BASE_URL` / `SECONDARY_OPENAI_API_KEY`（名 `env_backup`）；同名时 `.env` 优先。
**key 与 url 绝不回显**：`Gateways` 对外只暴露 `name`，打印也只打 name。
修订：develop agent（公开仓库导出）　时间：2026-10-22 18:10（加进程环境变量来源与 LLM_GATEWAY_YAML）。

本模块**不在导入时发起任何网络请求**；`openai` 为软依赖（缺失时除 `complete()` 外均可用）。
"""
from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Set

# ----------------------------------------------------------- 错误分类常量
REFUSAL_MARKERS = ("content_filter", "content filtering", "high risk", "涉敏",
                   "安全策略", "new_sensitive", "不安全或敏感内容")
UNAVAIL_MARKERS = ("model_not_found", "无可用渠道", "no available channel",
                   "does not exist", "no channel")
#: 44_gen_m0.py 定义了但从未在 classify() 里引用；默认不启用，见 DIVERGENCE 裁决项 D2
PERMANENT_MARKERS = ("unsupported", "deprecated", "unrecognized", "已废弃",
                     "not supported", "invalid_api_key")
RETRY_STATUS = (408, 409, 425, 429, 500, 502, 503, 504)
MAX_TRANSIENT = 3
GATEWAY_ORDER_GEN = ("primary", "backup", "env_primary", "env_backup")     # 44 的兜底序
GATEWAY_ORDER_AUDIT = ("backup", "primary", "env_backup", "env_primary")   # 45 的兜底序


class RefusedError(RuntimeError):
    """内容过滤拒答：**永久性失败，立即判死**，不重试不退避。"""


class PermanentError(RuntimeError):
    """404 / 参数废弃 / 不可重试错误：立即判死，不进退避。"""


class GatewayDown(RuntimeError):
    """该中转没有这个模型的可用渠道：**换网关**，不退避。"""


class TransientError(RuntimeError):
    """限流 / 超时 / 连接错误：有限次短退避。"""


def classify(e: BaseException, *, permanent_markers: Sequence[str] = ()) -> BaseException:
    """把任意异常归到四类之一。与 44/45 的 `classify()` 逐行等价（默认参数下）。

    判定顺序（顺序本身是口径的一部分，不要重排）：
      1. 消息命中 `REFUSAL_MARKERS`            → `RefusedError`（不可重试）
      2. `APITimeoutError` / `APIConnectionError` → `TransientError`
      3. `APIStatusError` 且 404 或命中 `UNAVAIL_MARKERS` → `GatewayDown`
      4. `APIStatusError` 且 code ∈ RETRY_STATUS  → `TransientError`
      5. 其余 `APIStatusError`                  → `PermanentError`
      6. 其它异常                               → `TransientError`
    `permanent_markers` 非空时在第 1 步之后追加一次匹配（启用 44 那个死常量的行为）。
    """
    msg = str(e)
    low = msg.lower()
    if any(k in low for k in REFUSAL_MARKERS):
        return RefusedError(msg[:200])
    if permanent_markers and any(k in low for k in permanent_markers):
        return PermanentError(msg[:200])
    try:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
    except ImportError:                                   # 无 openai 时退化为瞬时错误
        return TransientError(f"{type(e).__name__}: {msg[:180]}")
    if isinstance(e, (APITimeoutError, APIConnectionError)):
        return TransientError(msg[:200])
    if isinstance(e, APIStatusError):
        code = getattr(e, "status_code", None)
        if code == 404 or any(k in low for k in UNAVAIL_MARKERS):
            return GatewayDown(f"{code} {msg[:160]}")
        if code in RETRY_STATUS:
            return TransientError(f"{code} {msg[:160]}")
        return PermanentError(f"{code} {msg[:160]}")
    return TransientError(f"{type(e).__name__}: {msg[:180]}")


def is_permanent(e: BaseException) -> bool:
    """是否为"不可重试、必须立即判死"的错误（内容过滤 / 404 / 参数废弃）。"""
    return isinstance(e, (RefusedError, PermanentError))


# ------------------------------------------------------------ 网关配置装载
ENV_SOURCES = (("env_primary", ("OPENAI_BASE_URL", "OPENAI_API_KEY")),
               ("env_backup", ("SECONDARY_OPENAI_BASE_URL", "SECONDARY_OPENAI_API_KEY")))




def _default_yaml(environ: Mapping[str, str]) -> Optional[Path]:
    if environ.get("LLM_GATEWAY_YAML"):
        return Path(environ["LLM_GATEWAY_YAML"])
    f = globals().get("_private_default_yaml")
    return f() if f else None


def load_gateway_specs(order: Sequence[str] = GATEWAY_ORDER_GEN, *,
                       keys_yaml: Optional[Any] = None,
                       env_file: Optional[Any] = None,
                       environ: Optional[Mapping[str, str]] = None) -> List[tuple]:
    """→ `[(name, base_url, key), ...]`。**调用方只应打印 name**。

    来源优先级：YAML 的 `llm_proxy_primary` / `llm_proxy_backup`（名 primary / backup），
    然后 `.env` 与环境变量的 `OPENAI_BASE_URL/KEY`（env_primary）与 `SECONDARY_OPENAI_BASE_URL/KEY`（env_backup）。
    YAML 来源的 url 若不以 `/v1` 结尾则自动补（与 44/45 一致）。
    同一 url 只保留一次（去重按 url，保留 `order` 里更靠前的那个 name）。
    `order` 决定优先顺序：44 用 `GATEWAY_ORDER_GEN`，45 用 `GATEWAY_ORDER_AUDIT`。
    `environ` 缺省 = `os.environ`（测试传 `{}` 隔离本机环境）。
    """
    environ = os.environ if environ is None else environ
    repo = Path(__file__).resolve().parents[1]
    keys_yaml = Path(keys_yaml) if keys_yaml else _default_yaml(environ)
    env_file = Path(env_file) if env_file else repo / ".env"
    found: dict = {}
    if keys_yaml is not None and Path(keys_yaml).exists():
        import yaml
        cfg = yaml.safe_load(Path(keys_yaml).read_text(encoding="utf-8")) or {}
        for name, node in (("primary", "llm_proxy_primary"), ("backup", "llm_proxy_backup")):
            n = cfg.get(node) or {}
            if n.get("url") and n.get("key"):
                u = str(n["url"]).rstrip("/")
                found[name] = (u if u.endswith("/v1") else u + "/v1", str(n["key"]))
    v: dict = {k: environ[k] for _, ks in ENV_SOURCES for k in ks if environ.get(k)}
    if Path(env_file).exists():
        from dotenv import dotenv_values
        v.update({k: x for k, x in dotenv_values(str(env_file)).items() if x})
    for name, (uk, kk) in ENV_SOURCES:
        if v.get(uk) and v.get(kk):
            found[name] = (str(v[uk]).rstrip("/"), str(v[kk]))
    names = [n for n in order if n in found]
    names += [n for n in GATEWAY_ORDER_GEN if n in found and n not in names]
    specs, seen = [], set()
    for n in names:
        url, key = found[n]
        if url in seen:
            continue
        seen.add(url)
        specs.append((n, url, key))
    if not specs:
        raise SystemExit("未读到任何端点配置：请设置 OPENAI_BASE_URL / OPENAI_API_KEY（或 LLM_GATEWAY_YAML）")
    return specs


class Gateways:
    """主→备**单向**切换（不回切，避免同一批数据在两个网关间来回重跑）。

    `client_factory` 只为测试注入用；生产留 None → 用 `openai.AsyncOpenAI`
    （`timeout=300, max_retries=0`，重试完全由本模块的退避逻辑接管）。
    """

    def __init__(self, specs: Sequence[tuple], *, client_factory: Optional[Callable] = None,
                 verbose: bool = True) -> None:
        if not specs:
            raise ValueError("specs 不能为空")
        self.specs = list(specs)
        self.i = 0
        self._c: dict = {}
        self._factory = client_factory
        self.verbose = verbose
        if verbose:
            print(f"中转顺序: {[s[0] for s in self.specs]}（url/key 不回显）", flush=True)

    @property
    def name(self) -> str:
        return self.specs[self.i][0]

    def client(self):
        name, url, key = self.specs[self.i]
        if name not in self._c:
            if self._factory is not None:
                self._c[name] = self._factory(url, key)
            else:
                from openai import AsyncOpenAI
                self._c[name] = AsyncOpenAI(base_url=url, api_key=key,
                                            timeout=300, max_retries=0)
        return self._c[name]

    def switch(self, from_idx: int) -> bool:
        """从 `from_idx` 切到下一个网关；已被别的协程切过则直接复用（返回 True）。"""
        if self.i != from_idx:
            return True
        if self.i + 1 >= len(self.specs):
            return False
        self.i += 1
        if self.verbose:
            print(f"  [gateway] {self.specs[from_idx][0]} → {self.name}", flush=True)
        return True

    def __repr__(self) -> str:      # 绝不泄露 url / key
        return f"<Gateways names={[s[0] for s in self.specs]} current={self.name!r}>"


# ------------------------------------------------------------------ 解析
def parse_json(content: str) -> dict:
    """从模型输出里抠出 JSON。与 22 / 44 / 45 的 `parse_json()` 逐字节等价。

    截取首个 `{` 到末个 `}`；解析失败时把**非法反斜杠转义加倍**再试一次
    （模型常输出 `\\n` 之外的裸反斜杠）。第二次失败直接抛 `json.JSONDecodeError`，
    由调用方的重试循环接管。
    """
    raw = content[content.find("{"):content.rfind("}") + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', raw))


# ------------------------------------------------------------- 单次调用
async def complete(gw: Gateways, model: str, sem, prompt: str, *,
                   max_tokens: int = 16384, temperature: float = 0.0,
                   max_transient: int = MAX_TRANSIENT,
                   permanent_markers: Sequence[str] = (),
                   allow_switch: bool = True,
                   sleep: Optional[Callable] = None) -> str:
    """发一次 chat completion，返回正文。与 44/45 的 `complete()` 等价。

    行为要点：
      · `max_tokens` 默认 16384 —— 思考型模型给太小会只产思考、正文为空（CLAUDE.md 硬约束）；
      · 正文为空时回退取 `reasoning_content`，两者都空 → `TransientError("空响应")`；
      · `RefusedError` / `PermanentError` **直接抛出，不重试不退避**（永久性失败快速失败）；
      · `GatewayDown` → 换网关并**重置**瞬时计数；无备用网关 → 升为 `PermanentError`；
      · 瞬时错误退避 `2 * n_tr` 秒；连续超过 `max_transient` 次 → 换网关而不是继续退避。
    `sleep` 仅为测试注入（默认 `asyncio.sleep`）。

    `allow_switch=False`：**禁止换网关**，瞬时错误超限直接抛 `PermanentError`。
    用于"目标模型只存在于当前中转"的场合 —— 2026-09-16 实测有三个模型别名只在 primary 可用，
    backup 一律 503。此时换过去只会把全部剩余调用变成 503，
    比在原网关退避重试差得多（复现Top1 的 61 脚本已踩过同一个坑）。
    """
    sleep = asyncio.sleep if sleep is None else sleep
    async with sem:
        n_tr, err = 0, None
        while True:
            idx = gw.i
            try:
                resp = await gw.client().chat.completions.create(
                    model=model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}])
                msg = resp.choices[0].message
                txt = (msg.content or "").strip() or str(
                    getattr(msg, "reasoning_content", "") or "").strip()
                if not txt:
                    raise TransientError("空响应（正文与 reasoning 均为空）")
                return txt
            except (RefusedError, PermanentError):
                raise
            except TransientError as e:
                err = e
            except Exception as e:                       # noqa: BLE001
                err = classify(e, permanent_markers=permanent_markers)
                if is_permanent(err):
                    raise err
                if isinstance(err, GatewayDown):
                    if not allow_switch:
                        raise PermanentError(f"本中转无该模型且禁止切换：{err}")
                    if not gw.switch(idx):
                        raise PermanentError(f"所有中转均无可用渠道：{err}")
                    n_tr = 0
                    continue
            n_tr += 1
            if n_tr > max_transient:                     # 换网关而不是继续退避
                if not allow_switch:
                    raise PermanentError(f"瞬时错误超限且禁止切换中转：{err}")
                if not gw.switch(idx):
                    raise PermanentError(f"瞬时错误超限且无备用中转：{err}")
                n_tr = 0
                continue
            await sleep(2 * n_tr)


# --------------------------------------------------------------- 续跑键
def cache_key(*parts: Any, tag: str = "") -> str:
    """断点续跑键 = 各段以 `|` 拼接后 sha256。

    历史用法（**两套 key 不可互认**，见 DIVERGENCE.md 第 9 组）：
        runner.py          `cache_key(model_id, prompt_ver, item_id, sample_idx, tag=RUN_TAG)`
        49_rubric_lint.py  `cache_key(model, PROMPT_VER, criterion_id)`
    44/45 不做 hash，直接用明文 `f"{criterion_id}_M0"` 当键 —— 用 `plain_key()`。
    """
    base = "|".join(str(p) for p in parts)
    if tag:
        base += f"|{tag}"
    return hashlib.sha256(base.encode()).hexdigest()


def plain_key(*parts: Any, sep: str = "_") -> str:
    """明文续跑键（44/45 口径：`f"{criterion_id}_M0"`）。可读，便于人工核查缺口。"""
    return sep.join(str(p) for p in parts)


def resume_keys(path: Any, *, field: str = "key",
                keep_status: Optional[Iterable[str]] = ("ok",)) -> Set[str]:
    """从已落盘的 jsonl 收集"已完成"的续跑键，重启只补缺口。

    `keep_status=("ok",)`（默认）只把 status 为 ok 的记为已完成，失败项会被重跑；
    `keep_status=None` 表示不看 status，出现过即算完成（runner 的 `scan_done` 语义
    是"status 不在 redo 集合里就算完成"，等价于传入需要保留的 status 集合）。
    坏行静默跳过（模型落盘文件可能有半行）。**用唯一键计数判断完整性，不要数行数** ——
    重复写入会让行数虚高（CLAUDE.md 已记录过 31/33 被误判成 33/33 的事故）。
    """
    done: Set[str] = set()
    p = Path(path)
    if not p.exists():
        return done
    keep = None if keep_status is None else set(keep_status)
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if field not in r:
                continue
            if keep is None or r.get("status") in keep:
                done.add(r[field])
            else:
                done.discard(r[field])       # 同键后写覆盖：最新一条失败 → 需要重跑
    return done


# --------------------------------------------------------------- 进程锁
def pid_alive(pid: int) -> bool:
    """pid 对应的进程是否活着（`kill(pid, 0)`；`EPERM` 也算活，是别人的进程）。"""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError as e:
        return e.errno == errno.EPERM
    return True


class ProcessLock:
    """每个 (任务, 分片) 一个锁文件存 pid：**持锁进程活着就跳过、已死则夺锁**。

    为什么必须有（CLAUDE.md 实测教训）：harness 杀父进程时子进程常存活，
    不加锁的话重启会叠出多个进程并发写同一目标，产生重复记录 ——
    温度 0 下甚至给出冲突结果。注意进程锁**只防脏数据、不防进程堆积**，
    launcher 还要在启动前清孤儿，两个问题分开治。

    用法：
        lock = ProcessLock(path)
        if not lock.acquire():
            print(f"已有活进程 pid={lock.holder} 在跑，跳过"); return
        try:  ...  finally:  lock.release()
    或 `with ProcessLock(path) as lock:`（获取失败抛 `RuntimeError`）。
    """

    def __init__(self, path: Any) -> None:
        self.path = Path(path)
        self.holder: Optional[int] = None
        self.acquired = False

    def _read_pid(self) -> Optional[int]:
        try:
            txt = self.path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            return None
        m = re.match(r"^(\d+)", txt)
        return int(m.group(1)) if m else None

    def acquire(self) -> bool:
        """拿锁。持锁进程活着 → 返回 False 并把它的 pid 放进 `self.holder`。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pid = self._read_pid()
        if pid is not None and pid != os.getpid() and pid_alive(pid):
            self.holder = pid
            return False
        # 陈旧锁（pid 已死 / 文件损坏 / 是自己）→ 夺锁
        self.path.write_text(f"{os.getpid()}\n{time.strftime('%Y-%m-%dT%H:%M:%S')}\n",
                             encoding="utf-8")
        self.holder = os.getpid()
        self.acquired = True
        return True

    def release(self) -> None:
        """只在锁确实归自己时删文件，避免误删别人夺去的锁。"""
        if not self.acquired:
            return
        if self._read_pid() == os.getpid():
            try:
                self.path.unlink()
            except OSError:
                pass
        self.acquired = False

    def __enter__(self) -> "ProcessLock":
        if not self.acquire():
            raise RuntimeError(f"锁 {self.path} 被活进程 pid={self.holder} 持有")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


def kill_orphans(pattern: str, *, sig: int = signal.SIGTERM,
                 exclude_self: bool = True) -> List[int]:
    """按命令行正则清理残留同名进程（launcher 启动前的"清孤儿"步骤）。

    只用 `ps` 读命令行，不依赖 psutil。返回被发信号的 pid 列表。
    **谨慎使用**：pattern 写宽了会杀到不该杀的进程，务必带上脚本名与分片标识。
    """
    import subprocess
    rx = re.compile(pattern)
    me = os.getpid()
    out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout
    killed: List[int] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_s, _, cmd = line.partition(" ")
        if not pid_s.isdigit():
            continue
        pid = int(pid_s)
        if exclude_self and pid == me:
            continue
        if rx.search(cmd):
            try:
                os.kill(pid, sig)
                killed.append(pid)
            except OSError:
                pass
    return killed
