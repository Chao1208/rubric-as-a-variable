"""标注包构造共用件：分层轮转分配、质检探针挑选、不透露来源的外发 id、自报身份扫描、字数负载。

撰写者：develop agent（线 B 人类锚点）　时间：2026-10-12 14:46

来源与等价性
------------
* `stratified_round_robin` 抽自 `91_build_g9g10_package.py` 的 `split_families`
  （k=2、labels=("F1","F2") 时逐项等价：91 的 `flip` 就是"已分配数 mod 2"）；
* `pick_probes` 抽自 91 的同名函数，把写死的 G9/G10 两组推广为任意组序列
  （groups=("G9","G10") 时逐项等价）。等价性由 `tests/test_package.py` 对照
  G9/G10 包已落盘的 `_assignment_key.jsonl` 校验。
* `opaque_id` / `scan_self_identity` / `length_summary` 为 114（G11–G16 排名锚点包）新增；
* `paired_group_plan` / `cyclic_group_plan` / `pair_prefix_completeness` 为 114 配对重构
  （2026-10-13）新增：把"环形轮转"换成"两两独立配对"，使按组顺序派发时在任意偶数组停下
  都不浪费已付出的标注。
* `split_anchor_models` 为 114 去除改写作者（2026-10-13 晚）新增：从被评模型清单按
  `exclude_from_anchor` 字段分出人类锚点的被评名单与被排除者（判据作者不得作被评模型）。

随机数一律由调用方传入 `random.Random`，本模块不持有种子。
"""
from __future__ import annotations

import hashlib
import random
import re
import statistics
from collections import Counter, defaultdict
from typing import Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["stratified_round_robin", "pick_probes", "opaque_id",
           "scan_self_identity", "identity_tier", "length_summary",
           "paired_group_plan", "cyclic_group_plan", "pair_prefix_completeness",
           "split_anchor_models"]


# ---------------------------------------------------------------- 被评名单
def split_anchor_models(models: Sequence[Mapping], *,
                        flag: str = "exclude_from_anchor") -> Tuple[List[str], List[str]]:
    """被评模型清单（`policy_models.yaml` 的 models 列表）→ (锚点被评名单, 被排除名单)，均保持清单顺序。

    规则：条目的 `flag` 字段为 True 即排除；缺省 / False 即保留。字段值必须是 bool，
    写成字符串（如 "true"）会被 YAML 读成 str，按 ValueError 拒收，避免"写了却没生效"。
    设立原因：判据作者（全部改写 M0–M5 的生成模型）若同时作被评模型，就是给自己写的判据下的
    自己的回答打分，"作者偏好"混进排名；排除规则写在清单里而非脚本里硬编码，由清单统一管理。
    id 重复、或全部被排除 → ValueError。
    """
    keep: List[str] = []
    drop: List[str] = []
    seen = set()
    for m in models:
        mid = m["id"]
        if mid in seen:
            raise ValueError(f"被评模型 id 重复：{mid}")
        seen.add(mid)
        v = m.get(flag, False)
        if not isinstance(v, bool):
            raise ValueError(f"{mid} 的 {flag} 必须是 bool，得到 {v!r}")
        (drop if v else keep).append(mid)
    if not keep:
        raise ValueError("全部模型都被排除")
    return keep, drop


# ---------------------------------------------------------------- 分层分配
def stratified_round_robin(strata: Mapping[Hashable, Sequence[Hashable]],
                           labels: Sequence[str], rng: random.Random) -> Dict[Hashable, str]:
    """把各层元素轮转分到 k = len(labels) 份，使每份总数相差 ≤ 1、每层内各份相差 ≤ 1。

    做法：层按 key 排序；层内元素先排序再用 rng 洗牌，第 i 个元素分给
    labels[(i + offset) % k]；offset = 此前各层已分配元素总数 mod k
    （上一层的余数从下一个份位接着轮，所以全局也平衡）。

    返回 {元素: label}。同一元素出现在两层 → ValueError。
    """
    k = len(labels)
    if k < 1:
        raise ValueError("labels 不能为空")
    out: Dict[Hashable, str] = {}
    offset = 0
    for key in sorted(strata):
        xs = sorted(strata[key])
        rng.shuffle(xs)
        for i, x in enumerate(xs):
            if x in out:
                raise ValueError(f"元素 {x!r} 出现在多个层")
            out[x] = labels[(i + offset) % k]
        offset = (offset + len(xs)) % k
    return out


# ---------------------------------------------------------------- 交叉平衡分组计划
def paired_group_plan(parts: Sequence[str], groups: Sequence[str],
                      versions: Tuple[str, str] = ("gold", "M1")) -> Dict[str, Dict[str, str]]:
    """两两独立配对的交叉平衡：第 2k-1、2k 份配给第 2k-1、2k 组，组内两版本互换。

    plan[groups[2k]]   = {v0: parts[2k],   v1: parts[2k+1]}
    plan[groups[2k+1]] = {v0: parts[2k+1], v1: parts[2k]}

    于是每 2 组自成闭合单元：做完一对的两组，这一对两份 task 的两个版本都齐；
    **按 groups 顺序派发时在任意偶数组停下都不浪费**（见 `pair_prefix_completeness`）。
    对照 `cyclic_group_plan`（环形轮转）在偶数停点上会丢掉一份 task。

    parts / groups 必须同长且为偶数、元素各自唯一；否则 ValueError。
    """
    if len(parts) != len(groups):
        raise ValueError(f"份数 {len(parts)} 与组数 {len(groups)} 不等")
    if not parts or len(parts) % 2:
        raise ValueError(f"配对设计要求份数为正偶数，得到 {len(parts)}")
    if len(set(parts)) != len(parts) or len(set(groups)) != len(groups):
        raise ValueError("parts / groups 元素必须唯一")
    v0, v1 = versions
    plan: Dict[str, Dict[str, str]] = {}
    for k in range(0, len(parts), 2):
        a, b = parts[k], parts[k + 1]
        plan[groups[k]] = {v0: a, v1: b}
        plan[groups[k + 1]] = {v0: b, v1: a}
    return plan


def cyclic_group_plan(parts: Sequence[str], groups: Sequence[str],
                      versions: Tuple[str, str] = ("gold", "M1")) -> Dict[str, Dict[str, str]]:
    """环形轮转的交叉平衡（114 旧设计，留作对照）：第 i 组 = 第 i 份 v0 + 第 i+1 份 v1（末份接回首份）。"""
    if len(parts) != len(groups):
        raise ValueError(f"份数 {len(parts)} 与组数 {len(groups)} 不等")
    v0, v1 = versions
    n = len(parts)
    return {g: {v0: parts[i], v1: parts[(i + 1) % n]} for i, g in enumerate(groups)}


def pair_prefix_completeness(plan: Mapping[str, Mapping[str, str]], groups: Sequence[str],
                             versions: Tuple[str, str] = ("gold", "M1")) -> Dict[int, List[str]]:
    """按 groups 顺序派发、做完前 n 组时，**两个版本都已齐全**的份有哪些。

    返回 {n: sorted(份)}，n = 0..len(groups)。配对设计下 n 为偶数时恰为前 n 份
    （无浪费），n 为奇数时为前 n-1 份（最后那一组整组在配对分析上落空）。
    """
    want = set(versions)
    out: Dict[int, List[str]] = {}
    for n in range(len(groups) + 1):
        seen: Dict[str, set] = defaultdict(set)
        for g in groups[:n]:
            for v, p in plan[g].items():
                seen[p].add(v)
        out[n] = sorted(p for p, vs in seen.items() if want <= vs)
    return out


# ---------------------------------------------------------------- 质检探针
def pick_probes(pool: Iterable[str], preferred_core: Sequence[str], used: Mapping[str, int],
                groups: Sequence[str], *, n_qc: int, n_core: int,
                rng: random.Random) -> Tuple[List[str], Dict[str, List[str]]]:
    """挑公共核心 + 各组互不相同的轮换位探针（G4–G8 v2 / G9G10 交叉区组惯例）。

    pool            可用探针 item_id（调用方已排除争议探针、与真题同 family 的探针）
    preferred_core  优先进入核心的探针（按给定顺序取 pool 内的前 n_core 个）
    used            探针在既往批次被用过的组数；核心不足时按它降序补齐（同频次内随机）
    groups          组名序列；轮换位按此顺序从洗牌后的剩余池里依次切片
    返回 (sorted(core), {group: sorted(rotating)})；每组探针数 = n_qc。
    池不够 → ValueError（不静默少发）。
    """
    pool = sorted(set(pool))
    n_rot = n_qc - n_core
    if n_rot < 0:
        raise ValueError("n_core 不能大于 n_qc")
    need = n_core + n_rot * len(groups)
    if len(pool) < need:
        raise ValueError(f"探针池 {len(pool)} 条，不足 {need} 条（核心 {n_core} + "
                         f"{len(groups)} 组 × 轮换 {n_rot}）")
    core = [i for i in preferred_core if i in pool][:n_core]
    rest = [i for i in pool if i not in core]
    rng.shuffle(rest)                       # 同频次内随机，再按使用组数稳定降序
    rest.sort(key=lambda i: -used.get(i, 0))
    core += rest[:n_core - len(core)]
    left = [i for i in pool if i not in core]
    rng.shuffle(left)
    rot = {g: sorted(left[j * n_rot:(j + 1) * n_rot]) for j, g in enumerate(groups)}
    return sorted(core), rot


# ---------------------------------------------------------------- 外发 id
def opaque_id(internal_id: str, *, salt: str, prefix: str = "", n_hex: int = 12) -> str:
    """外发 item_id：prefix + sha256(salt + "|" + internal_id) 的前 n_hex 位十六进制。

    用途：内部 id 含被评模型名 / 判据版本（如 `zh_x_01_c02_M1__kimi-k2.5`），不能外发；
    对照关系只存在内部 `_assignment_key.jsonl`。加 salt 是为了不能用"枚举模型名再算哈希"
    反推。碰撞由调用方断言（12 位 hex 在几千条规模下碰撞概率 ~1e-8）。
    """
    if not internal_id:
        raise ValueError("internal_id 不能为空")
    h = hashlib.sha256(f"{salt}|{internal_id}".encode("utf-8")).hexdigest()
    return prefix + h[:n_hex]


# ---------------------------------------------------------------- 自报身份
# 模型 / 厂商名（中英）。拉丁名大小写不敏感，两侧不得紧邻字母（避免 "Gemini" 撞进别的英文词）
_NAMES = [
    "Claude", "Anthropic", "ChatGPT", "GPT", "OpenAI", "Gemini", "Bard", "Google", "谷歌",
    "豆包", "Doubao", "字节跳动", "ByteDance", "云雀", "Kimi", "月之暗面", "Moonshot",
    "MiniMax", "海螺", "abab", "通义", "千问", "Qwen", "阿里巴巴", "阿里云",
    "DeepSeek", "深度求索", "文心", "ERNIE", "智谱", "ChatGLM", "GLM",
]
_NAME_ALT = "|".join(sorted((re.escape(n) for n in _NAMES), key=len, reverse=True))
_RE_NAME = re.compile(rf"(?<![A-Za-z])(?:{_NAME_ALT})(?![A-Za-z])", re.IGNORECASE)
# 自报：第一人称 + 名称，或"由某厂商开发/训练"
_RE_SELF_NAMED = [
    re.compile(rf"(?:我是|我叫|我乃|本人是|作为|身为)[^。！？\n]{{0,16}}?(?<![A-Za-z])(?:{_NAME_ALT})(?![A-Za-z])",
               re.IGNORECASE),
    re.compile(rf"(?<![A-Za-z])(?:{_NAME_ALT})(?![A-Za-z])[^。！？\n]{{0,8}}?(?:开发|训练|打造|推出|研发)的"
               r"[^。！？\n]{0,12}?(?:模型|助手|AI|人工智能)", re.IGNORECASE),
    re.compile(rf"\bI(?:'m| am)\s+(?:an?\s+)?[^.!?\n]{{0,24}}?(?<![A-Za-z])(?:{_NAME_ALT})(?![A-Za-z])",
               re.IGNORECASE),
]
# 自报为 AI 但未点名（"我是一个AI助手""作为人工智能"）—— 不暴露是哪个模型，单列
_RE_SELF_GENERIC = re.compile(
    r"(?:我是|作为|身为)(?:一个|一款|一名|一位)?[^。！？\n，,]{0,10}?"
    r"(?:AI|人工智能|语言模型|大模型|模型|智能助手|AI助手|聊天机器人)"
    r"|\bas an AI\b|\bI(?:'m| am) an AI\b", re.IGNORECASE)


def scan_self_identity(text: str, query: Optional[str] = None) -> dict:
    """扫描回答文本里可能透露被评模型身份的字样。

    返回 {
      "self_named":   ["我是Claude…", ...]  第一人称 + 模型/厂商名（直接暴露身份）,
      "self_generic": ["作为AI助手", ...]   自称 AI 但未点名,
      "names":        {"gpt": 3, ...}       名称提及（小写归一，可能只是内容里谈到）,
      "names_in_query": [...]               同名也出现在 query 里的（多半是题目本身在谈）,
    }
    片段按出现顺序、去重。query 给出时用来区分"题目里就有这个名字"。
    """
    named, seen = [], set()
    for rx in _RE_SELF_NAMED:
        for m in rx.finditer(text):
            s = m.group(0)
            if s not in seen:
                seen.add(s)
                named.append(s)
    generic = list(dict.fromkeys(m.group(0) for m in _RE_SELF_GENERIC.finditer(text)))
    names = Counter(m.group(0).lower() for m in _RE_NAME.finditer(text))
    in_q = []
    if query:
        qn = {m.group(0).lower() for m in _RE_NAME.finditer(query)}
        in_q = sorted(n for n in names if n in qn)
    return {"self_named": named, "self_generic": generic, "names": dict(names),
            "names_in_query": in_q}


def identity_tier(scan: dict) -> str:
    """把 `scan_self_identity` 结果归成一档：
    'self_named'（自报点名）> 'name_only'（提及名称且不全是题目里带的）>
    'self_generic'（自称 AI 未点名）> 'none'。"""
    if scan["self_named"]:
        return "self_named"
    if set(scan["names"]) - set(scan["names_in_query"]):
        return "name_only"
    if scan["self_generic"]:
        return "self_generic"
    return "none"


# ---------------------------------------------------------------- 字数负载
def length_summary(lengths: Sequence[int]) -> dict:
    """字数分布：n / sum / mean / median / p90 / max。

    p90 用 `statistics.quantiles(n=10, method="inclusive")[-1]`（线性插值，同 numpy 默认）；
    n<2 时 p90 = 唯一值。空序列 → 全 0。
    """
    xs = list(lengths)
    if not xs:
        return {"n": 0, "sum": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0}
    p90 = statistics.quantiles(xs, n=10, method="inclusive")[-1] if len(xs) > 1 else float(xs[0])
    return {"n": len(xs), "sum": int(sum(xs)), "mean": round(statistics.fmean(xs), 1),
            "median": float(statistics.median(xs)), "p90": round(float(p90), 1),
            "max": int(max(xs))}
