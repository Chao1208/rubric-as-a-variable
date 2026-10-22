"""jsonl / csv 读写、续跑式 append、原子写、`items.jsonl` 元数据 join。

撰写者：develop agent　时间：2026-09-10 18:25

坏行策略与 csv 表头来源在原脚本里相反（49 跳过坏行 / 51 抛异常；48 用键的并集 /
49 用第一行的键），见 DIVERGENCE.md 第 7 组。本模块的默认值选"更严 + 更全"的那一侧，
在结构齐整的干净文件上与两边产出相同，故不改变任何现有脚本的落盘结果。
"""
from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

PathLike = Any          # str | os.PathLike，3.9 下不写联合类型以免误用系统解释器


# ------------------------------------------------------------------- jsonl
#: 稳定性臂解析件读入时的剔除名单 {(assignee, wave)}（只由 `stability_exclusion` 设置；默认空 = 不剔除，原行为）
_STAB_EXCLUDE: frozenset = frozenset()


def _norm_exclude(exclude: Optional[Iterable]) -> frozenset:
    """[(assignee, wave), ...] → frozenset{(str, int)}；None / 空 → 空集。"""
    return frozenset((str(a), int(w)) for a, w in (exclude or ()))


def drop_assignee_wave(records: Iterable[dict], exclude: Optional[Iterable]) -> Iterator[dict]:
    """去掉 `(r["assignee"], r["wave"]) ∈ exclude` 的记录（其余原序保留）；`exclude` 为 None / 空时原样产出。

    撰写者：develop agent（稳定性臂 a02 敏感性）　时间：2026-10-21 18:40
    用途：标注员 × 波次剔除敏感性（143）。缺 assignee 或 wave 字段的记录不剔除。"""
    ex = _norm_exclude(exclude)
    for r in records:
        if ex and "assignee" in r and "wave" in r and (str(r["assignee"]), int(r["wave"])) in ex:
            continue
        yield r


@contextmanager
def stability_exclusion(exclude: Optional[Iterable]):
    """上下文内，`iter_jsonl`（及经它读的 `read_jsonl` 等）读**稳定性臂公开解析件**（文件名匹配
    `stability_wave<波号>_<YYYYMMDD>.jsonl`）时剔除 `exclude = [(assignee, wave), ...]` 的记录；离开后恢复。

    撰写者：develop agent（稳定性臂 a02 敏感性）　时间：2026-10-21 18:40
    用途：143 以函数调用方式复用 94 / 100 / 101 / 118 / 123 / 126 的 compute（它们都经 `libio.iter_jsonl` 读稳定性臂），
    不改这些脚本即可得到剔除口径。只作用于稳定性臂文件，主批次、judge 结果等其他文件不受影响；
    `exclude` 为 None / 空时与不进入上下文完全相同（默认口径逐位不变）。不可嵌套使用（内层会覆盖外层）。"""
    global _STAB_EXCLUDE
    old = _STAB_EXCLUDE
    _STAB_EXCLUDE = _norm_exclude(exclude)
    try:
        yield _STAB_EXCLUDE
    finally:
        _STAB_EXCLUDE = old


def iter_jsonl(path: PathLike, *, on_error: str = "raise",
               exclude: Optional[Iterable] = None) -> Iterator[dict]:
    """逐行读 jsonl（生成器）。空行跳过。

    `on_error="raise"`（默认，= 51_merge_876.py 的严格口径）坏行抛 `json.JSONDecodeError`；
    `on_error="skip"`（= 49_rubric_lint.py / 47 / 48 / G1）坏行静默跳过。
    读定版数据用 raise（坏行必须炸），读模型落盘的 jsonl 用 skip（可能有半行）。
    `exclude`（2026-10-21 develop agent（稳定性臂 a02 敏感性）加）：[(assignee, wave), ...]，给定时剔除这些记录
    （`drop_assignee_wave`）；缺省 None 时，若处于 `stability_exclusion` 上下文且 `path` 是稳定性臂解析件，用上下文的名单，
    否则不剔除（= 原行为）。
    """
    if on_error not in ("raise", "skip"):
        raise ValueError(f"on_error 只能是 raise/skip，得到 {on_error!r}")
    if exclude is None and _STAB_EXCLUDE and _STAB_RE.match(Path(path).name):
        exclude = _STAB_EXCLUDE
    ex = _norm_exclude(exclude)

    def _lines():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if on_error == "raise":
                        raise
                    continue
    if not ex:
        yield from _lines()
    else:
        yield from drop_assignee_wave(_lines(), ex)


def read_jsonl(path: PathLike, *, on_error: str = "raise") -> List[dict]:
    """读整个 jsonl 为 list。参数同 `iter_jsonl`。"""
    return list(iter_jsonl(path, on_error=on_error))


def write_jsonl(path: PathLike, rows: Iterable[dict], *, atomic: bool = False) -> int:
    """整体写 jsonl（覆盖），返回写入行数。`atomic=True` 时先写临时文件再 rename。"""
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    text = "".join(l + "\n" for l in lines)
    if atomic:
        atomic_write_text(path, text)
    else:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return len(lines)


class JsonlAppender:
    """逐行 append + 立即 flush 的续跑写法（长任务被腰斩时已写的行不丢）。

    用法：
        with JsonlAppender(path) as w:
            for rec in ...:
                w.write(rec)

    注意 `flush()` 只把 python 缓冲交给 OS；`fsync=True` 才落到磁盘（慢，默认关）。
    本盘是 exFAT，掉盘风险高，长任务建议开 `fsync=True`。
    """

    def __init__(self, path: PathLike, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self.fsync = fsync
        self._f = None
        self.n = 0

    def __enter__(self) -> "JsonlAppender":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        return self

    def write(self, rec: dict) -> None:
        assert self._f is not None, "JsonlAppender 未进入 with 块"
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()
        if self.fsync:
            os.fsync(self._f.fileno())
        self.n += 1

    def __exit__(self, *exc: Any) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


# --------------------------------------------------------------------- csv
def write_csv(path: PathLike, rows: Sequence[dict], fields: Optional[Sequence[str]] = None,
              *, fields_from: str = "union", extrasaction: str = "ignore") -> int:
    """写 csv，返回写入的数据行数。`rows` 为空时**不建文件**（与 48/49 一致）。

    `fields=None` 时表头来源由 `fields_from` 决定：
        "union"（默认，= 48_rank_flip.py）全部行键的并集，按首次出现序 ——
            `rank_flip_ablation.csv` 把键不同的两组行拼在一起写，必须用并集；
        "first"（= 49_rubric_lint.py / G1）只取第一行的键。
    `extrasaction="ignore"`（= 49）在显式给 `fields` 且行里有额外键时必需；
    并集 ⊇ 任一行的键，故它在 `fields=None` 时不会吞字段。
    """
    if not rows:
        return 0
    if fields_from not in ("union", "first"):
        raise ValueError(f"fields_from 只能是 union/first，得到 {fields_from!r}")
    if fields is None:
        if fields_from == "union":
            fields = list(dict.fromkeys(k for r in rows for k in r))
        else:
            fields = list(rows[0].keys())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction=extrasaction)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# ---------------------------------------------------------------- 原子写
def atomic_write_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    """同目录临时文件 + `os.replace` 原子替换：中途被杀不会留半个文件。

    本盘为 exFAT，不支持符号链接但支持 rename；临时文件必须与目标**同目录**
    （跨卷 rename 不是原子操作）。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix="." + p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(p))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_json(path: PathLike, obj: Any, *, indent: int = 1,
                      default: Optional[Callable] = None) -> None:
    """原子写 json（`ensure_ascii=False`，默认 `indent=1` 与 46/48 一致）。"""
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent,
                                       default=default))


# ------------------------------------------------- 元数据装载与 items.jsonl join
def load_items(path: PathLike, *, add_strength: bool = True) -> Dict[str, dict]:
    """`items.jsonl` → `{item_id: 元数据}`。

    `add_strength=True`（默认）时追加 `strength` 字段 = `item_id.rsplit("__",1)[1]`，
    与 34/37/48 的 `load_meta()` 一致（它们各自在读入时补了这一列）。
    """
    out: Dict[str, dict] = {}
    for d in iter_jsonl(path):
        if add_strength:
            d["strength"] = d["item_id"].rsplit("__", 1)[1]
        out[d["item_id"]] = d
    return out


def task_universe(items_path: PathLike) -> List[str]:
    """`items.jsonl` 全部判定项的 task 集合（排序）——任务簇 bootstrap 的固定簇全集（`stats.joint_cluster_bootstrap(universe=…)`）。

    撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:35（v0.6 数学家复审 n8）。task = `ids.task_id_of(item_id)`。"""
    from lib import ids
    return sorted({ids.task_id_of(d["item_id"]) for d in iter_jsonl(items_path)})


def load_criterion_text(rubrics_path: PathLike, mutations_path: PathLike) -> Dict[str, str]:
    """`criterion_id → 判据原文`。gold 优先，mutation 用 `setdefault` 兜底（51 口径）。"""
    out: Dict[str, str] = {}
    for r in iter_jsonl(rubrics_path):
        out[r["criterion_id"]] = r["text"]
    for m in iter_jsonl(mutations_path):
        out.setdefault(m["mutation_id"], m["text"])
    return out


def load_polarity_anchor(items: Dict[str, dict], rubrics_path: PathLike,
                         mutations_path: PathLike) -> tuple:
    """→ `(pol, anch)`：`item_id → polarity` 与 `item_id → 是否有事实锚点`（48 口径）。

    索引规则照搬 `48_rank_flip.py.load_meta()`：
      · gold  取 `rubrics.jsonl` 的 `polarity` / `has_fact_anchor`；
      · M5    按 `("M5", mutation_id)` 取 polarity，**anchor 恒 False**
              （M5 无对应 gold family，anchor 加权时权重恒 1）；
      · M1–M4 按 `(variant_type, family_id)` 取 polarity，anchor 沿用同族 gold 的值。
    """
    gold_pol, gold_anchor = {}, {}
    for r in iter_jsonl(rubrics_path):
        gold_pol[r["criterion_id"]] = r["polarity"]
        gold_anchor[r["criterion_id"]] = bool(r.get("has_fact_anchor"))
    mut_pol = {}
    for m in iter_jsonl(mutations_path):
        key = ("M5", m["mutation_id"]) if m["variant_type"] == "M5" \
            else (m["variant_type"], m["family_id"])
        mut_pol[key] = m["polarity"]
    pol, anch = {}, {}
    for iid, d in items.items():
        vt = d["variant_type"]
        if vt == "gold":
            pol[iid] = gold_pol[d["criterion_id"]]
            anch[iid] = gold_anchor[d["criterion_id"]]
        elif vt == "M5":
            pol[iid] = mut_pol[("M5", d["criterion_id"])]
            anch[iid] = False
        else:
            pol[iid] = mut_pol[(vt, d["family_id"])]
            anch[iid] = gold_anchor.get(d["criterion_id"], False)
    return pol, anch


def load_responses(path: PathLike) -> Dict[str, dict]:
    """`responses.jsonl` → `{response_id: {task_id, tier, model}}`（48 口径）。"""
    return {r["response_id"]: {"task_id": r["task_id"], "tier": r["tier"],
                               "model": r["model"]}
            for r in iter_jsonl(path)}


def join_items(rows: Iterable[dict], items: Dict[str, dict],
               fields: Sequence[str] = ("task_id", "family_id", "variant_type",
                                        "response_id", "criterion_id"),
               *, key: str = "item_id", prefix: str = "",
               on_missing: str = "raise") -> List[dict]:
    """把 `items.jsonl` 的元数据 join 到任意带 `item_id` 的行上（22 个脚本都在做这件事）。

    `on_missing`：`"raise"` 抛 KeyError（默认）/ `"skip"` 丢弃该行 / `"none"` 填 None。
    `prefix` 非空时列名加前缀，避免覆盖原行同名字段 ——
    **人工终标文件的 `task_id` 是标注平台任务号，与 items 的真 task 撞名**
    （见 `ids.true_task_id` 的警告），join 它时务必传 `prefix="item_"` 或先删原字段。
    """
    if on_missing not in ("raise", "skip", "none"):
        raise ValueError(f"on_missing 只能是 raise/skip/none，得到 {on_missing!r}")
    out: List[dict] = []
    for r in rows:
        meta = items.get(r[key])
        if meta is None:
            if on_missing == "raise":
                raise KeyError(f"{r[key]!r} 不在 items.jsonl 中")
            if on_missing == "skip":
                continue
            meta = {}
        new = dict(r)
        for f in fields:
            new[prefix + f] = meta.get(f)
        out.append(new)
    return out


# ------------------------------------------------------- judge 结果文件读取
def latest_by_key(records: Iterable[dict], key: str = "key") -> Dict[str, dict]:
    """同键后写覆盖（redo 语义）：`{key 值: 最后一条记录}`。33–38/43/47/48 的公共部分。"""
    out: Dict[str, dict] = {}
    for r in records:
        out[r[key]] = r
    return out


def load_judge_verdicts(path: PathLike, keep: Optional[Iterable[str]] = None, *,
                        label: str = "raw", dedup: str = "key",
                        on_error: str = "raise", drop_ca: bool = False) -> Dict[str, str]:
    """读某模型的 `results.jsonl` → `{item_id: verdict}`，只留 `status == "ok"`。

    默认值 = 33/34/35/38/43 的 `judge_labels` / `judge_verdicts`（五份逐行等价的实现）。
    各参数对应的历史调用方（见 DIVERGENCE.md 第 3 组）：
        keep=None                    36_rubric_sensitivity_by_model（全量，不过滤）
        label="zh", drop_ca=True     47_attribution / 46_mixed_effects / G1（映射为中文并丢弃非 MET/UNMET）
        on_error="skip"              47 / 48 / G1（容忍半行）
        dedup="item_id"              **仅** G1 —— 它按 item_id 后写覆盖而不是按 key。
                                     k=1 主网格下与 `dedup="key"` 同结果；
                                     noisefloor（同 item 5 次判定、5 个不同 key）下不同，
                                     多抽样数据请改用 `draws_by_item()`。
    """
    if label not in ("raw", "zh"):
        raise ValueError(f"label 只能是 raw/zh，得到 {label!r}")
    if dedup not in ("key", "item_id"):
        raise ValueError(f"dedup 只能是 key/item_id，得到 {dedup!r}")
    keepset = None if keep is None else set(keep)
    recs: Dict[str, dict] = {}
    for r in iter_jsonl(path, on_error=on_error):
        if keepset is not None and r.get("item_id") not in keepset:
            continue
        recs[r[dedup]] = r
    out: Dict[str, str] = {}
    for r in recs.values():
        if r.get("status") != "ok":
            continue
        v = r.get("verdict")
        if drop_ca and v not in ("MET", "UNMET"):
            continue
        out[r["item_id"]] = {"MET": "满足", "UNMET": "不满足",
                             "CANNOT_ASSESS": "无法判定"}[v] if label == "zh" else v
    return out


def draws_by_item(path: PathLike, keep: Optional[Iterable[str]] = None, *,
                  label: str = "raw", on_error: str = "raise",
                  drop_ca: bool = False) -> Dict[str, List[str]]:
    """同 item 多次判定 → `{item_id: [verdict, ...]}`（37_noise_floor / 47 的 noisefloor 读法）。

    先按 `key` 去重（同一次抽样重跑取最新），再按 item_id 聚成 list。
    **顺序 = 去重后字典的插入序**，不是抽样序号序；只做"重测不一致率"这类
    对顺序不敏感的统计（37 的 `disc` / `cross` 都是无序两两比较）。
    """
    keepset = None if keep is None else set(keep)
    recs: Dict[str, dict] = {}
    for r in iter_jsonl(path, on_error=on_error):
        if keepset is not None and r.get("item_id") not in keepset:
            continue
        recs[r["key"]] = r
    out: Dict[str, List[str]] = defaultdict(list)
    for r in recs.values():
        if r.get("status") != "ok":
            continue
        v = r.get("verdict")
        if drop_ca and v not in ("MET", "UNMET"):
            continue
        out[r["item_id"]].append({"MET": "满足", "UNMET": "不满足",
                                  "CANNOT_ASSESS": "无法判定"}[v] if label == "zh" else v)
    return dict(out)


def status_counts(path: PathLike, *, on_error: str = "raise") -> Dict[str, int]:
    """`{status: 次数}`，按 `key` 去重后统计（与 `draws_by_item` 同一去重口径）。

    用途：报告"覆盖率不足"的**真实成因**。历史上 `37_noise_floor.py` 写死了
    "缺口是终态 refused（输入侧内容过滤）"，而实测两个 noisefloor 臂 refused 均为 0、
    缺口是 error + invalid —— 这类断言必须由数据产出，不能手写。
    """
    recs: Dict[str, dict] = {}
    for r in iter_jsonl(path, on_error=on_error):
        recs[r["key"]] = r
    out: Dict[str, int] = defaultdict(int)
    for r in recs.values():
        out[str(r.get("status"))] += 1
    return dict(out)


# ------------------------------------------------------- 正式批解析件发现
#: 53 的真题解析件命名：batch4k_g<组号>_<YYYYMMDD>.jsonl（g1g2_final 等派生件不匹配）
_BATCH_RE = re.compile(r"^batch4k_g(\d+)_(\d{8})\.jsonl$")


def latest_batch_files(dirpath: PathLike, groups: Optional[Iterable[str]] = None) -> Dict[str, Path]:
    """自动发现正式批解析件，每组取日期戳最新的一份 → `{"G1": Path, ...}`，按组号升序。

    撰写者：develop agent（主 session 派发）　时间：2026-10-09 20:35
    用途：96 / 97 在新批次（G7、G8…）回收后直接重跑，不在脚本里写死批次列表。
    `groups` 给定时只返回这些组（大小写不敏感，如 ["G1","g5"]）；请求的组不存在则 KeyError。
    同组多份时取 8 位日期戳字典序最大者（= 最新，例：G2 的 20260916 补齐件优先于 20260915）。
    """
    found: Dict[int, tuple] = {}
    for p in Path(dirpath).iterdir():
        m = _BATCH_RE.match(p.name)
        if not m:
            continue
        g, stamp = int(m.group(1)), m.group(2)
        if g not in found or stamp > found[g][0]:
            found[g] = (stamp, p)
    out = {f"G{g}": found[g][1] for g in sorted(found)}
    if groups is None:
        return out
    want = [str(x).upper() for x in groups]
    missing = [g for g in want if g not in out]
    if missing:
        raise KeyError(f"未找到解析件：{missing}（已有 {list(out)}）")
    return {g: out[g] for g in sorted(want, key=lambda s: int(s[1:]))}


# ------------------------------------------------------- 稳定性臂解析件发现
#: 89/95/119 的公开解析件命名：stability_wave<波号>_<YYYYMMDD>.jsonl（与 94 的 HUMAN_GLOB 同一组文件）
_STAB_RE = re.compile(r"^stability_wave(\d+)_(\d{8})\.jsonl$")
#: 94 的产出命名：94_fidelity_<面板>_w<波号串>.json（如 v12_w123 = 面板 v1.2、第 1–3 波）
_FID_RE = re.compile(r"^94_fidelity_(v\d+)_w(\d+)\.json$")


def stability_wave_files(dirpath: PathLike) -> Dict[int, Path]:
    """自动发现稳定性臂各波的公开解析件，每波取日期戳最新的一份 → `{1: Path, 2: Path, ...}`，按波号升序。

    撰写者：develop agent（稳定性臂第 3 波）　时间：2026-10-16 11:47
    用途：100 / 101 在新一波回收后直接重跑，不在脚本里写死波次列表（与 94 的 `HUMAN_GLOB` 同口径）。
    """
    found: Dict[int, tuple] = {}
    for p in Path(dirpath).iterdir():
        m = _STAB_RE.match(p.name)
        if not m:
            continue
        w, stamp = int(m.group(1)), m.group(2)
        if w not in found or stamp > found[w][0]:
            found[w] = (stamp, p)
    return {w: found[w][1] for w in sorted(found)}


def latest_fidelity_json(dirpath: PathLike, panel: str = "v12") -> Path:
    """94 的产出里覆盖波次最多的一份（`--waves` 缺省时 = 全部已回收波次）→ Path；没有则 FileNotFoundError。

    撰写者：develop agent（稳定性臂第 3 波）　时间：2026-10-16 11:47
    用途：98 / 104 / 104b / 118 读 94 的 json 时不写死 `_w12`；`--waves 1,2` 之类的敏感性产出不会被误取。
    """
    best = None
    for p in Path(dirpath).iterdir():
        m = _FID_RE.match(p.name)
        if m and m.group(1) == panel and (best is None or len(m.group(2)) > len(best[0])):
            best = (m.group(2), p)
    if best is None:
        raise FileNotFoundError(f"{dirpath} 下没有 94_fidelity_{panel}_w*.json")
    return best[1]


# ---------------------------------------------------------------- 实验报告的追加节（只加不改既有内容）
# 撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:15
def splice_marked(text: str, tag: str, block: str, before: str) -> str:
    """把 `block` 放进 `<!-- tag:begin -->…<!-- tag:end -->` 之间：已有该标记 → 原位替换（重跑幂等）；
    没有 → 插在第一次出现的锚点 `before` 之前。锚点不存在 → `ValueError`（不静默追加到文末）。
    用于给他人脚本生成的报告追加一节而不改其生成脚本；那份报告由原脚本重新生成时本节会消失，须重跑追加方。"""
    b, e = f"<!-- {tag}:begin -->", f"<!-- {tag}:end -->"
    new = f"{b}{block}{e}"
    i = text.find(b)
    if i >= 0:
        j = text.find(e, i)
        if j < 0:
            raise ValueError(f"标记 {tag} 只有 begin 没有 end")
        return text[:i] + new + text[j + len(e):]
    k = text.find(before)
    if k < 0:
        raise ValueError(f"锚点不存在：{before[:40]!r}")
    return text[:k] + new + text[k:]


def html_version_log_append(text: str, row: dict, tag: str) -> str:
    """在报告内嵌的版本记录（`<script type="application/json" id="version-log">` 与其前面的版本表）里登记一行。

    `row` 含 更新时间 / 数据范围 / 变化（变化须含 `tag`）。JSON 里已有含 `tag` 的行 → 原位更新该行的更新时间与变化
    （版本号不变，重跑幂等）；否则追加为 v(n+1)。表格行带 `data-vtag` 属性，按它替换或追加到版本表 `</tbody>` 之前。
    没有内嵌版本记录 → `ValueError`。"""
    import html as _h
    if tag not in row.get("变化", ""):
        raise ValueError("row['变化'] 须含 tag")
    pat = re.compile(r'(<script type="application/json" id="version-log">)(.*?)(</script>)', re.S)
    m = pat.search(text)
    if not m:
        raise ValueError("报告没有内嵌版本记录")
    log = json.loads(m.group(2))
    hit = [r for r in log if tag in (r.get("变化") or "")]
    if hit:
        hit[0].update({k: row[k] for k in ("更新时间", "数据范围", "变化") if k in row})
        ent = hit[0]
    else:
        ent = dict(row, 版本=f"v{int(log[-1]['版本'][1:]) + 1}" if log else "v1")
        log.append(ent)
    text = text[:m.start(2)] + json.dumps(log, ensure_ascii=False) + text[m.end(2):]
    tr = (f'<tr data-vtag="{_h.escape(tag)}"><td>{ent["版本"]}</td><td>{ent["更新时间"]}</td>'
          f'<td>{_h.escape(ent.get("数据范围", ""))}</td><td>{_h.escape(ent["变化"])}</td></tr>')
    old = re.search(rf'<tr data-vtag="{re.escape(_h.escape(tag))}">.*?</tr>', text, re.S)
    if old:
        return text[:old.start()] + tr + text[old.end():]
    if hit:
        # 报告被原脚本整页重写后，JSON 里仍有该行、表格里却是不带 data-vtag 的同版本号行 → 原位替换该行，不重复追加
        # （develop agent（稳定性臂第 4 波），2026-10-21 17:40）
        old = re.search(rf'<tr><td>{re.escape(ent["版本"])}</td>.*?</tr>', text, re.S)
        if old:
            return text[:old.start()] + tr + text[old.end():]
    s = pat.search(text).start()
    k = text.rfind("</tbody></table>", 0, s)
    if k < 0:
        raise ValueError("版本表不存在")
    return text[:k] + tr + text[k:]
