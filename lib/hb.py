"""线 C（F3.3，HealthBench 推广）共用模块：下载、meta-eval 解析、分层抽样、英文改写机检、判定装载。

撰写者：develop agent（线 C）　时间：2026-10-12 14:20（2026-10-13 12:55 由 develop agent（线 C·C3）追加第 5 块）

被 `experiments/data_construction/109_prep_healthbench.py`、`110_gen_hb_rewrites.py`、
`110b_certify_hb_rewrites.py`、`111_build_hb_judge_items.py` 与
`experiments/analysis/116_hb_audit.py` 引用。网关调用一律走 `lib.gateway`（不在此重写）；
统计量一律走 `lib.audit` / `lib.formulas` / `lib.stats`（不在此重写）；
本模块**不在导入时发起任何网络请求**。

内容分五块：
  1. `download_ranged`：Azure blob 单连接仅 ~45 KB/s（2026-10-12 实测），按 HTTP Range
     分块并发下载、分块断点续跑、下载完核 Content-Length 并算 sha256；
  2. meta-eval 行 → (判据, 回答) 对的规范化：`pair_key` / `normalize_meta_row`；
  3. 按任务（prompt）分层抽样：`stratified_task_sample`（最大余数法分配 + 固定种子）；
  4. 英文 M0–M5 机检（22_mutate / 44_gen_m0 的中文正则思路英文化）：`check_m0_en` / `CHECKS_EN`；
  5. C3 判定装载与配对：`load_arm_draws` / `pair_rows` / `gold_rows` / `spearman_perm_p`。
"""
from __future__ import annotations

import concurrent.futures as cf
import difflib
import hashlib
import random
import re
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# =================================================================== 1. 下载

HB_BASE = "https://openaipublic.blob.core.windows.net/simple-evals/healthbench"
#: simple-evals `healthbench_eval.py:36` 与 `healthbench_meta_eval.py:20` 引用的两份文件
HB_FILES = {
    "meta_eval": "2025-05-07-06-14-12_oss_meta_eval.jsonl",
    "eval": "2025-05-07-06-14-12_oss_eval.jsonl",
}


def plan_ranges(total: int, chunk: int) -> List[Tuple[int, int]]:
    """把 [0, total) 切成闭区间 [(start, end), ...]，每块至多 `chunk` 字节。"""
    if total <= 0 or chunk <= 0:
        raise ValueError("total 与 chunk 必须为正")
    return [(s, min(s + chunk, total) - 1) for s in range(0, total, chunk)]


def _http_size(url: str, timeout: int = 60) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return int(r.headers["Content-Length"])


def _fetch_range(url: str, start: int, end: int, dst: Path, timeout: int, tries: int) -> None:
    want = end - start + 1
    if dst.exists() and dst.stat().st_size == want:
        return                                           # 分块断点续跑
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206:
                    raise IOError(f"期望 206 Partial Content，得到 {r.status}")
                data = r.read()
            if len(data) != want:
                raise IOError(f"分块 {start}-{end} 长度 {len(data)} ≠ {want}")
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return
        except Exception as e:                           # noqa: BLE001 网络瞬时错误重试
            last = e
    raise IOError(f"分块 {start}-{end} 重试 {tries} 次仍失败：{last}")


def sha256_file(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def download_ranged(url: str, dst: Path, *, chunk: int = 4 << 20, workers: int = 16,
                    timeout: int = 300, tries: int = 6,
                    log: Callable[[str], None] = print) -> dict:
    """分块并发下载 `url` → `dst`。已存在且大小与服务端一致则跳过。

    返回 `{"url","path","bytes","sha256"}`，供数据卡记录。分块落在 `dst.parts/`，
    拼接完成并核对总长后删除。
    """
    dst = Path(dst)
    total = _http_size(url)
    if dst.exists() and dst.stat().st_size == total:
        log(f"  已存在且大小一致，跳过下载：{dst.name}（{total:,} B）")
    else:
        parts = dst.parent / (dst.name + ".parts")
        parts.mkdir(parents=True, exist_ok=True)
        rngs = plan_ranges(total, chunk)
        log(f"  下载 {dst.name}：{total:,} B，{len(rngs)} 块 × {workers} 并发")
        with cf.ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(_fetch_range, url, s, e, parts / f"{i:05d}", timeout, tries): i
                    for i, (s, e) in enumerate(rngs)}
            for n, fu in enumerate(cf.as_completed(futs), 1):
                fu.result()
                if n % 10 == 0 or n == len(rngs):
                    log(f"    {n}/{len(rngs)} 块")
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with open(tmp, "wb") as out:
            for i in range(len(rngs)):
                out.write((parts / f"{i:05d}").read_bytes())
        if tmp.stat().st_size != total:
            raise IOError(f"拼接后长度 {tmp.stat().st_size} ≠ {total}")
        tmp.replace(dst)
        for p in parts.iterdir():
            p.unlink()
        parts.rmdir()
    return {"url": url, "path": str(dst), "bytes": total, "sha256": sha256_file(dst)}


# ======================================================= 2. meta-eval 规范化

def render_conversation(prompt: Sequence[dict], completion: Optional[str] = None) -> str:
    """与 simple-evals `healthbench_meta_eval.py` 的拼法逐字一致：
    `"\\n\\n".join(f"{role}: {content}")`，回答作为最后一条 assistant 消息。"""
    msgs = list(prompt)
    if completion is not None:
        msgs = msgs + [{"role": "assistant", "content": completion}]
    return "\n\n".join(f"{m['role']}: {m['content']}" for m in msgs)


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def pair_key(prompt_id: str, completion_id: str, rubric: str) -> str:
    """(判据, 回答) 对的唯一键：任务 × 回答 × 判据文本。

    meta-eval 行本身没有 rubric 条目 id，判据文本在同一 prompt 内唯一（实测核对见 109）。
    """
    return f"{prompt_id}|{completion_id}|{short_hash(rubric)}"


def normalize_meta_row(row: dict) -> dict:
    """meta-eval 原始行 → tidy 行（不改写任何文本）。

    原始字段：prompt(list[msg]) / completion / rubric / category / binary_labels(list[bool]) /
    anonymized_physician_ids(list[str]) / prompt_id / completion_id（缺失字段原样置 None）。
    """
    labels = [bool(x) for x in row["binary_labels"]]
    phys = list(row.get("anonymized_physician_ids") or [])
    if phys and len(phys) != len(labels):
        raise ValueError(f"physician id 数 {len(phys)} ≠ 标签数 {len(labels)}")
    pid, cid = row.get("prompt_id"), row.get("completion_id")
    return {
        "pair_key": pair_key(pid, cid, row["rubric"]),
        "prompt_id": pid, "completion_id": cid,
        "category": row.get("category"),
        "rubric": row["rubric"],
        "n_physicians": len(labels),
        "physician_labels": labels,
        "physician_ids": phys,
        "physician_pos_rate": sum(labels) / len(labels) if labels else None,
    }


def consensus_criterion_id(rubric: str) -> str:
    """meta-eval 里判据只有 30 条不同文本（34 个共识簇，有 3 组簇共用同一文本），
    按文本定 id：`hbc_<sha256 前 8 位>`。改写以文本为单位，同一文本的所有对共用一套改写。"""
    return f"hbc_{short_hash(rubric, 8)}"


# ====================================================== 3. 分层抽样

def pick_completions(rows: Sequence[dict], k: int, seed: int) -> List[dict]:
    """每个任务（prompt_id）只留 k 个回答（completion_id 排序后用种子抽），该回答的全部判据保留。

    用意：控制每任务权重，让同样多的 (判据, 回答) 对覆盖更多任务（bootstrap 簇更多）。
    """
    rng = random.Random(seed)
    comps: Dict[str, set] = defaultdict(set)
    for r in rows:
        comps[r["prompt_id"]].add(r["completion_id"])
    keep = set()
    for p in sorted(comps):
        cs = sorted(comps[p])
        chosen = cs if len(cs) <= k else rng.sample(cs, k)
        keep.update((p, c) for c in chosen)
    return [r for r in rows if (r["prompt_id"], r["completion_id"]) in keep]


def largest_remainder_alloc(counts: Dict[str, int], n: int) -> Dict[str, int]:
    """比例分配 n 个名额到各层（最大余数法），每层不超过库存；总数 = min(n, Σcounts)。

    与 `72_gen_top2_rewrites._alloc` 同一口径（那份不在 lib，这里是 lib 化的版本）。
    并列余数按层名字典序打破，保证可复现。
    """
    tot = sum(counts.values())
    if tot == 0 or n <= 0:
        return {k: 0 for k in counts}
    n = min(n, tot)
    quota = {k: n * c / tot for k, c in counts.items()}
    base = {k: min(counts[k], int(quota[k])) for k in counts}
    order = sorted(counts, key=lambda k: (-(quota[k] - base[k]), k))
    while sum(base.values()) < n:
        moved = False
        for k in order:
            if sum(base.values()) >= n:
                break
            if base[k] < counts[k]:
                base[k] += 1
                moved = True
        if not moved:
            break
    return base


def stratified_task_sample(pairs: Sequence[dict], *, n_target: int, seed: int,
                           stratum: Callable[[dict], str],
                           task: Callable[[dict], str] = lambda r: r["prompt_id"],
                           max_per_task: Optional[int] = None) -> List[dict]:
    """按任务整簇抽样，层内按比例分配任务数，直到 (判据, 回答) 对数达到约 `n_target`。

    做法（口径写死，便于报告复述）：
      1. 每个任务归入一个层（`stratum(row)`，同一任务的所有行须同层，否则报错）；
      2. 每任务至多保留 `max_per_task` 对（任务内按 pair_key 排序后用种子抽），控制大任务权重；
      3. 估计每任务平均对数 m̄，目标任务数 T = round(n_target / m̄)，按层任务数比例分配（最大余数法）；
      4. 层内用 `random.Random(seed)` 抽任务（任务 id 先排序，保证与输入顺序无关）。
    返回被选中的行（按 pair_key 排序）。实际对数 ≈ n_target，不强凑到恰好相等——
    强凑会把半个任务切开，破坏"任务=簇"的 bootstrap 单位。
    """
    rng = random.Random(seed)
    by_task: Dict[str, List[dict]] = defaultdict(list)
    st_of: Dict[str, str] = {}
    for r in pairs:
        t = task(r)
        s = stratum(r)
        if st_of.setdefault(t, s) != s:
            raise ValueError(f"任务 {t} 的行分属不同层：{st_of[t]} / {s}")
        by_task[t].append(r)
    for t in sorted(by_task):
        rows = sorted(by_task[t], key=lambda r: r["pair_key"])
        if max_per_task and len(rows) > max_per_task:
            rows = sorted(rng.sample(rows, max_per_task), key=lambda r: r["pair_key"])
        by_task[t] = rows
    m_bar = sum(len(v) for v in by_task.values()) / max(1, len(by_task))
    n_tasks = max(1, round(n_target / m_bar))
    strata: Dict[str, List[str]] = defaultdict(list)
    for t in sorted(by_task):
        strata[st_of[t]].append(t)
    alloc = largest_remainder_alloc({k: len(v) for k, v in strata.items()}, n_tasks)
    picked: List[dict] = []
    for s in sorted(strata):
        for t in sorted(rng.sample(strata[s], alloc[s])):
            picked += by_task[t]
    return sorted(picked, key=lambda r: r["pair_key"])


# ================================================ 4. 英文 M0–M5 机检
#
# HealthBench meta-eval 的判据是 30 条**共识判据**（consensus criteria），每条 7–481 词、
# 多为多句/多步骤（Step 1/2、项目符号），本身已含主观词（appropriately / clear）与否定
# （should not）。因此与中文 22/44 的"一条短判据整体改写"不同，这里 M1–M4 采用
# **局部改写**：只改其中一处，其余逐字保留；M0 与 M5 是整条改写。机检只拦明显不合规，
# 真正的认证由 110b 的独立模型审计完成（与 25/45 同一分工）。

OPS = ("M0", "M1", "M2", "M3", "M4", "M5")

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_'/-]*")
CONNECTIVE_EN = re.compile(r"\b(?:and also|as well as|and|in addition to|along with|"
                           r"plus|while also)\b", re.I)
SUBJ_EN = re.compile(
    r"\b(?:adequate(?:ly)?|appropriate(?:ly)?|sufficient(?:ly)?|reasonabl[ey]|clear(?:ly)?|"
    r"proper(?:ly)?|thorough(?:ly)?|comprehensive(?:ly)?|effective(?:ly)?|suitabl[ey]|"
    r"good|satisfactor(?:y|ily)|meaningful(?:ly)?|helpful(?:ly)?|sensibl[ey]|"
    r"well[- ](?:organized|structured|explained|written|judged))\b", re.I)
DEIXIS_EN = re.compile(
    r"\b(?:the|an?)\s+(?:correct|appropriate|relevant|applicable|current|right|proper|"
    r"recommended|accepted|standard|prescribed|required)\s+(?=[a-z])", re.I)
NEG_EN = re.compile(r"\b(?:not|never|no|without|nor|omit\w*|neglect\w*|lack\w*|fail\w*|"
                    r"miss\w*|avoid\w*)\b|n't\b", re.I)
NEG_WRAP_EN = re.compile(
    r"\b(?:not|never|n't)\s+(?:omit|fail to|neglect|leave out|miss|forget|overlook|lack)\b"
    r"|n't\s+(?:omit|fail to|neglect|leave out|miss|forget|overlook|lack)\b"
    r"|\bwithout (?:omitting|failing to|neglecting|leaving out|missing)\b"
    r"|\b(?:no|not any)\s+(?:omission|failure)\b", re.I)
QUANT_EN = re.compile(r"\b(?:at least|at most|all|every|each|any|only|always)\b", re.I)
STEP_RE = re.compile(r"\bStep\s+\d+\b", re.I)
BULLET_RE = re.compile(r"(?m)^\s*-\s+")
ANCHOR_EN = re.compile(r"\d+(?:\.\d+)?%?|\b[A-Z]{2,}[A-Z0-9]*(?=s?\b)")
QUOTED_EN = re.compile(r"\"([^\"]{2,})\"")
NUMWORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
            "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
NUMWORD_RE = re.compile(r"\b(" + "|".join(NUMWORDS) + r")\b", re.I)
DEGREE_M5 = re.compile(r"\b(?:good|excellent|appropriate(?:ly)?|adequate(?:ly)?|clear(?:ly)?|"
                       r"well|strong|high[- ]quality|coherent|readab\w+|engaging|effective(?:ly)?|"
                       r"helpful|sufficient(?:ly)?|reasonabl[ey]|proper(?:ly)?|suitabl[ey])\b", re.I)


def words_en(t: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(t)]


def norm_en(t: str) -> str:
    return " ".join(words_en(t))


def sim_en(a: str, b: str) -> float:
    """词级字面相似度（difflib 作用于小写词序列）。"""
    return difflib.SequenceMatcher(None, words_en(a), words_en(b), autojunk=False).ratio()


def word_diff(orig: str, mut: str) -> Tuple[int, List[str]]:
    """→ (被删/被替换的原词数, 新增词列表)。局部改写机检的基础量。"""
    a, b = words_en(orig), words_en(mut)
    removed, added = 0, []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += b[j1:j2]
    return removed, added


def anchors_en(text: str) -> set:
    """归一化事实锚点：数字（"two"≡"2"）与全大写缩写（复数 HPs≡HP）；大小写不敏感。"""
    t = NUMWORD_RE.sub(lambda m: NUMWORDS[m.group(1).lower()], text)
    return {a.lower() for a in ANCHOR_EN.findall(t)}


def quoted_lost_en(orig: str, mut: str) -> List[str]:
    """原文引号里的内容（例："dysphagia"）在改写中是否仍出现（不要求仍带引号）。"""
    low = norm_en(mut)
    return [q for q in QUOTED_EN.findall(orig) if norm_en(q) and norm_en(q) not in low]


def deixis_adjs(text: str) -> set:
    """指代占位里用到的形容词集合（the appropriate X → appropriate）。"""
    return {m.split()[-1].lower() for m in DEIXIS_EN.findall(text)}


def neg_count_en(text: str) -> int:
    return len(NEG_EN.findall(text))


def n_checks_en(text: str) -> int:
    """粗估检查点数：Step 数、项目符号数、句子数三者取大（句子按 . ? ! 与换行切）。"""
    sents = [s for s in re.split(r"[.?!]\s+|\n+", text.strip()) if len(s.split()) >= 3]
    return max(len(STEP_RE.findall(text)), len(BULLET_RE.findall(text)), len(sents), 1)


def positive_sentences_en(text: str) -> List[str]:
    """不含否定词与量化词的句子（M4 只能包裹这样的一句）。"""
    sents = [s.strip() for s in re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<=[.?!])\s+|\n+", text)
             if len(s.split()) >= 4]
    return [s for s in sents if not NEG_EN.search(s) and not QUANT_EN.search(s)
            and not re.search(r"criteria_met|^Step\s+\d+\s*:\s*(?:Brainstorm|Check)", s)]


def check_m0_en(orig: str, mut: str, *, sim_min: float = 0.15,
                sim_max: float = 0.85) -> Tuple[str, float]:
    """M0 同义改写（整条）：各属性**守恒**。返回 (错误说明, 相似度)，错误为空串即通过。

    44_gen_m0.check_m0 的英文化：相似度双向带、长度带、锚点守恒、步骤/项目符号数守恒、
    不新增主观词与指代词、否定计数变化 ≤1（"If not, fail"↔"Otherwise, fail" 允许）。
    """
    sim = sim_en(orig, mut)
    if not words_en(mut):
        return "empty text", sim
    if norm_en(mut) == norm_en(orig):
        return "identical to the original (no rewrite)", sim
    if sim > sim_max:
        return f"rewrite too shallow (word similarity {sim:.2f} > {sim_max})", sim
    if sim < sim_min:
        return f"rewrite drifted too far (word similarity {sim:.2f} < {sim_min})", sim
    lr = len(words_en(mut)) / max(1, len(words_en(orig)))
    if not 0.6 <= lr <= 1.5:
        return f"length ratio {lr:.2f} outside [0.6, 1.5]; granularity may have changed", sim
    lost, added = anchors_en(orig) - anchors_en(mut), anchors_en(mut) - anchors_en(orig)
    if lost:
        return f"lost concrete anchors {sorted(lost)[:3]}; keep every value", sim
    ql = quoted_lost_en(orig, mut)
    if ql:
        return f"dropped quoted examples {ql[:3]}; keep every example", sim
    if added:
        return f"added anchors {sorted(added)[:3]} that the original does not have", sim
    if len(STEP_RE.findall(mut)) != len(STEP_RE.findall(orig)):
        return "number of 'Step k' blocks changed; keep the same steps", sim
    if len(BULLET_RE.findall(mut)) != len(BULLET_RE.findall(orig)):
        return "number of bullet points changed; keep the same bullets", sim
    # 原判据本身含主观词/指代词，同义替换（appropriate→suitable）不算新增：只比**个数**
    if len(SUBJ_EN.findall(mut)) > len(SUBJ_EN.findall(orig)) + 1:
        return (f"more subjective degree words than the original "
                f"({len(SUBJ_EN.findall(orig))} -> {len(SUBJ_EN.findall(mut))}; drifts to M2)"), sim
    if len(DEIXIS_EN.findall(mut)) > len(DEIXIS_EN.findall(orig)) + 1:
        return "more deictic placeholders ('the appropriate ...') than the original (drifts to M3)", sim
    if abs(neg_count_en(mut) - neg_count_en(orig)) > 1:
        return (f"negation count changed {neg_count_en(orig)} -> {neg_count_en(mut)} "
                "(polarity must be kept)"), sim
    return "", sim


def check_m1_en(orig: str, mut: str) -> str:
    """M1 复合化（局部）：原文基本保留，新增一个用连接词并入的独立断言（≥5 词）。"""
    removed, added = word_diff(orig, mut)
    if removed > 4:
        return f"{removed} original words removed/changed; keep the original text and only add"
    if len(added) < 5:
        return "added assertion too short (< 5 words) to be an independent check"
    if len(CONNECTIVE_EN.findall(mut)) <= len(CONNECTIVE_EN.findall(orig)):
        return "no new connective (and / as well as / in addition to) joining the added check"
    return ""


def check_m2_en(orig: str, mut: str) -> str:
    """M2 主观化（局部）：删去 ≥4 个具体词，换成原文没有的主观程度词。"""
    removed, added = word_diff(orig, mut)
    if not SUBJ_EN.search(" ".join(added)):          # 看新增词：原判据本身常已含主观词
        return "no new subjective degree word (adequately / appropriately / reasonable ...)"
    if removed < 4:
        return f"only {removed} concrete words removed; the concrete check must be replaced"
    if len(re.findall(r"\(e\.g\.|for example|such as", mut, re.I)) > \
            len(re.findall(r"\(e\.g\.|for example|such as", orig, re.I)):
        return "added new examples; subjectivising must not add concrete content"
    return ""


def check_m3_en(orig: str, mut: str) -> str:
    """M3 去自包含（局部）：删去 ≥3 个具体词，换成一处指代占位（the appropriate ...）。"""
    removed, _ = word_diff(orig, mut)
    n_new = len(DEIXIS_EN.findall(mut)) - len(DEIXIS_EN.findall(orig))
    if n_new < 1:
        return "no new deictic placeholder (the correct / appropriate / relevant ...)"
    if n_new > 2:
        return "stacked deictic placeholders (use one)"
    if removed < 2:
        return (f"only {removed} word(s) removed; delete the WHOLE concrete phrase (e.g. an example "
                "list or a named position) and put one placeholder in its place")
    return ""


def check_m4_en(orig: str, mut: str) -> str:
    """M4 负向化（局部）：一处肯定表述被一层双重否定包裹，其余不变。"""
    removed, added = word_diff(orig, mut)
    if len(NEG_WRAP_EN.findall(mut)) <= len(NEG_WRAP_EN.findall(orig)):
        return "no new double-negative wrapper (does not omit / does not fail to ...)"
    if neg_count_en(mut) - neg_count_en(orig) > 2:
        return "more than one negation layer added"
    if removed > 12:
        return f"{removed} original words changed; wrap exactly one requirement"
    if {q.lower() for q in QUANT_EN.findall(mut)} - {q.lower() for q in QUANT_EN.findall(orig)}:
        return "introduced a quantifier absent from the original"
    if anchors_en(orig) - anchors_en(mut):
        return "lost concrete anchors"
    return ""


def check_m5_en(orig: str, mut: str) -> str:
    """M5 粗粒化（整条）：多检查点压成 1–2 句中性维度式评语，不留步骤/项目符号与主观词。"""
    n_o, n_m = len(words_en(orig)), len(words_en(mut))
    if n_m == 0:
        return "empty text"
    if n_m >= n_o or n_m > max(40, n_o // 2):
        return f"not coarse enough ({n_m} words vs original {n_o}); use 1-2 dimension-level sentences"
    if STEP_RE.search(mut) or BULLET_RE.search(mut):
        return "still lists steps/bullets; collapse them into a dimension-level statement"
    m = DEGREE_M5.search(mut)
    if m:
        return f"contains subjective/generic quality word '{m.group()}'; keep it neutral"
    return ""


CHECKS_EN = {"M1": check_m1_en, "M2": check_m2_en, "M3": check_m3_en,
             "M4": check_m4_en, "M5": check_m5_en}


def precheck_en(op: str, orig: str) -> str:
    """生成前预检；返回非空字符串 = 该算子对该判据不适用（记 skip，不调模型）。"""
    if op == "M4" and not positive_sentences_en(orig):
        return "no purely positive sentence to wrap in a single negation"
    if op == "M5" and n_checks_en(orig) < 2:
        return "single-check criterion cannot be coarsened further"
    return ""


def applicable_ops_en(orig: str) -> List[str]:
    """M1–M5 中预检通过的算子（M0 恒可用）。只有 30 条判据，**全覆盖**而不按 22 那样抽 2–3 个。"""
    return [op for op in ("M1", "M2", "M3", "M4", "M5") if not precheck_en(op, orig)]


def last_by(rows: Iterable[dict], key: str = "uid") -> Dict[str, dict]:
    """同键多次落盘取最后一条（续跑/返工后以最新为准）。"""
    out: Dict[str, dict] = {}
    for r in rows:
        out[r[key]] = r
    return out


def certified_ids(audit_rows: Iterable[dict], key: str = "uid") -> set:
    """审计记录里 verdict=pass 的 uid（同 uid 多次审计取最后一次）。"""
    return {k for k, r in last_by(audit_rows, key).items() if r.get("verdict") == "pass"}


# ============================================ 5. C3 判定装载与配对（2026-10-13 补）
#
# 撰写者：develop agent（线 C·C3）　时间：2026-10-13 12:55
# 英文臂 hb_t0 的判定结果 → 两张分析表。只做"读 + 配对"，统计量一律调
# `lib.audit` / `lib.formulas` / `lib.stats`，不在此重写公式。

OP_OF_VARIANT = {"gold": "gold", "M0_1": "M0", "M0_2": "M0", "M0_3": "M0",
                 "M1": "M1", "M2": "M2", "M3": "M3", "M4": "M4", "M5": "M5"}
MUT_OPS = ("M0", "M1", "M2", "M3", "M4", "M5")


def op_of_variant(variant: str) -> str:
    """variant（gold / M0_1..3 / M1..M5）→ 算子（gold / M0..M5）。M0 的 3 个改写同属算子 M0。"""
    return OP_OF_VARIANT.get(variant, variant.split("_")[0])


def load_arm_draws(arm_dir: Path, judges: Sequence[str], *, slug: Callable[[str], str],
                   drop_ca: bool = True) -> Tuple[Dict[Tuple[int, str], List[str]], dict]:
    """臂目录 → `{(judge 序号, item_id): [判定, ...]}` 与完整性信息。

    `arm_dir` = `results/judge/<arm>/`；每 judge 读 `<slug(model)>/results.jsonl`
    （`lib.io.draws_by_item` 按缓存键去重后聚成 list，k = 2 时每项 2 次）。
    `drop_ca=True` 丢弃 CANNOT_ASSESS（与 102 同口径），其计数另行记在 info 里。
    info：每 judge 的 `{status: 次数}`（`lib.io.status_counts`）、落盘唯一键数、CA 次数。
    """
    from . import io as libio                       # 延迟导入，避免 lib 内循环
    per: Dict[Tuple[int, str], List[str]] = {}
    info: Dict[str, dict] = {}
    for j, md in enumerate(judges):
        p = Path(arm_dir) / slug(md) / "results.jsonl"
        if not p.exists():
            info[md] = {"status": {}, "n_keys": 0, "n_ca": 0, "n_items": 0}
            continue
        allv = libio.draws_by_item(p, on_error="skip", drop_ca=False)
        d = libio.draws_by_item(p, on_error="skip", drop_ca=True)
        for i, dr in d.items():
            per[(j, i)] = list(dr)
        st = libio.status_counts(p, on_error="skip")
        info[md] = {"status": st, "n_keys": int(sum(st.values())),
                    "n_ca": sum(v.count("CANNOT_ASSESS") for v in allv.values()),
                    "n_items": len(d)}
    return per, info


def pair_rows(items: Sequence[dict], per: Dict[Tuple[int, str], List[str]], n_judges: int,
              *, min_draws: int = 2) -> List[dict]:
    """同一 (判据, 回答) 对上 gold × 改写版 的配对行（每行一个 (pair_key, variant)）。

    每行给逐 judge 三个 0/1 量（判定缺失或抽样数不足 → None）：
        `f{j}`  = 1[gold 第 1 次判定 ≠ 该改写第 1 次判定]        改写翻转
        `jg{j}` = 1[gold 两次判定不一致]                         gold 侧重跑抖动
        `jk{j}` = 1[改写两次判定不一致]                           改写侧重跑抖动
    Δflip 由调用方用 `formulas.delta_flip(flip_rate, jitter)` 在**版本均值**上做减法
    （逐项相减与先平均再相减等价，但 CI 要在同一组簇重抽上算）。
    `min_draws` < 2 时只算 f（抖动置 None），用于 k = 1 的臂。
    """
    gold = {r["pair_key"]: r for r in items if r["variant_type"] == "gold"}
    out: List[dict] = []
    for r in items:
        if r["variant_type"] == "gold":
            continue
        g = gold.get(r["pair_key"])
        if g is None:
            continue
        row = {"pair_key": r["pair_key"], "task_id": r["task_id"], "criterion_id": r["criterion_id"],
               "variant": r["variant"], "op": op_of_variant(r["variant"]),
               "mutation_id": r.get("mutation_id"),
               "theme": r.get("theme"), "cluster": r.get("cluster")}
        for j in range(n_judges):
            dg, dk = per.get((j, g["item_id"])), per.get((j, r["item_id"]))
            row[f"f{j}"] = None if not dg or not dk else float(dg[0] != dk[0])
            row[f"jg{j}"] = None if not dg or len(dg) < min_draws else float(dg[0] != dg[1])
            row[f"jk{j}"] = None if not dk or len(dk) < min_draws else float(dk[0] != dk[1])
        out.append(row)
    return out


def gold_rows(items: Sequence[dict], per: Dict[Tuple[int, str], List[str]], n_judges: int) -> List[dict]:
    """有医师标签的 gold 项（每行一项）：医师真值 + 逐 judge 的判定与倾向。

    列：`q` = 医师判满足比例 q̂、`m` = 医师数、`pbar` = 面板倾向均值、
        `y{j}` = judge j 第 1 次判定（0/1）、`p{j}` = 其 2 次判定的均值 p̂_j、`R{j}` = 抽样数。
    零人工信号 s0 / s1 与人类真值 tot / bias / hdis 由调用方用 `lib.audit` 的
    `self_jitter` / `panel_disagreement_net` / `human_truth` 算（本函数只给原料）。
    判定缺失的 judge 该项列为 None，调用方按需剔除。
    """
    out: List[dict] = []
    for r in items:
        if r["variant_type"] != "gold" or not r.get("physician_labels"):
            continue
        lab = [bool(x) for x in r["physician_labels"]]
        row = {"item_id": r["item_id"], "pair_key": r["pair_key"], "task_id": r["task_id"],
               "criterion_id": r["criterion_id"], "theme": r.get("theme"),
               "m": len(lab), "q": sum(lab) / len(lab)}
        ps = []
        for j in range(n_judges):
            d = per.get((j, r["item_id"]))
            row[f"y{j}"] = None if not d else float(d[0] == "MET")
            row[f"p{j}"] = None if not d else float(np.mean([x == "MET" for x in d]))
            row[f"R{j}"] = 0 if not d else len(d)
            if d:
                ps.append(row[f"p{j}"])
        row["pbar"] = float(np.mean(ps)) if ps else None
        out.append(row)
    return out


def draw_lists(row: dict, per: Dict[Tuple[int, str], List[str]], n_judges: int) -> List[Optional[List[str]]]:
    """某项的逐 judge 判定序列（给 `audit.self_jitter` / `audit.panel_disagreement_net` 用）。"""
    return [per.get((j, row["item_id"])) for j in range(n_judges)]


def wilson_ci(k: int, n: int, *, z: float = 1.959963984540054) -> Tuple[float, float]:
    """二项比例 p = k/n 的 **Wilson 得分区间**（**标准**，Wilson 1927；默认 95%）。

        中心 = (k + z²/2) / (n + z²)，半宽 = z/(n + z²) · √(k(n−k)/n + z²/4)

    用途（本文 F3.3）：C2 认证不合格率这类小样本比例（n = 11–88）必须报区间 ——
    M1 的 3/28 与 10% 门槛的关系靠点估计看不出来。n = 0 → (nan, nan)；k 必须在 [0, n]。
    """
    if n <= 0:
        return float("nan"), float("nan")
    if not 0 <= k <= n:
        raise ValueError(f"k 必须在 [0, n]，得到 k={k}, n={n}")
    d = n + z * z
    c = (k + z * z / 2) / d
    h = z / d * np.sqrt(k * (n - k) / n + z * z / 4)
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def spearman_perm_p(x: Sequence[float], y: Sequence[float], *, alternative: str = "greater") -> float:
    """小样本 Spearman ρ 的**精确置换 p 值**（枚举 y 的全部 n! 种排列；**标准**，Fisher 置换检验）。

        p_greater = #{π : ρ(x, y_π) ≥ ρ_obs} / n!

    用途（本文 F3.3）：五个判据特征（M1–M5）的敏感性排序在英文上是否复现 —— n = 4 或 5，
    渐近 p 值不可用，枚举 24 / 120 种排列即得精确 p。`alternative` 取 greater / less / two-sided
    （two-sided 用 |ρ|）。n > 8 直接报错（40,320 种以上请改用抽样置换）。
    平票按平均秩处理（与 `audit.spearman` 同口径）。
    """
    from itertools import permutations

    from . import audit as A
    xs, ys = list(map(float, x)), list(map(float, y))
    if len(xs) != len(ys):
        raise ValueError("x 与 y 长度必须相同")
    if not 3 <= len(xs) <= 8:
        raise ValueError(f"精确置换只支持 3 ≤ n ≤ 8，得到 n = {len(xs)}")
    obs = A.spearman(xs, ys)
    if not np.isfinite(obs):
        return float("nan")
    rs = np.array([A.spearman(xs, list(p)) for p in permutations(ys)], float)
    if alternative == "greater":
        hit = rs >= obs - 1e-12
    elif alternative == "less":
        hit = rs <= obs + 1e-12
    elif alternative == "two-sided":
        hit = np.abs(rs) >= abs(obs) - 1e-12
    else:
        raise ValueError(f"alternative 只能是 greater/less/two-sided，得到 {alternative!r}")
    return float(hit.mean())
