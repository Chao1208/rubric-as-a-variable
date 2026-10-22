"""判定标签映射、多数票、共识分档、polarity 有向 credit、CANNOT_ASSESS 记分口径。

撰写者：develop agent　时间：2026-09-10 18:23

标签空间有两套并存，迁移前散在 21 个脚本里各写一遍（见 DIVERGENCE.md 第 8 组）：
    judge 侧（英文）  MET / UNMET / CANNOT_ASSESS
    人工侧（中文）    满足 / 不满足 / 无法判定（外加 `弃用·有争议` → DISCARD，仅 38 用）

平票语义在原脚本里有四种（必错的"平局"、可给半分的 CANNOT_ASSESS、字典序最小、Counter 先插入者），
本模块**不替调用方选**，用 `tie=` 显式区分。
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Optional, Sequence

# ------------------------------------------------------------------ 常量
MET = "MET"
UNMET = "UNMET"
CANNOT_ASSESS = "CANNOT_ASSESS"
DISCARD = "DISCARD"

ZH_MET = "满足"
ZH_UNMET = "不满足"
ZH_CA = "无法判定"
ZH_DISCARD = "弃用·有争议"

#: 英→中（51_merge_876.py 的 `LAB` 口径，含 CANNOT_ASSESS）
V2ZH = {MET: ZH_MET, UNMET: ZH_UNMET, CANNOT_ASSESS: ZH_CA}
#: 中→英（V2ZH 的逆）
ZH2V = {v: k for k, v in V2ZH.items()}
#: 中→英，扩展版（38_author_packs.py 的 `V_MAP`，多一个 `弃用·有争议`）
ZH2V_EXT = dict(ZH2V, **{ZH_DISCARD: DISCARD})

#: 二分类标签空间（47 的 `LAB2`）
LAB2_ZH = (ZH_MET, ZH_UNMET)
LAB2_EN = (MET, UNMET)
#: 人类共识强度分档（47 的 `BINS`）
CONSENSUS_BINS = (5, 4, 3)
#: CANNOT_ASSESS 记分口径（48 的 `ca`）
CA_POLICIES = ("zero", "drop", "half")


# --------------------------------------------------------------- 标签映射
def to_zh(verdict: str, *, strict: bool = True, default: Optional[str] = None) -> Optional[str]:
    """MET/UNMET/CANNOT_ASSESS → 满足/不满足/无法判定。

    `strict=True`（默认）时未知取值抛 KeyError；`strict=False` 时返回 `default`。
    注：47_attribution.py 写的是 `V_MAP.get(v, "无法判定")`，但外层已过滤 `v in V_MAP`，
    那个默认值是死代码 —— 本函数不复制这个假象，要兜底就显式写 `strict=False`。
    """
    if verdict in V2ZH:
        return V2ZH[verdict]
    if strict:
        raise KeyError(f"未知 judge 判定：{verdict!r}")
    return default


def to_en(label: str, *, extended: bool = False, strict: bool = True,
          default: Optional[str] = None) -> Optional[str]:
    """满足/不满足/无法判定 → MET/UNMET/CANNOT_ASSESS。

    `extended=True` 时额外接受 `弃用·有争议 → DISCARD`（38_author_packs.py 的口径）。
    """
    table = ZH2V_EXT if extended else ZH2V
    if label in table:
        return table[label]
    if strict:
        raise KeyError(f"未知人工标签：{label!r}")
    return default


def is_binary(label: str) -> bool:
    """是否落在二分类标签空间（中/英任一套的 MET/UNMET）。"""
    return label in LAB2_EN or label in LAB2_ZH


# ----------------------------------------------------------------- 多数票
def majority_vote(votes: Sequence[str], *, tie: str = "sentinel",
                  sentinel: str = CANNOT_ASSESS) -> Optional[str]:
    """多数票。`votes` 为空返回 `None`。

    `tie` 决定平票语义（原脚本里四种都有，见 DIVERGENCE.md 第 6 组）：
        "sentinel"（默认，= 48_rank_flip.py）  返回 `sentinel`，交给下游 `ca` 口径处理；
        "lexmin"   (= 34_neff_panel.py / 35)  返回并列最高票中字典序最小者，确定性；
        "first"    (= 38_author_packs.py)     返回 `Counter.most_common(1)` 的第一个 ——
                   **依赖读入顺序，非确定性**，仅为复现 38 的旧产出而保留。
    47_attribution.py 传 `tie="sentinel", sentinel="平局"`（它把平票计为判错）。
    """
    if tie not in ("sentinel", "lexmin", "first"):
        raise ValueError(f"tie 只能是 sentinel/lexmin/first，得到 {tie!r}")
    c = Counter(votes)
    if not c:
        return None
    top = c.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        return top[0][0]
    if tie == "first":
        return top[0][0]
    if tie == "lexmin":
        best = top[0][1]
        return sorted(v for v, n in c.items() if n == best)[0]
    return sentinel


def n_agree(votes: Sequence[str], *, tie: str = "lexmin") -> int:
    """多数票的票数（776 定版文件里的 `n_agree` / trial100 的 `majority_size`）。"""
    c = Counter(votes)
    return max(c.values()) if c else 0


def unanimous(votes: Sequence[str]) -> bool:
    """是否全票一致（空序列视为 False）。"""
    return len(set(votes)) == 1 if votes else False


def consensus_bin(n: int, n_ann: int = 5) -> str:
    """共识分档标签，如 `5/5`、`4/5`、`3/5`（47 的 `f"{k}/5"` 口径）。"""
    return f"{n}/{n_ann}"


def panel_majority(preds: Mapping[str, Mapping[str, str]],
                   item_ids: Optional[Iterable[str]] = None,
                   models: Optional[Sequence[str]] = None,
                   *, tie: str = "sentinel",
                   sentinel: str = CANNOT_ASSESS) -> dict:
    """面板多数票：`{model: {item_id: label}}` → `{item_id: label}`。

    `item_ids=None` 时取所有模型键的并集（按字典序，保证确定性）；
    `models=None` 时用 `preds` 的全部模型。某 item 无任何模型判定时**不出现在结果里**
    （与 47/48 的 `if not c: continue` 一致）。
    """
    ms = list(preds) if models is None else list(models)
    if item_ids is None:
        keys = set()
        for m in ms:
            keys |= set(preds.get(m, {}))
        item_ids = sorted(keys)
    out = {}
    for iid in item_ids:
        votes = [preds[m][iid] for m in ms if iid in preds.get(m, {})]
        if not votes:
            continue
        out[iid] = majority_vote(votes, tie=tie, sentinel=sentinel)
    return out


# --------------------------------------------- polarity 有向 credit（48 口径）
def credit(verdict: str, polarity: str, ca: str = "zero") -> Optional[float]:
    """单条 criterion 的得分（0/0.5/1），**由 polarity 决定方向，不是简单 MET=1**。

    定义（照搬 `48_rank_flip.py` 的 `credit()`，逐行等价）：
        polarity == "positive": MET → 1.0, UNMET → 0.0
        polarity == "negative": MET → 0.0, UNMET → 1.0
    negative 判据形如"回答不包含编造的…"，MET 意味着"确实犯了这个错"，必须扣分。
    gold 1,581 条里 positive 1,262 / negative 319。M4（负向化）的 polarity 仍记 positive，
    因为文本形如"回答没有遗漏 X"，MET 仍代表加分。

    CANNOT_ASSESS 的记分口径 `ca`：
        "zero"（默认，48 主口径）拿不到分 → 0.0
        "drop"（消融）从 rubric 剔除 → 返回 `None`，调用方须同步缩小分母
        "half"（消融）→ 0.5
    实测本数据 CA 率 < 0.1%（10 模型合计 0–7 条 / 8,762），口径不敏感；消融只为堵审稿人的问。

    `verdict` 也接受中文标签（满足/不满足/无法判定），内部先归一。
    """
    if ca not in CA_POLICIES:
        raise ValueError(f"ca 只能是 {CA_POLICIES}，得到 {ca!r}")
    if polarity not in ("positive", "negative"):
        raise ValueError(f"polarity 只能是 positive/negative，得到 {polarity!r}")
    v = ZH2V.get(verdict, verdict)
    if v == CANNOT_ASSESS:
        return None if ca == "drop" else (0.5 if ca == "half" else 0.0)
    met = v == MET
    return float(met) if polarity == "positive" else float(not met)


def agreement(judge_label: str, human_label: str) -> bool:
    """judge 判定是否与人工终标一致（两侧标签空间可不同，内部归一到英文）。"""
    return ZH2V.get(judge_label, judge_label) == ZH2V.get(human_label, human_label)
