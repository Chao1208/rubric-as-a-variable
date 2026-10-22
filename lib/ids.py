"""ID 解析与构造：item_id / criterion_id / mutation_id / family_id / task_id。

撰写者：develop agent　时间：2026-09-10 18:22

数据里的 ID 体系（已在 8,762 条 `data/items.jsonl` 上逐条验证，0 例外）：

    task_id       zh_<domain>_<nn>                 例 zh_factqa_01          （234 个）
    criterion_id  <task_id>_c<nn>                  例 zh_factqa_01_c01      （gold，1,581 条）
    mutation_id   <criterion_id>_<Mk>   k∈1..4     例 zh_creative_01_c01_M1
                  <task_id>_M5_<nn>     k=5        例 zh_creative_10_M5_01
    family_id     gold / M1–M4 → 对应的 gold criterion_id
                  M5           → <task_id>_grp     （整组粗粒化，一族两条）
    item_id       <criterion_id 或 mutation_id>__<variant>，variant ∈ {strong, weak}
    response_id   <task_id>_<variant>

术语对齐（同一件事在不同脚本里有三个名字）：
    variant / tier / strength 都指 `strong|weak`，即**被评回答的强弱档**，
    在 `48_rank_flip.py` 里叫 `strength`（`item_id.rsplit("__",1)[1]`），
    在 `38_author_packs.py` 里叫 `tier_of`，在 776 定版人工文件里字段名是 `variant`。
    本模块统一以 `variant` 为主名，`tier_of` / `strength_of` 为别名。
    **不要与 `variant_type`（gold/M1–M5，判据的突变类型）混淆。**
"""
from __future__ import annotations

import re
from typing import Optional

# ------------------------------------------------------------------ 常量
VARIANTS = ("strong", "weak")
VARIANT_TYPES = ("gold", "M1", "M2", "M3", "M4", "M5")
MUT_NAME_ZH = {"gold": "原判据", "M1": "复合化", "M2": "主观化",
               "M3": "去自包含", "M4": "负向化", "M5": "粗粒化"}
# 51_merge_876.py 的 CATEGORY，domain → 中文类目
CATEGORY_ZH = {"creative": "创意写作", "ifollow": "指令遵循", "emosupport": "情感支持",
               "reason": "推理", "factqa": "事实问答", "summ": "摘要"}

RE_TASK = re.compile(r"^(zh_[a-z]+_\d+)")
RE_M1_M4 = re.compile(r"_(M[0-4])$")   # 含 M0（同义改写对照臂，2026-09-11 加入）
RE_M5 = re.compile(r"_M5_\d+$")
# runner.py / 33–38 / 43 的模型目录 slug：保留 . _ -
RE_MODEL_SLUG = re.compile(r"[^A-Za-z0-9._-]+")
# 46_mixed_effects.py 的设计矩阵列名 slug：连 . 和 - 也换掉（用途不同，勿混用）
RE_COLUMN_SLUG = re.compile(r"[^A-Za-z0-9]+")


# --------------------------------------------------------------- item_id
def split_item_id(item_id: str) -> tuple[str, str]:
    """`item_id` → `(criterion_id, variant)`；无 `__` 分隔符则抛 ValueError。"""
    if "__" not in item_id:
        raise ValueError(f"item_id 缺少 '__' 分隔符：{item_id!r}")
    cid, variant = item_id.rsplit("__", 1)
    return cid, variant


def make_item_id(criterion_id: str, variant: str) -> str:
    """`(criterion_id, variant)` → `item_id`。variant 必须是 strong/weak。"""
    if variant not in VARIANTS:
        raise ValueError(f"variant 只能是 {VARIANTS}，得到 {variant!r}")
    return f"{criterion_id}__{variant}"


def variant_of(item_id: str) -> str:
    """被评回答的强弱档 `strong|weak`。等同 48 的 `strength`、38 的 `tier_of`。"""
    return split_item_id(item_id)[1]


tier_of = variant_of        # 38_author_packs.py 的名字
strength_of = variant_of    # 48_rank_flip.py / 37_noise_floor.py 的名字


def criterion_id_of(item_id: str) -> str:
    """`item_id` → `criterion_id`（M5 时为 `mutation_id`，与 items.jsonl 一致）。"""
    return split_item_id(item_id)[0]


# ----------------------------------------------------- variant_type / family
def variant_type_of(any_id: str) -> str:
    """从 criterion_id / mutation_id / item_id 推 `gold|M0..M5`。

    规则：以 `_M0`–`_M4` 结尾 → 对应 Mk；含 `_M5_<nn>` → M5；否则 gold。

    `M0`（同义改写对照臂）于 2026-09-11 加入。加入前 `_M0` 会被误判为 gold；
    加入不影响任何既有产出——`items.jsonl` / `judge_items_all.jsonl` /
    judge 结果 / 人工终标中 `_M0` 出现次数均为 0（已核）。
    注意 `VARIANT_TYPES` 与 `MUT_NAME_ZH` **暂未**加入 M0：37 与 48 直接拿它们当
    行序 / 列名，加了会改动已验收的产出，留待 M0 分析轮与回归一并处理。
    """
    cid = criterion_id_of(any_id) if "__" in any_id else any_id
    m = RE_M1_M4.search(cid)
    if m:
        return m.group(1)
    if RE_M5.search(cid):
        return "M5"
    return "gold"


def family_id_of(any_id: str) -> str:
    """判据家族 ID：gold/M1–M4 → 对应 gold criterion_id；M5 → `<task_id>_grp`。

    与 `items.jsonl` 的 `family_id` 字段在全部 8,762 条上逐条一致。
    宁可 join 元数据也别在不确定的 ID 上硬推 —— 见 `family_id_from_items()`。
    """
    cid = criterion_id_of(any_id) if "__" in any_id else any_id
    vt = variant_type_of(cid)
    if vt == "gold":
        return cid
    if vt == "M5":
        return f"{task_id_of(cid)}_grp"
    return cid[: -(len(vt) + 1)]          # 去掉尾部 "_Mk"


def family_id_from_items(item_id: str, items: dict) -> str:
    """从 `items.jsonl` 元数据取 family_id（权威口径，优先用这个）。"""
    return items[item_id]["family_id"]


# ------------------------------------------------------------- task / 类目
def task_id_of(any_id: str) -> str:
    """从任何 ID 取 `task_id`（前三段 `zh_<domain>_<nn>`）。不匹配则抛 ValueError。"""
    m = RE_TASK.match(any_id)
    if not m:
        raise ValueError(f"无法从 {any_id!r} 解析 task_id（应形如 zh_factqa_01）")
    return m.group(1)


def domain_of(any_id: str) -> str:
    """英文域名：creative / ifollow / emosupport / reason / factqa / summ。"""
    return task_id_of(any_id).split("_")[1]


def category_of(any_id: str) -> str:
    """中文类目（51_merge_876.py 的 CATEGORY 口径）。"""
    return CATEGORY_ZH[domain_of(any_id)]


def response_id_of(item_id: str) -> str:
    """`item_id` → `response_id` = `<task_id>_<variant>`。"""
    cid, variant = split_item_id(item_id)
    return f"{task_id_of(cid)}_{variant}"


# ============================ 已知坑：人工文件的 task_id ============================
def true_task_id(item_id: str, items: dict) -> str:
    """真 task_id —— **必须 join `items.jsonl`，不能读人工终标文件的 `task_id` 字段**。

    ⚠️ 坑（2026-09-10 审计确认，曾导致聚类单元数弄错一个量级）：
        `results/human/rubric_sensitivity_776_final.jsonl` 里的 `task_id` 是
        **标注平台的任务号**（整数，如 769900），不是本数据集的 task。
        776 条子集里它有 **776 个唯一值**（等于逐条一个），
        而真 task join `items.jsonl` 后只有 **234 个**。
        直接拿它当 cluster 单元做 cluster bootstrap，等价于退化成 item 级重抽，
        CI 会被系统性低估。876 版同理。
    """
    return items[item_id]["task_id"]


def is_platform_task_id(value) -> bool:
    """判断某个 `task_id` 取值是否是标注平台任务号（整数 / 纯数字串）而非真 task。"""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, str) and value.isdigit()


# ------------------------------------------------------------------- slug
def model_slug(model_id: str) -> str:
    """模型 ID → 结果目录名（保留 `. _ -`）。与 runner.py / 33–38 / 43 一致。"""
    return RE_MODEL_SLUG.sub("_", model_id)


def column_slug(s: str) -> str:
    """设计矩阵列名 slug（连 `.` `-` 一并替换，去首尾下划线）。与 46 的 `slug()` 一致。

    **与 `model_slug()` 用途不同，不可互换**：`model_slug` 用于文件路径，
    它保留 `.`（"Gemini 3.7 Flash" → "Gemini_3.7_Flash"），
    而列名不能带 `.`（statsmodels 公式会把它当属性访问）。
    """
    return RE_COLUMN_SLUG.sub("_", s).strip("_")


def parse_mutation_id(mutation_id: str) -> dict:
    """`mutation_id` → `{task_id, criterion_id, family_id, variant_type}`。

    M5 的 `criterion_id` 在 `mutations.jsonl` 里是空串（唯一键是 `mutation_id`，
    且 `items.jsonl` 的 `criterion_id` 存的就是这个 `mutation_id`），此处返回 `None`。
    """
    vt = variant_type_of(mutation_id)
    if vt == "gold":
        raise ValueError(f"{mutation_id!r} 不是 mutation_id（推出的 variant_type 为 gold）")
    cid: Optional[str] = None if vt == "M5" else mutation_id[: -(len(vt) + 1)]
    return {"task_id": task_id_of(mutation_id), "criterion_id": cid,
            "family_id": family_id_of(mutation_id), "variant_type": vt}
