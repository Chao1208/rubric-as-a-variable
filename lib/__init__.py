"""`lib/`：48 个实验脚本的共用模块。

撰写者：develop agent　时间：2026-09-10 18:21

设计纪律（先审分歧、再抽函数）：
    抽出来的每个函数都先在 `DIVERGENCE.md` 里逐组核对过各脚本的原实现。
    **默认参数一律取"现有主要调用方的行为"**，使迁移后产出可逐字节复现；
    各实现真正冲突处（bootstrap 的簇/种子/分位数、平票语义、CANNOT_ASSESS 记分、
    坏行策略、csv 表头来源）用**显式参数**区分，lib 绝不偷偷统一成一种。

模块分工：
    io        jsonl / csv 读写、续跑式 append、原子写、items.jsonl 元数据 join
    ids       item_id / criterion_id / mutation_id 的解析与构造，family / task 推导
    labels    判定标签映射、多数票、共识分档、polarity 有向 credit、CANNOT_ASSESS 口径
    stats     bootstrap（普通 / cluster）、Kish n_eff、κ、α、τ、TV、条件错误率、balanced acc
    formulas  论文里出现的公式，一公式一函数，docstring 写清定义、符号与出处
    gateway   中转调用封装：主备顺序、永久性失败快速失败、续跑键、pid 进程锁

兼容性：全部模块须在 **Python 3.9** 语法下可导入（本机系统 python3 是 3.9.6），
故一律 `from __future__ import annotations` 后再用新式类型标注。
运行仍推荐 `.venv/bin/python`（3.12）。
"""
from __future__ import annotations

__all__ = ["io", "ids", "labels", "stats", "formulas", "gateway"]
__version__ = "0.1"
