"""judge 网格与分析面板的**唯一来源**：`experiments/judge_runner/grid_config.yaml`。

撰写者：主 session（Ducc）　时间：2026-09-25 15:58

**这个模块存在的理由**：面板成员清单此前被 13 个分析脚本各自硬编码一份
（`grep -rln "gpt-5.6-sol" experiments/analysis/`），grid v1.2 换掉两个
循环性 judge 后，这 13 份拷贝无法一致更新——论文里的数字就会一半出自旧面板、
一半出自新面板。清单只能有一处，就是 runner 真正用来发起调用的那份 yaml。

面板版本由 yaml 里的三个标记决定，不在本模块里另列名单：

    retired_v1_2: true   v1.2 因循环性退出（gpt-5.6-sol 起草判据、Gemini 预筛候选）
    added_v1_2:   true   v1.2 补位（gpt-6-astra、doubao-seed-2-1-pro）
    panel_exclude: <原因>  跑了网格但不进分析面板（MiniMax-M3：冻结集覆盖不全）

于是 `panel("v1.2")` = 全部模型 − retired_v1_2 − panel_exclude，
`panel("v1.1")` = 全部模型 − added_v1_2 − panel_exclude，两者各 9 个。
Kimi K3 / K2.6 / Fable 5 根本不在 `models` 里（原因见 yaml 末尾注释），
因此不需要标记就自然不在任一面板内。

返回顺序即 yaml 里的书写顺序，**首位是 claude-opus-5**：46 号脚本的交互项以它作
参照水平，顺序变了回归系数的解读就变了，故顺序是接口的一部分，不排序、不去重打乱。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

__all__ = ["GRID_YAML", "load_grid", "panel", "PANEL_VERSIONS"]

GRID_YAML = Path(__file__).resolve().parent.parent / "experiments/judge_runner/grid_config.yaml"

PANEL_VERSIONS = ("v1.1", "v1.2")


def load_grid(path: Optional[Path] = None) -> dict:
    """读 grid_config.yaml，原样返回（含 grid_version / defaults / models）。"""
    p = Path(path) if path else GRID_YAML
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def panel(version: str = "v1.2", path: Optional[Path] = None) -> list[str]:
    """某个网格版本的**分析面板**模型 id 列表，按 yaml 书写顺序。

    参数
    ----
    version : "v1.2"（默认，论文主口径）或 "v1.1"（含循环性的对照口径）。

    这里给的是"进分析的面板"，不是"跑过网格的模型"：后者还包括退出的两个循环性
    模型与覆盖不全的 MiniMax-M3，它们的判定结果都保留在 `results/judge/` 下。
    """
    if version not in PANEL_VERSIONS:
        raise ValueError(f"未知面板版本 {version!r}，可选 {PANEL_VERSIONS}")
    drop = "retired_v1_2" if version == "v1.2" else "added_v1_2"
    return [m["id"] for m in load_grid(path)["models"]
            if not m.get(drop) and not m.get("panel_exclude")]
