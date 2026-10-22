"""pytest 公共夹具：把 `` 放进 sys.path，使 `import lib.xxx` 可用。

撰写者：develop agent　时间：2026-09-10 18:40

本测试套件**全部离线**：不发起任何模型 API 调用或网络请求，网关相关一律 mock。
运行：`.venv/bin/python -m pytest tests -q`
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DATA = REPO / "data"
