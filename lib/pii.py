"""标注员 / 审核员真名的识别、计数与替换（发布前 PII 扫描与一次性脱敏共用）。

撰写者：develop agent（匿名化）　时间：2026-10-12 14:55

本模块**只放纯函数**：真名集合由调用方（`113_pii_scan.py`）从 `Dataset/dispatch/` 的平台
导出里在内存中取，本模块不读任何含真名的文件、不打印、不落盘任何真名。

匹配口径
--------
- 每个真名同时查 4 种编码形态：原文、JSON `\\uXXXX` 转义（小写 / 大写十六进制，
  `json.dumps(ensure_ascii=True)` 的产物）、URL 百分号编码（平台链接里可能出现）。
- 含非 ASCII 字符的名字按子串匹配；纯 ASCII 的名字（如平台登录名）按**词边界**、
  不区分大小写匹配，避免 `li` 之类短串在英文正文里误报。
- 长度 < 2 的串、纯数字、以及本项目自己的匿名代号（`G3-A2`、`a07`、`r12`、`s05`、`aXX`）
  不视为真名。
"""
from __future__ import annotations

import json
import re
import urllib.parse
from typing import Dict, Iterable, List, Optional, Set

#: 本项目的匿名代号形态：正式批组内代号 G<k>-A<i> / 审核员 G<k>-R<i>、试点批 P-A<i>、
#: 稳定性臂 aNN、101 的 rNN、sNN、模板 aXX
ANON_CODE_RE = re.compile(r"^(G\d+-[AR]\d+|P-A\d+|[arsAR]\d{1,3}|aXX)$")


def group_codes(names: Iterable[str], prefix: str) -> Dict[str, str]:
    """组内真名 → 匿名代号 `<prefix>-A1`…（按姓名排序编号，只为稳定）。

    这是 `53_parse_batch4k.anon_codes` 的口径（G7/G8 起用于正式批解析件，99 的报告同一映射）；
    试点批（42）用 prefix=`P`。组内 ≤ 9 人时代号的字典序与姓名序一致，
    故按标注员键排序的下游（59.label_matrix 等）行序不变。
    """
    return {n: f"{prefix}-A{i + 1}" for i, n in enumerate(sorted(set(names)))}


def split_names(s) -> List[str]:
    """平台 `标注_user` 一类聚合列：顿号分隔 → 去空白后的名字列表（空值 → []）。"""
    if not s:
        return []
    return [x.strip() for x in str(s).split("、") if x and x.strip()]


def names_from_user_info(raw) -> List[str]:
    """`*_真实用户信息` 列（JSON 数组，每个元素是 dict）→ 其中所有 `*_name` 字段的值。

    坏 JSON / 非数组返回 []（平台导出偶有空串）。
    """
    if not raw:
        return []
    try:
        info = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, json.JSONDecodeError):
        return []
    if isinstance(info, dict):
        info = [info]
    out = []
    for u in info if isinstance(info, list) else []:
        if isinstance(u, dict):
            out += [str(v).strip() for k, v in u.items()
                    if str(k).endswith("_name") and v and str(v).strip()]
    return out


def is_candidate(name: str) -> bool:
    """该串是否当作真名候选（剔除过短、纯数字、匿名代号、常见占位值）。"""
    s = (name or "").strip()
    if len(s) < 2 or s.isdigit() or ANON_CODE_RE.match(s):
        return False
    return s.lower() not in {"none", "null", "nan", "admin", "system", "unknown", "test"}


def encodings(name: str) -> List[str]:
    """一个名字在文本里可能出现的编码形态（去重、保序）。纯 ASCII 名只有原文一种。"""
    forms = [name]
    if not name.isascii():
        esc = json.dumps(name, ensure_ascii=True)[1:-1]          # \\u5f20 小写十六进制
        forms += [esc, re.sub(r"\\u([0-9a-f]{4})", lambda m: "\\u" + m.group(1).upper(), esc),
                  urllib.parse.quote(name)]
    return list(dict.fromkeys(forms))


def _compile(forms: List[str], form2name: Dict[str, str]):
    """编码形态 → 一个正则：非 ASCII 名子串匹配，ASCII 名词边界匹配；长形态优先。"""
    uni = [f for f in forms if not form2name[f].isascii()]
    asc = [f for f in forms if form2name[f].isascii()]
    parts = []
    if uni:
        parts.append("|".join(re.escape(f) for f in sorted(set(uni), key=len, reverse=True)))
    if asc:
        parts.append(r"(?<![A-Za-z0-9_])(?:"
                     + "|".join(re.escape(f) for f in sorted(set(asc), key=len, reverse=True))
                     + r")(?![A-Za-z0-9_])")
    # 非 ASCII 备选不区分大小写也无副作用；ASCII 登录名需要不区分大小写
    return re.compile("|".join(f"(?:{p})" for p in parts), re.I) if parts else None


class NameMatcher:
    """把一组真名编译成一个正则；`count` 计命中次数，`replace` 按映射替换为代号。

    `names` 为真名集合；`codes` 为可选的 真名 → 代号 映射（替换时用，缺省代号为 `fallback`）。
    长名优先匹配（正则按长度降序排列备选项），避免短名吃掉长名的前缀。
    """

    def __init__(self, names: Iterable[str], codes: Optional[Dict[str, str]] = None,
                 fallback: str = "[匿名]"):
        self.names: Set[str] = {n.strip() for n in names if is_candidate(n)}
        self.codes = dict(codes or {})
        self.fallback = fallback
        self._form2name: Dict[str, str] = {}
        for n in self.names:
            for f in encodings(n):
                self._form2name.setdefault(f.lower() if n.isascii() else f, n)
        self._re = _compile(list(self._form2name), self._form2name)

    def __len__(self) -> int:
        return len(self.names)

    def name_of(self, hit: str) -> str:
        """命中片段 → 对应的真名（只在内存里用）。"""
        return self._form2name.get(hit) or self._form2name.get(hit.lower()) or hit

    def present(self, text: str) -> List[str]:
        """快速预筛：文本里以子串形式出现过的编码形态（C 层 `in`，不跑大正则）。

        大正则在几十 MB 的文件上要跑分钟级，故先用 `in` 找出可能命中的形态，
        `count` 只对这些形态编一个小正则精确计数（词边界 / 长名优先口径不变）。
        """
        low = None
        out = []
        for f, n in self._form2name.items():
            if n.isascii():
                low = text.lower() if low is None else low
                if f in low:
                    out.append(f)
            elif f in text:
                out.append(f)
        return out

    def count(self, text: str) -> int:
        """文本里真名（任一编码形态）的命中次数。"""
        forms = self.present(text) if self._re is not None else []
        if not forms:
            return 0
        sub = NameMatcher((), fallback=self.fallback)
        sub._re = _compile(forms, {f: self._form2name[f] for f in forms})
        return sum(1 for _ in sub._re.finditer(text))

    def replace(self, text: str) -> str:
        """把每处命中换成映射里的代号（无映射 → `fallback`）。代号原样写出，不再编码。"""
        if self._re is None:
            return text
        return self._re.sub(lambda m: self.codes.get(self.name_of(m.group(0)), self.fallback), text)
