"""论文图的共用样式：尺寸、全局配色、字体、语言开关与误差棒。

撰写者：develop agent（论文图表）　时间：2026-10-16 16:56
工单：openspec/changes/paper-rewrite/figures.md

约定
----
- 单栏宽 COL_W = 3.3 in，通栏 FULL_W = 6.9 in；最终尺寸下字号 ≥ 7 pt（基准 7.5 pt）。
- 同一概念全文同色（Okabe–Ito 色盲安全配色）：判据版本 VC、判定提示 PC、三组人 HC、四层分解 LC。
  灰度可读靠标记形状与填充区分，不只靠颜色。
- SVG 用 svg.fonttype = 'none'（文字保留为文本，中文由浏览器字体渲染）；PDF 嵌入 TrueType（fonttype 42）。
- 误差棒复用 98_three_layer.errbar（百分位 CI 偶发不夹住点估计时臂长截到 0，与实验报告同一实现）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

REPO = Path(__file__).resolve().parent.parent.parent
ROOT = REPO
sys.path.insert(0, str(REPO))

COL_W, FULL_W = 3.3, 6.9
BASE_PT = 7.5

#: 判据版本（gold、M0–M5）
VC = {"gold": "#000000", "M0": "#8c8c8c", "M1": "#E69F00", "M2": "#56B4E9",
      "M3": "#009E73", "M4": "#CC79A7", "M5": "#D55E00"}
VM = {"gold": "o", "M0": "o", "M1": "s", "M2": "D", "M3": "^", "M4": "v", "M5": "P"}
#: 判定提示 P0 / P1 / P2（对应 121 的 cot / direct / intent）
PC = {"cot": "#000000", "direct": "#0072B2", "intent": "#CC6677"}
PM = {"cot": "o", "direct": "s", "intent": "^"}
#: 三组人（主批次 / 同人配对 / 同义改写对照）与 judge 一侧
HC = {"h1": "#08306b", "h2": "#2171b5", "h3": "#6baed6", "judge": "#555555"}
#: 四层分解（Paul Tol 色盲安全；共享偏差取最深的靛蓝以突出，明度递减保证灰度可读）
LC = {"ev1": "#88CCEE", "mu2": "#DDCC77", "eta": "#332288", "xi": "#44AA99"}
#: 一致率之差的三项分解：人类两项用蓝系（同 HC 的人类色），judge 自身偏差用酒红
DC = {"dclarity": "#2171b5", "dhnoise": "#9ecae1", "down": "#882255"}
REF = "#9d9d9d"  # 参照线

NAME = {"zh": {"gold": "金标准", "M0": "同义改写", "M1": "复合化", "M2": "主观化", "M3": "去自包含",
               "M4": "负向化", "M5": "粗粒化", "cot": "P0 原提示", "direct": "P1 无推理", "intent": "P2 按意图", "all": "合并", "noM1": "去复合化合并"},
        "en": {"gold": "Gold", "M0": "Paraphrase", "M1": "Compound", "M2": "Subjective", "M3": "De-contextual",
               "M4": "Negated", "M5": "Coarsened", "cot": "P0 original", "direct": "P1 no reasoning",
               "intent": "P2 intent", "all": "pooled", "noM1": "pooled excl. M1"}}

_LANG = {"v": "zh"}


def set_lang(lang: str) -> None:
    _LANG["v"] = lang


def lang() -> str:
    return _LANG["v"]


def T(zh: str, en: str) -> str:
    """按当前语言取标签。"""
    return zh if _LANG["v"] == "zh" else en


def vname(v: str, code: bool = False) -> str:
    """版本 / 提示的显示名；code=True 时带 M 编号（如 "M1 复合化"）。"""
    n = NAME[_LANG["v"]][v]
    return f"{v} {n}" if code and v.startswith("M") else n


#: 中文字体：首选组（macOS，论文图的原始字体，逐字节复现以它为准），无则按序回退到 Linux / Windows 常见 CJK 字体。
CJK_PRIMARY = ("Hiragino Sans GB", "Arial Unicode MS")
CJK_FALLBACK = ("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "Source Han Sans CN", "WenQuanYi Zen Hei",
                "WenQuanYi Micro Hei", "Microsoft YaHei", "SimHei", "PingFang SC", "Heiti SC", "Droid Sans Fallback")
FONT_FILES = ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/Library/Fonts/Arial Unicode.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf")


def font_family(available=None) -> list:
    """→ rcParams 的 font.family 列表（可回退）。

    撰写者：develop agent（公开仓库导出）　时间：2026-10-22 18:20。
    首选组里有任一可用 → 只用首选组中可用者（在原机器上 = ["Hiragino Sans GB", "Arial Unicode MS"]，SVG 逐字节不变）；
    否则取回退表里第一个可用者；都没有 → 只剩 DejaVu Sans（中文显示为方框，但不报错）。
    环境变量 `PAPER_CJK_FONT` 可强制指定。`available` 仅供测试注入（缺省 = matplotlib 已注册的字体名集合）。
    """
    import os
    if os.environ.get("PAPER_CJK_FONT"):
        return [os.environ["PAPER_CJK_FONT"], "DejaVu Sans"]
    if available is None:
        available = {f.name for f in font_manager.fontManager.ttflist}
    prim = [f for f in CJK_PRIMARY if f in available]
    if prim:
        return prim + ["DejaVu Sans"]
    fb = [f for f in CJK_FALLBACK if f in available][:1]
    return fb + ["DejaVu Sans"]


def apply(salt: str) -> None:
    """全局 rcParams；salt 让各图 SVG 内的 id 互不相同（多张 SVG 内嵌同一 html）。"""
    for f in FONT_FILES:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": font_family(),
        "mathtext.fontset": "stixsans",
        "font.size": BASE_PT, "axes.titlesize": BASE_PT + .5, "axes.labelsize": BASE_PT,
        "xtick.labelsize": BASE_PT - .3, "ytick.labelsize": BASE_PT - .3, "legend.fontsize": BASE_PT - .5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "axes.unicode_minus": True, "legend.frameon": False,
        "svg.fonttype": "none", "svg.hashsalt": f"paper-{salt}", "pdf.fonttype": 42,
        "figure.dpi": 100, "savefig.bbox": "tight", "savefig.pad_inches": .02,
        "axes.titlelocation": "left", "axes.titleweight": "bold",
    })


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_M98 = {}


def errbar(ax, ys, rs, k=100, color="#000", marker="o", label=None, size=3.5, horiz=True, mfc=None):
    """点 + 95% CI 误差棒（实验报告 98_three_layer.errbar 的同一实现；mfc 为空心标记的填充色）。"""
    if "m" not in _M98:
        _M98["m"] = _load("m98_three_layer", "experiments/analysis/98_three_layer.py")
    _M98["m"].errbar(ax, ys, rs, k, color, marker, label, size, horiz)
    if mfc is not None:
        ax.containers[-1][0].set_markerfacecolor(mfc)       # ErrorbarContainer[0] 是数据点那条线


def panel_label(ax, s: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.set_title(s, loc="left", fontsize=BASE_PT + .5, fontweight="bold", pad=3)


def legend_below(ax, ncol=2, dy=-0.32, **kw):
    """图例放到坐标轴下方（单栏图里避免压住数据）；dy 为相对轴高的下移量。"""
    kw = {"handlelength": 1.1, "columnspacing": .9, "handletextpad": .4, "borderaxespad": 0, **kw}
    return ax.legend(loc="upper center", bbox_to_anchor=(.5, dy), ncol=ncol, **kw)


def save(fig, out_dir: Path, name: str) -> list[Path]:
    """写 SVG 与 PDF；返回路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = "" if _LANG["v"] == "zh" else "_en"
    ps = [out_dir / f"{name}{suf}.svg", out_dir / f"{name}{suf}.pdf"]
    for p in ps:
        fig.savefig(p)
    plt.close(fig)
    return ps


# ---------------------------------------------------------------- 面板样式（panels.py 的 ps 参数）
#: 4 个代表 judge（121 / 108 共用）的报告配色与短名
REPORT_JC = {"gpt-6-astra": "#4c78a8", "claude-opus-5": "#e45756", "DeepSeek-V4-Flash": "#54a24b", "GLM-5.2": "#b279a2",
             "mean": "#222222", "panel": "#222222"}
REPORT_JL = {"gpt-6-astra": "gpt-6-astra", "claude-opus-5": "opus-5", "DeepSeek-V4-Flash": "DS-V4-Flash", "GLM-5.2": "GLM-5.2",
             "mean": "4 judge 集成", "panel": "4 judge 平均"}


def paper_ps():
    """论文样式：Okabe–Ito 全局配色、单栏字号、按 --lang 选显示名。"""
    from panels import PanelStyle
    return PanelStyle(errbar=errbar, lab=lambda v: vname(v), lab_code=lambda v: vname(v, True), T=T,
                      vc=VC, vm=VM, pc=PC, pm=PM, lc=LC, hc=HC, jc=REPORT_JC, jl=REPORT_JL, ref=REF,
                      ms=3.6, fs=BASE_PT - 1, lw=.7)


def report_ps(names: dict | None = None, **kw):
    """实验报告样式（中文、大图）：显示名默认 "M1 复合化"（= 98.VLAB），names 覆盖（如 121 的提示全名）；
    其余字段（vc / pc / lc / hc / jc / ms / fs …）可按报告原配色覆盖，保持一份报告内颜色语义不变。"""
    from panels import PanelStyle
    zh = NAME["zh"]
    nm = {**{v: (v if v == "gold" else f"{v} {zh[v]}") for v in ("gold", "M0", "M1", "M2", "M3", "M4", "M5")},
          **{p: zh[p] for p in ("cot", "direct", "intent")}, "all": "全部版本", **(names or {})}
    base = dict(errbar=errbar, lab=lambda v: nm.get(v, v), lab_code=lambda v: nm.get(v, v), T=lambda zh_, en: zh_,
                vc=VC, vm=VM, pc=PC, pm=PM, lc=LC, hc=HC, jc=REPORT_JC, jl=REPORT_JL, ref="#9d9d9d",
                ms=5.0, fs=8.0, lw=.8)
    return PanelStyle(**{**base, **kw})
