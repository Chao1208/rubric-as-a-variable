"""2612.22475v1 英文图。Codex /root · 2026-12-17 03:08 上海。仅用于历史版本重现。"""
from __future__ import annotations

from pathlib import Path
from style import (BASE_PT, COL_W, FULL_W, FONT_FILES, HC, LC, PC, PM, REF, REPORT_JC, REPORT_JL,
                   REPO, T, VC, VM, _LANG, errbar, font_family, font_manager, lang, legend_below,
                   panel_label, plt, save, set_lang)


NAME = {"zh": {"gold": "金标准", "M0": "同义改写", "M1": "复合化", "M2": "主观化", "M3": "去自包含",
               "M4": "负向化", "M5": "粗粒化", "cot": "P0 原提示", "direct": "P1 无推理", "intent": "P2 按意图", "all": "合并", "noM1": "去复合化合并"},
        "en": {"gold": "Gold", "M0": "Paraphrase", "M1": "Compounding", "M2": "Subjectivizing", "M3": "Context removal",
               "M4": "Negating", "M5": "Coarsening", "cot": "P0 original", "direct": "P1 no reasoning",
               "intent": "P2 intent", "all": "pooled", "noM1": "pooled excl. M1"}}


def vname(v: str, code: bool = False) -> str:
    n = NAME[_LANG["v"]][v]
    return f"{v} {n}" if code and v.startswith("M") else n


LATIN_PRIMARY = ("Arial", "Liberation Sans", "TeX Gyre Heros", "Nimbus Sans")


def font_family_latin(available=None) -> list:
    import os
    if os.environ.get("PAPER_LATIN_FONT"):
        return [os.environ["PAPER_LATIN_FONT"], "DejaVu Sans"]
    if available is None:
        available = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in LATIN_PRIMARY if f in available][:1] + ["DejaVu Sans"]


def apply(salt: str) -> None:
    if _LANG["v"] == "zh":
        for f in FONT_FILES:
            if Path(f).exists():
                font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": font_family() if _LANG["v"] == "zh" else font_family_latin(),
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


def paper_ps():
    from panels import PanelStyle
    return PanelStyle(errbar=errbar, lab=lambda v: vname(v), lab_code=lambda v: vname(v, True), T=T,
                      vc=VC, vm=VM, pc=PC, pm=PM, lc=LC, hc=HC, jc=REPORT_JC, jl=REPORT_JL, ref=REF,
                      ms=3.6, fs=BASE_PT - 1, lw=.7)
