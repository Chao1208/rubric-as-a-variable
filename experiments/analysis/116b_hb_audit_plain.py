#!/usr/bin/env python3
"""F3.3 人话版的 C3 节（线 C·C3）：只读 `116_hb_audit.json`，不重算任何统计量。

撰写者：develop agent（线 C·C3）　时间：2026-10-13 13:45（2026-10-13 20:10 按"英文臂无人类标注"重构两节）

与技术版数字同源（同一份 json），口径与 CI 见技术版。图与配色复用
`98b_three_layer_plain.py` 的 load_css / png / FONT；标签只用 ASCII 连字符与普通字符
（Hiragino 无 U+2212 与上标字符）。本脚本不写文件 —— 两版报告统一由
`112_report_hb.py` 落盘；单独运行 `116b_hb_audit_plain.py` 等价于调一次 112。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p98b = _load("p98b_c3", "experiments/analysis/98b_three_layer_plain.py")
JSON = REPO / "results/analysis/116_hb_audit.json"
ZH = {"M0": "换个说法（意思不变）", "M1": "多塞一条要求", "M2": "改成主观词",
      "M3": "拿掉自带的标准", "M4": "改成双重否定", "M5": "笼统成一句评语"}
SIG = {"s0": "同一个 judge 重跑会变", "s1": "judge 之间看法不同", "pdis": "judge 之间原始分歧"}
ORDER = ["M1", "M2", "M3", "M4", "M5"]


def _plt():
    from matplotlib import font_manager
    plt = p98b.plt
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(),
                         "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})
    return plt


def _fig_order(R: dict) -> str:
    """发现五（仅描述）：英文上每种改写让 judge 改判多少（扣掉手抖）。不与中文并排。"""
    plt = _plt()
    St = R["stats"]
    ops = [o for o in ORDER if f"pr_dflip|{o}" in St]
    ops = sorted(ops, key=lambda o: -St[f"pr_dflip|{o}"]["est"])
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(ops))[::-1]
    en = [St[f"pr_dflip|{o}"]["est"] * 100 for o in ops]
    ax.barh(y, en, .5, color=p98b.BLUE)
    for yy, v in zip(y, en):
        ax.text(v + .3, yy, f"{v:.0f}", va="center", fontsize=11, color=p98b.BLUE)
    ax.axvline(0, color="#555", lw=.8)
    ax.set_yticks(y, [ZH[o] for o in ops])
    ax.set_xlabel("把判据改成这样以后，judge 改判的比例（已扣掉重跑就会变的那部分，百分点）")
    ax.set_title("英文医疗题上，哪种改写最容易让 judge 改口（只是“改口”，不代表judge判错了）",
                 fontsize=12.5)
    fig.tight_layout()
    return p98b.png(fig)


def _fig_pick(R: dict) -> str:
    """发现 B：用 judge 自己的不稳定去挑“judge 和医生不一致”的题，能挑中多少。"""
    plt = _plt()
    St = R["stats"]
    sigs = ["s0", "s1", "pdis"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    y = np.arange(len(sigs))[::-1]
    v = [St[f"auc|{s}|mism"]["est"] for s in sigs]
    lo = [St[f"auc|{s}|mism"]["ci"][0] for s in sigs]
    hi = [St[f"auc|{s}|mism"]["ci"][1] for s in sigs]
    col = [p98b.GREEN if l > .5 else p98b.GREY for l in lo]
    ax.barh(y, v, .5, color=col)
    ax.errorbar(v, y, xerr=[np.clip(np.array(v) - np.array(lo), 0, None),
                            np.clip(np.array(hi) - np.array(v), 0, None)],
                fmt="none", ecolor="#555", capsize=3, lw=1)
    for yy, x in zip(y, v):
        ax.text(x + .008, yy, f"{x:.2f}", va="center", fontsize=11)
    ax.axvline(.5, color=p98b.RED, ls="--", lw=1.2)
    ax.text(.502, min(y) - .45, "0.5 = 和瞎猜一样", color=p98b.RED, fontsize=10)
    ax.set_yticks(y, [SIG[s] for s in sigs])
    ax.set_xlim(.4, max(.75, max(hi) + .03))
    ax.set_xlabel("随机拿一道“judge 和医生不一致”的题和一道一致的题，信号把前者排在前面的概率")
    ax.set_title("能不能不看答案、只看 judge 自己打架，就挑出“和医生不一致”的题", fontsize=13)
    fig.tight_layout()
    return p98b.png(fig)


def plain_sections(R: dict) -> str:
    """F3.3 人话版的 C3 节（数据未齐时只给一段进度说明）。

    2026-10-13 用户定的两条口径：① 英文臂没有英文标注人力 —— 改写后的判据既没有人类重判、
    也没有人工质检，所以“改写让 judge 改判多少”只能当现象描述，不能说 judge 判错了；
    ② HealthBench 进论文只用“有医生标注的那一档”、放附录。故先讲有医生真值的发现，
    再把改写的数字放后面，并明确标成“只是描述”。
    """
    St, n, meta = R.get("stats", {}), R["n"], R["meta"]
    if not St:
        done = sum(c.get("n_keys", 0) for c in n["coverage"].values())
        want = n["expected_per_judge"] * len(meta["judges"])
        return ("<h2>发现四：英文判定还在跑</h2>"
                f"<div class=\"box\">4 个 judge 要把 {n['n_items_file']:,} 道题各判两遍，一共约 "
                f"{want:,} 次；现在跑完约 {done:,} 次（{done / max(1, want):.0%}）。"
                "跑完会自动把“judge 打架能不能当体检”和“改写让 judge 改判多少”两节数字补进来。</div>")
    ops = sorted([o for o in ORDER], key=lambda o: -St[f"pr_dflip|{o}"]["est"])
    e = lambda k: St[k]["est"]
    best = max(["s0", "s1", "pdis"], key=lambda s: e(f"auc|{s}|mism"))
    ok = St[f"auc|{best}|mism"]["ci"][0] > .5
    # 2026-10-19 评审复算 RM-09（develop agent（评审复算 R1–R7））：只读技术版 json 的 null 节（η ≡ 0 零分布）
    Nu = R.get("null", {})
    nu_s1 = (f"约在 {Nu['eb_nullxi']['rho|s1|bias']['q'][0]:.2f} 到 {Nu['eb_nullxi']['rho|s1|bias']['q'][1]:.2f} 之间"
             if Nu else "（零分布待补）")
    nu_s0 = f"{Nu['eb_null0']['rho|s0|bias']['mean']:.2f}" if Nu else "—"
    return f"""<h2>发现四：judge 自己打架，确实能指出“judge 和医生不一致”的题</h2>
<div class="box big"><b>一句话：</b>不看任何人工标注，只看“同一个 judge 重跑会不会变”和“几个 judge 之间是否吵架”，
就能把 judge 与医生判得不一样的题往前排：最强的信号是“{SIG[best]}”，排序准确率
{e(f'auc|{best}|mism'):.2f}（0.5 等于瞎猜），{'可信' if ok else '误差区间还压不住 0.5，只能算线索'}。
<b>这是英文这一轮唯一有人类真值、能下结论的发现，论文里 HealthBench 也只用这一条、放附录。</b></div>
<figure><img src="{_fig_pick(R)}"></figure>
<ul class="read">
<li>背景：这 {n['n_gold']:,} 道题用的是 HealthBench 原本的判据，每道都有 2–4 位医生判过，所以能知道 judge 判得对不对。
面板里 4 个 judge 的多数与医生多数不一致的比例约 {e('mism_rate') * 100:.0f}%。</li>
<li>这对我们意味着：<b>判据体检可以不花人工做分流</b> —— 先用 judge 自己的不稳定把可疑的题挑出来，再把人力只花在这些题上。
这是线 A 里唯一站得住的那条结论，在英文上又看到一次。</li>
<li><b>2026-10-19 更正：</b>上一版说“几个 judge 一起偏”只有“judge 之间吵架”看得见、“重跑会变”看不见。
补做“假设 judge 根本没有一起偏”的模拟对照后，这句话撤下：在那种假想世界里，“吵架”和“一起偏”的相关
{nu_s1}，和实测的约 {e('rho|s1|bias'):.2f} 差不多，所以实测的相关不能证明它看得见“一起偏”；
“重跑会变”在假想世界里本应是负的（约 {nu_s0}），实测约 {e('rho|s0|bias'):.2f}，反而偏高。
同样，“能把 judge 和医生不一致的题往前排”在假想世界里也一样能做到，甚至更好——它是好用的<b>分流工具</b>，
但不是“看见 judge 系统性错在哪”的证据。</li>
<li>不能多说的：这里只有 4 个 judge（中文那边是 9 个），每道题只重跑了 2 次，信号很粗；
全库只有 {n['n_criteria']} 条判据文本，所以“某一条判据好不好”这种结论做不了；
医生人数多为 2 位，常出现 1 比 1，这种题在“多数对多数”的口径里只能剔除（约
{n['frac_q_half'] * 100:.0f}%），所以我们同时报了不剔除任何题的连续口径（见技术版）。</li>
</ul>

<h2>发现五：按五种方式改写判据，英文 judge 也会改口 —— 但这一节只能当现象看</h2>
<div class="box big"><b>先说能说到什么程度：</b>英文这一轮<b>没有英文标注人力</b>，这有两层影响。
一是改写后的判据<b>没人重判过</b>：我们只知道“judge 的判定变了多少”，不知道人看了同样的改写会不会也改判，
所以<b>不能说 judge 判错了、也不能说它反应过度</b>（中文那边 F2.1 做过这件事：多塞一条要求、改成主观词这两种改法，
人也会往同一个方向改判，幅度和 judge 差不多）。二是改写<b>没有人工质检</b>，只有一个大模型审过，
而这个审稿模型本身就是 4 个 judge 之一；审稿时被打回、改了再过的那批，效果明显更弱。
所以下面的数字<b>只作描述，不进论文结论，也不和中文比次序</b>。</div>
<figure><img src="{_fig_order(R)}"></figure>
<ul class="read">
<li>读法：横条越长，说明“判据这样写”之后 judge 对同一个回答改口得越多。已经扣掉了“同一个 judge 重跑两次自己就会变”的那部分。
点估计上改口最多的是{ZH[ops[0]]}与{ZH[ops[1]]}，最少的是{ZH[ops[-1]]}。</li>
<li>为什么不能和中文比次序：英文判据是医生写的长判据（中位约 100 个词），本身就已经带主观词、否定、好几个检查点，
所以英文只能在上面<b>局部</b>改一处；中文是整条重写。两者改动的幅度差 5–25 倍，不是一回事。</li>
<li>唯一一条换个说法就能说的：<b>只换说法、意思不变</b>（{ZH['M0']}）也会让 judge 改判约
{e('pr_dflip|M0') * 100:.0f} 个百分点。这一条中文那边也成立。不过“意思真的没变”同样只有大模型审过，
所以严格讲是“如果等价成立，那这就是 judge 自己的不稳定”。</li>
</ul>"""


def main() -> None:
    if not JSON.exists():
        raise SystemExit(f"缺 {JSON}，先跑 116_hb_audit.py --stage compute")
    _load("p112_c3b", "experiments/analysis/112_report_hb.py").main()


if __name__ == "__main__":
    main()
