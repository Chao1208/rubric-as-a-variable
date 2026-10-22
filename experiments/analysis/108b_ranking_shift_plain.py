#!/usr/bin/env python3
"""F3.2 人话版报告：判据写法会不会改变被评模型的排名（少术语、一节一图）。

撰写者：develop agent（线 B）　时间：2026-10-12 13:25

只读 `108_ranking_shift.py --stage compute` 的产出 json，不重算任何统计量；技术细节见同名"技术版"。
用法：.venv/bin/python experiments/analysis/108b_ranking_shift_plain.py

修订（develop agent（F3.1/F3.2 评审修正），2026-10-14 17:15）：按 F3.2 评审改写——主口径 8 个被评模型（排除改写作者）、
主结论改为"和同义改写比"（Holm 后）、不再给写法排序、M5 带同条数对照、人类锚点只报"judge 与人的差"，
不再说"边缘显著"与"6 种写法方向一致"；状态横幅按真实完成度。仍只读技术版 json。

修订（develop agent（评审复算 R1–R7），2026-10-19 14:10；工单 openspec/changes/paper-rewrite/review-r1-recompute.md R4）：
发现二后加"按覆盖率归一"的并排读法（只读技术版 json 的 holm_cov / *_cov 键）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402

_s = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
p98b = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p98b)
_s = importlib.util.spec_from_file_location("m108", REPO / "experiments/analysis/108_ranking_shift.py")
m108 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m108)

SRC = m108.OUT
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.2-判据写法与模型排名-人话版.html"
TECH = "2026-10-12-F3.2-判据写法与模型排名-技术版.html"
AUTHOR = "develop agent（线 B）；评审修正：develop agent（F3.1/F3.2 评审修正）"
VERS = m108.VERS
ZH = p98b.ZH | {"gold": "原判据"}
BLUE, GREEN, RED, GREY = p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY


def figs(d: dict) -> dict:
    X = d["m8"]
    models = X["models"]
    sh = [m108.short(m) for m in models]
    out = {}
    # 图 1：原判据下的排行榜（8 模型，4 judge 均值）
    g = [X["gold"][j]["scores"] for j in m108.JUDGES if X["gold"].get(j, {}).get("scores")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    s = np.mean(g, axis=0) * 100
    o = np.argsort(s)
    ax.barh(range(len(o)), s[o], color=BLUE, height=.6)
    for y_, x in enumerate(s[o]):
        ax.text(x + .3, y_, f"{x:.0f}", va="center")
    ax.set_yticks(range(len(o)))
    ax.set_yticklabels([sh[i] for i in o])
    ax.set_xlim(max(0, s.min() - 15), 100)
    ax.set_xlabel("得分（满分 100：判据满足的比例，4 个 judge 平均）")
    out["board"] = p98b.png(fig)
    # 图 2：和同义改写比，同一道题上谁好谁坏多翻了几个百分点
    W = VERS[1:]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    yy = np.arange(len(W))[::-1]
    for y_, v in zip(yy, W):
        c = X["contrast"][f"{v}|flip_task|mean"]
        sig = X["holm"][f"{v}|flip_task"] < .05
        est, lo, hi = (c["delta"]["est"] * 100, c["delta"]["ci"][0] * 100, c["delta"]["ci"][1] * 100)
        ax.barh(y_, est, height=.55, color=RED if sig else GREY)
        ax.plot([lo, hi], [y_, y_], color="#333", lw=1.2)
        ax.text(max(hi, est) + .4, y_, f"{est:+.0f}" + ("" if sig else "（分不出）"), va="center", fontsize=10)
    ax.axvline(0, color="#333", lw=.8)
    ax.set_yticks(yy)
    ax.set_yticklabels([ZH[v] for v in W])
    ax.set_xlabel("比同义改写多翻的比例（百分点；红 = 校正后仍显著，横线 = 95% 区间）")
    out["contrast"] = p98b.png(fig)
    # 图 3：M5 vs 同样只用 2 条原判据
    mc = X["m5_control"]["by_judge"]["mean"]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    vals = [mc["flip_task"]["ctrl_mean"] * 100, mc["flip_task"]["test"] * 100]
    ax.barh([1, 0], vals, color=[GREY, RED], height=.55)
    for y_, x in zip([1, 0], vals):
        ax.text(x + .4, y_, f"{x:.0f}%", va="center")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["原判据里随机留 2 条", "粗粒化（2 条新判据）"])
    ax.set_xlabel("同一道题上，两个模型谁好谁坏和原排名相反的比例")
    out["m5"] = p98b.png(fig)
    # 图 4：人类锚点，judge 与人看到的强弱差之差
    H = d["human"]["stats"]
    hv = [v for v in m108.HV if H.get(f"{v}|mean", {}).get("gap")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    yy = np.arange(len(hv))[::-1]
    for y_, v in zip(yy, hv):
        gp = H[f"{v}|mean"]["gap"]["gap"]
        ax.plot(gp["est"] * 100, y_, "o", color=RED, ms=7)
        ax.plot([gp["ci"][0] * 100, gp["ci"][1] * 100], [y_, y_], color=RED, lw=1.5)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([ZH[v] for v in hv])
    ax.set_xlabel("judge 看到的 opus-5 领先幅度减去人看到的（百分点；0 = 一样）")
    out["human"] = p98b.png(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-json", default=str(SRC))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    d = json.loads(Path(a.in_json).read_text("utf-8"))
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(), "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    X, X9 = d["m8"], d["m9"]
    f = figs(d)
    comp = d["completeness"]
    done = min(c["done_frac"] for c in comp.values())
    n_bad = sum(c["expected"] - c["ok"] for c in comp.values())
    excl = "、".join(d["meta"]["excluded_author"])
    W = VERS[1:]
    sig = lambda v, st: X["holm"][f"{v}|{st}"] < .05 and X["contrast"][f"{v}|{st}|mean"]["delta"]["est"] > 0
    big = [ZH[v] for v in W if sig(v, "flip_task")]
    same = [ZH[v] for v in W if not sig(v, "flip_task")]
    c_ = lambda v: X["contrast"][f"{v}|flip_task|mean"]["delta"]["est"] * 100
    m0 = X["versions"]["M0|swap|mean"]["task"]
    m5 = X["m5_control"]["by_judge"]["mean"]["flip_task"]
    lb9, lb8 = X9["versions"]["M5|swap|mean"]["lb"], X["versions"]["M5|swap|mean"]["lb"]
    i52 = X9["models"].index(d["meta"]["excluded_author"][0])
    rk = lambda k: m108.RK.ranks(X9["versions"]["M5|swap|mean"][k])[i52]
    lb_any = any(X["versions"][f"{v}|swap|mean"]["lb"]["p_perm"] < .05 for v in VERS)
    H = d["human"]["stats"]
    gaps = {v: H[f"{v}|mean"]["gap"]["gap"] for v in m108.HV if H.get(f"{v}|mean", {}).get("gap")}
    in0 = [ZH[v] for v, g in gaps.items() if g["ci"][0] <= 0 <= g["ci"][1]]
    out0 = [ZH[v] for v, g in gaps.items() if not g["ci"][0] <= 0 <= g["ci"][1]]
    now = time.strftime("%Y-%m-%d %H:%M")
    # 2026-10-19 评审复算 R4（develop agent（评审复算 R1–R7））：按覆盖率归一的并排口径，只读技术版 json 的 holm_cov
    cov_par = ""
    if "holm_cov" in X:
        sigc = lambda v: X["holm_cov"][f"{v}|flip_task"] < .05 and X["contrast"][f"{v}|flip_task_cov|mean"]["delta"]["est"] > 0
        turned = [v for v in W if sigc(v) and not sig(v, "flip_task")]
        cc = lambda v: X["contrast"][f"{v}|flip_task_cov|mean"]["delta"]["est"] * 100
        cov_par = ("<p class=\"big\"><b>换一种算法再看（2026-10-19 补）：</b>同义改写在同一批题上替换掉的判据也有约三成，"
                   "而各写法替换的比例从约四分之一到全部不等。把“多翻了多少”都换算成“每替换掉全部判据会多翻多少”再比"
                   "（假设翻转随替换比例成正比增长），"
                   + ("、".join(f"{ZH[v]}从“分不出来”变成显著多翻（约 {cc(v):.0f} 个点）" for v in turned) + "：在这批题上它替换的判据反而比同义改写少，原算法对它不利；"
                      if turned else "各写法“显著 / 分不出来”的结论不变；")
                   + f"粗粒化是约 {cc('M5'):.0f} 个点（原算法约 {c_('M5'):.0f}）。两种算法我们都报，论文里分开写。</p>")
    one = (f"把判据换个写法（哪怕意思不变），同一道题上\"哪个模型答得更好\"就会多翻一些；和同义改写相比，"
           f"{'、'.join(big)}翻得明显更多，{'、'.join(same)}和同义改写分不出来。" + ("整张排行榜层面，去掉改写作者后没有一种写法能确定地改动名次。" if not lb_any else "整张排行榜层面也有写法能改动名次，见技术版第 6 节。"))
    body = f"""
<h1>F3.2（人话版）判据写法会不会改变模型排名</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　{len(X['models'])} 个被评模型 × 最多 240 道题，4 个 judge 打分；细节见 <a href="{TECH}">技术版</a>（数字同源）。</p>
<div class="pending">数据状态：judge 判定已全部跑完（完成度最低 {done:.1%}，2026-10-15 已把能重试的失败判定补跑完，剩 {n_bad:,} 条补不回来——几乎全是 DeepSeek-V4-Flash 被服务方固定拒答，按永久缺失处理，涉及的题直接不算）。
本页 2026-10-14 按评审意见重写：主结论只看 8 个被评模型，去掉了写判据改写的模型 {excl}（它给自己写的判据下的自己打分）；比较基准从"重跑一次"改成"同义改写"。</div>
<div class="box big"><b>一句话：</b>{one}</div>

<h2>发现一：原判据下的排行榜</h2>
<figure><img src="{f['board']}" alt="排行榜"></figure>
<p class="big">这是后面所有比较的起点。{excl} 不在榜上：所有改写都是它写的，让它参加排名等于"出题人自己答题"。opus-5 同时也是 4 个 judge 之一。</p>

<h2>发现二：和同义改写比，哪些写法让"同一道题谁更好"多翻了</h2>
<figure><img src="{f['contrast']}" alt="和同义改写比"></figure>
<p class="big">先说基准：就算只把判据换成意思相同的说法，同一道题上两个模型的高下也会比"原样再判一次"多翻约 {m0['delta']['est'] * 100:.0f} 个百分点——
所以"改了字就会动"本身不能算某种写法的问题，要和同义改写比。和它比，{'、'.join(f"{ZH[v]}多翻约 {c_(v):.0f} 个点" for v in W if sig(v, 'flip_task'))}；
{'、'.join(same)}和同义改写差不多。几种写法之间谁比谁更坏，我们<b>不排名次</b>：每种写法替换掉的判据比例不同（{'、'.join(f"{ZH[v]} {X['versions'][f'{v}|swap|mean']['cov_mean']:.0%}" for v in W)}），直接比不公平。</p>
{cov_par}

<h2>发现三：粗粒化的影响里，有一部分只是"条数变少"</h2>
<figure><img src="{f['m5']}" alt="M5 对照"></figure>
<p class="big">粗粒化把每道题约 {X['m5_control']['gold_crit_mean']:.0f} 条判据压成 2 条。只要条数变少、打分变粗，排名本来就会更不稳：
从原判据里随机只留 2 条再判一次，同一道题的高下就有约 {m5['ctrl_mean'] * 100:.0f}% 和原来相反；粗粒化是约 {m5['test'] * 100:.0f}%。
多出来的那部分（约 {(m5["test"] - m5["ctrl_mean"]) * 100:.0f} 个点）才能算在"粗粒化写法"头上——{"200 次随机抽取没有一次达到粗粒化的水平，所以写法本身仍有明显影响" if m5["frac_ge"] == 0 else "随机抽取有时也能达到这个水平，写法本身的影响分不太清"}。</p>

<h2>发现四：整张排行榜的名次，去掉改写作者后基本看不出变化</h2>
<p class="big">之前"粗粒化会改排行榜"的结论主要靠 {excl} 一个模型撑着（9 个模型一起排时，它在粗粒化下从第 {rk('scores_R'):.0f} 名跳到第 {rk('scores_T'):.0f} 名）。
把它去掉后，粗粒化下 28 对模型里翻了约 {lb8['flip_test']['est'] * 28:.0f} 对、只重判翻了约 {lb8['flip_noise']['est'] * 28:.0f} 对，{'统计上分不开' if lb8['p_perm'] >= .05 else '仍然显著'}（含它时{'这一差距是显著的' if lb9['p_perm'] < .05 else '也不显著'}）。
排行榜层面翻不翻主要取决于几对本来就分数很接近的模型，这个指标太粗，我们只拿它作参考。复合化以前说的"边缘显著"也不成立。</p>

<h2>发现五：judge 和人看 opus-5 与 qwen3.6 的差距，差不多一样大</h2>
<figure><img src="{f['human']}" alt="人类锚点"></figure>
<p class="big">人类标注目前只覆盖这两个模型。我们看"judge 认为 opus-5 领先多少"减"人认为领先多少"：
{'、'.join(in0)}下都在 0 附近、分不开{('；' + '、'.join(out0) + '下 judge 看到的领先更大') if out0 else ''}。{'粗粒化下 judge 看到的领先略大（约 ' + format(gaps['M5']['est'] * 100, '.0f') + ' 个点，但区间碰到 0）。' if 'M5' in gaps and gaps['M5']['est'] > .03 else ''}
各行用的是不同的一批题，行与行之间不能比。8 个模型的人类标注（G11–G16）已经发出去了，回来后用它替换这一节。</p>

<h2>对我们意味着什么</h2>
<p class="big">判据的具体措辞会影响"同一道题上谁更好"，连意思不变的改写也会，所以 benchmark 应当报告判据写法；
{'、'.join(big)}比同义改写影响更大。但这种影响传到整张排行榜时被大量题目平均掉了，在我们这 8 个模型上还不足以确定地改名次。</p>
"""
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f"<title>F3.2 人话版</title><style>{p98b.load_css()}</style></head><body><main>{body}"
           f'<p class="meta">数字来源：<code>{Path(a.in_json).relative_to(ROOT)}</code>（由 108_ranking_shift.py 生成，compute 时间 {d["meta"]["时间"]}）；'
           f"本页由 <code>experiments/analysis/108b_ranking_shift_plain.py</code> 生成，新数据回来后重跑即更新。"
           f"{p98b.GAPFILL_PLAIN['policy']}</p>"
           f"</main></body></html>")
    libio.atomic_write_text(Path(a.out), doc)
    print(f"[产出] {a.out}（{len(doc) / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
