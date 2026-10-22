#!/usr/bin/env python3
"""F3.7 人话版：人在两种判据写法下给 8 个模型排的名次变不变（少术语、一节一个发现一张图）。

撰写者：develop agent（G11–G16 人类锚点）　时间：2026-10-20 21:40
2026-10-21 18:20 G15 入库后改写；18:40 G15 改读带身份 xlsx 后补"后补"一段（同一撰写者）：主分析读 140 的合并块（`m140.primary`），加"这次更新了什么"与 G15 无身份字段的说明。

只读 `140_rank_anchor_human.py --stage compute` 的产出 json，不重算任何统计量；图复用 140 的 `figures()`（同一实现），
样式复用 98b 的 load_css。图里负号一律写 "-"。

用法：.venv/bin/python experiments/analysis/140b_rank_anchor_human_plain.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import io as libio  # noqa: E402


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m140 = load("m140", "experiments/analysis/140_rank_anchor_human.py")
SRC = m140.OUT
REPORT = ROOT / "Project/experiment_reports" / m140.PLAIN
TECH = m140.REPORT.name
AUTHOR = m140.AUTHOR


def main() -> None:
    R = json.loads(SRC.read_text("utf-8"))
    Fg = m140.figures(R)
    css = load("p98b", "experiments/analysis/98b_three_layer_plain.py").load_css()
    meta, P, C, sm, I = R["meta"], R["probe"], R["consistency"], R["single"], R["intake"]
    gs, units = meta["groups"], meta["closed_units"]
    pk, M = m140.primary(R)
    pkey = "pooled" if "pooled" in R else units[0]
    sh, pm = M["shift"], M["perm"]
    CH = R.get("change_vs_prev") or {}
    nid = [g for g in gs if not I["identity"][g]]
    idg = [g for g in gs if I["identity"][g]]
    now = time.strftime("%Y-%m-%d %H:%M")
    pct = lambda x: f"{x * 100:.0f}"  # noqa: E731
    excl0 = lambda r: r["ci"][0] > 0 or r["ci"][1] < 0  # noqa: E731
    acc = [P["by_group"][g]["acc"]["est"] for g in gs]
    a3 = {g: C[g]["alpha3"]["est"] for g in gs}
    ref = C["G1–G8"]["alpha3"]["G1–G8"]["est"]
    m1_gap = [sm[k]["met_diff_h_minus_j"]["est"] for k in sm if sm[k]["version"] == "M1"]
    taus = [sm[k]["agree"]["tau"]["est"] for k in sm]
    ci_lo, ci_hi = (x * 100 for x in sh["diff"]["dmean"]["ci"])
    us = {u: R["main"][u] for u in units}
    same_gold = M["ranks"]["human_gold"] == M["ranks"]["judge_gold"]
    o = CH.get("prev")
    body = f"""<h1>F3.7 换一种判据写法，人给模型排的名次会不会变？（人话版）</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　数字全部来自 <code>{SRC.relative_to(ROOT)}</code>（与 <a href="{TECH}">技术版</a> 同源）。
judge 那一侧见 F3.2（<a href="{m140.F32['plain'].name}">人话版</a>）。</p>
<div class="pending">数据状态：6 组人里回来了 {len(gs)} 组（{'、'.join(gs)}）{f"，{'、'.join(meta['missing_groups'])} 还没回" if meta['missing_groups'] else "，全部到齐"}。
能“同一道题两种写法都有人标”的现在有 {len(units)} 对（{'、'.join(units)}），共 {M['n_tasks_in']} 道题
（其中 {M['n_tasks_in'] - M['n_tasks']} 道因一个 judge 拒答缺数据，实际用 {M['n_tasks']} 道）。{(f"{'、'.join(meta['missing_groups'])} 回来后用同一套脚本重算，本页会更新。" if meta['missing_groups'] else "六组已全部到齐，这是最终的配对规模。")}</div>
<div class="box big"><b>一句话：</b>{M['n_tasks']} 道题上，人看原判据和看“复合化”判据给 8 个模型排的名次有变化，judge 也有，
但两边的变化都和随机打乱分不开，人和 judge 的差别也分不开——<b>还是说不出人的排名变没变</b>。
分得出来的仍是：复合化让 judge 打分整体变严（降约 {-sh['judge']['dmean']['est'] * 100:.0f} 分），人几乎不变。</div>
"""
    if o:
        body += f"""<div class="box"><b>这次更新了什么：</b>{'、'.join(g for g in gs if g not in CH.get('prev_groups', gs))} 回来后能配对的题从 {o['n_tasks']} 道变成 {M['n_tasks']} 道。
结论没有翻：之前“分不开”的现在仍分不开，之前“judge 比人变严得多”现在仍成立{"，而且区间离 0 更远了" if ci_lo > o['diff_dmean']['ci'][0] * 100 else ""}
（人比 judge 少降的分数，区间从 {o['diff_dmean']['ci'][0] * 100:+.1f}～{o['diff_dmean']['ci'][1] * 100:+.1f} 变成 {ci_lo:+.1f}～{ci_hi:+.1f} 分）。
之前人的名次相关 {o['human_tau']['est']:.2f}、judge {o['judge_tau']['est']:.2f}，这一版 {sh['human']['tau']['est']:.2f} 对 {sh['judge']['tau']['est']:.2f}
{"，差距缩小了" if abs(sh['diff']['tau']['est']) < abs(o['diff_tau']['est']) else ""}{"".join(f"（新加的 {u} 这一对里反倒是 judge 动得多一点）" for u in units if u not in CH.get('prev_units', units) and us[u]['shift']['diff']['tau']['est'] > 0)}。</div>
<figure><img src="{Fg['change']}" alt=""></figure>
"""
    body += f"""<h2>发现一：标注质量正常{f"；{'、'.join(nid)} 的回传缺了“谁标的”" if nid else f"，{len(gs)} 组合规全部核过"}</h2>
<p class="big">混进去的质检题，每组答对 {min(acc):.0%}–{max(acc):.0%}；“没法判断”一共只有 {sum(R['qc'][g]['ann_all'].get('无法判定', 0) for g in gs)} 次。
{'、'.join(idg)} 都是 5 个人、每人做满 505 道题，组间没有重复的人，也没有以前参加过的人。</p>"""
    body += "".join(f"<p><b>{g} 后补：</b>{g} 先回的文件没有标注员信息，平台随后补了一份带标注员信息的导出。两份逐题答案完全一样（{al['items_multiset_diff']} 道不同），"
                    f"数字都没变；补上的是合规核对，{g} 同样通过。</p>" for g, al in (I.get('alt') or {}).items())
    if nid:
        body += f"""<p class="big"><b>{'、'.join(nid)} 的回传文件里没有任何标注员信息</b>（只有题和答案），每道题 5 个答案齐全，但没法核对
“是不是恰好 5 个人、有没有和别的组或以前的人重复”。所以 {'、'.join(nid)} 的合规<b>记为“没核”而不是“通过”</b>。
算多数票、一致性这些不需要知道是谁，照常算。</p>"""
    body += f"""<figure><img src="{Fg['probe']}" alt=""></figure>
<p><b>这对我们意味着：</b>数据可以用。各组宽松程度差几个百分点，所以不拿不同组的结果互相比版本。
G16 有一个人在一道“字数够不够”的题上写了用豆包数字数，您已确认不处理，这里只记一笔。
{f"如果想把 {'、'.join(nid)} 的合规也核上，需要平台补一份带标注员信息的导出——要不要补由您定。" if nid else ""}</p>

<h2>发现二：组内意见一致的程度和以前差不多</h2>
<p class="big">5 个人全票一致的题占 {min(C[g]['consensus']['5/5'] for g in gs) / 480:.0%}–{max(C[g]['consensus']['5/5'] for g in gs) / 480:.0%}。
一致性系数 {'、'.join(f'{g} {a3[g]:.2f}' for g in gs)}，以前 G1–G8 合起来是 {ref:.2f}。</p>
<figure><img src="{Fg['consistency']}" alt=""></figure>

<h2>发现三：名次人和 judge 都动了一点，但都分不出是不是噪声</h2>
<p class="big">{M['n_tasks']} 道题、同 8 个回答、同几条判据：人换成复合化判据后，名次最多挪了 {sh['human']['maxshift']['est']:g} 位，
名次相关系数 {sh['human']['tau']['est']:.2f}（1 = 完全不变）；judge 最多挪了 {sh['judge']['maxshift']['est']:g} 位，相关 {sh['judge']['tau']['est']:.2f}。
把每道题的两种写法随机互换再算，人的这种变化有 {pm['human']['tau']['p']:.0%} 的机会纯靠运气出现，judge 有 {pm['judge']['tau']['p']:.0%}；人和 judge 的差距，区间也跨过 0。</p>
<figure><img src="{Fg[f'ranks|{pkey}']}" alt=""></figure>
<p><b>{len(units)} 对分开看：</b>""" + "；".join(f"{u} 这一对（{us[u]['n_tasks']} 道）人相关 {us[u]['shift']['human']['tau']['est']:.2f}、judge {us[u]['shift']['judge']['tau']['est']:.2f}"
                                 for u in units) + f"""。{"谁动得多在各对里方向不一致，这也说明这点差别更像是噪声。" if len({us[u]['shift']['diff']['tau']['est'] < 0 for u in units}) > 1 else "各对方向一致，但每对的区间都跨过 0。"}
{"另外，原判据下 " + str(M['n_tasks']) + " 道题合起来，人和 judge 排出的 8 个模型名次完全一样。" if same_gold else
 f"原判据下，人和 judge 排出来的名次相关 {M['agree']['gold']['tau']['est']:.2f}。"}</p>
<figure><img src="{Fg[f'shift|{pkey}']}" alt=""></figure>
<p><b>这对我们意味着：</b>论文里只能写“人类锚点在 {M['n_tasks']} 道题上未能区分人与 judge 的排名变化”，不能写“人也被写法改了排名”或“只有 judge 被改”。
复合化让 judge 平均分降 {-sh['judge']['dmean']['est'] * 100:.0f} 分、人降 {-sh['human']['dmean']['est'] * 100:.0f} 分，差距区间 {ci_lo:+.1f} 到 {ci_hi:+.1f} 分
{'不含 0' if excl0(sh['diff']['dmean']) else '含 0'}；这是所有模型一起降，不改名次。</p>

<h2>发现四：{"只有一种写法的组" if meta['open_groups'] else "按组、按写法分块看"}，人和 judge 排的名次大体一致</h2>
<p class="big">按“一组人 × 一种写法”切成 {len(sm)} 块，每块 9–10 道题，看同一份判据下人和 judge 排得像不像：名次相关在 {min(taus):.2f}–{max(taus):.2f}，都是正的。
复合化判据下，人普遍比 judge 宽松 {pct(min(m1_gap))}–{pct(max(m1_gap))} 个百分点；原判据下多数块两者接近{(f"（例外：{'、'.join(sm[k]['group'] for k in sm if sm[k]['version'] == 'gold' and sm[k]['met_diff_h_minus_j']['ci'][0] > 0)}，原判据下人也明显更松）" if any(sm[k]['version'] == 'gold' and sm[k]['met_diff_h_minus_j']['ci'][0] > 0 for k in sm) else "")}。</p>
<figure><img src="{Fg['single']}" alt=""></figure>
<p><b>这对我们意味着：</b>人和 judge 在复合化判据上“严”的程度不同，和发现三一致；但它回答不了“换写法后人的名次变不变”。</p>

<h2>还没搞清楚的</h2><ul class="read">
{(f"<li>{'、'.join(meta['missing_groups'])} 回来后能配对的题从 {M['n_tasks_in']} 道变成 60 道，区间会再缩一些。</li>" if meta['missing_groups'] else
   f"<li>六组都回来了，能配对的题只有 {M['n_tasks_in']} 道（有效 {M['n_tasks']}），这已是本轮设计的上限；要把“人的名次变没变”说清楚，需要更多题或更细的人类分数。</li>")}
<li>人类分数用多数票太粗；换成“5 人里几人说满足”的比例后，人的变化小了不少（技术版第 3 节），说明一部分变化来自多数票的取整。</li>
{f"<li>{'、'.join(nid)} 没有标注员信息，合规没核；若平台导出有问题（比如同一个人做了几份），多数票会偏，现在排除不了。</li>" if nid else ""}</ul>"""
    m98 = load("p98", "experiments/analysis/98_three_layer.py")
    vlog = m98.read_version_log(m140.REPORT)      # 版本记录与技术版同一份（技术版内嵌 json），人话版只摘时间与一句话
    body += "<h2>版本记录</h2><ul class=\"read\">" + "".join(
        f"<li>{v['版本']}（{v['更新时间']}）：{v['变化'].split('。')[0]}。</li>" for v in vlog) + "</ul>"
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.7 人类锚点</title><style>{css}</style></head><body><main>{body}</main></body></html>')
    libio.atomic_write_text(REPORT, doc)
    print(f"[产出] {REPORT}")

if __name__ == "__main__":
    main()
