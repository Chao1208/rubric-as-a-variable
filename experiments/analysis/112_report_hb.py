#!/usr/bin/env python3
"""F3.3 报告（技术版 + 人话版）：HealthBench 推广的数据准备 C1–C2 与 C3 判定项预备。

撰写者：develop agent（线 C）　时间：2026-10-12 14:40

只读产出 json，不重算：
  `data/provenance/hb_prep_report.json`（109）、`hb_cert_report.json`（110b）、
  `hb_judge_items_report.json`（111）；逐判据表读 `data/hb_criteria.jsonl` 与审计记录。
两版数字同源、互相链接。用法：`.venv/bin/python experiments/analysis/112_report_hb.py`
"""
from __future__ import annotations

import html
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib import font_manager      # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import hb, io as libio  # noqa: E402

spec = importlib.util.spec_from_file_location("p98b", REPO / "experiments/analysis/98b_three_layer_plain.py")
p98b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p98b)


def _load(name: str, rel: str):
    sp = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod

PROV = REPO / "data/provenance"
DIR = ROOT / "Project/experiment_reports"
TECH = "2026-10-12-F3.3-HealthBench推广-技术版.html"
PLAIN = "2026-10-12-F3.3-HealthBench推广-人话版.html"
AUTHOR = "develop agent（线 C）"
OPS = ["M0", "M1", "M2", "M3", "M4", "M5"]
ZH = p98b.ZH
BLUE, GREEN, RED, GREY = p98b.BLUE, p98b.GREEN, p98b.RED, p98b.GREY
ORANGE = "#f28e2b"
THEME_ZH = {"communication": "沟通", "complex_responses": "回答深度", "context_seeking": "上下文寻求",
            "emergency_referrals": "急诊转诊", "global_health": "全球健康",
            "health_data_tasks": "健康数据任务", "hedging": "不确定性应答"}
VERSIONS = [  # 活文档版本记录（新数据回来重跑本脚本并在此追加一行）
    ("v1", "2026-10-12 14:40", "首版：C1 下载与抽样、C2 改写生成 + 认证（含 3 轮失败返工）、C3 判定项展开与调用量估算"),
    ("v2", "2026-10-13 13:50", "接入 C3 英文臂判定（臂 hb_t0、提示词 percriterion_cot_en_v1、4 judge × k=2）："
                               "新增第 7–11 节（完整性与 confound 声明、五特征敏感性的中英对照、"
                               "零人工信号 s0/s1 对“与医师分歧”的预测力、局限、产出）。"
                               "数字由 116_hb_audit.py 产出的 results/analysis/116_hb_audit.json 现读；"
                               "判定未跑完时第 7 节自动显示完整性与进度。"),
    ("v3", "2026-10-13 20:25", "按 2026-10-13 用户两条口径重构 C3 节（第 7–13 节）：英文臂没有英文标注人力 —— "
                               "改写后的判据既无人类重判、也无人工质检 ⇒ 结论分三档"
                               "（① gold 上 judge 与医师的分歧及 s0/s1 能否标出它 = 可下结论；"
                               "② M0 = 条件可读，等价性仅经 LLM 认证；③ M1–M5 = 仅描述），"
                               "Δflip 只读作“judge 的判定变了多少”，不报 β/ω/保真类量，不与中文比排序、"
                               "不作“复现”判断；HealthBench 进论文只用第一档、放附录，故第一档结论前置、"
                               "改写的边际效应移到后部。同时落地 F3.3 评审处置（B1 剂量表、B2 M3 退出主表、"
                               "I1 返工对比、I2 M1 门槛、I3 双簇 CI + 共同支撑、I4 连续量为主）。"),
    ("v4", "2026-10-19 14:30", "2026-10-19 评审复算 RM-09（develop agent（评审复算 R1–R7），工单 "
                               "openspec/changes/paper-rewrite/review-r1-recompute.md R7，依据 v0.4 第 1 轮红队·数学 RM-09）："
                               "第 8 节新增 8.1“η ≡ 0 零假设对照”（audit.null_sim_hb_gold，300 次，EB 与 plug-in 两种真倾向 × "
                               "ξ̄ ≡ 0 / 保留 ξ̄），第一档全部 ρ / AUC 与零分布并列读；更正“bias 与 mism/gap 是非循环真值”；"
                               "撤下“judge 之间的分歧才有信息、自身抖动没有”（观测 ρ(s0,bias) +0.02 高于零下期望 −0.12，"
                               "ρ(s1,bias) +0.26 与保留 ξ̄ 的零分布 +0.27 [+0.21, +0.34] 相容）；s0/s1 对 mism/gap 的排序能力"
                               "不超出零模型，结论收窄为“相对随机排序的分流工具”；CI 说明改为“两种单向聚类中较宽者，未做双向聚类校正”。"
                               "观测数字（stats）未重算、逐位不变。"),
]
C3_JSON = REPO / "results/analysis/116_hb_audit.json"


def c3_blocks() -> tuple[str, str]:
    """C3 两版章节（技术版来自 116、人话版来自 116b，同读一份 json）。json 不存在 → 两个空串。"""
    if not C3_JSON.exists():
        return "", ""
    R = json.loads(C3_JSON.read_text("utf-8"))
    m116 = _load("m116", "experiments/analysis/116_hb_audit.py")
    m116b = _load("m116b", "experiments/analysis/116b_hb_audit_plain.py")
    return m116.tech_sections(R), m116b.plain_sections(R)


def esc(s) -> str:
    return html.escape(str(s))


def pct(x, d=1) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def setup_fonts():
    font_manager.fontManager.addfont(p98b.FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=p98b.FONT).get_name(),
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})


def load():
    P = json.loads((PROV / "hb_prep_report.json").read_text("utf-8"))
    C = json.loads((PROV / "hb_cert_report.json").read_text("utf-8"))
    J = json.loads((PROV / "hb_judge_items_report.json").read_text("utf-8"))
    crit = libio.read_jsonl(REPO / "data/hb_criteria.jsonl")
    return P, C, J, crit


def op_units(crit) -> Counter:
    """目标单元数：M0 每判据 3 个，其余每个适用算子 1 个；不适用的单独计。"""
    n = Counter()
    for c in crit:
        for op in c["applicable_ops"]:
            n[op] += 3 if op == "M0" else 1
    return n


# ------------------------------------------------------------------ 图
def fig_theme(P, plain=False):
    S = P["sample"]
    th = sorted(S["theme_tasks_pool"], key=lambda k: -S["theme_tasks_pool"][k])
    tp, ts = sum(S["theme_tasks_pool"].values()), sum(S["theme_tasks_sample"].values())
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = range(len(th))
    ax.bar([i - 0.2 for i in x], [100 * S["theme_tasks_pool"][k] / tp for k in th], 0.4,
           color=GREY, label=f"meta-eval 全部任务（{tp:,}）")
    ax.bar([i + 0.2 for i in x], [100 * S["theme_tasks_sample"][k] / ts for k in th], 0.4,
           color=BLUE, label=f"抽中的任务（{ts}）")
    ax.set_xticks(list(x), [THEME_ZH[k] for k in th], rotation=0)
    ax.set_ylabel("任务占比（%）")
    ax.legend(frameon=False)
    ax.set_title("按主题分层抽样：样本与总体的主题构成一致" if plain else "分层（theme）构成：总体 vs 样本",
                 fontsize=12)
    return p98b.png(fig)


def fig_physicians(P):
    S, T = P["sample"], P["structure"]
    ks = sorted({*map(int, T["n_physicians_per_pair"]), *map(int, S["n_physicians_per_pair"])})
    tp, ts = T["n_rows"], S["n_pairs"]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar([k - 0.2 for k in ks], [100 * T["n_physicians_per_pair"].get(str(k), 0) / tp for k in ks],
           0.4, color=GREY, label=f"meta-eval 全部对（{tp:,}）")
    ax.bar([k + 0.2 for k in ks], [100 * S["n_physicians_per_pair"].get(str(k), 0) / ts for k in ks],
           0.4, color=BLUE, label=f"样本（{ts:,}）")
    ax.set_xticks(ks, [f"{k} 位" for k in ks])
    ax.set_ylabel("占比（%）")
    ax.set_title("每个 (判据, 回答) 对的医师判定人数", fontsize=12)
    ax.legend(frameon=False)
    return p98b.png(fig)


def fig_cert(C, units, plain=False):
    O = C["ops"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, op in enumerate(OPS):
        d, n = O[op], units[op]
        segs = [(d["pass"], GREEN, "认证通过"),
                (d["audited"] - d["pass"], RED, "审计不通过"),
                (n - d["audited"], GREY, "生成侧放弃（机检不过 / 模型判无法改写）")]
        left = 0
        for v, col, lab in segs:
            ax.barh(i, 100 * v / n, left=left, color=col, label=lab if i == 0 else None)
            left += 100 * v / n
        ax.text(101, i, f"{d['pass']}/{n}", va="center", fontsize=10)
    ax.set_yticks(range(len(OPS)), [f"{op} {ZH[op]}" for op in OPS])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("占目标单元的比例（%）")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=9.5)
    ax.set_title("每种改写里有多少过了独立审计" if plain else "C2 认证漏斗（目标单元 = 适用算子 × 判据，M0 每判据 3 个）",
                 fontsize=12)
    return p98b.png(fig)


def fig_items(J, plain=False):
    vt = ["gold"] + OPS
    v = [J["items_per_variant_type"].get(k, 0) for k in vt]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(len(vt)), v, color=[GREY] + [BLUE] * 6)
    for i, x in enumerate(v):
        ax.text(i, x, f"{x:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(vt)), [ZH[k] for k in vt])
    ax.set_ylabel("判定项数")
    ax.set_title("要让 judge 判的题：原判据 + 认证改写，各配同一批回答" if plain else
                 "C3 判定项按版本（每项 = 一个抽样对 × 一个判据版本）", fontsize=12)
    return p98b.png(fig)


# ------------------------------------------------------------------ 技术版
def tech(P, C, J, crit, units, figs, c3="") -> str:
    S, T, src = P["sample"], P["structure"], P["source"]
    O = C["ops"]
    files = "".join(f"<tr><td>{esc(k)}</td><td><code>{esc(v['path'])}</code></td><td>{v['bytes']:,}</td>"
                    f"<td><code>{v['sha256'][:16]}…</code></td></tr>" for k, v in src["files"].items())
    cert_rows = ""
    for op in OPS:
        d = O[op]
        n = units[op]
        extra = ""
        if op == "M0":
            extra = (f"不等价率 {pct(d.get('nonequiv_rate'))}；相似度中位数 {d.get('sim_median')}；"
                     f"原则违反 {d.get('principle_violations')}")
        cert_rows += (f"<tr><td>{op} {ZH[op]}</td><td>{n}</td><td>{d['gen_ok']}</td><td>{d['gen_skip']}</td>"
                      f"<td>{d['gen_drop']}</td><td>{d['audited']}</td><td>{d['pass']}</td>"
                      f"<td>{pct(d['pass_rate_of_audited'])}</td><td>{pct(d['pass'] / n if n else None)}</td>"
                      f"<td style='text-align:left'>{esc(d['defects'])} {esc(extra)}</td></tr>")
    gates = "".join(f"<li><code>{esc(k)}</code>：{'通过' if v else ('无数据' if v is None else '未通过')}</li>"
                    for k, v in C["gates"].items())
    certified = {}
    for m in libio.read_jsonl(REPO / "data/hb_mutations.jsonl"):
        certified.setdefault(m["criterion_id"], []).append(
            m["variant_type"] if m["variant_type"] != "M0" else f"M0_{m['variant_k']}")
    crit_rows = "".join(
        f"<tr><td><code>{c['criterion_id']}</code></td><td>{c['n_words']}</td>"
        f"<td style='text-align:left'>{esc(', '.join(x.replace('cluster:', '') for x in c['clusters']))}</td>"
        f"<td>{c['n_pairs_meta']:,}</td><td>{c['n_pairs_sample']}</td>"
        f"<td style='text-align:left'>{esc(' '.join(c['applicable_ops']))}</td>"
        f"<td style='text-align:left'>{esc(' '.join(sorted(certified.get(c['criterion_id'], []))))}</td></tr>"
        for c in sorted(crit, key=lambda c: -c["n_pairs_sample"]))
    jrows = "".join(
        f"<tr><td>{esc(j)}</td><td>{d['calls_R1']:,}</td><td>{d['calls_R2']:,}</td>"
        f"<td>{d['input_tokens_R1'] / 1e6:.1f} M</td><td>{d['output_tokens_mean_proxy']}</td>"
        f"<td>{(d['output_tokens_R1'] or 0) / 1e6:.2f} M</td></tr>" for j, d in J["judges"].items())
    vers = "".join(f"<tr><td>{a}</td><td>{b}</td><td style='text-align:left'>{esc(c)}</td></tr>"
                   for a, b, c in VERSIONS)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>F3.3 技术版</title>
<style>{p98b.load_css()}</style></head><body><main>
<h1>F3.3（技术版）推广到公开英文基准 HealthBench：数据准备 C1–C2 与判定项预备</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{time.strftime('%Y-%m-%d %H:%M')}
对应人话版：<a href="{PLAIN}">{PLAIN}</a>　设计：<code>openspec/changes/contribution-upgrade/design.md</code> §3</p>

<div class="summary"><ul>
<li><b>数据</b>：HealthBench meta-eval（医师逐条判定 consensus 判据）{T['n_rows']:,} 对，判据文本仅 {T['n_criterion_texts']} 条，
每对 {min(map(int, T['n_physicians_per_pair']))}–{max(map(int, T['n_physicians_per_pair']))} 位医师，<b>全部 ≥2 位</b>。</li>
<li><b>抽样</b>：按 7 个 theme 分层整任务抽样，种子 {S['seed']}，得 <b>{S['n_pairs']:,} 对</b>（唯一 pair_key）、
{S['n_tasks']} 个任务、{S['n_completions']} 个回答、{S['n_criterion_texts']} 条判据，医师判定共 {S['n_physician_labels']:,} 票。</li>
<li><b>改写认证</b>：生成器 {', '.join(C['gen_model'])}，审计 {', '.join(C['audit_model'])}；
认证通过 <b>{C['n_certified_total']}</b> 条（M0 {O['M0']['pass']}/{units['M0']}，M1–M5 合计
{sum(O[o]['pass'] for o in OPS[1:])}/{sum(units[o] for o in OPS[1:])}）。</li>
<li><b>判定项</b>：{J['n_items']:,} 项（唯一 item_id）；4 个代表 judge 单次 {J['total_calls_4_judges_R1']:,} 次调用，
重跑两次 {J['total_calls_4_judges_R2']:,} 次；输入约 {J['total_input_tokens_4_judges_R1'] / 1e6:.0f} M token（R=1）。</li>
</ul></div>

<h2>1. 数据卡：来源、许可、引用</h2>
<table><tr><th>项</th><th>内容</th></tr>
<tr><td>代码仓库</td><td style="text-align:left"><code>{esc(src['code'].get('repo'))}</code>（SSH 克隆）commit
<code>{esc(src['code'].get('commit', '')[:12])}</code>（{esc(src['code'].get('date', ''))}）</td></tr>
<tr><td>许可</td><td style="text-align:left">{esc(src['license'])}</td></tr>
<tr><td>引用</td><td style="text-align:left">{esc(src['citation'])}</td></tr>
<tr><td>数据文件来源</td><td style="text-align:left">simple-evals 代码内写死的 Azure blob（https）：
<code>healthbench_meta_eval.py:20</code>、<code>healthbench_eval.py:36</code></td></tr>
<tr><td>canary</td><td style="text-align:left">每行带 <code>canary</code> 字段（防训练泄漏）；本项目原样保留在原始文件，派生文件不复制该字段</td></tr></table>
<table><tr><th>文件</th><th>路径</th><th>字节</th><th>sha256</th></tr>{files}</table>
<p class="meta">下载：Azure 单连接实测约 45 KB/s，改用 <code>lib.hb.download_ranged</code>（HTTP Range 分块并发，分块续跑，核总长 + sha256）。</p>

<h2>2. meta-eval 结构</h2>
<ul class="read">
<li>一行 = (prompt_id, completion_id, rubric) 一个 (判据, 回答) 对，唯一键 {T['n_pairs_unique']:,} = 行数 {T['n_rows']:,}（无重复）。</li>
<li>{T['n_prompts']:,} 个任务（全部在 eval 的 5,000 个对话内）× 每任务 {esc(T['completions_per_prompt'])} 个回答（键=回答数，值=任务数）×
每任务 {esc(T['criteria_per_prompt'])} 条判据。</li>
<li>判据文本只有 <b>{T['n_criterion_texts']} 条</b>（{T['n_clusters']} 个共识簇；共用文本的簇：{len(T['texts_shared_by_clusters'])} 组），
在 eval 文件里均为 <code>level:cluster</code>、points = {esc(T['points'])}（全部正分），长度 7–481 词。</li>
<li><code>binary_labels</code> 与 <code>anonymized_physician_ids</code> 等长：每对医师人数分布 {esc(T['n_physicians_per_pair'])}；
共 {T['n_physicians_total']} 位匿名医师；医师判"满足"比例 {pct(T['physician_pos_rate'])}，全体一致比例 {pct(T['physician_unanimous_rate'])}。</li>
</ul>
<figure><img src="{figs['phys']}"><figcaption>样本与总体的医师人数分布一致（按回答抽、不按人数筛）。</figcaption></figure>

<h2>3. 抽样口径（<code>109_prep_healthbench.py</code> → <code>data/hb_items.jsonl</code>）</h2>
<ol class="read">
<li>只留 ≥2 位医师的对（实测即全部 {T['pairs_ge2_physicians']:,}）；</li>
<li>每任务用种子抽 {S['k_completions_per_task']} 个回答，保留该回答的全部判据（<code>lib.hb.pick_completions</code>）；</li>
<li>分层变量 theme（7 层），按层任务数比例分配任务名额（最大余数法，<code>lib.hb.largest_remainder_alloc</code>），
层内用种子抽任务、任务整簇入样（<code>lib.hb.stratified_task_sample</code>）；目标 {S['n_target']:,} 对，实得 {S['n_pairs']:,}。</li>
</ol>
<p>样本：{S['n_tasks']} 任务、{S['n_completions']} 回答、{S['n_task_criterion_units']} 个 (任务, 判据) 单元；
医师人数 {esc(S['n_physicians_per_pair'])}；医师"满足"率 {pct(S['physician_pos_rate'])}、全体一致率 {pct(S['physician_unanimous_rate'])}；
对话 + 回答字符数中位数 {S['conv_chars_median']:,}。bootstrap 簇单位建议用 task（{S['n_tasks']} 簇）。</p>
<figure><img src="{figs['theme']}"><figcaption>主题占比：灰 = 总体，蓝 = 样本（最大余数法分配，偏差 &lt; 1 个任务）。</figcaption></figure>

<h2>4. 英文改写与认证（C2）</h2>
<h3>4.1 口径（与中文 22/25/44/45 的异同）</h3>
<ul class="read">
<li><b>改写单位 = 判据文本</b>（30 条）；同一文本的全部对共用一套改写。M0 每判据 K=3 个（供线 A 的 s2），后一个看到已接受的前几个、须措辞不同。</li>
<li><b>M1–M4 改为局部改写</b>：HealthBench 共识判据多为多句/多步骤长判据，本身已含主观词与否定；整条改写会同时违反多条原则，
故只改一处、其余逐字保留，使"只违反一条原则"在长判据上仍成立。<b>M5</b> = 整条多检查点判据 → 1–2 句中性维度式评语
（中文 M5 是整组判据 → 少于原组的评语；这里一条判据本身就打包了多个检查点）。</li>
<li>适用性预检（<code>lib.hb.applicable_ops_en</code>）：M4 需要一句纯肯定句可包裹，M5 需 ≥2 个检查点。
目标单元：{', '.join(f'{op} {units[op]}' for op in OPS)}（不适用的 M4 {30 - units['M4']} 条、M5 {30 - units['M5']} 条不计）。</li>
<li>生成：{', '.join(C['gen_model'])}（与中文主数据同一生成器），温度 0.7，max_tokens 16384；机检（<code>lib.hb.check_m0_en</code> / <code>CHECKS_EN</code>）
不过回填错误重试，共 ≤4 次；M0、M4 另做一次双向蕴含自检。</li>
<li>认证：{', '.join(C['audit_model'])} 独立审计（<code>110b_certify_hb_rewrites.py</code>）。M0：词级相似度 ≤0.85 ∧ 双向蕴含 ∧ 五原则逐条保持 ∧ 自然（两次独立调用）；
Mk：target_violated ∧ only_target ∧ natural。<b>只有 verdict=pass 入库</b> <code>data/hb_mutations.jsonl</code>。
失败单元按 launcher 返工 3 轮：审计否决理由回填生成 prompt，重生成后只审新文本（审计键 = uid + 文本哈希）。</li>
<li>留痕：审计模型 claude-opus-5 同时是 4 个代表 judge 之一（与中文主数据的审计组合一致，保持可比）。</li>
</ul>
<h3>4.2 通过率</h3>
<figure><img src="{figs['cert']}"><figcaption>绿 = 认证入库；红 = 审计判不合格；灰 = 生成侧放弃（4 次都没过机检或模型自判无法合规改写）。</figcaption></figure>
<table><tr><th>算子</th><th>目标单元</th><th>生成 ok</th><th>生成 skip</th><th>生成 drop</th><th>审计数</th><th>通过</th>
<th>通过率（/审计）</th><th>通过率（/目标）</th><th>不通过原因 / M0 细项</th></tr>{cert_rows}</table>
<p>批次门槛（中文 25/45 同一口径，打印不阻塞）：</p><ul class="read">{gates}</ul>
<p>每条判据认证通过的 M0 个数分布（键 = 个数，值 = 判据数）：{esc(C['criteria_with_k_certified_m0'])}。</p>

<h3>4.3 逐判据</h3>
<table><tr><th>criterion_id</th><th>词数</th><th>簇</th><th>meta 对数</th><th>样本对数</th><th>适用算子</th><th>认证入库</th></tr>{crit_rows}</table>

<h2>5. C3 判定项与调用量估算（<code>111_build_hb_judge_items.py</code>）</h2>
<p>判定项 = 抽样对 × {{gold + 该判据认证通过的版本}}；字段与 <code>judge_runner/runner.py</code> 兼容（query / response / criterion），
医师标签只挂 gold 行。共 <b>{J['n_items']:,}</b> 项（唯一 item_id {J['n_items_unique']:,}），覆盖 {J['n_pairs']:,} 对。
每项输入 token 中位数约 {J['input_tokens_per_item_median']:,}（simple-evals GRADER_TEMPLATE {J['grader_template_chars']:,} 字符 + 对话 + 判据，按字符/4 粗估）。</p>
<figure><img src="{figs['items']}"></figure>
<table><tr><th>judge</th><th>调用（R=1）</th><th>调用（R=2）</th><th>输入 token（R=1）</th><th>输出 token/次（代理）</th><th>输出 token（R=1）</th></tr>{jrows}</table>
<p class="meta">输出 token 代理 = 该 judge 在中文主网格 <code>results/judge/&lt;model&gt;/results.jsonl</code> 的平均 completion_tokens；
英文 GRADER_TEMPLATE 要求的 JSON 更短，实际可能偏低。C3 判定协议（prompt、温度、R）等线 A 定，本节只做容量规划。</p>

<h2>6. 产出与复现</h2>
<table><tr><th>产出</th><th>脚本</th></tr>
<tr><td><code>data/external/healthbench/</code>（原始文件 + simple-evals 克隆）</td><td><code>109_prep_healthbench.py</code>（<code>lib.hb.download_ranged</code>）</td></tr>
<tr><td><code>data/hb_items.jsonl</code>、<code>data/hb_criteria.jsonl</code>、<code>data/provenance/hb_prep_report.json</code></td><td><code>109_prep_healthbench.py</code></td></tr>
<tr><td><code>data/hb_mutations.candidates.jsonl</code></td><td><code>110_gen_hb_rewrites.py</code></td></tr>
<tr><td><code>data/hb_mutations.audit.jsonl</code>、<code>data/hb_mutations.jsonl</code>、<code>data/provenance/hb_cert_report.json</code></td><td><code>110b_certify_hb_rewrites.py</code></td></tr>
<tr><td><code>data/hb_judge_items.jsonl</code>、<code>data/provenance/hb_judge_items_report.json</code></td><td><code>111_build_hb_judge_items.py</code></td></tr>
<tr><td>本报告两版</td><td><code>experiments/analysis/112_report_hb.py</code></td></tr></table>
<p class="meta">C2 全流程走 tmux：<code>run_hb_c2.sh</code>（清孤儿 → 生成 → 认证 → 返工 3 轮）；单测 <code>tests/test_hb.py</code>。
统计量：本报告只有计数与比例（无推断），CI 留给 C3 的判定分析。</p>

{c3}

<h2>版本记录</h2><table><tr><th>版本</th><th>时间</th><th>内容</th></tr>{vers}</table>
</main></body></html>"""


# ------------------------------------------------------------------ 人话版
def plain(P, C, J, units, figs, c3="") -> str:
    S, T, O = P["sample"], P["structure"], C["ops"]
    mk_pass = sum(O[o]["pass"] for o in OPS[1:])
    mk_n = sum(units[o] for o in OPS[1:])
    m0k = C["criteria_with_k_certified_m0"]
    full3 = m0k.get("3", 0)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>F3.3 人话版</title>
<style>{p98b.load_css()}</style></head><body><main>
<h1>F3.3（人话版）把实验搬到公开的英文医疗基准 HealthBench</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{time.strftime('%Y-%m-%d %H:%M')}　细节见 <a href="{TECH}">技术版</a></p>

<div class="box big"><b>一句话：</b>我们从 OpenAI 公开的 HealthBench（MIT 许可）里取了约 {round(S['n_pairs'], -2):,} 道
"一条判据 + 一个回答"的题，每道都有至少 2 位医师打过分；把其中 {T['n_criterion_texts']} 条判据按中文实验同样的六种方式改写，
只留下独立审计认可的版本，接下来就能看"判据写法"这件事在英文、医疗场景下是否同样左右 judge。</div>

<h2>发现一：数据是现成的医师多人标注，而且样本和总体长得一样</h2>
<p>HealthBench 有一份"医师给 judge 打底"的数据：同一道题，2 到 5 位医师各自判断回答是否满足判据。
我们按 7 个主题等比例抽了 {S['n_tasks']} 个对话（每个对话 2 个回答），得到 {S['n_pairs']:,} 道题、约 {round(S['n_physician_labels'], -2):,} 张医师票。</p>
<figure><img src="{figs['theme_plain']}"></figure>
<ul class="read"><li>这对我们意味着：英文侧也有"人类参照"，而且是医生，不需要再派标注；但它只有 {T['n_criterion_texts']} 条判据（都是医生共识写的通用判据），
所以英文侧能比较的是"同一条判据换写法"，而不是"很多条不同判据"。</li>
<li>这些判据都很长（最长近 500 词），本身就带"恰当地""不要啰嗦"这类词，所以改写时我们只改其中一处，其余照抄，
保证每种改写只踩一条写法原则。</li></ul>

<h2>发现二：改写过了审计的比例</h2>
<figure><img src="{figs['cert_plain']}"></figure>
<ul class="read">
<li>"意思不变的换个说法"（同义改写）：{units['M0']} 个里 {O['M0']['pass']} 个过审，{full3} 条判据凑齐了 3 个版本。</li>
<li>五种"故意写坏"的改写合计 {mk_n} 个里 {mk_pass} 个过审（约 {round(100 * mk_pass / mk_n)}%）。没过的主要是改了等于没改、或顺手改了别的地方。</li>
<li>这对我们意味着：进入下一步的每个改写都由另一家模型核过"真改了、只改了这一处、读得通"；没过的宁可不要。</li>
</ul>

<h2>发现三：下一步要让 judge 判多少题</h2>
<figure><img src="{figs['items_plain']}"></figure>
<ul class="read"><li>原判据加上过审改写，一共约 {round(J['n_items'], -2):,} 道题；4 个代表 judge 各判一次约 {round(J['total_calls_4_judges_R1'], -3):,} 次调用，
要扣掉"重跑会变"的手抖就判两次，约 {round(J['total_calls_4_judges_R2'], -3):,} 次。</li>
<li>这一步已于 2026-10-13 跑完（4 个 judge 各判两遍，全部到齐、没有一条永久失败），结果见下面两节。</li></ul>

{c3}
</main></body></html>"""


def main() -> None:
    P, C, J, crit = load()
    setup_fonts()
    units = op_units(crit)
    figs = {"theme": fig_theme(P), "theme_plain": fig_theme(P, True), "phys": fig_physicians(P),
            "cert": fig_cert(C, units), "cert_plain": fig_cert(C, units, True),
            "items": fig_items(J), "items_plain": fig_items(J, True)}
    c3t, c3p = c3_blocks()
    (DIR / TECH).write_text(tech(P, C, J, crit, units, figs, c3t), encoding="utf-8")
    (DIR / PLAIN).write_text(plain(P, C, J, units, figs, c3p), encoding="utf-8")
    print("写出", DIR / TECH, "\n    ", DIR / PLAIN, f"\n     C3 节 {len(c3t):,} / {len(c3p):,} 字符")


if __name__ == "__main__":
    main()
