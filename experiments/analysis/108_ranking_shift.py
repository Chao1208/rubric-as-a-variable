#!/usr/bin/env python3
"""F3.2 判据写法与被评模型排名（技术版）：把判据从 gold 换成 M0 / M1–M5，9 个被评模型的排名会不会变。

撰写者：develop agent（线 B）　时间：2026-10-12 13:10

问题与理论（待本报告验证）
--------------------------
判据级的写法效应（F2.1 / F2.2：改写让判定改判）会不会**传导到被评模型的排名**？
直觉：排名只看模型间的平均分差；若写法效应对各模型同向同量（"整体变严/变松"），排名不变；
只有当写法效应与"模型风格"交互（某类模型的回答更吃某种写法）时排名才会变。
可检验的推论：
  H1  M0（同义改写，意思不变）造成的排名翻转 ≤ 只重跑一次 judge 造成的翻转（Δflip ≈ 0）；
  H2  M1–M5（构造上变坏）至少有一种 Δflip > 0（排名翻转超出重跑噪声）；
  H3  人类锚点：opus-5 − qwen3.6 的得分差在各版本下人与 judge 同向。

口径（全部函数在 `lib/ranking.py`，聚合分复用 `formulas.rubric_score`）
--------------------------------------------------------------------------
任务得分 X[t, m] = 该 task 判据的 polarity 有向 credit 平均（等权、CA 记 0；48 主口径）。
模型得分 = 任务得分在 task 间等权平均（`ranking.model_scores`）。
对每个 judge、每个版本 V ∈ {M0..M5}，同一组任务 × 9 个模型上构造三份矩阵：
    R  gold 判据第 1 遍判定（sample 0）
    T  scope=swap（主口径）：该 task 有 V 版本的判据族换成 V 文本，其余沿用 R 的判定；
       M5 = 整张 rubric 换成 2 条粗粒化判据
    N  与 T 同一批位置，换成 gold 第 2 遍判定（sample 1）；M5 → 整张 gold rubric 第 2 遍
任务集 = 有 V 版本、且 9 个模型 R/T/N 全部有定义的 task。
消融 scope=restricted：rubric 只含有 V 版本的判据族（无稀释）。
指标：榜单级两两胜负翻转（36 对）、任务级单元翻转（任务 × 36 对）、Kendall τ-b；
Δflip = flip(R,T) − flip(R,N)（`ranking.excess_flip`：任务簇 bootstrap CI + 任务内交换置换检验）。
"4 judge 平均"= 4 个 judge 的任务得分矩阵逐元素平均后再算（共同任务集）。
M0 剔除认证失败的 2 条（同 98.M0_CHECK）。
人类锚点：G1–G8 + 876 终标里同一判据在 strong（opus-5）与 weak（qwen3.6）回答上都有人类多数票的
判据配对；人 d_h = credit(strong) − credit(weak)，judge d_j 取同一批判据在本臂 opus-5 / qwen3.6
回答上的判定（回答文本与人类看到的逐字相同）；各版本比较 mean(d_h) 与 mean(d_j) 的符号。

产出
    results/analysis/108_ranking_shift.json
    Project/experiment_reports/2026-10-12-F3.2-判据写法与模型排名-技术版.html（人话版由 108b 生成）
用法（工作区根目录）
    .venv/bin/python experiments/analysis/108_ranking_shift.py --stage compute
    .venv/bin/python experiments/analysis/108_ranking_shift.py --stage report

修订（develop agent（F3.1/F3.2 评审修正），2026-10-14 16:40；工单 openspec/changes/contribution-upgrade/review-fix-f31-f32.md B 节）
-----------------------------------------------------------------------------------------------------------
1. 主口径 8 个被评模型：排除判据改写作者 gpt-5.2（`policy_models.yaml` 的 exclude_from_anchor，
   `lib.package.split_anchor_models`）；9 模型（含改写作者）作敏感性整节保留（评审 B1）。
2. 主检验改为"相对 M0 的增量"（`ranking.version_contrast`，同一组 task 重抽内相减）：
   题内 Δflip(Mk) − Δflip(M0)、得分平移 SD 增量 ΔSD(Mk) − ΔSD(M0)；10 个主检验 Holm 校正。
   "相对重跑"的 Δflip 降为描述量（评审 B3）。主估计量 = 4 judge 集成（逐元素平均的新 judge，评审 I5）。
3. 新增得分平移的跨模型 SD（`ranking.excess_shift_sd`），榜单翻转率降为辅助（评审 I3）。
4. 报各版本替换覆盖率与按覆盖率归一的量；版本两两差做配对检验 + Holm（探索性，评审 I1）。
5. M5：同条数（每题 2 条 gold 判据、第 2 遍判定）对照 + tie 率（评审 I4）。
6. 人类锚点改报 d_j − d_h 配对差（`ranking.anchor_gap`），不报同向率、不跨版本比较（评审 I8）。
7. 缺失 / 失败判定按 task 计数（评审 I6，不补跑）；横幅显示真实完成度（评审 I7）。
8. R/T/N 构造与集成平均移入 `lib/ranking.py`（`build_rtn`、`ensemble_mats`，评审 m1）；p 一律双侧、
   p 下限写 "< 1/n_perm"（评审 m3）。旧口径（9 模型、单侧、浮点伪并列修正前）数字存 json 的 legacy 节。

修订（develop agent（评审复算 R1–R7），2026-10-19 14:05；工单 openspec/changes/paper-rewrite/review-r1-recompute.md R4，v0.4 红队·数学 RM-05）
-----------------------------------------------------------------------------------------------------------
按覆盖率归一的主检验并排：`add_holm_cov` 用已算好的 `*_cov` 置换 p 做同族 10 个的 Holm（json 键 holm_cov、cov_common），
报告第 3.1 节两口径并排 + 结论层变化。补跑：`--stage holm-cov`（只改这两个键，不重抽）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT
sys.path.insert(0, str(REPO))
from lib import formulas as F, ids, io as libio, labels as LB, ranking as RK, stats as S  # noqa: E402
from lib.gateway import cache_key  # noqa: E402
from lib.package import split_anchor_models  # noqa: E402

spec98 = importlib.util.spec_from_file_location("m98", REPO / "experiments/analysis/98_three_layer.py")
m98 = importlib.util.module_from_spec(spec98)
spec98.loader.exec_module(m98)

ARM = "policy_rank"
PROMPT_VER = "percriterion_cot_zh_v1"
ITEMS = REPO / "results/policy_rank/items"
JUDGE_D = REPO / "results/judge" / ARM
POLICY_YAML = REPO / "experiments/data_construction/policy_models.yaml"
RESP_POLICY = REPO / "data/responses_policy.jsonl"
PROBE = REPO / "results/probe/105_policy_probe.json"
OUT = REPO / "results/analysis/108_ranking_shift.json"
REPORT = ROOT / "Project/experiment_reports/2026-10-12-F3.2-判据写法与模型排名-技术版.html"
PLAIN = "2026-10-12-F3.2-判据写法与模型排名-人话版.html"
AUTHOR = "develop agent（线 B）；评审修正：develop agent（F3.1/F3.2 评审修正）"
JUDGES = ["gpt-6-astra", "claude-opus-5", "DeepSeek-V4-Flash", "GLM-5.2"]
JSHORT = {"gpt-6-astra": "gpt-6-astra", "claude-opus-5": "opus-5", "DeepSeek-V4-Flash": "DS-V4-Flash",
          "GLM-5.2": "GLM-5.2", "mean": "4 judge 集成"}
VERS = ["M0", "M1", "M2", "M3", "M4", "M5"]
HV = ["gold", "M1", "M2", "M3", "M4", "M5"]           # 有人类标注的版本
STRONG, WEAK = "claude-opus-5", "qwen3.6-35b-a3b"       # 人类标注覆盖的两个被评模型
B, NPERM, SEED = 2000, 2000, 20261012
ALT = "two-sided"                                       # 全部置换 p 双侧（与双侧 CI 同口径，评审 m3）
N_DRAW, K_SUB = 200, 2                                  # M5 同条数对照：每题抽 2 条 gold 判据，抽 200 次
SETS = {"m8": "主口径：8 个被评模型（排除改写作者）", "m9": "敏感性：9 个被评模型（含改写作者 gpt-5.2）"}
PRIMARY = [("flip_task", "题内 Δflip 增量"), ("sd", "得分平移 SD 增量")]   # 主检验：Mk − M0，k = 1..5


# ================================================================ 装载
def load_policy() -> dict:
    return yaml.safe_load(POLICY_YAML.read_text(encoding="utf-8"))


def load_meta() -> list[dict]:
    fails = {k for k, v in json.loads(m98.M0_CHECK.read_text(encoding="utf-8")).items() if v["verdict"] != "pass"}
    return [r for r in libio.iter_jsonl(ITEMS / "items_meta.jsonl") if r["criterion_id"] not in fails]


def completeness(meta: list[dict]) -> dict:
    """按唯一键核对：gold 期望 k=2、变体 k=1（与 runner --verify-only 同一缓存键）。

    另报非 ok 判定波及的 task 数（按 task_id 去重，分 status；评审 I6）与涉及的被评模型分布。
    """
    out = {}
    for j in JUDGES:
        recs = libio.latest_by_key(libio.iter_jsonl(JUDGE_D / ids.model_slug(j) / "results.jsonl", on_error="skip")) \
            if (JUDGE_D / ids.model_slug(j) / "results.jsonl").exists() else {}
        st = Counter()
        bad_tasks = defaultdict(set)
        bad_models = Counter()
        exp = 0
        for r in meta:
            for s in (range(2) if r["variant_type"] == "gold" else range(1)):
                exp += 1
                k = cache_key(j, PROMPT_VER, r["item_id"], s, tag=ARM)
                status = recs[k]["status"] if k in recs else "missing"
                st[status] += 1
                if status != "ok":
                    bad_tasks[status].add(r["task_id"])
                    bad_models[r["model"]] += 1
        out[j] = {"expected": exp, "ok": st["ok"], "status": dict(st), "done_frac": st["ok"] / exp if exp else 0,
                  "n_tasks_hit": {k: len(v) for k, v in bad_tasks.items()},
                  "n_tasks_hit_any": len(set().union(*bad_tasks.values())) if bad_tasks else 0,
                  "bad_by_model": dict(bad_models)}
    return out


class Book:
    """一个 judge 的判定 + 元数据索引：(model, task) → gold 判据 / 各版本判据。"""

    def __init__(self, meta: list[dict], v_by_s: dict):
        self.v0, self.v1 = v_by_s.get(0, {}), v_by_s.get(1, {})
        self.pol = {r["item_id"]: r["polarity"] for r in meta}
        self.anc = {r["item_id"]: r["has_fact_anchor"] for r in meta}
        self.gold = defaultdict(dict)                     # (m, t) → {family: iid}
        self.var = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # V → (m,t) → family → [iid]
        for r in meta:
            key = (r["model"], r["task_id"])
            if r["variant_type"] == "gold":
                self.gold[key][r["family_id"]] = r["item_id"]
            else:
                self.var[r["variant_type"]][key][r["family_id"]].append(r["item_id"])

    def score(self, iids, verdicts):
        return F.rubric_score(iids, verdicts, self.pol, self.anc)

    def rtn(self, version: str, key: tuple, scope: str = "swap"):
        """(R, T, N, cov) 四元组；该 task 无此版本 → None。构造口径见 `ranking.build_rtn`。"""
        G = self.gold.get(key)
        V = self.var[version].get(key)
        return RK.build_rtn(G or {}, V or {}, self.v0, self.v1, self.score, scope=scope, whole=version == "M5")

    def gold_pair(self, key):
        """全 gold rubric 第 1 / 第 2 遍得分。"""
        G = self.gold.get(key)
        if not G:
            return None
        g = list(G.values())
        return self.score(g, self.v0), self.score(g, self.v1)


def mats(book: Book, version: str, models: list, tasks: list, scope: str = "swap"):
    """→ (XR, XT, XN, 任务列表, cov)：所列模型三份都有定义的任务；cov = 逐任务替换覆盖率。"""
    sc = {"R": defaultdict(dict), "T": defaultdict(dict), "N": defaultdict(dict)}
    cv = {}
    for m in models:
        for t in tasks:
            x = book.rtn(version, (m, t), scope)
            if x is None or any(v is None for v in x[:3]):
                continue
            for k, v in zip("RTN", x[:3]):
                sc[k][m][t] = v
            cv[t] = x[3]
    XR, order = RK.score_matrix(sc["R"], models)
    XT, _ = RK.score_matrix(sc["T"], models, tasks=order)
    XN, _ = RK.score_matrix(sc["N"], models, tasks=order)
    return XR, XT, XN, order, np.array([cv[t] for t in order], dtype=float)


def mean_mats(per: dict) -> tuple:
    """4 judge 的 (XR, XT, XN, order, cov) → 共同任务上的逐元素平均（集成 judge，`ranking.ensemble_mats`）。"""
    return RK.ensemble_mats(per)


# ================================================================ 人类锚点
def human_pairs() -> tuple[dict, dict]:
    """同一判据在 strong / weak 两个回答上都有人类多数票的配对：cid → (credit_s, credit_w, version, task)。"""
    m96 = m98.load_module("p96", "experiments/analysis/96_merge_g1g6.py")
    H, info = m98.load_human(m96)
    pol = {r["criterion_id"]: r["polarity"] for r in libio.iter_jsonl(ITEMS / "items_meta.jsonl")
           if r["model"] == STRONG}
    by = defaultdict(dict)
    for r in H.itertuples():
        cid, tier = ids.split_item_id(r.item_id)
        if cid in pol and r.final in (LB.ZH_MET, LB.ZH_UNMET):
            by[cid][tier] = (LB.credit(r.final, pol[cid]), r.version)
    out = {cid: (d["strong"][0], d["weak"][0], d["strong"][1], ids.task_id_of(cid))
           for cid, d in by.items() if "strong" in d and "weak" in d}
    return out, {"n_items": info["n"], "groups": info["groups"], "n_pairs": len(out),
                 "by_version": dict(Counter(v[2] for v in out.values()))}


def anchor_stats(pairs: dict, books: dict, rng) -> dict:
    """各版本：人 mean(d_h) 与各 judge mean(d_j)（同一批判据配对、只用 judge 两侧都有判定的），任务簇 CI。"""
    res = {}
    for v in HV:
        cids = sorted(c for c, x in pairs.items() if x[2] == v)
        for jn, bk in list(books.items()) + [("mean", None)]:
            rows = []
            for c in cids:
                cs, cw = pairs[c][0], pairs[c][1]
                if jn == "mean":
                    dj = [_dj(b, c) for b in books.values()]
                    if any(x is None for x in dj):
                        continue
                    dj = float(np.mean(dj))
                else:
                    dj = _dj(bk, c)
                    if dj is None:
                        continue
                rows.append((cs - cw, dj, pairs[c][3]))
            if not rows:
                res[f"{v}|{jn}"] = {"n": 0}
                continue
            dh, dj, tk = (np.array(x) for x in zip(*rows))
            cl = S.build_clusters(list(tk), order="sorted")
            draws = S.joint_cluster_bootstrap({"t": list(tk)}, {"h": ("t", lambda i: dh[i].mean()),
                                                                 "j": ("t", lambda i: dj[i].mean())}, b=B, rng=rng)
            res[f"{v}|{jn}"] = {"n": len(rows), "n_task": len(cl),
                                "human": {"est": float(dh.mean()), "ci": list(S.percentile_ci(draws["h"]))},
                                "judge": {"est": float(dj.mean()), "ci": list(S.percentile_ci(draws["j"]))},
                                "same_sign": RK.sign_agree(float(dh.mean()), float(dj.mean())),
                                "item_sign_agree": float(np.mean([np.sign(a) == np.sign(b) for a, b in zip(dh, dj)])),
                                "gap": RK.anchor_gap(dh, dj, list(tk), b=B, rng=rng)}   # 新主指标 d_j − d_h（评审 I8）
    return res


def _dj(book: Book, cid: str):
    a, b = book.v0.get(f"{cid}__{ids.model_slug(STRONG)}"), book.v0.get(f"{cid}__{ids.model_slug(WEAK)}")
    pa = book.pol.get(f"{cid}__{ids.model_slug(STRONG)}")
    if a is None or b is None or pa is None:
        return None
    return LB.credit(a, pa) - LB.credit(b, pa)


# ================================================================ compute
def gen_summary(cfg: dict) -> dict:
    """被评回答规模与生成质量（唯一键 (task, model)）。"""
    out = {}
    recs = {}
    for src in sorted({m["source"] for m in cfg["models"]}):
        p = REPO / src
        if p.exists():
            for r in libio.iter_jsonl(p, on_error="skip"):
                recs[(r["task_id"], r["model"])] = r
    for m in cfg["models"]:
        rs = [r for (t, mm), r in recs.items() if mm == m["id"]]
        ok = [r for r in rs if r.get("status", "ok") == "ok" and r["text"] != "GEN_FAILED"]
        ct = [r.get("completion_tokens") for r in ok if r.get("completion_tokens")]
        out[m["id"]] = {"n_ok": len(ok), "n_records": len(rs),
                        "status": dict(Counter(r.get("status", "ok" if r["text"] != "GEN_FAILED" else "failed") for r in rs)),
                        "finish_length": sum(1 for r in ok if r.get("finish_reason") == "length"),
                        "median_chars": float(np.median([len(r["text"]) for r in ok])) if ok else None,
                        "median_ctok": float(np.median(ct)) if ct else None}
    return out


def gold_block(books: dict, models: list, tasks: list, rng) -> tuple[dict, dict]:
    """gold 判据下的模型得分（逐 judge）+ 只重跑（全 gold 第 1 遍 vs 第 2 遍）+ 换 judge 的榜单翻转。"""
    gold, cross, gold_X = {}, {}, {}
    for j, bk in books.items():
        sc0, sc1 = defaultdict(dict), defaultdict(dict)
        for m in models:
            for t in tasks:
                x = bk.gold_pair((m, t))
                if x and x[0] is not None:
                    sc0[m][t] = x[0]
                    if x[1] is not None:
                        sc1[m][t] = x[1]
        X0, o0 = RK.score_matrix(sc0, models)
        gold_X[j] = (X0, o0)
        X0b, ob = RK.score_matrix(sc0, models, tasks=RK.score_matrix(sc1, models)[1])
        X1b, _ = RK.score_matrix(sc1, models, tasks=ob)
        g = {"n_tasks": len(o0), "scores": RK.model_scores(X0).tolist() if len(o0) else None}
        if len(o0):
            draws = np.array([RK.model_scores(X0, rng.integers(0, len(o0), len(o0))) for _ in range(B)])
            g["ci"] = [list(S.percentile_ci(draws[:, i])) for i in range(len(models))]
            g["ranks"] = RK.ranks(g["scores"]).tolist()
        if len(ob):
            g["rerun"] = {"n_tasks": len(ob), **RK.leaderboard_flip(RK.model_scores(X0b), RK.model_scores(X1b)),
                          "task_level": RK.task_pair_flip(X0b, X1b)}
        gold[j] = g
    for a in range(len(JUDGES)):
        for b_ in range(a + 1, len(JUDGES)):
            ja, jb = JUDGES[a], JUDGES[b_]
            com = sorted(set(gold_X[ja][1]) & set(gold_X[jb][1]))
            if len(com) < 2:
                continue
            pick = lambda j: gold_X[j][0][[gold_X[j][1].index(t) for t in com]]
            cross[f"{ja}|{jb}"] = {"n_tasks": len(com),
                                   **RK.leaderboard_flip(RK.model_scores(pick(ja)), RK.model_scores(pick(jb)))}
    return gold, cross


def n_avail(books: dict, v: str, models: list) -> int:
    """有版本 v、且所列模型都有该版本判定项的 task 数（缺失剔除前的分母，评审 I6）。"""
    bk = next(iter(books.values()))
    ts = defaultdict(set)
    for (m, t) in bk.var[v]:
        if m in models:
            ts[t].add(m)
    return sum(1 for s in ts.values() if len(s) == len(models))


def align(xa: tuple, xb: tuple):
    """两版本的 (XR, XT, XN, order, cov) → 共同任务上的 XR、(TA, NA, cA)、(TB, NB, cB)。

    swap 口径下 R 都是"全部 gold 判据第 1 遍"，同一题两版本的 R 行必须逐元素相同（断言）。
    """
    com = sorted(set(xa[3]) & set(xb[3]))
    ia = np.array([xa[3].index(t) for t in com], dtype=int)
    ib = np.array([xb[3].index(t) for t in com], dtype=int)
    if len(com) and not np.allclose(xa[0][ia], xb[0][ib]):
        raise AssertionError("两版本共同任务上的 R 不一致")
    return xa[0][ia], (xa[1][ia], xa[2][ia], xa[4][ia]), (xb[1][ib], xb[2][ib], xb[4][ib]), com


R4_TAG = "2026-10-19 评审复算 R4"
R4_AUTHOR = "develop agent（评审复算 R1–R7）"


def add_holm_cov(blk: dict) -> dict:
    """按覆盖率归一的主检验并排（v0.4 第 1 轮评审 RM-05，工单 openspec/changes/paper-rewrite/review-r1-recompute.md R4）。

    同一族 10 个检验（M1–M5 × {题内 Δflip、SD}，集成 judge），p 取 `{v}|{st}_cov|mean` 的任务内交换置换 p
    （`ranking.version_contrast(per_cov=True)`，compute 时已与未归一口径同批算好），Holm 在这 10 个之内（`ranking.holm`），
    与现主检验同族、同做法。另记共同任务上的平均覆盖率 cov_A、cov_M0：归一与未归一用的是同一组任务，
    故 cov = E_raw / E_cov（`a`、`b` 两侧各自精确成立）。只读已有键、不重抽，未归一口径的键逐位不变。
    """
    C = blk.get("contrast", {})
    blk["holm_cov"] = RK.holm({f"{v}|{st}": C.get(f"{v}|{st}_cov|mean", {}).get("p_perm", float("nan"))
                               for v in VERS[1:] for st, _ in PRIMARY})
    cc = {}
    for v in VERS[1:]:
        for st, _ in PRIMARY:
            r, n_ = C.get(f"{v}|{st}|mean"), C.get(f"{v}|{st}_cov|mean")
            if r and n_ and n_["a"]["est"] and n_["b"]["est"]:
                cc[f"{v}|{st}"] = {"cov_A": r["a"]["est"] / n_["a"]["est"], "cov_M0": r["b"]["est"] / n_["b"]["est"],
                                   "n_tasks": r["n_tasks"]}
    blk["cov_common"] = cc
    return blk


def stage_holm_cov(out_json: Path) -> None:
    """只给既有 108 json 补 holm_cov / cov_common（m8、m9），不重跑 compute（其余键逐位不变）。"""
    R = json.loads(out_json.read_text("utf-8"))
    for tag in ("m8", "m9"):
        add_holm_cov(R[tag])
    R["meta"]["revised_r4"] = (f"{R4_TAG}（{R4_AUTHOR}）：补 m8/m9 的 holm_cov（按覆盖率归一的主检验 Holm，同族 10 个）与 "
                               f"cov_common（共同任务上的平均覆盖率）；只读已有 *_cov 置换 p，未重抽。{time.strftime('%Y-%m-%d %H:%M')}")
    libio.atomic_write_json(out_json, R)
    print(f"[产出] {out_json}：holm_cov " + "、".join(f"{k} {p:.3f}" for k, p in R["m8"]["holm_cov"].items()))


def version_block(books: dict, models: list, tasks: list, rng, *, full: bool) -> dict:
    """一组被评模型下：各版本 R/T/N 的描述量 + 相对 M0 的增量（主检验）+ 版本两两差（探索）。

    full=False（9 模型敏感性）只算集成 judge 与主检验，省去逐 judge 的相对 M0 增量与两两差。
    """
    out = {"versions": {}, "contrast": {}, "pairwise": {}}
    MX = {}
    for v in VERS:
        for scope in ("swap", "restricted"):
            if v == "M5" and scope == "restricted":
                continue
            per = {j: mats(bk, v, models, tasks, scope) for j, bk in books.items()}
            mm = mean_mats(per)
            per = {**per, **({"mean": mm} if mm and len(mm[3]) else {})}
            for jn, X in per.items():
                XR, XT, XN, o, cov = X
                key = f"{v}|{scope}|{jn}"
                if scope == "swap":
                    MX[(v, jn)] = X
                if len(o) < 5:
                    out["versions"][key] = {"n_tasks": len(o)}
                    continue
                e = {"n_tasks": len(o), "n_avail": n_avail(books, v, models), "cov_mean": float(cov.mean()),
                     "scores_R": RK.model_scores(XR).tolist(), "scores_T": RK.model_scores(XT).tolist(),
                     "scores_N": RK.model_scores(XN).tolist(),
                     "lb": RK.excess_flip(XR, XT, XN, level="leaderboard", b=B, n_perm=NPERM, rng=rng,
                                          alternative=ALT, cov=cov if scope == "swap" else None)}
                if scope == "swap":
                    e["task"] = RK.excess_flip(XR, XT, XN, level="task", b=B, n_perm=NPERM, rng=rng, alternative=ALT, cov=cov)
                    e["tau"] = RK.tau_shift(XR, XT, XN, b=B, rng=rng)
                    e["sd"] = RK.excess_shift_sd(XR, XT, XN, b=B, n_perm=NPERM, rng=rng, alternative=ALT, cov=cov)
                    e["dscore"] = (RK.model_scores(XT) - RK.model_scores(XR)).tolist()
                    e["dscore_N"] = (RK.model_scores(XN) - RK.model_scores(XR)).tolist()
                    pR, pT = RK.pair_margins(RK.model_scores(XR)), RK.pair_margins(RK.model_scores(XT))
                    e["close_pairs_lt1pp"] = int((np.abs(pR) < .01).sum())
                    e["flipped_pairs"] = [[models[a], models[b_], float(pR[k])] for k, (a, b_) in enumerate(RK.pair_index(len(models)))
                                          if np.sign(pT[k]) == -np.sign(pR[k]) != 0]
                else:
                    e["task"] = RK.excess_flip(XR, XT, XN, level="task", b=B, n_perm=NPERM, rng=rng, alternative=ALT)
                out["versions"][key] = e
        print(f"    [{v}] 描述量完成", flush=True)
    # ---- 相对 M0 的增量（主检验）：同一组 task、同一次重抽内 E(Mk) − E(M0)
    jns = ["mean"] + (JUDGES if full else [])
    for v in VERS[1:]:
        for jn in jns:
            if (v, jn) not in MX or ("M0", jn) not in MX:
                continue
            XR, A, Bv, com = align(MX[(v, jn)], MX[("M0", jn)])
            if len(com) < 5:
                continue
            stats = ["flip_task", "sd", "flip_lb"] if jn == "mean" else ["flip_task", "sd"]
            for st in stats:
                out["contrast"][f"{v}|{st}|{jn}"] = RK.version_contrast(XR, A[:2], Bv[:2], stat=st, b=B, n_perm=NPERM,
                                                                        rng=rng, alternative=ALT)
                if jn == "mean" and st != "flip_lb":
                    out["contrast"][f"{v}|{st}_cov|{jn}"] = RK.version_contrast(XR, A, Bv, stat=st, per_cov=True, b=B,
                                                                                n_perm=NPERM, rng=rng, alternative=ALT)
    out["holm"] = RK.holm({f"{v}|{st}": out["contrast"].get(f"{v}|{st}|mean", {}).get("p_perm", float("nan"))
                           for v in VERS[1:] for st, _ in PRIMARY})
    add_holm_cov(out)
    # 集成 judge 之外的"跨 judge 平均效应"（judge 作第二层：各 judge 增量点估计的简单平均，仅描述）
    out["contrast_judge_avg"] = {f"{v}|{st}": float(np.mean([out["contrast"][f"{v}|{st}|{j}"]["delta"]["est"] for j in JUDGES
                                                             if f"{v}|{st}|{j}" in out["contrast"]]))
                                 for v in VERS[1:] for st, _ in PRIMARY if full}
    print("    [相对 M0] 完成", flush=True)
    if not full:
        return out
    # ---- 版本两两差（探索性）：M1–M5 的 10 对，按覆盖率归一的题内 Δflip，Holm 在这 10 个之内
    W = VERS[1:]
    for i in range(len(W)):
        for k in range(i + 1, len(W)):
            a, b_ = W[i], W[k]
            XR, A, Bv, com = align(MX[(a, "mean")], MX[(b_, "mean")])
            if len(com) >= 5:
                out["pairwise"][f"{a}-{b_}"] = RK.version_contrast(XR, A, Bv, stat="flip_task", per_cov=True, b=B,
                                                                   n_perm=NPERM, rng=rng, alternative=ALT)
    out["pairwise_holm"] = RK.holm({k: x["p_perm"] for k, x in out["pairwise"].items()})
    out["_MX"] = MX
    return out


def m5_control(books: dict, models: list, MX: dict, rng) -> dict:
    """M5 同条数对照：每题从 gold 判据族里随机抽 2 条（同题对所有模型相同），用 gold 第 2 遍判定打分，
    与 M5（2 条粗粒化判据、独立一次判定）放在同一组行上比较（`ranking.pick_subsets` / `subset_control`）。

    对照 = "文本不变、只把条数降到 2 且重判一次"——M5 若只是条数少造成的，对照应同样大（评审 I4）。
    集成 judge：各 judge 的对照矩阵在 M5 集成的共同任务上逐元素平均。
    """
    bk0 = next(iter(books.values()))
    fam = defaultdict(set)
    for (m, t), G in bk0.gold.items():
        fam[t] |= set(G)
    draws = RK.pick_subsets({t: sorted(f) for t, f in fam.items()}, K_SUB, N_DRAW, rng)

    def ctrl(bk, order):
        out = []
        for d in draws:
            C = np.full((len(order), len(models)), np.nan)
            for i, t in enumerate(order):
                for k, m in enumerate(models):
                    G = bk.gold.get((m, t))
                    if G:
                        s = bk.score([G[f] for f in d[t] if f in G], bk.v1)
                        C[i, k] = np.nan if s is None else s
            out.append(C)
        return out

    res, per_c = {}, {}
    for j, bk in books.items():
        X = MX.get(("M5", j))
        if X is None or len(X[3]) < 5:
            continue
        per_c[j] = (X[3], ctrl(bk, X[3]))
        res[j] = RK.subset_control(X[0], X[1], per_c[j][1])
    X = MX.get(("M5", "mean"))
    if X is not None and per_c:
        avg = []
        for d in range(N_DRAW):
            ms = []
            for o, cs in per_c.values():
                pos = {t: i for i, t in enumerate(o)}
                ms.append(cs[d][[pos[t] for t in X[3]]])
            avg.append(np.mean(ms, axis=0))
        res["mean"] = RK.subset_control(X[0], X[1], avg)
    o5 = X[3] if X is not None else []
    m5n = Counter()
    for (m, t), V in bk0.var["M5"].items():
        if t in o5:
            m5n[t] = max(m5n[t], sum(len(x) for x in V.values()))
    return {"k": K_SUB, "n_draw": N_DRAW, "by_judge": res,
            "gold_crit_mean": float(np.mean([len(fam[t]) for t in o5])) if len(o5) else float("nan"),
            "m5_crit_mean": float(np.mean(list(m5n.values()))) if m5n else float("nan")}


LEGACY = REPO / "results/analysis/108_ranking_shift.legacy-20261013.json"   # 评审前产出（9 模型、单侧、伪并列未修）


def legacy_summary() -> dict:
    """评审前（2026-10-13 18:31 compute）的集成 judge 关键数字，供报告并排"旧口径 → 新口径"。"""
    if not LEGACY.exists():
        return {}
    L = json.loads(LEGACY.read_text("utf-8"))
    out = {"时间": L["meta"]["时间"], "versions": {}}
    for v in VERS:
        e = L["versions"].get(f"{v}|swap|mean", {})
        if "lb" in e:
            out["versions"][v] = {"n_tasks": e["n_tasks"], "lb_delta": e["lb"]["delta"], "lb_p": e["lb"]["p_perm"],
                                  "task_delta": e["task"]["delta"], "task_p": e["task"]["p_perm"],
                                  "sd_T": float(np.std(e["dscore"]))}
    out["human"] = {v: L["human"]["stats"].get(f"{v}|mean") for v in HV}
    return out


def stage_compute(out_json: Path) -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cfg = load_policy()
    models9 = [m["id"] for m in cfg["models"]]
    models8, excl = split_anchor_models(cfg["models"])
    tasks = sorted({t["task_id"] for t in libio.iter_jsonl(REPO / "data/tasks.jsonl")})
    meta = load_meta()
    comp = completeness(meta)
    print(f"[装载] meta {len(meta):,} 项；完成度 " + "、".join(f"{JSHORT[j]} {c['done_frac']:.1%}" for j, c in comp.items())
          + f"；主口径排除 {excl}", flush=True)
    books = {}
    for j in JUDGES:
        p = JUDGE_D / ids.model_slug(j) / "results.jsonl"
        books[j] = Book(meta, RK.load_verdicts_by_sample(p) if p.exists() else {})
    R: dict = {"meta": {"撰写者": AUTHOR, "时间": time.strftime("%Y-%m-%d %H:%M"), "B": B, "n_perm": NPERM, "seed": SEED,
                        "alternative": ALT, "judges": JUDGES, "models": models9, "sets": {"m8": models8, "m9": models9},
                        "excluded_author": excl, "primary": [f"{v}|{st}" for v in VERS[1:] for st, _ in PRIMARY],
                        "prompt": PROMPT_VER, "arm": ARM},
               "completeness": comp, "gen": gen_summary(cfg), "build": json.loads((ITEMS / "build_report.json").read_text("utf-8")),
               "roles": {m["id"]: {"vendor": m["vendor"], "tier": m["tier"], "role": m.get("role", "")} for m in cfg["models"]},
               "legacy": legacy_summary()}
    R["build"].pop("missing_responses", None)
    if PROBE.exists():
        R["probe"] = json.loads(PROBE.read_text("utf-8"))["results"]
    for tag, models in (("m8", models8), ("m9", models9)):
        print(f"[{tag}] {SETS[tag]}", flush=True)
        g, cj = gold_block(books, models, tasks, rng)
        blk = version_block(books, models, tasks, rng, full=tag == "m8")
        MX = blk.pop("_MX", None)
        R[tag] = {"models": models, "gold": g, "cross_judge": cj, **blk}
        if tag == "m8":
            R[tag]["m5_control"] = m5_control(books, models, MX, rng)
        print(f"  [{tag}] {time.time() - t0:.0f}s", flush=True)
    pairs, hinfo = human_pairs()
    R["human"] = {"info": hinfo, "stats": anchor_stats(pairs, books, rng)}
    libio.atomic_write_json(out_json, R)
    print(f"[产出] {out_json}（{time.time() - t0:.0f}s）")


# ================================================================ report
def short(m: str) -> str:
    return {"claude-opus-5": "opus-5", "qwen3.6-35b-a3b": "qwen3.6-35b", "qwen3.5-35b-a3b": "qwen3.5-35b",
            "gemini-3.1-pro-preview": "gemini-3.1-pro", "doubao-seed-2-0-lite-260428": "doubao-2.0-lite"}.get(m, m)


C_J = {"gpt-6-astra": "#4c78a8", "claude-opus-5": "#e45756", "DeepSeek-V4-Flash": "#54a24b", "GLM-5.2": "#b279a2", "mean": "#222"}


def fmt_p(r: dict) -> str:
    """置换 p：n_ge = 0 时写 "< 1/n_perm"（最小可达 1/(1 + n_perm)，评审 m3）。"""
    if r.get("n_ge") == 0:
        return f"&lt; 1/{r['n_perm']}"
    return f"{r['p_perm']:.3f}"


def fmt_padj(p: float) -> str:
    return "—" if p is None or np.isnan(p) else (f"{p:.3f}" if p >= 0.001 else "&lt; 0.001")


def _vlab(v: str) -> str:
    return m98.VLAB.get(v, v)


def figures(R: dict, tag: str = "m8") -> dict:
    """主口径（tag）图：gold 得分、相对 M0 增量、相对重跑描述量、得分平移、M5 对照、人类锚点、名次。"""
    plt = m98._plt()
    X = R[tag]
    models, sh = X["models"], [short(m) for m in X["models"]]
    out = {}
    # 1 gold 模型得分（逐 judge）
    fig, ax = plt.subplots(figsize=(10, 3.8))
    g = [X["gold"][j] for j in JUDGES if X["gold"].get(j, {}).get("scores")]
    if g:
        order = np.argsort(-np.mean([x["scores"] for x in g], axis=0))
        yy = np.arange(len(models))[::-1]
        for k, j in enumerate(JUDGES):
            x = X["gold"].get(j, {})
            if not x.get("scores"):
                continue
            s, ci = np.array(x["scores"])[order] * 100, np.array(x["ci"])[order] * 100
            ax.errorbar(s, yy + (k - 1.5) * .17, xerr=np.clip([s - ci[:, 0], ci[:, 1] - s], 0, None), fmt="o", ms=4,
                        capsize=2, color=C_J[j], label=JSHORT[j], lw=1)
        ax.set_yticks(yy, [sh[i] for i in order])
        ax.set_xlabel("模型得分（gold 判据，polarity 有向满足率，%；95% 任务簇 CI）")
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    out["gold"] = m98.fig_png(plt, fig)
    # 2 主检验：相对 M0 的增量（集成 judge 方块 + 逐 judge 圆点）
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    W = VERS[1:]
    yy = np.arange(len(W))[::-1]
    PNL, PST = m98.panels()      # 与论文图 6(a)(b) 同一函数（panels.ranking_contrast；本图逐 judge 圆点 + 集成方块，不按 Holm 区分空实心）
    ps = PST.report_ps(jc=C_J, jl=JSHORT, ms=6, lab=_vlab)
    for a, (st, lab) in zip(ax, PRIMARY):
        PNL.ranking_contrast(a, X, st, W, ps, judges=JUDGES + ["mean"], holm_fill=False)
        a.set_xlabel(f"{lab}：E(Mk) − E(M0)（pp，95% 任务簇 CI，共同任务）")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["contrast"] = m98.fig_png(plt, fig)
    # 3 描述量：相对重跑（任务级 Δflip、SD 平移）
    fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
    yy = np.arange(len(VERS))[::-1]
    for a, (lev, fld, lab) in zip(ax, (("task", "delta", "题内 Δflip = flip(R,T) − flip(R,N)"),
                                       ("sd", "delta", "ΔSD = SD 平移(改写) − SD 平移(重跑)"))):
        for k, j in enumerate(JUDGES + ["mean"]):
            rs = [X["versions"].get(f"{v}|swap|{j}", {}).get(lev) for v in VERS]
            ok = [i for i, r in enumerate(rs) if r]
            if ok:
                m98.errbar(a, yy[ok] + (k - 2) * .14, [rs[i][fld] for i in ok], 100, C_J[j],
                           "s" if j == "mean" else "o", JSHORT[j], 6 if j == "mean" else 3.5)
        a.axvline(0, color="#9d9d9d", lw=.8)
        a.set_yticks(yy, [_vlab(v) for v in VERS])
        a.set_xlabel(f"{lab}（pp，95% 任务簇 CI）")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["vs_rerun"] = m98.fig_png(plt, fig)
    # 4 得分平移：每个模型一个点（改写 实心 / 重跑 空心）
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for k, v in enumerate(VERS):
        e = X["versions"].get(f"{v}|swap|mean", {})
        if "dscore" not in e:
            continue
        y0 = len(VERS) - 1 - k
        ax.scatter(np.array(e["dscore"]) * 100, np.full(len(models), y0 + .12), s=28, color="#e45756", label="改写 − gold" if k == 0 else None)
        ax.scatter(np.array(e["dscore_N"]) * 100, np.full(len(models), y0 - .12), s=28, facecolors="none",
                   edgecolors="#555", label="重跑 − gold" if k == 0 else None)
    ax.axvline(0, color="#9d9d9d", lw=.8)
    ax.set_yticks(range(len(VERS))[::-1], [_vlab(v) for v in VERS])
    ax.set_xlabel("各模型得分平移（pp，集成 judge；点越散 → 越可能改排名）")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["shift"] = m98.fig_png(plt, fig)
    # 5 M5 同条数对照：抽取分布（箱）vs M5（红点）
    mc = X.get("m5_control", {}).get("by_judge", {})
    if mc:
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
        cols = [j for j in JUDGES + ["mean"] if j in mc]
        for a, (k, lab) in zip(ax, (("flip_task", "题内翻转率"), ("tie_task", "题内 tie 率"), ("sd", "得分平移 SD"))):
            for i, j in enumerate(cols):
                r = mc[j][k]
                a.plot([r["ctrl_q"][0] * 100, r["ctrl_q"][1] * 100], [i, i], color="#9d9d9d", lw=6, solid_capstyle="butt")
                a.plot(r["ctrl_mean"] * 100, i, "|", color="#333", ms=12)
                a.plot(r["test"] * 100, i, "o", color="#e45756", ms=6)
            a.set_yticks(range(len(cols)), [JSHORT[j] for j in cols])
            a.set_xlabel(f"{lab}（%）")
        ax[0].plot([], [], color="#9d9d9d", lw=6, label="对照：每题随机 2 条 gold（第 2 遍）95% 抽取区间")
        ax[0].plot([], [], "o", color="#e45756", label="M5 粗粒化（2 条）")
        ax[0].legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        out["m5ctrl"] = m98.fig_png(plt, fig)
    # 6 人类锚点：d_j − d_h（各版本各自一批判据，不跨版本比较）
    H = R["human"]["stats"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    yy = np.arange(len(HV))[::-1]
    for k, j in enumerate(JUDGES + ["mean"]):
        rs = [H.get(f"{v}|{j}", {}).get("gap") for v in HV]
        ok = [i for i, r in enumerate(rs) if r and r.get("n")]
        if ok:
            m98.errbar(ax, yy[ok] + (k - 2) * .14, [rs[i]["gap"] for i in ok], 100, C_J[j],
                       "s" if j == "mean" else "o", JSHORT[j], 6 if j == "mean" else 3.5)
    ax.axvline(0, color="#9d9d9d", lw=.8)
    ax.set_yticks(yy, [f"{_vlab(v)}（{H.get(f'{v}|mean', {}).get('n', 0)} 对）" for v in HV])
    ax.set_xlabel("d_j − d_h：judge 与人对 opus-5 − qwen3.6 强弱差之差（pp；95% 任务簇 CI；各行判据集不同，勿跨行比较）")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out["human"] = m98.fig_png(plt, fig)
    # 7 名次变化（集成 judge；各版本任务集不同，仅示意）
    fig, ax = plt.subplots(figsize=(10, 4))
    cols = ["gold"] + VERS
    rk = []
    for v in cols:
        e = X["versions"].get(f"{'M1' if v == 'gold' else v}|swap|mean", {})
        s = e.get("scores_R" if v == "gold" else "scores_T")
        rk.append(RK.ranks(s) if s else [np.nan] * len(models))
    rk = np.array(rk)
    for i in range(len(models)):
        ax.plot(range(len(cols)), rk[:, i], "-o", ms=4, lw=1.2)
        ax.text(-.15, rk[0, i], sh[i], ha="right", va="center", fontsize=8)
    ax.set_xticks(range(len(cols)), [_vlab(v) for v in cols])
    ax.invert_yaxis()
    ax.set_ylabel("名次（1 = 最好）")
    ax.set_xlim(-1.6, len(cols) - .5)
    fig.tight_layout()
    out["bump"] = m98.fig_png(plt, fig)
    return out


REASON = ("F3.2 评审修正（Project/review_reports/2026-10-13_F3.2-评审_v1.html）：主口径改 8 个被评模型（排除改写作者 gpt-5.2）、"
          "9 模型作敏感性；主检验改为相对同义改写 M0 的增量（题内 Δflip、得分平移 SD），Holm 校正；p 改双侧；"
          "新增覆盖率归一、M5 同条数对照、人类锚点 d_j − d_h；4 judge 平均更名为集成 judge")


def contrast_rows(X: dict, jn: str, sts=PRIMARY, holm: Optional[dict] = None) -> list:
    rows = []
    hc = X.get("holm_cov", {})
    for v in VERS[1:]:
        for st, lab in sts:
            c = X["contrast"].get(f"{v}|{st}|{jn}")
            if not c:
                continue
            cc = X["contrast"].get(f"{v}|{st}_cov|{jn}")
            rows.append([_vlab(v), lab, c["n_tasks"], m98.ct(c["a"], d=2), m98.ct(c["b"], d=2), f"<b>{m98.ct(c['delta'], d=2)}</b>",
                         fmt_p(c), fmt_padj((holm or {}).get(f"{v}|{st}", float("nan"))) if holm is not None else "—",
                         m98.ct(cc["delta"], d=2) if cc else "—",
                         (f"{fmt_p(cc)} / {fmt_padj(hc.get(f'{v}|{st}', float('nan')))}" if cc and holm is not None and hc else "—")])
    return rows


def _sig_word(pa: float, est: float) -> str:
    return "显著大于 M0" if pa < .05 and est > 0 else ("显著小于 M0" if pa < .05 else "未检出差异")


def cov_rows(X: dict) -> list:
    """R4：两种口径的主检验并排（集成 judge）+ 结论层变化（Holm 后显著与否是否改变）。"""
    rows = []
    for v in VERS[1:]:
        for st, lab in PRIMARY:
            c, cc = X["contrast"].get(f"{v}|{st}|mean"), X["contrast"].get(f"{v}|{st}_cov|mean")
            k = f"{v}|{st}"
            if not (c and cc and k in X.get("holm_cov", {})):
                continue
            cv = X["cov_common"][k]
            w0, w1 = _sig_word(X["holm"][k], c["delta"]["est"]), _sig_word(X["holm_cov"][k], cc["delta"]["est"])
            rows.append([_vlab(v), lab, c["n_tasks"], f"{cv['cov_A']:.0%} / {cv['cov_M0']:.0%}",
                         m98.ct(c["delta"], d=2), f"{fmt_p(c)} / {fmt_padj(X['holm'][k])}",
                         m98.ct(cc["delta"], d=2), f"{fmt_p(cc)} / {fmt_padj(X['holm_cov'][k])}",
                         w0 if w0 == w1 else f"<b>{w0} → {w1}</b>"])
    return rows


def desc_rows(X: dict, judges: list) -> list:
    rows = []
    for v in VERS:
        for j in judges:
            e = X["versions"].get(f"{v}|swap|{j}", {})
            if "lb" not in e:
                continue
            t, s = e["task"], e["sd"]
            rows.append([_vlab(v), JSHORT[j], f"{e['n_tasks']}/{e['n_avail']}", f"{e['cov_mean']:.0%}",
                         m98.ct(t["flip_test"], d=2, sign=False), m98.ct(t["flip_noise"], d=2, sign=False),
                         m98.ct(t["delta"], d=2), fmt_p(t), f"{t['tie_test']:.0%} / {t['tie_noise']:.0%}",
                         m98.ct(s["sd_test"], d=2, sign=False), m98.ct(s["sd_noise"], d=2, sign=False), m98.ct(s["delta"], d=2), fmt_p(s)])
    return rows


def lb_rows(X: dict, judges: list) -> list:
    rows = []
    n_pairs = len(RK.pair_index(len(X["models"])))
    for v in VERS:
        for j in judges:
            e = X["versions"].get(f"{v}|swap|{j}", {})
            if "lb" not in e:
                continue
            fl = e["lb"]
            rows.append([_vlab(v), JSHORT[j], e["n_tasks"], f"{fl['flip_test']['est'] * n_pairs:.0f}/{n_pairs}",
                         f"{fl['flip_noise']['est'] * n_pairs:.0f}/{n_pairs}", m98.ct(fl["delta"], d=1), fmt_p(fl),
                         e.get("close_pairs_lt1pp", "—"), f"{e['tau']['tau_test']['est']:.2f} / {e['tau']['tau_noise']['est']:.2f}"])
    return rows


def verdict_primary(X: dict) -> list:
    """主检验（集成 judge、Holm 后）→ 每个 Mk 一句话；只按 p_adj < .05 与 CI 方向措辞，不排序。"""
    out = []
    for v in VERS[1:]:
        parts = []
        for st, lab in PRIMARY:
            c = X["contrast"].get(f"{v}|{st}|mean")
            if not c:
                continue
            pa = X["holm"].get(f"{v}|{st}", float("nan"))
            tag = "<b>显著大于 M0</b>" if pa < .05 and c["delta"]["est"] > 0 else (
                "显著小于 M0" if pa < .05 else "未检出与 M0 的差异")
            parts.append(f"{lab} {m98.ct(c['delta'], d=2)} pp（p {fmt_p(c)}，Holm {fmt_padj(pa)}）→ {tag}")
        out.append(f"{_vlab(v)}：" + "；".join(parts))
    return out


def stage_report(in_json: Path, out_html: Path) -> None:
    import html as _h
    R = json.loads(in_json.read_text("utf-8"))
    X8, X9 = R["m8"], R["m9"]
    Fg = figures(R, "m8")
    table, figure, ul, ct = m98.table, m98.figure, m98.ul, m98.ct
    now = time.strftime("%Y-%m-%d %H:%M")
    comp = R["completeness"]
    done = min(c["done_frac"] for c in comp.values())
    n_err = sum(c["expected"] - c["ok"] for c in comp.values())
    gen_short = [m for m, v in R["gen"].items() if v["n_ok"] < 240]
    V8 = X8["versions"]
    rng_s = (f"被评模型 主口径 {len(X8['models'])} 个（排除改写作者 {'、'.join(R['meta']['excluded_author'])}）/ 敏感性 {len(X9['models'])} 个；"
             f"回答 {sum(v['n_ok'] for v in R['gen'].values()):,} 条；判定项 {R['build']['n_items_unique']:,}；"
             f"judge 完成度 " + "、".join(f"{JSHORT[j]} {c['done_frac']:.1%}" for j, c in comp.items()))
    key = {f"题内增量 {v}": round(X8["contrast"].get(f"{v}|flip_task|mean", {}).get("delta", {}).get("est", float("nan")), 4) for v in VERS[1:]}
    key |= {f"SD增量 {v}": round(X8["contrast"].get(f"{v}|sd|mean", {}).get("delta", {}).get("est", float("nan")), 4) for v in VERS[1:]}
    prev_vlog = m98.read_version_log(out_html)
    vlog = m98.version_log(out_html, {"更新时间": now, "数据范围": rng_s, "key": key})
    if len(vlog) >= 2 and "主口径" in vlog[-1]["数据范围"] and "主口径" not in vlog[-2]["数据范围"] \
            and not vlog[-1]["变化"].startswith("F3.2 评审修正"):
        vlog[-1]["变化"] = REASON + "。旧 → 新关键数字见第 0 节\"旧口径 → 新口径\"表。"
    vlog = m98.gapfill_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_s, "key": key}, arms=("policy",))
    if "holm_cov" in X8:
        chg = [f"{r[0]} {r[1]}：{r[-1].replace('<b>', '').replace('</b>', '')}" for r in cov_rows(X8) if "→" in r[-1]]
        r4 = (f"{R4_TAG}（{R4_AUTHOR}，工单 openspec/changes/paper-rewrite/review-r1-recompute.md R4，依据 v0.4 第 1 轮红队·数学 RM-05）："
              "第 3 节新增“按覆盖率归一的主检验”并排（同族 10 个、Holm 同做法；置换 p 为 compute 时已算好的 *_cov 键，未重抽），"
              "说明线性放大假设；SD 区间只作描述、以置换 p 为准。未归一口径的数字逐位不变。结论层变化："
              + ("；".join(chg) if chg else "无") + "（Holm 后显著性）")
        vlog = m98.once_note(vlog, prev_vlog, {"更新时间": now, "数据范围": rng_s, "key": key}, R4_TAG, r4)
    vrows = [[v["版本"], v["更新时间"], _h.escape(v["数据范围"]), _h.escape(v["变化"])] for v in vlog]
    S_ = [f"""<h1>F3.2 判据写法会不会改变被评模型的排名</h1>
<p class="meta">撰写者：{AUTHOR}　生成时间：{now}　<a href="{PLAIN}">人话版</a>
生成脚本 <code>experiments/analysis/108_ranking_shift.py</code>（数字全部从 <code>{in_json.relative_to(ROOT)}</code> 现读，compute 时间 {R['meta']['时间']}）　活文档。</p>"""]
    S_.append(f'<div class="pending"><b>数据状态</b>：判定已全部跑完，完成度最低 {done:.1%}（2026-10-15 已补跑可重试缺口，剩 {n_err:,} 条非 ok 判定，其中 DS-V4-Flash 的 parse_failed 为服务方固定拒答、永久缺失；'
              f"按\"缺一条即整行剔除\"处理，波及 task 数见第 1 节）；"
              + (f"回答未满 240 的被评模型：{'、'.join(short(m) for m in gen_short)}。" if gen_short else "被评回答齐全。")
              + "人类锚点只覆盖 opus-5 / qwen3.6 两个模型（第 8 节）；G11–G16（8 模型配对设计）已派发，回收后替代第 8 节。</div>")
    S_.append(f"<h3>版本记录</h3>{table(['版本', '更新时间', '数据范围', '变化'], vrows)}"
              f'<script type="application/json" id="version-log">{json.dumps(vlog, ensure_ascii=False)}</script>')
    # ---- 结论摘要
    m0d = V8.get("M0|swap|mean", {}).get("task", {})
    S_.append('<div class="summary"><b>结论摘要（主口径：8 个被评模型、4 judge 集成；主检验 = 相对同义改写 M0 的增量，10 个检验 Holm 校正）</b><ol>'
              + "".join(f"<li>{x}</li>" for x in verdict_primary(X8))
              + f"<li>描述量：同义改写 M0 自身的题内 Δflip（相对\"只重跑\"）= {ct(m0d['delta'], d=2)} pp（双侧 p {fmt_p(m0d)}）。"
              + ("M0 显著 → <b>只要改了字（意思不变）就比原样重判翻得多</b>；\"相对重跑显著\"不能说明是哪种写法造成的，所以主检验以 M0 为零点。"
                 if m0d["p_perm"] < .05 else "M0 未显著超出重跑。")
              + "</li>"
              + ("<li><b>按覆盖率归一的并排口径</b>（第 3.1 节，" + R4_TAG + "）：结论层变化 — "
                 + ("；".join(f"{r[0]} {r[1]}：{r[-1]}" for r in cov_rows(X8) if "→" in r[-1]) or "无")
                 + "；其余 9 个检验两种口径下显著性相同。</li>" if "holm_cov" in X8 else "")
              + "<li>榜单级翻转率（28 对）降为辅助：只看符号、被近并列对主导，百分位 bootstrap 在边界 0 附近不可靠（第 6 节）。</li>"
              + "<li>不再报版本排序；版本两两差（覆盖率归一）见第 5 节，属探索性。</li></ol></div>")
    # ---- 0 旧口径 → 新口径
    L = R.get("legacy", {}).get("versions", {})
    if L:
        rows = []
        for v in VERS:
            o, n9, n8 = L.get(v), X9["versions"].get(f"{v}|swap|mean", {}), V8.get(f"{v}|swap|mean", {})
            if not o or "lb" not in n8:
                continue
            rows.append([_vlab(v), f"{o['n_tasks']} → {n9['n_tasks']} → {n8['n_tasks']}",
                         f"{ct(o['lb_delta'], d=1)}（单侧 p {o['lb_p']:.3f}）", f"{ct(n9['lb']['delta'], d=1)}（{fmt_p(n9['lb'])}）",
                         f"{ct(n8['lb']['delta'], d=1)}（{fmt_p(n8['lb'])}）",
                         f"{ct(o['task_delta'], d=2)}", f"{ct(n9['task']['delta'], d=2)}", f"{ct(n8['task']['delta'], d=2)}",
                         f"{o['sd_T'] * 100:.2f} → {n8['sd']['sd_test']['est'] * 100:.2f}"])
        S_.append("<h2>0 旧口径 → 新口径</h2>"
                  f"<p class=\"meta\">旧 = 评审前产出（compute {R['legacy']['时间']}，9 模型、单侧 p；其任务级数字已是伪并列修正后的，"
                  "修正前后对照见评审 B2）；新 9 = 本次 9 模型敏感性；新 8 = 本次主口径。新口径 p 全部双侧。Δflip 均为\"相对只重跑\"的描述量，"
                  "不是新口径的主检验（主检验见第 3 节）。旧 json 存档：<code>results/analysis/108_ranking_shift.legacy-20261013.json</code>。</p>"
                  + table(["版本", "任务数 旧 → 新9 → 新8", "榜单 Δflip 旧（pp）", "新 9（双侧 p）", "新 8（双侧 p）",
                           "题内 Δflip 旧（pp）", "新 9", "新 8", "SD 平移（改写，pp）旧9 → 新8"], rows))
    # ---- 1 被评模型与数据
    excl = set(R["meta"]["excluded_author"])
    S_.append("<h2>1 被评模型与数据</h2>" + table(
        ["被评模型", "厂商", "档位", "与 judge / 判据生产的关系", "主口径", "可用回答", "截断(length)", "回答中位字数"],
        [[short(m), R["roles"][m]["vendor"], R["roles"][m]["tier"], _h.escape(R["roles"][m]["role"]),
          "<b>排除（改写作者）</b>" if m in excl else "✓", f"{R['gen'][m]['n_ok']}/240", R["gen"][m]["finish_length"],
          f"{R['gen'][m]['median_chars']:.0f}" if R["gen"][m]["median_chars"] else "—"] for m in R["meta"]["models"]]))
    S_.append(ul([
        "<b>改写作者</b>：gpt-5.2 生成了全部判据改写 M0–M5（22_mutate / 44_gen_m0 的默认生成模型），同时又是被评模型——给自己写的判据下的"
        "自己的回答打分。评审 B1 发现旧结论\"榜单级只有 M5 显著\"主要靠它撑着（M5 下名次 7 → 2）。主口径按 <code>policy_models.yaml</code> 的 "
        "<code>exclude_from_anchor</code> 排除它（<code>lib.package.split_anchor_models</code>，不硬编码），9 模型结果整节放第 9 节作敏感性。",
        "其余关系：claude-opus-5 既是被评模型又是代表 judge（自评）；gpt-4.1-mini 与 judge gpt-6-astra 同属 OpenAI；"
        "gold 判据由 Fable 5 与 gpt-5.6-sol 起草（二者均不在被评名单）。",
        f"判定项：{R['build']['n_items_unique']:,} 个唯一 item（gold {R['build']['n_gold']:,} × k=2，变体 {R['build']['n_var']:,} × k=1）。M0 剔除认证失败的 2 条。",
        "推断以这几个被评模型为条件（模型是固定效应），不外推到\"一般的模型排名\"。"]))
    S_.append(table(["judge", "期望唯一键", "已完成 ok", "完成度", "状态分布", "非 ok 波及 task 数", "非 ok 按被评模型"],
                    [[JSHORT[j], f"{c['expected']:,}", f"{c['ok']:,}", f"{c['done_frac']:.1%}", _h.escape(json.dumps(c["status"], ensure_ascii=False)),
                      _h.escape(json.dumps(c.get("n_tasks_hit", {}), ensure_ascii=False)),
                      _h.escape("、".join(f"{short(m)} {n}" for m, n in sorted(c.get("bad_by_model", {}).items(), key=lambda x: -x[1])) or "—")]
                     for j, c in comp.items()]))
    S_.append(ul(["2026-10-15 判定缺口补齐后重算：gpt-6-astra 原 245 个非 ok 判定（上游可重试错误 overloaded / stream failed）、"
                  "GLM-5.2 原 10 个已用 <code>run_redo_gaps.sh</code> 补跑（只重试 error/invalid 键），现状态见上表；"
                  "\"缺一条即整行剔除\"使集成 judge 的任务集是 4 个 judge 的交集，各版本\"实际 / 可用\"task 数见第 4 节表的\"任务\"列。"
                  "DS-V4-Flash 的 240 个 invalid 均为 parse_failed：原始输出全是服务方固定拒答\"抱歉，没有找到相关的结果。\"，"
                  "温度 0 重试不可恢复，<b>按永久缺失处理</b>，集中在少数 task。剔除与被评模型的关系见上表最后一列。"]))
    # ---- 2 gold
    g8 = X8["gold"]
    S_.append(f"<h2>2 gold 判据下的模型得分（主口径 8 模型，逐 judge）</h2>{figure(Fg['gold'], '每个被评模型在全部 gold 判据上的得分（任务等权）；按 4 judge 均值排序。')}")
    gr = []
    for j in JUDGES:
        g = g8.get(j, {})
        if g.get("scores"):
            rr = g.get("rerun", {})
            gr.append([JSHORT[j], g["n_tasks"]] + [f"{s:.1%}（{int(r) if r == int(r) else r}）" for s, r in zip(g["scores"], g["ranks"])]
                      + [f"{rr.get('flip', float('nan')):.1%} / τ {rr.get('tau', float('nan')):.2f}" if rr else "—"])
    S_.append(table(["judge", "任务"] + [short(m) for m in X8["models"]] + ["只重跑：榜单翻转 / τ"], gr))
    if X8["cross_judge"]:
        S_.append(ul(["换 judge（gold 判据、共同任务）的榜单翻转：" + "；".join(
            f"{JSHORT[k.split('|')[0]]} vs {JSHORT[k.split('|')[1]]} {x['flip']:.1%}（τ {x['tau']:.2f}）" for k, x in X8["cross_judge"].items())
            + "。写法造成的变化要和\"换一个 judge\"比大小。"]))
    # ---- 3 主检验
    hd = ["版本", "统计量", "共同任务", "E(Mk)（pp）", "E(M0)（pp）", "增量 E(Mk) − E(M0)（pp）", "双侧 p", "Holm p", "按覆盖率归一的增量",
          "归一：双侧 p / Holm p"]
    S_.append(f"""<h2>3 主检验：相对同义改写 M0 的增量</h2>
<p class="meta">为什么不以"只重跑"为零点：N 与 R 用完全相同的提示词，在 t = 0 下只剩解码非确定性；T 换了一段文字。只要改了字（哪怕意思不变），
T 天然就比 N 离 R 远，所以"T 超出 N"只说明"改写 ≠ 原样重判"（评审 B3）。写法类效应的零点应是同义改写 M0：
E(V) = g(R, T_V) − g(R, N_V)，增量 = E(Mk) − E(M0)，g = 题内翻转率（任务 × 28 对单元）或得分平移的跨模型 SD（<code>ranking.shift_sd</code>）。
两个版本取<b>共同任务</b>（swap 口径下两版本的 R 同为全部 gold 第 1 遍，脚本断言逐元素相同），同一组任务簇重抽内相减（B = {R['meta']['B']}）；
p 为任务内交换版本标签的置换检验（{R['meta']['n_perm']} 次，双侧）。<b>主检验事先声明为这 10 个</b>（M1–M5 × {{题内 Δflip、SD}}，集成 judge），
Holm 校正在这 10 个之内；其余全部为描述 / 探索性。按覆盖率归一 = E(V) / mean(cov_V)，cov = 该题被替换判据族占比（第 5 节）。
"4 judge 集成"= 4 个 judge 的任务得分逐元素平均而成的<b>新 judge</b>（分数粒度更细，单 judge 下被并列吸收的改判在这里会变成胜负），
不是"4 个 judge 各自效应的平均"；后者见下方逐 judge 表与"跨 judge 平均"列。
SD 是非负统计量，任务重抽会把抽样噪声加进去，其百分位 CI 系统性偏上（单个 SD 的点估计可能落在自身 CI 之外，见第 4 节）；
两个 SD 之差的偏差大部分相互抵消，但<b>SD 类结论以置换 p 为准</b>，CI 只作描述。</p>""")
    S_.append(figure(Fg["contrast"], "主检验：方块 = 4 judge 集成，圆点 = 单个 judge。0 = 与同义改写 M0 一样。")
              + table(hd, contrast_rows(X8, "mean", holm=X8["holm"])))
    if "holm_cov" in X8:
        cr = cov_rows(X8)
        m3c, m5r, m5c = (X8["contrast"].get(k, {}) for k in ("M3|flip_task_cov|mean", "M5|flip_task|mean", "M5|flip_task_cov|mean"))
        cvm3 = X8["cov_common"].get("M3|flip_task", {})
        S_.append(f"""<h3>3.1 按被替换判据覆盖率归一的主检验（并排；{R4_TAG}）</h3>
<p class="meta">问题（v0.4 第 1 轮红队·数学 RM-05）：swap 口径下 T 与 R 只在被替换的判据族上不同，各版本被替换的比例相差很大
（第 5 节：M0 ≈ {V8['M0|swap|mean']['cov_mean']:.0%}、M1 ≈ {V8['M1|swap|mean']['cov_mean']:.0%}、M2 ≈ {V8['M2|swap|mean']['cov_mean']:.0%}、
M3 ≈ {V8['M3|swap|mean']['cov_mean']:.0%}、M4 ≈ {V8['M4|swap|mean']['cov_mean']:.0%}、M5 = 100%），未归一的增量 E(Mk) − E(M0) 混有“替换了多少判据”；
覆盖率不同时，任务内交换版本标签的置换零假设检验的是“写法 + 覆盖率”合在一起的差别。
归一口径：C = E(Mk)/cov̄(Mk) − E(M0)/cov̄(M0)（<code>ranking.version_contrast(per_cov=True)</code>；cov̄ 为两版本<b>共同任务</b>上的平均覆盖率，
表中第 4 列），读作“每替换 100% 判据”的超额量。<b>线性放大假设</b>：超额量与被替换判据占比成正比（被替换族对题内胜负的影响可加、
未替换族不贡献超额）；M5 整张替换（cov = 1）本身不缩放，只缩放 M0 一侧。置换时 (T, N, cov) 一起交换，覆盖率差异进入零分布。
同族 10 个检验、Holm 同做法（<code>ranking.holm</code>），双侧，{R['meta']['n_perm']} 次置换。
<b>两种口径并排报告，现主口径（未归一）不改</b>；SD 类的百分位 CI 系统性偏上，只作描述，SD 结论以置换 p 为准。</p>"""
                  + table(["版本", "统计量", "共同任务", "共同任务覆盖率 Mk / M0", "未归一增量（pp）", "双侧 p / Holm p",
                           "归一增量（pp / 100% 替换）", "双侧 p / Holm p", "结论层（Holm &lt; .05）"], cr)
                  + ul([f"去自包含 M3 的题内翻转：未归一 {ct(X8['contrast']['M3|flip_task|mean']['delta'], d=2)} pp（Holm {fmt_padj(X8['holm']['M3|flip_task'])}，不显著）"
                        f" → 归一 {ct(m3c['delta'], d=2)} pp（Holm {fmt_padj(X8['holm_cov']['M3|flip_task'])}）。"
                        f"原因不是 M3 的超额变大，而是在 M3 的 {cvm3.get('n_tasks', '—')} 个共同任务上，M0 被替换的比例（{cvm3.get('cov_M0', float('nan')):.0%}）"
                        f"反而高于 M3（{cvm3.get('cov_A', float('nan')):.0%}）：未归一口径让 M3 在“替换得更少”的条件下与 M0 比。"
                        "“去自包含只在得分平移上显著”只在未归一口径下成立；归一口径下两个统计量都显著。",
                        f"粗粒化 M5：未归一 {ct(m5r['delta'], d=1)} pp → 归一 {ct(m5c['delta'], d=1)} pp；“约 20 pp”应写作“未归一约 20 pp（M5 整张替换）；"
                        "按覆盖率归一约 18 pp”。",
                        "负向化 M4 两种口径下都不显著；M1、M2 两种口径下都显著。9 模型敏感性的同一张表见第 9 节。",
                        "两种口径都依赖假设：未归一口径把覆盖率差异算进写法效应，归一口径依赖线性放大；结论层只在 M3 题内翻转上不同，论文应分别写出。"]))
    ja = X8.get("contrast_judge_avg", {})
    jr = []
    for v in VERS[1:]:
        for st, lab in PRIMARY:
            cells = []
            for j in JUDGES:
                c = X8["contrast"].get(f"{v}|{st}|{j}")
                cells.append(f"{ct(c['delta'], d=2)}（p {fmt_p(c)}）" if c else "—")
            jr.append([_vlab(v), lab] + cells + [f"{ja.get(f'{v}|{st}', float('nan')) * 100:+.2f}"])
    S_.append("<h3>逐 judge 的相对 M0 增量（描述，不校正）</h3>"
              + table(["版本", "统计量"] + [JSHORT[j] for j in JUDGES] + ["跨 judge 平均（点估计）"], jr))
    # ---- 4 描述量：相对重跑
    S_.append(f"<h2>4 描述量：相对\"只重跑\"的超额量（不是主检验）</h2>{figure(Fg['vs_rerun'], '相对只重跑：同义改写 M0 自身也在这里，用作读数基准。')}")
    S_.append("<p class=\"meta\">任务 = 实际进入分析的 task / 有该版本且 8 个模型都有判定项的 task（差额 = 缺失判定整行剔除）。"
              "tie = 参照有胜负、检验里打平的单元占比（flip 不计 tie）。p 双侧。</p>"
              + table(["版本", "judge", "任务", "覆盖率", "题内翻转（改写，%）", "题内翻转（重跑，%）", "题内 Δflip（pp）", "p",
                       "tie 改写 / 重跑", "SD 平移 改写（pp）", "SD 平移 重跑（pp）", "ΔSD（pp）", "p"], desc_rows(X8, JUDGES + ["mean"])))
    # ---- 5 覆盖率与版本两两差
    cov = [[_vlab(v), f"{V8.get(f'{v}|swap|mean', {}).get('cov_mean', float('nan')):.0%}",
            ct(V8[f"{v}|swap|mean"]["task"]["delta"], d=2) if "task" in V8.get(f"{v}|swap|mean", {}) else "—",
            ct(V8[f"{v}|swap|mean"]["task"]["delta_per_cov"], d=1) if "task" in V8.get(f"{v}|swap|mean", {}) else "—",
            ct(V8[f"{v}|swap|mean"]["sd"]["delta_per_cov"], d=2) if "sd" in V8.get(f"{v}|swap|mean", {}) else "—"] for v in VERS]
    pw = [[k.replace("-", " − "), x["n_tasks"], ct(x["a"], d=1), ct(x["b"], d=1), ct(x["delta"], d=1), fmt_p(x),
           fmt_padj(X8["pairwise_holm"].get(k, float("nan")))] for k, x in X8.get("pairwise", {}).items()]
    S_.append("<h2>5 替换覆盖率与版本间比较（探索性）</h2><p class=\"meta\">swap 口径下 T 与 R 只在被替换的判据族上不同，"
              "超额量随覆盖率近似线性放大；各版本覆盖率差别很大，未归一的点估计不能直接排序（评审 I1）。下表覆盖率 = 进入分析的 task 上被替换族占比的均值"
              "（M5 整张替换 = 100%）。版本两两差：M1–M5 共 10 对，覆盖率归一的题内 Δflip，在两版本共同任务上配对重抽相减，Holm 在这 10 对之内；"
              "均为探索性，不改变第 3 节的主结论。<b>本报告不给版本排序。</b></p>"
              + table(["版本", "覆盖率", "题内 Δflip（pp，相对重跑）", "÷ 覆盖率（pp / 100% 替换）", "ΔSD ÷ 覆盖率（pp）"], cov)
              + table(["版本对", "共同任务", "A 归一超额（pp）", "B 归一超额（pp）", "差（pp）", "双侧 p", "Holm p"], pw))
    # ---- 6 榜单级（辅助）
    n_pairs = len(RK.pair_index(len(X8["models"])))
    rr = []
    for v in VERS[:-1]:
        e = V8.get(f"{v}|restricted|mean", {})
        if "lb" in e:
            rr.append([_vlab(v), e["n_tasks"], ct(e["lb"]["delta"], d=1), fmt_p(e["lb"]), ct(e["task"]["delta"], d=2), fmt_p(e["task"])])
    S_.append(f"""<h2>6 辅助：榜单级翻转与名次</h2>
<p class="meta">榜单翻转只看 {n_pairs} 对模型平均分差的符号，刻度 {100 / n_pairs:.1f} pp，结果基本取决于近并列对（gold 分差 &lt; 1 pp）里有几对恰好换了位置；
对这种不光滑的计数统计量，百分位 bootstrap 在边界 0 附近不可靠（重跑翻转点估计常为 0 而 CI 偏上，甚至出现 CI 不夹住点估计），
<b>CI 只作描述，p 以任务内交换置换为准</b>。主指标已换成光滑的得分平移 SD（第 3、4 节）。</p>"""
              + table(["版本", "judge", "任务", "翻转对数（改写）", "翻转对数（重跑）", "榜单 Δflip（pp）", "双侧 p", "近并列对（&lt;1pp）", "τ 改写 / 重跑"],
                      lb_rows(X8, ["mean"]))
              + f"<h3>消融：scope = restricted（rubric 只含被改写的判据族，无稀释；集成 judge）</h3>"
              + table(["版本", "任务", "榜单 Δflip（pp）", "p", "题内 Δflip（pp）", "p"], rr)
              + figure(Fg["shift"], "得分平移：实心 = 改写 − gold，空心 = 重跑 − gold；同一行点越散越可能改排名。")
              + figure(Fg["bump"], "名次（集成 judge）：gold 列 = M1 任务集上的 gold 名次；各版本任务集不同，名次只作示意。"))
    # ---- 7 M5 同条数对照
    mc = X8.get("m5_control", {})
    if mc.get("by_judge"):
        mr = []
        for j in JUDGES + ["mean"]:
            r = mc["by_judge"].get(j)
            if not r:
                continue
            cell = lambda k, d=1: (f"{r[k]['test'] * 100:.{d}f} vs {r[k]['ctrl_mean'] * 100:.{d}f} "
                                   f"[{r[k]['ctrl_q'][0] * 100:.{d}f}, {r[k]['ctrl_q'][1] * 100:.{d}f}]（≥ {r[k]['frac_ge']:.0%}）")
            mr.append([JSHORT[j], f"{r['n_tasks_median']:.0f}", cell("flip_task"), cell("tie_task"), cell("sd", 2), cell("flip_lb")])
        S_.append(f"""<h2>7 M5 的混杂：写法 + 判据条数（{mc['gold_crit_mean']:.1f} → {mc['m5_crit_mean']:.0f}）</h2>
<p class="meta">M5 把整张 rubric（平均 {mc['gold_crit_mean']:.1f} 条）换成 {mc['m5_crit_mean']:.0f} 条，任务分只能取 {{0, .5, 1}}，同时改变了写法和测量粒度（评审 I4）。
对照（不新调 API）：每题从 gold 判据族里随机抽 {mc['k']} 条（同题对所有模型相同），用 gold <b>第 2 遍</b>判定打分——与 M5 一样"条数 = 2、与 R 独立判一次"，
只是文字不变；抽 {mc['n_draw']} 次。单元格 = M5 vs 对照均值 [对照 2.5%, 97.5% 抽取分位]（≥ x% = 对照不小于 M5 的抽取占比）。
对照是抽取分布，不是 CI；它扣掉的是"条数少 + 重判"，剩下的才可归于"粗粒化写法"。</p>"""
                  + figure(Fg["m5ctrl"], "灰条 = 对照的 95% 抽取区间，竖线 = 对照均值，红点 = M5。")
                  + table(["judge", "任务", "题内翻转率（%）", "题内 tie 率（%）", "SD 平移（pp）", "榜单翻转率（%）"], mr))
    # ---- 8 人类锚点
    H, hi = R["human"]["stats"], R["human"]["info"]
    hr = []
    for v in HV:
        for j in JUDGES + ["mean"]:
            e = H.get(f"{v}|{j}", {})
            gp = e.get("gap")
            if not gp or not gp.get("n"):
                continue
            hr.append([_vlab(v), JSHORT[j], gp["n"], gp["n_task"], f"{gp['human'] * 100:+.1f}", f"{gp['judge'] * 100:+.1f}",
                       f"<b>{ct(gp['gap'], d=1)}</b>", f"{gp['frac_dh_zero']:.0%}",
                       f"{gp['sign_agree_dh_nonzero']:.0%}" if gp["sign_agree_dh_nonzero"] is not None else "—"])
    S_.append(f"""<h2>8 人类锚点（已降级）：judge 与人对 opus-5 − qwen3.6 强弱差之差</h2>
<p class="meta">数据：{_h.escape('、'.join(hi['groups']))} + 876 旧批，共 {hi['n_items']:,} 项；同一判据在 opus-5 与 qwen3.6 两个回答上都有 5 人多数票的配对 {hi['n_pairs']}（
{'、'.join(f'{k} {v}' for k, v in sorted(hi['by_version'].items()))}）。d = credit(opus-5) − credit(qwen3.6)；主指标改为配对差 d_j − d_h（任务簇 CI）。
<b>不报"同向率"</b>：{min((H.get(f'{v}|mean', {}).get('gap') or {}).get('frac_dh_zero', 1) for v in HV):.0%}–{max((H.get(f'{v}|mean', {}).get('gap') or {}).get('frac_dh_zero', 0) for v in HV):.0%} 的配对 d_h = 0，
同号多来自两边都为 0；表中同号率只在 d_h ≠ 0 的配对上算，仅作参考。<b>各版本的配对来自不同判据子集、不同 task</b>，行与行之间不能比较
（例如不能把 gold 与 M1 的差异归因于写法）。只有 1 个模型对，本身说明不了排名。M0 无人类标注。
G11–G16（8 个被评模型 × {{gold, M1}} 的配对设计）已派发，回收后用同一套函数（<code>ranking.anchor_gap</code>）替代本节。</p>"""
              + figure(Fg["human"], "d_j − d_h：0 = judge 与人看到的强弱差一样大；> 0 = judge 放大了强弱差。")
              + table(["版本", "judge", "配对", "任务", "d_h 人（pp）", "d_j judge（pp）", "d_j − d_h（pp）", "d_h = 0 占比", "同号率（d_h ≠ 0）"], hr))
    # ---- 9 敏感性：9 模型
    S_.append(f"""<h2>9 敏感性：9 个被评模型（含改写作者 gpt-5.2）</h2>
<p class="meta">同一套口径、同一套函数，只把 gpt-5.2 加回被评名单（{len(X9['models'])} 个模型、{len(RK.pair_index(len(X9['models'])))} 对）。
它写了全部 M0–M5 改写，下表的差异即"改写作者 = 被评模型"的影响。Holm 校正同样在这 10 个之内。</p>"""
              + table(hd, contrast_rows(X9, "mean", holm=X9["holm"]))
              + ("<h3>按覆盖率归一的主检验并排（9 模型）</h3>" + table(["版本", "统计量", "共同任务", "共同任务覆盖率 Mk / M0", "未归一增量（pp）", "双侧 p / Holm p",
                                                              "归一增量（pp / 100% 替换）", "双侧 p / Holm p", "结论层（Holm &lt; .05）"], cov_rows(X9))
                 if "holm_cov" in X9 else "")
              + "<h3>相对只重跑（描述，集成 judge）</h3>"
              + table(["版本", "judge", "任务", "覆盖率", "题内翻转（改写，%）", "题内翻转（重跑，%）", "题内 Δflip（pp）", "p",
                       "tie 改写 / 重跑", "SD 平移 改写（pp）", "SD 平移 重跑（pp）", "ΔSD（pp）", "p"], desc_rows(X9, ["mean"]))
              + "<h3>榜单级（辅助）</h3>"
              + table(["版本", "judge", "任务", "翻转对数（改写）", "翻转对数（重跑）", "榜单 Δflip（pp）", "双侧 p", "近并列对（&lt;1pp）", "τ 改写 / 重跑"],
                      lb_rows(X9, ["mean"])))
    m5_9 = X9["versions"].get("M5|swap|mean", {})
    if m5_9.get("flipped_pairs"):
        inv = sum(1 for a, b_, _ in m5_9["flipped_pairs"] if excl & {a, b_})
        rk = [f"{short(a)} {RK.ranks(m5_9['scores_R'])[X9['models'].index(a)]:.0f} → {RK.ranks(m5_9['scores_T'])[X9['models'].index(a)]:.0f}"
              for a in sorted(excl)]
        S_.append(ul([f"9 模型下 M5 的榜单翻转对 {len(m5_9['flipped_pairs'])} 对，其中涉及改写作者的 {inv} 对；"
                      f"改写作者在 M5 下名次（集成 judge）：{'；'.join(rk)}。"]))
    # ---- 10 对论文的含义
    sig = {v: [lab for st, lab in PRIMARY if X8["holm"].get(f"{v}|{st}", 1) < .05
               and X8["contrast"].get(f"{v}|{st}|mean", {}).get("delta", {}).get("est", 0) > 0] for v in VERS[1:]}
    yes = [f"{_vlab(v)}（{'、'.join(s)}）" for v, s in sig.items() if s]
    no = [_vlab(v) for v, s in sig.items() if not s]
    S_.append("<h2>10 对论文的含义</h2>" + ul([
        f"主结论（8 模型、集成 judge、相对 M0、Holm）：{'超出同义改写的写法效应 —— ' + '；'.join(yes) if yes else '没有任何写法在主检验上超出同义改写 M0'}；"
        f"{'未检出与 M0 差异的：' + '、'.join(no) if no else ''}。",
        "H1（M0 不超出重跑）在题内层面" + ("<b>不成立</b>" if m0d["p_perm"] < .05 else "未被拒绝（不等于等价，未做 TOST）")
        + "：意思不变的改写本身就会让同一道题上的模型胜负比原样重判多翻一些——rubric 的具体措辞应作为 benchmark 的报告项。",
        "M5 的效应同时包含写法与判据条数，须与第 7 节的同条数对照一起读；能归于\"粗粒化写法\"的只是超出对照的部分。",
        "\"4 judge 集成\"是主估计量；单个 judge 的增量方向与集成一致与否见第 3 节逐 judge 表。",
        "限定：噪声基线是同一 judge 的重跑（t = 0），gold 第 2 遍在变体之后跑，存在时间漂移可能；被评回答单样本（t = 0.7）；"
        "推断以这几个被评模型为条件；人类锚点只覆盖 1 个模型对，G11–G16 回收后更新。"]))
    S_.append("<h2>生成脚本与产出文件</h2>" + table(["脚本", "内容", "产出"], [
        ["<code>experiments/data_construction/105_gen_policy_responses.py</code>", "探测 + 被评回答生成", "<code>data/responses_policy.jsonl</code>"],
        ["<code>experiments/data_construction/107_build_policy_judge_items.py</code>", "判定项构造", "<code>results/policy_rank/items/</code>"],
        ["<code>experiments/judge_runner/run_policy_rank.sh</code>", "4 judge 判定", "<code>results/judge/policy_rank/&lt;judge&gt;/results.jsonl</code>"],
        ["<code>experiments/analysis/108_ranking_shift.py --stage compute / report</code>", "统计 + 本报告", f"<code>{in_json.relative_to(ROOT)}</code>"],
        ["<code>experiments/analysis/108b_ranking_shift_plain.py</code>", "人话版", f"<code>Project/experiment_reports/{PLAIN}</code>"],
        ["<code>lib/ranking.py</code>", "build_rtn、coverage、ensemble_mats、excess_flip、excess_shift_sd、shift_sd、version_contrast、holm、"
         "pick_subsets、subset_control、anchor_gap、perm_p；复用 formulas.rubric_score / flip_stats、stats.kendall_tau", "单测 <code>tests/test_ranking.py</code>"],
        ["<code>lib/package.py</code>", "split_anchor_models（主口径排除改写作者）", "单测 <code>tests/test_package.py</code>"]]))
    doc = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>F3.2 判据写法与模型排名</title><style>{m98.CSS}</style></head><body><main>{"".join(S_)}</main></body></html>')
    libio.atomic_write_text(out_html, doc)
    print(f"[产出] {out_html}（{len(doc) / 1e6:.2f} MB）")


def main() -> None:
    global B, NPERM
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["compute", "report", "holm-cov"])
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--n-perm", type=int, default=NPERM)
    ap.add_argument("--out-json", default=str(OUT))
    ap.add_argument("--out", default=str(REPORT))
    a = ap.parse_args()
    B, NPERM = a.b, a.n_perm
    if a.stage == "compute":
        stage_compute(Path(a.out_json))
    elif a.stage == "holm-cov":
        stage_holm_cov(Path(a.out_json))
    else:
        stage_report(Path(a.out_json), Path(a.out))


if __name__ == "__main__":
    main()
