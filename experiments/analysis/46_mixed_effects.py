#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§3.6 混合效应 logistic 回归：judge 判定与人工多数票是否一致的预注册式分析模型。

撰写者：develop agent　时间：2026-09-09 23:25

因变量
    agree ∈ {0,1}：某 judge 模型对某 item 的判定（MET/UNMET）是否等于 5 人多数票终标
    （满足/不满足）。数据 = 人工终标 item × 面板内的 judge 模型。

固定效应
    突变类型 mut（base / M1 复合化 / M2 主观化 / M3 去自包含 / M4 负向化 / M5 粗粒化）
    × judge 模型 mdl（面板成员，见 --panel）；协变量 variant（strong/weak，被评回答的强弱档）。
    评测策略（逐条/批式 × 直接/CoT × k）在主网格里只有单一水平
    （percriterion_cot_zh_v1 / temp=0 / k=1），**主模型无法放入策略固定效应**；
    策略维度只能在 noisefloor 重测子集上做消融（见 A4，item 数由当次人工终标
    与重测子集的交集决定：776 口径 56 item / 876 口径 60 item，两者均严重欠功效）。

随机效应
    (1|task) 任务截距 + (1|family) criterion 家族截距。
    注意：在 776 条试点子集里 family_id 与 item_id 一一对应（776 家族 / 776 item），
    family 随机截距实际上就是 **item 难度截距**，无法与 item 层残差分离；它把"这条
    判据本身好不好判"整体吸收，后果是 family 方差被推得很大（σ_family ≈ 3.5），
    条件于随机效应=0 的预测概率贴近 1。所以本脚本的分工是：
      · 条件（subject-specific）优势比 OR ← 混合效应模型（GLMM）；
      · 以百分点（pp）计的边际效应 AME ← 总体平均（population-averaged）模型
        （GEE + task 级 cluster bootstrap 的固定效应 logistic）。
    论文正文要报的"对齐率下降多少 pp"必须用后者；GLMM 只读符号、方差成分与显著性。

为什么用变分贝叶斯 GLMM（退而求其次的地方，必须写进论文脚注）
    本机无 R 环境，lme4/glmer 与依赖 R 的 pymer4 都装不了；statsmodels 0.15 唯一的
    二项混合模型是 BinomialBayesMixedGLM（变分贝叶斯 fit_vb）。与 Laplace/AGQ 频率派
    GLMM 的差别：
      1) 只支持相互独立的随机截距，不支持随机斜率与随机效应间相关。本设计只要
         (1|task)+(1|family)，不受影响。
      2) VB 系统性**低估后验方差**，post.mean ± 1.96·post.sd 的可信区间偏窄，不能
         当频率派 CI 用。故显著性判断交给 GEE 稳健 z 检验与 cluster bootstrap 百分位 CI。
      3) 没有似然比检验。model×mutation 交互的显著性用固定效应 logistic +
         task 级 cluster-robust 协方差的 Wald 块检验，并附 naive LR 作对照。
    三套规格（GLMM / GEE / cluster-bootstrap GLM）互为稳健性检查，符号与显著性一致
    才写进正文。

输出
    results/analysis/46_mixed_effects.json        机器可读全量结果
    results/analysis/46_mixed_effects_terms.csv   所有系数 / AME 的长表

数据源切换（2026-09-10 develop agent 加）
    --human PATH  换人工终标文件（默认仍是 776 定版，行为不变）
    --tag  _876   输出改名为 46_mixed_effects_876.json / _terms_876.csv，避免覆盖 776 基线

迁移到 lib/（2026-09-10 develop agent）
    原实现 → lib 函数（口径见 lib/DIVERGENCE.md）：
      slug()                    → ids.column_slug（列名槽位化：连 . 与 - 一并替换；
                                  **不可换成 model_slug**，后者保留 . 是给文件路径用的）
      load_human()              → io.latest_by_key(io.iter_jsonl(...), key="item_id")
      load_items()              → io.load_items(add_strength=False)（本脚本不用 strength 列）
      read_judge()              → io.iter_jsonl(on_error="skip") + io.latest_by_key（第 3 组：
                                  本脚本要整条记录（status/sample_idx），不能用 load_judge_verdicts）
      ame_pp()                  → formulas.ame_pp（逐行等价）
      内联 np.exp(系数)         → formulas.odds_ratio（DIVERGENCE 第 10 组）
      cluster_bootstrap 的分簇  → stats.build_clusters(order="sorted")。原实现用
                                  pandas groupby(...).indices 的键序，已在 776×11 长表上核对：
                                  键序 == 字典序、逐簇下标数组完全一致，故 "sorted" 等价；
                                  rng.choice(len(keys)) 的消耗次数不变。
    未改：pctl_ci()（lib 无公开的"百分位区间"函数，见迁移报告的 lib 缺口一节）；
          MUT_NAME（本脚本的键是 base 且文案为"原始判据"，与 ids.MUT_NAME_ZH 的
          gold/"原判据" 不同，换过去会改产出）；
          V_MAP 仍只留 MET/UNMET 两键（用于过滤掉 CANNOT_ASSESS），由 labels.V2ZH 取值。

    ⚠ 已知的既有非确定性（与本次迁移无关）：BinomialBayesMixedGLM.fit_vb 的变分优化
      不是逐位可复现的，同一份代码两次运行，json 里 glmm / null_model 块的系数与 OR
      会在 1e-4 相对量级以内抖动（已实测：未改动代码的两次运行有 1,163 个数值字段不同，
      最大相对差 7.7e-5，且全部落在 glmm/null_model 路径上）。GLM / GEE / cluster
      bootstrap AME 这些块是逐位可复现的。
"""
import argparse
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # 使 `from lib import ...` 可用（同 tests/conftest.py）
from lib import formulas, grid as libgrid, ids, io as libio, labels as liblabels, stats as libstats  # noqa: E402

REPO = ROOT
HUMAN_F = REPO / "results/human/rubric_sensitivity_776_final.jsonl"
ITEMS_F = REPO / "data/items.jsonl"
JUDGE_D = REPO / "results/judge"
OUT_D = REPO / "results/analysis"
OUT_JSON = OUT_D / "46_mixed_effects.json"
OUT_CSV = OUT_D / "46_mixed_effects_terms.csv"

MUTS = ["base", "M1", "M2", "M3", "M4", "M5"]
MUT_NAME = {"base": "原始判据", "M1": "复合化", "M2": "主观化",
            "M3": "去自包含", "M4": "负向化", "M5": "粗粒化"}
# 参照模型放首位（claude-opus-5），交互项以它为基准便于解读。
# 面板成员不在此硬编码：由 lib/grid.py 从 judge_runner/grid_config.yaml 解析，
# 默认 v1.2（换掉两个循环性 judge 后的口径）。--panel v1.1 可切回换血前的旧面板做对照。
MODELS = libgrid.panel("v1.2")
V_MAP = {k: liblabels.V2ZH[k] for k in liblabels.LAB2_EN}   # 只留 MET/UNMET：非二值判定一律丢弃
SMALL_CELL = 40          # 单格观测数低于此值即标注"样本量不足"
WIDE_CI_PP = 10.0        # AME 95% CI 宽度超过此值（pp）即标注"CI 过宽"
BINOM = sm.families.Binomial()

slug = ids.column_slug   # 原本地 slug()（正则 [^A-Za-z0-9]+ 后 strip("_")）→ ids.column_slug


def load_human() -> dict:
    """人工终标；final_label 非二值（5 份三向分裂、无严格多数）的题不进分析 ——
    否则 build_long 里 `V_MAP[verdict] == "无法判定"` 恒为假，会被静默记成全员判错。
    776 / 876 定版无此类题，行为不变。"""
    human = libio.latest_by_key(libio.iter_jsonl(HUMAN_F), key="item_id")
    drop = sorted(i for i, r in human.items() if r["final_label"] not in V_MAP.values())
    if drop:
        print(f"[数据] 终标非二值（无严格多数）剔除 {len(drop)} 题：{drop}")
    return {i: r for i, r in human.items() if i not in drop}


def load_items() -> dict:
    return libio.load_items(ITEMS_F, add_strength=False)


def read_judge(path: Path, keep: set) -> list:
    """同 key 取最后一行（全项目统一的去重约定）。

    原本地实现 → io.iter_jsonl(on_error="skip") + io.latest_by_key。
    """
    return list(libio.latest_by_key(
        r for r in libio.iter_jsonl(path, on_error="skip") if r.get("item_id") in keep).values())


def build_long(human: dict, items: dict, models: list,
               nonok_as_disagree: bool = False) -> pd.DataFrame:
    """主网格长表：一行 = (item, judge 模型)。"""
    keep = set(human)
    rows, nonok = [], Counter()
    for md in models:
        p = JUDGE_D / ids.model_slug(md) / "results.jsonl"   # id 可含空格（Gemini 3.7 Flash），目录名不含
        for r in read_judge(p, keep):
            h, it = human[r["item_id"]], items[r["item_id"]]
            ok = r["status"] == "ok" and r.get("verdict") in V_MAP
            if ok:
                agree = int(V_MAP[r["verdict"]] == h["final_label"])
            elif nonok_as_disagree:
                agree, nonok[md] = 0, nonok[md] + 1
            else:
                nonok[md] += 1
                continue
            rows.append(dict(
                agree=agree, item_id=r["item_id"], model=md,
                mutation=h["mutation"], mutated=("base" if h["mutation"] == "base" else "mut"),
                variant=h["variant"], category=h["category"],
                n_agree=h["n_agree"], human_label=h["final_label"],
                verdict=r.get("verdict"), status=r["status"],
                task=it["task_id"], family=it["family_id"]))
    df = pd.DataFrame(rows).reset_index(drop=True)
    df.attrs["nonok"] = dict(nonok)
    return df
def make_design(df: pd.DataFrame, models: list, interaction: bool,
                with_category: bool = False, muts: list = None) -> pd.DataFrame:
    """显式哑变量设计矩阵（列名与列序由固定的水平表决定，不随数据子集变化）。

    参照水平：mutation=base、model=models[0]、variant=strong、category=类别表首项。
    自己造设计矩阵而不用公式接口，是为了让 GLMM / GEE / GLM / bootstrap / 反事实
    预测五处共用**同一套列**，避免子样本里某水平缺失导致列错位。
    """
    muts = muts or MUTS
    n = len(df)
    mut = df["mutation"].to_numpy()
    mdl = df["model"].to_numpy()
    X = pd.DataFrame({"Intercept": np.ones(n)}, index=np.arange(n))
    for m in muts[1:]:
        X[f"mut_{m}"] = (mut == m).astype(float)
    for md in models[1:]:
        X[f"mdl_{slug(md)}"] = (mdl == md).astype(float)
    X["vnt_weak"] = (df["variant"].to_numpy() == "weak").astype(float)
    if with_category:
        cats = sorted(df["category"].unique())
        for c in cats[1:]:
            X[f"cat_{slug(c) or 'c' + str(cats.index(c))}"] = (
                df["category"].to_numpy() == c).astype(float)
    if interaction:
        for m in muts[1:]:
            for md in models[1:]:
                X[f"mut_{m}_x_mdl_{slug(md)}"] = ((mut == m) & (mdl == md)).astype(float)
    return X


def fit_glm(y: np.ndarray, X, cluster: np.ndarray = None):
    m = sm.GLM(np.asarray(y, float), X, family=BINOM)
    if cluster is None:
        return m.fit(maxiter=200)
    return m.fit(maxiter=200, cov_type="cluster", cov_kwds={"groups": cluster})


def fit_gee(y: np.ndarray, X, groups: np.ndarray):
    return sm.GEE(np.asarray(y, float), X, groups=groups, family=BINOM,
                  cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=100)


ame_pp = formulas.ame_pp     # 原本地 ame_pp()（百分点边际效应）→ formulas.ame_pp（逐行等价）


def cluster_bootstrap(y, X, clusters, cf: dict, specs: list, B: int, seed: int):
    """task 级 cluster bootstrap：重抽任务 → 重拟合 logistic → 在**原始全样本**上算 AME。

    估计量的参照人群固定为原始样本，bootstrap 只传播参数不确定性；这样 AME 的口径
    在各次重抽间可比。返回 (ame 分布, 系数分布, 失败次数)。
    cf: mutation 水平 -> 反事实设计矩阵（np.ndarray）；specs: [(名字, 水平, mask)]。

    原 pandas groupby(...).indices 分簇 → stats.build_clusters(order="sorted")：
    已核对键序 == 字典序、逐簇下标数组完全一致，rng 消耗次数不变。
    """
    rng = np.random.default_rng(seed)
    Xv = np.asarray(X, float)
    yv = np.asarray(y, float)
    cl = libstats.build_clusters(clusters, order="sorted")
    ames = defaultdict(list)
    coefs, fails = [], 0
    for _ in range(B):
        pick = rng.choice(len(cl), size=len(cl), replace=True)
        ii = np.concatenate([cl[j] for j in pick])
        try:
            p = sm.GLM(yv[ii], Xv[ii], family=BINOM).fit(maxiter=200).params
        except Exception:
            fails += 1
            continue
        if not np.all(np.isfinite(p)):
            fails += 1
            continue
        coefs.append(p)
        for name, lvl, mask in specs:
            ames[name].append(ame_pp(p, cf[lvl], cf["base"], mask))
    return ({k: np.array(v) for k, v in ames.items()},
            np.array(coefs) if coefs else np.zeros((0, Xv.shape[1])), fails)


def pctl_ci(v: np.ndarray) -> list:
    if len(v) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def glmm_fit(df: pd.DataFrame, X: pd.DataFrame, vc: dict):
    """BinomialBayesMixedGLM（变分贝叶斯）。X 的列（去掉 Intercept）作为固定效应。"""
    cols = [c for c in X.columns if c != "Intercept"]
    d = pd.concat([df.reset_index(drop=True), X[cols].reset_index(drop=True)], axis=1)
    f = "agree ~ " + (" + ".join(cols) if cols else "1")
    t0 = time.time()
    m = BinomialBayesMixedGLM.from_formula(f, vc, d)
    r = m.fit_vb(verbose=False)
    return m, r, round(time.time() - t0, 1)


def glmm_terms(m, r) -> list:
    """GLMM 固定效应 → 条件 OR + 95% 可信区间（VB 后验，区间偏窄，见 docstring）。

    原内联 np.exp(系数) → formulas.odds_ratio。
    """
    out = []
    for nm, mu, sd in zip(m.exog_names, r.fe_mean, r.fe_sd):
        lo, hi = mu - 1.96 * sd, mu + 1.96 * sd
        out.append(dict(term=nm, coef=float(mu), post_sd=float(sd),
                        odds_ratio=formulas.odds_ratio(mu),
                        or_ci=[formulas.odds_ratio(lo), formulas.odds_ratio(hi)],
                        z_like=float(mu / sd) if sd > 0 else float("nan")))
    return out


def glmm_vc(m, r) -> dict:
    """方差成分：VB 把随机效应参数建模为 log 标准差。ICC 用 logistic 潜变量尺度。"""
    sd = {nm: float(np.exp(mu)) for nm, mu in zip(m.vcp_names, r.vcp_mean)}
    var = {k: v ** 2 for k, v in sd.items()}
    resid = np.pi ** 2 / 3.0
    tot = sum(var.values()) + resid
    return dict(sd=sd, var=var, resid_var_latent=resid,
                icc={k: v / tot for k, v in var.items()},
                icc_random_total=sum(var.values()) / tot)


def build_strategy_long(human: dict, items: dict) -> pd.DataFrame:
    """A4 策略消融的长表：noisefloor 重测子集（temp 0/1 各 5 次采样）。

    策略 = 解码温度 × 聚合方式：k1_t0 / k5maj_t0 / k1_t1 / k5maj_t1。
    这是主网格里唯一存在的"策略"变化维度（prompt 形态与 batch/direct 网格尚未跑），
    与 outline 设想的"逐条/批式 × 直接/CoT × k"只有 k 与温度两个轴对得上。
    """
    keep = set(human)
    bucket = defaultdict(dict)      # (temp, model, item) -> {sample_idx: verdict}
    for d, tp in (("noisefloor_t0", "t0"), ("noisefloor_t1", "t1")):
        for p in sorted((JUDGE_D / d).glob("*/results.jsonl")):
            md = p.parent.name
            for r in read_judge(p, keep):
                if r["status"] == "ok" and r.get("verdict") in V_MAP:
                    bucket[(tp, md, r["item_id"])][r["sample_idx"]] = r["verdict"]
    rows = []
    for (tp, md, iid), sm_ in bucket.items():
        h, it = human[iid], items[iid]
        picks = {}
        if 0 in sm_:
            picks[f"k1_{tp}"] = sm_[0]
        if len(sm_) >= 3:
            c = Counter(sm_.values()).most_common()
            if len(c) == 1 or c[0][1] > c[1][1]:
                picks[f"k5maj_{tp}"] = c[0][0]
        for strat, v in picks.items():
            rows.append(dict(agree=int(V_MAP[v] == h["final_label"]), item_id=iid,
                             model=md, strategy=strat, mutation=h["mutation"],
                             mutated=("base" if h["mutation"] == "base" else "mut"),
                             variant=h["variant"], category=h["category"],
                             task=it["task_id"], family=it["family_id"]))
    return pd.DataFrame(rows).reset_index(drop=True)


VC = {"task": "0 + C(task)", "family": "0 + C(family)"}


def analyse_main(df, models, B, seed, with_category=False, do_glmm=True):
    """主效应规格：GLMM(条件 OR) + GEE(总体平均) + cluster bootstrap AME(pp)。"""
    y = df["agree"].to_numpy(float)
    cl = df["task"].to_numpy()
    X = make_design(df, models, False, with_category)
    cf = {lv: np.asarray(make_design(df.assign(mutation=lv), models, False, with_category),
                         float) for lv in MUTS}
    glm = fit_glm(y, X, cluster=cl)
    gee = fit_gee(y, X, cl)
    specs = [(m, m, None) for m in MUTS[1:]]
    ames, bcoef, fails = cluster_bootstrap(y, X, cl, cf, specs, B, seed)
    cols = list(X.columns)
    gm, gr, secs = (None, None, None)
    if do_glmm:
        gm, gr, secs = glmm_fit(df, X, VC)
    gterms = {t["term"]: t for t in (glmm_terms(gm, gr) if do_glmm else [])}

    rows = []
    for m in MUTS[1:]:
        j = cols.index(f"mut_{m}")
        n_cell = int((df["mutation"] == m).sum())
        ci = pctl_ci(ames[m])
        rows.append(dict(
            mutation=m, mutation_name=MUT_NAME[m], n_obs=n_cell,
            n_items=int(df.loc[df["mutation"] == m, "item_id"].nunique()),
            agree_rate=float(df.loc[df["mutation"] == m, "agree"].mean()),
            ame_pp=ame_pp(glm.params.to_numpy() if hasattr(glm.params, "to_numpy")
                          else glm.params, cf[m], cf["base"]),
            ame_ci_pp=ci, ame_ci_width_pp=float(ci[1] - ci[0]),
            # 原内联 np.exp(...) → formulas.odds_ratio（DIVERGENCE 第 10 组）
            or_glm=formulas.odds_ratio(np.asarray(glm.params)[j]),
            or_ci_glm=[formulas.odds_ratio(np.asarray(glm.conf_int())[j, 0]),
                       formulas.odds_ratio(np.asarray(glm.conf_int())[j, 1])],
            p_glm_cluster=float(np.asarray(glm.pvalues)[j]),
            or_gee=formulas.odds_ratio(np.asarray(gee.params)[j]),
            or_ci_gee=[formulas.odds_ratio(np.asarray(gee.conf_int())[j, 0]),
                       formulas.odds_ratio(np.asarray(gee.conf_int())[j, 1])],
            p_gee=float(np.asarray(gee.pvalues)[j]),
            or_boot_ci=pctl_ci(np.exp(bcoef[:, j])) if len(bcoef) else [np.nan, np.nan],
            or_glmm=gterms.get(f"mut_{m}", {}).get("odds_ratio"),
            or_ci_glmm=gterms.get(f"mut_{m}", {}).get("or_ci"),
            small_cell=bool(df.loc[df["mutation"] == m, "item_id"].nunique() < SMALL_CELL),
            wide_ci=bool(ci[1] - ci[0] > WIDE_CI_PP)))
    return dict(
        n_obs=int(len(df)), n_items=int(df["item_id"].nunique()),
        n_tasks=int(df["task"].nunique()), n_families=int(df["family"].nunique()),
        n_models=len(models), agree_overall=float(df["agree"].mean()),
        mutation_effects=rows, boot_B=B, boot_fails=fails,
        glm_llf=float(glm.llf), gee_alpha=float(gee.cov_struct.dep_params),
        variant_weak_or_gee=formulas.odds_ratio(np.asarray(gee.params)[cols.index("vnt_weak")]),
        variant_weak_p_gee=float(np.asarray(gee.pvalues)[cols.index("vnt_weak")]),
        glmm=dict(seconds=secs, terms=glmm_terms(gm, gr), vc=glmm_vc(gm, gr),
                  vb_success=bool(gr.optim_retvals.get("success", False))) if do_glmm else None,
        model_effects_gee=[dict(model=md,
                                or_gee=formulas.odds_ratio(np.asarray(gee.params)[cols.index(f"mdl_{slug(md)}")]),
                                p_gee=float(np.asarray(gee.pvalues)[cols.index(f"mdl_{slug(md)}")]))
                           for md in models[1:]])


def boot_wald(bcoef: np.ndarray, params: np.ndarray, sel: list) -> dict:
    """用 cluster bootstrap 的系数协方差做 Wald 块检验。

    约束数多而簇数有限（本例 df=50 / 234 个 task）时，夹心（sandwich）估计量有明显的
    有限样本偏差、Wald 会过度拒绝；用 bootstrap 重抽得到的系数协方差替代夹心矩阵，
    是同一零假设下更可信的参考。
    """
    if len(bcoef) < max(len(sel) + 10, 8 * len(sel)):
        return dict(wald_chi2_bootcov=None, p_bootcov=None,
                    note=f"bootstrap 次数 {len(bcoef)} < 8×df={8 * len(sel)}，"
                         f"块协方差估计不稳，不报此检验")
    from scipy import stats as st
    b = np.asarray(params)[sel]
    S = np.cov(bcoef[:, sel], rowvar=False)
    S = np.atleast_2d(S)
    try:
        w = float(b @ np.linalg.solve(S, b))
    except np.linalg.LinAlgError:
        return dict(wald_chi2_bootcov=None, p_bootcov=None, note="bootstrap 协方差奇异")
    return dict(wald_chi2_bootcov=w, p_bootcov=float(st.chi2.sf(w, len(sel))))


def block_test(y, X, Xnull, cl, pattern="_x_mdl_", bcoef=None) -> dict:
    """交互块的多种检验并排：cluster-robust Wald / naive Wald / naive LR / bootstrap Wald。

    为什么三者会差很多：judge 模型在 item 内**完全交叉**（每个 item 都被面板里每个模型判过），
    所以 model 与 model×mutation 都是**簇内对比**，item 层随机截距会被差分掉——
    cluster-robust 协方差因此**小于**独立性假设下的 naive 协方差，naive Wald / LR 对
    这类项是偏保守的，不能当金标准。反过来，约束数多（df=50）而簇只有 234 个时，
    夹心估计量本身会过度拒绝。故以 bootstrap 协方差的 Wald 与降自由度版本为准。
    """
    cols = list(X.columns)
    sel = [i for i, c in enumerate(cols) if pattern in c]
    R = np.zeros((len(sel), len(cols)))
    R[np.arange(len(sel)), sel] = 1.0
    gc, gn = fit_glm(y, X, cluster=cl), fit_glm(y, X)
    g0 = fit_glm(y, Xnull)
    wc = gc.wald_test(R, use_f=False, scalar=True)
    wn = gn.wald_test(R, use_f=False, scalar=True)
    from scipy import stats as st
    lr = 2.0 * (gn.llf - g0.llf)
    out = dict(df=len(sel),
               wald_chi2_cluster=float(np.asarray(wc.statistic).ravel()[0]),
               p_cluster=float(np.asarray(wc.pvalue).ravel()[0]),
               wald_chi2_naive=float(np.asarray(wn.statistic).ravel()[0]),
               p_naive=float(np.asarray(wn.pvalue).ravel()[0]),
               lr_chi2=float(lr), p_lr=float(st.chi2.sf(lr, len(sel))))
    if bcoef is not None:
        out.update(boot_wald(bcoef, np.asarray(gn.params), sel))
    return out



def consensus_strata(df) -> list:
    """对齐率 × (突变类型, 人类共识强度 n_agree)。解释 A2 为什么把效应削掉。"""
    out = []
    for m in MUTS:
        for na in (3, 4, 5):
            sub = df[(df["mutation"] == m) & (df["n_agree"] == na)]
            out.append(dict(mutation=m, n_agree=int(na), n_obs=int(len(sub)),
                            n_items=int(sub["item_id"].nunique()),
                            agree_rate=float(sub["agree"].mean()) if len(sub) else None))
    return out
def analyse_interaction(df, models, B, seed, do_glmm=True):

    """交互规格：mutation × model。逐模型 AME + 交互块 Wald 检验。"""
    y = df["agree"].to_numpy(float)
    cl = df["task"].to_numpy()
    X = make_design(df, models, True)
    Xm = make_design(df, models, False)
    cf = {lv: np.asarray(make_design(df.assign(mutation=lv), models, True), float)
          for lv in MUTS}
    glm = fit_glm(y, X, cluster=cl)
    cols = list(X.columns)
    specs = []
    for md in models:
        mask = (df["model"] == md).to_numpy()
        for m in MUTS[1:]:
            specs.append((f"{md}|{m}", m, mask))
    ames, bcoef, fails = cluster_bootstrap(y, X, cl, cf, specs, B, seed)
    full = block_test(y, X, Xm, cl, bcoef=bcoef)
    # 降自由度版本：把突变折叠成二值 mutated(base/mut)，交互只剩 10 个参数，
    # 是本设计下唯一功效尚可的交互检验。
    dfr = df.assign(mutation=df["mutated"])
    Xr = make_design(dfr, models, True, muts=["base", "mut"])
    Xr0 = make_design(dfr, models, False, muts=["base", "mut"])
    _, bcr, _ = cluster_bootstrap(y, Xr, cl, {}, [], B, seed + 77)
    red = block_test(y, Xr, Xr0, cl, bcoef=bcr)

    p0 = np.asarray(glm.params)
    rows = []
    for md in models:
        mask = (df["model"] == md).to_numpy()
        for m in MUTS[1:]:
            k = f"{md}|{m}"
            ci = pctl_ci(ames[k])
            sub = df[(df["model"] == md) & (df["mutation"] == m)]
            base = df[(df["model"] == md) & (df["mutation"] == "base")]
            j = cols.index(f"mut_{m}_x_mdl_{slug(md)}") if md != models[0] else None
            rows.append(dict(
                model=md, mutation=m, mutation_name=MUT_NAME[m],
                n_obs=int(len(sub)), n_disagree=int((1 - sub["agree"]).sum()),
                agree_rate=float(sub["agree"].mean()) if len(sub) else float("nan"),
                agree_rate_base=float(base["agree"].mean()) if len(base) else float("nan"),
                ame_pp=ame_pp(p0, cf[m], cf["base"], mask),
                ame_ci_pp=ci, ame_ci_width_pp=float(ci[1] - ci[0]),
                interaction_or=formulas.odds_ratio(p0[j]) if j is not None else 1.0,
                interaction_p=float(np.asarray(glm.pvalues)[j]) if j is not None else float("nan"),
                small_cell=bool(len(sub) < SMALL_CELL),
                wide_ci=bool(ci[1] - ci[0] > WIDE_CI_PP)))
    gm = gr = None
    if do_glmm:
        gm, gr, secs = glmm_fit(df, X, VC)
    return dict(n_params=len(cols), n_interaction_terms=full["df"],
                test_full=full, test_reduced_binary_mutation=red,
                test_note=("三种协方差给出的交互结论并不一致：judge 模型在 item 内完全交叉，"
                           "model×mutation 属簇内对比，cluster-robust 协方差合法地小于 naive，"
                           "所以 naive Wald/LR 对交互项偏保守、不能当金标准；但 df=50 时夹心"
                           "估计量又会过度拒绝。正文请引用 bootstrap 协方差的 Wald（p_bootcov）"
                           "与降自由度的 test_reduced_binary_mutation，逐格 AME 只作描述。"),
                boot_B=B, boot_fails=fails, cells=rows,
                glmm=dict(seconds=secs, terms=glmm_terms(gm, gr),
                          vc=glmm_vc(gm, gr)) if do_glmm else None)
def analyse_strategy(sdf, models, B, seed):
    """A4：策略（温度 × k 聚合）消融。只有与 noisefloor 重测子集相交的 item 有人工终标
    （776 口径 56 / 876 口径 60），严重欠功效。"""
    strat = [s for s in ["k1_t0", "k5maj_t0", "k1_t1", "k5maj_t1"]
             if s in set(sdf["strategy"])]
    y = sdf["agree"].to_numpy(float)
    cl = sdf["task"].to_numpy()
    n = len(sdf)
    X = pd.DataFrame({"Intercept": np.ones(n)}, index=np.arange(n))
    for s in strat[1:]:
        X[f"str_{s}"] = (sdf["strategy"].to_numpy() == s).astype(float)
    for md in models[1:]:
        X[f"mdl_{slug(md)}"] = (sdf["model"].to_numpy() == md).astype(float)
    X["is_mut"] = (sdf["mutated"].to_numpy() == "mut").astype(float)
    X["vnt_weak"] = (sdf["variant"].to_numpy() == "weak").astype(float)
    glm = fit_glm(y, X, cluster=cl)
    cols = list(X.columns)
    rate = []
    for s in strat:
        sub = sdf[sdf["strategy"] == s]
        j = cols.index(f"str_{s}") if s != strat[0] else None
        rate.append(dict(strategy=s, n_obs=int(len(sub)),
                         n_items=int(sub["item_id"].nunique()),
                         agree_rate=float(sub["agree"].mean()),
                         or_vs_ref=formulas.odds_ratio(np.asarray(glm.params)[j]) if j else 1.0,
                         p_cluster=float(np.asarray(glm.pvalues)[j]) if j else float("nan")))
    gm, gr, secs = glmm_fit(sdf, X, VC)
    r_base = float(sdf.loc[sdf["mutated"] == "base", "agree"].mean())
    r_mut = float(sdf.loc[sdf["mutated"] == "mut", "agree"].mean())
    return dict(reference_strategy=strat[0], n_obs=n,
                n_items=int(sdf["item_id"].nunique()),
                n_models=int(sdf["model"].nunique()),
                agree_rate_base=r_base, agree_rate_mut=r_mut,
                n_obs_base=int((sdf["mutated"] == "base").sum()),
                n_obs_mut=int((sdf["mutated"] == "mut").sum()),
                mutated_or_cluster=formulas.odds_ratio(np.asarray(glm.params)[cols.index("is_mut")]),
                mutated_p_cluster=float(np.asarray(glm.pvalues)[cols.index("is_mut")]),
                quasi_separation=bool(min(r_base, r_mut) > 0.995 or max(r_base, r_mut) > 0.995),
                strategies=rate, glmm=dict(seconds=secs, terms=glmm_terms(gm, gr),
                                           vc=glmm_vc(gm, gr)),
                caveat=("仅 56 个 item（base 15 / M1 8 / M2 10 / M3 5 / M4 10 / M5 8）与人工终标"
                        "相交，且 5 次重采样属被试内重复，策略效应的功效极低；此处只能读方向，"
                        "不足以支撑论文正文的策略结论。base 格 599/600 全对齐，接近完全分离，"
                        "is_mut 的 OR 不可解释，只能读两档的原始对齐率。主网格的 "
                        "batch/direct × k=3/8 尚未跑，outline §3.6 的策略固定效应需补数据后重估。"))


def cell_table(df, models):
    out = []
    for md in models:
        for m in MUTS:
            sub = df[(df["model"] == md) & (df["mutation"] == m)]
            out.append(dict(model=md, mutation=m, n_obs=int(len(sub)),
                            n_disagree=int((1 - sub["agree"]).sum()) if len(sub) else 0,
                            agree_rate=float(sub["agree"].mean()) if len(sub) else None,
                            small_cell=bool(len(sub) < SMALL_CELL)))
    return out
def csv_rows(res: dict) -> list:
    """把所有系数 / AME 摊平成长表，一行一个估计量。"""
    R = []

    def add(**kw):
        R.append({k: kw.get(k) for k in
                  ["block", "spec", "term", "mutation", "model", "estimate", "unit",
                   "ci_lo", "ci_hi", "p_value", "n_obs", "flag"]})
    for r in res["primary"]["mutation_effects"]:
        fl = ",".join([x for x, c in (("small_cell", r["small_cell"]),
                                      ("wide_ci", r["wide_ci"])) if c])
        add(block="mutation_AME", spec="cluster-bootstrap GLM(总体平均)",
            term=f"{r['mutation']}({r['mutation_name']}) vs base", mutation=r["mutation"],
            estimate=r["ame_pp"], unit="pp", ci_lo=r["ame_ci_pp"][0], ci_hi=r["ame_ci_pp"][1],
            p_value=r["p_glm_cluster"], n_obs=r["n_obs"], flag=fl)
        add(block="mutation_OR", spec="GEE exchangeable(总体平均, 稳健)",
            term=f"{r['mutation']} vs base", mutation=r["mutation"],
            estimate=r["or_gee"], unit="OR", ci_lo=r["or_ci_gee"][0], ci_hi=r["or_ci_gee"][1],
            p_value=r["p_gee"], n_obs=r["n_obs"], flag=fl)
        if r["or_glmm"] is not None:
            add(block="mutation_OR", spec="GLMM VB (1|task)+(1|family) 条件OR",
                term=f"{r['mutation']} vs base", mutation=r["mutation"],
                estimate=r["or_glmm"], unit="OR", ci_lo=r["or_ci_glmm"][0],
                ci_hi=r["or_ci_glmm"][1], n_obs=r["n_obs"], flag="VB可信区间偏窄")
    for r in res["interaction"]["cells"]:
        fl = ",".join([x for x, c in (("small_cell", r["small_cell"]),
                                      ("wide_ci", r["wide_ci"])) if c])
        add(block="model_x_mutation_AME", spec="cluster-bootstrap GLM(交互)",
            term=f"{r['model']} × {r['mutation']}", mutation=r["mutation"], model=r["model"],
            estimate=r["ame_pp"], unit="pp", ci_lo=r["ame_ci_pp"][0], ci_hi=r["ame_ci_pp"][1],
            p_value=r["interaction_p"], n_obs=r["n_obs"], flag=fl)
    for k, v in res["ablations"].items():
        if "mutation_effects" not in v:
            continue
        for r in v["mutation_effects"]:
            add(block="ablation_AME", spec=k, term=f"{r['mutation']} vs base",
                mutation=r["mutation"], estimate=r["ame_pp"], unit="pp",
                ci_lo=r["ame_ci_pp"][0], ci_hi=r["ame_ci_pp"][1],
                p_value=r["p_glm_cluster"], n_obs=r["n_obs"])
    _a4 = res["ablations"]["A4_strategy_temp_k"]
    for r in _a4["strategies"]:
        add(block="ablation_strategy",
            spec=f"A4_strategy_temp_k(n={_a4['n_items']} item)",
            term=r["strategy"], estimate=r["agree_rate"] * 100, unit="对齐率%",
            p_value=r["p_cluster"], n_obs=r["n_obs"], flag="欠功效")
    for nm, vc in (("primary", (res["primary"]["glmm"] or {}).get("vc")),):
        for k, v in (vc or {}).get("sd", {}).items():
            add(block="variance_component", spec="GLMM VB", term=f"sd({k})",
                estimate=v, unit="logit-SD", flag=f"ICC={vc['icc'][k]:.3f}")
    return R
def fmt_p(v) -> str:
    return "NA" if v is None else f"{v:.4g}"


def main() -> None:
    global HUMAN_F, OUT_JSON, OUT_CSV, MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot-main", type=int, default=2000)
    ap.add_argument("--boot-int", type=int, default=1000)
    ap.add_argument("--boot-abl", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20260909)
    ap.add_argument("--no-glmm", action="store_true", help="跳过 VB GLMM（调试用）")
    ap.add_argument("--panel", default="v1.2", choices=libgrid.PANEL_VERSIONS,
                    help="分析面板版本（lib/grid.py 从 grid_config.yaml 解析）；"
                         "v1.1 为换血前含循环性的旧面板，仅作对照")
    ap.add_argument("--human", default=str(HUMAN_F),
                    help="人工终标 jsonl（默认 776 定版；传 876 合并版可复跑同一分析）")
    ap.add_argument("--tag", default="",
                    help="输出文件后缀，如 --tag _876 → 46_mixed_effects_876.json，"
                         "留空即维持原文件名（向后兼容）")
    a = ap.parse_args()
    do_glmm = not a.no_glmm
    HUMAN_F = Path(a.human)
    MODELS = libgrid.panel(a.panel)
    if a.tag:
        OUT_JSON = OUT_D / f"46_mixed_effects{a.tag}.json"
        OUT_CSV = OUT_D / f"46_mixed_effects_terms{a.tag}.csv"
    OUT_D.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[面板] grid {a.panel}，{len(MODELS)} 个 judge：{', '.join(MODELS)}")

    human, items = load_human(), load_items()
    df = build_long(human, items, MODELS)
    print(f"[数据] 长表 {len(df)} 行 = {df['item_id'].nunique()} item × {len(MODELS)} 模型"
          f"（丢弃非 ok/非二值判定 {sum(df.attrs['nonok'].values())} 条：{df.attrs['nonok']}）")
    print(f"[数据] task {df['task'].nunique()} 个，family {df['family'].nunique()} 个，"
          f"整体对齐率 {df['agree'].mean():.4f}；人工终标 满足/不满足 = "
          f"{Counter(human[i]['final_label'] for i in human)}")

    print("\n[M0] 零模型（仅随机效应）…")
    X0 = pd.DataFrame({"Intercept": np.ones(len(df))})
    m0 = gr0 = None
    if do_glmm:
        m0, gr0, s0 = glmm_fit(df, X0, VC)
        vc0 = glmm_vc(m0, gr0)
        print(f"   σ_task={vc0['sd']['task']:.3f} σ_family={vc0['sd']['family']:.3f} "
              f"ICC_task={vc0['icc']['task']:.4f} ICC_family={vc0['icc']['family']:.4f} "
              f"({s0}s)")

    print("\n[M1] 主效应 GLMM + GEE + cluster bootstrap …")
    primary = analyse_main(df, MODELS, a.boot_main, a.seed, do_glmm=do_glmm)
    for r in primary["mutation_effects"]:
        w = " ⚠小样本" if r["small_cell"] else ""
        w += " ⚠CI过宽" if r["wide_ci"] else ""
        print(f"   {r['mutation']}({r['mutation_name']}) n_item={r['n_items']:>3} "
              f"AME={r['ame_pp']:+6.2f} pp [{r['ame_ci_pp'][0]:+6.2f},{r['ame_ci_pp'][1]:+6.2f}] "
              f"OR_GEE={r['or_gee']:.3f} p={r['p_gee']:.4f} "
              f"OR_GLMM={r['or_glmm'] if r['or_glmm'] is None else round(r['or_glmm'], 3)}{w}")

    print("\n[M2] 交互（mutation × model）…")
    inter = analyse_interaction(df, MODELS, a.boot_int, a.seed + 1, do_glmm=do_glmm)
    print(f"   全交互(df={inter['test_full']['df']})："
          f"Wald_cluster p={inter['test_full']['p_cluster']:.2e} | Wald_naive "
          f"p={inter['test_full']['p_naive']:.3f} | LR p={inter['test_full']['p_lr']:.3f} | "
          f"Wald_bootcov p={fmt_p(inter['test_full'].get('p_bootcov'))}")
    print(f"   降维交互 mutated×model(df={inter['test_reduced_binary_mutation']['df']})："
          f"Wald_cluster p={inter['test_reduced_binary_mutation']['p_cluster']:.4f} | "
          f"Wald_naive p={inter['test_reduced_binary_mutation']['p_naive']:.4f} | "
          f"LR p={inter['test_reduced_binary_mutation']['p_lr']:.4f} | Wald_bootcov "
          f"p={fmt_p(inter['test_reduced_binary_mutation'].get('p_bootcov'))}")
    worst = sorted(inter["cells"], key=lambda c: c["ame_pp"])[:3]
    for c in worst:
        print(f"   最大负 AME：{c['model']} × {c['mutation']} "
              f"{c['ame_pp']:+.2f} pp [{c['ame_ci_pp'][0]:+.2f},{c['ame_ci_pp'][1]:+.2f}]"
              f"{' ⚠小格' if c['small_cell'] else ''}")
    print("\n[消融] A1 非 ok 判定计为不一致 / A2 仅全票 item / A3 只留两面板的共同 7 模型 / "
          "A4 策略(温度×k) / A5 加任务域固定效应 …")
    abl = {}
    df_a1 = build_long(human, items, MODELS, nonok_as_disagree=True)
    abl["A1_nonok_as_disagree"] = analyse_main(df_a1, MODELS, a.boot_abl, a.seed + 2,
                                              do_glmm=do_glmm)
    df_a2 = df[df["n_agree"] == 5].reset_index(drop=True)
    abl["A2_unanimous_only"] = analyse_main(df_a2, MODELS, a.boot_abl, a.seed + 3,
                                           do_glmm=do_glmm)
    # A3：去掉 v1.2 换血涉及的两个位置，只留两面板都有的 7 个模型。
    # 换血前此项为"去掉 Kimi_K3"（覆盖不全），而 v1.1/v1.2 面板都已不含 Kimi，该消融失效；
    # 换成共同子集后，v1.1 与 v1.2 两次运行的 A3 落在同一批模型上，可直接对比。
    core = [m for m in MODELS if m in set(libgrid.panel("v1.1")) & set(libgrid.panel("v1.2"))]
    df_a3 = df[df["model"].isin(core)].reset_index(drop=True)
    abl["A3_common7_models"] = analyse_main(df_a3, core, a.boot_abl, a.seed + 4, do_glmm=do_glmm)
    sdf = build_strategy_long(human, items)
    abl["A4_strategy_temp_k"] = analyse_strategy(
        sdf, sorted(sdf["model"].unique()), a.boot_abl, a.seed + 5)
    abl["A5_plus_category"] = analyse_main(df, MODELS, a.boot_abl, a.seed + 6,
                                          with_category=True, do_glmm=do_glmm)
    for k, v in abl.items():
        if "mutation_effects" in v:
            s = "  ".join(f"{r['mutation']}:{r['ame_pp']:+.2f}" for r in v["mutation_effects"])
            print(f"   {k}: n={v['n_obs']}  AME(pp) {s}")
        else:
            s = "  ".join(f"{r['strategy']}:{r['agree_rate']:.4f}" for r in v["strategies"])
            print(f"   {k}: n={v['n_obs']}（{v['n_items']} item）对齐率 {s}"
                  f"  突变OR={v['mutated_or_cluster']:.3f} p={v['mutated_p_cluster']:.4f}")

    warns = []
    for r in primary["mutation_effects"]:
        if r["small_cell"]:
            warns.append(f"{r['mutation']} 仅 {r['n_items']} 个 item（<{SMALL_CELL}），"
                         f"其 AME/OR 只能当方向性证据")
        if r["wide_ci"]:
            warns.append(f"{r['mutation']} 的 AME 95% CI 宽 {r['ame_ci_width_pp']:.1f} pp，"
                         f"超过 {WIDE_CI_PP} pp 阈值")
    thin = [c for c in inter["cells"] if c["small_cell"] or c["n_disagree"] <= 3]
    if thin:
        warns.append(f"交互表 {len(thin)}/{len(inter['cells'])} 个 model×mutation 格子"
                     f"观测<{SMALL_CELL} 或不一致数≤3，逐格 AME 不可单独引用；"
                     f"其中 M3 全部 {len(MODELS)} 格每格仅 "
                     f"{int((df['mutation'] == 'M3').sum() // len(MODELS))} obs")
    n_it, n_fam = df["item_id"].nunique(), df["family"].nunique()
    if n_fam == n_it:
        warns.append(f"family_id 与 item_id 在这 {n_it} 条子集里一一对应，"
                     "(1|family) 实为 item 难度截距，"
                     "σ_family 被推高（条件预测概率≈1）；pp 口径必须读 GEE / bootstrap 的总体平均 AME")
    else:
        warns.append(f"family {n_fam} 个 / item {n_it} 个（非一一对应），但模型无 (1|item)，"
                     "family 内的 item 间差异仍被并入 (1|family)；pp 口径仍读 GEE / bootstrap 的总体平均 AME")
    a4 = abl["A4_strategy_temp_k"]
    warns.append("主网格只有单一评测策略（percriterion_cot_zh_v1 / temp=0 / k=1），"
                 f"策略固定效应无法进入主模型；A4 仅 {a4['n_items']} item，欠功效")
    # base 格接近完全分离时 is_mut 的优势比不可解释；阈值与告警数字都从当次数据算，
    # 不写死（776 上是 599/600，876 上格数会变）。
    n_base, r_base = a4["n_obs_base"], a4["agree_rate_base"]
    if r_base >= 0.99:
        warns.append(f"A4 策略子集 base 格接近完全分离（{round(r_base * n_base)}/{n_base} 对齐，"
                     f"{r_base:.4f}），其 is_mut 优势比不可解释")
    warns.append(f"model×mutation 交互的三种协方差不一致（簇内对比 + df={5 * (len(MODELS) - 1)} 的夹心偏差），"
                 "正文用 bootstrap 协方差 Wald 与 mutated×model 降维版本")
    for w in warns:
        print(f"   ⚠ {w}")
    res = dict(
        meta=dict(script="experiments/analysis/46_mixed_effects.py",
                  section="§3.6 混合效应 logistic 回归", author="develop agent",
                  generated_at=time.strftime("%Y-%m-%d %H:%M"),
                  python=sys.version.split()[0], statsmodels=sm.__version__,
                  seed=a.seed, runtime_sec=None, human_file=str(HUMAN_F),
                  panel=a.panel, models_n=len(MODELS),
                  outcome="agree = judge 判定(MET/UNMET) == 人工 5 人多数票终标",
                  fixed_effects=(f"mutation(base,M1..M5) × model({len(MODELS)}) "
                                 "+ variant(strong/weak)"),
                  random_effects="(1|task) + (1|family)",
                  strategy_status=("主网格单一策略 percriterion_cot_zh_v1/temp=0/k=1，"
                                   "策略固定效应不可估；见 ablations.A4"),
                  primary_spec="BinomialBayesMixedGLM.fit_vb（变分贝叶斯 GLMM）",
                  inference_spec=("GEE(exchangeable, cluster=task) 稳健 z + task 级 "
                                  "cluster bootstrap 百分位 CI；GLMM 只读条件 OR/方差成分"),
                  fallback_reason=("本机无 R 环境，lme4/glmer 与 pymer4 均不可用；"
                                   "statsmodels 0.15 的二项混合模型只有变分贝叶斯实现，"
                                   "VB 低估后验方差且无 LRT，故显著性另用 GEE / bootstrap"),
                  reference_levels=dict(mutation="base", model=MODELS[0], variant="strong")),
        data=dict(n_obs=int(len(df)), n_items=int(df["item_id"].nunique()),
                  n_tasks=int(df["task"].nunique()), n_families=int(df["family"].nunique()),
                  models=MODELS, dropped_nonok=df.attrs["nonok"],
                  agree_overall=float(df["agree"].mean()),
                  human_label_balance=dict(Counter(human[i]["final_label"] for i in human)),
                  n_agree_dist=dict(Counter(int(human[i]["n_agree"]) for i in human)),
                  mutation_item_counts=dict(Counter(human[i]["mutation"] for i in human))),
        null_model=dict(vc=glmm_vc(m0, gr0), seconds=s0) if do_glmm else None,
        primary=primary, interaction=inter, consensus_strata=consensus_strata(df),
        cells=cell_table(df, MODELS), ablations=abl, warnings=warns)
    res["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    # 原 write_text(json.dumps(..., indent=1, default=float)) → io.atomic_write_json（同参数，字节一致）
    libio.atomic_write_json(OUT_JSON, res, indent=1, default=float)
    pd.DataFrame(csv_rows(res)).to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"\n[产出] {OUT_JSON}")
    print(f"[产出] {OUT_CSV}  （{len(csv_rows(res))} 行估计量）")
    print(f"[耗时] {res['meta']['runtime_sec']}s")


if __name__ == "__main__":
    main()












