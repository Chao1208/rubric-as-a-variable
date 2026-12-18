"""F3.2 线 B：判据写法与被评模型排名 —— 模型得分、排名一致性、两两胜负翻转与"超出重跑噪声"检验。

撰写者：develop agent（线 B）　时间：2026-10-12 12:50

本模块只放 F3.2 新增的公式；已有公式一律 import 不重写：
    单张 rubric 的聚合分（polarity 有向 credit）   → `formulas.rubric_score`
    成对排序的一致 / 翻转 / 打平率                 → `formulas.flip_stats`
    Kendall τ-b                                    → `stats.kendall_tau`

记号
----
被评模型 m = 1..M，任务 t = 1..T。某 judge、某判据版本下的**任务得分矩阵**
    X[t, m] = rubric_score(该 task 的判据, 该 judge 对模型 m 回答的判定) ∈ [0, 1]
只保留全部模型都有分数的任务（缺一个模型 → 整行剔除，否则不同模型的分母不同）。
三个矩阵（同一组任务、同一组模型）：
    R  参照   gold 判据、第 1 遍判定（sample 0）
    T  检验   改写版本 V 的判据（未改写的判据沿用 R 的判定）
    N  噪声   与 T 同一批判据位置，但换成 gold 判据的第 2 遍判定（sample 1）
N 与 T 的唯一区别是"那几条判据换了写法" vs "那几条判据原样重判一次"，
所以 flip(R, N) 就是"不改写、只重跑"会造成的翻转 —— 版本 V 专属的噪声基线。

修订（develop agent（F3.1/F3.2 评审修正），2026-10-14 16:30；依据 F3.2 评审 B3 / I1 / I3 / I4 / I8 / m1 / m3）
--------------------------------------------------------------------------------------------
· R/T/N 构造（swap / restricted / 整张替换）从 108 抽进本模块：`build_rtn`、`coverage`、`ensemble_mats`；
· 新增"得分平移的跨模型 SD"：`shift_sd`、`excess_shift_sd`（光滑统计量，替代翻转计数作榜单级主指标）；
· 新增"相对 M0 的增量"：`version_contrast`（同一组 task 重抽内两版本的超额量相减，配对交换置换检验），
  原因：N 与 R 提示词完全相同、T 的提示词换了字，"T ≠ N"只说明"改了字就会动"，零假设应是同义改写 M0；
· 新增同条数对照 `pick_subsets`（M5 把 6.6 条判据换成 2 条，粒度变粗本身就会改排名）；
· 新增人类锚点配对差 `anchor_gap`（d_j − d_h，替代"同向率"）；
· `excess_flip` 增加 `alternative`（单 / 双侧）并报 tie 率；置换 p 的计数 `n_ge` 一并返回，供 "p < 1/n_perm" 显示。
"""
from __future__ import annotations

from itertools import combinations
from typing import Callable, Iterable, Mapping, Optional, Sequence

import numpy as np

from lib import formulas as F
from lib import stats as S
from lib.io import iter_jsonl, latest_by_key

__all__ = ["model_scores", "score_matrix", "pair_index", "pair_margins", "ranks",
           "leaderboard_flip", "task_pair_flip", "kendall_tau", "excess_flip", "tau_shift",
           "sign_agree", "load_verdicts_by_sample",
           "build_rtn", "coverage", "ensemble_mats", "shift_sd", "excess_shift_sd", "version_contrast",
           "pick_subsets", "subset_control", "anchor_gap", "perm_p", "holm",
           "item_credit_from_votes", "max_rank_shift", "rank_shift_point", "anchor_rank_shift", "rank_agreement",
           "rank_shift_perm"]

kendall_tau = S.kendall_tau          # 复用，不重写


# ================================================================ 得分
def score_matrix(task_scores: Mapping[str, Mapping[str, Optional[float]]],
                 models: Sequence[str], tasks: Optional[Iterable[str]] = None
                 ) -> tuple[np.ndarray, list[str]]:
    """`{model: {task: score|None}}` → (X[t, m], 保留的任务列表)。

    只保留**全部模型**都有非 None 分数的任务（缺失即整行剔除，见 `formulas.rubric_score`
    "缺失即未定义"的口径）；`tasks` 给定时再与之求交。任务按字典序排列，保证可复现。
    """
    keep = None
    for m in models:
        ok = {t for t, v in task_scores.get(m, {}).items() if v is not None}
        keep = ok if keep is None else keep & ok
    keep = keep or set()
    if tasks is not None:
        keep &= set(tasks)
    order = sorted(keep)
    X = np.array([[float(task_scores[m][t]) for m in models] for t in order], dtype=float)
    return X.reshape(len(order), len(models)), order


def model_scores(X: np.ndarray, idx: Optional[np.ndarray] = None) -> np.ndarray:
    """模型得分 = 任务得分的算术平均（任务等权）。

        S_m = (1/|T|) Σ_t X[t, m]

    即"判据满足率（polarity 有向 credit）先在 task 内平均、再在 task 间平均"。
    任务等权而非判据等权：判据多的 task 不应在排名里占更大权重。
    `idx` = bootstrap 重抽的行下标（可重复）。出处：本文。
    """
    A = X if idx is None else X[idx]
    if A.shape[0] == 0:
        return np.full(X.shape[1], np.nan)
    return A.mean(axis=0)


# ================================================================ 排名
def pair_index(n_models: int) -> list[tuple[int, int]]:
    """全部无序模型对 (a, b)，a < b，按字典序；M 个模型共 M(M−1)/2 对。"""
    return list(combinations(range(n_models), 2))


#: 分差绝对值低于此阈值视为并列（0）。得分是 0/1 判定的有限次平均，真实非零分差远大于 1e-9；
#: 多个 judge 逐元素平均后，本应相等的两个得分会残留 ~1e-16 的浮点误差，不截断会被 sign() 当成胜负
#: （F3.2 评审阻断 B2，`Project/review_reports/2026-10-13_F3.2-评审_v1.html`）。
TIE_TOL = 1e-9


def pair_margins(s: np.ndarray) -> np.ndarray:
    """两两分差 d_ab = s_a − s_b（a < b）。`s` 可为 (M,) 或 (..., M)，返回 (..., P)。

    |d_ab| < `TIE_TOL` 的分差置 0（浮点伪并列，见 `TIE_TOL`）。
    """
    s = np.asarray(s, dtype=float)
    pairs = pair_index(s.shape[-1])
    if not pairs:
        return np.empty(s.shape[:-1] + (0,))
    a, b = (np.array(x) for x in zip(*pairs))
    d = s[..., a] - s[..., b]
    d[np.abs(d) < TIE_TOL] = 0.0
    return d


def _rank_values(scores: Sequence[float]) -> np.ndarray:
    """仅在计算秩时消除累加尾差。有限分数升序排列，每组距最小值须小于 TIE_TOL。

    分组与模型顺序无关，避免相邻小差跨组累积。原始均值、分差与方差均保留原精度。
    """
    x = np.array(scores, dtype=float, copy=True)
    if x.ndim != 1:
        raise ValueError("排名需要一维得分向量")
    low = None
    for i in np.argsort(x):
        if not np.isfinite(x[i]):
            continue
        if low is None or x[i] - low >= TIE_TOL:
            low = x[i]
        else:
            x[i] = low
    return x


def _score_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """对平均得分先识别并列，再调用原有 Kendall τ-b 实现。"""
    return kendall_tau(_rank_values(a), _rank_values(b))


def ranks(s: Sequence[float]) -> np.ndarray:
    """名次（1 = 最高分；并列取平均名次）。"""
    from scipy.stats import rankdata
    return rankdata(-_rank_values(s), method="average")


def leaderboard_flip(s_ref: np.ndarray, s_test: np.ndarray) -> dict:
    """榜单级：两个得分向量下全部 M(M−1)/2 个模型对的胜负一致 / 翻转 / 打平率 + Kendall τ-b。

        flip = |{(a,b) : sign(d_ab^test) = −sign(d_ab^ref) ≠ 0}| / |{(a,b) : sign(d_ab^ref) ≠ 0}|

    分母只计参照里有明确胜负的对（`formulas.flip_stats` 口径）。无并列时 τ = 1 − 2·flip。
    出处：本文（翻转率定义复用 `formulas.flip_stats`）。
    """
    out = F.flip_stats(pair_margins(s_test), pair_margins(s_ref))
    out["tau"] = _score_tau(s_ref, s_test)
    return out


def task_pair_flip(XR: np.ndarray, XT: np.ndarray, idx: Optional[np.ndarray] = None) -> dict:
    """任务级：每个 (任务, 模型对) 单元上 gold 与改写的胜负是否翻转（单元等权）。

    比榜单级细：榜单级只有 M(M−1)/2 个对、看的是 240 个任务平均后的分差；
    任务级有 T·M(M−1)/2 个单元，看的是"同一道题上谁答得更好"会不会因判据写法而反转。
    分母 = 参照里该单元有明确胜负（任务内分差 ≠ 0）。出处：本文。
    """
    R = XR if idx is None else XR[idx]
    T_ = XT if idx is None else XT[idx]
    return F.flip_stats(pair_margins(T_).ravel(), pair_margins(R).ravel())


# ======================================================== 超出重跑噪声的检验
def _flip_fn(level: str):
    if level == "leaderboard":     # 不顺带算 τ（scipy 慢，bootstrap 里只要翻转率）
        return lambda R, T, idx: F.flip_stats(pair_margins(model_scores(T, idx)),
                                              pair_margins(model_scores(R, idx))).get("flip", np.nan)
    if level == "task":
        return lambda R, T, idx: task_pair_flip(R, T, idx).get("flip", np.nan)
    raise ValueError(f"level 只能是 leaderboard/task，得到 {level!r}")


def tau_shift(XR: np.ndarray, XT: np.ndarray, XN: np.ndarray, *, b: int = 2000, rng=None) -> dict:
    """排名一致性 Kendall τ-b：τ(R, T)（gold vs 改写）、τ(R, N)（gold 第 1 遍 vs 第 2 遍）与差值。

        Δτ = τ(S(R), S(T)) − τ(S(R), S(N))，S(·) = `model_scores`

    95% CI：任务簇 bootstrap（三矩阵同行重抽），百分位法。Δτ < 0 表示改写让排名比"只重跑"更乱。
    重抽中出现全并列（τ 未定义 → NaN）时按 `nan_policy="omit"` 忽略。出处：本文。
    """
    XR, XT, XN = (np.asarray(x, dtype=float) for x in (XR, XT, XN))
    n = XR.shape[0]
    if n == 0:
        nan = {"est": float("nan"), "ci": [float("nan")] * 2}
        return {"n_tasks": 0, "tau_test": nan, "tau_noise": nan, "delta": nan}
    rng = np.random.default_rng() if rng is None else rng
    tau = lambda A, idx: _score_tau(model_scores(XR, idx), model_scores(A, idx))
    bt, bn = np.empty(b), np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        bt[i], bn[i] = tau(XT, idx), tau(XN, idx)
    t0, n0 = tau(XT, None), tau(XN, None)
    ci = lambda v: list(S.percentile_ci(v))
    return {"n_tasks": n, "tau_test": {"est": t0, "ci": ci(bt)}, "tau_noise": {"est": n0, "ci": ci(bn)},
            "delta": {"est": t0 - n0, "ci": ci(bt - bn)}}


def perm_p(n_ge: int, n_perm: int) -> float:
    """置换检验 p 值 = (1 + #{统计量* 不小于观测值}) / (1 + n_perm)（Phipson & Smyth 2010 的加一口径）。

    最小可达值 1/(1 + n_perm)；`n_ge = 0` 时报告应写 "p < 1/n_perm" 量级，而不是 "p = 0.000"
    （F3.2 评审 m3）。
    """
    return (1 + int(n_ge)) / (1 + int(n_perm))


def _exceed(d: float, obs: float, alternative: str) -> bool:
    """置换统计量是否"不比观测值更不极端"。greater：d ≥ obs；two-sided：|d| ≥ |obs|（容差 1e-12）。"""
    if alternative == "greater":
        return d >= obs - 1e-12
    if alternative == "two-sided":
        return abs(d) >= abs(obs) - 1e-12
    raise ValueError(f"alternative 只能是 greater/two-sided，得到 {alternative!r}")


def _tie_fn(level: str):
    if level == "leaderboard":
        return lambda R, T: F.flip_stats(pair_margins(model_scores(T)), pair_margins(model_scores(R))).get("tie", np.nan)
    return lambda R, T: task_pair_flip(R, T).get("tie", np.nan)


def excess_flip(XR: np.ndarray, XT: np.ndarray, XN: np.ndarray, *, level: str = "leaderboard",
                b: int = 2000, n_perm: int = 2000, rng=None, alternative: str = "greater",
                cov: Optional[np.ndarray] = None) -> dict:
    """判据改写造成的翻转是否超出 judge 重跑抖动。

        Δflip = flip(R, T) − flip(R, N)

    R / T / N 定义见模块头（同一组任务 × 模型）。
    · 点估计：全部任务上的 Δflip；
    · 95% CI：任务簇 bootstrap（R、T、N 的同一行一起重抽，B = b），百分位法；
    · p 值：**任务内交换置换检验**。H0 =「换写法」与「原样重判」对排名的扰动同分布，
      则每个任务上 (T_t, N_t) 可交换：以 1/2 概率逐任务互换 T、N 两行，重算 Δflip*，
      p = `perm_p`(#{Δflip* 不比观测更不极端}, n_perm)；`alternative` = "greater"（单侧，旧口径默认）
      或 "two-sided"（|Δflip*| ≥ |Δflip_obs|，与双侧 CI 同口径）。
    · 注意：N 与 R 用完全相同的提示词，T 换了字；H0 被拒只说明"改写 ≠ 原样重判"，不说明是哪种写法
      造成的额外伤害 —— 写法类效应应以同义改写 M0 为基线比较（`version_contrast`，F3.2 评审 B3）。
    · 同时报 flip(R,T)、flip(R,N) 的点估计与 CI，以及 tie(R,T)、tie(R,N) 点估计（参照有胜负、
      检验里打平的比例；flip 不计 tie，粒度粗的判据会靠 tie 吸收分歧，评审 I4）。
    · `cov`（可选，逐任务"被替换判据族占比" ∈ (0, 1]，见 `coverage`）：另报
      Δflip / mean_t(cov_t)（按覆盖率归一，"每替换 100% 判据"的超额翻转），CI 同一组重抽。
    level = "leaderboard"（榜单级，模型平均分的两两胜负）或 "task"（任务级单元）。出处：本文。
    """
    XR, XT, XN = (np.asarray(x, dtype=float) for x in (XR, XT, XN))
    if not (XR.shape == XT.shape == XN.shape):
        raise ValueError(f"R/T/N 形状不一致：{XR.shape} {XT.shape} {XN.shape}")
    n = XR.shape[0]
    fl = _flip_fn(level)
    if n == 0:
        nan = {"est": float("nan"), "ci": [float("nan")] * 2}
        return {"n_tasks": 0, "flip_test": nan, "flip_noise": nan, "delta": nan, "p_perm": float("nan")}
    if cov is not None:
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (n,):
            raise ValueError(f"cov 长度应为 {n}，得到 {cov.shape}")
    rng = np.random.default_rng() if rng is None else rng
    obs_t, obs_n = fl(XR, XT, None), fl(XR, XN, None)
    bt, bn, bc = np.empty(b), np.empty(b), np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        bt[i], bn[i] = fl(XR, XT, idx), fl(XR, XN, idx)
        bc[i] = cov[idx].mean() if cov is not None else np.nan
    obs = obs_t - obs_n
    ge = 0
    for _ in range(n_perm):
        sw = rng.random(n) < 0.5
        T2 = np.where(sw[:, None], XN, XT)
        N2 = np.where(sw[:, None], XT, XN)
        ge += int(_exceed(fl(XR, T2, None) - fl(XR, N2, None), obs, alternative))
    ci = lambda v: list(S.percentile_ci(v))
    tie = _tie_fn(level)
    out = {"n_tasks": n, "level": level, "alternative": alternative,
           "flip_test": {"est": float(obs_t), "ci": ci(bt)},
           "flip_noise": {"est": float(obs_n), "ci": ci(bn)},
           "delta": {"est": float(obs), "ci": ci(bt - bn)},
           "tie_test": float(tie(XR, XT)), "tie_noise": float(tie(XR, XN)),
           "n_ge": ge, "n_perm": n_perm, "p_perm": perm_p(ge, n_perm)}
    if cov is not None:
        out["cov_mean"] = float(cov.mean())
        out["delta_per_cov"] = {"est": float(obs / cov.mean()), "ci": ci((bt - bn) / bc)}
    return out


# ================================================================ R/T/N 构造
ScoreFn = Callable[[Sequence[str], Mapping[str, str]], Optional[float]]


def coverage(gold: Mapping[str, str], var: Mapping[str, Sequence[str]], *, whole: bool = False) -> float:
    """一道题上"被替换的判据族"占 gold 判据族的比例。

        cov_t = |{f ∈ G_t : f 有版本 V 的改写}| / |G_t|，whole（整张替换，如 M5）→ 1

    swap 口径下 T 与 R 只在这些位置不同，Δflip 随 cov 近似线性放大；不同版本的 cov 差很大
    （M1 ≈ 71%、M3 ≈ 26%），比较版本前须按 cov 归一（F3.2 评审 I1）。出处：本文。
    """
    if not gold:
        raise ValueError("gold 判据族为空")
    if whole:
        return 1.0
    return sum(1 for f in var if f in gold) / len(gold)


def build_rtn(gold: Mapping[str, str], var: Mapping[str, Sequence[str]],
              v0: Mapping[str, str], v1: Mapping[str, str], score: ScoreFn, *,
              scope: str = "swap", whole: bool = False):
    """一道题、一个被评模型的 (R, T, N, cov) 四元组；该题无此版本 → None。

    `gold` = {判据族: gold item_id}；`var` = {判据族: [版本 V 的 item_id]}；`v0` / `v1` = 第 1 / 2 遍判定；
    `score(iids, verdicts)` = 一张 rubric 的聚合分（108 里是 `formulas.rubric_score`）。
        R = score(全部 gold, v0)
        swap      T = gold 中有 V 的族换成 V 的第 1 个 item（v0），其余族沿用 gold（v0）
                  N = 同一批被替换位置改用 gold 的第 2 遍（v1），其余位置沿用 v0
        restricted  R / T / N 都只含有 V 的族（无稀释）：R = gold 子集 v0，T = V 子集 v0，N = gold 子集 v1
        whole（整张替换，M5）  T = 全部 V item（v0），N = 全部 gold（v1）；scope 不起作用
    v1 里缺被替换位置的判定 → N 中该 item 缺失 → `score` 返回 None（缺失即未定义）。
    出处：本文（原 108_ranking_shift.Book.rtn，逐行等价，F3.2 评审 m1 抽入 lib）。
    """
    if not gold or not var:
        return None
    g_all = list(gold.values())
    cov = coverage(gold, var, whole=whole)
    if whole:
        t_iids = [i for lst in var.values() for i in lst]
        return score(g_all, v0), score(t_iids, v0), score(g_all, v1), cov
    fams = [f for f in var if f in gold]
    if not fams:
        return None
    if scope == "restricted":
        g_sub = [gold[f] for f in fams]
        return score(g_sub, v0), score([var[f][0] for f in fams], v0), score(g_sub, v1), 1.0
    if scope != "swap":
        raise ValueError(f"scope 只能是 swap/restricted，得到 {scope!r}")
    swapped = {gold[f] for f in fams}
    t_iids = [var[f][0] if f in var else iid for f, iid in gold.items()]
    n_ver = {iid: (v1.get(iid) if iid in swapped else v0.get(iid)) for iid in g_all}
    n_ver = {k: v for k, v in n_ver.items() if v is not None}
    return score(g_all, v0), score(t_iids, v0), score(g_all, n_ver), cov


def ensemble_mats(per: Mapping[str, tuple]) -> Optional[tuple]:
    """多个 judge 的 (XR, XT, XN, 任务列表[, cov]) → 共同任务上的逐元素平均矩阵（"集成 judge"）。

    这不是"4 个 judge 各自效应的平均"，而是一个由各 judge 任务得分平均而成的新 judge：
    分数粒度更细，单 judge 下会被并列吸收的改判在这里会变成胜负（F3.2 评审 I5）。
    `cov` 若给出，取第一个 judge 的（同一题的覆盖率与 judge 无关）。返回与输入同长的元组；无 judge → None。
    """
    per = {k: v for k, v in per.items() if v is not None and len(v[3])}
    if not per:
        return None
    common = sorted(set.intersection(*(set(v[3]) for v in per.values())))
    acc = []
    cov = None
    for v in per.values():
        pos = {t: i for i, t in enumerate(v[3])}
        ix = np.array([pos[t] for t in common], dtype=int)
        acc.append(tuple(np.asarray(x)[ix] for x in v[:3]))
        if len(v) > 4 and cov is None:
            cov = np.asarray(v[4])[ix]
    out = tuple(np.mean([a[i] for a in acc], axis=0) for i in range(3)) + (common,)
    return out + (cov,) if cov is not None else out


# ================================================================ 得分平移的跨模型 SD
def shift_sd(XR: np.ndarray, XT: np.ndarray, idx: Optional[np.ndarray] = None) -> float:
    """各模型得分平移的跨模型标准差（总体 SD，ddof = 0）。

        SD_shift(R → T) = sd_m [ S_m(T) − S_m(R) ]，S = `model_scores`

    写法效应若对各模型同向同量，只平移得分、不改排名，SD = 0；SD 越大越可能改排名。
    与翻转计数相比是光滑统计量，不被"近并列对有几对恰好换了位置"主导（F3.2 评审 I3）。出处：本文。
    """
    d = model_scores(XT, idx) - model_scores(XR, idx)
    return float(np.std(d)) if d.size else float("nan")


def _sd_fn():
    return lambda R, T, idx: shift_sd(R, T, idx)


def excess_shift_sd(XR: np.ndarray, XT: np.ndarray, XN: np.ndarray, *, b: int = 2000,
                    n_perm: int = 2000, rng=None, alternative: str = "two-sided",
                    cov: Optional[np.ndarray] = None) -> dict:
    """改写造成的得分平移的跨模型 SD 是否超出只重跑的。

        ΔSD = SD_shift(R → T) − SD_shift(R → N)

    CI：任务簇 bootstrap（三矩阵同行重抽）；p：任务内交换 T/N 的置换检验（同 `excess_flip`）。
    `cov` 给出时另报 ΔSD / mean(cov)。注意与 `excess_flip` 同样的零假设局限：N 与 R 提示词相同，
    ΔSD > 0 只说明改写 ≠ 原样重判；写法类效应看 `version_contrast`。出处：本文。
    """
    return _excess(XR, XT, XN, _sd_fn(), b=b, n_perm=n_perm, rng=rng, alternative=alternative,
                   cov=cov, names=("sd_test", "sd_noise"))


def _excess(XR, XT, XN, fn, *, b, n_perm, rng, alternative, cov, names):
    XR, XT, XN = (np.asarray(x, dtype=float) for x in (XR, XT, XN))
    if not (XR.shape == XT.shape == XN.shape):
        raise ValueError(f"R/T/N 形状不一致：{XR.shape} {XT.shape} {XN.shape}")
    n = XR.shape[0]
    nan = {"est": float("nan"), "ci": [float("nan")] * 2}
    if n == 0:
        return {"n_tasks": 0, names[0]: nan, names[1]: nan, "delta": nan, "p_perm": float("nan")}
    rng = np.random.default_rng() if rng is None else rng
    cov = None if cov is None else np.asarray(cov, dtype=float)
    obs_t, obs_n = fn(XR, XT, None), fn(XR, XN, None)
    bt, bn, bc = np.empty(b), np.empty(b), np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        bt[i], bn[i] = fn(XR, XT, idx), fn(XR, XN, idx)
        bc[i] = cov[idx].mean() if cov is not None else np.nan
    obs = obs_t - obs_n
    ge = 0
    for _ in range(n_perm):
        sw = rng.random(n) < 0.5
        T2 = np.where(sw[:, None], XN, XT)
        N2 = np.where(sw[:, None], XT, XN)
        ge += int(_exceed(fn(XR, T2, None) - fn(XR, N2, None), obs, alternative))
    ci = lambda v: list(S.percentile_ci(v))
    out = {"n_tasks": n, "alternative": alternative,
           names[0]: {"est": float(obs_t), "ci": ci(bt)}, names[1]: {"est": float(obs_n), "ci": ci(bn)},
           "delta": {"est": float(obs), "ci": ci(bt - bn)},
           "n_ge": ge, "n_perm": n_perm, "p_perm": perm_p(ge, n_perm)}
    if cov is not None:
        out["cov_mean"] = float(cov.mean())
        out["delta_per_cov"] = {"est": float(obs / cov.mean()), "ci": ci((bt - bn) / bc)}
    return out


# ================================================================ 版本间对比（相对 M0）
_STAT = {"flip_lb": lambda: _flip_fn("leaderboard"), "flip_task": lambda: _flip_fn("task"), "sd": _sd_fn}


def version_contrast(XR: np.ndarray, a: tuple, b_: tuple, *, stat: str = "flip_task",
                     per_cov: bool = False, b: int = 2000, n_perm: int = 2000, rng=None,
                     alternative: str = "two-sided") -> dict:
    """两个判据版本的"超出重跑量"之差，在同一组任务、同一次重抽内相减。

        E_V   = g(R, T_V) − g(R, N_V)                    g = flip（榜单 / 任务级）或 SD_shift
        C     = E_A − E_B                                （B 通常取同义改写 M0：写法类效应的零点）
        per_cov=True：C = E_A / mean(cov_A) − E_B / mean(cov_B)（按替换覆盖率归一，F3.2 评审 I1）

    `a` / `b_` = (XT, XN[, cov])，与 `XR` 同一组任务（行对齐）—— swap 口径下各版本的 R 都是
    "全部 gold 判据第 1 遍"，同一题相同，调用方须先取两版本的共同任务。
    CI：任务簇 bootstrap，同一组下标同时作用于两版本（配对）；
    p：任务内交换版本标签的置换检验 —— H0 = 两版本对该题的扰动同分布，逐题以 1/2 概率互换
       (T_A, N_A, cov_A) ↔ (T_B, N_B, cov_B)；`alternative` 默认双侧。
    出处：本文（F3.2 评审 B3：零假设从"重跑"改为"同义改写 M0"）。
    """
    if stat not in _STAT:
        raise ValueError(f"stat 只能是 {list(_STAT)}，得到 {stat!r}")
    fn = _STAT[stat]()
    XR = np.asarray(XR, dtype=float)
    n = XR.shape[0]
    TA, NA, TB, NB = (np.asarray(x, dtype=float) for x in (a[0], a[1], b_[0], b_[1]))
    if not (XR.shape == TA.shape == NA.shape == TB.shape == NB.shape):
        raise ValueError("R 与两版本 T/N 形状必须一致（先取共同任务）")
    if per_cov and (len(a) < 3 or len(b_) < 3):
        raise ValueError("per_cov=True 需要两版本都给 cov")
    cA = np.asarray(a[2], dtype=float) if per_cov else np.ones(n)
    cB = np.asarray(b_[2], dtype=float) if per_cov else np.ones(n)
    nan = {"est": float("nan"), "ci": [float("nan")] * 2}
    if n == 0:
        return {"n_tasks": 0, "a": nan, "b": nan, "delta": nan, "p_perm": float("nan")}
    rng = np.random.default_rng() if rng is None else rng

    def ex(T, N, c, idx):
        return (fn(XR, T, idx) - fn(XR, N, idx)) / (c[idx].mean() if idx is not None else c.mean())

    oa, ob = ex(TA, NA, cA, None), ex(TB, NB, cB, None)
    ba, bb = np.empty(b), np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        ba[i], bb[i] = ex(TA, NA, cA, idx), ex(TB, NB, cB, idx)
    obs = oa - ob
    ge = 0
    for _ in range(n_perm):
        sw = rng.random(n) < 0.5
        m2 = sw[:, None]
        d = ex(np.where(m2, TB, TA), np.where(m2, NB, NA), np.where(sw, cB, cA), None) \
            - ex(np.where(m2, TA, TB), np.where(m2, NA, NB), np.where(sw, cA, cB), None)
        ge += int(_exceed(d, obs, alternative))
    ci = lambda v: list(S.percentile_ci(v))
    return {"n_tasks": n, "stat": stat, "per_cov": per_cov, "alternative": alternative,
            "a": {"est": float(oa), "ci": ci(ba)}, "b": {"est": float(ob), "ci": ci(bb)},
            "delta": {"est": float(obs), "ci": ci(ba - bb)},
            "n_ge": ge, "n_perm": n_perm, "p_perm": perm_p(ge, n_perm)}


def holm(pvals: Mapping[str, float]) -> dict:
    """Holm–Bonferroni 逐步校正：p 升序 p_(1..m)，p_adj(i) = max_{j≤i} min(1, (m − j + 1)·p_(j))。

    出处：Holm (1979), Scand. J. Statist. 6:65–70。NaN 不参与（原样返回 NaN）。
    """
    items = [(k, float(p)) for k, p in pvals.items() if p is not None and not np.isnan(p)]
    items.sort(key=lambda x: x[1])
    m = len(items)
    out = {k: float("nan") for k in pvals}
    run = 0.0
    for j, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - j) * p))
        out[k] = run
    return out


# ================================================================ 同条数对照（M5）
def pick_subsets(families: Mapping[str, Sequence[str]], k: int, n_draw: int, rng) -> list[dict]:
    """每题从 gold 判据族里不放回随机抽 k 个（不足 k 个取全部），重复 n_draw 次。

    返回 n_draw 个 {task: [族…]}；同一题同一次抽取对所有被评模型相同（同一张 rubric）。
    用途：M5 把整张 rubric（平均 6.6 条）换成 2 条，"条数变少 → 粒度变粗"本身就会改排名，
    用"gold 文本、同条数、重判（第 2 遍）"的子集作对照（F3.2 评审 I4）。出处：本文。
    """
    out = []
    keys = sorted(families)
    for _ in range(n_draw):
        d = {}
        for t in keys:
            fs = sorted(families[t])
            d[t] = fs if len(fs) <= k else [fs[i] for i in sorted(rng.choice(len(fs), k, replace=False))]
        out.append(d)
    return out


def subset_control(XR: np.ndarray, XT: np.ndarray, ctrl: Sequence[np.ndarray]) -> dict:
    """被检版本 T 与 n 次同条数对照 C_d（同形状，未定义处为 NaN）在同一组行上比较。

    对每次抽取 d：只用 C_d 全行有定义的任务，算 g(R, T) 与 g(R, C_d)，g ∈ {榜单翻转、任务级翻转、
    任务级 tie、SD_shift}；报各 g 在对照下的均值与 2.5 / 97.5 百分位（抽取分布，不是 CI），
    以及 frac_ge = 对照 ≥ 被检的抽取占比（被检若只是"条数少"所致，frac_ge 应不小）。出处：本文。
    """
    XR, XT = np.asarray(XR, float), np.asarray(XT, float)
    rec = {k: ([], []) for k in ("flip_lb", "flip_task", "tie_task", "sd")}
    n_rows = []
    for C in ctrl:
        C = np.asarray(C, float)
        ok = ~np.isnan(C).any(axis=1)
        if ok.sum() < 2:
            continue
        R_, T_, C_ = XR[ok], XT[ok], C[ok]
        n_rows.append(int(ok.sum()))
        for k, f in (("flip_lb", lambda A: F.flip_stats(pair_margins(model_scores(A)), pair_margins(model_scores(R_))).get("flip", np.nan)),
                     ("flip_task", lambda A: task_pair_flip(R_, A).get("flip", np.nan)),
                     ("tie_task", lambda A: task_pair_flip(R_, A).get("tie", np.nan)),
                     ("sd", lambda A: shift_sd(R_, A))):
            rec[k][0].append(f(T_))
            rec[k][1].append(f(C_))
    out = {"n_draw": len(n_rows), "n_tasks_median": float(np.median(n_rows)) if n_rows else float("nan")}
    for k, (t, c) in rec.items():
        t, c = np.asarray(t, float), np.asarray(c, float)
        out[k] = {"test": float(np.mean(t)) if t.size else float("nan"),
                  "ctrl_mean": float(np.mean(c)) if c.size else float("nan"),
                  "ctrl_q": [float(x) for x in np.percentile(c, [2.5, 97.5])] if c.size else [float("nan")] * 2,
                  "frac_ge": float(np.mean(c >= t - 1e-12)) if c.size else float("nan")}
    return out


# ================================================================ 人类锚点
def anchor_gap(d_h: Sequence[float], d_j: Sequence[float], clusters: Sequence, *, b: int = 2000, rng=None) -> dict:
    """人类锚点的配对差：judge 与人对同一批判据配对的强弱差之差。

        gap = mean_i (d_j,i − d_h,i)，d = credit(strong 回答) − credit(weak 回答)

    95% CI：按任务簇 bootstrap（`stats.bootstrap_mean_ci`）。另报 d_h = 0 的占比、以及只在 d_h ≠ 0 的配对上
    的逐对同号率（"同号率"大部分来自两边都为 0，不宜作主指标，F3.2 评审 I8）。出处：本文。
    """
    dh, dj = np.asarray(d_h, float), np.asarray(d_j, float)
    if dh.size == 0:
        return {"n": 0}
    nz = dh != 0
    return {"n": int(dh.size), "n_task": len(set(clusters)),
            "human": float(dh.mean()), "judge": float(dj.mean()),
            "gap": {"est": float((dj - dh).mean()),
                    "ci": list(S.bootstrap_mean_ci(dj - dh, list(clusters), b=b, rng=rng))},
            "frac_dh_zero": float((~nz).mean()),
            "sign_agree_dh_nonzero": float(np.mean(np.sign(dj[nz]) == np.sign(dh[nz]))) if nz.any() else None}


# ================================================================ 人类锚点（旧口径，保留）
def sign_agree(a: Optional[float], b: Optional[float]) -> Optional[bool]:
    """两个分差是否同向：sign(a) = sign(b) 且二者都非 0。任一为 None / 0 → None（不可比）。"""
    if a is None or b is None or a == 0 or b == 0 or np.isnan(a) or np.isnan(b):
        return None
    return bool(np.sign(a) == np.sign(b))


# ================================================================ 读判定
def load_verdicts_by_sample(path, *, on_error: str = "skip") -> dict[int, dict[str, str]]:
    """runner 的 results.jsonl → `{sample_idx: {item_id: verdict}}`，只留 status == ok。

    同一缓存键多条时后写覆盖（redo 语义，`io.latest_by_key`）。k = 2 的臂里同一 item 有
    sample 0 / 1 两条，必须分开读（`io.load_judge_verdicts` 按 item_id 折叠，会丢一遍）。
    """
    recs = latest_by_key(iter_jsonl(path, on_error=on_error), key="key")
    out: dict = {}
    for r in recs.values():
        if r.get("status") != "ok" or r.get("verdict") is None:
            continue
        out.setdefault(int(r["sample_idx"]), {})[r["item_id"]] = r["verdict"]
    return out


# ================================================================ 人类锚点的排名对比（F3.7）
# 撰写者：develop agent（G11–G16 人类锚点）　时间：2026-10-20 20:50
def item_credit_from_votes(votes: Sequence[str], polarity: str, *, mode: str = "majority") -> Optional[float]:
    """一道判定项（回答 × 判据）上 5 名标注员的票 → 人类侧 credit ∈ [0, 1]（**本文**）。

        mode="majority"（主口径）  credit(majority_vote(votes), polarity)，平票 → CANNOT_ASSESS → 0（ca=zero，
                                    = 48 / 108 人类锚点的"终标"口径，`labels.majority_vote(tie="sentinel")`）
        mode="share"（敏感性）     mean_k credit(vote_k, polarity)（票数占比；CA 票记 0）

    `votes` 中英文标签皆可（`labels.credit` 内部归一）。空票 → None（缺失即未定义，同 `formulas.rubric_score`）。
    """
    from lib import labels as LB
    if not votes:
        return None
    if mode == "majority":
        return LB.credit(LB.majority_vote([LB.ZH2V.get(v, v) for v in votes]), polarity)
    if mode == "share":
        return float(np.mean([LB.credit(v, polarity) for v in votes]))
    raise ValueError(f"mode 只能是 majority/share，得到 {mode!r}")


def max_rank_shift(s_a: Sequence[float], s_b: Sequence[float]) -> float:
    """两个得分向量下的最大名次移动 max_m |rank_a(m) − rank_b(m)|（名次见 `ranks`，并列取平均名次）。**本文**。"""
    a, b = np.asarray(s_a, float), np.asarray(s_b, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("max_rank_shift 需要等长、非空的得分向量")
    return float(np.max(np.abs(ranks(a) - ranks(b))))


def rank_shift_point(XA: np.ndarray, XB: np.ndarray, idx: Optional[np.ndarray] = None) -> dict:
    """同一组任务 × 模型上，版本 A → 版本 B 的排名变化（点值；`idx` = 任务重抽下标）。**本文**（组合已有公式）。

        tau      Kendall τ-b(S(A), S(B))，S = `model_scores`
        flip     榜单级两两胜负翻转率（`leaderboard_flip` 口径，分母 = A 里有胜负的对）
        sd       得分平移的跨模型 SD（`shift_sd`）
        maxshift 最大名次移动（`max_rank_shift`）
        dmean    整体得分平移 mean_m [S_m(B) − S_m(A)]（不影响排名的那部分）
        dscore   逐模型得分差 S(B) − S(A)
    """
    sa, sb = model_scores(XA, idx), model_scores(XB, idx)
    fl = F.flip_stats(pair_margins(sb), pair_margins(sa))
    return {"tau": _score_tau(sa, sb), "flip": fl.get("flip", float("nan")),
            "sd": shift_sd(XA, XB, idx), "maxshift": max_rank_shift(sa, sb), "dmean": float(np.mean(sb - sa)),
            "dscore": sb - sa}


def anchor_rank_shift(XH_a: np.ndarray, XH_b: np.ndarray, XJ_a: np.ndarray, XJ_b: np.ndarray, *,
                      b: int = 2000, rng=None) -> dict:
    """人类锚点：同一组任务、同一组模型上，人与 judge 各自的 A → B 排名变化，及二者之差（**本文**）。

        对 X ∈ {人 H, judge J}：g_X = `rank_shift_point`(X_a, X_b)，g ∈ {tau, flip, sd, maxshift, dmean, dscore}
        差值 Δg = g_H − g_J（dscore 逐模型相减）

    四个矩阵行（任务）、列（模型）必须对齐。95% CI：任务簇 bootstrap，**同一组下标同时作用于人与 judge 的四个矩阵**
    （配对重抽，B = b），百分位法；τ 在重抽中未定义（全并列）时按 NaN 忽略。点估计用全部任务。
    返回 {"n_tasks", "human": {g: {est, ci}}, "judge": {…}, "diff": {…}}，dscore 的 est / ci 为逐模型列表。
    """
    mats = [np.asarray(x, float) for x in (XH_a, XH_b, XJ_a, XJ_b)]
    if len({m.shape for m in mats}) != 1:
        raise ValueError(f"四个矩阵形状必须一致：{[m.shape for m in mats]}")
    n = mats[0].shape[0]
    if n < 2:
        raise ValueError("anchor_rank_shift 至少需要 2 个任务")
    rng = np.random.default_rng() if rng is None else rng
    keys = ("tau", "flip", "sd", "maxshift", "dmean", "dscore")

    def both(idx):
        h, j = rank_shift_point(mats[0], mats[1], idx), rank_shift_point(mats[2], mats[3], idx)
        return h, j, {k: h[k] - j[k] for k in keys}

    obs = both(None)
    draws = [both(rng.integers(0, n, n)) for _ in range(b)]
    out = {"n_tasks": n}
    for s, name in enumerate(("human", "judge", "diff")):
        blk = {}
        for k in keys:
            if k == "dscore":
                arr = np.array([d[s][k] for d in draws], float)
                blk[k] = {"est": [float(x) for x in obs[s][k]],
                          "ci": [list(S.percentile_ci(arr[:, i])) for i in range(arr.shape[1])]}
            else:
                blk[k] = {"est": float(obs[s][k]), "ci": list(S.percentile_ci([d[s][k] for d in draws]))}
        out[name] = blk
    return out


def rank_agreement(XA: np.ndarray, XB: np.ndarray, *, b: int = 2000, rng=None) -> dict:
    """同一组任务 × 模型上，两个评分来源（如人 vs judge，同一判据版本）给出的模型排名一致性（**标准**统计量）。

        tau = Kendall τ-b(S(A), S(B))；rho = Spearman ρ(S(A), S(B))（`audit.spearman`，平票取平均秩）
        dmean = mean_m [S_m(B) − S_m(A)]（整体得分差，B − A）

    95% CI：任务簇 bootstrap（两矩阵同行重抽），百分位法；未定义的重抽值忽略。
    """
    from lib import audit as A
    XA, XB = np.asarray(XA, float), np.asarray(XB, float)
    if XA.shape != XB.shape or XA.shape[0] < 2:
        raise ValueError("rank_agreement 需要形状一致、至少 2 个任务的矩阵")
    n = XA.shape[0]
    rng = np.random.default_rng() if rng is None else rng

    def st(idx):
        sa, sb = model_scores(XA, idx), model_scores(XB, idx)
        ra, rb = _rank_values(sa), _rank_values(sb)
        return kendall_tau(ra, rb), A.spearman(ra, rb), float(np.mean(sb - sa))

    o = st(None)
    d = np.array([st(rng.integers(0, n, n)) for _ in range(b)], float)
    return {"n_tasks": n, **{k: {"est": float(o[i]), "ci": list(S.percentile_ci(d[:, i]))}
                             for i, k in enumerate(("tau", "rho", "dmean"))}}


def rank_shift_perm(XA: np.ndarray, XB: np.ndarray, *, n_perm: int = 2000, rng=None) -> dict:
    """版本 A → B 的排名变化是否超出"两版本可交换"的零分布（任务内交换置换检验，**本文**；做法同 `excess_flip`）。

        H0：每个任务上 (A_t, B_t) 可交换（版本对模型间的相对得分无系统作用）。
        以 1/2 概率逐任务互换 A、B 两行，重算 g*；单侧 p = `perm_p`(#{g* 不比观测更"变"}, n_perm)：
            tau      #{τ* ≤ τ_obs}（τ 越小越乱）
            flip/sd/maxshift  #{g* ≥ g_obs}

    任务内对全部模型加同一常数（如两组标注员的整体松紧差）不改变 S 的排序与跨模型 SD，故 H0 只关心
    "版本 × 模型"交互；但它要求同一任务两版本的其余噪声对称，样本小时只作参考。
    """
    XA, XB = np.asarray(XA, float), np.asarray(XB, float)
    if XA.shape != XB.shape or XA.shape[0] < 2:
        raise ValueError("rank_shift_perm 需要形状一致、至少 2 个任务的矩阵")
    rng = np.random.default_rng() if rng is None else rng
    n = XA.shape[0]
    obs = rank_shift_point(XA, XB)
    keys = ("tau", "flip", "sd", "maxshift")
    ge = dict.fromkeys(keys, 0)
    for _ in range(n_perm):
        sw = (rng.random(n) < 0.5)[:, None]
        g = rank_shift_point(np.where(sw, XB, XA), np.where(sw, XA, XB))
        ge["tau"] += int(g["tau"] <= obs["tau"] + 1e-12)
        for k in keys[1:]:
            ge[k] += int(g[k] >= obs[k] - 1e-12)
    return {"n_tasks": n, "n_perm": n_perm, **{k: {"obs": float(obs[k]), "n_ge": ge[k], "p": perm_p(ge[k], n_perm)}
                                               for k in keys}}
