"""通用估计量：bootstrap、Kish n_eff、Cohen κ、Krippendorff α、Kendall τ、TV、条件错误率。

撰写者：develop agent　时间：2026-09-10 18:28

**bootstrap 不提供"统一版本"**：原脚本里有 7 种实现，簇的定义（task / family / 无）、
簇的枚举顺序（字典序 / 首次出现序）、分位数约定（线性插值 / 排序取下标）、B 与种子
全都不一样，随便统一就分不清是修了 bug 还是引了 bug。本模块把这些差异做成显式参数，
默认值复现 48/37/36 那一支。详见 `DIVERGENCE.md` 第 1 组。

RNG 一律由调用方传入。lib 不设隐含默认种子 —— 隐含种子是"看不见的暗参数"。
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Callable, Iterable, List, Optional, Sequence

import numpy as np

QUANTILES = (2.5, 97.5)          # 95% CI，全项目统一


# ---------------------------------------------------------------- 簇的构造
def build_clusters(keys: Sequence, *, order: str = "first_seen") -> List[np.ndarray]:
    """`keys[i]` = 第 i 行所属的簇标签 → 每簇一个行索引数组。

    `order` 决定簇列表的枚举顺序，**这会改变 CI 的具体数值**：
        "first_seen"（默认，= 47_attribution.build_clusters 的 defaultdict 行为）
        "sorted"    （= 37 / 36 / 48 的 `np.unique`，字典序）
    `Generator.choice(arr, n)` 在 `replace=True, p=None` 下等价于
    `arr[Generator.integers(0, len(arr), n)]`，两者消耗 RNG 相同；
    但簇列表顺序不同 → 同一串随机整数选中的簇不同 → CI 不同。这是最容易被忽略的一处。
    """
    if order not in ("first_seen", "sorted"):
        raise ValueError(f"order 只能是 first_seen/sorted，得到 {order!r}")
    d: dict = defaultdict(list)
    for i, k in enumerate(keys):
        d[k].append(i)
    names = list(d) if order == "first_seen" else sorted(d)
    return [np.array(d[k]) for k in names]


def _percentile(vals: np.ndarray, nan_policy: str) -> tuple:
    if nan_policy not in ("propagate", "omit", "drop"):
        raise ValueError(f"nan_policy 只能是 propagate/omit/drop，得到 {nan_policy!r}")
    if nan_policy == "drop":                 # 34_neff_panel / 43：先丢 NaN 再取分位数
        vals = vals[~np.isnan(vals)]
        if vals.size == 0:
            return float("nan"), float("nan")
    fn = np.nanpercentile if nan_policy == "omit" else np.percentile
    lo, hi = fn(vals, list(QUANTILES))
    return float(lo), float(hi)


# ------------------------------------------------------------- bootstrap
def bootstrap_mean_ci(vals, clusters: Optional[Sequence] = None, *,
                      b: int = 2000, rng=None, cluster_order: str = "sorted",
                      nan_policy: str = "propagate") -> tuple:
    """均值的 bootstrap 95% CI。默认参数复现 `48_rank_flip.boot_ci` / `37.boot` / 36 内联。

    `clusters=None` → 直接重抽行（48 的无簇分支）；
    `clusters` 给行级簇标签序列 → cluster bootstrap（重抽簇，簇内整取）。
    `cluster_order="sorted"` 对应 37/36/48（`np.unique`）；`"first_seen"` 对应 47 的簇顺序。
    空输入返回 `(nan, nan)`（与 48/37 一致）。
    """
    a = np.asarray(vals, dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng() if rng is None else rng
    if clusters is None:
        idx = rng.integers(0, a.size, (b, a.size))
        bs = a[idx].mean(axis=1)
    else:
        cl = build_clusters(clusters, order=cluster_order)
        n = len(cl)
        bs = np.empty(b)
        for t in range(b):
            pick = rng.integers(0, n, n)
            bs[t] = a[np.concatenate([cl[j] for j in pick])].mean()
    return _percentile(bs, nan_policy)


def bootstrap_stat_ci(clusters: Sequence[np.ndarray], stat: Callable[[np.ndarray], float],
                      *, b: int = 2000, rng=None, nan_policy: str = "omit") -> tuple:
    """任意统计量的 cluster bootstrap 95% CI。复现 `47_attribution.cluster_boot`。

    `clusters` 是**已构造好的簇索引数组列表**（调用方用 `build_clusters(..., order="first_seen")` 得到），
    `stat(idx)` 接收拼接后的行索引数组、返回标量；允许返回 NaN（默认 `nan_policy="omit"`
    → `np.nanpercentile`，与 47 一致）。
    """
    rng = np.random.default_rng() if rng is None else rng
    n = len(clusters)
    if n == 0:
        return float("nan"), float("nan")
    vals = np.empty(b)
    for t in range(b):
        pick = rng.integers(0, n, n)
        vals[t] = stat(np.concatenate([clusters[j] for j in pick]))
    return _percentile(vals, nan_policy)


def bootstrap_ci_py(items: Sequence, fn: Callable[[Sequence], Any], *,
                    n_boot: int = 1000, rng: Optional[random.Random] = None,
                    quantile: str = "index", drop_none: bool = False) -> tuple:
    """纯 python `random` 的 bootstrap，复现 `G1.boot_ci`（默认）与 `43.alpha_ci`。

    `quantile="index"`（默认）= 排序后取整数下标 `vals[int(0.025*N)]` / `vals[int(0.975*N)]`，
    **无插值**，与 `np.percentile` 系统性不同 —— 这是 G1 与 43 的原口径，必须保留。
    `quantile="interp"` 改用 `np.percentile`。
    `drop_none=True`（= 43，α 可能返回 None）先丢掉 None 再取分位数，**分母随之变小**：
    G1 用 `N_BOOT` 当分母，43 用 `len(vals)`，两者在无 None 时相同。
    """
    if quantile not in ("index", "interp"):
        raise ValueError(f"quantile 只能是 index/interp，得到 {quantile!r}")
    if not items:
        return float("nan"), float("nan")
    rng = random.Random() if rng is None else rng
    n = len(items)
    vals: List[Any] = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        v = fn(sample)
        if drop_none and v is None:
            continue
        vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    if quantile == "interp":
        return _percentile(np.asarray(vals, dtype=float), "propagate")
    vals.sort()
    denom = len(vals) if drop_none else n_boot
    return vals[int(0.025 * denom)], vals[int(0.975 * denom)]


# --------------------------------------------------- 面板一致性与有效票数
def kish_neff(k: int, phi_bar: float) -> float:
    """Kish 有效样本量 `n_eff = k / (1 + (k-1) * phē)`。

    出处：复现 arXiv:2605.29800《Nine Judges, Two Effective Votes》的 Kish 公式，
    用法见 `34_neff_panel.py` docstring。k = judge 数，phē = 全部 C(k,2) 对
    pairwise phi 的均值（二元向量的 phi 即 Pearson r）。
    分母为 0（`phē == -1/(k-1)`）时返回 `inf`（原实现在 numpy 标量下同此，见 DIVERGENCE 裁决项 D1）。
    """
    den = 1.0 + (k - 1) * float(phi_bar)
    if den == 0.0:
        return float("inf")
    return k / den


def pairwise_phi(E: np.ndarray) -> tuple:
    """`E`: (k, n) 二元错误矩阵 → `(phē, 全部 pair 的 phi 列表)`。复现 `34.phi_bar`。

    某 judge 全对/全错（std == 0）时 phi 无定义，该 pair **跳过**；
    所有 pair 都跳过则 phē = NaN。
    """
    vals: List[float] = []
    for a, b in combinations(range(E.shape[0]), 2):
        x, y = E[a].astype(float), E[b].astype(float)
        if x.std() == 0 or y.std() == 0:
            continue
        vals.append(float(np.corrcoef(x, y)[0, 1]))
    return (float(np.mean(vals)) if vals else float("nan")), vals


def eigen_neff(E: np.ndarray) -> Optional[float]:
    """特征值法有效票数 `k / λ_max`（可交换性检查）。复现 `34.eigen_neff`。

    只保留 std > 0 的 judge；剩不足 2 个返回 `None`。
    """
    keep = [i for i in range(E.shape[0]) if E[i].std() > 0]
    if len(keep) < 2:
        return None
    C = np.corrcoef(E[keep].astype(float))
    return len(keep) / float(np.max(np.linalg.eigvalsh(C)))


# ------------------------------------------------------------ 一致性系数
def cohen_kappa(pairs: Sequence[tuple]) -> float:
    """Cohen κ（两评分者、名义尺度）。复现 `G1.kappa`。

        κ = (p_o − p_e) / (1 − p_e)
        p_o = 观测一致率；p_e = Σ_c P₁(c)·P₂(c)（各自边际分布的乘积和）

    `pairs` = `[(rater1_label, rater2_label), ...]`。空输入或 `p_e == 1` 返回 NaN。
    """
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    pe = sum(c1[c] * c2[c] for c in set(c1) | set(c2)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def krippendorff_alpha_nominal(units: Sequence[Sequence[str]]) -> Optional[float]:
    """Krippendorff α（名义尺度，允许每单元评分者数不同）。复现 `33` / `43` 的 `alpha_nominal`。

        α = 1 − D_o / D_e
    `units` = 每个单元（题）的标签列表。评分者数 < 2 的单元跳过；
    无可用单元、有效标注总数 < 2、或 D_e == 0 时返回 `None`。
    """
    o: dict = defaultdict(float)
    for labels in units:
        m = len(labels)
        if m < 2:
            continue
        cnt = Counter(labels)
        for c, nc in cnt.items():
            o[(c, c)] += nc * (nc - 1) / (m - 1)
            for k, nk in cnt.items():
                if c != k:
                    o[(c, k)] += nc * nk / (m - 1)
    if not o:
        return None
    cats = sorted({c for c, _ in o})
    n_c = {c: sum(o[(c, k)] for k in cats) for c in cats}
    n = sum(n_c.values())
    if n < 2:
        return None
    do = sum(v for (c, k), v in o.items() if c != k)
    de = sum(n_c[c] * n_c[k] / (n - 1) for c in cats for k in cats if c != k)
    return None if de == 0 else 1 - do / de


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall τ-b（`scipy.stats.kendalltau` 的薄包装，`nan_policy="omit"`）。

    长度 < 2 直接返回 NaN（scipy 在此会发 warning 并返回 NaN）。48 直接调 scipy，行为一致。
    """
    if len(x) < 2:
        return float("nan")
    from scipy.stats import kendalltau
    return float(kendalltau(x, y, nan_policy="omit").statistic)


# --------------------------------------------------------------- 分布距离
def tv_2class(p_met: float, q_met: float) -> float:
    """2 类标签空间上的 total variation 距离。复现 `47.tv_2class`。

        TV(p, q) = ½ Σ_c |p(c) − q(c)| = ½ (|Δp| + |Δp|) = |p_满足 − q_满足|
    """
    return abs(float(p_met) - float(q_met))


# ------------------------------------------------- 条件错误率 / 风险比 / 召回
def conditional_error_rates(correct: np.ndarray, mask: np.ndarray) -> dict:
    """按二元条件分层的错误率、差值与风险比。提自 `47.quadrants` 的内联实现。

    `correct` 布尔数组（judge 是否与人工多数票一致），`mask` 布尔数组（条件成立，
    47 里是"人类 5/5 全票一致"）。返回
        err_in    P(错 | mask)          —— 47 的 `err_given_consensus`
        err_out   P(错 | ~mask)         —— `err_given_dissent`
        diff      err_out − err_in
        rr        err_out / err_in（`err_in == 0` 时 NaN）
    任一侧为空时该侧记 NaN。
    """
    correct = np.asarray(correct, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    e_in = float(np.mean(~correct[mask])) if mask.sum() else float("nan")
    e_out = float(np.mean(~correct[~mask])) if (~mask).sum() else float("nan")
    rr = e_out / e_in if (e_in and e_in > 0) else float("nan")
    return {"err_in": e_in, "err_out": e_out, "diff": e_out - e_in, "rr": rr,
            "n_in": int(mask.sum()), "n_out": int((~mask).sum())}


def two_class_recall(pairs: Sequence[tuple], classes: Sequence[str]) -> dict:
    """逐类召回 `{类: P(判对 | 真值为该类)}`。空类记 NaN。提自 `G1` 与 `47.gradient`。"""
    out = {}
    for c in classes:
        sub = [(h, j) for h, j in pairs if h == c]
        out[c] = (sum(1 for h, j in sub if h == j) / len(sub)) if sub else float("nan")
    return out


def balanced_accuracy(pairs: Sequence[tuple], classes: Sequence[str],
                      *, nan_policy: str = "propagate") -> float:
    """balanced accuracy = 两类召回的算术平均。

    `nan_policy="propagate"`（默认，= G1）某类为空时结果为 NaN；
    `nan_policy="omit"`（= 47 的 `np.nanmean`）忽略空类。**两者在缺档时结论不同**，
    47 之所以用 nanmean 是因为它按共识分档切片后某档可能只有一类。
    """
    rec = two_class_recall(pairs, classes)
    v = np.array([rec[c] for c in classes], dtype=float)
    if nan_policy == "omit":
        return float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")
    return float(np.mean(v))


def accuracy(pairs: Sequence[tuple]) -> float:
    """一致率（= judge 判定等于人工终标的比例）。空输入返回 NaN。"""
    if not pairs:
        return float("nan")
    return sum(1 for h, j in pairs if h == j) / len(pairs)


def discordance(vs: Sequence[str]) -> Optional[float]:
    """一组重复判定的两两不一致率。复现 `37.disc`。长度 < 2 返回 `None`。

        disc(v) = |{(a,b): a<b, v_a ≠ v_b}| / C(m,2)
    """
    if len(vs) < 2:
        return None
    pairs = list(combinations(range(len(vs)), 2))
    return sum(1 for a, b in pairs if vs[a] != vs[b]) / len(pairs)


def cross_discordance(va: Sequence[str], vb: Sequence[str]) -> Optional[float]:
    """两组判定之间的全配对不一致率。复现 `37.cross`。任一组为空返回 `None`。

        cross(a,b) = |{(i,j): a_i ≠ b_j}| / (|a|·|b|)
    """
    if not va or not vb:
        return None
    return sum(1 for x in va for y in vb if x != y) / (len(va) * len(vb))


# ------------------------------- 复现 Huynh et al. 2026（arXiv:2605.06283）的 CI 口径
def huynh_diff_ci(units: Sequence, diff_fn: Callable[[Sequence], float], *,
                  n_boot: int = 1000, n_conditions: int = 2,
                  rng: Optional[random.Random] = None) -> tuple:
    """两条件之差的 bootstrap CI，**严格按 2605.06283 §4.3 的分位数下标约定**。

        重抽 `n_boot=1000` 次 → 每次算两条件之差 → 排序
        n_conditions=2：CI = (第 25 个, 第 975 个)                    ← 1-based
        n_conditions=3：Bonferroni → CI = ((第 8+第 9)/2, (第 991+第 992)/2)
        0 落在区间外 ⇒ 两条件显著不同

    符号：`units` 为重抽单元（论文未明说重抽什么，本项目取**item 级**并在笔记里留痕）；
    `diff_fn(sample) -> float` 在一份重抽样本上算两条件的差值。

    出处：复现 arXiv:2605.06283 §4.3 —— "calculated using bootstrapping with 1000
    samples. The difference between two conditions is calculated, and the 95%
    confidence interval is determined by sampling the 25th and 975th sorted values.
    For comparisons involving three conditions, the confidence interval is adjusted
    using Bonferroni correction, with the interval bounds set as the average of the
    8th and 9th values and the average of the 991st and 992nd values."
    一手原文见 `Project/survey/pdfs/_txt/2605.06283_raw.txt`。

    **注意与本项目既有 bootstrap 的差别**：`bootstrap_ci_py` 用 `int(0.025*N)`
    （0-based 第 25 个 = 1-based 第 26 个），与本函数的 1-based 第 25 个**相差一位**。
    两者都保留，不要互相替换 —— 复现他人结果时必须用他人的下标。
    """
    if n_conditions not in (2, 3):
        raise ValueError(f"论文只给了 2/3 条件的口径，收到 {n_conditions}")
    if not units:
        return float("nan"), float("nan")
    rng = random.Random() if rng is None else rng
    n = len(units)
    vals: List[float] = []
    for _ in range(n_boot):
        sample = [units[rng.randrange(n)] for _ in range(n)]
        v = diff_fn(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(float(v))
    if len(vals) < n_boot:                      # 有重抽样本算不出差值 → 如实告知
        if not vals:
            return float("nan"), float("nan")
    vals.sort()
    m = len(vals)
    if n_conditions == 2:
        lo, hi = vals[_idx(25, m)], vals[_idx(975, m)]
    else:
        lo = (vals[_idx(8, m)] + vals[_idx(9, m)]) / 2
        hi = (vals[_idx(991, m)] + vals[_idx(992, m)]) / 2
    return lo, hi


# ------------------------------- 复现 Weng et al. 2026（arXiv:2605.06161）的 CI 口径
def bca_ci_clustered(units: Sequence, stat_fn: Callable[[Sequence], Optional[float]], *,
                     n_boot: int = 10000, alpha: float = 0.05,
                     rng: Optional[random.Random] = None) -> tuple:
    """item 级 cluster BCa bootstrap 区间，复现 2605.06161 §3.4。

    符号：`units` = 重抽单元（本项目取 **item**，同一 item 的多个改写条件不独立）；
    `stat_fn(sample) -> float | None` 在一份重抽样本上算统计量（如 Δflip）。
    返回 `(lo, hi)` 为 `1-alpha` 的双侧区间。

    BCa（bias-corrected and accelerated，Efron 1987）在朴素 percentile 之上做两处校正：

        z0 = Φ⁻¹( #{θ*_b < θ̂} / B )                     ← 偏差校正，重抽分布不以 θ̂ 居中时非 0
        a  = Σ U_i³ / (6 · (Σ U_i²)^{3/2})，U_i = θ̂_(−i) − mean(θ̂_(−·))
                                                          ← 加速度，用 jackknife 逐个删 unit 估
        α₁ = Φ( z0 + (z0+z_α)   / (1 − a(z0+z_α))   )
        α₂ = Φ( z0 + (z0+z_1−α) / (1 − a(z0+z_1−α)) )
        CI = (第 α₁ 分位, 第 α₂ 分位) of θ*

    `a = z0 = 0` 时退化为 percentile 区间。分位数取**排序后整数下标**（不插值），与本模块
    `bootstrap_ci_py(quantile="index")` 一致；下标夹在 [0, m-1] 内。

    出处：复现 arXiv:2605.06161 §3.4 —— 论文只写"item 级 cluster BCa bootstrap、
    10,000 次重抽"，未给 jackknife 的实现细节，本函数按 Efron 标准做法（逐个删 unit）实现，
    这是本项目的一处自由度，须在笔记里留痕。

    **与 `huynh_diff_ci` 的关系**：两者都是"重抽 item 求差值的 CI"，但分位数口径完全不同
    （Huynh 是写死的 1-based 第 25/975 个 + Bonferroni，无 BCa 校正）。**不要互相替换**：
    复现谁的结论就用谁的尺子。
    """
    if not units:
        return float("nan"), float("nan")
    rng = random.Random() if rng is None else rng
    n = len(units)
    theta_hat = stat_fn(list(units))
    if theta_hat is None or (isinstance(theta_hat, float) and math.isnan(theta_hat)):
        return float("nan"), float("nan")
    theta_hat = float(theta_hat)

    vals: List[float] = []
    for _ in range(n_boot):
        sample = [units[rng.randrange(n)] for _ in range(n)]
        v = stat_fn(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(float(v))
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    m = len(vals)

    # z0：重抽分布里严格小于点估计的比例（全小于/全大于时该比例为 0/1，Φ⁻¹ 发散，
    # 故夹到 (0,1) 内的最近可用分位，等价于"校正量取到该样本量下的上限"）
    frac = sum(1 for v in vals if v < theta_hat) / m
    frac = min(max(frac, 1.0 / m), 1.0 - 1.0 / m)
    z0 = _norm_ppf(frac)

    # a：jackknife 加速度。逐个删 unit（n 次 stat_fn 调用，故 stat_fn 应是纯计算）
    jk = [stat_fn([u for j, u in enumerate(units) if j != i]) for i in range(n)]
    jk = [float(v) for v in jk
          if v is not None and not (isinstance(v, float) and math.isnan(v))]
    a = 0.0
    if len(jk) >= 2:
        bar = sum(jk) / len(jk)
        u = [bar - v for v in jk]          # U_i = θ̂_(−·) − θ̂_(−i)，符号与 Efron 一致
        s2 = sum(x * x for x in u)
        if s2 > 0:
            a = sum(x ** 3 for x in u) / (6.0 * s2 ** 1.5)

    def adj(p: float) -> int:
        z = _norm_ppf(p)
        denom = 1.0 - a * (z0 + z)
        q = _norm_cdf(z0 + (z0 + z) / denom) if denom != 0 else p
        return min(m - 1, max(0, int(q * m)))

    return vals[adj(alpha / 2)], vals[adj(1 - alpha / 2)]


def _norm_cdf(z: float) -> float:
    """标准正态 CDF（用 erf，避免为一个数值函数引入 scipy 依赖）。"""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """标准正态分位数。Acklam 有理逼近（|误差| < 1.15e-9），足够 BCa 用。"""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p 必须在 (0,1) 内，收到 {p}")
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q, r = p - 0.5, (p - 0.5) ** 2
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def _idx(one_based: int, m: int, *, n_ref: int = 1000) -> int:
    """把论文按 1000 次重抽写死的 1-based 下标映射到实际长度 m 的 0-based 下标。

    m == n_ref（正常情况）时就是 `one_based - 1`；有重抽样本被丢弃时按比例缩放，
    并夹在 [0, m-1] 内 —— 这样"第 25 个"的语义在样本量变化时仍是同一分位。
    """
    if m == n_ref:
        return one_based - 1
    return min(m - 1, max(0, round(one_based / n_ref * m) - 1))


# ------------------------------------------------------------------ 分层抽样的名额分配
def alloc_largest_remainder(counts: Dict[Any, int], n: int) -> Dict[Any, int]:
    """按各层库存比例把 `n` 个名额分到各层，最大余数法；保证总数恰为 `n` 且各层不超库存。

    `counts` = `{层标签: 该层可用条数}`。层的遍历顺序影响并列时谁先拿到名额，因此这里
    **先按余数降序、同余数按标签升序**排序，使结果与字典插入顺序无关（可复现）。
    总库存 < `n` 时返回全部库存（不报错 —— 抽样脚本要能在小数据集上跑通）。

    **与 `72_gen_top2_rewrites.py` 里的 `_alloc` 是同一算法**，那份没有并入本函数：
    复现Top2 的 500 条样本已经按它抽好并落盘，改动实现会改变已发表的样本，
    所以留在原处冻结、只在这里给新脚本用。
    """
    tot = sum(counts.values())
    if tot <= n:
        return dict(counts)
    base = {k: min(counts[k], int(n * counts[k] / tot)) for k in counts}
    rem = sorted(counts, key=lambda k: (-(n * counts[k] / tot - base[k]), str(k)))
    i = 0
    while sum(base.values()) < n and i < len(rem) * 100:
        k = rem[i % len(rem)]
        if base[k] < counts[k]:
            base[k] += 1
        i += 1
    return base



def joint_cluster_bootstrap(tables: dict, stats: dict, *, b: int = 2000, rng=None, universe=None) -> dict:
    """多张表、多个统计量在**同一组簇重抽**上联合 bootstrap，返回每个统计量的 b 个重抽值。

    撰写者：develop agent（主 session 派发）　时间：2026-10-10 16:10
    `tables`：{表名: 逐行簇标签序列}；各表的簇标签取并集后按字典序排成簇全集（= `build_clusters(order="sorted")`）。
    `stats`：{统计量名: (表名, fn)}，`fn(idx)` 接收该表拼接后的行下标、返回标量（可为 NaN）。
    每次重抽 `pick = rng.integers(0, n, n)`（n = 簇全集大小，与 `bootstrap_stat_ci` 的随机数消耗相同），
    同一个 pick 同时作用于所有表：两统计量之差的分位数即联合 CI（同一 task 的行在各表一起进出）。
    `fn` 也可返回定长向量（如逐 judge 的统计量），此时返回 (b, k) 数组。
    只有一张表且其簇全集即自身时，与同种子的 `bootstrap_stat_ci` 逐次相同。

    `universe`（2026-10-19 数学家复审 n8 加，develop agent（数学家复审复算））：显式给定簇全集（任意可排序序列，内部 sorted
    去重），须包含各表出现的全部簇标签，否则 `ValueError`。**缺省 None 时簇全集 = 各表簇标签的并集**——同一统计量的重抽
    因而依赖“同时传进来的其他表”覆盖了哪些簇：并集多一个簇，n 就变，同一串随机数选中的簇全变，CI 随之变（Monte Carlo 量级）。
    121（并集 239 个 task）与 133（多了 126 的记录表，并集 240 个）同 B、同种子、同函数给出不同区间即此原因。
    需要“同一统计量、同一 B 与种子 ⇒ 同一区间、与其他表无关”时传固定全集（如 data/items.jsonl 的 240 个 task）；
    不在任何表里的簇被抽中时只是不贡献行。缺省行为不变，已发表数字可原样复现。
    """
    rng = np.random.default_rng() if rng is None else rng
    universe, rows = _joint_rows(tables, universe)
    n = len(universe)
    out = {s: [] for s in stats}
    for t in range(b):
        pick = rng.integers(0, n, n)
        idx = {name: np.concatenate([rl[j] for j in pick]) for name, rl in rows.items()}
        for s, (tb, fn) in stats.items():
            out[s].append(fn(idx[tb]))
    return {s: np.asarray(v, float) for s, v in out.items()}


def _joint_rows(tables: dict, universe) -> tuple:
    """`joint_cluster_bootstrap` 的簇全集与逐表“簇 → 行下标”列表（两函数共用，保证同一组重抽）。"""
    seen = set().union(*(set(v) for v in tables.values()))
    if universe is None:
        universe = sorted(seen)
    else:
        universe = sorted(set(universe))
        miss = seen - set(universe)
        if miss:
            raise ValueError(f"universe 不含表中的 {len(miss)} 个簇标签，例：{sorted(miss)[:3]}")
    pos = {k: i for i, k in enumerate(universe)}
    rows = {}
    for name, keys in tables.items():
        lst = [[] for _ in universe]
        for r, k in enumerate(keys):
            lst[pos[k]].append(r)
        rows[name] = [np.array(x, dtype=int) for x in lst]
    return universe, rows


def joint_cluster_bootstrap_chunk(tables: dict, stats: dict, *, seed: int, start: int, stop: int, universe=None) -> dict:
    """`joint_cluster_bootstrap(..., rng=np.random.default_rng(seed))` 的第 [start, stop) 次重抽（**同一组重抽**，可分块、断点续跑、并行）。

    撰写者：develop agent（数学家第四轮复审复算）　时间：2026-10-20 16:20
    先按原顺序抽出并丢弃前 start 次的 pick（每次 `rng.integers(0, n, n)`），再算 [start, stop)：把各块按序拼接即与一次性调用逐次相同
    （单测 test_stats.py::test_joint_bootstrap_chunk_matches_full）。返回 {统计量: (stop − start, …) 数组}。"""
    if not 0 <= start <= stop:
        raise ValueError("须 0 ≤ start ≤ stop")
    rng = np.random.default_rng(seed)
    universe, rows = _joint_rows(tables, universe)
    n = len(universe)
    for _ in range(start):
        rng.integers(0, n, n)
    out = {s: [] for s in stats}
    for t in range(start, stop):
        pick = rng.integers(0, n, n)
        idx = {name: np.concatenate([rl[j] for j in pick]) for name, rl in rows.items()}
        for s, (tb, fn) in stats.items():
            out[s].append(fn(idx[tb]))
    return {s: np.asarray(v, float) for s, v in out.items()}


def percentile_ci(draws) -> tuple:
    """重抽值 → 95% 百分位 CI（NaN 忽略，同 `bootstrap_stat_ci` 的 `nan_policy="omit"`）。"""
    return _percentile(np.asarray(draws, float), "omit")


def bootstrap_p_two_sided(draws, null: float = 0.0) -> float:
    """bootstrap 重抽值 → 双侧 p（**标准**：百分位 bootstrap 的检验反演，Efron & Tibshirani 1993 §16.4；加一口径同 Phipson & Smyth 2010）。

    撰写者：develop agent（F3.5 判定提示稳健性分析）　时间：2026-10-16 14:05

        p = min(1, 2·min(1 + #{θ* ≤ null}, 1 + #{θ* ≥ null}) / (1 + B))

    与"95% 百分位 CI 是否含 null"一致：CI 不含 null ⇔ p < 0.05（取到边界时差一个加一）。用于 Holm 校正的输入，
    不替代 CI。NaN 重抽值忽略（B = 有效值个数）；有效值为 0 → NaN。
    """
    a = np.asarray(draws, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    lo, hi = int((a <= null).sum()), int((a >= null).sum())
    return float(min(1.0, 2 * (1 + min(lo, hi)) / (1 + a.size)))


# ------------------------------------------------- 多评分者一致性（G11–G16 人类锚点，F3.7）
# 撰写者：develop agent（G11–G16 人类锚点）　时间：2026-10-20 20:40
def fleiss_kappa(units: Sequence[Sequence[str]]) -> float:
    """Fleiss κ（多评分者、名义尺度、每单元评分者数相同）。**标准**：Fleiss (1971), Psychol. Bull. 76(5):378–382，式 (2)–(9)。

        n_ij = 单元 i 中判为类别 j 的评分者数，n = 每单元评分者数，N = 单元数
        P_i  = Σ_j n_ij (n_ij − 1) / (n (n − 1))          单元 i 的两两一致比例
        P̄    = mean_i P_i；p_j = Σ_i n_ij / (N n)；P̄_e = Σ_j p_j²
        κ    = (P̄ − P̄_e) / (1 − P̄_e)

    `units` = 每单元的标签列表。各单元评分者数必须相同且 ≥ 2（否则 `ValueError`；不等人数请用
    `krippendorff_alpha_nominal`）。空输入或 P̄_e = 1（全部同一类）返回 NaN。
    与 `panel.fleiss_icc` 的关系：二值标签时二者逐位相同（那边是 0/1 矩阵的写法，只作交叉核对）。
    """
    units = [list(u) for u in units]
    if not units:
        return float("nan")
    ns = {len(u) for u in units}
    if len(ns) != 1 or min(ns) < 2:
        raise ValueError(f"fleiss_kappa 要求各单元评分者数相同且 ≥ 2，得到 {sorted(ns)}")
    n = ns.pop()
    tot: Counter = Counter()
    p_i = []
    for u in units:
        c = Counter(u)
        tot.update(c)
        p_i.append(sum(v * (v - 1) for v in c.values()) / (n * (n - 1)))
    nn = len(units) * n
    pe = sum((v / nn) ** 2 for v in tot.values())
    if pe >= 1.0:
        return float("nan")
    return float((np.mean(p_i) - pe) / (1 - pe))


def pairwise_agreement(units: Sequence[Sequence[str]]) -> float:
    """两两一致率：每单元内全部无序评分者对里标签相同的比例，再在单元间等权平均。**标准**（= Fleiss 1971 的 P̄）。

        A = mean_i [ Σ_j n_ij (n_ij − 1) / (m_i (m_i − 1)) ]，m_i = 单元 i 的评分者数

    允许各单元人数不同（单元等权）；m_i < 2 的单元跳过；无可用单元返回 NaN。5 人全票 = 1，4:1 = 0.6，3:2 = 0.4。
    """
    vals = []
    for u in units:
        m = len(u)
        if m < 2:
            continue
        vals.append(sum(v * (v - 1) for v in Counter(u).values()) / (m * (m - 1)))
    return float(np.mean(vals)) if vals else float("nan")
