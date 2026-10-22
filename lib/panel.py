"""面板有效规模：把名义 judge 数换算成"相当于几份独立人类判定"。

出处
----
`onehot_panel` / `contrast_basis` / `participation_ratio` / `residual_gram` /
`panel_metrics` / `solve_human_equivalent` 六个函数**移植自作者自有前作**
Li, Yu & Li (2026)《How Many Humans Is a Judge Panel Worth?》的 `formulas.py`
（MIT；本地稿 EN0.5CH0.4；公开投票档与复现入口 github.com/Chao1208/32judges-votes，
论文快照 tag `v1.0-paper`）。**移植时未改变任何计算口径**，只做了三件事：
补中文 docstring、把退化情形的报错文字统一成本项目风格、加单测。
前作对应的公式编号：PR 为其式 (pr)、归一 Gram 为式 (residual_gram)、
`ν_MSE = J/E` 为式 (loss_human)、`γ_co` 为式 (consensus)、
`n_eff = k/[1+(k−1)φ̄]` 见其附录 protocol 一节。

`nu_mse_corrected` / `rho_bar_labels` / `effective_size` / `design_effect` /
`fleiss_icc` 五个是**本文新增**（前作用的是 ChaosNLI 的约 100 名标注员，
不需要有限样本校正，也不需要在"标注员只有 5 名且彼此相关"的场景下估 ρ̄）。

四个量各回答一个不同的问题，**不可互换**（前作 Table 1）：
  ν_H     残差 Gram 的 PR 匹配到独立人类抽样曲线 → 谱多样性相当于几份独立抽样
  ν_MSE   面板标签分布相对 h 的平方误差匹配同一曲线 → 分布误差相当于几份
  γ_co    等权平均方向上的残差方差占比 → 等权平均后还剩多少共同波动
  n_eff   二值误差相对给定金标的带符号相关汇总 → 二值误差诊断报出几票

术语
----
n 项数、k 判者数、L 标签数；h_i ∈ R^L 为第 i 项的**经验**人类标签分布
（是经验参照，不是无误差的真分布）；判者 a 在项 i 上给出 one-hot e_{l(a,i)}。
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = [
    "onehot_panel", "contrast_basis", "participation_ratio", "residual_gram",
    "panel_metrics", "solve_human_equivalent",
    "nu_mse_corrected", "rho_bar_labels", "effective_size", "design_effect",
    "fleiss_icc",
]


# ==================== 以下六个移植自前作，计算口径未改 ====================
def onehot_panel(idx, n_labels: int) -> np.ndarray:
    """整数标签下标 (判者 × 项) → one-hot (判者 × 项 × 标签)。"""
    idx = np.asarray(idx)
    if idx.ndim != 2 or min(idx.shape) < 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("idx 必须是非空的整数二维数组（判者 × 项）")
    if n_labels < 2 or np.any(idx < 0) or np.any(idx >= n_labels):
        raise ValueError("标签下标越界")
    return np.eye(n_labels)[idx]


def contrast_basis(n_labels: int) -> np.ndarray:
    """零和子空间的正交归一基。L=3 用前作命名的极性/中性轴，其余用 Helmert 式。"""
    if n_labels == 3:
        basis = np.array([[1., 0., -1.], [-1., 2., -1.]]).T
    else:
        basis = np.zeros((n_labels, n_labels - 1))
        for t in range(n_labels - 1):
            basis[:t + 1, t], basis[t + 1, t] = 1., -(t + 1.)
    return basis / np.linalg.norm(basis, axis=0, keepdims=True)


def participation_ratio(correlation) -> float:
    """PR = (Σλ)² / Σλ²，用于半正定、对角为 1 的矩阵（Mazzucato et al.）。

    对角为 1 时 Σλ = k，故 PR = k² / Σλ²，取值 [1, k]。
    PR 只看谱的集中度，**不保留内积的符号** —— 这正是它与分布误差分道扬镳的根源。
    """
    eigenvalues = np.clip(np.linalg.eigvalsh(correlation), 0., None)
    return float(correlation.shape[0] ** 2 / np.sum(eigenvalues ** 2))


def residual_gram(residual) -> tuple[np.ndarray, np.ndarray]:
    """残差 (判者 × 项 × 标签) → (未归一 Gram K, 对角为 1 的 C)。

    `K[a,b] = <r_a · r_b>_i`（对项取平均）；`C = D^{-1} K D^{-1}`，`D = diag(√K_aa)`。
    **保留跨项均值**，故 C 含"相对参照的平均位移"。任一判者残差能量为 0 时 C 无定义，
    直接报错，不用编造的相关值顶替。
    """
    r = np.asarray(residual, dtype=float)
    if r.ndim != 3 or min(r.shape) < 1 or not np.isfinite(r).all():
        raise ValueError("residual 必须是有限、非空的三维数组")
    gram = np.einsum("ail,bil->ab", r, r) / r.shape[1]
    energy = np.diag(gram)
    if np.any(energy <= 0.):
        raise ValueError("PR 无定义：至少一个判者的残差能量为 0")
    correlation = gram / np.sqrt(np.outer(energy, energy))
    np.fill_diagonal(correlation, 1.)
    return gram, correlation


def panel_metrics(idx, human, gold) -> dict:
    """一次算出 PR / E / J / ν_MSE / γ_co / φ̄ / n_eff。

    参数
    ----
    idx   : (k, n) 整数标签下标，判者 × 项
    human : (n, L) 每项的经验人类标签分布，逐行和为 1
    gold  : (n,)  每项的金标下标（只给 n_eff 用）

    返回的字典里 `*_status` 字段说明该量为何为 None（退化情形一律显式报出，不静默填数）。
    `γ_co` 用**按项中心化**后的残差，与前作 `gamma_co_all` 一致（全 one-hot 空间与任一
    零和正交基等价）。`n_eff` 用二值误差对金标的 Pearson 相关。
    """
    idx, human, gold = np.asarray(idx), np.asarray(human, float), np.asarray(gold)
    if human.ndim != 2 or not np.isfinite(human).all() or np.any(human < 0.):
        raise ValueError("human 必须是有限、非负的概率矩阵")
    if not np.allclose(human.sum(axis=1), 1., atol=1e-12, rtol=0.):
        raise ValueError("human 每行必须和为 1")
    votes = onehot_panel(idx, human.shape[1])
    k, n, n_labels = votes.shape
    if k < 2 or n < 2 or human.shape != (n, n_labels) or gold.shape != (n,):
        raise ValueError("至少需要 2 判者 / 2 项，且 human 与 gold 的形状要对齐")
    if not np.issubdtype(gold.dtype, np.integer) or np.any(gold < 0) or np.any(gold >= n_labels):
        raise ValueError("gold 标签下标越界")

    residual = votes - human[None, :, :]
    _, correlation = residual_gram(residual)
    pr = participation_ratio(correlation)
    error = float(np.mean(np.sum(residual.mean(axis=0) ** 2, axis=1)))
    human_variance = float(np.mean(1. - np.sum(human ** 2, axis=1)))

    centered = residual - residual.mean(axis=1, keepdims=True)
    total_variance = float(np.sum(centered ** 2))
    gamma = (float(np.sum(centered.sum(axis=0) ** 2) / k / total_variance)
             if total_variance > 0. else None)

    binary = (idx != gold[None, :]).astype(float)
    binary -= binary.mean(axis=1, keepdims=True)
    variance = np.sum(binary ** 2, axis=1)
    phi_bar = n_eff = None
    if np.any(variance <= 0.):
        n_eff_status = "undefined_zero_binary_error_variance"
    else:
        phi = (binary @ binary.T) / np.sqrt(np.outer(variance, variance))
        phi_bar = float(phi[np.triu_indices(k, 1)].mean())
        denominator = 1. + (k - 1) * phi_bar
        n_eff_status = "ok" if denominator > 1e-14 else "undefined_nonpositive_denominator"
        if n_eff_status == "ok":
            n_eff = float(k / denominator)

    mse_status = ("undefined_degenerate_human_reference" if human_variance <= 0. else
                  "undefined_zero_panel_MSE" if error <= 0. else "ok")
    return {"k": k, "n_items": n, "PR": pr, "E": error, "J": human_variance,
            "nu_MSE": human_variance / error if mse_status == "ok" else None,
            "nu_MSE_status": mse_status,
            "gamma_co_all": gamma,
            "gamma_co_status": "ok" if gamma is not None else "undefined_zero_centered_variance",
            "phi_bar": phi_bar, "n_eff": n_eff, "n_eff_status": n_eff_status}


def solve_human_equivalent(ms, pr_means, target) -> tuple[Optional[float], str]:
    """在严格递增的参照 PR 曲线上反解 ν_H（线性插值，**不外推**）。

    `ms` 为模拟人数网格、`pr_means` 为对应的平均 PR。低于首点记 `nu_H_le_first_grid`，
    高于末点记 `above_calibration_range` 并返回 None。
    """
    ms, ys = np.asarray(ms, float), np.asarray(pr_means, float)
    if (ms.ndim != 1 or ys.shape != ms.shape or len(ms) < 2
            or not np.isfinite(ms).all() or not np.isfinite(ys).all()
            or not np.isfinite(target) or np.any(np.diff(ms) <= 0.)
            or np.any(np.diff(ys) <= 0.)):
        raise ValueError("标定要求网格与平均 PR 都有限且严格递增")
    if target <= ys[0]:
        return float(ms[0]), "nu_H_le_first_grid"
    if target > ys[-1]:
        return None, "above_calibration_range"
    return float(np.interp(target, ys, ms)), "ok"


# ======================== 以下五个为本文新增 ========================
def nu_mse_corrected(j_hat: float, e_hat: float, m: float) -> dict:
    """ν_MSE 的有限样本校正（**本文**）。前作的 h 来自约 100 名标注员，不需要这一步。

    本项目每项只有 m = 5 名标注员，`h_i` 是 m 次抽样的经验分布 ĥ_i，带两个方向相反的偏差：

        E[1 − ‖ĥ‖²] = (1 − ‖h‖²)·(m−1)/m          ⟹  J_true = Ĵ · m/(m−1)
        E[‖p̄ − ĥ‖²] = ‖p̄ − h‖² + (1 − ‖h‖²)/m     ⟹  E_true = Ê − J_true/m

    推导：ĥ_l 的方差为 h_l(1−h_l)/m，故 Σ_l Var(ĥ_l) = 1 − ‖h‖²，两式**对任意 L 精确**
    （不限二值），前提是 m 名标注员是 h_i 的 i.i.d. 抽样。校正后
    `ν_corr = J_true / E_true`；Ĵ 偏小而 Ê 偏大，两者都让 ν_MSE 偏小，故校正一定抬高它。

    **两条不得省略的告警**：
    1. `E_true → 0` 时 ν 爆掉（前作已声明 E=0 时无有限匹配）。本函数在 E_true ≤ 0 时
       返回 `nu_corrected=None` 并给出 status，**不返回一个大数字冒充结果**。
       实测 M4 臂 E_true 只有 0.0085、ν 冲到 11.2，那一格不可单独引用。
    2. i.i.d. 假设**在本项目不成立** —— 标注员组内相关 ρ̄ 实测 0.44–0.64
       （`59_human_rho.py`），有效人数 `effective_size(m, ρ̄)` 只有 1.4–1.8，不是 5。
       故传 m=5 得到的是**校正不足**的版本。正确做法是三档并列上报：
       raw（不校正）/ 名义 m=5 / 有效 m=m_eff，把它当区间而不是点估计。
       m_eff → 1 时校正发散（m=1 时 Ĵ 恒为 0，h 根本估不出来），这是真实的信息限制。
    """
    if not (m > 1):
        raise ValueError("m 必须 > 1；m=1 时 Ĵ 恒为 0，h 无法估计")
    if j_hat < 0 or e_hat < 0:
        raise ValueError("Ĵ 与 Ê 都必须非负")
    j_true = j_hat * m / (m - 1.)
    e_true = e_hat - j_true / m
    if e_true <= 0:
        return {"J_true": j_true, "E_true": e_true, "nu_corrected": None,
                "status": "undefined_nonpositive_corrected_E"}
    return {"J_true": j_true, "E_true": e_true, "nu_corrected": j_true / e_true,
            "status": "ok"}


def rho_bar_labels(x) -> float:
    """标注员标签的逐对 Pearson 相关均值 ρ̄（**本文**），用于人类一侧。

    参数 `x`：(k, n) 数值矩阵，行=标注员、列=项（二值判定用 0/1）。

    **为什么人类一侧不能用 `panel_metrics` 的 γ_co**：γ_co 建在残差
    `r_a = e_{l(a,i)} − h_i` 上。LLM 面板可以这么算，因为 h 是**外部**参照（人给的）。
    但人类一侧若拿同一批标注员算出的 h 当参照，残差会**按构造恒和为零**
    （Σ_a (e_a − h) = k·h − k·h = 0），共识方向方差为 0 ⇒ γ_co ≡ 0 ⇒ 有效规模 ≡ k。
    那是个假答案。故改用标签自身的相关，不减自己的均值参照。
    用 `fleiss_icc` 交叉核对应得到同量级（实测四组两者差 < 0.02）。
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("x 必须是有限的 (k≥2, n≥2) 矩阵")
    if np.any(x.std(axis=1) == 0):
        raise ValueError("有标注员的标签全同，逐对相关无定义")
    corr = np.corrcoef(x)
    k = x.shape[0]
    return float(corr[np.triu_indices(k, 1)].mean())


def design_effect(k: int, rho: float) -> float:
    """Kish 设计效应 `1 + (k−1)·ρ`（Kish 1965）。CI 宽度的乘性修正 = √设计效应。"""
    if k < 1:
        raise ValueError("k 必须 ≥ 1")
    return 1. + (k - 1) * rho


def effective_size(k: int, rho: float) -> float:
    """有效规模 `k / [1 + (k−1)ρ]`。ρ>0 时随 k 递增并收敛到上限 `1/ρ`。

    上限这件事是本项目引用它的主要理由：φ̄ = 0.538 时上限只有 1.86，
    而 9 个 judge 已经到 1.70（上限的 91%）—— **加 judge 买不回来**。
    """
    deff = design_effect(k, rho)
    if deff <= 0:
        raise ValueError(f"设计效应非正（{deff}），ρ 过负")
    return k / deff


def effective_size_limit(rho: float) -> float:
    """有效规模在 k→∞ 时的上限 `lim k/[1+(k−1)ρ] = 1/ρ`（**本文**，Kish 1965 设计效应的极限）。

    只对 ρ > 0 有定义：ρ ≤ 0 时 `effective_size` 随 k 无界增长（或设计效应非正），
    没有有限上限，此时抛错而不是返回一个大数冒充结果。
    """
    if not rho > 0:
        raise ValueError(f"ρ={rho} ≤ 0 时有效规模无有限上限")
    return 1. / rho


def fleiss_icc(x) -> float:
    """二值标签的 Fleiss-κ 式组内相关（**本文**，只作 `rho_bar_labels` 的交叉核对）。

    `(观测一致率均值 − 期望一致率) / (1 − 期望一致率)`，期望按合并边际计算。
    与逐对 Pearson 不是同一个估计量，但同量级；两者差得远说明数据有结构性问题。
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("x 必须是有限的 (k≥2, n≥2) 矩阵")
    if not np.isin(x, (0., 1.)).all():
        raise ValueError("fleiss_icc 只接受 0/1 标签")
    k = x.shape[0]
    p = x.mean(axis=0)
    agree = ((k * p) * (k * p - 1) + (k * (1 - p)) * (k * (1 - p) - 1)) / (k * (k - 1))
    p_bar = float(p.mean())
    p_e = p_bar ** 2 + (1 - p_bar) ** 2
    if p_e >= 1.:
        raise ValueError("期望一致率为 1（标签退化），ICC 无定义")
    return float((agree.mean() - p_e) / (1 - p_e))



