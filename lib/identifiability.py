"""F3.4 四层分解的可识别性：已知真值的仿真器、调用 formulas 的估计管线、命题 2/3 的辅助量（**本文**）。

撰写者：develop agent（线 D）　时间：2026-10-12 12:40

用途
    命题 1（各层估计量的无偏性 / 一致性）、命题 2（judge-only 数据下 σ²_η 不可识别）、命题 3（β 的可识别条件）
    的数值验证；证明见 Project/experiment_reports/2026-10-12-F3.4-四层分解可识别性-技术版.html。
    各层估计量一律调用 `lib.formulas` 的现成函数（F1.1.1 / F1.1.2 / 保真段），本模块不重写；
    本模块新增的公式（docstring 写明出处，单测 tests/test_identifiability.py）：
      eta_estimand            σ²_η 的定义：judge 倾向 P 与参照 q 的泛函（命题 2，本文）
      eta_on_reference_path   命题 2 反例族的闭式 σ²_η(w) = A + (1−w)²B（本文）
      leniency_overdeduction  标注员倾向异质时 E[q̂(1−q̂)/(m−1) | 这 m 人] − Var(q̂ | 这 m 人)（命题 2 附注，本文）
      selection_noise_bias    按 q̂ 分层选题时人类噪声扣除项的期望偏差（命题 2 附注，本文）
      cross_pool_eta          两组互不重叠的人各给一个 q̂ 时、不扣二项噪声的 σ²_η 估计（命题 2(c)，本文）
      xpool_stats             第二组人复核的一组诊断量（eta1 / etax / eta2 / rho1 / σ²_ρ；100 与 104 共用，本文）
      judge_only_xi           只用 judge 判定的 σ²_ξ（命题 2(a)：ξ 不需要人类参照，本文）
      judge_pair_cov_mean     judge 两两协方差均值 K（命题 2(b)：judge-only 数据里 σ²_η 只经由 K 出现，本文）
      one_factor_shared       逐 judge 的共享偏方差 λ_j²σ²（单因子三元组识别，标准）
      total_error_unbiased    单个 judge 总误差 E(y − q)² 的无偏估计（命题 1(f)，本文）
      fidelity_noise          δ̂_H 噪声的合并 / 不合并两种口径（命题 3，本文）
      fidelity_from_noise     给定逐单元噪声时的 β̂ / Frisch / 一致性量（fidelity_estimate 的核心；M0 跨池设计直接用，本文）
      pooled_assumption_gap   合并口径前提（σ²_d 与 n_u 无关）的检验量（命题 3(e)，本文）
      frisch_bounds           测量误差下 β 的部分识别区间（Frisch 1934；Klepper & Leamer 1984, Econometrica 52:163）
      fieller_set             比值 β = C/D 的 Fieller 置信集（Fieller 1954, JRSS-B 16:175）
    2026-10-14 F3.4 评审修正新增（develop agent（F3.4 评审修正））：
      fieller_sign_intersect  Fieller 集 ∩ 由 C 的 CI 定出的符号（I3，本文；交集覆盖率不是精确 95%）
      null_percentile         实测值在零模型抽样分布里的百分位与双侧 p（I1，标准）
      pooled_coverage         多个仿真配置合并的 CI 覆盖率与对名义值的 z（I5，标准二项）
      eta_batch_centered      先扣标注批次均值再算 σ̂²_η（m6：每批固定 5 人的敏感性，本文）
      copy_vs_retest          同人 Mk 标注与本人 gold 相同的比例 vs 该人重测一致率（I2，本文）
    2026-10-19 数学家复审复算新增（develop agent（数学家复审复算），单测 tests/test_review_math_r2.py）：
      posterior_ref_moments   Beta 后验下 r = q̂ − q 与 u = |o − q| 的一、二阶矩（R11，标准）
      sigma0_eta_null         σ²_η = 0 面板在给定项集（如全票项）上的 σ̂²_η 期望（R11 / NB1 零点，本文）
      sigma0_coerror_null     同错频率对 σ²_η = 0 零点 N1（p = q）/ N2（p = q + μ_j，边际校准）的倍数（R11，本文）
      shift_calibrate         N2 的格内整体偏移 μ_c（R11，本文）
      sigma0_unan_bounds      全票项上 N1 零点的锐识别集 / 逐 k 放宽集（R11 / R13，LP）
      sigma0_majority_agreement  σ²_η = 0 面板上 K 个 judge 多数票与人类样本多数的一致率（R11，本文）
      pair_cross_mean / eta_floor_decomposition / floor_decomposition_null
                              σ̂²_η = 样本多数地板 + 交叉项 + 相对多数的同错协方差，及其 σ²_η = 0 期望（R12 / NM1，本文）
    2026-10-20 数学家第三轮复审复算新增（develop agent（数学家第三轮复审复算），单测 tests/test_review_math_r3.py）：
      logit_slope_response    N3 共同响应曲线族 g_a(q) = expit(a·logit q)（R14 / TB1 的校准零点，本文）
      posterior_nodes / slope_agreement / calibrate_logit_slopes
                              按 (k, m) 去重的后验求积节点；单 judge 一致率；逐 judge 把单次一致率校准到实测（R14，本文）
      calibrated_majority_agreement  N3 面板上 K 个 judge 多数票与人类样本多数的一致率（R14，本文）
      majority_limit_agreement       A∞ = 1 − mis：条件独立面板 K → ∞ 的一致率上限（R14，本文）
      reducible_elimination   消除比例 = 可消部分消除比例 × 可消份额（R14 / TB1，本文）
      calibrated_pair_moments / calibrated_coerror_null / calibrated_floor_decomposition_null
                              N3 下的同错零点与 σ̂²_η 地板分解期望（含 judge 缺失与逐 judge 去均值，R14 / TM2 / t3，本文）
    2026-10-20 数学家第四轮复审复算新增（develop agent（数学家第四轮复审复算），单测 tests/test_review_math_r4.py）：
      beta_posterior_quadrature  Beta 后验在几何分级网格上的复合 Gauss 求积（端点段 Gauss–Jacobi；R15 / u1，标准）
      posterior_nodes(n_nodes="seg:<order>")  上式接入 R14 全部 N3 函数（int 仍为 R14 分位中点口径，逐位不变）
      subset_majority_disagreement / calibrated_subset_disagreement
                              多个 judge 子集上 D_K 的子集平均：实测与零点 III（R15 / UM1 的 K 曲线，本文）
      further_drop            K 曲线从 K₀ 到 K₁ 的“再降比例”1 − D_{K₁}/D_{K₀}（R15 / UM1，本文）
      slope_agreement_by_stratum  按票数分层：实测单 judge 不一致率 vs 同族（全部项校准）预测（R15 形状诊断，本文）
      slope_elimination_curve 共用斜率 a 下 D_1、D_K 与预期消除比例随 a 的曲线（R15 / u3，本文）
      coin_band_response / lapse_response / response_family_disagreement / calibrate_response_family
                              不加形状限制时消除比例零点不可识别的两个端点族（硬币带：elim = 0；独立失误），任意 g(q) 的 D_K（R15 / UM1，本文）
    2026-10-20 数学家第五轮复审复算新增（develop agent（数学家第五轮复审复算），单测 tests/test_review_math_r5.py）：
      coin_band_disagreement  硬币带族 D_1 的 Beta CDF 闭式；calibrate_response_family 加 d1_fn 与 |D_1 − 目标| 校验（R16 / v4，本文）
      shape_basis / shape_q_grid / shape_functional / shape_combine / shape_eval / shape_constraint_violation
                              不设形状时零点的离散化：q 网格分段常数 g 上的可分离泛函（D_K、同错零点、分层约束；R16 / v2，本文）
      shape_free_bound / shape_free_ratio_bound / shape_free_primal / shape_coarsen
                              单调同侧共用曲线类上的确界：空间分支定界（结点 LP 严格上界 + 可行解）、比值的 Dinkelbach 二分、可行值多起点（R16 / v2，本文）
仿真模型（与 F1.1.2 同一记号，概率尺度）
    任务 t 内的题 i；人类总体倾向 q_i；judge j 的潜分 z_ij = q_i + μ_j + η_i + ξ_ij，
    p_ij = clip(0.5 + κ(z_ij − 0.5), 0, 1)（κ > 1：judge 比人更"果断"，温度 0 下 p 大多为 0/1）；
    η_i = 任务部分 + 题部分（同任务的题相关，CI 用任务簇 bootstrap）；单次判定 y ~ Bern(p)，
    重复判定子集上 R 次；人类每题 m 票 ~ Bern(q)，或（leniency_sd > 0）按批次交叉、每批固定 m 人各带宽严偏。
    clip 与 κ 使 p − q 不再严格可加，所以**真值按矩定义**、在大样本上算（`true_moments`）：
      ev1_j = E p_j(1−p_j)，μ_j = E(p_j − q)，σ²_ε,j = Var(p_j − q)，σ²_η = mean_{j≠j'} Cov(p_j − q, p_j' − q)，
      σ²_ξ = mean_j σ²_ε,j − σ²_η，tot_j = ev1_j + μ_j² + σ²_ε,j = E(y_j − q)²（面板 = judge 等权平均）。
    这些正是各估计量在任意生成机制下的估计对象（命题 1），与模型是否可加无关。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from lib import formulas as F


# ================================================================ 四层仿真器
@dataclass(frozen=True)
class FourLayerSim:
    """四层模型仿真参数。缺省值按 F1.1.2 原判据（gold）的实测量级校准（见 104 报告第 1 节）。"""
    n_tasks: int = 240            # 题数 ≈ n_tasks × items_per_task（F1.1.2 gold：1705 题 / 240 task）
    items_per_task: float = 7.1
    n_judges: int = 9
    R: int = 5                    # 重复判定子集上的重跑次数
    m: int = 5                    # 人类每题票数
    rep_frac: float = 0.24        # 有重复判定的题占比（gold：402 / 1705）
    q_a: float = 0.5              # 人类倾向 q0 ~ Beta(q_a, q_b)
    q_b: float = 0.083
    kappa: float = 3.0
    mu_max: float = 0.04          # μ_j 在 [−mu_max, mu_max] 上等距（潜分尺度）
    eta_sd: float = 0.16
    eta_task_frac: float = 0.3    # η 方差里任务层的份额（同任务的题相关）
    xi_sd: float = 0.10
    leniency_sd: float = 0.0      # > 0：第一组人按批次交叉，每批固定 m 人，每人 logit 宽严偏 b ~ N(0, sd²)
    n_batches: int = 8
    rep_select: float = 0.0       # > 0：重复子集按 1 + rep_select·4·mean_j p(1−p) 加权抽（非随机子集）
    m2: int = 0                   # > 0：每题另有第二组人 m2 票（每题现抽，与第一组独立）
    pool2_lapse: float = 0.0      # > 0：第二组人每票以概率 λ "走神"（按 0.5 乱选）：π₂ = (1−λ)π + λ/2
    pool1_icc_sd: float = 0.0     # > 0：第一组 m 人在每题上共有一个 logit 偏移 g_i ~ N(0, sd²)（组内共同读偏，票不再条件独立）
    lam_spread: float = 0.0       # > 0：共享偏载荷 λ_j 在 [1 − s, 1 + s] 上等距（z = q + μ_j + λ_j η + ξ）
    pool1_follow: float = 0.0     # > 0：第一组人倾向含 η 分量 q0 + follow·η（参照人群自身偏离与 η 正相关的统计情景 S4；
                                  #       不对应已知流程——用户已确认标注员对 judge 输出全盲；第二组人无此分量）
    shift: float = 0.0            # 命题 2 反例族 w ∈ [−1, 1]（见 _latent）：只改人类倾向 q，judge 倾向 p 原样不动


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(40)
_GH_W = _GH_W / _GH_W.sum()


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _latent(sim: FourLayerSim, n_tasks: int, rng) -> dict:
    """潜变量：task、人类倾向 q0（个体基线）与总体倾向 q、judge 倾向 p（n × J）。"""
    n_per = rng.poisson(sim.items_per_task - 1, n_tasks) + 1
    task = np.repeat(np.arange(n_tasks), n_per)
    n, J = task.size, sim.n_judges
    q0 = np.clip(rng.beta(sim.q_a, sim.q_b, n), 1e-6, 1 - 1e-6)
    sd_h = math.hypot(sim.leniency_sd, sim.pool1_icc_sd)
    if sd_h > 0:                                    # q = 标注员总体的平均倾向 E expit(logit q0 + 个人偏 + 组偏)
        q = (_expit(_logit(q0)[:, None] + sd_h * _GH_X[None, :]) * _GH_W).sum(1)
    else:
        q = q0
    eta = sim.eta_sd * (math.sqrt(sim.eta_task_frac) * rng.standard_normal(n_tasks)[task]
                        + math.sqrt(1 - sim.eta_task_frac) * rng.standard_normal(n))
    mu = np.linspace(-sim.mu_max, sim.mu_max, J)
    lam = np.linspace(1 - sim.lam_spread, 1 + sim.lam_spread, J)
    z = q[:, None] + mu[None, :] + lam[None, :] * eta[:, None] + sim.xi_sd * rng.standard_normal((n, J))
    p = np.clip(0.5 + sim.kappa * (z - 0.5), 0.0, 1.0)
    if sim.shift:                                   # 命题 2 反例族（judge 一侧 p 原样不动，只改"人类倾向"这一参照）：
        if sd_h > 0:                                #   w > 0：q ← (1−w)q + w·mean_j p_j（参照向 judge 靠拢，σ²_η 变小）
            raise ValueError("shift 反例族只用于可交换标注员（leniency_sd = pool1_icc_sd = 0）")
        w = sim.shift                               #   w < 0：q ← (1−|w|)q + |w|·E[q]（参照变平，q 的变化全记进 η）
        target = p.mean(1) if w > 0 else np.full(n, q.mean())
        q = q0 = np.clip((1 - abs(w)) * q + abs(w) * target, 1e-6, 1 - 1e-6)
    return {"task": task, "q0": q0, "q": q, "p": p, "n": n, "eta": eta}


def simulate(sim: FourLayerSim, rng) -> dict:
    """生成一份观测数据（与 F1.1.2 同构）：
    y（n × J 单次判定）、rep（有重复判定的题）、phat（rep 题 × J，R 次的满足比例）、
    k/m/qhat/hn（第一组人；hn = q̂(1−q̂)/(m−1)）、可选第二组人 qhat2/m2；另带真值 q、p（只供诊断）。
    抽样顺序固定（先 judge 后人），故 `shift` 不同而种子相同时 judge 数据逐位相同（命题 2 反例）。"""
    L = _latent(sim, sim.n_tasks, rng)
    n, J, p, q = L["n"], sim.n_judges, L["p"], L["q"]
    y = (rng.random((n, J)) < p).astype(float)
    u = rng.random(n)
    if sim.rep_select > 0:
        w = 1 + sim.rep_select * 4 * (p * (1 - p)).mean(1)
        rep = u < np.clip(sim.rep_frac * w / w.mean(), 0, 1)
    else:
        rep = u < sim.rep_frac
    phat = rng.binomial(sim.R, p[rep]) / sim.R
    m = np.full(n, float(sim.m))
    out = {"task": L["task"], "q": q, "p": p, "y": y, "rep": rep, "phat": phat, "R": sim.R, "m": m,
           "n_tasks": sim.n_tasks}
    if sim.leniency_sd > 0 or sim.pool1_icc_sd > 0 or sim.pool1_follow:  # 第一组人：每批固定 m 人 + 组内共同偏移 + η 分量
        batch = rng.integers(0, sim.n_batches, n)
        b = sim.leniency_sd * rng.standard_normal((sim.n_batches, sim.m))
        g = sim.pool1_icc_sd * rng.standard_normal(n)
        base = np.clip(L["q0"] + sim.pool1_follow * L["eta"], 1e-6, 1 - 1e-6)
        pi = _expit(_logit(base)[:, None] + b[batch] + g[:, None])   # n × m
        k = (rng.random(pi.shape) < pi).sum(1).astype(float)
        out["overdeduct"] = leniency_overdeduction(pi)
        out["rho"] = pi.mean(1) - q                                 # 这组 m 人在该题上的整组偏离（真值）
        out["batch"] = batch
    else:
        k = rng.binomial(sim.m, q).astype(float)
    out["k"], out["qhat"] = k, k / m
    with np.errstate(divide="ignore", invalid="ignore"):
        out["hn"] = out["qhat"] * (1 - out["qhat"]) / (m - 1)
    if sim.m2 > 0:                                   # 第二组人：每题现抽 m2 人（与第一组独立、同一总体），可带"走神"
        if sim.leniency_sd > 0 or sim.pool1_icc_sd > 0:
            b2 = (sim.leniency_sd * rng.standard_normal((n, sim.m2))
                  + sim.pool1_icc_sd * rng.standard_normal(n)[:, None])
            pi2 = _expit(_logit(L["q0"])[:, None] + b2)
        else:
            pi2 = np.repeat(q[:, None], sim.m2, 1)
        pi2 = (1 - sim.pool2_lapse) * pi2 + sim.pool2_lapse * 0.5
        k2 = (rng.random((n, sim.m2)) < pi2).sum(1)
        out["qhat2"], out["m2"] = k2 / sim.m2, np.full(n, float(sim.m2))
    return out


def true_moments(sim: FourLayerSim, rng, n_tasks: int = 60_000) -> dict:
    """真值（大样本矩，p 不加抽样噪声；约 n_tasks × items_per_task 题）：定义见模块 docstring；键与 `estimate` 相同。"""
    L = _latent(sim, n_tasks, rng)
    p, q = L["p"], L["q"]
    J = p.shape[1]
    d = p - q[:, None]
    ev1 = (p * (1 - p)).mean(0)
    mu = d.mean(0)
    dc = d - mu
    C = dc.T @ dc / d.shape[0]
    eps = np.diag(C).copy()
    eta = eta_estimand(p, q)
    tot = ev1 + mu ** 2 + eps
    t = {"Jev1": float(ev1.mean()), "Jmu2": float((mu ** 2).mean()), "Jeps": float(eps.mean()), "etaJ": eta,
         "Jxi": float(eps.mean() - eta), "Jshare": float(eta / eps.mean()), "tot": float(tot.mean()),
         "tot0": float(tot[0]), "shtot0": float(eta / tot[0]), "rem0": float(ev1[0] + eps[0] - eta)}
    t |= {"s2epsR": t["Jeps"], "etaR": eta, "xiR": t["Jxi"], "mu2R": t["Jmu2"], "Jmu2_cl": t["Jmu2"],
          "xi_jo": t["Jxi"], "rho1": 0.0, "eta_x": eta}
    t["_desc"] = {"P(q̂=1)": float(np.mean(q ** sim.m)), "E[q]": float(q.mean()),
                  "P(9 judge 全判满足)": float(np.mean(np.prod(p, 1)))}
    t["_C"] = C                                       # 真 Cov(p_j − q, p_j′ − q)（J × J），逐 judge 共享偏的真值用
    t["_tot_j"] = tot                                 # 逐 judge 真总误差
    return t


# ================================================================ 估计（全部调用 formulas）
#: estimate 返回的主键（bootstrap 也按此顺序）；*_fix 为"ev1 在重抽中固定"的 F1.1.2 口径
KEYS = ["Jev1", "Jmu2", "Jmu2_cl", "Jeps", "etaJ", "Jxi", "Jshare", "tot", "tot0", "shtot0", "rem0",
        "s2epsR", "etaR", "xiR", "mu2R", "xi_jo"]
FIX_KEYS = ["Jev1", "Jeps", "Jxi", "Jshare"]


def _rep_positions(data: dict) -> np.ndarray:
    """题下标 → 在 phat 中的行号（无重复判定为 −1）。"""
    if "_rep_pos" not in data:
        pos = np.full(data["rep"].size, -1)
        pos[np.flatnonzero(data["rep"])] = np.arange(int(data["rep"].sum()))
        data["_rep_pos"] = pos
    return data["_rep_pos"]


def _nv1(data: dict, prow: np.ndarray) -> np.ndarray:
    """逐 judge 的 E[p(1−p)]：重复判定题上 `bernoulli_var_unbiased(p̂, R)` 的均值（= 100 的 nv1）。"""
    return np.asarray(F.bernoulli_var_unbiased(data["phat"][prow], data["R"]), float).reshape(-1, data["y"].shape[1]).mean(0)


def _pairs(D: np.ndarray) -> tuple:
    """n × J 矩阵 → shared_item_var 的长表下标（每行当作一个不同的题：重抽拷贝互不合并）。"""
    n, J = D.shape
    return np.repeat(np.arange(n), J), np.tile(np.arange(J), n)


def estimate(data: dict, rows: np.ndarray | None = None, clusters: np.ndarray | None = None,
             nv1: np.ndarray | None = None) -> dict:
    """F1.1.2 主估计（主网格单次判定）与重复判定对照，在题下标 `rows` 上（可含重复：重抽拷贝当作不同的题）。

    `clusters`：与 rows 等长的簇码（缺省 = task），用于簇稳健的 μ²（`grouped_mu2`，键 Jmu2_cl）。
    `nv1`：逐 judge 的 E[p(1−p)]；None 则在 rows 内的重复判定题上现估，给定则固定（F1.1.2 口径）。
    """
    rows = np.arange(data["y"].shape[0]) if rows is None else np.asarray(rows)
    clusters = data["task"][rows] if clusters is None else clusters
    Y, qh, hn, mm = data["y"][rows], data["qhat"][rows], data["hn"][rows], data["m"][rows]
    n, J = Y.shape
    D = Y - qh[:, None]
    rr = _rep_positions(data)[rows]
    rsel = rr >= 0
    if nv1 is None:
        nv1 = _nv1(data, rr[rsel])
    ii, jj = _pairs(D)
    mu2_j = np.array([F.squared_mean_unbiased(D[:, j]) for j in range(J)])
    mu2c_j = np.array([F.grouped_mu2(D[:, j], np.zeros(n, int), clusters)["mu2_coarse"] for j in range(J)])
    eps_j = np.array([F.single_shot_item_var(D[:, j], nv1[j], hn) for j in range(J)])
    eta = F.shared_item_var(D.ravel(), ii, jj, np.repeat(hn, J))["sigma2_eta"]
    tot_j = nv1 + np.maximum(mu2_j, 0) + eps_j
    e = {"Jev1": float(nv1.mean()), "Jmu2": float(mu2_j.mean()), "Jmu2_cl": float(mu2c_j.mean()),
         "Jeps": float(eps_j.mean()), "etaJ": eta, "Jxi": float(eps_j.mean() - eta),
         "Jshare": float(eta / eps_j.mean()), "tot": float(tot_j.mean()), "tot0": float(tot_j[0]),
         "shtot0": float(eta / tot_j[0]), "rem0": float(nv1[0] + eps_j[0] - eta),
         "xi_jo": judge_only_xi(Y, nv1)}
    if rsel.sum() >= 2:                              # 重复判定题（与 100 的 spec_layers 同口径）
        P = data["phat"][rr[rsel]]
        qr, mr = qh[rsel], mm[rsel]
        Rr = np.full(qr.size, float(data["R"]))
        s2 = np.array([F.item_deviation_var(P[:, j], Rr, qr, mr)["sigma2_eps"] for j in range(J)])
        Dr = P - qr[:, None]
        ir, jr = _pairs(Dr)
        er = F.shared_item_var(Dr.ravel(), ir, jr, np.repeat(hn[rsel], J))["sigma2_eta"]
        e |= {"s2epsR": float(s2.mean()), "etaR": er, "xiR": float(s2.mean() - er),
              "mu2R": float(np.mean([F.squared_mean_unbiased(Dr[:, j]) for j in range(J)]))}
    else:
        e |= {k: float("nan") for k in ("s2epsR", "etaR", "xiR", "mu2R")}
    if "qhat2" in data:
        q2, m2 = data["qhat2"][rows], data["m2"][rows]
        Dc = D - D.mean(0)                                   # 扣 μ̂_j（同 100.cross_table）
        e["rho1"] = F.cross_pool_check(qh, mm, q2, m2, Dc.mean(1))["rho1"]
        e["eta_x"] = cross_pool_eta(D, Y - q2[:, None])
    return e


def fixed_ev1_variant(e: dict, nv1_full: np.ndarray) -> dict:
    """F1.1.2 口径（ev1 = 全样本点估计、重抽中固定）下受影响的四个量，由现估结果平移得到：
    single_shot_item_var 里 ev1 只以常数出现，Jeps_fix = Jeps + Jev1_现估 − Jev1_全样本。"""
    ev = float(np.mean(nv1_full))
    eps = e["Jeps"] + e["Jev1"] - ev
    return {"Jev1": ev, "Jeps": eps, "Jxi": eps - e["etaJ"], "Jshare": e["etaJ"] / eps}


def cluster_bootstrap(data: dict, b: int, rng) -> dict:
    """任务簇 bootstrap（同 100：簇 = task，pick = rng.integers(0, T, T)，重抽里同一 task 的多份拷贝当作不同的题与簇）。

    每次重抽同时给两种口径：ev1 现估（键名不变）与 ev1 固定（F1.1.2 口径，键加 `_fix`）。返回 {键: (b,) 重抽值}。"""
    T = data["n_tasks"]
    order = np.argsort(data["task"], kind="stable")
    cuts = np.searchsorted(data["task"][order], np.arange(T + 1))
    blocks = [order[cuts[t]:cuts[t + 1]] for t in range(T)]
    sizes = np.diff(cuts)
    rr = _rep_positions(data)
    nv1_full = _nv1(data, rr[rr >= 0])
    keys = KEYS + (["rho1", "eta_x"] if "qhat2" in data else [])
    out = {k: np.empty(b) for k in keys + [k + "_fix" for k in FIX_KEYS]}
    for t in range(b):
        pick = rng.integers(0, T, T)
        rows = np.concatenate([blocks[j] for j in pick])
        e = estimate(data, rows, clusters=np.repeat(np.arange(T), sizes[pick]))
        for k in keys:
            out[k][t] = e[k]
        for k, v in fixed_ev1_variant(e, nv1_full).items():
            out[k + "_fix"][t] = v
    return out


# ================================================================ 命题 2：识别相关的新公式
def eta_estimand(P, q) -> float:
    """σ²_η 的定义（估计对象）：σ²_η[q] = mean_{j≠j′} Cov_i(p_ij − q_i, p_ij′ − q_i)（**本文**，命题 2；总体矩，ddof=0）。

    这是 `formulas.shared_item_var` 在任意生成机制下的估计对象。它是 judge 倾向 P 与**参照** q 的泛函——
    同一个 P 换一个参照 q，σ²_η 就变；命题 2 的反例就是固定 P、只换 q。`P`：(n, J)；`q`：(n,)。
    """
    P, q = np.asarray(P, float), np.asarray(q, float)
    d = P - q[:, None]
    d = d - d.mean(0)
    C = d.T @ d / d.shape[0]
    J = C.shape[0]
    return float((C.sum() - np.trace(C)) / (J * (J - 1)))


def eta_on_reference_path(P, q0, w) -> np.ndarray:
    """命题 2 反例族的闭式（**本文**），w ∈ [−1, 1]，p̄_i = mean_j p_ij：

        w ≥ 0：q_w = (1−w)q₀ + w·p̄          σ²_η(w) = A + (1−w)²·Var(p̄ − q₀)
        w < 0：q_w = (1−|w|)q₀ + |w|·E q₀    σ²_η(w) = A + Var(p̄ − (1−|w|)q₀)
        A = −mean_j Var(p_j − p̄)/(J−1)

    推导：p_j − q_w = (p_j − p̄) + (p̄ − q_w)；Σ_j (p_j − p̄) ≡ 0 使交叉项在 j ≠ j′ 平均后为 0，
    且 Σ_{j≠j′} Cov(p_j − p̄, p_j′ − p̄) = −Σ_j Var(p_j − p̄)；常数 |w|E q₀ 不进方差。
    q_w 是 [0,1] 内两点的凸组合，仍是合法倾向；judge 一侧 P 不变，故 judge-only 数据的分布与 w 无关。
    **模型内 / 模型外**（2026-10-14 按 F3.4 评审 m1）：w > 0 分支上 σ²_η(w) 随 w 单调降，越过某个 w*（基线约 0.8）
    后为负（w = 1 时 = A ≈ −σ²_ξ/J），四层模型要求 σ²_η ≥ 0，这些 w 已不是四层模型的成员——它只演示
    “估计对象 σ²_η[q] 依赖参照”。**模型内的主反例取 w = −1**：q′ = E q₀ 为常数、与一切独立，σ²_η > 0，
    与 w = 0 的 judge 数据完全相同而 σ²_η 不同（基线 9.69 vs 1.26 ×10⁻²）。返回与 w 同形状的数组（总体矩，ddof=0）。
    """
    P, q0 = np.asarray(P, float), np.asarray(q0, float)
    pb = P.mean(1)
    J = P.shape[1]
    A = -float(np.mean(np.var(P - pb[:, None], axis=0))) / (J - 1)
    B = float(np.var(pb - q0))
    w = np.asarray(w, float)
    neg = np.vectorize(lambda x: float(np.var(pb - (1 + x) * q0)), otypes=[float])(np.minimum(w, 0.0))
    return np.where(w >= 0, A + (1 - w) ** 2 * B, A + neg)


def leniency_overdeduction(pi) -> np.ndarray:
    """标注员倾向异质时，人类噪声扣除项相对"条件于这 m 人"的方差多扣多少（**本文**，命题 2 附注）。

        E[q̂(1−q̂)/(m−1) | π] − Var(q̂ | π) = s²_π / (m−1)，  s²_π = (1/m) Σ_a (π_a − π̄)²

    π = 该题 m 名标注员各自判"满足"的概率。推导：E[q̂(1−q̂)|π] = π̄(1−π̄) − (1/m)·mean π(1−π)，
    且 π̄(1−π̄) = mean π(1−π) + s²_π。**注意**：若这 m 人是从总体随机抽的，对 π 再取期望后
    E[s²_π/(m−1)] = σ²_π/m = E[(π̄ − q)²]，恰好等于这组人的整组偏离 ρ = π̄ − q 的方差——
    即相对总体倾向 q，q̂(1−q̂)/(m−1) 是 E(q̂ − q)² 的无偏估计，异质性**不**造成多扣（F1.1.2 第 4 节的解释需更正）。
    `pi`：(n, m) 数组 → 每行一个值；m < 2 → `ValueError`。
    """
    pi = np.asarray(pi, float)
    if pi.ndim != 2 or pi.shape[1] < 2:
        raise ValueError("leniency_overdeduction 需要 (n, m ≥ 2) 的倾向矩阵")
    return pi.var(axis=1) / (pi.shape[1] - 1)


def cross_pool_eta(D1, D2) -> float:
    """两组互不重叠的人各给一个 q̂ 时的 σ²_η 估计，**不需要扣人类二项噪声**（**本文**，命题 2(c)）。

        D1_ij = y_ij − q̂₁_i，D2_ij = y_ij − q̂₂_i，各列（judge）先去均值得 D̃1、D̃2
        σ̂²_η,× = mean_i [ (Σ_j D̃1_ij)(Σ_j D̃2_ij) − Σ_j D̃1_ij D̃2_ij ] / (J(J−1))

    j ≠ j′ 时 E[D̃1_ij · D̃2_ij′] = Cov(p_j − q, p_j′ − q) + E[(q̂₁ − q)(q̂₂ − q)] = σ²_η：两组人的抽样误差
    相互独立，乘积期望为 0，故**不依赖"组内票条件独立同分布"**（组内抄袭、组内共同读偏都不影响）；
    judge 噪声跨 judge 独立，也为 0。代价：两组人若不是同一总体（q₁ ≠ q₂），估计的是 Cov(p_j − q₁, p_j′ − q₂)。
    去均值带来 O(1/n) 偏差，忽略（同 `shared_item_var`）。`D1`、`D2`：(n, J) 且无缺失；J < 2 或 n < 2 → `ValueError`。
    """
    D1, D2 = np.asarray(D1, float), np.asarray(D2, float)
    if D1.shape != D2.shape or D1.ndim != 2 or D1.shape[0] < 2 or D1.shape[1] < 2:
        raise ValueError("cross_pool_eta 需要同形状 (n ≥ 2, J ≥ 2) 的两张差值表")
    A, B = D1 - D1.mean(0), D2 - D2.mean(0)
    J = A.shape[1]
    return float(np.mean((A.sum(1) * B.sum(1) - (A * B).sum(1)) / (J * (J - 1))))


def xpool_stats(Y, q1, m1, q2, m2, version=None) -> dict:
    """第二组人复核的一组诊断量（**本文**，命题 2(c) 的实测口径；F1.1.2 第 4 节与 F3.4 共用）。

        D1 = y − q̂₁、D2 = y − q̂₂（各按 judge 去均值，即扣 μ̂_j；`version` 给定时在版本内各自去均值）
        eta1 = σ̂²_η(参照 = 第一组人)      `formulas.shared_item_var`(D1, 扣 h₁)
        eta2 = σ̂²_η(参照 = 第二组人)      `formulas.shared_item_var`(D2, 扣 h₂)
        etax = σ̂²_η,×（两组交叉乘积）      `cross_pool_eta`(D1, D2)，不扣二项噪声
        rho1 = `formulas.cross_pool_check`(...)["rho1"]   ≡ eta1 − etax（代数恒等，见下）
        s2rho_k = Var(q̂_k) − h̄_k − Cov(q̂₁, q̂₂)          第 k 组人的整组偏离方差
        cov_k = Cov(ȳ, q̂_k)（ȳ = judge 面板均值）、vq_k = Var(q̂_k) − h̄_k（均版本内去均值）
        dcov12 = cov1 − cov2，dvq21 = vq2 − vq1：η̂₂ − η̂₁ ≈ dvq21 + 2·dcov12（F3.4 评审 B1 的拆分）

    **恒等式**：rho1 = Cov(q̂₂ − q̂₁, D̄1) − h̄₁，而 mean_(j≠j′) 的交叉乘积把 q̂₂ 一侧换进来恰好等于 etax，
    故 rho1 与 eta1 − etax 只差"项集与去均值口径"的 O(1/n)。所以 **rho1 < 0 的意思是"换第二组人当参照时
    共享偏更大"**，不是"第一组标注员宽严不一导致多扣"（随机分派时扣除项无偏，见 `leniency_overdeduction`
    的附注与 F3.4 命题 2 附注）。
    **哪些组间差别进 η̂**（2026-10-14 按 F3.4 评审 B1 更正）：η̂_k ≈ K − 2·cov_k + vq_k。两组人整体松紧不同
    （q₂ = q − c 的均匀平移）不改变 Var 与 Cov，被按 judge 去均值消掉，**不会**让 η̂ 变；只有与题相关的差别
    （压缩、与 judge 共享偏的协方差不同）才进 η̂。σ²_η 依赖参照人群，但 eta1 **不能**一般地读作下界：
    哪一组更接近标注员总体，由这些数据定不了（F2.3 三组人：G1–G8 为参照时最小）。
    `Y`：(n, J) 单次判定（无缺失）；`q1/m1/q2/m2`：长 n；`version`：长 n 的版本标签（可选）。
    n < 3 或 J < 2 → 各量为 NaN。
    """
    Y = np.asarray(Y, float)
    q1, m1, q2, m2 = (np.asarray(x, float) for x in (q1, m1, q2, m2))
    keys = ("rho1", "eta1", "etax", "eta2", "eta2_minus_eta1", "eta1_minus_etax", "s2rho1", "s2rho2",
            "cov1", "cov2", "vq1", "vq2", "dcov12", "dvq21")
    if Y.ndim != 2 or Y.shape[0] < 3 or Y.shape[1] < 2:
        return {k: float("nan") for k in keys} | {"n": int(Y.shape[0]) if Y.ndim == 2 else 0}
    J = Y.shape[1]
    D1, D2 = Y - q1[:, None], Y - q2[:, None]
    yb, a1, a2 = Y.mean(1), q1.copy(), q2.copy()
    if version is None:
        D1, D2 = D1 - D1.mean(0), D2 - D2.mean(0)
        yb, a1, a2 = yb - yb.mean(), a1 - a1.mean(), a2 - a2.mean()
    else:
        version = np.asarray(version)
        for v in np.unique(version):                 # 版本不同的 μ 不能混在一个均值里
            s = version == v
            D1[s], D2[s] = D1[s] - D1[s].mean(0), D2[s] - D2[s].mean(0)
            yb[s], a1[s], a2[s] = yb[s] - yb[s].mean(), a1[s] - a1[s].mean(), a2[s] - a2[s].mean()
    n = D1.shape[0]
    it, jd = np.repeat(np.arange(n), J), np.tile(np.arange(J), n)
    h1, h2 = q1 * (1 - q1) / (m1 - 1), q2 * (1 - q2) / (m2 - 1)
    e1 = F.shared_item_var(D1.ravel(), it, jd, np.repeat(h1, J))["sigma2_eta"]
    e2 = F.shared_item_var(D2.ravel(), it, jd, np.repeat(h2, J))["sigma2_eta"]
    ex = cross_pool_eta(D1, D2)
    rho = F.cross_pool_check(q1, m1, q2, m2, D1.mean(1))["rho1"]
    c12 = float(np.cov(q1, q2)[0, 1])
    cov1, cov2 = float(yb @ a1 / (n - 1)), float(yb @ a2 / (n - 1))
    vq1, vq2 = float(a1 @ a1 / (n - 1) - h1.mean()), float(a2 @ a2 / (n - 1) - h2.mean())
    return {"rho1": rho, "eta1": e1, "etax": ex, "eta2": e2, "eta2_minus_eta1": e2 - e1,
            "eta1_minus_etax": e1 - ex, "s2rho1": float(np.var(q1, ddof=1) - h1.mean()) - c12,
            "s2rho2": float(np.var(q2, ddof=1) - h2.mean()) - c12, "cov1": cov1, "cov2": cov2,
            "vq1": vq1, "vq2": vq2, "dcov12": cov1 - cov2, "dvq21": vq2 - vq1, "n": n}


def judge_only_xi(Y, judge_noise) -> float:
    """只用 judge 判定估 σ²_ξ（**本文**，命题 2(a)：独有偏不需要人类参照）。

        σ̂²_ξ,jo = mean_j Var_i(y_ij) − mean_{j≠j′} Cov_i(y_ij, y_ij′) − mean_j E[p_j(1−p_j)]

    推导：y_j = p_j + e_j，p_j = s + μ_j + ξ_j（s = q + η 是所有 judge 共同看到的部分），故
    Var(y_j) − Cov(y_j, y_j′) 的均值 = σ²_ξ + E p(1−p)。与 F1.1.2 的 σ̂²_ξ = σ̂²_ε − σ̂²_η 代数上只差
    方差 ddof 的 n/(n−1) 因子：后者里 q̂ 与人类噪声 q̂(1−q̂)/(m−1) 两两相消。
    `Y`：(n, J) 单次判定；`judge_noise`：逐 judge 的 E[p(1−p)]（标量或长 J）。方差用 ddof=1，协方差同。
    """
    Y = np.asarray(Y, float)
    J = Y.shape[1]
    C = np.cov(Y.T, ddof=1)
    return float(np.trace(C) / J - judge_pair_cov_mean(Y) - np.mean(judge_noise))


def judge_pair_cov_mean(Y) -> float:
    """judge 两两协方差的均值 K = mean_{j≠j′} Cov_i(y_ij, y_ij′)（ddof=1）（**本文**，命题 2(b)）。

    y_j = s + μ_j + ξ_j + e_j（s = q + η）⇒ K 估 Var(s) = Var(q) + σ²_η + 2Cov(q, η)。judge-only 数据里
    σ²_η 只经由 K 出现。q ⟂ η 的无约束可加模型里 (Var q, σ²_η) 可取 K 的任意分法；但 q ∈ [0, 1] 的约束下
    σ²_η = 0 一端要求 q = s ∈ [0, 1]，一般达不到（基线仿真里 s 有约四成题落在 [0, 1] 外），所以识别集写成
    “至少包含 [σ²_η(w=0), σ²_η(w=−1)] 这样的区间”（F3.4 命题 2(b)，2026-10-14 按评审 m1 更正），不写成 [0, K]。
    `Y`：(n ≥ 2, J ≥ 2) 无缺失；否则 `ValueError`。
    """
    Y = np.asarray(Y, float)
    if Y.ndim != 2 or Y.shape[0] < 2 or Y.shape[1] < 2:
        raise ValueError("judge_pair_cov_mean 需要 (n ≥ 2, J ≥ 2) 的判定矩阵")
    J = Y.shape[1]
    C = np.cov(Y.T, ddof=1)
    return float((C.sum() - np.trace(C)) / (J * (J - 1)))


def one_factor_shared(C) -> np.ndarray:
    """逐 judge 的共享偏方差 λ_j²σ²（单因子模型，**标准**：Spearman 1904 的三元组识别；本文用于代表 judge）。

        d_j = λ_j η + ξ_j  ⇒  C_jk = Cov(d_j, d_k) = λ_j λ_k σ²_η（j ≠ k）
        λ_j²σ²_η = C_jk C_jl / C_kl（任意 k ≠ l ≠ j），取所有 C_kl > 0 的三元组的中位数

    面板 σ²_η（`shared_item_var`）= mean_{j≠k} λ_jλ_k σ²，是逐 judge 量的"交叉平均"，不等于某一个 judge 的 λ_j²σ²；
    F1.1.2 第 8 节把面板 σ²_η 直接用于每个代表 judge，等价于假设 λ_j 全相等。需要 ≥ 3 个 judge。
    `C`：J × J 逐对协方差（`formulas.pairwise_judge_cov`，对角线忽略）。返回长 J 数组（无可用三元组为 NaN）。
    """
    C = np.asarray(C, float)
    J = C.shape[0]
    if C.shape != (J, J) or J < 3:
        raise ValueError("one_factor_shared 需要 J × J（J ≥ 3）的协方差矩阵")
    out = np.full(J, np.nan)
    for j in range(J):
        v = [C[j, k] * C[j, l] / C[k, l] for k in range(J) for l in range(k + 1, J)
             if j not in (k, l) and C[k, l] > 0 and np.isfinite(C[j, k] * C[j, l])]
        if v:
            out[j] = float(np.median(v))
    return out


def selection_noise_bias(k_selected, m: int, alpha: float, beta: float) -> float:
    """按人类票数 k 选题（分层抽样）时，人类噪声扣除项在所选题上的期望偏差（**本文**，命题 2 附注）。

        b(k) = E[(q̂ − q)² − q̂(1−q̂)/(m−1) | k] = (q̂ − E[q|k])² + Var(q|k) − q̂(1−q̂)/(m−1)，q̂ = k/m
        偏差 = mean_{i∈所选} b(k_i)          q ~ Beta(α, β)，E[q|k] = (α+k)/(α+β+m)，Var(q|k) 为 Beta 后验方差

    不选题（k 按边际 beta-二项分布出现）时偏差恰为 0——这就是 q̂(1−q̂)/(m−1) 的无偏性；按 k 分层改变了
    k 的分布，扣除项在所选题上就不再无偏。用于 `cross_pool_check` 的 rho1：稳定性臂按 gold 共识强度分层抽单元。
    (α, β) 由调用方用 `formulas.beta_binomial_fit` 在同一版本的总体项上拟合。
    """
    k = np.asarray(k_selected, float)
    qh = k / m
    a1, b1 = alpha + k, beta + m - k
    post_m = a1 / (a1 + b1)
    post_v = a1 * b1 / ((a1 + b1) ** 2 * (a1 + b1 + 1))
    return float(np.mean((qh - post_m) ** 2 + post_v - qh * (1 - qh) / (m - 1)))


# ================================================================ 命题 3：β 的部分识别与 Fieller 集
def frisch_bounds(delta_j, delta_h, judge_noise_var) -> dict:
    """测量误差下跟随系数 β 的部分识别区间（**标准**：Frisch 1934；Klepper & Leamer 1984, Econometrica 52:163, 式 (2)）。

        C = Cov(δ̂_J, δ̂_H)，V_H = Var(δ̂_H)，V_J* = Var(δ̂_J) − mean(judge 噪声方差)
        C > 0：β ∈ [C / V_H, V_J* / C]；C < 0：β ∈ [V_J* / C, C / V_H]
        隐含的人类噪声上限：σ²_H ≤ V_H − C² / V_J*（否则 Var(ω) < 0）

    依据：δ̂_H = δ_H + u（u 与一切独立），δ̂_J = β δ_H + ω + e（ω ⟂ δ_H，e 为已知方差的 judge 噪声）。
    下界：σ²_H ≥ 0 ⇒ τ² = Var(δ_H) ≤ V_H；上界：Var(ω) ≥ 0 ⇒ β²τ² ≤ V_J*，而 βτ² = C。
    **不需要知道 σ²_H**，所以也不需要 n_u ≥ 2：调用方应在全部单元上算（F3.4 评审 I3）。它只对 σ²_H 的估计错误
    稳健，对 ω ⟂ δ_H 的模型错误不稳健；下端点 C/V_H 对应 σ²_H = 0（不做校正的斜率），设计里明知 σ²_H > 0 时
    下端点偏保守。区间的抽样不确定性由调用方 bootstrap 两端点；C 换号的重抽里区间整体换号，β 的符号应直接用
    C 的 CI 判，不用端点百分位判。C = 0 或 V_J* ≤ 0 → 区间为 None。
    返回 `{"lo", "hi", "C", "V_H", "V_J_star", "sigma2_h_max", "n"}`。
    """
    dj, dh = np.asarray(delta_j, float), np.asarray(delta_h, float)
    if dj.shape != dh.shape or dj.size < 3:
        raise ValueError("frisch_bounds 需要等长、至少 3 个单元的 δ_J 与 δ_H")
    C = float(np.cov(dj, dh, ddof=1)[0, 1])
    vh = float(np.var(dh, ddof=1))
    vj = float(np.var(dj, ddof=1)) - float(np.mean(np.asarray(judge_noise_var, float)))
    out = {"C": C, "V_H": vh, "V_J_star": vj, "n": int(dj.size), "lo": None, "hi": None,
           "sigma2_h_max": vh - C * C / vj if vj > 0 else None}
    if C != 0 and vj > 0:
        a, b = C / vh, vj / C
        out["lo"], out["hi"] = min(a, b), max(a, b)
    return out


def fieller_set(C: float, D: float, var_c: float, var_d: float, cov_cd: float, z: float = 1.959964) -> dict:
    """比值 β = C / D 的 Fieller 置信集（**标准**：Fieller 1954, JRSS-B 16:175；本项目用于 β = Cov / [Var − σ²_H]）。

        {β : (C − βD)² ≤ z²·Var(C − βD)} = {β : aβ² + bβ + c ≤ 0}
        a = D² − z²·var_d，b = −2(C·D − z²·cov_cd)，c = C² − z²·var_c

    a > 0（分母显著 ≠ 0）→ 有界区间 "bounded"；a < 0 → 无界："union"（两段射线之并，返回中间被排除的
    开区间 (lo, hi)）或 "whole"（整条实轴）。Gleser & Hwang (1987, Ann. Stat. 15:1351)：分母可为 0 时，任何
    水平正确的置信集都必须以正概率无界——这正是"分母 CI 含 0 → 不报点估计"规则的理论依据，
    也说明此时在分母 > 0 的重抽上取百分位区间（条件区间）不是有效 CI。(var_c, var_d, cov_cd) 通常取自 bootstrap。
    返回 `{"type", "lo", "hi"}`。
    """
    a = D * D - z * z * var_d
    b = -2 * (C * D - z * z * cov_cd)
    c = C * C - z * z * var_c
    disc = b * b - 4 * a * c
    if a > 0:
        if disc < 0:                                 # 理论上 a > 0 时 β = C/D 处二次式 ≤ 0，disc ≥ 0；数值保护
            return {"type": "bounded", "lo": C / D, "hi": C / D}
        r = sorted([(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)])
        return {"type": "bounded", "lo": r[0], "hi": r[1]}
    if a < 0 and disc > 0:
        r = sorted([(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)])
        return {"type": "union", "lo": r[0], "hi": r[1]}
    return {"type": "whole", "lo": None, "hi": None}


def fieller_sign_intersect(fs: dict, c_lo: float, c_hi: float) -> dict:
    """Fieller 集与“由 C = Cov(δ̂_J, δ̂_H) 的 CI 定出的 β 符号”的交集（**本文**，F3.4 评审 I3）。

        C 的 CI ⊂ (0, ∞) ⇒ β > 0（因 C = βτ²、τ² ≥ 0）：交集 = Fieller ∩ (0, ∞)
        C 的 CI ⊂ (−∞, 0) ⇒ β < 0：交集 = Fieller ∩ (−∞, 0)；否则符号未定，不取交集

    `fs` 为 `fieller_set` 的返回。返回 `{"sign": +1/−1/0, "pieces": [(lo, hi), ...]}`（端点 None = ±∞）。
    例：Fieller = (−∞, −0.44] ∪ [1.12, ∞) 且 C 显著 > 0 ⇒ β ∈ [1.12, ∞)。
    **注意**：两个各自 95% 的集合取交，联合覆盖率不是精确的 95%（Bonferroni 下界 90%），报告时须注明。
    """
    sign = 1 if c_lo is not None and c_lo > 0 else (-1 if c_hi is not None and c_hi < 0 else 0)
    t, lo, hi = fs["type"], fs.get("lo"), fs.get("hi")
    pieces = {"bounded": [(lo, hi)], "union": [(None, lo), (hi, None)], "whole": [(None, None)]}[t]
    if sign == 0:
        return {"sign": 0, "pieces": pieces}
    out = []
    for a, b in pieces:
        a_, b_ = (a, b)
        if sign > 0:
            if b_ is not None and b_ <= 0:
                continue
            a_ = 0.0 if a_ is None or a_ < 0 else a_
        else:
            if a_ is not None and a_ >= 0:
                continue
            b_ = 0.0 if b_ is None or b_ > 0 else b_
        out.append((a_, b_))
    return {"sign": sign, "pieces": out}


# ================================================================ 命题 3 仿真：保真单元
#: 稳定性臂 M1 的单元人数分布（94 实测：n_u = 1..5 的单元数 86/80/31/7/4）
NU_M1 = (86, 80, 31, 7, 4)


def simulate_fidelity(tau2: float, beta: float, rng, nu=NU_M1, q_gold: float = 0.84, mean_dh: float = -0.07,
                      omega_sd: float = 0.15, judge_noise: float = 0.0009, persist=(0.0, 0.0),
                      tau_scale=(1.0, 1.0)) -> dict:
    """保真单元仿真（同人配对设计，同 94）。单元 u 的人类真移动 δ_H(u)（目标 N(mean_dh, τ²)），n_u 名标注员，每人
    y(gold) ~ Bern(q_g)；以概率 a_u 让 Mk 标注等于自己的 gold 标注（统计上的“同人持续性”参数），否则 y(Mk) ~ Bern(r)，
    r = clip(q_g + δ/(1−a))，故 E[y(Mk) − y(gold)] = (1−a)(r − q_g) =: δ_H(u)（clip 后的真值）。
    `persist = (a₁, a₂)`：n_u = 1 与 n_u ≥ 2 单元的 a；a₁ ≠ a₂ 时 σ²_d 随 n_u 变化，
    `pooled_within_var` 的合并前提不成立。这只是让 σ²_d 依 n_u 而变的**一种**生成机制，不是对实测的机制解释：
    实测 M1 上 n_u = 1 单元 Mk 与本人 gold 相同的比例（0.895）与重测基线（0.891）相同，没有“照抄”证据
    （F3.4 评审 I2）。另一种机制见 `tau_scale`。
    `tau_scale = (s₁, s₂)`：n_u = 1 / ≥ 2 单元的真移动标准差倍数（缺省 (1, 1)）；s₁ < s₂ 即“1 人单元本来就动得少”
    （σ²_d 不变、τ² 不同）。judge 面板移动 δ̂_J = β·δ_H + ω + e，ω ~ N(0, omega_sd²)，e ~ N(0, judge_noise)。
    返回 94.estimate 所需的逐单元量。"""
    nu_arr = np.repeat(np.arange(1, len(nu) + 1), nu)
    U = nu_arr.size
    qg = np.clip(q_gold + rng.normal(0, 0.08, U), 0.02, 0.98)
    a = np.where(nu_arr == 1, persist[0], persist[1])
    sc = np.where(nu_arr == 1, tau_scale[0], tau_scale[1])
    r = np.clip(qg + (mean_dh + sc * math.sqrt(tau2) * rng.standard_normal(U)) / (1 - a), 0.0, 1.0)
    dh = (1 - a) * (r - qg)
    nmax = int(nu_arr.max())
    yg = rng.random((U, nmax)) < qg[:, None]
    yk = np.where(rng.random((U, nmax)) < a[:, None], yg, rng.random((U, nmax)) < r[:, None])
    mask = np.arange(nmax)[None, :] < nu_arr[:, None]
    d = np.where(mask, yk.astype(float) - yg.astype(float), np.nan)
    delta = np.nanmean(d, 1)
    ss = np.nansum((d - delta[:, None]) ** 2, 1)
    dj = beta * dh + omega_sd * rng.standard_normal(U) + math.sqrt(judge_noise) * rng.standard_normal(U)
    return {"dh": delta, "n": nu_arr.astype(float), "ss": ss, "df": nu_arr - 1.0, "dj": dj,
            "nj": np.full(U, judge_noise), "dh_true": dh}


def fidelity_noise(n, ss, df, mode: str):
    """δ̂_H 的逐单元噪声方差与入选单元掩码（命题 3 的两种口径；都只调用 formulas 的现成件）。

    "pooled"（94 口径）：全部单元，σ̂²_H(u) = s²_pool / n_u（`pooled_within_var`；前提：σ²_d 与 n_u 无关）；
    "unpooled"（本文修正）：只用 n_u ≥ 2 的单元，σ̂²_H(u) = ss_u / (df_u · n_u)——E[ss_u/df_u] = σ²_d(u)
    对每个单元各自无偏（`paired_shift` docstring），不需要合并前提，代价是丢掉 n_u = 1 的单元。
    返回 `(noise, keep)`；pooled 下 Σdf = 0 → `(None, keep)`。
    """
    n, ss, df = (np.asarray(x, float) for x in (n, ss, df))
    if mode == "pooled":
        s2p = F.pooled_within_var(ss, df)
        return (None if s2p is None else s2p / n), np.ones(n.size, bool)
    if mode == "unpooled":
        keep = n >= 2
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(keep, ss / np.where(keep, df * n, 1), np.nan), keep
    raise ValueError(f"mode 只能是 pooled/unpooled，得到 {mode!r}")


def pooled_assumption_gap(dh, n, ss, df) -> dict:
    """合并噪声口径的前提检验：σ²_d 在 n_u = 1 与 n_u ≥ 2 的单元间是否相同（**本文**，命题 3(e)）。

        s²_pool(n≥2) = Σ_(n_u≥2) ss_u / Σ df_u                       `formulas.pooled_within_var`
        τ̂²          = Var(δ̂_H | n_u ≥ 2) − mean(ss_u / (df_u n_u))   真移动方差（不合并口径，无偏）
        σ̂²_d(1)     = Var(δ̂_H | n_u = 1) − τ̂²                        1 人单元隐含的单人离散度
        gap          = s²_pool(n≥2) − σ̂²_d(1)                         > 0 ⇒ 1 人单元的离散度更小

    合并口径把 n_u ≥ 2 单元估出的 s²_pool 除以 n_u 后用于**全部**单元（含 n_u = 1）；gap ≠ 0（CI 不含 0）
    时该外推不成立，噪声被多扣、分母 Var(δ̂_H) − σ̂²_H 偏负。94 实测 M1 的 gap 显著为正：n_u = 1 的单元
    离散度与移动均值都更小，**原因未定**（2026-10-14 按 F3.4 评审 I2 更正：旧稿“那个人前后近乎照抄自己”撤回——
    这些人次 Mk 与本人 gold 相同的比例 0.895 与他们的重测基线 0.891 相同，没有照抄证据）。
    注意 gap 本身分不开“同一批单元上 σ²_d 不同”与“两组单元不是同一批（τ² 不同）”：τ̂² 取自 n_u ≥ 2 的单元，
    其前提就是两组单元 τ² 相同。另给 `mean_gap` = mean(δ̂_H | n=1) − mean(δ̂_H | n≥2)（两组单元连移动均值都不同，
    支持“两组单元不是同一批”）。
    任一侧单元数 < 2 → 相应量为 NaN。四个入参均为逐单元数组（`formulas.paired_shift` 的产出）。
    """
    dh, n, ss, df = (np.asarray(x, float) for x in (dh, n, ss, df))
    one, two = n == 1, n >= 2
    out = {"n_one": int(one.sum()), "n_two": int(two.sum())}
    nan = float("nan")
    if two.sum() < 2 or one.sum() < 2:
        return out | {k: nan for k in ("s2pool_n2", "tau2_n2", "s2d_n1", "gap", "mean_gap")}
    s2p2 = F.pooled_within_var(ss[two], df[two])
    tau2 = float(np.var(dh[two], ddof=1) - np.mean(ss[two] / (df[two] * n[two])))
    s2d1 = float(np.var(dh[one], ddof=1)) - tau2
    return out | {"s2pool_n2": nan if s2p2 is None else float(s2p2), "tau2_n2": tau2, "s2d_n1": s2d1,
                  "gap": nan if s2p2 is None else float(s2p2) - s2d1,
                  "mean_gap": float(dh[one].mean() - dh[two].mean())}


def fidelity_estimate(u: dict, idx: np.ndarray | None = None, mode: str = "pooled") -> dict:
    """94.estimate 的数组版：`fidelity_noise` → `formulas.fidelity_beta`；另给 `frisch_bounds` 与
    一致性统计量 cons = D − C²/V_J*（模型成立时 D 估 τ²，而 τ² ≥ C²/V_J*，故 cons 的期望 ≥ 0；cons 显著 < 0
    说明 σ̂²_H 高估或模型不成立，命题 3(c)）。`u`：dh/n/ss/df/dj/nj 数组；`idx`：单元下标（可重复）。
    返回里 lo/hi/cov 是**该口径入选单元**上的量（unpooled = n_u ≥ 2）；`lo_all`/`hi_all`/`cov_all` 是
    **全部单元**上的 Frisch 区间与 C（Frisch 不需要 σ²_H，故不必丢 1 人单元；F3.4 评审 I3，2026-10-14 加），与口径无关。"""
    idx = np.arange(u["dh"].size) if idx is None else np.asarray(idx)
    noise, keep = fidelity_noise(u["n"][idx], u["ss"][idx], u["df"][idx], mode)
    nan = {"beta": None, "denom": float("nan"), "cov": float("nan"), "var_h": float("nan"), "lo": None, "hi": None,
           "vj": float("nan"), "cons": float("nan"), "n": 0, "lo_all": None, "hi_all": None, "cov_all": float("nan")}
    if idx.size >= 3:
        fa = frisch_bounds(u["dj"][idx], u["dh"][idx], u["nj"][idx])
        nan |= {"lo_all": fa["lo"], "hi_all": fa["hi"], "cov_all": fa["C"]}
    if noise is None or keep.sum() < 3:
        return nan
    ii = idx[keep]
    return fidelity_from_noise(u["dj"][ii], u["dh"][ii], u["nj"][ii], noise[keep]) | \
        {k: nan[k] for k in ("lo_all", "hi_all", "cov_all")}


def fidelity_from_noise(dj, dh, nj, noise) -> dict:
    """`fidelity_estimate` 的核心：给定逐单元人类噪声方差，算 β̂ / 分母 / Frisch 区间 / 一致性量（**本文**，命题 3）。

    撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:40（从 `fidelity_estimate` 抽出，数值不变）
    用途：δ̂_H 的噪声不来自同人配对（`fidelity_noise`）时直接传入，例如 M0 的跨池交叉平衡设计（G9/G10，两侧不同人）
    噪声 = q̂_g(1−q̂_g)/(m_g−1) + q̂_k(1−q̂_k)/(m_k−1)（与 `formulas.rewrite_vote_shift` 的 noise 同口径）。
        β̂ = Cov(δ̂_J, δ̂_H) / [Var(δ̂_H) − mean(noise)]        `formulas.fidelity_beta`
        Frisch [lo, hi]                                         `frisch_bounds`（不依赖 noise）
        cons = D − C²/V_J*                                      命题 3(c)：模型成立时期望 ≥ 0
    入参为等长数组（≥ 3 个单元）。返回键同 `fidelity_estimate`。
    """
    dj, dh, nj, noise = (np.asarray(x, float) for x in (dj, dh, nj, noise))
    fb = F.fidelity_beta(dj, dh, noise)
    fr = frisch_bounds(dj, dh, nj)
    cons = fb["denom"] - fr["C"] ** 2 / fr["V_J_star"] if fr["V_J_star"] > 0 else float("nan")
    return {"beta": fb["beta"], "denom": fb["denom"], "cov": fb["cov"], "var_h": fb["var_h"], "lo": fr["lo"],
            "hi": fr["hi"], "vj": fr["V_J_star"], "cons": cons, "n": int(dj.size)}


def total_error_unbiased(d, human_noise) -> float:
    """单个 judge 的总误差 E[(y − q)²] 的无偏估计（**本文**，命题 1(f)；修正 F1.1.2 的 tot）。

        tot̂ = mean_i d_i² − mean_i q̂_i(1−q̂_i)/(m_i−1)，  d_i = y_i − q̂_i

    恒等式：Var_i(d)(ddof=1) + [d̄² − s²_d/n] = mean(d²)，故 F1.1.2 的 tot = ev1 + max(μ̂², 0) + ε̂ 中
    ev1 相消，且不截断时**逐样本**等于本式；截断 max(·, 0) 带来的上偏 E[max(μ̂²,0) − μ̂²] ∈ [0, s²_d/n]。
    E[d²] = E(y − q)² + E(q̂ − q)²（y 与 q̂ 的误差独立），第二项由人类噪声扣除项无偏扣掉。可为负，不截断。
    """
    d = np.asarray(d, float)
    if d.size < 1:
        return float("nan")
    return float(np.mean(d * d) - np.mean(np.asarray(human_noise, float)))


# ================================================================ F3.4 评审修正（2026-10-14）新增
# 撰写者：develop agent（F3.4 评审修正）　时间：2026-10-14 20:40
def null_percentile(obs: float, draws) -> dict:
    """实测值在零模型（参数 bootstrap / 仿真）抽样分布中的位置（**标准**：Monte Carlo 检验，Davison & Hinkley 1997 §4.2）。

        F̂ = #{draws ≤ obs} / N（经验百分位），p_emp = min(1, 2·min(F̂, 1 − F̂ + 1/N))
        z = (obs − mean) / sd（ddof=1），p_norm = 2Φ(−|z|)

    用途：F3.4 评审 I1——ρ₁ 不是“与零模型相容”就结束，要报它在零分布里的百分位与双侧 p。
    `draws` 中 NaN 忽略；有效值 < 2 → 各量 NaN。返回 `{"pct", "p_emp", "z", "p_norm", "n"}`。
    """
    a = np.asarray(draws, float)
    a = a[np.isfinite(a)]
    n = int(a.size)
    nan = float("nan")
    if n < 2:
        return {"pct": nan, "p_emp": nan, "z": nan, "p_norm": nan, "n": n}
    Fh = float(np.mean(a <= obs))
    z = float((obs - a.mean()) / a.std(ddof=1))
    return {"pct": Fh, "p_emp": float(min(1.0, 2 * min(Fh, 1 - Fh + 1 / n))), "z": z,
            "p_norm": float(math.erfc(abs(z) / math.sqrt(2))), "n": n}


def pooled_coverage(covers, ns, nominal: float = 0.95) -> dict:
    """多个仿真配置的 CI 覆盖率合并（**标准**：二项比例的合并与正态检验）。

        ĉ = Σ c_k n_k / Σ n_k，SE = √(nominal(1−nominal)/Σ n_k)，z = (ĉ − nominal)/SE

    单格 n = 200 时 SE ≈ 1.54 pp，93%–97% 都在 ±2SE 内；合并后 SE 缩到 ≈ 0.5 pp，才看得出系统性偏窄（F3.4 评审 I5）。
    `covers`、`ns`：等长序列（覆盖率、份数）。返回 `{"cover", "se", "z", "n"}`。
    """
    c, n = np.asarray(covers, float), np.asarray(ns, float)
    N = float(n.sum())
    if N <= 0:
        return {"cover": float("nan"), "se": float("nan"), "z": float("nan"), "n": 0}
    cv = float((c * n).sum() / N)
    se = math.sqrt(nominal * (1 - nominal) / N)
    return {"cover": cv, "se": se, "z": (cv - nominal) / se, "n": int(N)}


def eta_batch_centered(d, item, judge, batch, human_noise) -> float:
    """先扣标注批次均值再算 σ̂²_η（**本文**，F3.4 评审 m6：每批固定 5 人时批次层面的整组偏离会进 σ̂²_η）。

        d̃ = d − mean_judge(d)（扣 μ̂_j），d̃′ = d̃ − mean_{该批次所有行}(d̃)，σ̂²_η′ = `formulas.shared_item_var`(d̃′, …)

    批次 = 一组固定的 5 名标注员（876、G1–G8）。若批次间存在整组宽严差，它对同批次所有题、所有 judge 相同，
    在 judge 两两乘积里冒充共享偏；扣掉批次均值即去掉这部分（同时也去掉真 η 里与批次相关的部分，故是敏感性而非修正）。
    `judge` 为分组码（可含版本：judge × 版本 各自去均值）；`batch` 为逐行批次码。返回 σ̂²_η′（可为负）。
    """
    d = np.asarray(d, float)
    _, ji = np.unique(np.asarray(judge), return_inverse=True)
    dc = d - (np.bincount(ji, d) / np.bincount(ji))[ji]
    _, bi = np.unique(np.asarray(batch), return_inverse=True)
    dc = dc - (np.bincount(bi, dc) / np.bincount(bi))[bi]
    return float(F.shared_item_var(dc, item, judge, human_noise)["sigma2_eta"])


def copy_vs_retest(n_u, same, retest) -> dict:
    """“1 人单元的标注员照抄自己”是否有证据（**本文**，F3.4 评审 I2）。

        p_same(g) = 该组人次里 y(Mk) = 本人 gold 均值 的比例；base(g) = 这些人次对应标注员的同人 S_a–S_b 重测一致率均值
        excess(g) = p_same(g) − base(g)，g ∈ {n_u = 1, n_u ≥ 2}

    单元没动（δ_H = 0）且只有普通重测噪声时，p_same ≈ base；照抄会使 n_u = 1 的 excess > 0。
    `n_u`、`same`（0/1）、`retest`（该人重测一致率，NaN = 无重测）：逐人次等长。返回两组的 p_same / base / excess / 人次。
    """
    nu, s, r = (np.asarray(x, float) for x in (n_u, same, retest))
    out = {}
    for g, m in (("n1", nu == 1), ("n2", nu >= 2)):
        f = m & np.isfinite(r)
        ps = float(s[m].mean()) if m.any() else float("nan")
        bs = float(r[f].mean()) if f.any() else float("nan")
        out |= {f"p_same_{g}": ps, f"base_{g}": bs, f"excess_{g}": ps - bs, f"n_{g}": int(m.sum())}
    return out


# ================================================================ F3.5 判定提示稳健性（2026-10-16）新增
# 撰写者：develop agent（F3.5 判定提示稳健性分析）　时间：2026-10-16 14:05
def cross_condition_eta(D1, D2, human_noise) -> float:
    """同一批人、同一批 judge 在**两种判定条件**（如两个提示）下的共享偏协方差 σ̂_η(1, 2)（**本文**，F3.5 第 5 项）。

        D1_ij = y¹_ij − q̂_i，D2_ij = y²_ij − q̂_i（同一个 q̂），各列（judge）先去均值
        σ̂_η(1, 2) = mean_i[(Σ_j D̃1_ij)(Σ_j D̃2_ij) − Σ_j D̃1_ij D̃2_ij] / (J(J−1)) − mean_i q̂_i(1−q̂_i)/(m_i−1)

    只取 j ≠ j′ 的交叉乘积：judge 自己跨条件稳定的独有偏 ξ_j 与两次独立调用的抽样噪声都不进入；
    两边用的是**同一个** q̂，人类抽样误差 (q̂ − q) 在乘积里留下 E(q̂ − q)²，必须扣（与 `cross_pool_eta` 的区别：
    那里两组人不同，误差独立，不扣）。前一项的计算直接调用 `cross_pool_eta`。D1 = D2 时恒等于
    `formulas.shared_item_var` 的 σ̂²_η（同一批项、每项 J 个 judge 齐全）。可为负，不截断。
    `D1`、`D2`：(n ≥ 2, J ≥ 2) 无缺失；`human_noise`：长 n 的 q̂(1−q̂)/(m−1)。
    """
    return cross_pool_eta(D1, D2) - float(np.mean(np.asarray(human_noise, float)))


def eta_cross_corr(c12: float, e1: float, e2: float) -> float:
    """项层面共享偏在两种条件间的相关 ρ_η = σ_η(1, 2) / √(σ²_η(1) σ²_η(2))（**本文**，F3.5 第 5 项）。

    分子 `cross_condition_eta`、分母两条件各自的 σ̂²_η（`formulas.shared_item_var`）。三者都已扣除人类二项噪声，
    故 ρ_η 是"去衰减"的相关（不是 η̂ 逐项点估计的 Pearson 相关——逐项 η̂ 含 q̂ 的抽样误差，两条件共用 q̂ 会虚增相关）。
    比值估计量在有限样本下可越出 [−1, 1]，不截断。任一 σ̂²_η ≤ 0（或非有限）→ NaN（相关无定义）。
    """
    if not (np.isfinite(e1) and np.isfinite(e2) and np.isfinite(c12)) or e1 <= 0 or e2 <= 0:
        return float("nan")
    return float(c12 / math.sqrt(e1 * e2))


# ================================================================ 评审复算 R1（v0.4 第 1 轮，白队 M3）：二值化地板
# 撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:50
def majority_oracle_votes(q_hat) -> np.ndarray:
    """“多数票 oracle”判定：o_i = 1{q̂_i > ½}（**本文**，R1）。每个 oracle judge 都输出这一列，k 个成员完全相同。
    q̂ = ½ 没有多数 → `ValueError`（主分析事先剔除这类项）。"""
    q = np.asarray(q_hat, float)
    if np.any(q == 0.5):
        raise ValueError("q̂ = 0.5：无严格多数，oracle 判定无定义")
    return (q > 0.5).astype(float)


def binarization_floor_item(k, m) -> np.ndarray:
    """逐项的二值化地板 f(k, m) = a(a−1) / (m(m−1))，a = min(k, m−k)（**本文**，R1 命题）。

    oracle judge 的 d = 1{q̂>½} − q̂，|d| = a/m；扣掉人类噪声 q̂(1−q̂)/(m−1) 后
        d² − q̂(1−q̂)/(m−1) = a²/m² − a(m−a)/(m²(m−1)) = a(a−1)/(m(m−1)).
    即“随机抽两名标注员、两人都站在少数一方”的无偏估计（r = min(q, 1−q) 时 E f = r²，忽略少数方由样本选定的偏差）。
    a ≤ 1 时恰为 0：5 人里只有 3:2 的项（f = 0.1）贡献地板，4:1、5:0 项为 0；m ≤ 4 时所有可用项（无平票）都为 0。
    k = m/2（平票）→ `ValueError`。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    if np.any(2 * k == m):
        raise ValueError("平票项没有多数，二值化地板无定义")
    a = np.minimum(k, m - k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(m >= 2, a * (a - 1) / (m * (m - 1)), np.nan)
    return out


def binarization_floor(k, m) -> float:
    """完整 oracle 面板的 σ̂²_η（**本文**，R1 命题；与 `formulas.shared_item_var` 作用于 oracle 判定逐位相等）：

        σ̂²_η,oracle = mean_i f(k_i, m_i) − ( mean_i (o_i − q̂_i) )²

    推导：k 个 oracle 成员的 d 完全相同，按 judge 去均值后同一项的两两乘积 = (d_i − d̄)²，
    均值 = mean d² − d̄²；再扣 mean 人类噪声，逐项 d² − 噪声 = f（`binarization_floor_item`）。
    含义：一个永远给出人类多数答案、彼此毫无独立误差的面板，σ̂²_η 仍为此值——它是 σ²_η 以人类**比例** q
    为参照、而 judge 只能输出 0/1 所带来的定义性地板，不是 judge 的系统性偏差。
    每个 oracle 成员覆盖的项集不同（缺失）时只是近似，此时直接把 oracle 判定送进 `shared_item_var`。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    q = k / m
    d = majority_oracle_votes(q) - q
    return float(np.mean(binarization_floor_item(k, m)) - d.mean() ** 2)


def independent_flip_votes(maj, flip_prob, rng) -> np.ndarray:
    """零模型判定：以多数票为中心、各自独立翻转 y = maj ⊕ Bern(f)（**本文**，R1 零模型）。

    `flip_prob` 逐行给出（judge × 版本 或 judge × 版本 × 共识层的“与人类多数不一致率”）。不同 judge、不同项的翻转
    互相独立——面板没有超出“各自准确率”的共有误差。注意相对比例 q 它仍有共享成分：所有 judge 都以 f 的概率
    往少数方向偏，E[y − q | i] = s_i(r̂_i − f)（s_i = 2·maj_i − 1，r̂_i = min(q̂_i, 1 − q̂_i)），符号由 maj 决定、
    对所有 judge 相同；故零模型的 σ̂²_η > 0 也是定义性的，真实面板与零模型之差才是“超出独立误差的共有偏差”。"""
    mj = np.asarray(maj, float)
    f = np.broadcast_to(np.asarray(flip_prob, float), mj.shape)
    flip = rng.random(mj.shape) < f
    return np.where(flip, 1.0 - mj, mj)


def cell_flip_prob(agree, cell) -> np.ndarray:
    """逐行的翻转率 f = 1 − mean(agree | cell)（**本文**，R1 零模型的校准）。

    `agree`：逐行 0/1（judge 判定 = 人类多数票，`formulas.majority_agreement`）；`cell`：逐行分组码
    （judge × 版本，或 judge × 版本 × q̂ 层）。返回与输入等长的数组：每行取所在格的不一致率。"""
    a = np.asarray(agree, float)
    _, ci = np.unique(np.asarray(cell), return_inverse=True)
    rate = np.bincount(ci, a) / np.bincount(ci)
    return 1.0 - rate[ci]


def unanimous_mask(k, m, m_full: int = 5) -> np.ndarray:
    """人类全票项：m = m_full 且 k ∈ {0, m}（**本文**，R1）。此时 q̂ ∈ {0, 1}、人类噪声扣除项为 0、
    `binarization_floor_item` 为 0（oracle 地板为 0）。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    return (m == m_full) & ((k == 0) | (k == m))


def true_majority_prob(k, m, alpha: float, beta: float) -> np.ndarray:
    """π_i = P(q_i > ½ | k_i, m_i)，q_i | k_i ~ Beta(α + k_i, β + m_i − k_i)（**标准**：Beta-二项后验）。"""
    from scipy.special import betainc
    k, m = np.asarray(k, float), np.asarray(m, float)
    return 1.0 - betainc(alpha + k, beta + m - k, 0.5)


def oracle_floor_eb(k, m, alpha: float, beta: float, flip: float = 0.0) -> float:
    """“真多数”面板（按人类**总体**倾向 q 的多数 o_i = 1{q_i > ½}，而不是 5 票样本多数）的 σ̂²_η 期望（**本文**，R1）。

    面板成员判定 y = o ⊕ Bern(f)（f = `flip`；f = 0 即 oracle，f > 0 即“以真多数为中心各自独立翻转”的零模型），
    与这 m 票的抽样独立（真 judge 看不到人类票）。成员间独立时两两乘积的期望 = (c − q̂)²，c = E[y | o] = f + (1−2f)o，
    故估计量（`formulas.shared_item_var`，按 judge 去均值、扣人类噪声）的期望为
        floor = mean_i[π_i(1−f−q̂_i)² + (1−π_i)(f−q̂_i)² − q̂_i(1−q̂_i)/(m_i−1)] − (mean_i(f + (1−2f)π_i − q̂_i))²
    π_i = `true_majority_prob`；第二项的平方用后验均值代入，忽略 O(1/n) 的方差项；成员翻转率不等时取其均值（二阶误差）。
    f = 0 且 π ∈ {0, 1} 与 q̂ 同侧时退化为 `binarization_floor`（样本多数 oracle）。样本多数在 4:1、5:0 项上与 q̂ 同侧、
    地板为 0；真多数在这些项上仍有 E[(o − q)²] > 0，地板因而更大。依赖 Beta 先验（模型口径）；
    (α, β) 由调用方用 `formulas.beta_binomial_fit` 在同一版本的项上拟合。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    qh = k / m
    pi = true_majority_prob(k, m, alpha, beta)
    hn = qh * (1 - qh) / (m - 1)
    t = pi * (1 - flip - qh) ** 2 + (1 - pi) * (flip - qh) ** 2 - hn
    return float(np.mean(t) - np.mean(flip + (1 - 2 * flip) * pi - qh) ** 2)


def deconvolve_flip(disagree: float, e: float) -> float:
    """以真多数为中心的独立翻转率 f（**本文**，R1 零模型校准）：观测到的“与样本多数不一致率” D = f + (1 − 2f)e，
    e = mean_i P(样本多数 ≠ 真多数) = mean_i |1{q̂_i>½} − π_i|，故 f = (D − e)/(1 − 2e)，截到 [0, ½)。"""
    return float(min(max((disagree - e) / (1 - 2 * e), 0.0), 0.4999))


def oracle_floor_bounds(P, m: int = 5, tol=0.0, grid: int = 401, n_t: int = 121, unanimous: bool = False) -> dict:
    """“真多数”oracle 面板的地板在 5 票数据下的**识别区间**（**本文**，R1；方法为二项混合的矩问题线性规划，
    即部分识别的标准做法：Manski 2003《Partial Identification of Probability Distributions》第 1 章）。

    设人类总体倾向 q 在项间服从未知分布 G，每项 m 票 k ~ Binom(m, q)。观测只确定票数分布 P(k) = ∫Binom(k; m, q)dG(q)，
    即 G 的前 m 阶矩；o = 1{q > ½}。所求为在所有与 P 相容（逐 k 误差 ≤ tol）的 G 上的上下确界：
      unanimous=False：Var_G(o − q) = E r² − (E[s·r])²，r = min(q, 1−q)，s·r = o − q
                       ——oracle 面板 σ²_η 的真值，也是 `formulas.shared_item_var` 作用于该面板时的期望（oracle 与票独立）；
      unanimous=True ：E[1{o ≠ 样本多数} | k ∈ {0, m}]——同一估计量只用全票项时在 oracle 面板上的期望（全票项 q̂ ∈ {0,1}，
                       人类噪声扣除项为 0，(o − q̂)² = 1{o 与全票方向相反}；按 judge 去均值的 −均值² 项略去，故为上界口径）。
    Var 的均方项非线性：把 t = E[s·r] 的取值范围切成 n_t 个带，每带内解两个 LP，取 min(min E r² − max t²) 与
    max(max E r² − min t²)——带宽带来 O(1/n_t) 的外包误差，区间偏保守（只会更宽）。
    `P`：长 m+1 的观测票数分布；`tol`：逐 k 的容差（标量或长 m+1，例如 1.96·SE）。不可行 → NaN。
    返回 `{"lo", "hi", "feasible"}`。"""
    from scipy.optimize import linprog
    from scipy.stats import binom
    g = np.linspace(0, 1, grid)
    A = binom.pmf(np.arange(m + 1)[:, None], m, g[None, :])
    P = np.asarray(P, float)
    tl = np.broadcast_to(np.asarray(tol, float), P.shape)
    Aub, bub = np.vstack([A, -A]), np.r_[P + tl, -(P - tl)]
    o = (g > 0.5).astype(float)
    if unanimous:
        w = A[0] + A[m]
        wrong = A[m] * (1 - o) + A[0] * o                     # P(全票且方向与真多数相反 | q)
        lo = linprog(wrong, A_ub=Aub, b_ub=bub, A_eq=np.ones((1, grid)), b_eq=[1], bounds=(0, None))
        hi = linprog(-wrong, A_ub=Aub, b_ub=bub, A_eq=np.ones((1, grid)), b_eq=[1], bounds=(0, None))
        if lo.status or hi.status:
            return {"lo": float("nan"), "hi": float("nan"), "feasible": False}
        pu = float(P[0] + P[m])                               # 分母取观测全票占比（与 ±tol 下的 LP 分母差 O(tol)）
        return {"lo": float(lo.fun / pu), "hi": float(-hi.fun / pu), "feasible": True}
    r2, sr = np.minimum(g, 1 - g) ** 2, o - g
    best_lo, best_hi = np.inf, -np.inf
    edges = np.linspace(sr.min(), sr.max(), n_t + 1)
    for t0, t1 in zip(edges[:-1], edges[1:]):             # t = E[s·r] 落在 [t0, t1] 的带内：外包（保守）区间
        Ab = np.vstack([Aub, sr, -sr])
        bb = np.r_[bub, t1, -t0]
        Ae = np.ones((1, grid))
        a = linprog(r2, A_ub=Ab, b_ub=bb, A_eq=Ae, b_eq=[1], bounds=(0, None))
        if a.status:
            continue
        b = linprog(-r2, A_ub=Ab, b_ub=bb, A_eq=Ae, b_eq=[1], bounds=(0, None))
        tmax2 = max(t0 * t0, t1 * t1)
        tmin2 = 0.0 if t0 <= 0 <= t1 else min(t0 * t0, t1 * t1)
        best_lo, best_hi = min(best_lo, a.fun - tmax2), max(best_hi, -b.fun - tmin2)
    ok = np.isfinite(best_lo)
    return {"lo": float(best_lo) if ok else float("nan"), "hi": float(best_hi) if ok else float("nan"), "feasible": bool(ok)}


def vote_dist_tol(k, m: int = 5, z: float = 1.959964) -> tuple:
    """观测票数分布 P̂(k) 与逐 k 容差 z·√(P̂(1−P̂)/n)（**标准**：二项比例的正态 SE；逐点而非联合，供 `oracle_floor_bounds`）。"""
    k = np.asarray(k, int)
    P = np.bincount(k, minlength=m + 1)[: m + 1] / max(k.size, 1)
    return P, z * np.sqrt(P * (1 - P) / max(k.size, 1))


def shared_error_excess(err, item, cell) -> dict:
    """同一项上两个 judge **同时**与人类多数票相反的频率，超出“按各自分层错误率独立出错”的部分（**本文**，R1：
    不依赖比例参照 q 的共享误差读数）。

        e_ij = 1{judge j 在项 i 上 ≠ 人类多数票}，f_c = mean(e | cell c)（cell = judge × 版本 × 共识层）
        coerr = mean_i Σ_{j≠j′} e_ij e_ij′ / (k_i(k_i−1))，null = mean_i Σ_{j≠j′} f_{c(ij)} f_{c(ij′)} / (k_i(k_i−1))
        excess = coerr − null    （= 各共识层内 judge 两两错误指示的协方差的加权均值）

    独立出错（给定 judge 与该项的共识层）时 E[excess] ≈ 0（f 用同一样本估计，差 O(1/n)）；excess > 0 即 judge 在同一批项上
    一起错的程度超出各自准确率与“分歧项更难”所能解释——这正是多数票去不掉的那部分。只用 k_i ≥ 2 的项。
    返回 `{"coerr", "null", "excess", "ratio", "n_items"}`（ratio = coerr / null）。"""
    e = np.asarray(err, float)
    _, ci = np.unique(np.asarray(cell), return_inverse=True)
    f = (np.bincount(ci, e) / np.bincount(ci))[ci]
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    k = np.bincount(ii).astype(float)
    S1, S2 = np.bincount(ii, e), np.bincount(ii, e * e)
    F1, F2 = np.bincount(ii, f), np.bincount(ii, f * f)
    ok = k >= 2
    if not ok.any():
        nan = float("nan")
        return {"coerr": nan, "null": nan, "excess": nan, "ratio": nan, "n_items": 0}
    den = k[ok] * (k[ok] - 1)
    co = float(np.mean((S1[ok] ** 2 - S2[ok]) / den))
    nu = float(np.mean((F1[ok] ** 2 - F2[ok]) / den))
    return {"coerr": co, "null": nu, "excess": co - nu, "ratio": co / nu if nu > 0 else float("nan"), "n_items": int(ok.sum())}


def oracle_coerror_eb(k, m, alpha: float, beta: float, flip: float = 0.0) -> dict:
    """“真多数”面板（成员 y = o ⊕ Bern(f)，o = 1{q > ½}，成员间独立）在 `shared_error_excess` 上的期望（**本文**，R1）。

        mis_i = |1{q̂_i > ½} − π_i|（真多数与样本多数相反的后验概率，π = `true_majority_prob`）
        P(e_ij = 1) = f + (1−2f)·mis_i，P(e_ij = e_ij′ = 1) = mis_i(1−f)² + (1−mis_i)f²
        coerr = mean_i P(两人同错)，null = mean_i f_c(i)²，f_c = 层内 mean P(e = 1)（层 = 少数票数 0 / 1 / ≥2）
    对应估计量用 judge × 版本 × 共识层的经验错误率给独立预期；这里所有成员同分布，层内即同一格。
    f_c 用期望代入（忽略 O(1/n)）。返回 `{"coerr", "null", "excess"}`。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    pi = true_majority_prob(k, m, alpha, beta)
    mis = np.abs(majority_oracle_votes(k / m) - pi)
    pe = flip + (1 - 2 * flip) * mis
    pp = mis * (1 - flip) ** 2 + (1 - mis) * flip ** 2
    lay = np.minimum(np.minimum(k, m - k), 2)
    _, li = np.unique(lay, return_inverse=True)
    fc = (np.bincount(li, pe) / np.bincount(li))[li]
    co, nu = float(pp.mean()), float((fc ** 2).mean())
    return {"coerr": co, "null": nu, "excess": co - nu}


def floor_excess(eta: float, eta_floor: float, denom: float) -> dict:
    """σ̂²_η 超出地板的部分与对应占比（**本文**，R1）：

        excess = σ̂²_η − σ̂²_η,floor；share = σ̂²_η / D；share_excess = excess / D

    D = 真实面板的 mean_j[Var_i(d_ij) − 人类噪声] = ev1 + σ²_ε（式 (4) 的分母，ev1 恒等相消；F1.1.2 的 Jshev 口径）。
    floor 取 oracle 面板（`binarization_floor`）或独立翻转零模型（`independent_flip_votes`）的 σ̂²_η。"""
    ex = eta - eta_floor
    return {"excess": float(ex), "share": float(eta / denom), "share_excess": float(ex / denom)}


# ================================================================ 数学家审阅复算 R8（v0.5.1 审阅 B1）：同错倍数的参照错误
# 撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:05
def majority_mismatch_prob(k, m, alpha: float, beta: float) -> np.ndarray:
    """mis_i = P(样本多数 ≠ 真多数 | k_i, m_i) = |1{q̂_i > ½} − π_i|（**本文**，R8；π_i = `true_majority_prob`，
    Beta(α, β) 先验下的后验概率）。与 122 的 eb_mis_unan、`oracle_coerror_eb` 里的 mis 同式。平票 → `ValueError`。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    return np.abs(majority_oracle_votes(k / m) - true_majority_prob(k, m, alpha, beta))


def truth_null_pair_prob(f_a, f_b, mis):
    """“给定真多数时两 judge 独立”零模型下，两人**同时**与样本多数相反的概率（**本文**，R8 闭式）。

    记 judge x 相对真多数的错误率 g_x，样本多数与真多数相反的概率 mis，judge 看不到人类票（判定与票的抽样独立）。
    judge 与样本多数相反 ⇔（真多数 = 样本多数 且 judge 判错真多数）或（两者相反 且 judge 判对真多数），故
        P(e_a = e_b = 1) = mis·(1−g_a)(1−g_b) + (1−mis)·g_a g_b，
        P(e_x = 1) = f_x = g_x + (1 − 2g_x)·mis  ⇒  g_x = (f_x − mis)/(1 − 2mis)。
    把 g 代入并化简（f 为观测边际错误率，mis 为常数时）：
        T(mis) = [f_a f_b + (1 − 2f_a − 2f_b)·mis(1−mis)] / (1 − 2mis)²,
        dT/dmis = (1 − 2f_a)(1 − 2f_b) / (1 − 2mis)³ > 0   （f_a, f_b, mis < ½）。
    mis = 0 时 T = f_a f_b（原“独立出错”预期）；T 关于 mis 单调增，故 mis 只知在区间里时，零模型的同错预期在上端点最大、
    观测/预期 的比值在上端点最小（最坏情形）。可行域为 mis ≤ min(f_a, f_b)（g ≥ 0）；越界时零模型与该 judge 的边际错误率不相容。"""
    fa, fb, m_ = (np.asarray(x, float) for x in (f_a, f_b, mis))
    return (fa * fb + (1 - 2 * fa - 2 * fb) * m_ * (1 - m_)) / (1 - 2 * m_) ** 2


def _truth_rates(e: np.ndarray, cell, mis: np.ndarray) -> tuple:
    """逐格 f_c = mean(e | c)、m̄_c = mean(mis | c)、g_c = (f_c − m̄_c)/(1 − 2m̄_c)（截到 [0, ½)）→ (逐行 f, 逐行 g, 截断格数, 格数)。"""
    _, ci = np.unique(np.asarray(cell), return_inverse=True)
    n = np.bincount(ci).astype(float)
    f = np.bincount(ci, e) / n
    mb = np.bincount(ci, mis) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (f - mb) / (1 - 2 * mb)
    bad = ~np.isfinite(g) | (g < 0) | (g >= 0.5)
    g = np.clip(np.where(np.isfinite(g), g, 0.0), 0.0, 0.4999)
    return f[ci], g[ci], int(bad.sum()), int(len(n))


def coerror_truth_null(err, item, cell, mis) -> dict:
    """judge 两两同时与人类**样本**多数相反的频率，对两种零模型的倍数（**本文**，R8；修正 `shared_error_excess` 的参照错误）。

        e_ij = 1{judge j 在项 i 上 ≠ 样本多数}；coerr = mean_i Σ_{j≠j′} e_ij e_ij′ / (k_i(k_i−1))（同 `shared_error_excess`）
        原零模型（默认样本多数 = 真值）：null_indep = mean_i Σ_{j≠j′} f_c(ij) f_c(ij′) / (k_i(k_i−1))，f_c = mean(e | cell)
        真多数零模型（给定真多数时 judge 独立，judge 相对真多数的错误率 g_c 在格内为常数、与 mis_i 无关）：
            P(e_ij = e_ij′ = 1) = mis_i (1−g_c)(1−g_c′) + (1−mis_i) g_c g_c′，
            g_c 由格内边际校准：f_c = g_c + (1 − 2g_c)·m̄_c，m̄_c = mean(mis | c) ⇒ g_c = (f_c − m̄_c)/(1 − 2m̄_c)；
            null_truth = mean_i Σ_{j≠j′} P(e_ij = e_ij′ = 1) / (k_i(k_i−1))
        ratio_indep = coerr / null_indep（122 的 ceu_ratio），ratio_truth = coerr / null_truth，
        ref_inflation = null_truth / null_indep（只由参照错误带来的同错倍数）。
    全票项上若 5 票全票与人类总体真多数相反（概率 mis_i），任何两个都判对真多数的 judge 会同时“与全票相反”，
    故即使 judge 之间在给定真多数时独立，coerr 也大于 null_indep；ratio_truth 扣掉这一参照错误。
    mis ≡ 0 时 g = f、null_truth = null_indep（退化为原比值）。mis 为常数时逐对项即 `truth_null_pair_prob`，
    null_truth 关于 mis 单调增（LP 最坏情形取 mis 的上端点）。
    `mis`：逐行（同一项各行相同；可为标量，例如 LP 上端点）。f_c < m̄_c（judge 的边际错误率低于参照错误率）的格
    零模型不可行，g 截到 0，计入 n_cells_clipped。只用 k_i ≥ 2 的项。
    返回 {coerr, null_indep, null_truth, ratio_indep, ratio_truth, excess_truth, ref_inflation, mis_mean, g_mean,
    f_mean, n_items, n_cells, n_cells_clipped}。"""
    e = np.asarray(err, float)
    ms = np.broadcast_to(np.asarray(mis, float), e.shape).astype(float)
    f, g, n_clip, n_cell = _truth_rates(e, cell, ms)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    k = np.bincount(ii).astype(float)
    ok = k >= 2
    nan = float("nan")
    if not ok.any():
        return {x: nan for x in ("coerr", "null_indep", "null_truth", "ratio_indep", "ratio_truth", "excess_truth",
                                 "ref_inflation", "mis_mean", "g_mean", "f_mean")} | {"n_items": 0, "n_cells": n_cell,
                                                                                     "n_cells_clipped": n_clip}
    pair = lambda x: (np.bincount(ii, x) ** 2 - np.bincount(ii, x * x))[ok]      # Σ_{j≠j′} x_j x_j′（逐项）
    den = k[ok] * (k[ok] - 1)
    mi = (np.bincount(ii, ms) / k)[ok]
    co = float(np.mean(pair(e) / den))
    ni = float(np.mean(pair(f) / den))
    nt = float(np.mean((mi * pair(1 - g) + (1 - mi) * pair(g)) / den))
    div = lambda a, b: a / b if b > 0 else nan
    return {"coerr": co, "null_indep": ni, "null_truth": nt, "ratio_indep": div(co, ni), "ratio_truth": div(co, nt),
            "excess_truth": co - nt, "ref_inflation": div(nt, ni), "mis_mean": float(mi.mean()), "g_mean": float(g.mean()),
            "f_mean": float(f.mean()), "n_items": int(ok.sum()), "n_cells": n_cell, "n_cells_clipped": n_clip}


def pairwise_coerror(err, item, judge, cell, mis) -> dict:
    """`coerror_truth_null` 的逐对版本（**本文**，R8）：对每一对 judge (a, b)，只在两人都有判定的项上
        coerr_ab = mean_i e_ia e_ib，null_indep_ab = mean_i f_ia f_ib，
        null_truth_ab = mean_i [mis_i (1−g_ia)(1−g_ib) + (1−mis_i) g_ia g_ib]
    （f、g 的格内校准同 `coerror_truth_null`；cell 通常为 judge × 版本，跨版本合并时每行仍用本版本的率）。
    同一 (项, judge) 只能有一行，否则 `ValueError`。每项 judge 齐全时，逐对量在非对角线上的均值 = `coerror_truth_null` 的同名量。
    返回 {coerr, null_indep, null_truth, ratio_indep, ratio_truth, n}，均为 J × J 矩阵（对角线 NaN；J = judge 码的个数）。"""
    e = np.asarray(err, float)
    ms = np.broadcast_to(np.asarray(mis, float), e.shape).astype(float)
    f, g, _, _ = _truth_rates(e, cell, ms)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    _, jj = np.unique(np.asarray(judge), return_inverse=True)
    n_i, n_j = int(ii.max()) + 1, int(jj.max()) + 1
    if len(set(zip(ii.tolist(), jj.tolist()))) != len(e):
        raise ValueError("pairwise_coerror：同一 (项, judge) 出现多行")
    mat = lambda x: np.bincount(ii * n_j + jj, x, minlength=n_i * n_j).reshape(n_i, n_j)
    M, E, Fm, G = mat(np.ones_like(e)), mat(e), mat(f), mat(g)
    mi = np.bincount(ii, ms, minlength=n_i) / np.maximum(np.bincount(ii, minlength=n_i), 1)
    A = M - G                                                   # (1 − g)·在场
    n = M.T @ M
    with np.errstate(divide="ignore", invalid="ignore"):
        co = E.T @ E / n
        ni = Fm.T @ Fm / n
        nt = ((mi[:, None] * A).T @ A + ((1 - mi)[:, None] * G).T @ G) / n
        out = {"coerr": co, "null_indep": ni, "null_truth": nt, "ratio_indep": co / ni, "ratio_truth": co / nt, "n": n}
    for x in out.values():
        np.fill_diagonal(x, np.nan)
    return out


# ================================================================ 数学家审阅复算 R9（v0.5.1 审阅 M1）：地板参照
# 撰写者：develop agent（数学家审阅复算）　时间：2026-10-19 20:15
def excess_diff_bounds(d_lo: float, d_hi: float, floor_k, floor_g) -> dict:
    """改写前后“超出地板部分”之差在地板只知区间时的外包区间（**本文**，R9）。

        Δex = (η̂_k − F_k) − (η̂_g − F_g) = Δη̂ − (F_k − F_g)，F_v ∈ [lo_v, hi_v]（如 `oracle_floor_bounds` 的识别区间）
        ⇒ Δex ∈ [d_lo − (hi_k − lo_g), d_hi − (lo_k − hi_g)]
    `d_lo, d_hi`：Δη̂ 的区间（点估计时两者相等，bootstrap CI 时为抽样 × 识别的合并外包）；`floor_*`：(lo, hi)。
    两版本的地板独立取最坏（识别区间不联合约束），故偏保守。任一地板为 None → 两端 NaN。返回 {"lo", "hi"}。"""
    if floor_k is None or floor_g is None:
        return {"lo": float("nan"), "hi": float("nan")}
    (lk, hk), (lg, hg) = floor_k, floor_g
    return {"lo": float(d_lo - (hk - lg)), "hi": float(d_hi - (lk - hg))}


# ================================================================ 数学家复审复算 R11（v0.6 复审 NB1）：σ²_η = 0 面板的零点
# 撰写者：develop agent（数学家复审复算）　时间：2026-10-19 22:55
# 记号：r_i = q̂_i − q_i（人类抽样误差，带符号）；o_i = 1{q̂_i > ½}（样本多数）；u_i = |o_i − q_i|
# （倾向恰为 q_i 的 judge 与样本多数相反的概率；全票项上 u = |r|）。q_i | k_i ~ Beta(α + k_i, β + m_i − k_i)。
def posterior_ref_moments(k, m, alpha: float, beta: float) -> dict:
    """Beta-二项后验下 r = q̂ − q 与 u = |o − q| 的一、二阶矩（**标准**：Beta 分布的矩；本文用于 R11 零点）。

        A = α + β + m，E[q|k] = (α+k)/A，E[q²|k] = (α+k)(α+k+1)/(A(A+1))
        r1 = E[r|k] = q̂ − E[q|k]，r2 = E[r²|k] = q̂² − 2q̂E[q|k] + E[q²|k]
        u1 = E[u|k] = o(1 − E[q|k]) + (1−o)E[q|k]，u2 = E[u²|k] = o(1 − 2E[q|k] + E[q²|k]) + (1−o)E[q²|k]
    全票项（q̂ ∈ {0, 1}）上 u = |r|，故 u2 = r2。平票（q̂ = ½）→ `ValueError`（无样本多数）。
    返回 {"r1", "r2", "u1", "u2", "eq", "eq2"}（逐项数组）。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    qh = k / m
    o = majority_oracle_votes(qh)
    A = alpha + beta + m
    eq = (alpha + k) / A
    eq2 = (alpha + k) * (alpha + k + 1) / (A * (A + 1))
    return {"r1": qh - eq, "r2": qh * qh - 2 * qh * eq + eq2, "u1": o * (1 - eq) + (1 - o) * eq,
            "u2": o * (1 - 2 * eq + eq2) + (1 - o) * eq2, "eq": eq, "eq2": eq2}


def sigma0_eta_null(k, m, alpha: float, beta: float) -> dict:
    """σ²_η = 0 面板在给定项集上的 σ̂²_η 期望（**本文**，R11；v0.6 复审 NB1 的零点）。

    σ²_η = 0 面板：p_ij = q_i + μ_j + ξ_ij，ξ 跨 judge 独立、与 q 独立、均值 0（p_j = q 是 μ = ξ = 0 的特例）；
    给定项时各 judge 判定条件独立、与人类票独立。于是 d_ij = y_ij − q̂_i 满足 E[d_ij | q_i] = μ_j − r_i + ξ_ij，
    按 judge 去均值后 j ≠ j′ 的乘积期望为 (r_i − r̄)² 的项均（ξ、判定噪声跨 judge 独立，乘积期望 0；μ_j 被去均值消掉），故
        E[σ̂²_η | 这些项] ≈ mean_i (r2_i − h_i) − (mean_i r1_i)²，h_i = q̂_i(1−q̂_i)/(m_i−1)（O(1/n) 略，同 `oracle_floor_eb`）
    第一项就是 `selection_noise_bias`：k 按边际 Beta-二项分布出现（不选题）时 Σ_k P(k)(r2 − h) = 0、Σ_k P(k) r1 = 0，
    零点为 0——人类噪声扣除项无偏；按 q̂ 选出全票项时 h = 0 而 r2 > 0，σ²_η = 0 的面板也给出正的 σ̂²_η = E[r²|全票] − (E[r|全票])²。
    R8 的零模型（judge 相对真多数的错误率 g 在格内恒定）把 judge 判定当作只依赖 1{q > ½}，漏掉了全票项内 q 的离散，
    不含这种面板。(α, β) 由调用方在同一版本的全部项上拟合（`formulas.beta_binomial_fit`）。
    返回 {"eta0", "r2", "h", "r1sq", "n"}：eta0 = 零点，r2 = mean r2（全票项上即同错零点 E[u²|全票]），h = mean h，r1sq = (mean r1)²。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    pm = posterior_ref_moments(k, m, alpha, beta)
    qh = k / m
    h = qh * (1 - qh) / (m - 1)
    r2, hh, r1sq = float(pm["r2"].mean()), float(h.mean()), float(pm["r1"].mean() ** 2)
    return {"eta0": r2 - hh - r1sq, "r2": r2, "h": hh, "r1sq": r1sq, "n": int(k.size)}


def sigma0_coerror_null(err, item, cell, u1, u2, sign=None) -> dict:
    """judge 两两同时与人类样本多数相反的频率对 σ²_η = 0 零点的倍数（**本文**，R11；修正 R8 `coerror_truth_null` 的零点）。

        e_ij = 1{y_ij ≠ 样本多数}，coerr = mean_i Σ_{j≠j′} e_ij e_ij′ / (k_i(k_i−1))（同 `coerror_truth_null`，只用 k_i ≥ 2 的项）
    两种零点（给定 q 时各 judge 条件独立、与人类票独立；σ²_η = 0）：
      N1  p_j = q：c_ij = P(e_ij = 1 | q_i) = u_i，P(e_a = e_b = 1 | q) = u²       ⇒ null_q = mean_i u2_i
      N2  p_j = q + μ_j（μ_j 为格内常数的整体偏移，σ²_η 仍为 0）：c_ij = u_i − s_i μ_j，s_i = 2o_i − 1，
          E[c_a c_b | k] = u2 − s(μ_a + μ_b)·u1 + μ_aμ_b；μ_c 由格内边际校准 f_c = ū_c − μ_c s̄_c（ū_c = mean(u1 | c)，
          s̄_c = mean(s | c)）反解，使每个 judge 的边际错误率与实测相同。两 judge 同格且 s ≡ 1 时
          null = f_a f_b + (mean u2 − ū²)：原“独立出错”的边际积再加上 u 在项间（及后验内）的离散——R8 漏掉的正是这一项。
          线性矩近似：μ_j ≠ 0 时 q + μ_j 在 q 靠近 0/1 处越出 [0, 1]（N2 只匹配矩，不是处处合法的倾向）。
          |s̄_c| < 0.2 的格 μ 不可校准，取 0，计入 n_cells_uncal。
    N1 不校准边际错误率：若 judge 在这些项上比“照人类倾向随机判”更准（f < ū），N1 的预期同错偏大、比值偏小；N2 校准后相反。
    二者都不是界，按“依赖零点”并报。
    退化：u 在各项相同、后验退化为点（u2 = u1²）、s ≡ 1 时 N2 = f_a f_b（退回原“独立出错”零模型）；μ = 0 时 N2 = N1。
    `u1`、`u2`：逐行（同一项各行相同，`posterior_ref_moments`；LP 时可传标量）；`sign`：逐行 s_i（缺省全 1）。
    返回 {coerr, null_q, null_mu, ratio_q, ratio_mu, excess_q, excess_mu, u1_mean, u2_mean, mu_mean, f_mean,
          n_items, n_cells, n_cells_uncal}。"""
    e = np.asarray(err, float)
    a1 = np.broadcast_to(np.asarray(u1, float), e.shape).astype(float)
    a2 = np.broadcast_to(np.asarray(u2, float), e.shape).astype(float)
    sg = np.ones_like(e) if sign is None else np.broadcast_to(np.asarray(sign, float), e.shape).astype(float)
    mu, fr, n_cell, n_bad = shift_calibrate(e, cell, a1, sg)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    k = np.bincount(ii).astype(float)
    ok = k >= 2
    nan = float("nan")
    keys = ("coerr", "null_q", "null_mu", "ratio_q", "ratio_mu", "excess_q", "excess_mu", "u1_mean", "u2_mean",
            "mu_mean", "f_mean")
    base = {"n_cells": n_cell, "n_cells_uncal": n_bad}
    if not ok.any():
        return {x: nan for x in keys} | {"n_items": 0} | base
    S1 = lambda x: np.bincount(ii, x)
    pair = lambda x: (S1(x) ** 2 - S1(x * x))[ok]                                   # Σ_{j≠j′} x_j x_j′
    den = k[ok] * (k[ok] - 1)
    m1, m2, si = (S1(a1) / k)[ok], (S1(a2) / k)[ok], (S1(sg) / k)[ok]
    co = float(np.mean(pair(e) / den))
    nq = float(np.mean(m2))
    nm = float(np.mean(m2 - si * m1 * 2 * (k[ok] - 1) * S1(mu)[ok] / den + pair(mu) / den))
    div = lambda a, b: a / b if b > 0 else nan
    return {"coerr": co, "null_q": nq, "null_mu": nm, "ratio_q": div(co, nq), "ratio_mu": div(co, nm),
            "excess_q": co - nq, "excess_mu": co - nm, "u1_mean": float(m1.mean()), "u2_mean": nq,
            "mu_mean": float(mu.mean()), "f_mean": float(fr.mean()), "n_items": int(ok.sum())} | base


def shift_calibrate(err, cell, u1, sign, min_abs_sign: float = 0.2) -> tuple:
    """N2 零点的格内整体偏移 μ_c（**本文**，R11）：f_c = ū_c − μ_c·s̄_c ⇒ μ_c = (ū_c − f_c)/s̄_c。

    f_c = mean(e | c)（实测与样本多数相反的比例），ū_c = mean(u1 | c)，s̄_c = mean(s | c)，s = 2·1{q̂ > ½} − 1。
    含义：倾向 p = q + μ_c 的 judge（σ²_η = 0）在格 c 上的期望错误率恰为实测 f_c。|s̄_c| < `min_abs_sign` 的格 μ 不可校准，取 0。
    返回 (逐行 μ, 逐行 f, 格数, 不可校准格数)。"""
    e, a1, sg = (np.asarray(x, float) for x in (err, u1, sign))
    _, ci = np.unique(np.asarray(cell), return_inverse=True)
    n = np.bincount(ci).astype(float)
    fc, uc, sc = np.bincount(ci, e) / n, np.bincount(ci, a1) / n, np.bincount(ci, sg) / n
    bad = np.abs(sc) < min_abs_sign
    mu_c = np.where(bad, 0.0, (uc - fc) / np.where(bad, 1.0, sc))
    return mu_c[ci], fc[ci], int(len(n)), int(bad.sum())


def sigma0_unan_bounds(P, m: int = 5, tol=0.0, grid: int = 401, n_t: int = 121) -> dict:
    """全票项上 σ²_η = 0 零点的**识别区间**（**本文**，R11 / R13；LP 写法同 `oracle_floor_bounds`：Manski 2003 第 1 章）。

    q ~ G（未知），k ~ Binom(m, q)；只知 P(k) = ∫Binom(k; m, q)dG（逐 k 容差 tol）。全票权重 w(q) = q^m + (1−q)^m：
        E[u² | 全票] = ∫[(1−q)²q^m + q²(1−q)^m] dG / P(全票)                 （同错零点 N1；线性，单个 LP）
        E[r  | 全票] = ∫[(1−q)q^m − q(1−q)^m] dG / P(全票)
        Var(r | 全票) = E[u² | 全票] − (E[r | 全票])²                         （σ̂²_η 零点；非线性，按 t = E[r|全票] 切 n_t 带外包）
    分母取观测全票占比 P̂(0) + P̂(m)（与 ±tol 下的 LP 分母差 O(tol)，同 `oracle_floor_bounds`）。
    tol = 0（实际传 1e-4 防数值不可行）给**锐识别集**：只有当 P̂ 恰为某个二项混合时可行，抽样误差会使它不可行（如实返回 feasible=False）；
    tol = 1.96·SE（`vote_dist_tol`）给逐 k 放宽的集合——**不是识别集**，含一部分抽样误差、未重抽，只作敏感性。
    返回 {"r2": [lo, hi] | None, "var": [lo, hi] | None, "feasible"}。"""
    from scipy.optimize import linprog
    from scipy.stats import binom
    g = np.linspace(0, 1, grid)
    A = binom.pmf(np.arange(m + 1)[:, None], m, g[None, :])
    P = np.asarray(P, float)
    tl = np.broadcast_to(np.asarray(tol, float), P.shape)
    Aub, bub = np.vstack([A, -A]), np.r_[P + tl, -(P - tl)]
    Ae, be_ = np.ones((1, grid)), [1.0]
    pu = float(P[0] + P[m])
    if pu <= 0:
        return {"r2": None, "var": None, "feasible": False}
    u2w = ((1 - g) ** 2 * A[m] + g ** 2 * A[0]) / pu
    rw = ((1 - g) * A[m] - g * A[0]) / pu
    lo = linprog(u2w, A_ub=Aub, b_ub=bub, A_eq=Ae, b_eq=be_, bounds=(0, None))
    hi = linprog(-u2w, A_ub=Aub, b_ub=bub, A_eq=Ae, b_eq=be_, bounds=(0, None))
    if lo.status or hi.status:
        return {"r2": None, "var": None, "feasible": False}
    best_lo, best_hi = np.inf, -np.inf
    edges = np.linspace(rw.min(), rw.max(), n_t + 1)
    for t0, t1 in zip(edges[:-1], edges[1:]):
        Ab, bb = np.vstack([Aub, rw, -rw]), np.r_[bub, t1, -t0]
        a = linprog(u2w, A_ub=Ab, b_ub=bb, A_eq=Ae, b_eq=be_, bounds=(0, None))
        if a.status:
            continue
        b = linprog(-u2w, A_ub=Ab, b_ub=bb, A_eq=Ae, b_eq=be_, bounds=(0, None))
        tmax2 = max(t0 * t0, t1 * t1)
        tmin2 = 0.0 if t0 <= 0 <= t1 else min(t0 * t0, t1 * t1)
        best_lo, best_hi = min(best_lo, a.fun - tmax2), max(best_hi, -b.fun - tmin2)
    var = [float(best_lo), float(best_hi)] if np.isfinite(best_lo) else None
    return {"r2": [float(lo.fun), float(-hi.fun)], "var": var, "feasible": True}


def _beta_nodes(a: float, b: float, n: int) -> np.ndarray:
    """Beta(a, b) 的等概率中点分位（n 个节点、等权）：E h(q) ≈ mean h(q_t)（**标准**：分位数中点求积）。"""
    from scipy.stats import beta as Bd
    return Bd.ppf((np.arange(n) + 0.5) / n, a, b)


def _poibin_major(p: np.ndarray) -> np.ndarray:
    """P(Σ_j Bern(p_j) > K/2)，`p`：(..., K)（K 奇数）的 Poisson-二项上尾（**标准**：逐个卷积的动态规划）。"""
    p = np.asarray(p, float)
    K = p.shape[-1]
    dist = np.zeros(p.shape[:-1] + (K + 1,))
    dist[..., 0] = 1.0
    for j in range(K):
        pj = p[..., j][..., None]
        nxt = dist * (1 - pj)
        nxt[..., 1:] += dist[..., :-1] * pj
        dist = nxt
    return dist[..., K // 2 + 1:].sum(-1)


def sigma0_majority_agreement(k, m, alpha: float, beta: float, K: int, shift=None, n_nodes: int = 2000) -> np.ndarray:
    """σ²_η = 0 面板上 K 个 judge 的多数票与人类**样本**多数一致的概率（逐项期望；**本文**，R11“投票能不能消掉”的零点）。

        N1（shift=None）：成员 y ~ Bern(q)、给定 q 条件独立 ⇒ P(多数判满足 | k) = P(BetaBin(K, α+k, β+m−k) > K/2)（闭式）
        N2（shift = 长 K 的整体偏移 μ_j，`shift_calibrate`）：成员判满足的概率 clip(q + μ_j, 0, 1)，多数为 Poisson-二项上尾
            （`_poibin_major`），对 q 的后验 Beta(α+k, β+m−k) 用 `n_nodes` 个分位中点求积
        一致率 = o·P(多数 = 1 | k) + (1−o)·(1 − P(多数 = 1 | k))，o = 1{q̂ > ½}
    K = 1、N1 时 = 1 − u1（`posterior_ref_moments`）；μ = 0 时 N2 = N1（求积误差内）；后验退化为点 q 时 N1 = 二项上尾。
    K 须为奇数；按 (k, m) 去重计算。返回与 k 等长的数组。"""
    from scipy.stats import betabinom
    if K % 2 == 0:
        raise ValueError("K 须为奇数")
    k, m = np.asarray(k, float), np.asarray(m, float)
    o = majority_oracle_votes(k / m)
    km = np.stack([k, m], 1)
    uq, inv = np.unique(km, axis=0, return_inverse=True)
    pm = np.empty(len(uq))
    if shift is not None:
        mu = np.asarray(shift, float)
        if mu.shape != (K,):
            raise ValueError("shift 须为长 K 的数组")
    for c, (kk, mm) in enumerate(uq):
        a, b = alpha + kk, beta + mm - kk
        if shift is None:
            pm[c] = betabinom.sf(K // 2, K, a, b)
        else:
            qn = _beta_nodes(a, b, n_nodes)
            pm[c] = float(_poibin_major(np.clip(qn[:, None] + mu[None, :], 0.0, 1.0)).mean())
    p1 = pm[np.asarray(inv).ravel()]
    return o * p1 + (1 - o) * (1 - p1)


# ================================================================ 数学家复审复算 R12（v0.6 复审 NM1）：σ̂²_η 的地板分解
# 撰写者：develop agent（数学家复审复算）　时间：2026-10-19 23:00
def pair_cross_mean(a, b, item, judge) -> float:
    """按 judge 去均值后、同一项上不同 judge 的交叉乘积均值（**本文**，R12；`formulas.shared_item_var` 的双线性形式）：

        B(a, b) = mean_i Σ_{j≠j′} ã_ij b̃_ij′ / (k_i(k_i−1))，ã = a − mean(a | judge)，只用 k_i ≥ 2 的项
    B(d, d) − mean 人类噪声 = `shared_item_var(d)`；B 对两个参数都线性（去均值是线性运算），故可逐项拆分。可用项 < 2 → NaN。"""
    ac, _ = F._center_by_judge(a, judge)
    bc, _ = F._center_by_judge(b, judge)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    k = np.bincount(ii).astype(float)
    ok = k >= 2
    if ok.sum() < 2:
        return float("nan")
    s = (np.bincount(ii, ac) * np.bincount(ii, bc) - np.bincount(ii, ac * bc))[ok]
    return float(np.mean(s / (k[ok] * (k[ok] - 1))))


def eta_floor_decomposition(y, q_hat, item, judge, human_noise) -> dict:
    """σ̂²_η = 样本多数地板 + 交叉项 + 相对多数的同错协方差（**本文**，R12；v0.6 复审 NM1）。

        d = y − q̂ = a + b，a = o − q̂（o = 1{q̂ > ½}，对同项所有 judge 相同），b = y − o ∈ {−1, 0, 1}
        σ̂²_η = B(d, d) − h̄ = [B(a, a) − h̄] + [B(a, b) + B(b, a)] + B(b, b)           （`pair_cross_mean`，逐位恒等）
        floor = B(a, a) − h̄：判定换成样本多数时的 σ̂²_η（122 的 oracle 地板；judge 齐全时 = `binarization_floor`）
        cov   = B(b, b)：带符号的“与样本多数相反”指示 b 在 judge 间的协方差（按 judge 去均值）——相对样本多数的同错协方差
        cross = B(a, b) + B(b, a)：分歧项上 judge 与多数相反（b ≠ 0）时 d 朝 q̂ 一侧回落，a 与 b 异号，交叉项为负
    含义：σ̂²_η − floor = cross + cov；cross 是大负数，故 σ̂²_η − floor ≈ 0 或 < 0 不说明 judge 没有共有误差，
    “显著低于地板”也只是 cross 的绝对值大于 cov。全票项上 a ≡ 0，floor = cross = 0，cov = σ̂²_η。
    `y`：0/1 单次判定；`q_hat`：逐行 q̂（无平票）；`judge`：分组码（版本内为 judge，跨版本为 judge × 版本）；
    `human_noise`：逐行 q̂(1−q̂)/(m−1)。返回 {"eta", "floor", "cross", "cov", "resid"}（resid = eta − 三项和，应为 0）。"""
    y, q = np.asarray(y, float), np.asarray(q_hat, float)
    a = majority_oracle_votes(q) - q
    b = y - majority_oracle_votes(q)
    eta = F.shared_item_var(y - q, item, judge, human_noise)
    hbar = eta["noise_human"]
    floor = pair_cross_mean(a, a, item, judge) - hbar
    cross = pair_cross_mean(a, b, item, judge) + pair_cross_mean(b, a, item, judge)
    cov = pair_cross_mean(b, b, item, judge)
    e = eta["sigma2_eta"]
    return {"eta": e, "floor": floor, "cross": cross, "cov": cov, "resid": e - floor - cross - cov}


def floor_decomposition_null(k, m, alpha: float, beta: float) -> dict:
    """σ²_η = 0 面板（p_j = q、给定项 judge 条件独立、与票独立）上 `eta_floor_decomposition` 三项的期望（**本文**，R12）。

    记 a = o − q̂（给定 k 为常数），e_b = E[b | k] = E[q | k] − o，u2 = E[(q − o)² | k]（`posterior_ref_moments`）。
    j ≠ j′ 时 E[b_j b_j′ | k] = E[(q − o)² | k] = u2（给定 q 两 judge 独立、E[b | q] = q − o），E[a b_j | k] = a·e_b，故（逐项等权，
    按 judge 去均值的修正取项均之积，O(1/n) 略，同 `sigma0_eta_null`）：
        floor_0 = mean(a² − h) − (mean a)²            （= 实测 floor，与 judge 无关）
        cross_0 = 2[mean(a·e_b) − mean(a)·mean(e_b)]
        cov_0   = mean(u2) − (mean e_b)²
        eta_0   = floor_0 + cross_0 + cov_0 = `sigma0_eta_null`(k, m)["eta0"]   （a + (q − o) = −r 的展开，代数恒等）
    实测 cov − cov_0 即“相对样本多数的同错协方差”超出 σ²_η = 0 面板的部分；cross 同理。`k`、`m`：逐项（一项一个）。
    返回 {"floor0", "cross0", "cov0", "eta0", "n"}。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    qh = k / m
    o = majority_oracle_votes(qh)
    pm = posterior_ref_moments(k, m, alpha, beta)
    a, eb = o - qh, pm["eq"] - o
    h = qh * (1 - qh) / (m - 1)
    fl = float(np.mean(a * a - h) - a.mean() ** 2)
    cr = float(2 * (np.mean(a * eb) - a.mean() * eb.mean()))
    cv = float(pm["u2"].mean() - eb.mean() ** 2)
    return {"floor0": fl, "cross0": cr, "cov0": cv, "eta0": fl + cr + cv, "n": int(k.size)}


# ================================================================ 数学家第三轮复审复算 R14（v0.7 复审 TB1 / TM1 / TM2 / t3）
# 撰写者：develop agent（数学家第三轮复审复算）　时间：2026-10-20 13:05
# 记号：o = 1{q̂ > ½}（样本多数）；D_K = 1 − A_K（K 个 judge 多数票与样本多数的不一致率）；mis = P(样本多数 ≠ 真多数 | k)。
# N3（校准零点）：judge j 的倾向 p_j = g_{a_j}(q)，g_a(q) = expit(a·logit q)，给定 q 各 judge 条件独立、与人类票独立；
# a_j 使 judge j 在该项集上的单次一致率等于实测（a = 1 即 N1；a → ∞ 即“真多数判定者”）。σ²_η 在 a ≠ 1 时 > 0，但 judge 间无条件相关。
def logit_slope_response(q, a):
    """N3 的共同响应曲线族 g_a(q) = expit(a·logit q)（**本文**，R14）。g_a(½) = ½，a > 0 时 g_a(q) > ½ ⇔ q > ½；
    a = 1 → g = q（N1）；a > 1 比人更果断；a → ∞ → 1{q > ½}（真多数判定者）；a → 0 → ½。q 截到 (1e-12, 1 − 1e-12)。"""
    from scipy.special import expit
    q = np.clip(np.asarray(q, float), 1e-12, 1 - 1e-12)
    return expit(np.asarray(a, float) * np.log(q / (1 - q)))


def posterior_nodes(k, m, alpha: float, beta: float, n_nodes=400) -> dict:
    """按 (k, m) 去重的后验 Beta(α + k, β + m − k) 求积节点（**标准**；本文 R14 / R15 用）。
    `n_nodes`：int → 等概率分位中点、等权（`_beta_nodes`，R14 原口径）；str "seg:<order>" → 几何分级网格上的复合 Gauss
    （`beta_posterior_quadrature`，R15 / 第四轮复审 u1：强偏斜后验下收敛）。
    返回 {"inv"：行 → 去重码，"nodes"：(U, T)，"w"：(U, T) 权（每行和为 1；中点口径为 None = 等权），
    "o"：(U,) 样本多数，"k"、"m"：(U,)}。平票 → `ValueError`。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    uq, inv = np.unique(np.stack([k, m], 1), axis=0, return_inverse=True)
    if isinstance(n_nodes, str):
        qw = [beta_posterior_quadrature(alpha + kk, beta + mm - kk, n_nodes) for kk, mm in uq]
        T = len(qw[0][0]) if qw else 1
        nodes = np.stack([x[0] for x in qw]) if qw else np.zeros((0, T))
        w = np.stack([x[1] for x in qw]) if qw else np.zeros((0, T))
    else:
        nodes = np.stack([_beta_nodes(alpha + kk, beta + mm - kk, n_nodes) for kk, mm in uq]) if len(uq) else np.zeros((0, n_nodes))
        w = None
    return {"inv": np.asarray(inv).ravel(), "nodes": nodes, "w": w, "o": majority_oracle_votes(uq[:, 0] / uq[:, 1]),
            "k": uq[:, 0], "m": uq[:, 1]}


def _node_mean(X: np.ndarray, w) -> np.ndarray:
    """沿节点轴（axis 1）的加权平均；w = None（中点口径）时为 X.mean(1)，与 R14 逐位相同。X：(U, T, ...)，w：(U, T)。"""
    if w is None:
        return X.mean(1)
    return np.einsum("ut,ut...->u...", w, X)


def slope_agreement(k, m, alpha: float, beta: float, a: float, n_nodes: int = 400) -> np.ndarray:
    """倾向 g_a(q) 的单个 judge 与样本多数一致的逐行期望 o·E[g_a(q)|k] + (1 − o)(1 − E[g_a(q)|k])（**本文**，R14）。
    a = 1 时 = 1 − u1（`posterior_ref_moments`，求积误差内）。"""
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    G = _node_mean(logit_slope_response(pn["nodes"], a), pn["w"])
    A = pn["o"] * G + (1 - pn["o"]) * (1 - G)
    return A[pn["inv"]]


def calibrate_logit_slopes(k, m, judge, agree, alpha: float, beta: float, n_nodes: int = 400,
                           bounds: tuple = (1e-3, 200.0), common: bool = False) -> dict:
    """N3 的逐 judge 校准（**本文**，R14 / TB1）：求 a_j 使 mean_{i ∈ j 的行} A_i(a_j) = mean_{i ∈ j 的行} agree_ij，
    A_i(a) = `slope_agreement`。`common=True` 时所有 judge 共用一个 a（审稿人的 L 零点：使面板平均单次一致率等于实测）。
    A(a) 在 a → 0 时 → ½、a → ∞ 时 → 1 − mean mis（真多数判定者）；目标落在 [A(lo), A(hi)] 外时取端点并计入 n_uncal
    （更准于真多数判定者的 judge 不可能由条件独立面板产生）。brentq 求根（xtol 1e-10）。
    `judge`：逐行分组码；`agree`：逐行 0/1。返回 {"judges"：排序后的码，"a"：(J,)，"target"、"fitted"：(J,)，"n_uncal"}。"""
    from scipy.optimize import brentq
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    L = np.log(np.clip(pn["nodes"], 1e-12, 1 - 1e-12) / (1 - np.clip(pn["nodes"], 1e-12, 1 - 1e-12)))
    o = pn["o"]
    U = len(o)
    ju, ji = np.unique(np.asarray(judge), return_inverse=True)
    groups = [np.arange(len(ji))] if common else [np.flatnonzero(ji == c) for c in range(len(ju))]
    agree = np.asarray(agree, float)

    from scipy.special import expit

    def A_u(a):
        G = _node_mean(expit(a * L), pn["w"])
        return o * G + (1 - o) * (1 - G)

    a_out, tg, ft, bad = [], [], [], 0
    for rows in groups:
        w = np.bincount(pn["inv"][rows], minlength=U).astype(float)
        w /= w.sum()
        t = float(agree[rows].mean())
        h = lambda a: float(w @ A_u(a)) - t
        lo, hi = h(bounds[0]), h(bounds[1])
        if lo >= 0:
            a, bad = bounds[0], bad + 1
        elif hi <= 0:
            a, bad = bounds[1], bad + 1
        else:
            a = brentq(h, bounds[0], bounds[1], xtol=1e-10)
        a_out.append(a)
        tg.append(t)
        ft.append(h(a) + t)
    rep = (lambda x: np.repeat(x, len(ju))) if common else (lambda x: x)
    return {"judges": ju, "a": rep(np.array(a_out)), "target": rep(np.array(tg)), "fitted": rep(np.array(ft)), "n_uncal": bad}


def calibrated_majority_agreement(k, m, alpha: float, beta: float, a_vec, n_nodes: int = 400) -> np.ndarray:
    """N3 面板（成员倾向 g_{a_j}(q)，给定 q 条件独立）上 K = len(a_vec) 个 judge 的多数票与样本多数一致的逐行概率（**本文**，R14）：
        P(多数 = 1 | k) = E[ PoiBin上尾(g_{a_1}(q), …, g_{a_K}(q)) | k ]（`_poibin_major`，对后验分位中点求积）
        一致率 = o·P + (1 − o)(1 − P)
    a ≡ 1 时 = `sigma0_majority_agreement`（N1，求积误差内）；K = 1 时 = `slope_agreement`。K 须为奇数。
    `n_nodes`：int = 分位中点（R14）；"seg:<order>" = 几何分级复合 Gauss（R15 / u1，见 `posterior_nodes`）。"""
    a_vec = np.atleast_1d(np.asarray(a_vec, float))
    if a_vec.size % 2 == 0:
        raise ValueError("K 须为奇数")
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    return _majority_agreement_nodes(pn, a_vec)[pn["inv"]]


def _majority_agreement_nodes(pn: dict, a_vec: np.ndarray) -> np.ndarray:
    """`calibrated_majority_agreement` 的去重层：给定 `posterior_nodes` 的结果，返回 (U,) 的一致率（节点可复用于多个子集）。"""
    g = logit_slope_response(pn["nodes"][:, :, None], a_vec[None, None, :])           # (U, T, K)
    P = _node_mean(_poibin_major(g), pn["w"])
    return pn["o"] * P + (1 - pn["o"]) * (1 - P)


def majority_limit_agreement(k, m, alpha: float, beta: float) -> np.ndarray:
    """A∞ = 1 − mis（**本文**，R14 / TB1）：给定 q 条件独立、且每个成员的倾向满足 g_j(q) > ½ ⇔ q > ½ 的面板（N1、N3 都是），
    K → ∞ 时多数票 → 1{mean_j g_j(q) > ½} = 1{q > ½}（大数定律），与样本多数的一致率 → 1 − mis，
    mis = `majority_mismatch_prob`。D∞ = mean mis 是任何这样的面板都消不掉的“参照错误”。N2（q + μ_j 平移）不满足该条件，不适用。"""
    return 1.0 - majority_mismatch_prob(k, m, alpha, beta)


def reducible_elimination(d1: float, dK: float, d_inf: float) -> dict:
    """多数票消除比例与“可消部分的消除比例”（**本文**，R14 / TB1）：

        elim       = (D_1 − D_K) / D_1                 （v0.7 的 1 − keep）
        share      = (D_1 − D∞) / D_1                  （单个 judge 的不一致里可被条件独立投票消掉的份额）
        red_elim   = (D_1 − D_K) / (D_1 − D∞)          （可消部分被消掉的比例）
        恒等式：elim = red_elim × share
    D∞ = mean mis（`majority_limit_agreement`）。真多数判定者面板 D_1 = D_K = D∞：elim = 0，red_elim 为 0/0（定义退化，返回 NaN）。
    elim 的零点依赖单个 judge 的准确度（D_1）；red_elim 扣掉了不可消部分，条件独立面板的 red_elim 随 K 增大 → 1。
    D_1 − D∞ ≤ 1e-12 → red_elim = NaN。返回 {"elim", "share", "red_elim"}。"""
    d1, dK, di = float(d1), float(dK), float(d_inf)
    nan = float("nan")
    elim = (d1 - dK) / d1 if d1 > 0 else nan
    share = (d1 - di) / d1 if d1 > 0 else nan
    red = (d1 - dK) / (d1 - di) if d1 - di > 1e-12 else nan
    return {"elim": elim, "share": share, "red_elim": red}


def calibrated_pair_moments(k, m, alpha: float, beta: float, a_by_judge, n_nodes: int = 400) -> dict:
    """N3 下按 (k, m) 去重的一、二阶条件矩（**本文**，R14）：b_j = y_j − o，给定 k，
        beta_mean[u, j] = E[g_j(q) − o | k_u]，M[u, j, j′] = E[(g_j(q) − o)(g_j′(q) − o) | k_u]   （j ≠ j′ 时 = E[b_j b_j′ | k]）
    g_j − o 与 g_j′ − o 同号（都与 o 反向），故 M 也是“两人都与样本多数相反”的条件概率 E[c_j c_j′ | k]，c = |g − o|。
    a ≡ 1 时 M[u, j, j′] = u2（`posterior_ref_moments`）。返回 {"inv", "beta_mean"：(U, J)，"M"：(U, J, J)}。"""
    a = np.asarray(a_by_judge, float)
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    B = logit_slope_response(pn["nodes"][:, :, None], a[None, None, :]) - pn["o"][:, None, None]   # (U, T, J)
    if pn["w"] is None:
        return {"inv": pn["inv"], "beta_mean": B.mean(1), "M": np.einsum("utj,utl->ujl", B, B) / B.shape[1]}
    return {"inv": pn["inv"], "beta_mean": _node_mean(B, pn["w"]), "M": np.einsum("ut,utj,utl->ujl", pn["w"], B, B)}


def _item_presence(item, judge, n_judge: int) -> tuple:
    """行 → (逐项在场矩阵 (n_item, J)，逐项首行下标，逐项 judge 数)。同一 (项, judge) 多行 → `ValueError`。"""
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    jj = np.asarray(judge, int)
    P = np.zeros((ii.max() + 1, n_judge))
    np.add.at(P, (ii, jj), 1.0)
    if P.max() > 1:
        raise ValueError("同一 (项, judge) 出现多行")
    first = np.full(ii.max() + 1, -1)
    first[ii[::-1]] = np.arange(len(ii))[::-1]
    return P, first, P.sum(1)


def calibrated_coerror_null(k, m, item, judge, alpha: float, beta: float, a_by_judge, n_nodes: int = 400) -> dict:
    """judge 两两同时与样本多数相反的 N3 零点（**本文**，R14 / TM2；N1 的 `sigma0_coerror_null` null_q 是 a ≡ 1 的特例）：
        null_i = Σ_{j≠j′ ∈ 在场} M[i, j, j′] / (k_i(k_i−1))，null = mean_{i: k_i ≥ 2} null_i
    （M = `calibrated_pair_moments`；按项内在场的 judge 求和，judge 缺失照实处理）。`k`、`m`、`item`、`judge`：逐行；
    `judge` 为 0..J−1 的整数码，J = len(a_by_judge)。返回 {"null", "n_items"}。"""
    a = np.asarray(a_by_judge, float)
    P, first, kk = _item_presence(item, judge, len(a))
    ok = kk >= 2
    if not ok.any():
        return {"null": float("nan"), "n_items": 0}
    k, m = np.asarray(k, float)[first[ok]], np.asarray(m, float)[first[ok]]
    pm = calibrated_pair_moments(k, m, alpha, beta, a, n_nodes)
    M = pm["M"][pm["inv"]]
    Pk = P[ok]
    off = np.einsum("ij,ijl,il->i", Pk, M, Pk) - np.einsum("ij,ijj->i", Pk, M)
    return {"null": float(np.mean(off / (kk[ok] * (kk[ok] - 1)))), "n_items": int(ok.sum())}


def calibrated_floor_decomposition_null(k, m, item, judge, alpha: float, beta: float, a_by_judge, n_nodes: int = 400) -> dict:
    """N3 面板上 `eta_floor_decomposition` 三项的期望（**本文**，R14 / t3；a ≡ 1 且 judge 齐全时 = `floor_decomposition_null`）。

    a_i = o_i − q̂_i（给定 k 为常数）；β_ij = E[b_ij | k] = E[g_j(q) | k] − o；C_ijj′ = M_ijj′ − β_ij β_ij′（给定 k 的条件协方差）。
    按 judge 去均值的乘积期望（去均值修正取期望之积，O(1/n) 略，同 `floor_decomposition_null`）：
        E[b̃_ij b̃_ij′] ≈ C_ijj′ + β̃_ij β̃_ij′，β̃ = β − mean(β | judge)
    故（B = `pair_cross_mean`，逐行、含 judge 缺失）：
        floor0 = B(a, a) − h̄（= 实测 floor）
        cross0 = B(a, β) + B(β, a)
        cov0   = mean_i Σ_{j≠j′} C_ijj′ / (k_i(k_i−1)) + B(β, β)
        eta0   = floor0 + cross0 + cov0
    `k`、`m`、`item`、`judge`（0..J−1 整数码）：逐行；q̂ = k/m。返回 {"floor0", "cross0", "cov0", "eta0", "n"}。"""
    a_j = np.asarray(a_by_judge, float)
    k, m = np.asarray(k, float), np.asarray(m, float)
    jj = np.asarray(judge, int)
    qh = k / m
    ar = majority_oracle_votes(qh) - qh
    hn = qh * (1 - qh) / (m - 1)
    pm = calibrated_pair_moments(k, m, alpha, beta, a_j, n_nodes)
    br = pm["beta_mean"][pm["inv"], jj]
    P, first, kk = _item_presence(item, jj, len(a_j))
    ok = kk >= 2
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    hbar = float(np.mean((np.bincount(ii, hn) / kk)[ok]))
    floor0 = pair_cross_mean(ar, ar, item, jj) - hbar
    cross0 = pair_cross_mean(ar, br, item, jj) + pair_cross_mean(br, ar, item, jj)
    u = pm["inv"][first[ok]]
    bm = pm["beta_mean"][u]
    C = pm["M"][u] - bm[:, :, None] * bm[:, None, :]
    Pk = P[ok]
    off = np.einsum("ij,ijl,il->i", Pk, C, Pk) - np.einsum("ij,ijj->i", Pk, C)
    cov0 = float(np.mean(off / (kk[ok] * (kk[ok] - 1)))) + pair_cross_mean(br, br, item, jj)
    return {"floor0": float(floor0), "cross0": float(cross0), "cov0": cov0, "eta0": float(floor0 + cross0 + cov0), "n": int(ok.sum())}


# ================================================================ 数学家第四轮复审复算 R15（v0.8 复审 UM1 / u1 / u3 / u4 / u5）
# 撰写者：develop agent（数学家第四轮复审复算）　时间：2026-10-20 16:05
# u1：全票项后验 Beta(α + 5, β)（β ≈ 0.11–0.21）的质量贴在 q = 1，决定 D_9 / D∞ 的是 q < ½ 的薄尾，400 个等概率分位中点
# 在那里只有寥寥几个点。改用几何分级网格上的复合 Gauss（端点段 Gauss–Jacobi）（`beta_posterior_quadrature`），
# 经 `posterior_nodes(n_nodes="seg:<order>")` 接入 R14 的全部 N3 函数（int 口径不变，R14 数字可原样复现）。
def _graded_mesh(levels_end: int = 34, levels_mid: int = 8, ratio: float = 0.2) -> np.ndarray:
    """r ∈ [0, ½] 上的双向几何分级网格（**标准**：hp 求积的几何网格）：以 ¼ 为中心，向 0 端为 ¼·ratio^k（k = 0..levels_end），
    向 ½ 端为 ½ − ¼·ratio^k（k = 0..levels_mid）；最内段 [0, ¼·ratio^levels_end] 留给 Gauss–Jacobi。返回升序断点（含 0 与 ½）。"""
    lo = 0.25 * ratio ** np.arange(levels_end, -1, -1)
    hi = 0.5 - 0.25 * ratio ** np.arange(1, levels_mid + 1)
    return np.r_[0.0, lo, hi, 0.5]


def beta_posterior_quadrature(a: float, b: float, spec="seg:12") -> tuple:
    """Beta(a, b) 期望 E h(q) 的求积节点与权（**标准**：几何分级网格上的复合 Gauss 求积；本文 R15 / u1 用）。

    以 q = ½ 为界分两半，各半记 r = q 或 1 − q ∈ [0, ½]，在 `_graded_mesh` 上逐段求积：
        最内段 [0, ε]（ε = ¼·0.2³⁴ ≈ 4e−25）：∫ r^{e−1} φ(r) dr 用权 (1 + x)^{e−1} 的 Gauss–Jacobi（e = a 或 b），精确吸收端点幂奇性；
        其余段（向 0 与向 ½ 两侧都按 0.2 的比例几何加密）：Gauss–Legendre，被积为完整密度 r^{e−1}(1 − r)^{e′−1}/B(a, b)·h。
    几何加密使端点的 r^{e−1}（e 可 < 1）与 h 自身的幂型奇性（如 g_a(q) ≈ q^a，a < 1）、以及 q = ½ 附近的陡变（a 大时 g_a 的跳变）
    都得到按指数收敛的精度——等概率分位中点在全票项后验 Beta(α + 5, β)（β ≈ 0.11–0.21）的 q < ½ 薄尾只有几个点（u1）。
    `spec`："seg:<order>"（每段节点数，缺省 12）。权在对数尺度上算、按 Σw = 1 归一。
    适用：a + b 不太大（本项目后验 a + b ≤ 8）；后验极集中（如 a + b ~ 10⁶）时改用分位中点（`posterior_nodes` 传 int）。
    返回 (nodes, weights)。"""
    from scipy.special import betaln, roots_jacobi
    s = str(spec)
    if not s.startswith("seg:") or not s[4:].isdigit():
        raise ValueError("spec 须为 'seg:<order>'")
    order = int(s[4:])
    if a <= 0 or b <= 0 or order < 1:
        raise ValueError("a、b > 0，order ≥ 1")
    lB = betaln(a, b)
    xl, wl = np.polynomial.legendre.leggauss(order)
    edges = _graded_mesh()
    nodes, lws = [], []
    for side in (0, 1):                                   # side 0：r = q；side 1：r = 1 − q
        ex, ot = (a, b) if side == 0 else (b, a)
        for c, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            hw = (hi - lo) / 2
            if c == 0:                                    # ∫_0^ε r^{ex−1} φ dr = (ε/2)^{ex} ∫ (1 + x)^{ex−1} φ(ε(1 + x)/2) dx
                x, w = roots_jacobi(order, 0.0, ex - 1.0)
                r = hw * (1 + x)
                lw = np.log(w) + ex * np.log(hw) + (ot - 1) * np.log1p(-r) - lB
            else:
                r = lo + hw * (1 + xl)
                lw = np.log(wl * hw) + (ex - 1) * np.log(r) + (ot - 1) * np.log1p(-r) - lB
            nodes.append(r if side == 0 else 1.0 - r)
            lws.append(lw)
    q, lw = np.concatenate(nodes), np.concatenate(lws)
    w_ = np.exp(lw - lw.max())
    return q, w_ / w_.sum()


def _row_weights(pn: dict) -> np.ndarray:
    """`posterior_nodes` 的去重码 → 逐 (k, m) 的行权（和为 1），使 w @ f_u = mean_i f_{inv(i)}。"""
    w = np.bincount(pn["inv"], minlength=len(pn["o"])).astype(float)
    return w / w.sum()


def subset_majority_disagreement(Y, q_hat, subsets) -> float:
    """实测 D_K 的子集平均（**本文**，R15 / UM1 的 K 曲线）：D̄_K = mean_{S ∈ subsets} [1 − A(S)]，
    A(S) = `formulas.ensemble_majority_agreement`（|S| 个 judge 的多数票与人类样本多数一致率）。`subsets` 的大小须相同且为奇数。"""
    return float(1.0 - np.mean(F.ensemble_majority_agreement(Y, q_hat, subsets)))


def calibrated_subset_disagreement(k, m, alpha: float, beta: float, a_vec, subsets, n_nodes="seg:12") -> float:
    """零点 III 下 D_K 的子集平均（**本文**，R15 / UM1）：D̄_K⁰ = mean_S mean_i [1 − A_i(a_S)]，A_i(a_S) =
    `calibrated_majority_agreement`（成员为子集 S 的 judge，斜率取 a_vec[S]；给定 q 条件独立）。节点按 (k, m) 去重后各子集复用。
    与 `subset_majority_disagreement` 同项、同子集，K = 1 且 a 逐 judge 校准时两者按构造相等。"""
    a_vec = np.asarray(a_vec, float)
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    w = _row_weights(pn)
    vals = []
    for s in subsets:
        if len(s) % 2 == 0:
            raise ValueError("子集大小须为奇数")
        vals.append(1.0 - float(w @ _majority_agreement_nodes(pn, a_vec[list(s)])))
    return float(np.mean(vals))


def further_drop(d_k0: float, d_k1: float) -> float:
    """K 曲线从 K₀ 到 K₁（K₁ > K₀）的“再降比例”1 − D_{K₁}/D_{K₀}（**本文**，R15 / UM1）。D_{K₀} ≤ 0 → NaN。
    条件独立面板上 D_K 随 K 单调降向 D∞，再降比例 > 0；共享偏差使多出的不一致不随 K 减少，再降比例偏小。"""
    d0, d1 = float(d_k0), float(d_k1)
    return 1.0 - d1 / d0 if d0 > 0 else float("nan")


def slope_agreement_by_stratum(k, m, judge, agree, alpha: float, beta: float, a_by_judge, n_nodes="seg:12",
                               m_full: int = 5) -> dict:
    """按票数分层的形状诊断（**本文**，R15）：m = m_full 的行按少数票数 s = min(k, m − k) 分层（m = 5：s = 0/1/2 即 5:0、4:1、3:2），
    每层比较实测单 judge 不一致率 mean(1 − agree) 与零点 III 曲线族的预测 mean(1 − A_i(a_j))（A = `slope_agreement`，
    a_j 取 a_by_judge[judge]，通常在全部项上校准）。曲线族形状正确时各层 obs ≈ pred；
    `judge`：0..J−1 整数码。返回 {"strata"：s 列表，"n"、"obs"、"pred"：同长数组}。"""
    k, m = np.asarray(k, float), np.asarray(m, float)
    jj, agree = np.asarray(judge, int), np.asarray(agree, float)
    a = np.asarray(a_by_judge, float)
    keep = m == m_full
    pred = np.full(k.size, np.nan)
    for j in np.unique(jj[keep]):
        r = np.flatnonzero(keep & (jj == j))
        pred[r] = 1.0 - slope_agreement(k[r], m[r], alpha, beta, a[j], n_nodes)
    s = np.minimum(k, m - k)
    st = sorted({int(x) for x in s[keep]})
    n = np.array([int((keep & (s == x)).sum()) for x in st])
    obs = np.array([float(np.mean(1 - agree[keep & (s == x)])) for x in st])
    pr = np.array([float(np.mean(pred[keep & (s == x)])) for x in st])
    return {"strata": st, "n": n, "obs": obs, "pred": pr}


def slope_elimination_curve(k, m, alpha: float, beta: float, a_grid, K: int = 9, n_nodes="seg:12") -> dict:
    """共用斜率 a 的零点 III 面板随 a 的曲线（**本文**，R15 / u3）：逐 a 求 D_1(a)、D_K(a)（K 个 judge 共用 a）、
    D∞（与 a 无关，`majority_limit_agreement`）与 elim / share / red（`reducible_elimination`）。
    elim 关于 a 不单调：a → 0 时成员 → ½ 硬币，D_1 = D_K = ½，elim → 0；a → ∞ 时成员 → 真多数判定者，D_1 = D_K = D∞，elim → 0。
    返回 {"a"、"d1"、"dK"、"elim"、"share"、"red"：同长数组，"dinf"，"a_peak"、"elim_peak"（网格上的最大值）}。"""
    ag = np.asarray(a_grid, float)
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    w = _row_weights(pn)
    dinf = float(np.mean(1 - majority_limit_agreement(k, m, alpha, beta)))
    out = {x: [] for x in ("d1", "dK", "elim", "share", "red")}
    for a in ag:
        d1 = 1.0 - float(w @ _majority_agreement_nodes(pn, np.array([a])))
        dK = 1.0 - float(w @ _majority_agreement_nodes(pn, np.full(K, a)))
        r = reducible_elimination(d1, dK, dinf)
        for x, v in (("d1", d1), ("dK", dK), ("elim", r["elim"]), ("share", r["share"]), ("red", r["red_elim"])):
            out[x].append(v)
    res = {x: np.array(v) for x, v in out.items()} | {"a": ag, "dinf": dinf}
    i = int(np.nanargmax(res["elim"]))
    return res | {"a_peak": float(ag[i]), "elim_peak": float(res["elim"][i])}


def coin_band_response(q, c: float):
    """不可识别反例的响应曲线（**本文**，R15 / UM1）：g_c(q) = ½（|q − ½| < c），否则 1{q > ½}。倾向只是 q 的函数、
    给定 q 条件独立，但在“人类较不清楚”的带内像抛硬币。成员倾向逐点 ∈ {0, ½, 1} ⇒ 任意奇数 K 的多数票分布与单个成员相同，D_K = D_1，elim = 0。"""
    q = np.asarray(q, float)
    return np.where(np.abs(q - 0.5) < c, 0.5, (q > 0.5).astype(float))


def lapse_response(q, eps: float):
    """独立失误面板的响应曲线（**本文**，R15）：g_ε(q) = ε + (1 − 2ε)·1{q > ½}（真多数判定者以概率 ε 独立判反，失误率与清晰度无关）。"""
    q = np.asarray(q, float)
    return eps + (1 - 2 * eps) * (q > 0.5)


def response_family_disagreement(k, m, alpha: float, beta: float, g_fn, Ks=(1, 9), n_nodes="seg:12") -> dict:
    """任意共同响应曲线 g(q)（K 个成员相同、给定 q 条件独立）下的 D_K（**本文**，R15 / UM1）：
        D_K = mean_i [ o_i (1 − P_K,i) + (1 − o_i) P_K,i ]，P_K,i = E[ Binom 上尾(K, g(q)) | k_i ]
    g = `logit_slope_response`(·, a) 时与 `calibrated_majority_agreement` 相同。返回 {K: D_K}。"""
    pn = posterior_nodes(k, m, alpha, beta, n_nodes)
    w = _row_weights(pn)
    g = np.clip(np.asarray(g_fn(pn["nodes"]), float), 0.0, 1.0)
    out = {}
    for K in Ks:
        if K % 2 == 0:
            raise ValueError("K 须为奇数")
        P = _node_mean(_poibin_major(np.repeat(g[:, :, None], K, 2)), pn["w"])
        out[int(K)] = float(w @ (pn["o"] * (1 - P) + (1 - pn["o"]) * P))
    return out


def calibrate_response_family(k, m, alpha: float, beta: float, family, d1_target: float, bounds: tuple,
                              n_nodes="seg:12", d1_fn=None, tol: float = 1e-7) -> dict:
    """单参数响应曲线族 family(q, θ) 的校准（**本文**，R15；R16 / 第五轮复审 v4 修订）：brentq 求 θ 使 D_1(θ) = d1_target。
    D_1(θ) 缺省按 `response_family_disagreement` 求积；`d1_fn`（θ → D_1 的闭式，如硬币带族的 `coin_band_disagreement`）给定时用闭式。
    D_1(θ) 须在 bounds 两端异号；目标在范围外 → 取近端并 ok = False。
    R16 / v4：brentq 只保证在 θ 的一个变号点停下——D_1(θ) 有跳跃（硬币带族在 |q − ½| = c 处间断，固定求积节点下 D_1(c) 是阶梯函数）时
    停在跳跃点上而 |D_1 − 目标| 并不小；故 **只有 |D_1(θ) − d1_target| ≤ tol 才置 ok = True**。返回 {"theta", "d1", "ok"}。"""
    from scipy.optimize import brentq
    if d1_fn is None:
        d1_fn = lambda t: response_family_disagreement(k, m, alpha, beta, lambda q: family(q, t), (1,), n_nodes)[1]
    h = lambda t: d1_fn(t) - d1_target
    lo, hi = h(bounds[0]), h(bounds[1])
    if lo * hi > 0:
        t = bounds[0] if abs(lo) < abs(hi) else bounds[1]
        return {"theta": float(t), "d1": float(h(t) + d1_target), "ok": False}
    t = brentq(h, bounds[0], bounds[1], xtol=1e-12)
    d1 = float(h(t) + d1_target)
    return {"theta": float(t), "d1": d1, "ok": bool(abs(d1 - d1_target) <= tol)}


def coin_band_disagreement(k, m, alpha: float, beta: float, c: float) -> float:
    """硬币带族 g_c 的 D_1（= 任意奇数 K 的 D_K）的闭式（**本文**，R16 / 第五轮复审 v4）：后验 q ~ Beta(α + k, β + m − k)，
        E g_c = P(q > ½ + c) + ½·P(|q − ½| < c)，D_1 = mean_i [o_i (1 − E_i g) + (1 − o_i) E_i g]，o = 样本多数。
    取代固定求积节点下的阶梯函数 D_1(c)（g_c 在 |q − ½| = c 处间断，brentq 停在节点跳跃点上）。c ∈ [0, ½]。"""
    from scipy.special import betainc
    k, m = np.asarray(k, float), np.asarray(m, float)
    a, b = alpha + k, beta + m - k
    hi = 1.0 - betainc(a, b, min(0.5 + c, 1.0))
    mid = betainc(a, b, min(0.5 + c, 1.0)) - betainc(a, b, max(0.5 - c, 0.0))
    eg = hi + 0.5 * mid
    o = majority_oracle_votes(k / m)
    return float(np.mean(o * (1 - eg) + (1 - o) * eg))


# ================================================================ 数学家第五轮复审复算 R16（v0.9 复审 v2）：不设形状时零点的确界
# 撰写者：develop agent（数学家第五轮复审复算）　时间：2026-10-20 21:40
# 面板：全部 judge（与全部版本）共用一条响应曲线 g(q)，给定 q 条件独立；g 单调不减、与人类同侧（q < ½ ⇒ g ≤ ½，q > ½ ⇒ g ≥ ½）；
# 约束：按票数分层（5:0 / 4:1 / 3:2）的单 judge 不一致率等于实测或落在区间内。离散化：g 取 q 网格（`shape_q_grid`）上的
# 分段常数，第 s 段取值 g_s。所有目标与约束都是可分离函数 Φ(g) = c₀ + Σ_s Σ_r C_rs ψ_r(g_s)，C = aᵀM（`shape_functional`），
# 分层约束只含 ψ = x，是 g 的线性函数；单调 + 同侧是线性链约束 ⇒ 可行集 P 是多面体。
# 结构：ψ_r 在每一半上的凹凸已知——x 线性；x²、(1 − x)² 凸；T_K（K ≥ 3）在 [0, ½] 凸、在 [½, 1] 凹（T_K″ ∝ (x(1−x))^{n−1}(1 − 2x)）。
# 故每段 φ_s = φ_s^∪（凸部分）+ φ_s^∩（凹部分），按系数符号逐项归类。确界（`shape_free_bound`，空间分支定界，Horst & Tuy 1996
# 《Global Optimization》第 IV 篇凸最大化 / DC 规划的矩形剖分分支定界）：
#   上界：结点（值盒 l ≤ g ≤ u）上 φ^∪ ≤ 弦、φ^∩ ≤ 任意切线（全局有效），LP max Σ_s [弦_s(g_s) + τ_s]，τ_s ≤ 切线，s.t. P ∩ 盒
#         ⇒ LP 值 ≥ 该盒内 Φ 的最大值（严格，与切线多少无关；切线在 LP 解处按 Kelley 切平面逐轮补）。
#   下界：LP 解本身满足 P 的全部约束 ⇒ Φ(g_LP) 是可行值。
#   分支：取弦缺口 弦_s(g_s) − φ_s^∪(g_s) 最大的段，在 g_s 处把盒一分为二并按单调性传播；子盒之并 = 父盒 ⇒ 未剪结点的最大 LP 值是
#         全局严格上界。盒缩小时弦缺口 → 0，上下界收敛。目标只有凹部分时（凸规划，如 inf D_9）根结点的切平面即收敛到精确最优。
#   比值（消除比例 1 − D_9/D_1、再降比例 1 − D_9/D_5）：sup N/D ≥ t ⇔ sup (N − tD) ≥ 0（D > 0），二分 t（`shape_free_ratio_bound`）。
# 报 [可行值, 严格上界]。确界只对给定网格上的分段常数类成立；网格嵌套加密时该类单调扩大，确界单调变化，以加密序列报收敛。
SHAPE_BASIS = ("x", "x2", "omx2", "T3", "T5", "T7", "T9")    # ψ_r：x、x²、(1 − x)²、T_K(x) = P(Binom(K, x) ≥ (K + 1)/2)
_SHAPE_CURV = {"x": (0, 0), "x2": (1, 1), "omx2": (1, 1), "T3": (1, -1), "T5": (1, -1), "T7": (1, -1), "T9": (1, -1)}  # (下半, 上半) 曲率符号


def shape_basis(x, deriv: int = 0) -> np.ndarray:
    """ψ_r(x) 及一阶导（**标准**）：T_K(x) = I_x((K+1)/2, (K+1)/2)（正则化不完全 Beta），T_K′(x) = K·C(K−1, n)·xⁿ(1−x)ⁿ，n = (K−1)/2。
    返回 (len(SHAPE_BASIS), …)。"""
    from scipy.special import betainc, comb
    x = np.asarray(x, float)
    if deriv == 0:
        out = [x, x ** 2, (1 - x) ** 2] + [betainc((K + 1) / 2, (K + 1) / 2, x) for K in (3, 5, 7, 9)]
    else:
        out = [np.ones_like(x), 2 * x, -2 * (1 - x)]
        out += [K * comb(K - 1, (K - 1) // 2) * (x * (1 - x)) ** ((K - 1) // 2) for K in (3, 5, 7, 9)]
    return np.stack(out)


def shape_q_grid(ab, n_levels: int = 20, n_uniform: int = 40, extra=()) -> dict:
    """R16 的 q 网格与逐后验段概率（**本文**，R16）。`ab`：后验 Beta(A_u, B_u) 参数列表（按 (版本, k) 去重）。
    断点 = [0, 1] 上 n_uniform 等分 ∪ 每个后验的 i/n_levels 分位点（i = 1..n_levels−1）∪ extra，以 ½ 为界：下半用 q、上半用 r = 1 − q
    表示（全票后验的质量离 q = 1 只有 1e−20 量级，double 下 1 − r 丢精度）。n_levels、n_uniform 同时加倍 ⇒ 断点嵌套（类单调扩大）。
    段概率 M[u, s] 用正则化不完全 Beta 闭式（上半 I_r(B, A)），每行和为 1。
    返回 {"M"：(U, S) 按 q 升序，"upper"：(S,) bool（段在 q > ½），"q_edges"：(S + 1,) 断点（上半由 r 换算，仅作展示）}。"""
    from scipy.special import betainc, betaincinv
    p = np.arange(1, n_levels) / n_levels
    u = np.linspace(0, 1, n_uniform + 1)
    ex = np.asarray(extra, float)
    lo, hi = [u[u <= 0.5], ex[ex <= 0.5]], [(1 - u)[u >= 0.5], (1 - ex)[ex >= 0.5]]
    for a, b in ab:
        ql = betaincinv(a, b, p)
        rr = betaincinv(b, a, 1 - p)
        lo.append(ql[ql < 0.5])
        hi.append(rr[(ql >= 0.5) & (rr < 0.5)])
    el = np.unique(np.r_[np.concatenate(lo), 0.0, 0.5])
    er = np.unique(np.r_[np.concatenate(hi), 0.0, 0.5])
    M = np.array([np.r_[np.diff(betainc(a, b, el)), np.diff(betainc(b, a, er))[::-1]] for a, b in ab])
    M = np.clip(M, 0.0, None)
    M /= M.sum(1, keepdims=True)
    return {"M": M, "upper": np.r_[np.zeros(len(el) - 1, bool), np.ones(len(er) - 1, bool)],
            "q_edges": np.r_[el, (1 - er[::-1])[1:]]}


def shape_functional(o, w, K: int = 1, kind: str = "dk") -> tuple:
    """可分离泛函 Φ(g) = c₀ + Σ_u Σ_r a[u, r]·E_u ψ_r(g(q)) 的系数（**本文**，R16）。`o`：(U,) 各后验组的样本多数，`w`：(U,) 组权（和为 1）。
      kind="dk"：D_K = Σ_u w_u [o_u − (2o_u − 1) E_u T_K(g)]（K 个成员共用 g、给定 q 条件独立的多数票与样本多数的不一致率，
                 与 `response_family_disagreement` 同式；T_1(x) = x）；
      kind="coerr"：两两同错零点 Σ_u w_u E_u[(g − o_u)²]（共用 g 时任一对 judge 的 `calibrated_pair_moments` M_jj′）。
    返回 (c₀, a：(U, len(SHAPE_BASIS)))。泛函可线性组合：`shape_combine`。"""
    o, w = np.asarray(o, float), np.asarray(w, float)
    a = np.zeros((o.size, len(SHAPE_BASIS)))
    if kind == "dk":
        a[:, SHAPE_BASIS.index("x" if K == 1 else f"T{K}")] = -w * (2 * o - 1)
        return float(w @ o), a
    if kind == "coerr":
        a[:, SHAPE_BASIS.index("omx2")] = w * o
        a[:, SHAPE_BASIS.index("x2")] = w * (1 - o)
        return 0.0, a
    raise ValueError(kind)


def shape_combine(*terms) -> tuple:
    """Σ_i t_i·Φ_i（`terms`：(t_i, 泛函) 对）。"""
    c0 = sum(t * f[0] for t, f in terms)
    a = sum(t * f[1] for t, f in terms)
    return float(c0), a


def shape_eval(fun: tuple, M: np.ndarray, g) -> float:
    """阶梯函数 g（每段一个值）上的 Φ(g) = c₀ + Σ_r Σ_s (aᵀM)_rs ψ_r(g_s)（**本文**，R16）。"""
    return float(fun[0] + np.sum((fun[1].T @ M) * shape_basis(np.asarray(g, float))))


def shape_constraint_violation(grid: dict, cons, g) -> float:
    """阶梯函数 g 对“单调 + 同侧 + [0, 1] + cons”的最大违反量（**本文**，R16）。`cons`：[(泛函, lo, hi)]。"""
    g = np.asarray(g, float)
    v = [float(np.max(-np.diff(g), initial=0.0)), float(np.max(np.where(grid["upper"], 0.5 - g, g - 0.5))),
         float(-g.min()), float(g.max() - 1)]
    for f, lo, hi in cons:
        c = shape_eval(f, grid["M"], g)
        v.append(max(lo - c, c - hi))
    return max(0.0, *v)


def _split_parts(C: np.ndarray, upper: np.ndarray) -> tuple:
    """逐段把 Σ_r C_rs ψ_r 分成凸、凹两部分的系数矩阵（线性项 x 归凸部分；弦对线性函数是精确的）。"""
    cv = np.zeros_like(C)
    cc = np.zeros_like(C)
    for r, nm in enumerate(SHAPE_BASIS):
        cs = np.where(upper, _SHAPE_CURV[nm][1], _SHAPE_CURV[nm][0])
        sgn = np.sign(C[r]) * cs
        cv[r] = np.where(sgn >= 0, C[r], 0.0)
        cc[r] = np.where(sgn < 0, C[r], 0.0)
    return cv, cc


def _part_val(P: np.ndarray, x, deriv: int = 0) -> np.ndarray:
    """Σ_r P_rs ψ_r(x_s)（或导数），x：(S,)。"""
    return np.sum(P * shape_basis(np.asarray(x, float), deriv), 0)


def _linear_rows(grid: dict, cons) -> list:
    """cons 里的泛函须只含 ψ = x（线性）→ [(行系数 (S,), 常数, lo, hi)]。"""
    out = []
    for f, lo, hi in cons:
        C = f[1].T @ grid["M"]
        if np.abs(np.delete(C, SHAPE_BASIS.index("x"), 0)).max(initial=0.0) > 0:
            raise ValueError("约束泛函须为 g 的线性函数（只含 ψ = x）")
        out.append((C[SHAPE_BASIS.index("x")], float(f[0]), float(lo), float(hi)))
    return out


class _ShapeLP:
    """结点 LP（见本段开头的“上界”）：变量 (g_1..g_S, τ_j)，max Σ_s 弦_s(g_s) + Σ_j τ_j；τ_j ≤ φ^∩ 在切点的切线。切点池全局共享。"""

    def __init__(self, grid: dict, fun: tuple, cons):
        from scipy import sparse
        self.M, self.up = grid["M"], grid["upper"]
        S = self.M.shape[1]
        self.S, self.c0 = S, float(fun[0])
        C = fun[1].T @ self.M
        self.cv, self.cc = _split_parts(C, self.up)
        self.cseg = np.flatnonzero(np.abs(self.cc).sum(0) > 0)        # 有凹部分的段
        self.tau = {s: j for j, s in enumerate(self.cseg)}
        self.rows = _linear_rows(grid, cons)
        self.chain = sparse.hstack([sparse.diags([np.ones(S - 1), -np.ones(S - 1)], [0, 1], (S - 1, S)),
                                    sparse.csr_matrix((S - 1, len(self.cseg)))]).tocsr()
        self.cut_s, self.cut_x = [], []
        self.base_lo, self.base_hi = np.where(self.up, 0.5, 0.0), np.where(self.up, 1.0, 0.5)

    def add_cuts(self, segs, xs):
        self.cut_s += [int(s) for s in segs]
        self.cut_x += [float(x) for x in xs]

    def solve(self, lo, hi):
        """盒 [lo, hi] 上的 LP → (上界, g) 或 (−inf, None)（盒内不可行）。"""
        from scipy import sparse
        from scipy.optimize import linprog
        S, nt = self.S, len(self.cseg)
        d = hi - lo
        f_lo, f_hi = _part_val(self.cv, lo), _part_val(self.cv, hi)
        slope = np.where(d > 1e-15, (f_hi - f_lo) / np.where(d > 1e-15, d, 1.0), 0.0)
        const = self.c0 + float(np.sum(f_lo - slope * lo))
        cost = -np.r_[slope, np.ones(nt)]
        cs, cx = np.array(self.cut_s, int), np.array(self.cut_x, float)
        Cc = self.cc[:, cs]
        val = np.sum(Cc * shape_basis(cx), 0)
        der = np.sum(Cc * shape_basis(cx, 1), 0)
        nc = len(cs)
        ti = np.array([self.tau[s] for s in cs], int)
        A_cut = sparse.csr_matrix((np.r_[np.ones(nc), -der], (np.r_[np.arange(nc), np.arange(nc)], np.r_[S + ti, cs])), (nc, S + nt))
        A_ub, b_ub = [self.chain, A_cut], [np.zeros(S - 1), val - der * cx]
        A_eq, b_eq = [], []
        for a, c, l_, h_ in self.rows:
            r = sparse.csr_matrix(np.r_[a, np.zeros(nt)][None, :])
            if h_ - l_ <= 0:
                A_eq.append(r); b_eq.append([l_ - c])
            else:
                A_ub += [r, -r]; b_ub += [[h_ - c], [c - l_]]
        kw = dict(A_ub=sparse.vstack(A_ub).tocsr(), b_ub=np.concatenate(b_ub),
                  A_eq=sparse.vstack(A_eq).tocsr() if A_eq else None, b_eq=np.concatenate(b_eq) if b_eq else None,
                  bounds=list(zip(lo, hi)) + [(None, None)] * nt, method="highs")
        for opt in ({"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}, {}):
            res = linprog(cost, options=opt, **kw)
            if res.status in (0, 2):
                break
        if res.status == 2:
            return -np.inf, None, None
        if res.status != 0:                             # 数值失败：调用方按父结点上界保守处理
            raise FloatingPointError(res.message)
        g = np.clip(res.x[:S], lo, hi)
        tau = res.x[S:]
        return const - res.fun, g, (slope, f_lo, tau)

    def node(self, lo, hi, rounds: int = 40, cut_tol: float = 1e-9):
        """Kelley 切平面直到凹部分的切线缺口之和 < cut_tol（或 rounds 轮）；每轮的 LP 值都是有效上界，取最后一轮（切线只增不减，值单调降）。
        缺口之和 = LP 值与“同一 g 的松弛真值”之差，故它小于 cut_tol 时继续加切线最多再把上界降 cut_tol。
        返回 (上界, g, 逐段弦缺口)。"""
        for _ in range(rounds):
            ub, g, aux = self.solve(lo, hi)
            if g is None:
                return -np.inf, None, None
            slope, f_lo, tau = aux
            if not len(self.cseg):
                break
            true = _part_val(self.cc[:, self.cseg], g[self.cseg])
            gap = tau - true
            if gap.sum() < cut_tol:
                break
            bad = gap > cut_tol * 1e-3 / len(gap)
            self.add_cuts(self.cseg[bad], g[self.cseg[bad]])
        chord_gap = f_lo + slope * (g - lo) - _part_val(self.cv, g)
        return ub, g, np.maximum(chord_gap, 0.0)


def shape_coarsen(grid: dict, n_blocks: int) -> dict:
    """把 q 网格的段并成至多约 n_blocks 个连续块（块不跨 ½，按全部后验的平均段概率大致等分；**本文**，R16）。
    块上取常数的阶梯函数也是原网格上的阶梯函数，且块概率 = 段概率之和 ⇒ 粗网格上的泛函值、约束值与原网格逐位相同，
    粗网格上的可行点就是原问题的可行点（只用于找可行值）。返回 {"M"、"upper"：粗网格, "block"：(S,) 原段 → 块号}。"""
    M, up = grid["M"], grid["upper"]
    cm = M.mean(0)
    blk = np.zeros(M.shape[1], int)
    nb = 0
    for side in (False, True):
        idx = np.flatnonzero(up == side)
        c = np.cumsum(cm[idx])
        tot = c[-1] if c[-1] > 0 else 1.0
        n_side = max(1, int(round(n_blocks * tot / cm.sum())))
        b = np.minimum((c / tot * n_side - 1e-12).astype(int), n_side - 1)
        b = np.maximum.accumulate(np.maximum(b, 0))
        _, b = np.unique(b, return_inverse=True)
        blk[idx] = nb + b
        nb += int(b.max()) + 1
    Mc = np.zeros((M.shape[0], nb))
    np.add.at(Mc.T, blk, M.T)
    upc = np.zeros(nb, bool)
    upc[blk] = up
    return {"M": Mc, "upper": upc, "block": blk}


def shape_free_primal(grid: dict, obj, cons, starts, sense: int = 1, feas_tol: float = 1e-9, maxiter: int = 400) -> dict:
    """可行阶梯函数上的局部最优（**本文**，R16；只给可行值，不是界）：SLSQP 多起点 max sense·obj(g)。
    `obj`：泛函，或 ("ratio", N, D) 表示 N/D。约束 = 单调（线性）+ 同侧与 [0, 1]（变量界）+ cons（线性，等式 / 区间）。
    只保留最大违反 ≤ feas_tol 的解。返回 {"val"（原尺度）, "g", "n_ok"}；无可行解 val = NaN。"""
    from scipy.optimize import minimize
    M, up = grid["M"], grid["upper"]
    S = M.shape[1]
    ratio = isinstance(obj, tuple) and len(obj) == 3 and obj[0] == "ratio"
    lin = lambda f: (f[1].T @ M, f[0])

    def val_grad(f, g):
        C, c0 = lin(f)
        return c0 + float(np.sum(C * shape_basis(g))), np.sum(C * shape_basis(g, 1), 0)

    def fobj(g):
        if ratio:
            (n, dn), (d, dd) = val_grad(obj[1], g), val_grad(obj[2], g)
            v, dv = n / d, (dn * d - n * dd) / d ** 2
        else:
            v, dv = val_grad(obj, g)
        return -sense * v, -sense * dv
    Dm = np.diff(np.eye(S), axis=0)
    cl = [{"type": "ineq", "fun": lambda g: Dm @ g, "jac": lambda g: Dm}]
    for a, c, l_, h_ in _linear_rows(grid, cons):
        if h_ - l_ <= 0:
            cl.append({"type": "eq", "fun": lambda g, a=a, c=c, l_=l_: a @ g + c - l_, "jac": lambda g, a=a: a[None, :]})
        else:
            cl.append({"type": "ineq", "fun": lambda g, a=a, c=c, l_=l_: a @ g + c - l_, "jac": lambda g, a=a: a[None, :]})
            cl.append({"type": "ineq", "fun": lambda g, a=a, c=c, h_=h_: h_ - a @ g - c, "jac": lambda g, a=a: -a[None, :]})
    lb, ub = np.where(up, 0.5, 0.0), np.where(up, 1.0, 0.5)
    best = {"val": float("nan"), "g": None, "n_ok": 0}
    for g0 in starts:
        g0 = np.clip(np.maximum.accumulate(np.clip(np.asarray(g0, float), 0, 1)), lb, ub)
        try:
            r = minimize(fobj, g0, jac=True, method="SLSQP", bounds=list(zip(lb, ub)), constraints=cl,
                         options={"maxiter": maxiter, "ftol": 1e-14})
        except (ValueError, np.linalg.LinAlgError):
            continue
        g = np.maximum.accumulate(np.clip(r.x, lb, ub))
        if shape_constraint_violation(grid, cons, g) > feas_tol:
            continue
        best["n_ok"] += 1
        v = -sense * fobj(g)[0]
        if best["g"] is None or sense * v > sense * best["val"]:
            best.update(val=float(v), g=g)
    return best


def shape_free_bound(grid: dict, fun: tuple, cons, sense: int = 1, tol: float = 1e-7, max_nodes: int = 20000,
                     time_limit: float = 1800.0, stop_above=None, stop_below=None, feas_tol: float = 1e-8, log=None,
                     init=()) -> dict:
    """sup（sense = 1）或 inf（sense = −1）Φ 在“q 网格上分段常数、单调、同侧、满足 cons”的 g 上的确界区间（**本文**，R16；
    空间分支定界，论证见本段开头）。最优优先；结点上界 = `_ShapeLP.node`；下界 = 各结点 LP 解的真值（可行）。
    停止：全局上界 − 可行值 ≤ tol（status "optimal"），或结点 / 时间上限（区间仍严格，"limit"）；
    stop_above / stop_below（**内部尺度** sense·Φ）：可行值 > stop_above 或全局上界 ≤ stop_below 时提前停（"stopped"，供比值二分判号）。
    可行值只取约束违反 ≤ feas_tol 的 LP 解。
    返回（原尺度）{"lo", "hi"}（sense = 1：lo = 可行值 ≤ sup ≤ hi；sense = −1：lo ≤ inf ≤ hi = 可行值）, "g"（取到可行值的解）,
    "viol"（其约束违反量）, "nodes", "status", "sec"}；可行集空 → lo = hi = NaN、status "infeasible"。
    `init`：额外的候选阶梯函数（如 `shape_free_primal` 的解），可行者计入初始可行值（只影响剪枝速度，不影响上界的严格性）。"""
    import heapq
    import time as _t
    F = fun if sense == 1 else (-fun[0], -fun[1])
    lp = _ShapeLP(grid, F, cons)
    cut_tol = tol / 10
    lo0, hi0 = lp.base_lo, lp.base_hi
    if len(lp.cseg):
        for x in (0.0, 0.5, 1.0):
            lp.add_cuts(lp.cseg, lo0[lp.cseg] + x * (hi0[lp.cseg] - lo0[lp.cseg]))
    t0 = _t.time()
    inc = {"v": -np.inf, "g": None}

    def upd(g):                                         # 只收约束违反 ≤ feas_tol 的 LP 解（LP 求解容差回退时可能略越界）
        v = shape_eval(F, grid["M"], g)
        if v > inc["v"] and shape_constraint_violation(grid, cons, g) <= feas_tol:
            inc.update(v=v, g=g.copy())
    ub, g, cg = lp.node(lo0, hi0, cut_tol=cut_tol)
    if g is None:
        nan = float("nan")
        return {"lo": nan, "hi": nan, "g": None, "viol": nan, "nodes": 1, "status": "infeasible", "lp_fail": 0, "sec": 0.0}
    upd(g)
    for g0 in init:
        if g0 is not None:
            upd(np.asarray(g0, float))
    heap, cnt, nodes, status = [(-ub, 0, lo0, hi0, g, cg)], 1, 1, "optimal"
    pruned = -np.inf                                    # 被剪 / 不再分的结点上界的最大值（计入最终上界，保证严格）
    nfail = 0
    while heap:
        ub_glob = -heap[0][0]
        if ub_glob - inc["v"] <= tol:
            break
        if (stop_above is not None and inc["v"] > stop_above) or (stop_below is not None and ub_glob <= stop_below):
            status = "stopped"
            break
        if nodes >= max_nodes or _t.time() - t0 > time_limit:
            status = "limit"
            break
        if log and nodes % 200 < 2:
            log(f"nodes {nodes} open {len(heap)} lo {inc['v']:.9f} hi {ub_glob:.9f}")
        nub, _, lo, hi, g, cg = heapq.heappop(heap)
        s = int(np.argmax(cg))
        if cg[s] <= tol * 1e-3:                         # 缺口已可忽略（或无可分段）：上界记入 pruned，不再分
            pruned = max(pruned, -nub)
            continue
        v = float(g[s])
        kids = []
        h1 = hi.copy(); h1[:s + 1] = np.minimum(h1[:s + 1], v)
        l2 = lo.copy(); l2[s:] = np.maximum(l2[s:], v)
        for bl, bh in ((lo, h1), (l2, hi)):
            if np.any(bl > bh + 1e-15):
                continue
            nodes += 1
            try:
                ubk, gk, cgk = lp.node(bl, bh, cut_tol=cut_tol)
            except FloatingPointError:                  # LP 数值失败：子盒的最大值 ≤ 父结点上界，记入 pruned（保守、仍严格）
                nfail += 1
                pruned = max(pruned, -nub)
                continue
            if gk is None:
                continue
            upd(gk)
            if ubk > inc["v"] + tol:
                heapq.heappush(heap, (-ubk, cnt, bl, bh, gk, cgk))
                cnt += 1
            else:
                pruned = max(pruned, ubk)
    hi_ = max(-heap[0][0] if heap else -np.inf, pruned, inc["v"])
    lo_ = inc["v"]
    out_lo, out_hi = (lo_, hi_) if sense == 1 else (-hi_, -lo_)
    return {"lo": float(out_lo), "hi": float(out_hi), "g": inc["g"], "viol": shape_constraint_violation(grid, cons, inc["g"]),
            "nodes": nodes, "status": status, "lp_fail": nfail, "sec": round(_t.time() - t0, 1)}


def shape_free_ratio_bound(grid: dict, num: tuple, den: tuple, cons, sense: int = 1, rtol: float = 1e-4, iters: int = 40,
                           seeds=(), **kw) -> dict:
    """比值 N/D（D > 0）在同一类 g 上的 sup（sense = 1）/ inf（sense = −1）确界区间（**本文**，R16；参数化：Dinkelbach 1967,
    Management Sci. 13:492）。sup N/D ≥ t ⇔ sup_g (N − tD)(g) ≥ 0（D > 0）。做法：
        D_min = `shape_free_bound`(D, sense = −1) 的严格下界（须 > 0）；t_lo = 某可行解的比值（Dinkelbach 步：t ← N(g)/D(g)）；
        t_hi 的证书：若 sup (N − tD) ≤ U，则任意可行 g 有 N/D ≤ t + max(U, 0)/D_min。
        二分 t ∈ [t_lo, t_hi]：对 N − tD 做分支定界，可行值 > 0 即停（得到比值 ≥ t 的可行解，t_lo 上移）、严格上界 ≤ 0 即停（t_hi = t）；
        未判号（结点 / 时间上限）时用证书 t + U/D_min 收紧 t_hi。t_hi − t_lo ≤ rtol 时停。inf 用 −N 做 sup 再取负。
    `seeds`：额外的可行候选（如 `shape_free_primal` 的解，原网格）；`kw` 传给 `shape_free_bound`。返回（原尺度）{"lo", "hi", "g"（取到可行比值的解）, "d_min", "iters", "status"}。"""
    N = num if sense == 1 else (-num[0], -num[1])
    M = grid["M"]
    kw = dict(kw)
    rd = shape_free_bound(grid, den, cons, -1, **kw)
    dmin = rd["lo"]
    if not np.isfinite(dmin) or dmin <= 0:
        raise ValueError("分母的下界须 > 0")
    ratio = lambda g: shape_eval(N, M, g) / shape_eval(den, M, g)
    best = {"t": ratio(rd["g"]), "g": rd["g"]}
    for g0 in seeds:
        if g0 is not None and shape_constraint_violation(grid, cons, g0) <= kw.get("feas_tol", 1e-8) and ratio(g0) > best["t"]:
            best = {"t": ratio(g0), "g": np.asarray(g0, float)}
    t_hi, status, it = np.inf, "optimal", 0
    t = best["t"]
    for it in range(1, iters + 1):                       # Dinkelbach 步：抬高可行比值，并给出第一个 t_hi 证书
        r = shape_free_bound(grid, shape_combine((1.0, N), (-t, den)), cons, 1, init=[best["g"]], **kw)
        t_hi = min(t_hi, t + max(r["hi"], 0.0) / dmin)
        if r["g"] is not None and ratio(r["g"]) > best["t"]:
            best = {"t": ratio(r["g"]), "g": r["g"]}
        if best["t"] <= t + rtol / 10 or t_hi - best["t"] <= rtol:
            break
        t = best["t"]
    while t_hi - best["t"] > rtol and it < iters:       # 二分收紧 t_hi
        it += 1
        t = 0.5 * (best["t"] + t_hi)
        r = shape_free_bound(grid, shape_combine((1.0, N), (-t, den)), cons, 1, stop_above=0.0, stop_below=0.0, init=[best["g"]], **kw)
        if r["g"] is not None and ratio(r["g"]) > best["t"]:
            best = {"t": ratio(r["g"]), "g": r["g"]}
        if r["hi"] <= 0:
            t_hi = min(t_hi, t)
        else:
            t_hi = min(t_hi, t + r["hi"] / dmin)
            if r["status"] == "limit" and (r["g"] is None or ratio(r["g"]) < t):
                status = "limit"
                break
    lo, hi = best["t"], max(t_hi, best["t"])
    out_lo, out_hi = (lo, hi) if sense == 1 else (-hi, -lo)
    return {"lo": float(out_lo), "hi": float(out_hi), "g": best["g"], "d_min": float(dmin), "iters": it, "status": status}
