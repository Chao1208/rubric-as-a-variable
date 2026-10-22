"""F3.1 零人工判据体检（线 A）：逐判据的零人工信号 s1 / s2、人类真值与评估量。

撰写者：develop agent（线 A）　时间：2026-10-12 11:52

分析单元（本文）
    判定项 i = (判据 c, 被评回答 r)，c 取 `criterion_id`（gold 为原判据 id，M1–M4 为 mutation_id，M5 为 `<task>_M5_<nn>`），
    r ∈ {strong, weak}。信号与真值**先在项上**算（每项 J 个 judge 的判定、m 名标注员），**再在判据上取项均值**
    （一条判据配 1–2 个回答；均值由调用方 groupby 完成，本模块只给项级量）。不取 family 层面：M0 与 gold 同族，
    族层面会把"被体检的判据"与"拿来对照的改写"混成一个单元；M5 一族两条判据，也不应合并。
    CI 由调用方按任务簇（`ids.task_id_of`）用 `stats.joint_cluster_bootstrap` 重抽。

记号
    j = 1..J judge；p_j = judge j 在该项上的判满足倾向；a_j = p_j(1−p_j)（单次判定噪声方差）；
    p̄ = mean_j p_j；q = 人类倾向（m 人中判满足比例 q̂ 的期望）；g / M0 = 原判据 / 同义改写。
    重复判定序列 V_j（温度 0、R_j 次独立调用；`stats.discordance` 对 2a_j 无偏，`stats.cross_discordance` 对
    p_j + p_k − 2p_j p_k 无偏）。

全部公式出处：本文（F3.1）；所用现成估计量见各函数 docstring。
"""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Optional, Sequence

import numpy as np

from . import formulas as F
from . import stats as S


# ===================================================================== 零人工信号
def self_jitter(draws_by_judge: Sequence[Sequence]) -> Optional[float]:
    """s0：各 judge 自己的重跑抖动，judge 平均（项级；**本文**，底层 `stats.discordance`）。

        s0 = mean_j disc(V_j)，E[s0] = 2·mean_j p_j(1 − p_j)

    零人工基线：判据"让 judge 自己拿不准"的程度。用作 s1 / s2 增量检验的控制变量。R < 2 的 judge 不纳入；无 → `None`。
    """
    ds = [S.discordance(list(d)) for d in draws_by_judge if d is not None and len(d) >= 2]
    return float(np.mean(ds)) if ds else None


def panel_disagreement_net(draws_by_judge: Sequence[Sequence]) -> Optional[float]:
    """s1：面板分歧扣掉各 judge 自己的重跑抖动（项级，重复判定版；**本文**）。

        s1 = mean_{j<k} cross(V_j, V_k) − mean_j disc(V_j)

    恒等式 p_j(1−p_k) + p_k(1−p_j) = a_j + a_k + (p_j − p_k)² 对 C(J,2) 对取均值，得
        E[mean_{j<k} cross] = 2·mean_j a_j + mean_{j<k} (p_j − p_k)²，而 E[disc(V_j)] = 2a_j，
    故 E[s1] = mean_{j<k} (p_j − p_k)² = 2·Var_j(p_j)（分母 J−1）：**judge 之间稳定的看法差**，不含任何一方的手抖。
    无偏估计，单项上可以为负（真值为 0 时的抽样波动），**不截断**。

    `draws_by_judge`：每个 judge 一个判定序列（0/1 或 MET/UNMET，只比较是否相等）；只纳入 R ≥ 2 的 judge，
    纳入数 < 2 → `None`。
    """
    ds = [list(d) for d in draws_by_judge if d is not None and len(d) >= 2]
    if len(ds) < 2:
        return None
    between = np.mean([S.cross_discordance(a, b) for a, b in combinations(ds, 2)])
    within = np.mean([S.discordance(d) for d in ds])
    return float(between - within)


def panel_disagreement_single(Y, jitter) -> np.ndarray:
    """s1 的单次判定版（项级，主网格每 judge 一次判定；**本文**）。

        s1ˢ_i = pdis_i − mean_j θ_j，  pdis_i = 2 k_i (J − k_i) / (J(J−1))（k_i = 判满足的 judge 数）

    pdis_i 是 C(J,2) 对单次判定里不一致的比例，E[pdis_i] = 2·mean_j a_ij + mean_{j<k}(p_ij − p_ik)²（同 s1 的恒等式）。
    单次判定不能逐项估 a_ij，改扣 θ_j = judge j 在**同一版本**重复判定项上的两两不一致率均值（`stats.discordance`
    的项均值，E[θ_j] = 2·E_i[a_ij]）。因此 s1ˢ 只在**版本（或其他足够大的项集）均值**上对 mean_{j<k}(p_j−p_k)² 无偏；
    逐项上它等于 pdis 减一个常数，排序与 pdis 相同。用于已知组效度（gold vs M1–M5 的版本均值比较）。

    `Y`：(n, J) 0/1 数组；`jitter`：长度 J 的 θ_j。返回长度 n。
    """
    Y = np.asarray(Y, float)
    J = Y.shape[1]
    k = Y.sum(1)
    pdis = 2 * k * (J - k) / (J * (J - 1))
    return pdis - float(np.mean(jitter))


def paraphrase_flip_net(pairs: Iterable[tuple]) -> Optional[float]:
    """s2a：同义改写 M0 下的净翻转（Δflip 扣抖动），judge 平均（项级；**本文**）。

        s2a = mean_j [ cross(V_j^g, V_j^M0) − ½(disc(V_j^g) + disc(V_j^M0)) ] = mean_j `formulas.net_sensitivity`
        E[s2a] = mean_j (p_j^M0 − p_j^g)²     （与 `formulas.invariance_violation` 代数恒等）

    与 Weng et al. 2026（arXiv:2605.06161 §3.4，`formulas.delta_flip`）的 Δflip = Pflip − Pjitter 同义：单次判定下
    E[Δflip] = (p^M0 − p^g)² + a^M0 − a^g，两版本抖动相等时与本式期望相同；本式两侧都有重复判定，逐 judge 扣
    各自两侧的抖动，不需要"两版本抖动相等"这一假设。

    `pairs`：每个 judge 一对 (V^g, V^M0)；任一侧 R < 2 的 judge 不纳入；无可用 judge → `None`。
    """
    vals = []
    for g, m in pairs:
        if g is None or m is None or len(g) < 2 or len(m) < 2:
            continue
        v = F.net_sensitivity(list(g), list(m))
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else None


def paraphrase_shift(pairs: Iterable[tuple]) -> Optional[dict]:
    """s2b：同义改写 M0 下面板均值的移动（项级；**本文**，底层为 `formulas.panel_shift`）。

        Δp̄ = mean_j (p̂_j^M0 − p̂_j^g)
        abs  = |Δp̄|                                   （原始量，含噪声，向上有偏）
        sq   = Δp̄² − Var̂(Δp̄)，Var̂ = `panel_shift` 的 noise_var = (1/n²) Σ_j shift_noise_var_j
               E[sq] = (p̄^M0 − p̄^g)²                   （无偏，可为负，不截断）

    与 s2a 的区别：s2a 是各 judge **各自**挪了多少（平方后平均，方向不同也累加）；sq 是 judge **一起**往同一边挪了多少
    （先平均再平方）。假设"等价改写把 judge 一起带偏 / 带回"时，sq 才是共享偏 η 的直接代理。
    `pairs` 同 `paraphrase_flip_net`，判定须为 MET/UNMET（`formulas.propensity` 的要求）。无可用 judge → `None`。
    """
    r = F.panel_shift((list(g), list(m)) for g, m in pairs if g is not None and m is not None)
    if r is None:
        return None
    return {"delta": r["delta"], "abs": abs(r["delta"]), "sq": r["delta"] ** 2 - r["noise_var"],
            "noise_var": r["noise_var"], "n_judges": r["n_judges"]}


# ===================================================================== 人类真值
def human_truth(Y, q_hat, m, a_hat=None, mu=None) -> dict:
    """逐项人类真值（主网格单次判定 y_ij 与 m 名标注员；**本文**，口径对齐 F1.1.2 的 tot）。

        tot_i  = mean_j (y_ij − q̂_i)² − q̂_i(1−q̂_i)/(m_i−1)
                 E = mean_j E[(y_j − q)²] = mean_j [a_j + (p_j − q)²]           单个 judge 的期望平方误差（F1.1.2 tot 的项级版）
        bias_i = (ȳᶜ_i − q̂_i)² − q̂_i(1−q̂_i)/(m_i−1) − (1/J²) Σ_j â_ij，ȳᶜ_i = mean_j (y_ij − μ_j)
                 E = (p̄ − μ̄ − q)²  = (η_i + ξ̄_i)²                            面板均值（扣各 judge 整体偏 μ_j，同 F1.1.2）与人的差距：
                                                                               共享偏 η 的项级量，重跑与合议都去不掉
        hdis_i = 2 q̂_i(1−q̂_i) m_i/(m_i−1) = 2·`formulas.bernoulli_var_unbiased`
                 E = 2q(1−q)                                                  随机两名标注员不一致的概率

    依据：y 与 q̂ 独立，E[(y − q̂)²] = E[(y − q)²] + Var(q̂)，E[q̂(1−q̂)/(m−1)] = q(1−q)/m = Var(q̂)；
    Var(ȳ | p) = (1/J²) Σ_j a_j。三式均无偏、单项可为负、不截断。

    **与 s1 的机械重叠**：mean_j (p_j − q)² = (p̄ − q)² + (1/J)Σ_j (p_j − p̄)²，故
        E[tot] = mean_j a_j + (J−1)/(2J) · E[s1] + E[bias(μ = 0)]
    tot 里本来就含"judge 之间的看法差"这一块，s1 与 tot 的相关有一部分是定义带来的，不需要任何人类信息。

    **bias 与 hdis 也不是"非循环"真值**（旧表述有误，F3.1 评审 B1 / B2；develop agent（F3.1/F3.2 评审修正）修订 2026-10-14 17:35）：
      · â 若取自与信号 s0 同一批重复判定，则逐项恒有 Σ_j â_j / J² = s0 / (2J)（`bernoulli_var_unbiased` 与
        `stats.discordance` 的恒等式），bias 机械地含 −s0/(2J)，ρ(s0, bias) 在 η ≡ 0 下的期望为负、不是 0。
        **â 不能与信号共用**：调用方应传与信号统计独立的 â（版本层常数，或拆半 cross-fit 的另一半）。
      · 人类噪声项 q̂(1−q̂)/(m−1) = hdis / (2m)，bias 恒含 −hdis/(2m)，ρ(hdis, bias) 在零假设下天然为负。
      · E[bias] = (η + ξ̄)²，ξ̄² 的期望 ≈ Var_j(p_j)/J，与 E[s1] 同源：bias 不是纯 η。
    因此以 bias 为真值的 ρ / AUC 一律要与 η ≡ 0 零假设分布（`null_sim_items`）并列读，不以 0 / 0.5 为基准。

    `Y`：(n, J) 0/1；`q_hat`、`m`：长度 n（m ≥ 2，否则该项 NaN）；`a_hat`：(n, J) 或 (J,) 的 â_j（a_j 的无偏估计，
    取自**另一批**独立调用，如重复判定的 `bernoulli_var_unbiased(p̂, R)`；(J,) 即版本层常数）；为 None 时 bias 返回 NaN。
    `mu`：长度 J 的 μ̂_j（`formulas.judge_bias`，同一版本项集上估），None 视为 0。μ̂ 视为常数（项数大时其误差可略）。
    """
    Y = np.asarray(Y, float)
    q, m = np.asarray(q_hat, float), np.asarray(m, float)
    J = Y.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        hn = np.where(m >= 2, q * (1 - q) / (m - 1), np.nan)
    tot = ((Y - q[:, None]) ** 2).mean(1) - hn
    if a_hat is None:
        bias = np.full(len(q), np.nan)
    else:
        A = np.broadcast_to(np.asarray(a_hat, float), Y.shape)
        yc = (Y - (0.0 if mu is None else np.asarray(mu, float))).mean(1)
        bias = (yc - q) ** 2 - hn - A.sum(1) / J ** 2
    hdis = 2 * F.bernoulli_var_unbiased(q, m)
    return {"tot": tot, "bias": bias, "hdis": np.asarray(hdis, float)}


# ===================================================================== bias 去循环（F3.1 评审 B1；2026-10-14 17:35）
def a_hat(draws_by_judge: Sequence[Sequence]) -> np.ndarray:
    """逐 judge 的单次判定噪声方差无偏估计 â_j = `formulas.bernoulli_var_unbiased`(p̂_j, R_j)（0/1 序列）。

    恒等式（评审 B1）：â_j = disc(V_j) / 2，故同一批序列上 Σ_j â_j / J² = s0 / (2J)。**本文**。
    """
    return np.array([F.bernoulli_var_unbiased(float(np.mean(d)), len(d)) for d in draws_by_judge], float)


def crossfit_split(draws_by_judge: Sequence[Sequence], n_aux: int = 2, min_rest: int = 2):
    """重复判定拆成两份互不相交的子序列：(aux, rest)，aux = 每个 judge 的前 n_aux 次，rest = 其余。

    用途（**本文**，F3.1 评审 B1 的 cross-fit）：aux 只用来估 bias 的 judge 噪声修正 â，rest 只用来算信号
    s0 / s1 / s2；两份来自不同调用，信号与真值不再共用同一份抽样噪声。按位置拆（不随机），可复现。
    任一 judge 的序列短于 n_aux + min_rest → None（该项不进 cross-fit 口径）。
    """
    ds = [list(d) for d in draws_by_judge]
    if any(len(d) < n_aux + min_rest for d in ds):
        return None
    return [d[:n_aux] for d in ds], [d[n_aux:] for d in ds]


def signals(dg: Sequence[Sequence], dm: Sequence[Sequence]) -> dict:
    """一项的全部零人工信号（0/1 重复判定；gold 侧 dg、M0 侧 dm，每 judge 一条序列）。**本文**，组合本模块函数。

        s0 = `self_jitter`(dg)，s1 = `panel_disagreement_net`(dg)，s2a = `paraphrase_flip_net`，
        s2b / s2q / dp = `paraphrase_shift` 的 abs / sq / delta
    """
    lab = lambda d: ["MET" if x == 1 else "UNMET" for x in d]
    sh = paraphrase_shift([(lab(a), lab(b)) for a, b in zip(dg, dm)]) or {}
    return {"s0": self_jitter(dg), "s1": panel_disagreement_net(dg), "s2a": paraphrase_flip_net(zip(dg, dm)),
            "s2b": sh.get("abs"), "s2q": sh.get("sq"), "dp": sh.get("delta")}


def null_sim_items(P, R, PM, RM, m, mu, rng, *, xi_sd=None, n_aux: int = 2) -> dict:
    """η ≡ 0 零假设下的一次项级模拟（**本文**；做法同 F3.1 评审核对脚本 `Project/review/f31_check.py` B 段）。

    把重复判定的 p̂ 当作真倾向：
        gold 重复判定 V_ij ~ Bern(P_ij)^{R_ij}，M0 重复判定 ~ Bern(PM_ij)^{RM_ij}，主网格 y_ij ~ Bern(P_ij)
        人类倾向 q*_i = clip(mean_j P_ij − mean_j μ_j, 0, 1)，q̂_i = Bin(m_i, q*_i) / m_i
    即"面板（扣整体偏 μ）与人的期望差恒为 0"，s0/s1/s2 与人类侧的任何关联都只来自构造（共享噪声、平票、ξ̄）。
    xi_sd 给出时另做一套"保留 ξ̄"的人类侧（同一批信号与主网格，键名加后缀 _xi）：q* 再减 ξ_i = xi_sd_i·N(0,1)，
    即保留 judge 特异偏差在面板均值里的残差 ξ̄（E[bias] = ξ̄² ≠ 0，但仍与 η 无关）。

    返回项级数组：全部重复判定上的信号 s0, s1, s2a, s2b, s2q；cross-fit 余下部分上的 s0_cf … s2q_cf（`crossfit_split`）；
    真值 tot、bias（旧口径：â 与 s0 同批）、bias_c（â = 本次模拟各项 â 的均值，版本层常数）、bias_cf（â 取 cross-fit 辅助部分）、
    hdis、mism；以及 q（= q̂，调用方据此剔除 q̂ = ½，与 `98.load_human` 一致）。
    """
    P, PM = np.asarray(P, float), np.asarray(PM, float)
    R, RM = np.asarray(R, int), np.asarray(RM, int)
    m, mu = np.asarray(m, float), np.asarray(mu, float)
    n, J = P.shape
    cols = {k: np.full(n, np.nan) for k in ("s0", "s1", "s2a", "s2b", "s2q", "s0_cf", "s1_cf", "s2a_cf", "s2b_cf", "s2q_cf")}
    A_all = np.full((n, J), np.nan)
    A_aux = np.full((n, J), np.nan)
    for i in range(n):
        dg = [list((rng.random(R[i, j]) < P[i, j]).astype(int)) for j in range(J)]
        dm = [list((rng.random(RM[i, j]) < PM[i, j]).astype(int)) for j in range(J)]
        for k, v in signals(dg, dm).items():
            if k in cols and v is not None:
                cols[k][i] = v
        A_all[i] = a_hat(dg)
        sp = crossfit_split(dg, n_aux)
        if sp is not None:
            A_aux[i] = a_hat(sp[0])
            for k, v in signals(sp[1], dm).items():
                if f"{k}_cf" in cols and v is not None:
                    cols[f"{k}_cf"][i] = v
    Y = (rng.random(P.shape) < P).astype(float)
    A_c = np.nanmean(A_all, axis=0)

    def truths(q):
        t_same = human_truth(Y, q, m, a_hat=A_all, mu=mu)
        return {"tot": t_same["tot"], "bias": t_same["bias"], "bias_c": human_truth(Y, q, m, a_hat=A_c, mu=mu)["bias"],
                "bias_cf": human_truth(Y, q, m, a_hat=A_aux, mu=mu)["bias"], "hdis": t_same["hdis"],
                "mism": majority_mismatch(Y, q), "q": q}

    qstar = P.mean(1) - mu.mean()
    out = {**cols, **truths(rng.binomial(m.astype(int), np.clip(qstar, 0, 1)) / m)}
    if xi_sd is not None:
        qx = qstar - rng.normal(0, 1, n) * np.asarray(xi_sd, float)
        out |= {f"{k}_xi": v for k, v in truths(rng.binomial(m.astype(int), np.clip(qx, 0, 1)) / m).items()}
    return out


def null_sim_hb_gold(P, m, rng, *, k: int = 2, xi_sd=None) -> dict:
    """HealthBench gold 项（F3.3 第一档）在 η ≡ 0 零假设下的一次项级模拟（**本文**；做法同 `null_sim_items`，
    结构按 116 的观测构造：没有独立主网格，y_j 取重复判定的第 1 次，â 与 s0 同批）。

    撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 14:20（v0.4 第 1 轮红队·数学 RM-09）

        V_ij ~ Bern(P_ij)^k，y_ij = V_ij[0]，p̂_ij = mean(V_ij)
        q*_i = mean_j P_ij（面板与人的期望差 η + μ̄ ≡ 0；116 的 bias 不扣 μ_j，故零假设也不扣），q̂_i = Bin(m_i, q*_i)/m_i
        xi_sd 给出时另做一套"保留 ξ̄"的人类侧（键名加后缀 _xi）：q*_i 再减 xi_sd_i·N(0,1)、截到 [0, 1]，
        即保留 judge 特异偏差在面板均值里的残差 ξ̄（E[bias] = ξ̄² ≠ 0，且与 E[s1] 同源，但与 η 无关）。

    返回项级数组：s0（`self_jitter`）、s1（`panel_disagreement_net`）、pdis（单次判定原始分歧）、
    y0..y{J−1}、jg0..（第 j 个 judge 的 p̂ = ½ 指示）、jg（其 judge 均值）；人类侧 q、m、mism（`majority_mismatch`）、
    gap = |mean_j p̂_j − q̂|、tot / bias / hdis（`human_truth`，â = `bernoulli_var_unbiased`(p̂, k)，与观测同口径）。
    在零分布上重算观测统计量（ρ、AUC、偏 ρ），任何非零的关联都只来自构造：共享抽样噪声（bias 机械含 −s0/(2J)）、
    平票、ξ̄² 与 s1 同源。`P`：(n, J) 真倾向（调用方取观测的 p̂）；`m`：长度 n 的医师数。
    """
    P = np.asarray(P, float)
    m = np.asarray(m, float)
    n, J = P.shape
    V = (rng.random((n, J, k)) < P[:, :, None]).astype(int)
    Y = V[:, :, 0].astype(float)
    Ph = V.mean(2)
    s0 = np.array([self_jitter(list(V[i])) for i in range(n)], float)
    s1 = np.array([panel_disagreement_net(list(V[i])) for i in range(n)], float)
    kmet = Y.sum(1)
    base = {"s0": s0, "s1": s1, "pdis": 2 * kmet * (J - kmet) / (J * (J - 1)), "jg": (Ph == .5).mean(1)}
    base |= {f"y{j}": Y[:, j] for j in range(J)} | {f"jg{j}": (Ph[:, j] == .5).astype(float) for j in range(J)}
    ah = F.bernoulli_var_unbiased(Ph, np.full(Ph.shape, k))

    def human(qs):
        q = rng.binomial(m.astype(int), np.clip(qs, 0, 1)) / m
        ht = human_truth(Y, q, m, a_hat=ah)
        return {"q": q, "m": m, "mism": majority_mismatch(Y, q), "gap": np.abs(Ph.mean(1) - q),
                "tot": ht["tot"], "bias": ht["bias"], "hdis": ht["hdis"]}

    qstar = P.mean(1)
    out = base | human(qstar)
    if xi_sd is not None:
        out |= {f"{c}_xi": v for c, v in human(qstar - rng.normal(0, 1, n) * np.asarray(xi_sd, float)).items()}
    return out


def null_summary(draws: Sequence[float]) -> dict:
    """零假设模拟的一组统计量值 → {mean, q: [2.5%, 97.5%], n}（NaN 忽略）。**本文**。"""
    v = np.asarray(draws, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "q": [float("nan")] * 2, "n": 0}
    return {"mean": float(v.mean()), "q": [float(x) for x in np.percentile(v, [2.5, 97.5])], "n": int(v.size)}


def mode_share(x, decimals: int = 10) -> float:
    """取值并列在众数上的占比（四舍五入到 decimals 位后计数；NaN 剔除）。**本文**。

    用途：报告"最高 20%"正类的平票结构（评审 I3：62.5% 的判据 bias 并列在同一个常数上，AUC 被平票结构抬高）。
    """
    v = np.asarray(x, float)
    v = np.round(v[np.isfinite(v)], decimals)
    if v.size == 0:
        return float("nan")
    _, c = np.unique(v, return_counts=True)
    return float(c.max() / v.size)


def detectable_latent(se: float, rel_x: float, rel_y: float, z: float = 2.8) -> dict:
    """相关系数检验的最小可检出效应（**标准**近似）与按信度折算的潜在尺度量。

        MDE_obs    = z · SE                                （双侧 α = .05、检验力 80%：z ≈ 1.96 + 0.84 = 2.8）
        MDE_latent = MDE_obs / √(rel_x · rel_y)            （Spearman 1904 衰减校正）

    用途（本文，F3.1 评审 I1）：报告"未检出"时同时给出这个设计检不出的潜在相关量级。
    rel ≤ 0 → MDE_latent = NaN。
    """
    mde = z * float(se)
    den = rel_x * rel_y
    return {"mde_obs": mde, "mde_latent": float(mde / np.sqrt(den)) if den > 0 else float("nan")}


def majority_mismatch(Y, q_hat) -> np.ndarray:
    """面板多数票与人类多数票不一致的指示（项级；**本文**）：1[ȳ > ½] ≠ 1[q̂ > ½]。

    J 为奇数时面板无平票；q̂ = ½ 或面板平票的项返回 NaN（与 98 剔除 q̂ = ½ 一致）。
    """
    Y = np.asarray(Y, float)
    yb, q = Y.mean(1), np.asarray(q_hat, float)
    out = ((yb > .5) != (q > .5)).astype(float)
    out[(q == .5) | (yb == .5)] = np.nan
    return out


# ===================================================================== 评估量
def _finite(*xs):
    xs = [np.asarray(x, float) for x in xs]
    ok = np.logical_and.reduce([np.isfinite(x) for x in xs])
    return [x[ok] for x in xs]


def pearson(x, y) -> float:
    """Pearson 相关（**标准**）。NaN 成对剔除；有效 < 3 或任一侧方差为 0 → NaN。"""
    x, y = _finite(x, y)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _rank(x) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x, method="average")


def spearman(x, y) -> float:
    """Spearman ρ = 平均秩上的 Pearson 相关（**标准**，Spearman 1904；平票取平均秩）。NaN 成对剔除。"""
    x, y = _finite(x, y)
    if len(x) < 3:
        return float("nan")
    return pearson(_rank(x), _rank(y))


def partial_spearman(x, y, z) -> float:
    """控制 z 后 x 与 y 的偏 Spearman 相关（**标准**，秩上的偏相关）。

        单个控制变量：ρ_xy·z = (ρ_xy − ρ_xz ρ_yz) / √((1 − ρ_xz²)(1 − ρ_yz²))，ρ 为 Spearman
        多个控制变量（z 为 (n, k) 或 k 个序列的列表）：rank(x)、rank(y) 分别对 [1, rank(z_1..z_k)] 做最小二乘，
        取两组残差的 Pearson 相关（k = 1 时与上式恒等）。

    用途（本文）：s2 在 s1（及抖动 s0）之外对人类真值的**增量**预测力。NaN 联合剔除；有效 < k + 3 或残差方差为 0 → NaN。
    """
    Z = np.asarray(z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    elif isinstance(z, (list, tuple)):          # k 个序列的列表 → (n, k)
        Z = Z.T
    cols = _finite(x, y, *Z.T)
    x, y, Zc = cols[0], cols[1], np.column_stack(cols[2:])
    k = Zc.shape[1]
    if len(x) < k + 3:
        return float("nan")
    if k == 1:
        rxy, rxz, ryz = spearman(x, y), spearman(x, Zc[:, 0]), spearman(y, Zc[:, 0])
        den = (1 - rxz ** 2) * (1 - ryz ** 2)
        return float((rxy - rxz * ryz) / np.sqrt(den)) if den > 1e-12 else float("nan")
    X = np.column_stack([np.ones(len(x))] + [_rank(c) for c in Zc.T])
    res = [r - X @ np.linalg.lstsq(X, r, rcond=None)[0] for r in (_rank(x), _rank(y))]
    if min(np.std(r) for r in res) < 1e-12:
        return float("nan")
    return pearson(*res)


def auc(score, label) -> float:
    """ROC AUC = P(正类分数 > 负类分数) + ½P(相等)（**标准**，Mann–Whitney U / (n₁n₀)）。

        AUC = (Σ_{正类} rank − n₁(n₁+1)/2) / (n₁ n₀)，rank 为全体平均秩

    `label` 取 0/1（NaN 剔除）；任一类为空 → NaN。
    """
    s, l = _finite(score, label)
    n1 = int((l == 1).sum())
    n0 = len(l) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(s)
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top_fraction_label(t, frac: float = 0.2) -> np.ndarray:
    """"误差最高 frac"的正类标签（**本文**口径：design.md 第 1 节取 frac = 0.2）。

        label_i = 1[rank(t_i) > n(1 − frac)]，rank 为平均秩

    平票整组同标签（不随机拆），实际正类占比可偏离 frac，调用方应报实际占比。NaN 处返回 NaN。
    """
    t = np.asarray(t, float)
    out = np.full(len(t), np.nan)
    ok = np.isfinite(t)
    if ok.sum():
        out[ok] = (_rank(t[ok]) > ok.sum() * (1 - frac)).astype(float)
    return out


def rank_combo(*xs) -> np.ndarray:
    """等权秩和组合分数（**本文**）：combo = Σ_s rank(x_s)/n。不拟合权重，避免在评估样本上过拟合。

    任一分量为 NaN 的行结果为 NaN；秩在非 NaN 的公共行上取。
    """
    X = [np.asarray(x, float) for x in xs]
    ok = np.logical_and.reduce([np.isfinite(x) for x in X])
    out = np.full(len(X[0]), np.nan)
    if ok.sum():
        out[ok] = sum(_rank(x[ok]) for x in X) / ok.sum()
    return out


def spearman_brown(r, k: float) -> float:
    """Spearman–Brown 预测（**标准**，Spearman 1910 / Brown 1910）：把信度为 r 的测量加长 k 倍后的信度。

        ρ_k = k r / (1 + (k − 1) r)

    用途（本文）：由"judge 拆两半"的半信度 r_half 推全面板信度（k = 2），或推换成 J′ 个 judge 时的信度
    （k = J′ / J_half）。r ≤ −1/(k−1) 时公式无意义，返回 NaN。
    """
    den = 1 + (k - 1) * r
    return float(k * r / den) if den > 0 else float("nan")
