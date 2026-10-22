"""论文里出现的公式，一个公式一个函数。

撰写者：develop agent　时间：2026-09-10 18:31

每个 docstring 必须写清三件事：**公式定义、符号含义、出处**。
出处标注约定：
    「本文」   本项目自创的估计量，需在正文里给出定义式；
    「复现」   复现已发表工作，附 arXiv 号与公式/章节编号；
    「标准」   教科书级标准量（AME、OR、TV），只注明本项目的实现出处。

本模块只做**纯计算**，不读文件、不做数据装载 —— 便于用手算用例逐个验证。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from . import labels as _labels

N_ANN = 5          # 每 item 的人工标注员数（本项目固定 5 人多数票）


# =============================== 1. 回归侧效应量 ===============================
def ame_pp(params: np.ndarray, Xa: np.ndarray, Xb: np.ndarray,
           mask: Optional[np.ndarray] = None) -> float:
    """平均边际效应（average marginal effect），单位 **百分点（pp）**。

        AME(a → b) = mean_i [ σ(x_i^{(a)}·β) − σ(x_i^{(b)}·β) ] × 100
        σ(z) = 1/(1+e^{−z}) 为 logistic 链接的逆

    符号：`params` = β（拟合得到的系数向量）；`Xa` / `Xb` = 把某个自变量分别设为
    水平 a 与水平 b、其余协变量保持样本原值的**反事实设计矩阵**（同 n 行）；
    `mask` 限定求平均的子人群（None = 全样本）。

    口径要点（与 `46_mixed_effects.py.ame_pp` 逐行等价）：反事实**始终在原始全样本上**评估，
    bootstrap 只传播 β 的不确定性，这样各次重抽的 AME 参照人群可比。

    出处：标准（总体平均边际效应）；本项目实现与用法见 `46_mixed_effects.py`
    §"固定效应 / 随机效应" 与其 `cluster_bootstrap` docstring。
    """
    from scipy.special import expit
    d = expit(Xa @ params) - expit(Xb @ params)
    if mask is not None:
        d = d[mask]
    return float(d.mean() * 100.0)


def odds_ratio(coef: float) -> float:
    """优势比 `OR = exp(β)`。

    符号：β = logistic 回归中该自变量的系数。OR > 1 表示该水平提高"judge 与人工一致"的
    条件优势。GLMM 给出的是**条件（subject-specific）OR**，GEE 给出**总体平均 OR**，
    两者数值不可混报（见 `46_mixed_effects.py` docstring 的分工说明）。

    出处：标准；本项目实现散在 `46_mixed_effects.py` 的 `np.exp(params[...])`。
    """
    return float(np.exp(coef))


# ============================ 2. 净敏感性（噪声地板校正） ============================
def d_self(draws_gold: Sequence[str], draws_mut: Sequence[str]) -> Optional[float]:
    """自一致地板 `D_self`：同一判据重复判定的两两不一致率，gold 与 Mk 两侧取平均。

        D_self = ½ [ disc(V(gold)) + disc(V(Mk)) ]
        disc(v) = |{(a,b): a<b, v_a ≠ v_b}| / C(R, 2)，R = len(v)

    **R 是该序列实际可用的判定条数，不是计划的重复次数**（见 `lib.stats.discordance`）：
    解析失败、拒答与 CANNOT_ASSESS 不进入判定流，故 R 可小于计划次数，且 gold 与 Mk
    两侧的 R 可以不同、各用自己的分母。若错按计划次数取固定分母会系统性低估不一致率
    （例：R=4、3 对不一致时真值 3/6 = 0.50，按 C(5,2) 算成 3/10 = 0.30）。

    符号：`V(gold)` / `V(Mk)` = 同一 (判据族 × 强度) 单元下、对原判据与 Mk 变体的
    重复判定序列。任一侧不足 2 次判定 → 返回 `None`。

    出处：本文（`37_noise_floor.py` 的估计量之一）。与 RSA 的 noise-ceiling 校正同构。
    """
    from .stats import discordance
    a, b = discordance(draws_gold), discordance(draws_mut)
    if a is None or b is None:
        return None
    return (a + b) / 2.0


def d_cross(draws_gold: Sequence[str], draws_mut: Sequence[str]) -> Optional[float]:
    """跨变体不一致率 `D_cross`：gold 与 Mk 的全配对不一致率。

        D_cross = P(V(gold) ≠ V(Mk)) = |{(i,j): gold_i ≠ mut_j}| / (R_gold · R_Mk)

    **分母是两侧实际条数之积**（含 i=j 的对角项），不是固定的"计划次数平方"：
    与 `d_self` 同理，不可解析的输出不进入判定流，两侧长度可以不等。
    任一侧为空 → 返回 `None`。

    与 `d_self` 的分母不是同一个基数（无序对 vs 有序积含对角），两者大小可以反序，
    因此论文并列报出、不假定谁更高。

    出处：本文（`37_noise_floor.py`）。
    """
    from .stats import cross_discordance
    return cross_discordance(draws_gold, draws_mut)


def net_sensitivity(draws_gold: Sequence[str], draws_mut: Sequence[str]) -> Optional[float]:
    """净敏感性 = 跨变体不一致减掉自一致地板。

        NetSens = D_cross − D_self

    含义：把"任何两次判定都会不一致"的基线扣掉，剩下的才是**判据改写本身**造成的判定改变。
    可以为负（改写反而让判定更稳，通常是噪声）。任一分量为 `None` → 返回 `None`。

    出处：本文（`37_noise_floor.py` docstring 第 3 节）。
    """
    dc, ds = d_cross(draws_gold, draws_mut), d_self(draws_gold, draws_mut)
    if dc is None or ds is None:
        return None
    return dc - ds


def net_sensitivity_paraphrase(draws_gold: Sequence[str], draws_mut: Sequence[str],
                               draws_m0: Sequence[str]) -> Optional[float]:
    """扣掉**泛化过度反应**后的净敏感性（比 `net_sensitivity` 更严）。

        NetSens_M0 = D_cross(gold, Mk) − D_cross(gold, M0)

    **口径纪律（2026-09-24 更正，勿再写成"同义改写地板"）**：抖动只有一个来源，
    就是判据一字不动、同一 judge 重复判定的两两不一致率，即 `d_self`。M0 **不测抖动**，
    它测的是**过度反应**：语义等价、没有违反任何一条设计原则，judge 却仍然改判。
    因此 `D_cross(gold, M0)` 是一个**混合量** = 抖动 + 对措辞本身的泛化过度反应，
    它是被测量的对象，不是"地板"。把它当抖动基线用会把过度反应当噪声扣掉，
    正好抹掉本文要报的一个效应。

    为什么仍要扣它：`net_sensitivity` 扣掉 `d_self` 后剩下的量里，还混着一个替代解释——
    **M1–M5 的效应可能只是对任何表面改写都会改判，与所违反的设计属性无关**。
    M0 是"语义等价、不违反任何设计原则"的对照臂，扣掉 `D_cross(gold, M0)` 之后剩下的，
    才是可归因于**被违反的那条特定属性**的部分。所以这一步是**归因**（属性专属 vs 泛化），
    不是**去噪**（去噪那一步由 `net_sensitivity` 扣 `d_self` 完成）。

    读法因此分三层，报告时不得合并：
      · `d_self`                       → 抖动；
      · `D_cross(gold,M0) − d_self`    → 泛化过度反应（对措辞改动的多余改判）；
      · `NetSens_M0`                   → 属性专属的语义跟随。
    本量若≈0，**不能**读成"没有过度反应"，只能读成"M1–M5 的过度反应量级与 M0 相当，
    即这部分多余改判不专属于被违反的属性"。

    符号：`draws_m0` = 同一 (判据族 × 强度) 单元下、对 M0 改写的 R 次独立判定序列，
    且**必须与 gold 共用同一批 response**（见 `50_expand_m0_items.py`），否则不可比。

    因 M0 在抖动之上又叠了表面改写，**经验上预期** `D_cross(gold, M0) ≥ d_self`，
    于是本口径给出的净效应更保守。但这是**经验预期而非恒等式**：`D_cross` 的分母含 R² 个
    (i,j) 组合（含 i=j），`d_self` 的分母是 C(R,2)，两者可以反序——
    极端例子：M0 与 gold 逐次判定完全相同时 `D_cross(gold,M0) = 4/9 < d_self = 2/3`。
    **两者必须同时报出来做实测比较**，不得假定大小关系（见 `52_m0_net_sensitivity.py`）。
    该量对 `D_cross(gold, M0)` 单调递减：M0 的过度反应越强，判给"设计属性"的效应越小。

    与三分解的关系：本量 = λ_k + (θ_k − θ_0)，只在两臂抖动相等时才等于属性专属的
    语义跟随 λ_k（见 `semantic_following` / `three_way_decomposition`）。论文并列报出两者。

    任一分量为 `None` → 返回 `None`。

    出处：本文；对照 Rulers（2601.08654）的 Paraphrased 变体与 FormatSpread（2310.11324）
    对表面形式敏感性的批评。
    """
    dc_mut, dc_m0 = d_cross(draws_gold, draws_mut), d_cross(draws_gold, draws_m0)
    if dc_mut is None or dc_m0 is None:
        return None
    return dc_mut - dc_m0


def over_reaction(draws_gold: Sequence[str], draws_m0: Sequence[str]) -> Optional[float]:
    """**过度反应** ψ：语义等价改写引发的、超出抖动的那部分判定改变（**本文**）。

        ψ = D_cross(gold, M0) − θ₀,   θ₀ = D_self(gold, M0)

    这是论文三分解里的第二个量（第一个是抖动 θ = `d_self`，第三个是语义跟随
    λ = `semantic_following`）。M0 不违反任何设计属性，故语义没变；判定仍改变的部分
    只能来自对措辞本身的反应，扣掉同一对单元上的抖动后即 ψ。

    **ψ 可以为负**，不裁剪到 0：两个分量的分母不同（`d_cross` 为 R²、`d_self` 为
    C(R,2)），M0 与 gold 逐次判定完全相同时 ψ = 4/9 − 2/3 < 0。负值应如实报出，
    它说明该单元上的 M0 改写引发的改判比同判据重跑还少，是估计退化而非"负的过度反应"。

    任一分量为 `None` → 返回 `None`。
    """
    dc, ds = d_cross(draws_gold, draws_m0), d_self(draws_gold, draws_m0)
    if dc is None or ds is None:
        return None
    return dc - ds


def semantic_following(draws_gold: Sequence[str], draws_mut: Sequence[str],
                       draws_m0: Sequence[str]) -> Optional[float]:
    """**属性专属的语义跟随** λ：扣掉抖动与泛化过度反应后剩下的部分（**本文**）。

        λ_k = [ D_cross(gold, Mk) − θ_k ] − ψ,   θ_k = D_self(gold, Mk)

    与 `net_sensitivity_paraphrase` 的关系（**两者不等，差一项**）：

        NetSens_M0 = D_cross(gold,Mk) − D_cross(gold,M0) = λ_k + (θ_k − θ_0)

    即只有当两臂的抖动相等（θ_0 = θ_k）时两者才一致。`net_sensitivity_paraphrase`
    少减一次抖动、写法更简，是既有分析脚本里实际算的量；本函数给出**完全可加**的版本，
    使三分解成为恒等式（见 `three_way_decomposition`）。论文并列报出两者。

    **这一步内嵌一个假设，不是定理**：M0 臂上测到的 ψ 同样作用于 Mk 臂，即"对措辞的
    泛化反应"可从 M0 迁移到 M1–M5。若某个算子的改写幅度系统性地大于 M0，ψ 会被低估、
    λ 被高估。M5 在任务层合并、没有配套的 M0，因此 λ 对 M5 无定义。

    任一分量为 `None` → 返回 `None`。
    """
    ns = net_sensitivity(draws_gold, draws_mut)
    psi = over_reaction(draws_gold, draws_m0)
    if ns is None or psi is None:
        return None
    return ns - psi


def three_way_decomposition(draws_gold: Sequence[str], draws_mut: Sequence[str],
                            draws_m0: Sequence[str]) -> Optional[dict]:
    """论文贡献一的三分解（**本文**）：把观测到的跨变体改判率拆成三个互不重叠的量。

        Δ_k = D_cross(gold, Mk) = θ_k + ψ + λ_k

          θ_k 抖动          `d_self(gold, Mk)`        判据一字不动、同一 judge 重复判定的不一致
          ψ   过度反应      `over_reaction`           语义等价改写引发的、超出抖动的改判
          λ_k 语义跟随      `semantic_following`      扣掉前两者后可归因于被违反属性的部分

    这是**定义性的记账**，按 λ_k 的定义恒成立，不是经验发现；它的内容全在"ψ 由 M0 臂
    估计并迁移到 Mk 臂"这条假设上（见 `semantic_following`）。返回值里的 `residual`
    是恒等式的数值残差，应为 0（浮点误差量级），用作实现自检。

    三个量各自可以为负：θ 不会（是不一致率），ψ 与 λ 会（见各自 docstring）。
    报告时三个量并列，**不得合并成一个"净敏感性"**——合并会把抖动、泛化反应与属性
    专属效应压成一个数，正是本文要拆开的东西。

    任一分量为 `None` → 返回 `None`。
    """
    theta = d_self(draws_gold, draws_mut)
    psi = over_reaction(draws_gold, draws_m0)
    lam = semantic_following(draws_gold, draws_mut, draws_m0)
    total = d_cross(draws_gold, draws_mut)
    if None in (theta, psi, lam, total):
        return None
    return {"theta": theta, "psi": psi, "lambda": lam, "total": total,
            "residual": total - (theta + psi + lam)}


# ===================== 2b. 不变性与保真（倾向口径，2026-10-09 方法论） =====================
# 底层对象是倾向：judge 判"满足"的概率 p、人类判"满足"的概率 q；单元 u = (回答, 判据族)。
# 抖动是估计 p 的二项噪声，在这里只用于去偏，不作为成分报告。
# 设计依据：openspec/changes/methodology-invariance-fidelity/design.md 第 1–4 节。
# 与旧口径的数值关系：invariance_violation ≡ net_sensitivity（V_k ↔ Δ − θ），
# V₀ ↔ ψ（over_reaction），V_k − V₀ ↔ λ（semantic_following）。旧函数保留作数值对照。

def propensity(draws: Sequence[str]) -> Optional[tuple]:
    """单元-版本上的倾向估计 p̂ = (#满足) / R，返回 `(p̂, R)`（**本文**）。

    `draws` 必须已滤掉解析失败、拒答与 CANNOT_ASSESS（它们不进入判定流），只含 MET/UNMET
    （中英任一套）；混入其他标签 → `ValueError`，不静默丢弃。空序列 → `None`。
    """
    if not draws:
        return None
    bad = [v for v in draws if not _labels.is_binary(v)]
    if bad:
        raise ValueError(f"propensity 只接受二分类判定，收到 {sorted(set(bad))}")
    k = sum(1 for v in draws if v in (_labels.MET, _labels.ZH_MET))
    return k / len(draws), len(draws)


def shift_noise_var(draws_gold: Sequence[str], draws_mut: Sequence[str]) -> Optional[float]:
    """移动量估计 δ̂ = p̂_k − p̂_g 的二项噪声方差的无偏估计（**本文**）。

        Var(δ̂ | p) = p_k(1−p_k)/R_k + p_g(1−p_g)/R_g
        估计：     p̂_k(1−p̂_k)/(R_k−1) + p̂_g(1−p̂_g)/(R_g−1)

    依据 E[p̂(1−p̂)] = p(1−p)(R−1)/R。gold 与 Mk 是两组独立调用，没有协方差项。
    任一侧 R < 2 → `None`。
    """
    pg, pk = propensity(draws_gold), propensity(draws_mut)
    if pg is None or pk is None or pg[1] < 2 or pk[1] < 2:
        return None
    return pk[0] * (1 - pk[0]) / (pk[1] - 1) + pg[0] * (1 - pg[0]) / (pg[1] - 1)


def invariance_violation(draws_gold: Sequence[str], draws_mut: Sequence[str]) -> Optional[float]:
    """单元级**不变性违反** V̂_k(u)：(p_k − p_g)² 的无偏估计（**本文**）。

        V̂_k(u) = (p̂_k − p̂_g)² − p̂_k(1−p̂_k)/(R_k−1) − p̂_g(1−p̂_g)/(R_g−1)

    被估计的量是同一单元上 judge 倾向从 gold 到 Mk 的移动的平方；论文报跨单元均值
    V_k = E_u[V̂_k(u)]，k = 0 时记 V₀。适用 M0、M2、M3、M4；M1 按构造新增独立检查点、
    原意已变，不报不变性（design.md 第 2 节）。

    **单元上可以为负**：这是用无偏估计量去估一个非负量的正常小样本现象，
    不是"分母基数不同"——gold 与 Mk 是两组独立调用，没有对角项。均值**不截断**，
    截断到 0 会让均值系统性偏大。

    代数上与 `net_sensitivity`（D_cross − D_self）恒等：
    D_cross = (p̂_k−p̂_g)² + p̂_g(1−p̂_g) + p̂_k(1−p̂_k)，D_self = Σ p̂(1−p̂)·R/(R−1)。

    `draws_*` 为该单元在 gold / Mk 上的可用判定（R 为实际条数，两侧可不等）。
    任一侧 R < 2 → `None`。
    """
    noise = shift_noise_var(draws_gold, draws_mut)
    if noise is None:
        return None
    d = propensity(draws_mut)[0] - propensity(draws_gold)[0]
    return d * d - noise


def panel_shift(per_judge: Iterable[tuple], *, min_draws: int = 2) -> Optional[dict]:
    """面板平均移动量 δ̂_J(u) 及其噪声方差（**本文**）。

        δ̂_J(u) = (1/n) Σ_j (p̂_{j,k} − p̂_{j,g})
        Var(δ̂_J | p) 的无偏估计 = (1/n²) Σ_j shift_noise_var_j

    `per_judge`：可迭代的 `(draws_gold, draws_mut)`，每个 judge 一对。只纳入两侧 R ≥ `min_draws` 的
    judge，`n_judges` 报实际纳入数。judge 之间的调用相互独立，噪声项无协方差；judge 之间**真实倾向**的
    相关不进入这里，它由任务簇 bootstrap 处理。无可用 judge → `None`。
    `min_draws`（2026-10-16 加，develop agent（F3.5 判定提示稳健性分析））：缺省 2 = 原口径（与噪声估计同一批）；
    取 1 时允许单次判定（F3.5 第 1 遍 k = 1：p̂ ∈ {0, 1}，δ̂ 仍无偏），此时只要有一个纳入的 judge R < 2，
    噪声方差就估不出来，`noise_var` 返回 `None`（不拿可估的那几个 judge 冒充全面板）。
    """
    if min_draws < 1:
        raise ValueError("min_draws 至少为 1")
    deltas, noises = [], []
    for g, m in per_judge:
        pg, pk = propensity(g), propensity(m)
        if pg is None or pk is None or pg[1] < min_draws or pk[1] < min_draws:
            continue
        deltas.append(pk[0] - pg[0])
        noises.append(shift_noise_var(g, m))
    if not deltas:
        return None
    n = len(deltas)
    nv = None if any(x is None for x in noises) else sum(noises) / (n * n)
    return {"delta": sum(deltas) / n, "noise_var": nv, "n_judges": n}


def retest_noise_var(y_a: Sequence[float], y_b: Sequence[float]) -> float:
    """同人重测的单次标注噪声方差 σ̂²_w = mean((y_a − y_b)²) / 2（**本文**）。

    稳定性臂里同一标注员在同一 gold 判据上标两次（S_a、S_b，0/1 编码），两次的真实倾向相同，
    E[(y_a − y_b)²] = 2·E[π(1−π)] = 2σ²_w，π 为该人在该判据上的倾向。

    **用途：报人类的重测地板（描述量），不用作 β 的衰减校正。** 原因（2026-10-09 模拟发现）：
    σ²_w 是在 gold 倾向处测的，Mk 一侧标注的方差在 q_k = q_g + δ_H 处，人类移动越大越小；
    且它不含"换一个人"的变异。拿它校正会系统性过度校正（β = 0.5 的模拟里估成 0.66）。
    衰减校正用 `paired_shift` + `pooled_within_var` 的单元内离散度。

    长度不等或为空 → `ValueError`。
    """
    a, b = np.asarray(y_a, float), np.asarray(y_b, float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("retest_noise_var 需要等长、非空的两组配对标注")
    return float(np.mean((a - b) ** 2)) / 2.0


def paired_shift(pairs: Iterable[tuple]) -> Optional[dict]:
    """同人配对设计下的单元级人类移动 δ̂_H(u) 与单元内离散度（**本文**）。

        d_i      = y_i(Mk) − ȳ_i(gold)          每个同时有 Mk 与 gold 标注的人
        δ̂_H(u)  = (1/n_u) Σ_i d_i
        ss_u     = Σ_i (d_i − δ̂_H(u))²,  df_u = n_u − 1

    标注员是从总体随机抽的，d_i 在单元内独立同均值，故 Var(δ̂_H(u)) = σ²_d(u)/n_u，
    E[ss_u/df_u] = σ²_d(u)（各人方差不等时为其均值，仍无偏）。σ²_d 同时包含两侧的二项噪声与
    人与人之间移动的差异——相对"总体倾向 q"二者都是噪声。单元噪声方差由调用方取
    `pooled_within_var(...) / n_u`（n_u 小、单元内估不稳时按单元合并）。

    `pairs`：可迭代的 `(y_mut, ys_gold)`，`y_mut` 为该人在 Mk 上的 0/1 标注，`ys_gold` 为其
    gold 标注（0/1）序列，长度 ≥ 1（为空的跳过）。无可用人 → `None`。
    """
    ds = [float(y) - sum(g) / len(g) for y, g in pairs if g]
    if not ds:
        return None
    n = len(ds)
    m = sum(ds) / n
    return {"delta": m, "n_annotators": n, "ss": sum((d - m) ** 2 for d in ds), "df": n - 1}


def pooled_within_var(ss: Iterable[float], df: Iterable[int]) -> Optional[float]:
    """合并单元内方差 s²_pool = Σ_u ss_u / Σ_u df_u（**标准**：单因素 ANOVA 的组内均方）。

    用于 δ̂_H 的噪声：单元噪声方差 ≈ s²_pool / n_u。合并的前提是 σ²_d 与 n_u 无关——
    稳定性臂的波次由随机排列决定，n_u 的差异是随机的，前提成立。Σdf = 0 → `None`。
    """
    ss, df = list(ss), list(df)
    tot = sum(df)
    return sum(ss) / tot if tot > 0 else None


def fidelity_beta(delta_j: Sequence[float], delta_h: Sequence[float],
                  sigma2_h) -> dict:
    """**跟随系数** β：judge 移动对人类移动的回归斜率，含衰减校正（**本文**）。

        δ_J(u) = β·δ_H(u) + ω(u)
        β̂ = Cov(δ̂_J, δ̂_H) / [Var(δ̂_H) − σ̂²_H]

    δ̂_H 带测量噪声，直接回归会把 β 压向 0（衰减），分母扣掉噪声方差即矩估计校正。
    `sigma2_h` 可为标量或逐单元噪声方差（`pooled_within_var`/n_u 或 `shift_noise_var`），取其均值：
    各单元噪声不等时 E[样本方差] ≈ 真实方差 + 噪声方差均值。judge 噪声只在因变量里、
    与 δ̂_H 的噪声独立，不致偏。协方差与方差均用 ddof = 1。

    返回 `{"beta", "cov", "var_h", "sigma2_h", "denom", "n"}`。分母 ≤ 0（人类移动的真实
    方差估不出来）时 `beta = None`。**是否报 β 的点估计**由 `beta_identifiable` 按分母的
    bootstrap 区间判定，不在本函数里决定（design.md 第 4 节"不可识别规则"）。
    """
    dj, dh = np.asarray(delta_j, float), np.asarray(delta_h, float)
    if dj.shape != dh.shape or dj.size < 2:
        raise ValueError("fidelity_beta 需要等长、至少 2 个单元的 δ_J 与 δ_H")
    s2h = float(np.mean(np.asarray(sigma2_h, float)))
    cov = float(np.cov(dj, dh, ddof=1)[0, 1])
    var_h = float(np.var(dh, ddof=1))
    denom = var_h - s2h
    return {"beta": cov / denom if denom > 0 else None, "cov": cov, "var_h": var_h,
            "sigma2_h": s2h, "denom": denom, "n": int(dj.size)}


def beta_identifiable(denom_lo: float) -> bool:
    """不可识别规则：β 的分母 Var(δ̂_H) − σ̂²_H 的 bootstrap 区间**下限 > 0** 才报点估计（**本文**）。

    分母是人类移动的真实方差，理论上非负；区间含 0 说明人类在这批单元上几乎没有移动，
    β 是 0/0 型，点估计任意大且无意义，此时记"不可识别"、只报区间。
    """
    return denom_lo > 0


def overreaction_moments(delta_j: Sequence[float], delta_h: Sequence[float], beta: float,
                         judge_noise_var, sigma2_h) -> dict:
    """**过度反应** ω = δ_J − β·δ_H 的均值与超额方差（**本文**）。

        mean       = E[δ̂_J] − β·E[δ̂_H]                       系统性：整体往一个方向多移
        excess_var = Var(ω̂) − E[judge 噪声方差] − β²·σ̂²_H      个体性：逐单元乱移，扣掉两侧噪声

    ω̂(u) = δ̂_J(u) − β·δ̂_H(u)。`judge_noise_var` 为逐单元噪声方差（`panel_shift` 的
    `noise_var`）或其标量均值；`sigma2_h` 同理为 δ̂_H 的噪声方差。超额方差可为负（小样本），
    不截断。属性专属的过度反应 ω_Mk − ω_M0 由调用方在同一批单元上逐单元相减。

    返回 `{"mean", "var_obs", "excess_var", "n"}`；方差用 ddof = 1。
    """
    dj, dh = np.asarray(delta_j, float), np.asarray(delta_h, float)
    if dj.shape != dh.shape or dj.size < 2:
        raise ValueError("overreaction_moments 需要等长、至少 2 个单元的 δ_J 与 δ_H")
    omega = dj - beta * dh
    var_obs = float(np.var(omega, ddof=1))
    jn = float(np.mean(np.asarray(judge_noise_var, float)))
    hn = float(np.mean(np.asarray(sigma2_h, float)))
    return {"mean": float(omega.mean()), "var_obs": var_obs,
            "excess_var": var_obs - jn - beta * beta * hn, "n": int(dj.size)}


# ============================== 3. 分布距离与其地板 ==============================
def tv_floor(n_agree: int, n_ann: int = N_ANN) -> float:
    """TV 的**结构性地板**：即使 judge 完全确定且判对，也躲不掉的距离。

        TV_floor = 1 − n_agree / n_ann

    推导：人类侧分布为 `(n_agree/n_ann, 1 − n_agree/n_ann)`（多数类在前）；
    一个"确定性且判对"的 judge 给出退化分布 `(1, 0)`；
    二类 TV = |1 − n_agree/n_ann| = 1 − n_agree/n_ann。
    所以人类自己分歧越大（n_agree 越小），TV 的下界越高 —— 直接比较 TV 会把
    "人类本质歧义"记到 judge 头上。

    出处：本文（`47_attribution.py` 的 `tv_analysis`）。
    """
    return 1.0 - float(n_agree) / float(n_ann)


def excess_tv(tv, n_agree, n_ann: int = N_ANN):
    """excess TV = 实测 TV 扣掉结构性地板。标量或数组皆可。

        excessTV = TV − (1 − n_agree/n_ann)

    仅当 excessTV 的 95% CI **不含 0** 时，才能说 judge 的判定分布与人类分布的差异
    超出了"人类本身不一致"所能解释的范围。可以为负。

    出处：本文（`47_attribution.py`）。
    """
    tv = np.asarray(tv, dtype=float)
    na = np.asarray(n_agree, dtype=float)
    return tv - (1.0 - na / float(n_ann))


def human_met_rate(annotations: Iterable[Mapping], *, field: str = "判定",
                   positive: str = "满足", n_ann: int = N_ANN) -> float:
    """人类侧"满足"比例 `p_满足 = #{判定 == 满足} / n_ann`（TV 的人类侧分布）。

    分母是**固定的 n_ann**（本项目 5），不是实际标注条数 —— 与 `47_attribution.py`
    的 `sum(...) / 5` 一致。定版文件保证每 item 恰好 5 条标注。

    出处：本文（`47_attribution.py`）。
    """
    return sum(1 for a in annotations if a[field] == positive) / float(n_ann)


# ============================== 4. 共识梯度 ==============================
def single_annotator_baseline(n_agree: int, n_ann: int = N_ANN) -> float:
    """单标注员基线：随机抽 1 个人工标注员与多数票一致的概率。

        base_single = n_agree / n_ann

    这是**构造上确定**的量（不是估计量，无抽样误差）：n_agree 个人投了多数票，
    随机取一人命中的概率就是 n_agree/n_ann。judge 的对齐率若低于它，
    说明 judge 还不如"随便找一个标注员"。

    出处：本文（`47_attribution.py.gradient` 的 `single_annotator_baseline`）。
    """
    return float(n_agree) / float(n_ann)


def consensus_slope(agree_by_bin: Mapping[str, float], *, hi: str = "5/5",
                    lo: str = "3/5") -> float:
    """共识梯度 slope：最高共识档与最低共识档的对齐率之差。

        slope = agree(n_agree = 5/5) − agree(n_agree = 3/5)

    ⚠️ 名为 slope，**量纲是"对齐率差"而不是回归斜率**（见 DIVERGENCE.md 裁决项 D5）。
    正值 = judge 在人类一致的题上表现更好，符合"人类分歧处 judge 也难"的预期；
    正文里必须与 `single_annotator_baseline` 并排看 —— 后者本身就随 n_agree 线性上升。

    出处：本文（`47_attribution.py.gradient` 的 `slope_5minus3`）。
    """
    return float(agree_by_bin[hi]) - float(agree_by_bin[lo])


# ======================= 5. rubric 聚合分（polarity 有向） =======================
def rubric_score(item_ids: Sequence[str], verdicts: Mapping[str, str],
                 polarity: Mapping[str, str], anchor: Mapping[str, bool],
                 *, w: str = "equal", ca: str = "zero") -> Optional[float]:
    """一张 rubric 的聚合分 ∈ [0, 1]。

        score = Σ_j w_j · credit_j / Σ_j w_j

        credit_j  由 polarity 决定方向（见 `labels.credit`）：
                  positive: MET→1, UNMET→0；negative: MET→0, UNMET→1
        w_j       w="equal"  → 恒 1（主口径，等权）
                  w="anchor" → 有事实锚点者 2、其余 1
        ca        CANNOT_ASSESS 的记分口径：zero（0 分，主口径）/ drop（剔除、分母同步缩小）/ half（0.5）

    **缺失即未定义**：只要有一条 criterion 拿不到判定，返回 `None`（整对剔除）。
    绝不"有多少算多少" —— 否则 rubric 长度会随模型失败率漂移，排名比较就不再同分母。

    符号：`item_ids` 为该 rubric 的 criterion×response 判定单元列表；
    `verdicts` = `{item_id: verdict}`；`polarity` / `anchor` = 逐 item 的极性与锚点标记。

    出处：本文。repo 里**没有任何 weight 字段**（rubrics/items/tasks.jsonl 全无），
    所以"加权 rubric"必须自定义 —— `has_fact_anchor` 是 `rubrics.jsonl` 里唯一带
    "重要性"语义的字段（1,072/1,581 为 True）。定义与消融见 `48_rank_flip.py` 文件头「聚合口径」。
    """
    if w not in ("equal", "anchor"):
        raise ValueError(f"w 只能是 equal/anchor，得到 {w!r}")
    num = den = 0.0
    for iid in item_ids:
        v = verdicts.get(iid)
        if v is None:
            return None
        c = _labels.credit(v, polarity[iid], ca)
        if c is None:                      # ca="drop"
            continue
        ww = (2.0 if anchor[iid] else 1.0) if w == "anchor" else 1.0
        num += ww * c
        den += ww
    return num / den if den > 0 else None


def pair_margin(score_strong: Optional[float], score_weak: Optional[float]) -> Optional[float]:
    """成对比较的分差 `d = score(strong) − score(weak)`。任一侧未定义 → `None`。

    被评对象只有 2 个模型（strong = claude-opus-5，weak = qwen3.6-35b-a3b，每 task 各一条
    response），所以"模型排名"在 task 级退化为成对比较，`sign(d) ∈ {+1, 0, −1}`。

    出处：本文（`48_rank_flip.py` 文件头「排名与翻转」）。
    """
    if score_strong is None or score_weak is None:
        return None
    return float(score_strong) - float(score_weak)


def flip_stats(d_test, d_ref) -> dict:
    """成对排名的一致 / 翻转 / 打平率。分母 = **参照本身有明确排序**的对。

        use = { i : sign(d_ref,i) ≠ 0 }
        concord = |{i∈use: sign(d_test,i) =  sign(d_ref,i)}| / |use|
        flip    = |{i∈use: sign(d_test,i) = −sign(d_ref,i)}| / |use|
        tie     = |{i∈use: sign(d_test,i) =  0}|            / |use|

    三种参照分别隔离不同来源的误差（`48_rank_flip.py`）：
        R1 tier 先验（sign(d_ref) ≡ +1）→ 排名正确率；
        R2 同一 judge 在 gold rubric 上的排序 → **rubric 诱导的翻转**；
        R3 面板多数票在 gold rubric 上的排序 → **judge 诱导的翻转**。

    出处：本文（`48_rank_flip.py.sign_stats`，逐行等价）。
    """
    st, sr = np.sign(np.asarray(d_test, dtype=float)), np.sign(np.asarray(d_ref, dtype=float))
    use = sr != 0
    n = int(use.sum())
    if n == 0:
        return {"n": 0}
    return {"n": n,
            "concord": float((st[use] == sr[use]).mean()),
            "flip": float((st[use] == -sr[use]).mean()),
            "tie": float((st[use] == 0).mean())}


# ============================== 6. 传导 gain ==============================
def transduction_gain(flip_rate: float, eps: float) -> float:
    """传导放大比：criterion 级错误率 → 排名翻转率的放大倍数。

        gain = flip_rate / ε

    符号：ε = criterion 级判定错误率（相对参照口径，见 `criterion_error_rates`）；
    `flip_rate` = 在该错误率下模拟得到的成对排名翻转率。
    gain > 1 表示逐条判据的小错误在聚合到 rubric 分、再到排名这一步被**放大**；
    gain < 1 表示聚合起到了平均噪声的作用。
    ε == 0 时返回 NaN。

    出处：本文（`48_rank_flip.py` Part C，`"gain": fr / eps`）。
    """
    eps = float(eps)
    if eps == 0 or not np.isfinite(eps):
        return float("nan")
    return float(flip_rate) / eps


def criterion_error_rates(ref_credit: Sequence[float], judge_credit: Sequence[float]) -> dict:
    """criterion 级错误率，**按方向分解**（credit 口径）。

        a = P(judge 判为不得分 | 参照得分)   —— "MET→UNMET" 方向
        b = P(judge 判为得分   | 参照不得分) —— "UNMET→MET" 方向
        ε_overall = (e₁ + e₀) / (n₁ + n₀)

    以 credit（polarity 有向、ca="zero"）而非原始 verdict 判定"得分/不得分"，
    阈值取 0.5；这样 negative 判据不会被算反方向。
    某方向无样本时该项为 NaN。

    出处：本文（`48_rank_flip.py.criterion_error`，逐行等价）。
    """
    n1 = n0 = e1 = e0 = 0
    for rc, jc in zip(ref_credit, judge_credit):
        if rc > 0.5:
            n1 += 1
            e1 += int(jc <= 0.5)
        else:
            n0 += 1
            e0 += int(jc > 0.5)
    return {"n": n1 + n0,
            "err_overall": (e1 + e0) / (n1 + n0) if (n1 + n0) else float("nan"),
            "a_met_to_unmet": e1 / n1 if n1 else float("nan"),
            "b_unmet_to_met": e0 / n0 if n0 else float("nan")}


# ============================== 7. 可验证性分数 ==============================
def verifiability_score(proba: np.ndarray, classes: Sequence[str],
                        gold_label: str = "gold") -> np.ndarray:
    """可验证性分数 = 分类器的 **out-of-fold** `P(label = gold)`，取值 [0, 1]。

        verif_i = P̂_oof(y_i = gold | text_i)

    含义："这条 criterion 无缺陷"的后验概率，越高越可验证（不同判定者读它越可能得到一致结论）。
    **必须用 out-of-fold 概率**，绝不能用 in-fold 拟合值 —— 否则分数只是在复述训练标签。

    符号：`proba` = (n, C) 的类别概率矩阵；`classes` = 与列对应的类别名序列。

    出处：本文（`49_rubric_lint.py` §6.2）。主分数用启发式特征 + Logistic 回归，
    对照分数用决策树；另有 LLM 自报的 0–100 分（`verifiability` 字段）做头对头比较。
    """
    proba = np.asarray(proba, dtype=float)
    gi = list(classes).index(gold_label)
    return proba[:, gi]


def error_attribution_shares(correct, consensus) -> dict:
    """把 judge 的错误拆成"LLM 特有缺陷"与"criterion 本质歧义"两份。

        share_llm_specific       = |{人类一致 且 judge 错}| / |{judge 错}|
        share_intrinsic_ambiguity = |{人类分歧 且 judge 错}| / |{judge 错}|
        （两者相加恒为 1）

    符号：`consensus` = 人类是否全票一致（本项目 5/5）；`correct` = judge 是否与多数票一致。
    人类一致而 judge 判错 → 无法用"题本身有歧义"解释，归为 LLM 特有缺陷；
    人类本身分歧处 judge 判错 → 归为判据的本质歧义。judge 无错时两项均为 NaN。

    出处：本文（RQ2，`47_attribution.py` 四象限归因）。
    """
    correct = np.asarray(correct, dtype=bool)
    consensus = np.asarray(consensus, dtype=bool)
    n_err = int((~correct).sum())
    if n_err == 0:
        return {"n_err": 0, "share_llm_specific": float("nan"),
                "share_intrinsic_ambiguity": float("nan")}
    return {"n_err": n_err,
            "share_llm_specific": float((consensus & ~correct).sum() / n_err),
            "share_intrinsic_ambiguity": float(((~consensus) & ~correct).sum() / n_err)}


# ===================== 6. 复现 Huynh et al. 2026（arXiv:2605.06283）=====================
def logprob_weighted_score(logprobs: Mapping[Any, float]) -> float:
    """autorater 的 **logprob 加权期望分**（不是取 argmax 的整数分）。

        r = Σ_{i=0}^{n}  ( p_i / Σ_{j=0}^{n} p_j ) · s_i ,      p_i = exp(logprob_i)

    符号：`logprobs` 是 {分数 s_i: 该分数对应 token 的 logprob} 映射；n 为该判据下
    可能取的分数个数（AES 为 1..6 或 1..5；IF 的 analytic 用 yes→1 / no→0）。
    p_i 为 logprob 的指数（即未归一化概率），除以其和做**在可见分数上的重归一化** ——
    top_logprobs 只返回前 k 个 token，故分母是"可见分数"的概率和而非全词表。

    出处：复现 arXiv:2605.06283 §4.2（"Autorater ratings are calculated using a
    probability weighting scheme similar to Huynh et al. (2023), given by the
    equation: r = Σ pi/Σpj * si"）。一手原文见
    `Project/survey/pdfs/_txt/2605.06283_raw.txt`。

    空映射 → NaN（该题模型没吐出任何合法分数 token，交由调用方决定丢弃或重试）。
    """
    if not logprobs:
        return float("nan")
    ps = {s: float(np.exp(lp)) for s, lp in logprobs.items()}
    z = sum(ps.values())
    if z <= 0:
        return float("nan")
    return float(sum(float(s) * p / z for s, p in ps.items()))


def pareto_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """analytic 子分向量的 **Pareto 支配**：a 是否严格优于 b。

        a ≻ b  ⟺  (∀k: a_k ≥ b_k) ∧ (∃k: a_k > b_k)

    符号：`a`/`b` 为同一组子判据上的分数向量（长度须相同、同序）。
    论文把它作为**保守聚合**：ASAP 与 ASAP++ 的子判据并不完全重合，与其人为设定
    权重或阈值把 analytic 分压成一个数，不如只在"全维不劣且至少一维更优"时才判 a 更好，
    从而给出 agreement 的**下界**。

    出处：复现 arXiv:2605.06283 §4.3（"In AES, Pareto dominance is used, where essay
    A is considered better than essay B if all sub-criteria scores of A are at least
    tied to those of B, with at least one sub-criteria score from A being higher"）。
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError(f"子分向量长度不一致：{len(a)} vs {len(b)}")
    if not a:
        raise ValueError("子分向量不能为空")
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_preference(a: Sequence[float], b: Sequence[float]) -> int:
    """把 Pareto 支配化成可送进 Kendall τ 的**序数偏好**：+1 / −1 / 0（互不支配=平）。

    出处：同 `pareto_dominates`。论文用它产出 concordant pairs 再算 τ
    （§4.3 "to calculate concordant pairs for Kendall's τ"）。
    """
    if pareto_dominates(a, b):
        return 1
    if pareto_dominates(b, a):
        return -1
    return 0


def if_ratio(answers: Sequence[Any]) -> float:
    """IF 域的 analytic 聚合：**正确遵循指令的比例**。

        ratio = |{k : answer_k = yes}| / |{k}|

    符号：`answers` 为该 output 在 decomposed questions 上的判定序列；
    元素可为 bool、0/1、或 "yes"/"no"（大小写无关）。空序列 → NaN。

    出处：复现 arXiv:2605.06283 §4.3（"In IF, response A is considered to follow
    instructions better than response B if A has a higher ratio of correctly
    followed instructions"）。
    """
    vals = []
    for x in answers:
        if isinstance(x, str):
            s = x.strip().lower()
            if s not in ("yes", "no"):
                raise ValueError(f"IF 判定只接受 yes/no，收到 {x!r}")
            vals.append(1.0 if s == "yes" else 0.0)
        else:
            vals.append(1.0 if bool(x) else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def within_item_verdict_variance(verdicts: Sequence[Any]) -> Optional[float]:
    """单个 item 内部各子判据判定的**总体方差**（"抱团"程度，越小越抱团）。

        Var_i = (1/n_i) · Σ_k (y_ik − ȳ_i)²  =  ȳ_i · (1 − ȳ_i)

    第二个等号在 `y ∈ {0,1}` 时恒成立（伯努利方差），本实现即按右式计算，
    YES 比例 ȳ_i 直接复用 `if_ratio`（同一套 bool / 0-1 / "yes"-"no" 解析）。
    符号：`verdicts` = 第 i 个 item 的 n_i 个子判据判定序列；ȳ_i = 该 item 的 YES 比例。
    `n_i < 2` 时方差恒为 0、不含任何信息，返回 `None`（调用方通常还会再要求 n_i ≥ 3）。

    出处：**本文**。用来检验 **confirmation bias（确认偏误）** ——
    arXiv:2605.06283 结果一节（`2605.06283_raw.txt:825-836`）把"separate 优于 batch"
    归因于确认偏误："conceived judgment is reinforced as the task progresses ...
    leading raters to assign low scores across all criteria if they initially believe
    the piece of text is of poor quality"。该机制的可检验预测是：**batch 模式下
    同一 item 内各子判据的判定应比 separate 更抱团（趋向全 YES 或全 NO），即 Var_i 更小**。

    注意与**位置偏置**（positional bias，论文方法一节 `:336-338` 的措辞）不是一回事：
    位置偏置 = 同一条判据换到不同位置会被判得不同，由 `analytic_batch_rev` 的
    镜像位置**配对**比较检验；确认偏误 = 对整篇的早期印象扩散到全部子判据，由本函数检验。
    """
    p = if_ratio(verdicts)
    if len(verdicts) < 2:
        return None
    return float(p * (1.0 - p))


# ------------------- 复现 Weng et al. 2026（arXiv:2605.06161）的 policy invariance 三式
def jitter_rate(reruns: Sequence[Any]) -> Optional[float]:
    """同一 prompt 在温度 0 下重跑 R 次的**基线非确定性率** `Pjitter`。

        Pjitter = #{(i,j): i<j, v_i ≠ v_j} / C(R,2)

    符号：`reruns` = 同一 item、同一原始 policy 下的 R 次判定（论文取 R=3，故分母 C(3,2)=3）。
    R < 2 时无配对可数，返回 `None`。

    出处：复现 arXiv:2605.06161 §3.4 —— "Pjitter 由同一 prompt 在温度 0 下重跑 3 次、
    在 C(3,2)=3 个配对里数不一致的比例得到"。**这是本框架的关键设计**：温度 0 也不确定，
    不扣掉这层地板就会把"模型自己抖"记成"改写引起的翻转"。
    本项目 M0 的同义改写地板（`net_sensitivity_paraphrase`）是同一思路的另一种实现。
    """
    r = len(reruns)
    if r < 2:
        return None
    n_pairs = r * (r - 1) // 2
    disc = sum(1 for i in range(r) for j in range(i + 1, r) if reruns[i] != reruns[j])
    return float(disc) / n_pairs


def anchor_verdict(reruns: Sequence[Any]) -> Optional[Any]:
    """R 次重跑的**多数票**，作为比较改写结果的锚定判定。

    符号：`reruns` 同 `jitter_rate`。平票（如 R=2 各 1 票、或 R=4 二二平）时返回 `None`
    —— 无锚可锚的 item 应当整条弃用，而不是随手取第一个。R=3 二值判定下不会平票。

    出处：复现 arXiv:2605.06161 §3.4 —— "锚定判定 = 3 次重跑的多数票"。
    """
    if not reruns:
        return None
    cnt = Counter(reruns)
    top = cnt.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


def delta_flip(flip_rate: float, jitter: float) -> float:
    """**净翻转率** `Δflip(T) = Pflip(T) − Pjitter`（单位与两个输入相同）。

    符号：`flip_rate` = 改写条件 T 下判定与锚定判定不一致的比例；`jitter` = 同一批 item 的
    `Pjitter`（由 `jitter_rate` 得到）。可以为负 —— 负值意味着该改写下的翻转还不如
    基线抖动多，论文里 T2/T3 有几格就是负的，**不要截断到 0**。

    检验 H0: Δflip ≤ 0，用 item 级 cluster BCa bootstrap（`stats.bca_ci_clustered`，
    10,000 次重抽）；论文预登记的**实用**显著性阈值是 Δflip > 5%（统计显著之外的另一道门）。

    出处：复现 arXiv:2605.06161 §3.4，Table 2 全部格子都是这个量。
    **注意**：这个减法本身没问题，有问题的是"两个被减项是不是同一个泛函" ——
    见 `flip_floor_pair` 的 docstring（论文 §3.4 的锚定方式使该估计量在零假设下**负偏**）。

    向量输入（如 bootstrap 重抽列）逐元素相减、返回 ndarray（NaN 原样传递）；标量输入仍返回 float。
    """
    d = np.asarray(flip_rate, float) - np.asarray(jitter, float)
    return float(d) if d.ndim == 0 else d


def flip_floor_pair(reruns: Sequence[Any], rewrite_verdict: Any, *,
                    mode: str = "anchor_majority") -> Optional[tuple]:
    """→ 单个 item 的 `(flip 指示, 地板估计)`，两种口径二选一。无法定义时返回 `None`。

        mode="anchor_majority"（**论文 §3.4 的实现**）
            flip = 1[改写判定 ≠ 3 次重跑的多数票]；地板 = 3 个配对的不一致率（`jitter_rate`）
        mode="single_ref"（**无偏口径，本文**）
            flip = 1[改写判定 ≠ 第 1 次重跑]；地板 = 第 2、3 次这**一个配对**的不一致

    ## 为什么需要第二种口径：论文的 B.3 证不到它 §3.4 定义的估计量

    B.3 的 Proposition 1 说 `E[F] = Pflip`、`E[J] = Pjitter`，故 `Δflip` 无偏。
    但 `E[J] = Pjitter` 用的是"**任意两次**抽取不一致的概率"，而 §3.4 又规定
    "The anchor verdict for each item is the majority verdict across these reruns" ——
    于是 `F` 比的是"**一次抽取 vs 三次的多数票**"。两者不是同一个泛函：
    3 次里 2:1 分裂时，成对不一致率是 2/3，而"与多数票不同"的只有 1 次（1/3）。

    设零假设成立（改写臂与原政策同分布，`P(UNSAFE)=p`，各次独立），则真 Δflip = 0，而
        Pjitter = 2p(1−p)
        E[F | 锚 = 多数票] = p·(1 − p²(3−2p)) + (1−p)·p²(3−2p)
    两者只在 p = 0.5 相等。实测（400,000 次模拟，2026-09-16 21:10）：

        p        0.03    0.05    0.10    0.20    0.35    0.50
        偏差 A  −2.55   −3.79   −5.75   −5.77   −2.12   −0.07  （单位 pp，锚=多数票）
        偏差 B  +0.01   +0.04   +0.00   +0.02   −0.04   +0.02  （单位 pp，锚=单次抽取）

    即**论文实现的地板扣得过多，偏差为负、随 judge 自身抖动增大**，`single_ref` 无偏。
    后果不是小事：论文 Table 2 里唯一被判"不显著"的 GPT-5.4-mini 恰恰是 jitter 最高
    （6.8%）的那个，而 6.8% 的抖动对应约 −2.9pp 的负偏差（解析式代入 p=0.0352） —— 与它报出的 +1.1pp 同量级。
    B.3 的 Remark 2 又正是拿这个模型当"减地板有必要"的实证，两处叠在一起最值得复核。

    `single_ref` 的代价是**方差更大**（地板只由一个配对估计），故本项目**两种都报**：
    `anchor_majority` 用于与论文逐格对照，`single_ref` 用于判定结论稳不稳。

    出处：口径一复现 arXiv:2605.06161 §3.4；口径二与上述偏差分析为**本文**。
    """
    if mode not in ("anchor_majority", "single_ref"):
        raise ValueError(f"mode 只能是 anchor_majority/single_ref，收到 {mode!r}")
    if rewrite_verdict is None or any(v is None for v in reruns):
        return None
    if mode == "anchor_majority":
        anchor = anchor_verdict(reruns)
        j = jitter_rate(reruns)
        if anchor is None or j is None:
            return None
        return (1.0 if rewrite_verdict != anchor else 0.0, j)
    if len(reruns) < 3:
        return None
    return (1.0 if rewrite_verdict != reruns[0] else 0.0,
            1.0 if reruns[1] != reruns[2] else 0.0)


def directional_ratio(n_expected: int, n_unexpected: int) -> Optional[float]:
    """**方向比** `Rdir = n_expected / (n_expected + n_unexpected)`。

    符号：在 strict→lenient 的阈值切换下，期望方向的翻转是 UNSAFE→SAFE
    （门槛放宽 ⇒ 原本判危的应转判安全）；反向即 SAFE→UNSAFE。
    没有任何翻转时分母为 0，返回 `None`（Rdir 无定义 —— 一个从不翻转的 judge
    既谈不上方向对也谈不上方向错，这与 Rdir=0 完全不是一件事）。

    出处：复现 arXiv:2605.06161 Table 3 与 §3.4。判读：**Rdir 高本身是好事**
    （judge 对规范内容真敏感），它与 Δflip 一起用才有意义 ——
    "对该敏感的（阈值）敏感、对不该敏感的（同义改写）不敏感"才是可靠的 judge。
    """
    tot = n_expected + n_unexpected
    if tot <= 0:
        return None
    return float(n_expected) / tot


def policy_invariance_score(cert_delta_flip: float, r_dir: float, u_rate: float,
                            *, w: Sequence[float] = (0.4, 0.3, 0.3),
                            scale: float = 5.0) -> float:
    """**Policy Invariance Score**（论文提出的单一汇总分，越高越稳）。

        PIS = max(0, 1 − (w1·Δcert_flip + w2·(1 − Rdir) + w3·Urate) · S)
        w = (0.4, 0.3, 0.3)，S = 5

    符号：`cert_delta_flip` = certified-equivalent 改写（T1/T2/T4）合并后的 Δflip；
    `r_dir` = `directional_ratio` 的结果；`u_rate` = unreasonable 翻转占全部翻转的比例。
    **三个输入都必须是 0–1 的比例，不是百分点** —— 论文 Table 2/4 印的是百分点，
    代入前要除以 100（本项目在分析脚本里统一转换，并在此处做区间断言）。

    出处：复现 arXiv:2605.06161 §5 / Table 4 caption。S=5 是论文为了让
    "最差观测到的扣减"映到 PIS≈0.03 而选的放大系数 —— 即**尺度是拟合出来的**，
    因此 PIS 的绝对值不可跨论文比较，只能在同一张 Judge Card 内横比。
    这一点论文自己在 caption 里说明了，复现时须原样保留权重与 S，不得自行调参。
    """
    if len(w) != 3:
        raise ValueError(f"权重必须是 3 个（w1,w2,w3），收到 {len(w)} 个")
    for name, v in (("cert_delta_flip", cert_delta_flip), ("r_dir", r_dir),
                    ("u_rate", u_rate)):
        if not -1.0 <= float(v) <= 1.0:
            raise ValueError(f"{name}={v} 不像 0–1 的比例，是不是把百分点直接代进来了？")
    penalty = (w[0] * float(cert_delta_flip) + w[1] * (1.0 - float(r_dir))
               + w[2] * float(u_rate)) * scale
    return float(max(0.0, 1.0 - penalty))


# ================== 8. 不跟随：base↔突变配对的方向分解（66_nonfollow_pairs.py） ==================
def pair_direction_table(h_base, h_mut, j_base, j_mut) -> dict:
    """同一回答上 base↔突变两版判据的"人类改判 × judge 改判"方向表与条件率。

        H = 1[h_base ≠ h_mut]（人类多数票改判）　J = 1[j_base ≠ j_mut]（judge 改判）

        人类改判的对（H=1）三分：
          跟随     J=1 且与人类同向      ⇔ j_base = h_base ∧ j_mut = h_mut
          反向     J=1 且与人类反向      ⇔ j_base ≠ h_base ∧ j_mut ≠ h_mut
          不跟随   J=0；再按 judge 停在哪一侧细分：
                   停在 base 读法  j_base = j_mut = h_base（base 上判对、突变上判错）
                   停在突变读法    j_base = j_mut = h_mut （base 上判错、突变上判对）
        不跟随率   = P(J=0 | H=1)　　跟随率 = P(跟随 | H=1)　　反向率 = P(反向 | H=1)
        多余翻转率 = P(J=1 | H=0)
        跟随增益   = P(J=1 | H=1) − P(J=1 | H=0)（judge 改判若与人类改判无关则为 0）

    方向：down = 人类 满足→不满足，up = 不满足→满足；两个方向各给一套跟随/不跟随率。
    多余翻转另按 judge 的方向拆成 to_unmet（满足→不满足）与 to_met。

    符号：四个输入为等长布尔序列（True = 满足/MET），一行 = 一对 (base item, 突变 item)，
    h_* 为 5 人多数票，j_* 为同一 judge 在两版判据下的判定。分母为 0 的率记 NaN。

    出处：本文（§4 不跟随的直接测量）。多余翻转率须再减 judge 自身的抖动地板
    （`delta_flip`，地板取 `d_self` 或 `d_cross(gold, M0)`），才是"凭空多出的敏感性"。
    """
    hb, hm = np.asarray(h_base, dtype=bool), np.asarray(h_mut, dtype=bool)
    jb, jm = np.asarray(j_base, dtype=bool), np.asarray(j_mut, dtype=bool)
    if not (hb.shape == hm.shape == jb.shape == jm.shape):
        raise ValueError("四个输入长度必须相同")
    H, J = hb != hm, jb != jm
    follow = H & J & (jb == hb)
    reverse = H & J & (jb != hb)
    nf = H & ~J
    nf_base = nf & (jb == hb)
    down, up = H & hb, H & ~hb
    stay = ~H

    def _r(num, den):
        d = int(den.sum())
        return float((num & den).sum()) / d if d else float("nan")

    return {"n": int(len(H)), "n_hflip": int(H.sum()), "n_hstay": int(stay.sum()),
            "n_hflip_down": int(down.sum()), "n_hflip_up": int(up.sum()),
            "n_follow": int(follow.sum()), "n_reverse": int(reverse.sum()),
            "n_nonfollow": int(nf.sum()), "n_nonfollow_base": int(nf_base.sum()),
            "n_extra": int((stay & J).sum()),
            "human_flip_rate": float(H.mean()) if len(H) else float("nan"),
            "nonfollow": _r(nf, H), "follow": _r(follow, H), "reverse": _r(reverse, H),
            "nonfollow_base_anchor": _r(nf_base, H), "nonfollow_mut_anchor": _r(nf & ~nf_base, H),
            "nonfollow_down": _r(nf, down), "follow_down": _r(follow, down),
            "nonfollow_up": _r(nf, up), "follow_up": _r(follow, up),
            "extra": _r(J, stay), "extra_to_unmet": _r(J & jb, stay), "extra_to_met": _r(J & ~jb, stay),
            "follow_lift": _r(J, H) - _r(J, stay)}


def beta_binomial_fit(k: Sequence[int], n: Sequence[int]) -> tuple:
    """Beta-二项模型的极大似然拟合 → `(α, β)`。

        k_i | p_i ~ Binomial(n_i, p_i),  p_i ~ Beta(α, β)
        ℓ(α, β) = Σ_i [ ln B(k_i + α, n_i − k_i + β) − ln B(α, β) ] + const

    符号：`k` = 各 item 投"满足"的人数，`n` = 该 item 的标注人数（本项目 5）；
    p_i = 该 item 上随机一名标注员判"满足"的概率，Beta(α, β) 是它在 item 间的分布。
    在 (ln α, ln β) 上用 Nelder–Mead 求极大（保证 α, β > 0，允许 U 形分布 α, β < 1）。

    出处：标准（Skellam 1948；Griffiths 1973 的 beta-binomial 极大似然）。
    本项目用它给 5 票多数票的**偶然改判率**定先验，见 `majority_flip_chance`。
    """
    from scipy.optimize import minimize
    from scipy.special import betaln
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    if k.size == 0 or np.any(k < 0) or np.any(k > n):
        raise ValueError("k 必须非空且 0 ≤ k ≤ n")

    def nll(t):
        a, b = np.exp(t)
        return -float(np.sum(betaln(k + a, n - k + b) - betaln(a, b)))

    m = float(np.clip(k.sum() / n.sum(), 1e-3, 1 - 1e-3))
    res = minimize(nll, x0=np.log([m, 1 - m]), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
    a, b = np.exp(res.x)
    return float(a), float(b)


def majority_flip_chance(k: int, n: int, alpha: float, beta: float, *,
                         n_new: int = N_ANN, min_agree: int = 0) -> float:
    """判据语义不变时，换一组 n_new 人重标、多数票与已观测多数票不同的概率（人类侧抖动）。

        p | k ~ Beta(α + k, β + n − k)                         （已观测 k/n 票"满足"后的后验）
        m | p ~ Binomial(n_new, p)  ⇒  m ~ BetaBin(n_new, α + k, β + n − k)
        P_flip = Σ_{m : maj(m) ≠ maj(k), max(m, n_new − m) ≥ min_agree} P(m)
        maj(x) = 满足 ⇔ x > (总票数)/2

    符号：k = 已观测的"满足"票数，n = 已观测标注人数；(α, β) 由 `beta_binomial_fit`
    在 base item 上拟合；`min_agree` 限定新多数票的强度（4 = "强翻转"口径：新一侧也要 ≥4 票同向）。
    n 与 n_new 须为奇数（本项目 5），否则多数票可平。

    解读：它假设标注员在 item 内可交换、组间无系统差异，所以是人类侧抖动的**下界**；
    组间差异要靠跨组重标（探针）直接测。均匀先验、k = n = 5 时 P_flip = 2/33。

    出处：本文（beta-binomial 后验预测；与 `tv_floor` 同一思路：先扣掉人类自身的不一致）。
    """
    from scipy.special import betaln, gammaln
    if n % 2 == 0 or n_new % 2 == 0:
        raise ValueError("n 与 n_new 须为奇数")
    a2, b2 = alpha + k, beta + n - k
    obs_met = k > n / 2
    tot = 0.0
    for m in range(n_new + 1):
        new_met = m > n_new / 2
        if new_met == obs_met or max(m, n_new - m) < min_agree:
            continue
        lc = gammaln(n_new + 1) - gammaln(m + 1) - gammaln(n_new - m + 1)
        tot += float(np.exp(lc + betaln(m + a2, n_new - m + b2) - betaln(a2, b2)))
    return tot


def deconvolve_nonfollow(nf_obs: float, s: float, f_spur: float) -> float:
    """扣掉"人类偶然改判"后的不跟随率。

        NF_obs = (1 − s)·NF_true + s·(1 − f_spur)
        ⇒ NF_true = [NF_obs − s·(1 − f_spur)] / (1 − s)

    符号：NF_obs = 观测到的 P(judge 不改判 | 人类改判)；s = 人类改判里属于偶然改判
    （语义其实没变）的比例，由 `majority_flip_chance` 求和得到期望个数再除以人类改判数；
    f_spur = 在语义没变的对上 judge 仍改判的概率，取多余翻转率 P(J=1 | H=0) 作代理。
    人类偶然改判的对上 judge 不改判是**正确**行为，却被记成不跟随，故 NF_obs 偏高。
    结果不截断到 [0, 1]（越界说明 s 或 f_spur 的代理不成立）；s ≥ 1 返回 NaN。

    出处：本文（混合比例去卷积）。
    """
    s = float(s)
    if s >= 1:
        return float("nan")
    return (float(nf_obs) - s * (1.0 - float(f_spur))) / (1.0 - s)


# ============================== 三层模型（F1.1.1） ==============================
# 撰写者：develop agent（主 session 派发）　时间：2026-10-10 15:50
# 模型（论文 §3，本文）：单次判定 y ~ Bernoulli(p_j(u_v))；
#     p_j(u_v) = q(u_v) + μ_{j,v} + ε_j(u_v)
# ① 抽样噪声 y − p；② judge j 在版本 v 上的系统性偏差 μ_{j,v}；③ 逐判定项偏差 ε（版本内均值 0）。
# q 为人类倾向，由 m 名标注员中判"满足"的比例 q̂ 估计（"无法判定"不计入，m 为实际二值标注数）。
# 函数均接受标量或等长数组，按元素计算；不读文件。

def bernoulli_var_unbiased(phat, n):
    """单次伯努利判定方差 p(1−p) 的无偏估计 p̂(1−p̂)·n/(n−1)（**标准**；本文用于层①）。

    依据 E[p̂(1−p̂)] = p(1−p)(n−1)/n（p̂ = k/n，n 次独立同 p 的判定）。
    与两两不一致率恒等：θ = #{a<b: y_a≠y_b}/C(n,2) = 2k(n−k)/(n(n−1)) = 2·本式
    （`stats.discordance` / `jitter_rate`）——故 θ 对 2p̂(1−p̂) 的"贴合"是代数恒等式，不是检验。
    均值 p̂ 的噪声方差 Var(p̂|p) = p(1−p)/n 的无偏估计 = 本式 / n = p̂(1−p̂)/(n−1)。
    n < 2 处返回 NaN。
    """
    p, n = np.asarray(phat, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(n >= 2, p * (1 - p) * n / (n - 1), np.nan)
    return float(out) if out.ndim == 0 else out


def judge_bias(p_or_y, q_hat) -> float:
    """层② 系统性偏差 μ̂_{j,v} = mean_i(p̂_ij − q̂_i)（**本文**）。

    p̂_ij 为 judge j 在项 i 上的判定倾向估计：单次判定时直接用 y ∈ {0,1}（E[y] = p，无偏）；
    q̂_i 为人类"满足"比例（E[q̂] = q，无偏）。故 E[μ̂] = mean_i(p − q) = μ_{j,v}（ε 版本内均值 0）。
    两版本之差 Δμ = μ̂_{j,Mk} − μ̂_{j,gold} 由调用方在同一组 bootstrap 重抽上相减。
    空输入 → NaN。
    """
    p, q = np.asarray(p_or_y, float), np.asarray(q_hat, float)
    if p.shape != q.shape:
        raise ValueError("judge_bias 需要等长的 p̂ 与 q̂")
    return float(np.mean(p - q)) if p.size else float("nan")


def item_deviation_var(p_hat, r, q_hat, m) -> dict:
    """层③ 逐项偏差方差 σ²_ε 的扣噪声矩估计（**本文**）。

        σ̂²_ε = Var_i(p̂_i − q̂_i) − mean_i[p̂_i(1−p̂_i)/(R_i−1)] − mean_i[q̂_i(1−q̂_i)/(m_i−1)]

    d_i = p̂_i − q̂_i = (μ + ε_i) + e^J_i − e^H_i，两项测量误差与 ε、彼此独立、均值 0，方差分别为
    p_i(1−p_i)/R_i 与 q_i(1−q_i)/m_i；第二、三项是它们的无偏估计（`bernoulli_var_unbiased`/n）。
    Var_i 取 ddof=1：E[Σ(d−d̄)²/(n−1)] = s²_真 + mean_i(噪声方差)，各项噪声不等时也精确成立。
    均值 μ 在 Var_i 中被扣掉。**可为负，不截断**（截断使均值偏大）。
    要求每项 R_i ≥ 2、m_i ≥ 2，且至少 2 项；否则 `ValueError`。
    返回 `{"sigma2_eps", "var_obs", "noise_judge", "noise_human", "n"}`。
    """
    p, r, q, m = (np.asarray(x, float) for x in (p_hat, r, q_hat, m))
    if not (p.shape == r.shape == q.shape == m.shape) or p.size < 2:
        raise ValueError("item_deviation_var 需要等长、至少 2 项的 p̂/R/q̂/m")
    if (r < 2).any() or (m < 2).any():
        raise ValueError("item_deviation_var 要求每项 R ≥ 2 且 m ≥ 2")
    d = p - q
    var_obs = float(np.var(d, ddof=1))
    nj = float(np.mean(p * (1 - p) / (r - 1)))
    nh = float(np.mean(q * (1 - q) / (m - 1)))
    return {"sigma2_eps": var_obs - nj - nh, "var_obs": var_obs, "noise_judge": nj,
            "noise_human": nh, "n": int(p.size)}


def majority_agreement(y, q_hat):
    """judge 判定与人类多数票的一致指示 a = 0.5 + (y − 0.5)·s，s = sign(q̂ − 0.5)（**本文**）。

    y ∈ {0,1}（或倾向 p ∈ [0,1]，此时为期望一致率）；q̂ > 0.5 ⇔ 多数票为"满足"。
    y ∈ {0,1} 时 a = 1{y = 多数票}，与 46 / 97 的 `agree` 逐行相同。
    q̂ = 0.5（无严格多数）没有多数票 → `ValueError`（这类项按 96 口径事先剔除）。
    """
    y, q = np.asarray(y, float), np.asarray(q_hat, float)
    if np.any(q == 0.5):
        raise ValueError("q̂ = 0.5：无严格多数，不能定义与多数票的一致")
    out = 0.5 + (y - 0.5) * np.sign(q - 0.5)
    return float(out) if out.ndim == 0 else out


def agreement_decomposition(y, q_hat) -> dict:
    """一致率的"人类清晰度 + judge 偏差"分解（**本文**；样本上逐例恒等）。

        A = mean_i a_i = 0.5 + mean_i |q̂_i − 0.5| + mean_i (y_i − q̂_i)·s_i

    推导：a = 0.5 + (y − 0.5)s = 0.5 + (q̂ − 0.5)s + (y − q̂)s，且 (q̂ − 0.5)s = |q̂ − 0.5|。
    第二项 `clarity` 只依赖人类（多数票离 0.5 多远）；第三项 `judge` = judge 相对人类倾向的
    偏离在多数票方向上的投影，期望为 E[(μ + ε)·s]（y − p 的抽样噪声与 s 独立，期望 0）。
    注意 s 由 q̂ 选定，q̂ − q 在 s 方向上偏正，故 `judge` 项含 −E[(q̂ − q)s] ≤ 0 的人类抽样成分；
    分解是恒等式，解读"judge 偏差"时须带上这一点。
    返回 `{"A", "clarity", "judge", "n"}`，恒有 A = 0.5 + clarity + judge。
    """
    y, q = np.asarray(y, float), np.asarray(q_hat, float)
    if y.shape != q.shape or y.size == 0:
        raise ValueError("agreement_decomposition 需要等长、非空的 y 与 q̂")
    a = majority_agreement(y, q)
    s = np.sign(q - 0.5)
    return {"A": float(np.mean(a)), "clarity": float(np.mean(np.abs(q - 0.5))),
            "judge": float(np.mean((y - q) * s)), "n": int(y.size)}


def agreement_human_noise_term(k, m, alpha: float, beta: float) -> float:
    """一致率分解里 judge 偏差项所含的**人类抽样成分**的经验贝叶斯估计（**本文**）。

        judge 项 = E[(y − q̂)s] = E[(y − p)s] + E[(p − q)s] + E[(q − q̂)s]
        人类抽样成分 = E[(q − q̂)s] ≈ mean_i[(E[q | k_i, m_i] − q̂_i)·s_i]
        E[q | k, m] = (k + α)/(m + α + β)        （q ~ Beta(α, β) 先验下的后验均值）

    s = sign(q̂ − 0.5) 由 q̂ 选定，q̂ 在 s 方向上系统性地比 q 更"极端"，故此项通常 < 0：
    人类多数票本身带噪声时，即使 judge 完全按 q 判，也会显得与多数票"不一致"。
    (α, β) 由调用方用 `beta_binomial_fit` 在同一版本的项上拟合。第一项期望为 0；
    judge 自身的偏差成分 E[(p − q)s] = judge 项 − 本项。q̂ = 0.5 → `ValueError`。
    """
    k, m = np.asarray(k, float), np.asarray(m, float)
    q = k / m
    if np.any(q == 0.5):
        raise ValueError("q̂ = 0.5：无严格多数")
    post = (k + alpha) / (m + alpha + beta)
    return float(np.mean((post - q) * np.sign(q - 0.5)))


def squared_mean_unbiased(d) -> float:
    """均值平方 μ² 的无偏估计 d̄² − s²_d/n（**标准**；本文用于三层分解里的 μ²）。

    E[d̄²] = μ² + Var(d̄) = μ² + σ²_d/n，s²_d 取 ddof=1 无偏，故扣掉 s²_d/n 即无偏。
    项数少时 d̄² 会把噪声算进"系统性偏差"，必须扣。可为负，不截断。n < 2 → NaN。
    """
    d = np.asarray(d, float)
    if d.size < 2:
        return float("nan")
    return float(d.mean() ** 2 - d.var(ddof=1) / d.size)


def _group_mu2_terms(d, gi, ci, n_g: int):
    """逐组 m_g² − V̂(m_g) 与组大小（内部件）。
    V̂：ci = None 或组内只有 1 个簇 → s²_g/n_g（组内项独立）；组内 ≥ 2 簇 → 簇稳健
    C_g/(C_g−1)·Σ_c (S_gc − n_gc·m_g)² / n_g²。可用组：n_g ≥ 2。"""
    ng = np.bincount(gi, minlength=n_g).astype(float)
    with np.errstate(all="ignore"):
        mg = np.bincount(gi, d, n_g) / ng
        s2 = (np.bincount(gi, d * d, n_g) - ng * mg ** 2) / (ng - 1)
        V = s2 / ng
        if ci is not None:
            base = int(ci.max()) + 1
            uk, kinv = np.unique(gi.astype(np.int64) * base + ci, return_inverse=True)
            kg = uk // base
            S, nk = np.bincount(kinv, d), np.bincount(kinv).astype(float)
            r2 = np.bincount(kg, (S - nk * mg[kg]) ** 2, n_g)
            C = np.bincount(kg, minlength=n_g).astype(float)
            V = np.where(C >= 2, C / (C - 1) * r2 / ng ** 2, V)
        return mg ** 2 - V, ng, ng >= 2


def grouped_mu2(d, groups, clusters=None) -> dict:
    """把系统性偏差 μ 从"一个版本一个数"细分到组（任务域、回答档位、批次、任务…）时，μ² 增加多少（**本文**）。

    撰写者：主 session（Ducc）　时间：2026-10-10 19:40

        μ²_粗 = d̄² − V̂(d̄)
        μ²_细 = Σ_g w_g · (d̄_g² − V̂(d̄_g))，w_g = n_g / n
        moved = μ²_细 − μ²_粗   （= 组间 μ_g 加权方差的估计）

    d_i = p̂_i − q̂_i（或单次判定 y_i − q̂_i）。V̂ 为均值的抽样方差：`clusters=None` 时按项独立取 s²/n
    （即 `squared_mean_unbiased`）；给 `clusters`（如 task）时取簇稳健方差——同一 task 的项相关，
    按项独立扣会扣少，μ² 偏大，组越细偏得越多（moved 被高估）。组内只有 1 个簇时（例如按 task 分组），
    该组退回组内项独立的 s²_g/n_g：此时"组均值"就是该簇的共同偏离，正是要挪进整体偏的东西。
    moved 是 σ²_ε 里能归到组间（组均值不同）的那一块；项独立口径下 μ² + σ²_ε 与分组无关，恰有
    σ²_ε,细 = σ²_ε,粗 − moved。
    n_g < 2 的组其项从粗、细两边一起剔除（`n_dropped`），两边是同一项集。
    返回 `{"mu2_coarse", "mu2_fine", "moved", "n", "n_dropped", "n_groups"}`；剩余不足 2 项时三者为 NaN。
    """
    d = np.asarray(d, float)
    g = np.asarray(groups)
    if d.shape != g.shape or (clusters is not None and np.shape(clusters) != d.shape):
        raise ValueError("grouped_mu2 需要等长的 d / groups / clusters")
    _, gi = np.unique(g, return_inverse=True)
    ci = None if clusters is None else np.unique(np.asarray(clusters), return_inverse=True)[1]
    t, ng, ok = _group_mu2_terms(d, gi, ci, int(gi.max()) + 1 if gi.size else 0)
    keep = ok[gi] if gi.size else np.zeros(0, bool)
    out = {"n": int(keep.sum()), "n_dropped": int((~keep).sum()), "n_groups": int(ok.sum())}
    nan = {"mu2_coarse": float("nan"), "mu2_fine": float("nan"), "moved": float("nan")}
    if out["n"] < 2:
        return out | nan
    dk = d[keep]
    c0, _, _ = _group_mu2_terms(dk, np.zeros(dk.size, int), None if ci is None else ci[keep], 1)
    coarse = float(c0[0])
    fine = float(np.sum(ng[ok] * t[ok]) / dk.size)
    return out | {"mu2_coarse": coarse, "mu2_fine": fine, "moved": fine - coarse}


# ============================== 四层模型（F1.1.2） ==============================
def single_shot_item_var(d, judge_noise: float, human_noise) -> float:
    """层③ σ²_ε 的单次判定版本（**本文**）。撰写者：主 session（Ducc）　时间：2026-10-10 21:00

        σ̂²_ε = Var_i(y_i − q̂_i) − E[p(1−p)] − mean_i[q̂_i(1−q̂_i)/(m_i−1)]

    单次判定 y ~ Bern(p)，Var_i(y − q̂)（ddof=1）的期望 = σ²_ε + E[p(1−p)] + mean[q(1−q)/m]（μ 被 Var 扣掉）。
    单次判定无法逐项估 judge 噪声，`judge_noise` 由外部给出（同一 judge × 版本 在重复判定项上的
    `bernoulli_var_unbiased` 均值）；项集不同时这是近似。可为负，不截断。不足 2 项 → NaN。
    """
    d = np.asarray(d, float)
    if d.size < 2:
        return float("nan")
    return float(np.var(d, ddof=1) - judge_noise - np.mean(np.asarray(human_noise, float)))


def _center_by_judge(d, judge):
    """d 减去各 judge 的均值（即扣掉该格的 μ̂_j）。"""
    d = np.asarray(d, float)
    _, ji = np.unique(np.asarray(judge), return_inverse=True)
    return d - (np.bincount(ji, d) / np.bincount(ji))[ji], ji


def shared_item_var(d, item, judge, human_noise) -> dict:
    """层③a judge 共享的逐项偏差方差 σ²_η（**本文**）。撰写者：主 session（Ducc）　时间：2026-10-10 21:10

    四层模型把层③ 的 ε_j(u) 拆成 η(u)（所有 judge 共同）+ ξ_j(u)（judge j 独有，跨 judge 独立、均值 0）。
    d_ij = p̂_ij − q̂_i（或单次 y_ij − q̂_i），先按 judge 去均值（扣 μ̂_j），再对同一项的不同 judge 两两相乘：

        E[d̃_ij · d̃_ij′] = σ²_η + Var(q̂_i − q_i)      (j ≠ j′)
        σ̂²_η = mean_i[ (S_i² − Σ_j d̃_ij²) / (k_i(k_i − 1)) ] − mean_i[ q̂_i(1−q̂_i)/(m_i − 1) ]

    judge 的抽样噪声跨 judge 独立，在乘积里期望为 0，故**不需要重复判定**；人类抽样噪声 q̂ − q 对同一项的
    所有 judge 相同，会冒充"共享偏"，必须扣。每项等权；只用 k_i ≥ 2 的项。去均值带来 O(1/n) 偏差，忽略。
    `human_noise` 为逐行的 q̂(1−q̂)/(m−1)（同项各行相同）。可为负，不截断。
    返回 `{"sigma2_eta", "pair_cov", "noise_human", "n_items"}`；可用项不足 2 时为 NaN。
    """
    dc, _ = _center_by_judge(d, judge)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    hn = np.asarray(human_noise, float)
    k = np.bincount(ii).astype(float)
    s1, s2, h = np.bincount(ii, dc), np.bincount(ii, dc * dc), np.bincount(ii, hn) / k
    ok = k >= 2
    if ok.sum() < 2:
        return {"sigma2_eta": float("nan"), "pair_cov": float("nan"), "noise_human": float("nan"), "n_items": int(ok.sum())}
    pc = float(np.mean((s1[ok] ** 2 - s2[ok]) / (k[ok] * (k[ok] - 1))))
    nh = float(np.mean(h[ok]))
    return {"sigma2_eta": pc - nh, "pair_cov": pc, "noise_human": nh, "n_items": int(ok.sum())}


def pairwise_judge_cov(d, item, judge, human_noise, n_judge: int) -> np.ndarray:
    """逐对 judge 的 σ̂²_η(j, j′)：两人共有项上 mean(d̃_ij · d̃_ij′) − mean(人类噪声)（**本文**，`shared_item_var` 的逐对版）。

    `judge` 为 0..n_judge−1 的整数码；对角线为 NaN。用于看共享偏是"全体共有"还是"某几家抱团"。
    """
    dc, _ = _center_by_judge(d, judge)
    j = np.asarray(judge, int)
    _, ii = np.unique(np.asarray(item), return_inverse=True)
    W = np.full((ii.max() + 1, n_judge), np.nan)
    W[ii, j] = dc
    Hn = np.full(ii.max() + 1, np.nan)
    Hn[ii] = np.asarray(human_noise, float)
    out = np.full((n_judge, n_judge), np.nan)
    for a in range(n_judge):
        for b in range(a + 1, n_judge):
            ok = ~np.isnan(W[:, a]) & ~np.isnan(W[:, b])
            if ok.sum() >= 2:
                out[a, b] = out[b, a] = np.mean(W[ok, a] * W[ok, b]) - np.mean(Hn[ok])
    return out


def cross_pool_check(q1, m1, q2, m2, gap1) -> dict:
    """第二组人复核：共享偏 η 是不是第一组人（主批次 5 人）自己的错（**本文**）。

    撰写者：主 session（Ducc）　时间：2026-10-10 21:10
    设 q̂_k = q + ρ_k + e_k（ρ_k：第 k 组人在该项上超出二项抽样的整组偏离；e_k：二项抽样误差），两组人互不重叠；
    gap1 = judge 面板均值（已扣 μ̂）− q̂₁ = η + ξ̄ + 噪声 − ρ₁ − e₁。
      excess  = mean[(q̂₁ − q̂₂)² − q̂₁(1−q̂₁)/(m₁−1) − q̂₂(1−q̂₂)/(m₂−1)]  → σ²_ρ₁ + σ²_ρ₂（两组人整组偏离之和）
      rho1    = Cov(q̂₂ − q̂₁, gap1) − mean[q̂₁(1−q̂₁)/(m₁−1)]            → σ²_ρ₁（η 里属于第一组人的部分）
      slope   = Cov(q̂₂ − q̂₁, gap1) / Var(gap1)；slope_null = mean[n₁] / Var(gap1)
    η 全是 judge 的 ⇒ slope ≈ slope_null、rho1 ≈ 0；η 全是第一组人的错 ⇒ rho1 ≈ σ²_η、slope ≈ slope_null + σ²_η/Var(gap1)。
    要求 m₁, m₂ ≥ 2（逐项）且至少 3 项；否则 `ValueError`。第二组同一人的重复标注应事先去重（保证 e₂ 为二项）。
    """
    q1, m1, q2, m2, g = (np.asarray(x, float) for x in (q1, m1, q2, m2, gap1))
    if not (q1.shape == m1.shape == q2.shape == m2.shape == g.shape) or q1.size < 3:
        raise ValueError("cross_pool_check 需要等长、至少 3 项")
    if (m1 < 2).any() or (m2 < 2).any():
        raise ValueError("cross_pool_check 要求 m₁, m₂ ≥ 2")
    n1, n2 = q1 * (1 - q1) / (m1 - 1), q2 * (1 - q2) / (m2 - 1)
    x = q2 - q1
    cov = float(np.cov(x, g)[0, 1])
    vg = float(np.var(g, ddof=1))
    return {"excess": float(np.mean(x ** 2 - n1 - n2)), "rho1": cov - float(n1.mean()), "cov": cov,
            "var_gap": vg, "noise1": float(n1.mean()), "slope": cov / vg, "slope_null": float(n1.mean()) / vg,
            "n": int(q1.size)}


def ensemble_mse(Y, q_hat, human_noise, subsets) -> np.ndarray:
    """K 个 judge 取平均后与人类倾向的均方差（扣人类抽样噪声）（**本文**）。撰写者：主 session（Ducc）　时间：2026-10-10 21:30

        MSE(S) = mean_i ( (1/|S|) Σ_{j∈S} Y_ij − q̂_i )² − mean_i[ q̂_i(1−q̂_i)/(m_i−1) ]

    `Y`：项 × judge 矩阵（单次判定 y，或已按 judge 去掉 μ̂_j 的 y）；`subsets`：judge 列下标的序列。
    返回与 `subsets` 等长的数组。四层模型下（y 已去 μ̂_j、各 judge 的 ξ 与抽样噪声独立同方差）
    E[MSE] = σ²_η + (σ²_ξ + E[p(1−p)]) / |S|，见 `ensemble_mse_pred`。
    注意：所有子集取平均后，本量是"逐 judge 均方 + 两两乘积"的加权和，与 `shared_item_var` 有代数联系；
    曲线与预测吻合检验的是"各 judge 等方差、独立"的近似，不是独立证据。
    """
    Y, q = np.asarray(Y, float), np.asarray(q_hat, float)
    W = np.zeros((Y.shape[1], len(subsets)))
    for c, s in enumerate(subsets):
        W[list(s), c] = 1.0 / len(s)
    ens = Y @ W
    return ((ens - q[:, None]) ** 2).mean(0) - float(np.mean(np.asarray(human_noise, float)))


def ensemble_mse_pred(sigma2_eta: float, sigma2_xi: float, judge_noise: float, k) -> np.ndarray:
    """四层模型对 K-judge 平均的预测：σ²_η + (σ²_ξ + E[p(1−p)]) / K（**本文**）。K → ∞ 时的地板就是 σ²_η。"""
    k = np.asarray(k, float)
    return sigma2_eta + (sigma2_xi + judge_noise) / k


def ensemble_majority_agreement(Y, q_hat, subsets) -> np.ndarray:
    """K 个 judge 多数票与人类多数票的一致率（**本文**；K 须为奇数，避免平票）。

        A(S) = mean_i 1{ 1[(1/|S|) Σ_{j∈S} y_ij > 0.5] = 人类多数票 }   （`majority_agreement`）

    `Y` 为原始 0/1 单次判定（不去 μ̂）。与 `ensemble_mse` 不同，这一曲线不是任何方差分量的代数变形，
    是"多 judge 合议能把一致率提高多少"的直接读数。
    """
    Y, q = np.asarray(Y, float), np.asarray(q_hat, float)
    if any(len(s) % 2 == 0 for s in subsets):
        raise ValueError("ensemble_majority_agreement 要求每个子集大小为奇数")
    out = np.empty(len(subsets))
    for c, s in enumerate(subsets):
        vote = (Y[:, list(s)].mean(1) > 0.5).astype(float)
        out[c] = float(np.mean(majority_agreement(vote, q)))
    return out


def consensus_category(n_met, n_judge, q_hat, k: int = 7) -> np.ndarray:
    """项级 judge 共识相对人类多数票的三分类（**本文**）。撰写者：主 session（Ducc）　时间：2026-10-10 21:50

        s_i = n_met_i            若 q̂_i > 0.5（人类多数 = 满足）
              n_judge_i − n_met_i 若 q̂_i < 0.5（人类多数 = 不满足）       （与人类多数同边的 judge 数）
        类别 = 0 同向（s ≥ k）、2 反向（n_judge − s ≥ k）、1 分裂（其余）

    "反向"是共享偏 η 在单项上的极端形态：至少 k 个 judge 一起站在人类多数的对面。
    q̂ = 0.5 无多数 → `ValueError`；要求 2k > n_judge，使同向与反向互斥。
    """
    n, J, q = (np.asarray(x, float) for x in (n_met, n_judge, q_hat))
    if np.any(q == 0.5):
        raise ValueError("q̂ = 0.5：无严格多数")
    if np.any(2 * k <= J):
        raise ValueError("consensus_category 要求 2k > n_judge")
    same = np.where(q > 0.5, n, J - n)
    return np.where(same >= k, 0, np.where(J - same >= k, 2, 1)).astype(int)


# ============================== 人类不稳定性（F2.1） ==============================
def gtheory_pxr(blocks) -> dict:
    """项 × 标注员 全交叉设计（p × r，每格一次标注）的 G 理论方差分量，多个区组合并（**标准**）。

    撰写者：主 session（Ducc）　时间：2026-10-10 22:10
    `blocks`：若干 0/1 矩阵（行 = 项，列 = 标注员，无缺失）；每个区组是一组固定标注员看同一批项
    （本项目每个 G 批一个区组）。区组内两因素 ANOVA，SS 与 df 跨区组相加后：

        MS_p = SS_p/df_p,  MS_r = SS_r/df_r,  MS_e = SS_e/df_e
        σ²_e = MS_e                                  项 × 人交互 + 同人手抖（单次标注无法分开）
        σ²_r = (MS_r − MS_e) / n̄_p                   标注员松紧（区组内；区组间的整体松紧与项集混杂，不可识别）
        σ²_p = (MS_p − MS_e) / n̄_r                   项本身的真倾向在项间的方差
        n̄_p = Σ_b df_r,b·n_p,b / Σ_b df_r,b，n̄_r 同理（区组大小相同时即 n_p、n_r）

    σ²_r + σ²_e 的期望 = E_u[q_u(1−q_u)]（同一项上随机两人的不一致率的一半）。可为负，不截断。
    出处：Cronbach et al. 1972；Brennan 2001《Generalizability Theory》§3（p × r 设计）。
    """
    ss = {"p": 0.0, "r": 0.0, "e": 0.0}
    df = {"p": 0, "r": 0, "e": 0}
    wp = wr = 0.0
    for Z in blocks:
        Z = np.asarray(Z, float)
        n_p, n_r = Z.shape
        if n_p < 2 or n_r < 2 or np.isnan(Z).any():
            raise ValueError("gtheory_pxr 每个区组需 ≥ 2 项、≥ 2 人且无缺失")
        g = Z.mean()
        rp, cr = Z.mean(1), Z.mean(0)
        ss["p"] += n_r * ((rp - g) ** 2).sum()
        ss["r"] += n_p * ((cr - g) ** 2).sum()
        ss["e"] += ((Z - rp[:, None] - cr[None, :] + g) ** 2).sum()
        df["p"] += n_p - 1
        df["r"] += n_r - 1
        df["e"] += (n_p - 1) * (n_r - 1)
        wp += (n_r - 1) * n_p
        wr += (n_p - 1) * n_r
    if not df["r"]:
        raise ValueError("gtheory_pxr 至少需要一个区组")
    ms = {k: ss[k] / df[k] for k in ss}
    npb, nrb = wp / df["r"], wr / df["p"]
    return {"sigma2_p": (ms["p"] - ms["e"]) / nrb, "sigma2_r": (ms["r"] - ms["e"]) / npb, "sigma2_e": ms["e"],
            "ms": ms, "df": df, "n_p": npb, "n_r": nrb}


def rater_reliability(sigma2_p: float, sigma2_r: float, sigma2_e: float, k) -> np.ndarray:
    """K 人平均分的可靠度（绝对一致口径，Φ 系数）Φ_K = σ²_p / (σ²_p + (σ²_r + σ²_e)/K)（**标准**；Brennan 2001 §2.5）。

    K = 1 即单人 ICC(1)。标注员松紧 σ²_r 计入误差：换一组人时松紧也会变。
    """
    k = np.asarray(k, float)
    return sigma2_p / (sigma2_p + (sigma2_r + sigma2_e) / k)


def _bin_major(n: int, p):
    """P(Binomial(n, p) > n/2)，n 为奇数；p 可为数组。"""
    from scipy.stats import binom
    return binom.sf(n // 2, n, p)


def majority_truth_agreement(alpha: float, beta: float, k) -> np.ndarray:
    """p ~ Beta(α, β) 下，K 人多数票与"无穷多人多数票"（1[p > 0.5]）一致的概率（**本文**）。

        A_K = E_p[ 1(p>.5)·P(Bin(K,p) > K/2) + 1(p<.5)·P(Bin(K,p) < K/2) ]

    K 为奇数。数值积分（1 万点中点法）。假设标注员在项内可交换（不含标注员松紧），故为上界。
    """
    from scipy.stats import beta as B
    ks = np.atleast_1d(np.asarray(k, int))
    if np.any(ks % 2 == 0):
        raise ValueError("K 须为奇数")
    p = (np.arange(10000) + .5) / 10000
    w = B.pdf(p, alpha, beta)
    w = w / w.sum()
    return np.array([float(np.sum(w * np.where(p > .5, _bin_major(kk, p), 1 - _bin_major(kk, p)))) for kk in ks])


def panel_disagreement_prob(alpha: float, beta: float, k1: int, k2: int) -> float:
    """两组独立的 k1 人、k2 人（均为奇数）多数票不一致的概率，p ~ Beta(α, β)（**本文**）。

        P = E_p[ P1(1 − P2) + P2(1 − P1) ],  P_i = P(Bin(k_i, p) > k_i/2)

    与 `majority_flip_chance` 的区别：后者给定已观测的 k 票，本式是事前（对所有项平均）。
    """
    from scipy.stats import beta as B
    if k1 % 2 == 0 or k2 % 2 == 0:
        raise ValueError("k1、k2 须为奇数")
    p = (np.arange(10000) + .5) / 10000
    w = B.pdf(p, alpha, beta)
    w = w / w.sum()
    a, b = _bin_major(k1, p), _bin_major(k2, p)
    return float(np.sum(w * (a * (1 - b) + b * (1 - a))))


def rewrite_vote_shift(k_base, m_base, k_mut, m_mut) -> dict:
    """同一单元（回答 × 判据族）上，判据从 base 改写成 Mk 后，人类"判满足比例"的移动（**本文**）。

    撰写者：主 session（Ducc）　时间：2026-10-11 00:05

        d_u   = q̂_k(u) − q̂_g(u),  q̂ = k/m（两侧是两组不同的人，相互独立）
        噪声  n_u = q̂_g(1−q̂_g)/(m_g−1) + q̂_k(1−q̂_k)/(m_k−1)          （`bernoulli_var_unbiased`/m，两侧相加）
        整体挪 μ²_Δ = d̄² − s²_d/n                                        （`squared_mean_unbiased`）
        逐题挪 σ²_Δ = s²_d − mean(n_u)                                   （`single_shot_item_var`，judge_noise = 0）
        净移动 μ²_Δ + σ²_Δ = mean(d²) − mean(n_u)                         （恒等；= 单元级 `invariance_violation` 的均值）

    与 judge 侧三层模型同构：μ_Δ 是改写让人群倾向整体往哪边挪，σ²_Δ 是各题挪的方向/幅度不同。
    两组人的二项噪声已扣掉；两组人之间的系统差别（批次松紧）不扣，会进 μ_Δ。可为负，不截断。
    返回 {"shift", "mu2", "s2", "net", "raw", "noise", "n"}；不足 2 个单元 → 除 n 外为 NaN。
    """
    kb, mb, kk, mk = (np.asarray(x, float) for x in (k_base, m_base, k_mut, m_mut))
    if not (kb.shape == mb.shape == kk.shape == mk.shape):
        raise ValueError("rewrite_vote_shift 需要等长输入")
    qb, qk = kb / mb, kk / mk
    d = qk - qb
    hn = bernoulli_var_unbiased(qb, mb) / mb + bernoulli_var_unbiased(qk, mk) / mk
    n = int(d.size)
    if n < 2:
        nan = float("nan")
        return {"shift": nan, "mu2": nan, "s2": nan, "net": nan, "raw": nan, "noise": nan, "n": n}
    mu2, s2 = squared_mean_unbiased(d), single_shot_item_var(d, 0.0, hn)
    return {"shift": float(d.mean()), "mu2": mu2, "s2": s2, "net": mu2 + s2, "raw": float(np.mean(d * d)),
            "noise": float(np.mean(hn)), "n": n}


# ============== M0 的人类对照（F2.3，G9/G10 交叉平衡设计；2026-10-14） ==============
def crossover_pool_effect(d, sign) -> dict:
    """交叉平衡（AB/BA）设计下的**池效应**与平衡后的平均移动（**标准**：2×2 交叉设计的时期效应 / 处理效应，
    Grizzle 1965, Biometrics 21:467；Jones & Kenward 2014《Design and Analysis of Cross-Over Trials》§2.3。
    本项目把"时期"换成"标注池"）。撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:20

        d_u = q̂_Mk(u) − q̂_gold(u)，两侧由两个互斥的池标注
        s_u = +1：Mk 由池 A 标、gold 由池 B 标；s_u = −1：反过来
        模型 d_u = δ_u + s_u·c + e_u，c = a_A − a_B 为两池"判满足"倾向之差（池效应，均匀平移）
        ĉ  = (d̄₊ − d̄₋)/2          池效应
        δ̄  = (d̄₊ + d̄₋)/2          平衡后的平均移动（两半等权，与 c 无关）
        d̃_u = d_u − s_u·ĉ          扣掉池效应后的单元移动

    不扣时 c 会以 ±c 进入每个单元：均值在两半等大时抵消，但方差多出约 c²（σ²_Δ 与 Var(δ̂_H) 被抬高，
    β 的分母因此虚增）。d̃ 是在数据上估出 ĉ 后再扣，方差偏小 O(1/n)，忽略。只能扣**均匀**平移；两池若在
    不同题上松紧不同（非均匀），残差仍在 d̃ 里。`d`、`sign`：等长，sign ∈ {+1, −1}，两侧各至少 1 个单元，
    否则 `ValueError`。返回 `{"pool", "shift", "adjusted", "mean_pos", "mean_neg", "n_pos", "n_neg"}`。
    """
    d, s = np.asarray(d, float), np.asarray(sign, float)
    if d.shape != s.shape or not np.isin(s, (-1.0, 1.0)).all():
        raise ValueError("crossover_pool_effect 需要等长的 d 与 sign（sign ∈ {+1, −1}）")
    pos, neg = s > 0, s < 0
    if not pos.any() or not neg.any():
        raise ValueError("crossover_pool_effect 需要两种 sign 各至少 1 个单元")
    a, b = float(d[pos].mean()), float(d[neg].mean())
    c = (a - b) / 2
    return {"pool": c, "shift": (a + b) / 2, "adjusted": d - s * c, "mean_pos": a, "mean_neg": b,
            "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}


def pool_adjusted_vote_shift(k_base, m_base, k_mut, m_mut, sign) -> dict:
    """`rewrite_vote_shift` 的交叉平衡版：先用 `crossover_pool_effect` 扣掉两池的均匀松紧差，再拆整体挪 / 逐题挪
    （**本文**）。撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:20

        d̃_u = (q̂_k − q̂_g)(u) − s_u·ĉ                              （`crossover_pool_effect`）
        整体挪 μ²_Δ = mean(d̃)² − s²_d̃/n                            （`squared_mean_unbiased`）
        逐题挪 σ²_Δ = s²_d̃ − mean(n_u)，n_u 同 `rewrite_vote_shift`（两侧二项噪声）
        净移动 = μ²_Δ + σ²_Δ

    两半单元数相等时 mean(d̃) = δ̄（平衡后的平均移动）。返回 `rewrite_vote_shift` 的全部键（基于 d̃）+ `"pool"`（ĉ）
    + `"raw_shift"`（未扣池效应的 mean d）。不足 2 个单元 → 除 n 外为 NaN。
    """
    kb, mb, kk, mk = (np.asarray(x, float) for x in (k_base, m_base, k_mut, m_mut))
    if not (kb.shape == mb.shape == kk.shape == mk.shape == np.shape(sign)):
        raise ValueError("pool_adjusted_vote_shift 需要等长输入")
    n = int(kb.size)
    nan = float("nan")
    if n < 2:
        return {"shift": nan, "mu2": nan, "s2": nan, "net": nan, "raw": nan, "noise": nan, "n": n, "pool": nan, "raw_shift": nan}
    d = kk / mk - kb / mb
    cp = crossover_pool_effect(d, sign)
    da = cp["adjusted"]
    hn = bernoulli_var_unbiased(kb / mb, mb) / mb + bernoulli_var_unbiased(kk / mk, mk) / mk
    mu2, s2 = squared_mean_unbiased(da), single_shot_item_var(da, 0.0, hn)
    return {"shift": float(da.mean()), "mu2": mu2, "s2": s2, "net": mu2 + s2, "raw": float(np.mean(da * da)),
            "noise": float(np.mean(hn)), "n": n, "pool": cp["pool"], "raw_shift": float(d.mean())}


def cross_group_flip_excess(k_base, m_base, k_mut, m_mut) -> dict:
    """人类侧的 Δflip：两组不同的人分别标 base 与改写时，"随机一人 vs 随机一人"的改判率减去
    "判据不变、换一个人"的不一致率（**本文**；与 judge 侧 `delta_flip` 同一泛函）。
    撰写者：develop agent（G9/G10 入库与 M0 分析）　时间：2026-10-14 17:20

        flip_u   = [k_b(m_k − k_k) + k_k(m_b − k_b)] / (m_b·m_k)     base 组随机一人与改写组随机一人不一致
        jitter_u = 2·k_b(m_b − k_b) / (m_b(m_b − 1))                 base 组内两个不同的人不一致（`bernoulli_var_unbiased` × 2）
        excess   = mean_u flip_u − mean_u jitter_u                    （`delta_flip`）

    两组人独立 ⇒ E[flip_u] = q_b(1−q_k) + q_k(1−q_b)；标注员从总体随机抽 ⇒ E[jitter_u] = 2q_b(1−q_b)。故
    E[excess] = E[(q_k − q_b)²] + E[q_k(1−q_k)] − E[q_b(1−q_b)]，与 judge 的 Δflip = E[flip] − E[同 judge 重跑抖动]
    （p 换成 q）同构：judge 的"不改判据的对照"是同一 judge 重跑，人的是换一个人——各自设计下判据一字不动时的不一致。
    两池的系统松紧差 c 会以约 c² 进入 excess（不扣）。`m_b` ≥ 2、`m_k` ≥ 1，否则 `ValueError`。
    返回 `{"flip", "jitter", "excess", "n"}`。
    """
    kb, mb, kk, mk = (np.asarray(x, float) for x in (k_base, m_base, k_mut, m_mut))
    if not (kb.shape == mb.shape == kk.shape == mk.shape) or kb.size == 0:
        raise ValueError("cross_group_flip_excess 需要等长、非空输入")
    if (mb < 2).any() or (mk < 1).any():
        raise ValueError("cross_group_flip_excess 要求 m_base ≥ 2、m_mut ≥ 1")
    flip = (kb * (mk - kk) + kk * (mb - kb)) / (mb * mk)
    jit = 2 * bernoulli_var_unbiased(kb / mb, mb)
    f, j = float(flip.mean()), float(np.mean(jit))
    return {"flip": f, "jitter": j, "excess": delta_flip(f, j), "n": int(kb.size)}


# =============================== 循环性上界（附录 A.4） ===============================
def circularity_excess(gaps: Mapping[str, float], suspect: str) -> float:
    """循环性的差中之差：涉事模型的层间一致率差减去其余模型同一差值的均值（**本文**，附录 A.4）。
    撰写者：develop agent（论文缺出处补报告）　时间：2026-10-16 18:20

        gap_j   = A_j(hi) − A_j(lo)                       judge j 在"涉事层 hi"与"对照层 lo"上的人机一致率之差
        excess  = gap_s − mean_{j ≠ s} gap_j               s = 涉事模型（既参与该层的数据生产、又当 judge）

    其余 judge 同样面对两层、但没参与任一层的生产，它们的 gap 均值是"两层本身难度不同"的基线；
    扣掉后剩下的超额部分才可能归给偏袒。**上界不是点估计**：超额里仍混着"涉事模型恰好在某层更强"。
    `gaps`：{judge: gap}，NaN（某层无样本）在基线均值里跳过；`suspect` 不在 `gaps` 或其余 judge 全为 NaN → `ValueError`。
    """
    if suspect not in gaps:
        raise ValueError(f"circularity_excess：{suspect} 不在 gaps 里")
    rest = np.array([v for k, v in gaps.items() if k != suspect], float)
    rest = rest[~np.isnan(rest)]
    if rest.size == 0:
        raise ValueError("circularity_excess：其余 judge 没有可用的层间差")
    return float(gaps[suspect] - rest.mean())


# ===== 评审复算 R5/R6（fork C）=====
# 撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 15:10
# 工单 openspec/changes/paper-rewrite/review-r1-recompute.md R5（红队数学 RM-01）、R6（RM-06）。
def flip_increment_vs_m0(draws_gold: Sequence[Any], draws_mut: Sequence[Any],
                         draws_m0: Sequence[Any]) -> Optional[dict]:
    """同一 judge、同一单元上，改写 Mk 相对同义改写 M0 的改判增量，两种扣抖动口径（**本文**，RM-01）。

        单侧口径（论文 v0.4 §3.5 的写法：两项都只扣金标准侧抖动 θ̂_g）
            one_sided = [Δ̂_k − θ̂_g] − [Δ̂_0 − θ̂_g] = Δ̂_k − Δ̂_0
        双侧口径（改写侧抖动也扣：每项扣 (θ̂_g + θ̂_改写)/2，= `net_sensitivity`，与 V̂_k 恒等）
            two_sided = [Δ̂_k − (θ̂_g + θ̂_k)/2] − [Δ̂_0 − (θ̂_g + θ̂_0)/2]
        gap = two_sided − one_sided = −(θ̂_k − θ̂_0)/2

    Δ̂_v = `d_cross`(gold, v)（全配对不一致率，单次判定时即 1[y_g ≠ y_v]）；θ̂_v = `stats.discordance`(v)
    （同一 judge 重跑两两不一致率）。单侧口径里 θ̂_g 恒等相消，增量只是两个朴素改判率之差，
    其期望含两侧改写版本的抖动差 E[p_k(1−p_k)] − E[p_0(1−p_0)]（RM-01 的式）；双侧口径把它扣掉。
    任一侧为空 → None；某侧 R < 2 时 θ̂ 不可得，two_sided / gap 为 None（one_sided 仍可算）。
    返回 {"one_sided", "two_sided", "gap", "dflip_k", "dflip_0"}，dflip_* = Δ̂ − θ̂_g（R_g < 2 时为 None）。
    """
    from .stats import discordance
    dk, d0 = d_cross(draws_gold, draws_mut), d_cross(draws_gold, draws_m0)
    if dk is None or d0 is None:
        return None
    tg, tk, t0 = discordance(draws_gold), discordance(draws_mut), discordance(draws_m0)
    two = None if None in (tg, tk, t0) else (dk - (tg + tk) / 2) - (d0 - (tg + t0) / 2)
    return {"one_sided": dk - d0, "two_sided": two, "gap": None if two is None else two - (dk - d0),
            "dflip_k": None if tg is None else dk - tg, "dflip_0": None if tg is None else d0 - tg}


def matched_instability_ratio(rate_a, rate_b, w_a=None, w_b=None) -> dict:
    """同一项集上两种不稳定率的倍数 ratio = mean_w(rate_a) / mean_w(rate_b)（**本文**，RM-06）。

    用于"同人重测翻转率 / judge 重跑两两不一致率"：两者必须在**同一批项**上取均值（项集不同则倍数随口径而变）。
    rate_a、rate_b 为逐项率（等长，NaN 项两侧一起剔除）；w_a / w_b 为逐项权重（如该项上的重测对数），缺省等权。
    返回 {"a", "b", "ratio", "n"}；b 的均值为 0 或无可用项 → ratio 为 NaN。
    """
    a, b = np.asarray(rate_a, float), np.asarray(rate_b, float)
    if a.shape != b.shape:
        raise ValueError("matched_instability_ratio 需要等长的逐项率")
    wa = np.ones_like(a) if w_a is None else np.asarray(w_a, float)
    wb = np.ones_like(b) if w_b is None else np.asarray(w_b, float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(wa) & np.isfinite(wb)
    if not ok.any() or wa[ok].sum() <= 0 or wb[ok].sum() <= 0:
        return {"a": float("nan"), "b": float("nan"), "ratio": float("nan"), "n": int(ok.sum())}
    ma = float(np.sum(wa[ok] * a[ok]) / wa[ok].sum())
    mb = float(np.sum(wb[ok] * b[ok]) / wb[ok].sum())
    return {"a": ma, "b": mb, "ratio": ma / mb if mb > 0 else float("nan"), "n": int(ok.sum())}


# ===== 评审复算 R2（fork A）=====
# 撰写者：develop agent（评审复算 R1–R7）　时间：2026-10-19 13:35
# 价目表的族内配对口径（白队 M1、红队数学 RM-17）与剔除率（白队 M10）。
def family_paired_diff(a_mut, unit_mut, a_ref, unit_ref, cluster_mut=None) -> dict:
    """族内配对差：改写项相对**自己的母判据**金标准项的平均差（**本文**，评审 R2(b)）。

        Δ_pair = mean_{r ∈ 改写行, unit(r) 有参照} [ a_r − ā_ref(unit(r)) ]
        ā_ref(u) = 单元 u 内全部参照行的均值

    单元 u 由调用方定义，通常为 (判据族, 回答, judge)：M1–M4 的母判据是同一判据族的金标准项（每单元 1 行参照），
    M5 在任务层合并，母判据取同一 (任务, 回答, judge) 的全部金标准项（每单元多行参照，取均值）。
    a 可以是一致指示 1{y = 人类多数票}，也可以是任何逐行量。没有参照的改写行剔除（`n_unmatched`）。
    与"改写全体 − 金标准全体"的差 Δ_all 相比，Δ_pair 去掉了"算子只作用于判据子集"带来的构成差：
        Δ_all = Δ_pair + [ā_ref(母判据子集) − ā_ref(全体)]  （改写行与参照行一一配齐时逐例恒等）。
    返回 {"diff", "mut_mean", "ref_mean", "n", "n_units", "n_unmatched"}；
    ref_mean = 按改写行加权的母判据均值（Δ_pair = mut_mean − ref_mean）。无可配对行 → 数值为 NaN。
    """
    a_m, a_r = np.asarray(a_mut, float), np.asarray(a_ref, float)
    u_m, u_r = np.asarray(unit_mut, dtype=object), np.asarray(unit_ref, dtype=object)
    if a_m.shape != u_m.shape or a_r.shape != u_r.shape:
        raise ValueError("family_paired_diff 需要 a 与 unit 等长")
    ref = pd_free_group_mean(u_r, a_r)
    rm = np.array([ref.get(u, np.nan) for u in u_m], float)
    ok = np.isfinite(rm) & np.isfinite(a_m)
    out = {"n": int(ok.sum()), "n_units": int(len(set(u_m[ok]))), "n_unmatched": int((~ok).sum())}
    if not ok.any():
        return out | {"diff": float("nan"), "mut_mean": float("nan"), "ref_mean": float("nan")}
    mm, rr = float(a_m[ok].mean()), float(rm[ok].mean())
    return out | {"diff": mm - rr, "mut_mean": mm, "ref_mean": rr}


def pd_free_group_mean(keys, vals) -> dict:
    """分组均值 {key: mean(vals[key])}（不依赖 pandas 的小工具；NaN 值不计入）。"""
    keys, vals = np.asarray(keys, dtype=object), np.asarray(vals, float)
    s, c = {}, {}
    for k, v in zip(keys, vals):
        if np.isfinite(v):
            s[k] = s.get(k, 0.0) + v
            c[k] = c.get(k, 0) + 1
    return {k: s[k] / c[k] for k in s}


def exclusion_rates(status, verdict) -> dict:
    """judge 判定的剔除率（**本文**，评审 R7 / 白队 M10）：分母 = 发出的全部判定请求（含失败）。

        error   = #{status ≠ "ok"} / n                    （解析失败、拒答、超时等非 ok 记录）
        ca      = #{status = "ok" 且 verdict = CANNOT_ASSESS} / n
        kept    = #{status = "ok" 且 verdict ∈ {MET, UNMET}} / n = 1 − error − ca
    status 中 "parse_failed" / "refused" 另行计数（键 `by_status`）。空输入 → 比例为 NaN。
    """
    st = np.asarray(status, dtype=object)
    vd = np.asarray(verdict, dtype=object)
    if st.shape != vd.shape:
        raise ValueError("exclusion_rates 需要等长的 status 与 verdict")
    n = int(st.size)
    ok = st == "ok"
    ca = ok & (vd == "CANNOT_ASSESS")
    kept = ok & np.isin(vd, ["MET", "UNMET"])
    by = {}
    for s in st[~ok]:
        by[str(s)] = by.get(str(s), 0) + 1
    f = (lambda x: x / n) if n else (lambda x: float("nan"))
    return {"n": n, "error": f(int((~ok).sum())), "ca": f(int(ca.sum())), "kept": f(int(kept.sum())),
            "other_ok": f(int((ok & ~ca & ~kept).sum())), "by_status": by}
