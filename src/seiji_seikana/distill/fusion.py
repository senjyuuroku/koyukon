"""ANOVA main-effects debiasing and LBFGS-calibrated multi-teacher fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class FusionWeights:
    """Calibrated log-linear weights: log q_k ∝ a * u_4B + b * u_8B + lam * log_prior."""

    a_4b: float
    b_8b: float
    lam_prior: float


def main_effects(ll: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    """Extract orthogonal ANOVA main effects from full factorial path log-likelihoods.

    Removes output-side copying bias: in a full factorial table, each span's
    marginal mean across all combinations of the other spans is orthogonal to
    every pairwise/higher-order interaction (including span_j == span_i).
    """
    a = np.asarray(ll, dtype=np.float64).reshape(sizes)
    effects: list[np.ndarray] = []
    for i in range(a.ndim):
        axes = tuple(j for j in range(a.ndim) if j != i)
        u = a.mean(axis=axes) if axes else a.copy()
        u = u - u.mean()
        effects.append(u)
    return effects


def copy_index(ll: np.ndarray, sizes: list[int], i: int, j: int) -> float:
    """Diagnostic: >0 indicates the teacher copies span i's choice into span j."""
    a = np.asarray(ll, dtype=np.float64).reshape(sizes)
    other = tuple(k for k in range(len(sizes)) if k not in (i, j))
    m = a.mean(axis=other) if other else a
    if i > j:
        m = m.T
    k = min(m.shape)
    if k < 2:
        return 0.0
    sub = m[:k, :k]
    diag = np.trace(sub) / k
    off = (sub.sum() - np.trace(sub)) / (k * k - k)
    return float(diag - off)


def softmax_np(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.maximum(e.sum(), 1e-30)


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence normalized to [0, 1] (base-2 bits)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm) / math.log(2.0)))


def disagreement_weight(p_4b: np.ndarray, p_8b: np.ndarray) -> float:
    """Return KD weight (1 - JSD_bits)^2, or 0.0 if top-1 choices disagree."""
    if int(np.argmax(p_4b)) != int(np.argmax(p_8b)):
        return 0.0
    return float((1.0 - jsd_bits(p_4b, p_8b)) ** 2)


def fuse_logits(
    u_4b: np.ndarray | None,
    u_8b: np.ndarray | None,
    log_prior: np.ndarray,
    w: FusionWeights,
) -> np.ndarray:
    """Compute fused unnormalized logits a*u_4B + b*u_8B + lam*log_prior."""
    out = w.lam_prior * np.asarray(log_prior, dtype=np.float64)
    if u_4b is not None:
        out = out + w.a_4b * np.asarray(u_4b, dtype=np.float64)
    if u_8b is not None:
        out = out + w.b_8b * np.asarray(u_8b, dtype=np.float64)
    return out


def fit_fusion_weights(
    u4_list: list[np.ndarray],
    u8_list: list[np.ndarray],
    prior_list: list[np.ndarray],
    gold_indices: list[int],
    l2_reg: float = 1e-3,
) -> FusionWeights:
    """Fit non-negative fusion weights (a, b, lam) via L-BFGS-B minimizing held-out NLL."""
    if not gold_indices:
        return FusionWeights(a_4b=0.5, b_8b=0.5, lam_prior=1.0)

    def nll(theta: np.ndarray) -> float:
        a, b, lam = float(theta[0]), float(theta[1]), float(theta[2])
        loss = 0.0
        for u4, u8, pr, g in zip(u4_list, u8_list, prior_list, gold_indices, strict=True):
            z = a * u4 + b * u8 + lam * pr
            z = z - np.max(z)
            lse = float(np.log(np.sum(np.exp(z))))
            loss += -(float(z[g]) - lse)
        return loss / len(gold_indices) + l2_reg * float(np.sum((theta - np.array([0.5, 0.5, 1.0])) ** 2))

    res = minimize(
        nll,
        x0=np.array([0.5, 0.5, 1.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 10.0), (0.0, 10.0), (0.0, 10.0)],
    )
    a, b, lam = (float(v) for v in res.x)
    return FusionWeights(a_4b=a, b_8b=b, lam_prior=lam)
