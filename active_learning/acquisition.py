"""
Cost-Aware Multi-Granularity Acquisition Functions.

Core Proposed Acquisition:
  - Epistemic uncertainty U_global via MC-Dropout mutual information (BALD):
      U_global(x) = H[E_t[p_t(y|x)]] - E_t[H[p_t(y|x)]]
  - Cross-modal disagreement D_modal via Jensen-Shannon Divergence:
      D_modal(x) = JSD(p(y|z_F) || p(y|z_O))
  - Cost-adjusted utility scores:
      Score_exp(x)   = (U_global(x) + alpha * D_modal(x)) / C_exp
      Score_cheap(x) = U_global(x) / C_cheap

Baselines:
  - random_cheap:             random unlabeled samples, always cheap tier
  - random_exp:               random unlabeled samples, always expensive tier
  - single_tier_uncertainty:  highest U_global, always single tier (default: cheap or exp)
  - cost_aware_jsd:           proposed dynamic selection of (sample, granularity)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


@dataclass
class QueryDecision:
    sample_idx: int
    tier: str  # "cheap" or "expensive"
    cost: float
    score: float
    u_global: float
    d_modal: float


def _entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = probs.clamp(min=eps, max=1.0)
    return -(p * torch.log(p)).sum(dim=-1)


def compute_epistemic_uncertainty(
    global_probs_mc: torch.Tensor,
    mode: str = "bald",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Args:
        global_probs_mc: Tensor of shape [T, B, C] from T MC-Dropout passes.
        mode: 'bald' (mutual information) or 'entropy' (total predictive entropy).
    Returns:
        Tensor of shape [B] containing U_global.
    """
    mean_probs = global_probs_mc.mean(dim=0)  # [B, C]
    predictive_ent = _entropy(mean_probs, eps=eps)
    if mode == "entropy":
        return predictive_ent
    expected_ent = _entropy(global_probs_mc, eps=eps).mean(dim=0)
    return (predictive_ent - expected_ent).clamp(min=0.0)


def compute_modal_jsd(
    p_fundus: torch.Tensor,
    p_oct: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Symmetric Jensen-Shannon Divergence between unimodal predictions:
      JSD(p_F || p_O) = 0.5 * KL(p_F || M) + 0.5 * KL(p_O || M),  M = 0.5 * (p_F + p_O)
    Bounded in [0, ln(2)] when using natural log.
    """
    pf = p_fundus.clamp(min=eps, max=1.0)
    po = p_oct.clamp(min=eps, max=1.0)
    m = 0.5 * (pf + po)
    kl_f = (pf * (torch.log(pf) - torch.log(m))).sum(dim=-1)
    kl_o = (po * (torch.log(po) - torch.log(m))).sum(dim=-1)
    return (0.5 * (kl_f + kl_o)).clamp(min=0.0)


def minmax_normalize(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize an array across the current unlabeled pool into [0, 1]."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def select_batch(
    pool_indices: Sequence[int],
    u_global: np.ndarray,
    d_modal: np.ndarray,
    strategy: str,
    round_budget: float,
    c_cheap: float = 1.0,
    c_exp: float = 5.0,
    alpha: float = 5.0,
    single_tier_kind: str = "expensive",
    rng: np.random.RandomState | None = None,
) -> List[QueryDecision]:
    """
    Select a set of (sample_idx, tier) queries without exceeding `round_budget`.
    Each unlabeled sample can be selected at most once per round.
    Both U_global and D_modal are min-max normalized to [0, 1] across the current pool.
    """
    rng = rng or np.random.RandomState(42)
    n = len(pool_indices)
    if n == 0 or round_budget <= 0:
        return []

    u_norm = minmax_normalize(u_global)
    d_norm = minmax_normalize(d_modal)

    decisions: List[QueryDecision] = []
    spent = 0.0

    if strategy == "random_cheap":
        order = rng.permutation(n)
        for i in order:
            if spent + c_cheap > round_budget + 1e-9:
                break
            decisions.append(
                QueryDecision(
                    sample_idx=int(pool_indices[i]),
                    tier="cheap",
                    cost=c_cheap,
                    score=0.0,
                    u_global=float(u_norm[i]),
                    d_modal=float(d_norm[i]),
                )
            )
            spent += c_cheap
        return decisions

    if strategy == "random_exp":
        order = rng.permutation(n)
        for i in order:
            if spent + c_exp > round_budget + 1e-9:
                break
            decisions.append(
                QueryDecision(
                    sample_idx=int(pool_indices[i]),
                    tier="expensive",
                    cost=c_exp,
                    score=0.0,
                    u_global=float(u_norm[i]),
                    d_modal=float(d_norm[i]),
                )
            )
            spent += c_exp
        return decisions

    if strategy == "single_tier_uncertainty":
        tier_cost = c_exp if single_tier_kind == "expensive" else c_cheap
        order = np.argsort(-u_norm)
        for i in order:
            if spent + tier_cost > round_budget + 1e-9:
                break
            decisions.append(
                QueryDecision(
                    sample_idx=int(pool_indices[i]),
                    tier=single_tier_kind,
                    cost=tier_cost,
                    score=float(u_norm[i] / tier_cost),
                    u_global=float(u_norm[i]),
                    d_modal=float(d_norm[i]),
                )
            )
            spent += tier_cost
        return decisions

    if strategy == "cost_aware_jsd":
        score_cheap = u_norm / c_cheap
        score_exp = (u_norm + alpha * d_norm) / c_exp

        # Best available tier per candidate sample: maximize utility-per-cost
        candidates: List[Tuple[float, int, str, float]] = []
        for i in range(n):
            if score_exp[i] >= score_cheap[i]:
                candidates.append((float(score_exp[i]), i, "expensive", c_exp))
            else:
                candidates.append((float(score_cheap[i]), i, "cheap", c_cheap))
        candidates.sort(key=lambda x: x[0], reverse=True)

        chosen_positions = set()
        for sc, i, tier, cost in candidates:
            if i in chosen_positions:
                continue
            if spent + cost <= round_budget + 1e-9:
                decisions.append(
                    QueryDecision(
                        sample_idx=int(pool_indices[i]),
                        tier=tier,
                        cost=cost,
                        score=sc,
                        u_global=float(u_norm[i]),
                        d_modal=float(d_norm[i]),
                    )
                )
                chosen_positions.add(i)
                spent += cost

        # Backfill leftover budget < c_exp with highest-ranked unchosen cheap samples
        if round_budget - spent >= c_cheap - 1e-9:
            cheap_order = np.argsort(-score_cheap)
            for i in cheap_order:
                if i in chosen_positions:
                    continue
                if spent + c_cheap > round_budget + 1e-9:
                    break
                decisions.append(
                    QueryDecision(
                        sample_idx=int(pool_indices[i]),
                        tier="cheap",
                        cost=c_cheap,
                        score=float(score_cheap[i]),
                        u_global=float(u_norm[i]),
                        d_modal=float(d_norm[i]),
                    )
                )
                chosen_positions.add(i)
                spent += c_cheap
        return decisions

    raise ValueError(
        f"Unknown strategy '{strategy}'. Expected one of "
        "{'random_cheap', 'random_exp', 'single_tier_uncertainty', 'cost_aware_jsd'}."
    )
