"""Stage 2A: Task-anchored prior construction (Sec. 4.2, Eq. 17)."""

from typing import List, Optional, Tuple
import torch

from .active_partition import ActivePartitionResult
from .config import ERankEqConfig


def construct_task_prior(
    activations: List[torch.Tensor],
    part: ActivePartitionResult,
    qig_scores: Optional[List[torch.Tensor]] = None,
    cfg: Optional[ERankEqConfig] = None,
) -> Tuple[List[torch.Tensor], Tuple[float, float]]:
    """Construct strictly positive per-sequence priors tilde_p_b in ri(Delta(A_b)).

    Also returns calibrated modality target beta = (beta_V, beta_T) from aggregate
    QIG modality sensitivity (Eq. 19) if cfg.beta is None.
    """
    if cfg is None:
        cfg = ERankEqConfig()

    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    device = part.omega.device

    # Collect global active-token medians m_2 and m_inf
    act_e_list = []
    act_inf_sq_list = []
    for seq_idx, b in enumerate(part.active_seq_ids):
        idx = part.active_indices[b]
        e_b = part.energies[b][idx].to(dtype=dtype)
        x_b = activations[b][idx].to(dtype=dtype)
        inf_sq_b = torch.max(torch.abs(x_b), dim=-1).values ** 2
        act_e_list.append(e_b)
        act_inf_sq_list.append(inf_sq_b)

    all_e = torch.cat(act_e_list, dim=0)
    all_inf_sq = torch.cat(act_inf_sq_list, dim=0)
    m_2 = float(torch.median(all_e).item())
    m_inf = float(torch.median(all_inf_sq).item())
    m_2 = max(m_2, 1e-30)
    m_inf = max(m_inf, 1e-30)

    alpha = cfg.alpha
    priors: List[torch.Tensor] = []
    s_v_total = 0.0
    s_t_total = 0.0

    for seq_idx, b in enumerate(part.active_seq_ids):
        idx = part.active_indices[b]
        e_b = act_e_list[seq_idx]
        inf_sq_b = act_inf_sq_list[seq_idx]

        if qig_scores is None:
            w_qig = torch.ones_like(e_b)
        else:
            w_qig = qig_scores[b][idx].to(dtype=dtype, device=device)

        floored_qig = torch.clamp(w_qig, min=cfg.eps_p)

        # Accumulate modality sensitivity for beta calibration (Eq. 19)
        vm = part.v_mask_act[seq_idx]
        tm = part.t_mask_act[seq_idx]
        if vm.any():
            s_v_total += float(floored_qig[vm].sum().item())
        if tm.any():
            s_t_total += float(floored_qig[tm].sum().item())

        # Saturated energy gating sigma_gate(e_{b,t})
        e_ratio = e_b / m_2
        sigma_gate = e_ratio / (e_ratio + cfg.kappa)

        # Bit-width-calibrated heuristic crest-factor compensation chi_{b,t}(b_a)
        if alpha > 0.0:
            crest_proxy = torch.clamp((inf_sq_b / m_inf) / (e_ratio + cfg.delta), max=cfg.c_max)
            chi = 1.0 + alpha * crest_proxy
        else:
            chi = torch.ones_like(e_b)

        p_hat = floored_qig * sigma_gate * chi
        p_tilde = p_hat / p_hat.sum()
        # Ensure strict positivity in floating point
        p_tilde = torch.clamp(p_tilde, min=1e-30)
        p_tilde = p_tilde / p_tilde.sum()
        priors.append(p_tilde)

    if cfg.beta is not None:
        beta = (float(cfg.beta[0]), float(cfg.beta[1]))
    else:
        if s_v_total > 0.0 and s_t_total > 0.0:
            s_sum = s_v_total + s_t_total
            beta = (s_v_total / s_sum, s_t_total / s_sum)
        else:
            beta = (0.5, 0.5)

    return priors, beta
