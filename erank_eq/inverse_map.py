"""Stage 4: Global unified-scale exact inverse mapping (Sec. 4.5, Eq. 27) & per-sample baseline."""

from typing import List, Tuple
import torch

from .active_partition import ActivePartitionResult


def global_inverse_mapping(
    part: ActivePartitionResult,
    pi: List[torch.Tensor],
    energy_exponent: float = 1.0,
) -> Tuple[List[torch.Tensor], float]:
    """Compute global unified-scale exact inverse mapping tilde_w (Eq. 27).

    Guarantees (at energy_exponent == 1.0):
      sum_{b,t} tilde_w_{b,t} = 1
      H_X(tilde_w) / tr(H_X(tilde_w)) == bar_rho_omega(tilde_pi)   (Theorem 4)
    """
    dtype = part.omega.dtype
    device = part.omega.device
    N = len(part.energies)

    raw_weights: List[torch.Tensor] = [
        torch.zeros(e_b.shape[0], dtype=dtype, device=device) for e_b in part.energies
    ]
    denom = torch.zeros((), dtype=dtype, device=device)

    for seq_idx, b in enumerate(part.active_seq_ids):
        idx = part.active_indices[b]
        e_act = part.energies[b][idx].to(dtype=dtype)
        if energy_exponent == 1.0:
            w_act = part.omega[seq_idx] * (pi[seq_idx] / e_act)
        elif energy_exponent == 0.0:
            w_act = part.omega[seq_idx] * pi[seq_idx]
        else:
            w_act = part.omega[seq_idx] * (pi[seq_idx] / e_act.pow(energy_exponent))
        raw_weights[b][idx] = w_act
        denom = denom + w_act.sum()

    c = float((1.0 / denom).item())
    weights = [w_b * c for w_b in raw_weights]
    return weights, c


def per_sample_inverse_mapping(
    part: ActivePartitionResult,
    pi: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Naive per-sample inverse-energy normalization (D_b^{-1}) for ablation (Table 6)."""
    dtype = part.omega.dtype
    device = part.omega.device
    N = len(part.energies)

    weights: List[torch.Tensor] = [
        torch.zeros(e_b.shape[0], dtype=dtype, device=device) for e_b in part.energies
    ]
    for seq_idx, b in enumerate(part.active_seq_ids):
        idx = part.active_indices[b]
        e_act = part.energies[b][idx].to(dtype=dtype)
        w_raw = pi[seq_idx] / e_act
        d_b = w_raw.sum()
        # Normalize within sequence, then weight by omega_b so global sum = 1
        weights[b][idx] = part.omega[seq_idx] * (w_raw / d_b)

    total = sum(float(w.sum().item()) for w in weights)
    if total > 0.0:
        weights = [w / total for w in weights]
    return weights
