"""MBQ: Modality-Balanced Quantization (Li et al., CVPR 2025) static modality weighting."""

from typing import List, Optional, Tuple
import torch


def compute_mbq_weights(
    activations: List[torch.Tensor],
    v_masks: List[torch.Tensor],
    t_masks: List[torch.Tensor],
    grad_norms: Optional[List[torch.Tensor]] = None,
    visual_ratio_cap: Tuple[float, float] = (0.05, 0.95),
) -> Tuple[List[torch.Tensor], float]:
    """Compute MBQ static modality-level token weights globally normalized to sum to 1.

    If first-order Taylor gradient norms (|dL/dx * x|) are provided, estimates
    modality sensitivity ratio kappa_MBQ = mean_sens(V) / mean_sens(T).
    Otherwise uses a standard modality-rebalanced heuristic (0.1 visual multiplier).
    """
    device = activations[0].device
    if grad_norms is not None:
        v_sens, t_sens = [], []
        for g_b, vm, tm in zip(grad_norms, v_masks, t_masks):
            vm = vm.bool().to(g_b.device)
            tm = (tm.bool().to(g_b.device)) & (~vm)
            if vm.any():
                v_sens.append(g_b[vm].float())
            if tm.any():
                t_sens.append(g_b[tm].float())
        if v_sens and t_sens:
            sv = float(torch.cat(v_sens).mean().item())
            st = float(torch.cat(t_sens).mean().item())
            kappa_v = max(visual_ratio_cap[0], min(visual_ratio_cap[1], sv / max(st, 1e-8)))
        else:
            kappa_v = 0.25
    else:
        kappa_v = 0.25

    raw_weights: List[torch.Tensor] = []
    for x_b, vm, tm in zip(activations, v_masks, t_masks):
        vm = vm.bool().to(device)
        w_b = torch.ones(x_b.shape[0], dtype=torch.float32, device=device)
        w_b[vm] = kappa_v
        raw_weights.append(w_b)

    total = sum(float(w.sum().item()) for w in raw_weights)
    return [w / total for w in raw_weights], kappa_v
