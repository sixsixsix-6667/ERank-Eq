"""QIG: Quantization-Aware Integrated Gradients (Xiang et al., CVPR 2026) token attribution."""

from typing import List, Optional
import torch


def compute_qig_scores(
    activations: List[torch.Tensor],
    gradients: Optional[List[torch.Tensor]] = None,
    iqr_k: float = 1.5,
    eps_p: float = 1e-8,
) -> List[torch.Tensor]:
    """Compute QIG token-level sensitivity scores with IQR clipping.

    Given token activations x_{b,t} and output/loss gradients g_{b,t} (or
    perturbation-integrated gradients along quantization path), computes
    s_{b,t} = sum_j |g_{b,t,j} * x_{b,t,j}|, applies IQR outlier clipping,
    and floors at eps_p.
    """
    raw_scores: List[torch.Tensor] = []
    for idx, x_b in enumerate(activations):
        xf = x_b.float()
        if gradients is not None and gradients[idx] is not None:
            gf = gradients[idx].float().to(xf.device)
            s_b = torch.sum(torch.abs(gf * xf), dim=-1)
        else:
            # Gradient-free fallback: token L2 norm
            s_b = torch.linalg.norm(xf, dim=-1)
        raw_scores.append(torch.clamp(s_b, min=eps_p))

    # Global IQR clipping (Sec. 2.2)
    all_s = torch.cat(raw_scores, dim=0)
    q1 = float(torch.quantile(all_s, 0.25).item())
    q3 = float(torch.quantile(all_s, 0.75).item())
    iqr = max(q3 - q1, 1e-8)
    upper = q3 + iqr_k * iqr

    clipped: List[torch.Tensor] = [torch.clamp(s, min=eps_p, max=upper) for s in raw_scores]
    return clipped


def normalize_qig_weights(qig_scores: List[torch.Tensor]) -> List[torch.Tensor]:
    """Globally normalize QIG scores to sum to 1 across all calibration tokens."""
    total = sum(float(s.float().sum().item()) for s in qig_scores)
    return [s.float() / max(total, 1e-12) for s in qig_scores]
