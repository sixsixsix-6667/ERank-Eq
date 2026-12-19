"""Layer-wise GPTQ backend with scale-consistent trace-scaled relative damping (Eq. 29)."""

from typing import List, Tuple
import torch
import torch.nn as nn

from ..config import QuantConfig
from ..spectral_metrics import compute_weighted_hessian
from .quantizer import QuantLinearWrapper


@torch.no_grad()
def quantize_linear_gptq(
    linear: nn.Linear,
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    qcfg: QuantConfig,
    blocksize: int = 128,
) -> Tuple[QuantLinearWrapper, float]:
    """Quantize a linear layer using GPTQ with trace-scaled relative damping (Eq. 29).

    H_tilde = H_X(w) + lambda_0 * (tr(H_X(w)) / d_in) * I
    """
    # Audit global weight normalization (no per-sample re-normalization)
    w_sum = sum(float(w.sum().item()) for w in weights)
    if abs(w_sum - 1.0) > 1e-3:
        weights = [w / w_sum for w in weights]

    device = (
        linear.weight.device
        if linear.weight.is_cuda
        else (torch.device("cuda") if torch.cuda.is_available() else activations[0].device)
    )
    W = linear.weight.detach().float().to(device).clone()
    out_f, in_f = W.shape

    H = torch.zeros((in_f, in_f), dtype=torch.float32, device=device)
    for x_b, w_b in zip(activations, weights):
        xc = x_b.to(device=device, dtype=torch.float32)
        wc = w_b.to(device=device, dtype=torch.float32)
        H.addmm_(xc.t() * wc.unsqueeze(0), xc)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    # Trace-scaled relative damping (Eq. 29)
    tr_h = float(torch.trace(H).item())
    lam_damp = qcfg.gptq_lambda_0 * (tr_h / max(in_f, 1))
    diag_idx = torch.arange(in_f, device=device)
    H[diag_idx, diag_idx] += max(lam_damp, 1e-8)

    # Cholesky inverse with progressive damping fallback if nearly singular
    H_inv = None
    for mult in (1.0, 10.0, 100.0):
        try:
            if mult > 1.0:
                H[diag_idx, diag_idx] += max(lam_damp * mult, 1e-6)
            L = torch.linalg.cholesky(H)
            H_inv = torch.cholesky_inverse(L)
            del L
            H_inv = torch.linalg.cholesky(H_inv, upper=True)
            break
        except RuntimeError:
            continue
    del H
    if H_inv is None:
        H_inv = torch.eye(in_f, dtype=torch.float32, device=device)

    Q = torch.zeros_like(W)
    losses = torch.zeros(out_f, dtype=torch.float32, device=device)

    # Precompute per-channel scales if group_size <= 0
    def _get_scale_zp(w_slice: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        if qcfg.sym:
            qmax = float((1 << (qcfg.w_bits - 1)) - 1)
            qmin = float(-(1 << (qcfg.w_bits - 1)))
            max_abs = torch.amax(torch.abs(w_slice), dim=1, keepdim=True)
            scale = torch.clamp(max_abs / max(qmax, 1.0), min=1e-8)
            zp = torch.zeros_like(scale)
        else:
            qmax = float((1 << qcfg.w_bits) - 1)
            qmin = 0.0
            w_min = torch.amin(w_slice, dim=1, keepdim=True)
            w_max = torch.amax(w_slice, dim=1, keepdim=True)
            scale = torch.clamp((w_max - w_min) / max(qmax, 1.0), min=1e-8)
            zp = torch.clamp(torch.round(-w_min / scale), 0.0, qmax)
        return scale, zp, qmin, qmax

    if qcfg.group_size <= 0:
        g_scale, g_zp, qmin, qmax = _get_scale_zp(W)

    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        count = i2 - i1

        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = H_inv[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            w_col = W1[:, i : i + 1]
            d = Hinv1[i, i]

            if qcfg.group_size > 0 and (col % qcfg.group_size == 0):
                g_end = min(col + qcfg.group_size, in_f)
                g_scale, g_zp, qmin, qmax = _get_scale_zp(W[:, col:g_end])

            if qcfg.sym:
                q_int = torch.clamp(torch.round(w_col / g_scale), qmin, qmax)
                q_val = q_int * g_scale
            else:
                q_int = torch.clamp(torch.round(w_col / g_scale) + g_zp, qmin, qmax)
                q_val = (q_int - g_zp) * g_scale

            Q1[:, i : i + 1] = q_val
            err = (w_col - q_val) / torch.clamp(d, min=1e-8)
            losses += (err.squeeze(1) ** 2) * 0.5
            W1[:, i:] -= err @ Hinv1[i : i + 1, i:]
            Err1[:, i : i + 1] = err

        Q[:, i1:i2] = Q1
        if i2 < in_f:
            W[:, i2:] -= Err1 @ H_inv[i1:i2, i2:]

    wrapper = QuantLinearWrapper(linear, Q, a_bits=qcfg.a_bits, inv_input_scale=None)
    return wrapper, float(losses.sum().item())
