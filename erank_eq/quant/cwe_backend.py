"""CWE / AWQ / SmoothQuant backend with global weighted channel-scaling search (Eq. 5)."""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn

from ..config import QuantConfig
from ..spectral_metrics import compute_weighted_hessian
from .quantizer import QuantLinearWrapper, quantize_activation_per_token, quantize_weight_tensor


def _compute_weighted_channel_stats(
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute globally weighted per-channel activation mean-abs and max-abs.

    Strictly preserves global weight scale (sum_{b,t} w_{b,t} = 1) with no per-sample renorm.
    """
    d_in = activations[0].shape[-1]
    device = activations[0].device
    s_mean = torch.zeros(d_in, dtype=torch.float32, device=device)
    s_max = torch.zeros(d_in, dtype=torch.float32, device=device)

    for x_b, w_b in zip(activations, weights):
        xf = x_b.float()
        wf = w_b.float().to(device=device)
        abs_x = torch.abs(xf)
        s_mean = s_mean + torch.sum(abs_x * wf.unsqueeze(-1), dim=0)
        # Weight-aware channel peak (only over tokens with positive weight)
        pos = wf > 0
        if pos.any():
            s_max = torch.maximum(s_max, torch.amax(abs_x[pos], dim=0))

    s_mean = torch.clamp(s_mean, min=1e-6)
    s_max = torch.clamp(s_max, min=1e-6)
    return s_mean, s_max


@torch.no_grad()
def search_cwe_scales(
    linears: List[nn.Linear],
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    qcfg: QuantConfig,
) -> Tuple[torch.Tensor, float]:
    """Search optimal per-channel equalization scale E* minimizing Eq. (5).

    For W3A16 (a_bits >= 16): uses exact trace form tr(DeltaW(E) H_X(w) DeltaW(E)^T),
      which is algebraically identical to Eq. (5) and O(G * d_out * d_in^2).
    For W4A8 (a_bits < 16): evaluates Eq. (5) directly over globally weighted tokens
      with per-token symmetric activation quantization Q_X(diag(E)^{-1} x_{b,t}).
    """
    # Audit global weight normalization
    w_sum = sum(float(w.sum().item()) for w in weights)
    if abs(w_sum - 1.0) > 1e-3:
        weights = [w / w_sum for w in weights]

    device = activations[0].device
    d_in = linears[0].in_features
    s_mean, s_max = _compute_weighted_channel_stats(activations, weights)

    # Concatenate weight matrices in the shared-scale linear group
    W_cat = torch.cat([lin.weight.detach().float() for lin in linears], dim=0).to(device)
    w_max = torch.clamp(torch.amax(torch.abs(W_cat), dim=0), min=1e-6)

    grid = torch.linspace(0.0, 1.0, steps=qcfg.cwe_grid_size + 1, device=device)
    best_loss = float("inf")
    best_scale = torch.ones(d_in, dtype=torch.float32, device=device)

    if qcfg.a_bits >= 16:
        # Exact quadratic loss: use X_sqrt_w when M < d_in (e.g. wide mlp_down), else H_X(w)
        total_m = sum(int(x.shape[0]) for x in activations)
        use_dual = total_m < d_in
        if use_dual:
            X_sw = torch.cat(
                [x.float().to(device) * torch.sqrt(torch.clamp(w.float().to(device), min=0.0)).unsqueeze(-1)
                 for x, w in zip(activations, weights)],
                dim=0,
            )  # (M, d_in)
            H = None
        else:
            X_sw = None
            H = compute_weighted_hessian(activations, weights, dtype=torch.float32).to(device)

        for ratio in grid:
            r = float(ratio.item())
            scale = torch.pow(s_mean, r)
            # Normalize scale geometrically to preserve dynamic range
            scale = scale / torch.sqrt(torch.clamp(scale.max() * scale.min(), min=1e-12))
            scale = torch.clamp(scale, min=1e-4, max=1e4)
            inv_s = 1.0 / scale

            W_scaled = W_cat * scale.unsqueeze(0)
            W_q = quantize_weight_tensor(
                W_scaled, w_bits=qcfg.w_bits, group_size=qcfg.group_size, sym=qcfg.sym
            )
            delta_W = W_q * inv_s.unsqueeze(0) - W_cat
            if use_dual and X_sw is not None:
                diff = X_sw @ delta_W.t()
                loss = float(torch.sum(diff * diff).item())
            else:
                loss = float(torch.sum((delta_W @ H) * delta_W).item())
            if loss < best_loss:
                best_loss = loss
                best_scale = scale.clone()
    else:
        # W4A8: SmoothQuant-style candidate E = s_max^r / w_max^(1-r)
        # Concatenate positive-weight tokens into GPU chunks and precompute FP targets ONCE
        pos_xs, pos_ws = [], []
        for x_b, w_b in zip(activations, weights):
            wf = w_b.float().to(device)
            pos = wf > 0
            if pos.any():
                pos_xs.append(x_b.float().to(device)[pos])
                pos_ws.append(wf[pos])

        if not pos_xs:
            return best_scale, 0.0

        X_all = torch.cat(pos_xs, dim=0)
        W_tok_all = torch.cat(pos_ws, dim=0)
        del pos_xs, pos_ws

        chunk_size = 2048
        n_tok = X_all.shape[0]
        # Precompute y_fp once (stored in fp16 to bound VRAM at <= 0.6 GB even for 37888-wide gate_up)
        y_fp_chunks = []
        W_cat_t = W_cat.t()
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            y_fp_chunks.append((X_all[start:end] @ W_cat_t).half())

        for ratio in grid:
            r = float(ratio.item())
            scale = torch.pow(s_max, r) / torch.pow(w_max, 1.0 - r)
            scale = torch.clamp(scale, min=1e-4, max=1e4)
            inv_s = 1.0 / scale

            W_scaled = W_cat * scale.unsqueeze(0)
            W_q = quantize_weight_tensor(
                W_scaled, w_bits=qcfg.w_bits, group_size=qcfg.group_size, sym=qcfg.sym
            )
            W_q_t = W_q.t()

            loss_t = torch.zeros((), dtype=torch.float32, device=device)
            for idx, start in enumerate(range(0, n_tok, chunk_size)):
                end = min(start + chunk_size, n_tok)
                xp = X_all[start:end]
                wp = W_tok_all[start:end]
                x_q = quantize_activation_per_token(xp * inv_s.unsqueeze(0), a_bits=qcfg.a_bits, sym=True)
                y_q = x_q @ W_q_t
                diff = y_q - y_fp_chunks[idx].float()
                loss_t = loss_t + torch.sum(wp * torch.sum(diff * diff, dim=-1))

            loss = float(loss_t.item())
            if loss < best_loss:
                best_loss = loss
                best_scale = scale.clone()

        del X_all, W_tok_all, y_fp_chunks

    return best_scale, best_loss


@torch.no_grad()
def apply_cwe_group(
    linears: Dict[str, nn.Linear],
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    qcfg: QuantConfig,
) -> Tuple[Dict[str, QuantLinearWrapper], torch.Tensor, float]:
    """Apply CWE/AWQ/SmoothQuant to a shared-scale linear group and return QuantLinearWrappers."""
    lin_list = list(linears.values())
    scale, best_loss = search_cwe_scales(lin_list, activations, weights, qcfg)
    inv_s = 1.0 / scale

    wrapped: Dict[str, QuantLinearWrapper] = {}
    for name, lin in linears.items():
        W_scaled = lin.weight.detach().float().to(scale.device) * scale.unsqueeze(0)
        W_q = quantize_weight_tensor(
            W_scaled, w_bits=qcfg.w_bits, group_size=qcfg.group_size, sym=qcfg.sym
        )
        if qcfg.a_bits >= 16:
            # For W3A16, fold inv_s back into dequantized FP16 weights for zero inference overhead
            W_eff = (W_q * inv_s.unsqueeze(0)).to(lin.weight.device)
            wrapped[name] = QuantLinearWrapper(lin, W_eff, a_bits=16, inv_input_scale=None)
        else:
            wrapped[name] = QuantLinearWrapper(
                lin, W_q.to(lin.weight.device), a_bits=qcfg.a_bits, inv_input_scale=inv_s.to(lin.weight.device)
            )

    return wrapped, scale, best_loss
