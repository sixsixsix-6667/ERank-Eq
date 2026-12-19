"""Spectral density, Rényi-2 effective rank, 3-way decomposition, and consistency diagnostics."""

from typing import Dict, List, Tuple
import torch


def compute_global_spectral_density(
    x_hat: List[torch.Tensor],
    pi: List[torch.Tensor],
    omega: torch.Tensor,
) -> torch.Tensor:
    """Compute bar_rho_omega(pi) = sum_b omega_b * sum_t pi_{b,t} x_hat_{b,t} x_hat_{b,t}^T."""
    d_in = x_hat[0].shape[-1]
    dtype = x_hat[0].dtype
    device = x_hat[0].device
    rho = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    for b, (xh_b, pi_b) in enumerate(zip(x_hat, pi)):
        w_b = omega[b] * pi_b
        # (d_in, |A_b|) @ (|A_b|, d_in)
        rho.addmm_(xh_b.t() * w_b.unsqueeze(0), xh_b)
    return rho


def compute_modality_shares(
    pi: List[torch.Tensor],
    omega: torch.Tensor,
    v_mask_act: List[torch.Tensor],
    t_mask_act: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute global visual and textual spectral mass shares (Phi_V, Phi_T)."""
    dtype = omega.dtype
    device = omega.device
    phi_v = torch.zeros((), dtype=dtype, device=device)
    phi_t = torch.zeros((), dtype=dtype, device=device)
    for b, (pi_b, vm, tm) in enumerate(zip(pi, v_mask_act, t_mask_act)):
        if vm.any():
            phi_v = phi_v + omega[b] * pi_b[vm].sum()
        if tm.any():
            phi_t = phi_t + omega[b] * pi_b[tm].sum()
    return phi_v, phi_t


def compute_three_way_decomposition(
    x_hat: List[torch.Tensor],
    pi: List[torch.Tensor],
    omega: torch.Tensor,
    v_mask_act: List[torch.Tensor],
    t_mask_act: List[torch.Tensor],
) -> Dict[str, float]:
    """Compute exact 3-way decomposition tr(bar_rho^2) = C_VV + C_TT + 2 C_VT (Theorem 1).

    Uses O(N T d_in^2) matrix formulation:
      bar_rho = bar_rho_V + bar_rho_T
      C_VV = ||bar_rho_V||_F^2, C_TT = ||bar_rho_T||_F^2, C_VT = <bar_rho_V, bar_rho_T>_F.
    """
    d_in = x_hat[0].shape[-1]
    dtype = x_hat[0].dtype
    device = x_hat[0].device
    rho_v = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    rho_t = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    for b, (xh_b, pi_b, vm, tm) in enumerate(zip(x_hat, pi, v_mask_act, t_mask_act)):
        w_b = omega[b] * pi_b
        if vm.any():
            xh_v = xh_b[vm]
            rho_v.addmm_(xh_v.t() * w_b[vm].unsqueeze(0), xh_v)
        if tm.any():
            xh_t = xh_b[tm]
            rho_t.addmm_(xh_t.t() * w_b[tm].unsqueeze(0), xh_t)

    c_vv = float(torch.sum(rho_v * rho_v).item())
    c_tt = float(torch.sum(rho_t * rho_t).item())
    c_vt = float(torch.sum(rho_v * rho_t).item())
    tr_rho2 = c_vv + c_tt + 2.0 * c_vt
    r2 = 1.0 / max(tr_rho2, 1e-30)

    phi_v = float(torch.trace(rho_v).item())
    phi_t = float(torch.trace(rho_t).item())

    r2_v = (phi_v ** 2) / c_vv if c_vv > 1e-30 else 0.0
    r2_t = (phi_t ** 2) / c_tt if c_tt > 1e-30 else 0.0
    rho_cross = c_vt / max((c_vv * c_tt) ** 0.5, 1e-30) if (c_vv > 1e-30 and c_tt > 1e-30) else 0.0

    return {
        "tr_rho2": tr_rho2,
        "R2": r2,
        "C_VV": c_vv,
        "C_TT": c_tt,
        "C_VT": c_vt,
        "Phi_V": phi_v,
        "Phi_T": phi_t,
        "R2_V": r2_v,
        "R2_T": r2_t,
        "rho_cross": rho_cross,
    }


def compute_modality_diagnostics(
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    v_masks: List[torch.Tensor],
    t_masks: List[torch.Tensor],
) -> Dict[str, float]:
    """Compute R2, R2_V, R2_T, rho_cross, Phi_V, Phi_T directly on H_X(w) / tr(H_X(w))."""
    d_in = activations[0].shape[-1]
    dtype = activations[0].dtype
    device = activations[0].device
    h_v = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    h_t = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    for x_b, w_b, vm, tm in zip(activations, weights, v_masks, t_masks):
        vm = vm.bool().to(device=device)
        tm = (tm.bool().to(device=device)) & (~vm)
        if vm.any():
            xv = x_b[vm]
            wv = w_b[vm].to(dtype=dtype, device=device)
            h_v.addmm_(xv.t() * wv.unsqueeze(0), xv)
        if tm.any():
            xt = x_b[tm]
            wt = w_b[tm].to(dtype=dtype, device=device)
            h_t.addmm_(xt.t() * wt.unsqueeze(0), xt)

    h_tot = h_v + h_t
    tr_tot = float(torch.trace(h_tot).item())
    if tr_tot <= 0.0:
        return {"R2": 0.0, "R2_V": 0.0, "R2_T": 0.0, "rho_cross": 0.0, "Phi_V": 0.0, "Phi_T": 0.0}

    rho_v = h_v / tr_tot
    rho_t = h_t / tr_tot
    rho = h_tot / tr_tot

    c_vv = float(torch.sum(rho_v * rho_v).item())
    c_tt = float(torch.sum(rho_t * rho_t).item())
    c_vt = float(torch.sum(rho_v * rho_t).item())
    tr_rho2 = float(torch.sum(rho * rho).item())
    phi_v = float(torch.trace(rho_v).item())
    phi_t = float(torch.trace(rho_t).item())

    return {
        "R2": 1.0 / max(tr_rho2, 1e-30),
        "R2_V": (phi_v ** 2) / c_vv if c_vv > 1e-30 else 0.0,
        "R2_T": (phi_t ** 2) / c_tt if c_tt > 1e-30 else 0.0,
        "rho_cross": c_vt / max((c_vv * c_tt) ** 0.5, 1e-30) if (c_vv > 1e-30 and c_tt > 1e-30) else 0.0,
        "Phi_V": phi_v,
        "Phi_T": phi_t,
    }


def compute_weighted_hessian(
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute H_X(w) = sum_{b,t} w_{b,t} x_{b,t} x_{b,t}^T."""
    d_in = activations[0].shape[-1]
    device = activations[0].device
    h = torch.zeros((d_in, d_in), dtype=dtype, device=device)
    for x_b, w_b in zip(activations, weights):
        xc = x_b.to(dtype=dtype)
        wc = w_b.to(dtype=dtype, device=device)
        h.addmm_(xc.t() * wc.unsqueeze(0), xc)
    return h


def compute_spectral_consistency_error(
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    rho_target: torch.Tensor,
) -> float:
    """Compute Delta_spec = || H_X(w)/tr(H_X(w)) - bar_rho_omega(pi) ||_F (Eq. 30)."""
    dtype = rho_target.dtype
    h = compute_weighted_hessian(activations, weights, dtype=dtype)
    tr_h = torch.trace(h)
    if float(tr_h.item()) <= 0.0:
        return float("inf")
    h_norm = h / tr_h
    return float(torch.linalg.norm(h_norm - rho_target, ord="fro").item())


def compute_top_k_condition_number(h: torch.Tensor, k: int = 200) -> float:
    """Compute Top-k condition number kappa_k(H_X) = lambda_1 / lambda_k."""
    eigvals = torch.linalg.eigvalsh(h.to(torch.float64))
    eigvals = torch.flip(eigvals, dims=[0])
    k_eff = min(k, eigvals.numel())
    lam_1 = float(eigvals[0].item())
    lam_k = float(max(eigvals[k_eff - 1].item(), 1e-30))
    return lam_1 / lam_k
