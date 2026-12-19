"""Stage 2B & 3: Two-tier strictly convex variational model and certified entropic mirror descent (Alg. 1)."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math
import torch

from .active_partition import ActivePartitionResult, partition_active_tokens
from .config import ERankEqConfig
from .inverse_map import global_inverse_mapping
from .prior import construct_task_prior
from .spectral_metrics import (
    compute_global_spectral_density,
    compute_modality_shares,
    compute_spectral_consistency_error,
)


@dataclass
class SolverResult:
    status: str  # "CONVERGED", "UNCONVERGED_BUDGET", "FALLBACK_NUMERICAL", "FALLBACK_DEGENERATE"
    weights: List[torch.Tensor]  # Globally normalized weights tilde_w (sum = 1)
    pi: Optional[List[torch.Tensor]] = None
    priors: Optional[List[torch.Tensor]] = None
    rho: Optional[torch.Tensor] = None
    part: Optional[ActivePartitionResult] = None
    c_scale: float = 0.0
    iterations: int = 0
    ls_evals: int = 0
    eta: float = 0.0
    lambda_mod_eff: float = 0.0
    beta: Tuple[float, float] = (0.5, 0.5)
    D0_ub: float = 0.0
    K_cons: int = 0
    final_J: float = 0.0
    final_r_kkt: float = 0.0
    delta_spec: float = 0.0
    history: Dict[str, List[float]] = field(default_factory=dict)


def _kl_vec(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Compute KL(p || q) = sum p * (log p - log q) safely for p, q > 0."""
    p_safe = torch.clamp(p, min=1e-30)
    q_safe = torch.clamp(q, min=1e-30)
    return torch.sum(p * (torch.log(p_safe) - torch.log(q_safe)))


def _bregman_psi(
    pi_a: List[torch.Tensor],
    pi_b: List[torch.Tensor],
    omega: torch.Tensor,
) -> float:
    """Compute D_psi(pi_a || pi_b) = sum_b omega_b KL(pi_{a,b} || pi_{b,b})."""
    total = torch.zeros((), dtype=omega.dtype, device=omega.device)
    for idx, (pa, pb) in enumerate(zip(pi_a, pi_b)):
        total = total + omega[idx] * _kl_vec(pa, pb)
    return float(total.item())


def _eval_F_and_h(
    rho: torch.Tensor,
    phi_v: torch.Tensor,
    phi_t: torch.Tensor,
    pi: List[torch.Tensor],
    priors: List[torch.Tensor],
    omega: torch.Tensor,
    lambda_mod: float,
    beta: Tuple[float, float],
    eta: float,
) -> Tuple[float, float, float]:
    """Evaluate F(pi) = f(pi) + g_mod(pi), h(pi), and J(pi) = F(pi) + h(pi)."""
    f_val = 0.5 * float(torch.sum(rho * rho).item())
    g_val = 0.0
    if lambda_mod > 0.0:
        pv = max(float(phi_v.item()), 1e-30)
        pt = max(float(phi_t.item()), 1e-30)
        bv, bt = beta
        g_val = lambda_mod * (pv * math.log(pv / bv) + pt * math.log(pt / bt))
    F_val = f_val + g_val
    h_val = eta * _bregman_psi(pi, priors, omega)
    return F_val, h_val, F_val + h_val


def _compute_potentials(
    x_hat: List[torch.Tensor],
    rho: torch.Tensor,
    phi_v: torch.Tensor,
    phi_t: torch.Tensor,
    v_mask_act: List[torch.Tensor],
    t_mask_act: List[torch.Tensor],
    lambda_mod: float,
    beta: Tuple[float, float],
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Compute E_{b,t}(pi) = x_hat_{b,t}^T rho x_hat_{b,t} and M_{b,t}(pi) (Eq. 21)."""
    E_list: List[torch.Tensor] = []
    M_list: List[torch.Tensor] = []

    if lambda_mod > 0.0:
        pv = max(float(phi_v.item()), 1e-30)
        pt = max(float(phi_t.item()), 1e-30)
        mv_scalar = lambda_mod * math.log(pv / beta[0])
        mt_scalar = lambda_mod * math.log(pt / beta[1])
    else:
        mv_scalar = 0.0
        mt_scalar = 0.0

    for xh_b, vm, tm in zip(x_hat, v_mask_act, t_mask_act):
        # (|A_b|, d_in) @ (d_in, d_in) -> (|A_b|, d_in), then dot with xh_b
        e_pot = torch.sum((xh_b @ rho) * xh_b, dim=-1)
        E_list.append(e_pot)

        if lambda_mod > 0.0:
            m_pot = torch.zeros_like(e_pot)
            if vm.any():
                m_pot[vm] = mv_scalar
            if tm.any():
                m_pot[tm] = mt_scalar
            M_list.append(m_pot)
        else:
            M_list.append(torch.zeros_like(e_pot))

    return E_list, M_list


def _compute_kkt_residual(
    pi: List[torch.Tensor],
    priors: List[torch.Tensor],
    E_list: List[torch.Tensor],
    M_list: List[torch.Tensor],
    eta: float,
) -> float:
    """Compute interior KKT residual r_KKT^(k) (Eq. 26)."""
    max_res = 0.0
    for pi_b, p_b, e_b, m_b in zip(pi, priors, E_list, M_list):
        log_ratio = torch.log(torch.clamp(pi_b, min=1e-30)) - torch.log(torch.clamp(p_b, min=1e-30))
        term = log_ratio + (e_b + m_b) / eta
        c_b = term.mean()
        res_b = float(torch.max(torch.abs(term - c_b)).item())
        if res_b > max_res:
            max_res = res_b
    return max_res


def _baseline_weights(
    activations: List[torch.Tensor],
    qig_scores: Optional[List[torch.Tensor]],
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Construct globally normalized baseline fallback weights (sum = 1)."""
    device = activations[0].device
    if qig_scores is not None:
        raw = [torch.clamp(q.to(dtype=dtype, device=device), min=1e-8) for q in qig_scores]
    else:
        raw = [torch.ones(x.shape[0], dtype=dtype, device=device) for x in activations]
    total = sum(float(w.sum().item()) for w in raw)
    return [w / total for w in raw]


def solve_erank_eq(
    activations: List[torch.Tensor],
    v_masks: List[torch.Tensor],
    t_masks: List[torch.Tensor],
    qig_scores: Optional[List[torch.Tensor]] = None,
    ref_weights: Optional[List[torch.Tensor]] = None,
    cfg: Optional[ERankEqConfig] = None,
    record_history: bool = False,
    prior_only: bool = False,
) -> SolverResult:
    """Execute Algorithm 1 (ERank-Eq) for a single shared-scale linear group.

    Args:
        activations: list of N tensors of shape (T_b, d_in).
        v_masks: list of N boolean tensors of shape (T_b,).
        t_masks: list of N boolean tensors of shape (T_b,).
        qig_scores: optional list of N non-negative tensors of shape (T_b,).
        ref_weights: optional list of N positive reference weights summing to 1.
        cfg: ERankEqConfig.
        record_history: whether to record per-iteration J, r_KKT, gamma, R2, Phi_V.
        prior_only: if True, skip mirror descent and map tilde_p directly via Eq. (27).
    """
    if cfg is None:
        cfg = ERankEqConfig()

    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    eps_mach = float(torch.finfo(dtype).eps)

    # Stage 1: Active-set partitioning
    part = partition_active_tokens(
        activations=activations,
        v_masks=v_masks,
        t_masks=t_masks,
        qig_scores=qig_scores,
        ref_weights=ref_weights,
        cfg=cfg,
    )
    if part.status != "OK":
        return SolverResult(
            status="FALLBACK_DEGENERATE",
            weights=_baseline_weights(activations, qig_scores, dtype),
            part=part,
        )

    # Stage 2A: Task-anchored prior construction
    priors, beta = construct_task_prior(
        activations=activations,
        part=part,
        qig_scores=qig_scores,
        cfg=cfg,
    )

    # Decide between exact Gram dual (M <= d_in), single-GEMM (medium), or micro-batch streaming (huge M*d_in)
    seq_lens = [int(xh.shape[0]) for xh in part.x_hat]
    M = sum(seq_lens)
    d_in = int(part.x_hat[0].shape[1])
    seq_offsets = []
    pos = 0
    for sl in seq_lens:
        seq_offsets.append((pos, pos + sl))
        pos += sl

    use_gram = (M <= 24576)
    use_streaming = (not use_gram) and (M * d_in > 200_000_000)
    X_all: Optional[torch.Tensor] = None if use_streaming else torch.cat(part.x_hat, dim=0)
    G2: Optional[torch.Tensor] = None
    if use_gram and X_all is not None:
        G2 = X_all @ X_all.t()
        G2.mul_(G2)
        del X_all
        X_all = None

    def _w_flat(pi_list: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat([part.omega[idx] * p_b for idx, p_b in enumerate(pi_list)], dim=0)

    def _eval_spectral(pi_list: List[torch.Tensor]) -> Tuple[float, torch.Tensor, Optional[torch.Tensor]]:
        """Return (tr_rho2, E_flat, rho_or_None) using Gram dual, single-GEMM, or micro-batch streaming."""
        if use_gram and G2 is not None:
            wf = _w_flat(pi_list)
            e_flat = G2 @ wf
            tr_sq = float(torch.dot(wf, e_flat).item())
            return tr_sq, e_flat, None
        if not use_streaming and X_all is not None:
            wf = _w_flat(pi_list)
            rho_mat = (X_all.t() * wf.unsqueeze(0)) @ X_all
            tr_sq = float(torch.sum(rho_mat * rho_mat).item())
            e_flat = torch.sum((X_all @ rho_mat) * X_all, dim=-1)
            return tr_sq, e_flat, rho_mat
        # Micro-batch streaming mode (Sec. 4.6): O(d_in^2 + B*T*d_in) GPU memory
        rho_mat = compute_global_spectral_density(part.x_hat, pi_list, part.omega)
        tr_sq = float(torch.sum(rho_mat * rho_mat).item())
        e_chunks = [torch.sum((xh_b @ rho_mat) * xh_b, dim=-1) for xh_b in part.x_hat]
        return tr_sq, torch.cat(e_chunks, dim=0), rho_mat

    # Initialize pi^(0) = tilde_p
    pi = [p.clone() for p in priors]
    tr_rho0_sq, E_flat_cur, rho_cur = _eval_spectral(pi)
    phi_v, phi_t = compute_modality_shares(pi, part.omega, part.v_mask_act, part.t_mask_act)

    if prior_only:
        rho_final = rho_cur if rho_cur is not None else compute_global_spectral_density(part.x_hat, pi, part.omega)
        weights, c_scale = global_inverse_mapping(part, pi, energy_exponent=cfg.energy_exponent)
        delta_spec = compute_spectral_consistency_error(activations, weights, rho_final)
        return SolverResult(
            status="CONVERGED",
            weights=weights,
            pi=pi,
            priors=priors,
            rho=rho_final,
            part=part,
            c_scale=c_scale,
            iterations=0,
            beta=beta,
            delta_spec=delta_spec,
        )

    # Disable modality regularization if only one active modality is present
    has_v = any(bool(vm.any().item()) for vm in part.v_mask_act)
    has_t = any(bool(tm.any().item()) for tm in part.t_mask_act)
    lambda_mod_eff = cfg.lambda_mod if (has_v and has_t) else 0.0

    # Adaptive spectral temperature eta (Eq. 20)
    eta = max(cfg.eta_0 * tr_rho0_sq, 1e-12)

    # Safe step-size lower bound and initial step size
    gamma_min = 1.0 / (1.0 + lambda_mod_eff)
    if cfg.fixed_step_only:
        gamma = gamma_min
    else:
        gamma = max(gamma_min, min(2.0 / max(tr_rho0_sq, 1e-12), 8.0))

    # Conservative iteration budget (Eqs. 24-25)
    d0_ub = 0.0
    for seq_idx, p_b in enumerate(priors):
        min_p = max(float(torch.min(p_b).item()), 1e-30)
        d0_ub += float(part.omega[seq_idx].item()) * math.log(1.0 / min_p)
    if d0_ub <= cfg.eps_D:
        k_cons = 0
    else:
        k_cons = int(math.ceil(math.log(d0_ub / cfg.eps_D) / math.log(1.0 + eta * gamma_min)))

    def _eval_obj_from_tr(tr_sq: float, pv_t: torch.Tensor, pt_t: torch.Tensor, pi_list: List[torch.Tensor]) -> Tuple[float, float, float]:
        f_v = 0.5 * tr_sq
        g_v = 0.0
        if lambda_mod_eff > 0.0:
            pv = max(float(pv_t.item()), 1e-30)
            pt = max(float(pt_t.item()), 1e-30)
            g_v = lambda_mod_eff * (pv * math.log(pv / beta[0]) + pt * math.log(pt / beta[1]))
        F_v = f_v + g_v
        h_v = eta * _bregman_psi(pi_list, priors, part.omega)
        return F_v, h_v, F_v + h_v

    def _split_potentials(e_flat: torch.Tensor, pv_t: torch.Tensor, pt_t: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        E_l: List[torch.Tensor] = []
        M_l: List[torch.Tensor] = []
        if lambda_mod_eff > 0.0:
            mv = lambda_mod_eff * math.log(max(float(pv_t.item()), 1e-30) / beta[0])
            mt = lambda_mod_eff * math.log(max(float(pt_t.item()), 1e-30) / beta[1])
        else:
            mv = mt = 0.0
        for (s, e), vm, tm in zip(seq_offsets, part.v_mask_act, part.t_mask_act):
            eb = e_flat[s:e]
            E_l.append(eb)
            if lambda_mod_eff > 0.0:
                mb = torch.zeros_like(eb)
                if vm.any():
                    mb[vm] = mv
                if tm.any():
                    mb[tm] = mt
                M_l.append(mb)
            else:
                M_l.append(torch.zeros_like(eb))
        return E_l, M_l

    F_cur, h_cur, J_cur = _eval_obj_from_tr(tr_rho0_sq, phi_v, phi_t, pi)
    tr_cur = tr_rho0_sq
    eps_abs = cfg.c_eps * eps_mach * max(part.s_layer, 1.0)
    cert_tol = 64.0 * eps_mach * max(abs(F_cur), 1.0)

    log_priors = [torch.log(torch.clamp(p_b, min=1e-30)) for p_b in priors]

    history: Dict[str, List[float]] = (
        {"J": [], "r_kkt": [], "gamma": [], "R2": [], "Phi_V": []} if record_history else {}
    )

    converged = False
    ls_evals = 0
    last_r_kkt = float("inf")
    prev_J = float("inf")
    iters_done = 0

    for k in range(cfg.K_max):
        E_list, M_list = _split_potentials(E_flat_cur, phi_v, phi_t)
        r_kkt = _compute_kkt_residual(pi, priors, E_list, M_list, eta)
        last_r_kkt = r_kkt

        if record_history:
            history["J"].append(J_cur)
            history["r_kkt"].append(r_kkt)
            history["gamma"].append(gamma)
            history["R2"].append(1.0 / max(tr_cur, 1e-30))
            history["Phi_V"].append(float(phi_v.item()))

        if k > 0:
            rel_dJ = abs(J_cur - prev_J) / max(abs(prev_J), eps_abs)
            if rel_dJ < cfg.eps_J and r_kkt < cfg.eps_KKT:
                converged = True
                iters_done = k
                break

        log_pi_cur = [torch.log(torch.clamp(pi_b, min=1e-30)) for pi_b in pi]
        gamma_try = gamma_min if cfg.fixed_step_only else gamma
        step_accepted = False

        while True:
            ls_evals += 1
            denom = 1.0 + gamma_try * eta
            inv_denom = 1.0 / denom
            pi_cand: List[torch.Tensor] = []
            for lp_cur, lp_prior, e_b, m_b in zip(log_pi_cur, log_priors, E_list, M_list):
                logits = inv_denom * (lp_cur + (gamma_try * eta) * lp_prior - gamma_try * (e_b + m_b))
                logits = logits - torch.max(logits)
                p_new = torch.softmax(logits, dim=-1)
                p_new = torch.clamp(p_new, min=1e-30)
                p_new = p_new / p_new.sum()
                pi_cand.append(p_new)

            tr_cand, E_flat_cand, rho_cand = _eval_spectral(pi_cand)
            phi_v_cand, phi_t_cand = compute_modality_shares(
                pi_cand, part.omega, part.v_mask_act, part.t_mask_act
            )
            F_cand, h_cand, J_cand = _eval_obj_from_tr(tr_cand, phi_v_cand, phi_t_cand, pi_cand)

            # Inner product <grad F(pi^(k)), pi_cand - pi^(k)>
            ip = 0.0
            for seq_idx, (e_b, m_b, p_new, p_old) in enumerate(zip(E_list, M_list, pi_cand, pi)):
                ip += float(part.omega[seq_idx].item()) * float(torch.sum((e_b + m_b) * (p_new - p_old)).item())

            d_psi = _bregman_psi(pi_cand, pi, part.omega)
            rhs = F_cur + ip + (1.0 / gamma_try) * d_psi

            if F_cand <= rhs + cert_tol:
                prev_J = J_cur
                pi = pi_cand
                tr_cur = tr_cand
                E_flat_cur = E_flat_cand
                rho_cur = rho_cand
                phi_v = phi_v_cand
                phi_t = phi_t_cand
                F_cur, h_cur, J_cur = F_cand, h_cand, J_cand
                if not cfg.fixed_step_only:
                    gamma = min(cfg.backtrack_grow * gamma_try, cfg.gamma_cap)
                step_accepted = True
                iters_done = k + 1
                break
            elif gamma_try <= gamma_min * (1.0 + 1e-12):
                # Certificate failed even at gamma_min -> numerical fallback
                rho_final = rho_cur if rho_cur is not None else compute_global_spectral_density(part.x_hat, pi, part.omega)
                return SolverResult(
                    status="FALLBACK_NUMERICAL",
                    weights=_baseline_weights(activations, qig_scores, dtype),
                    pi=pi,
                    priors=priors,
                    rho=rho_final,
                    part=part,
                    iterations=iters_done,
                    ls_evals=ls_evals,
                    eta=eta,
                    lambda_mod_eff=lambda_mod_eff,
                    beta=beta,
                    D0_ub=d0_ub,
                    K_cons=k_cons,
                    final_J=J_cur,
                    final_r_kkt=last_r_kkt,
                    history=history,
                )
            else:
                gamma_try = max(cfg.backtrack_shrink * gamma_try, gamma_min)

        if not step_accepted:
            break

    # Final KKT check if loop exhausted K_max
    if not converged:
        E_list, M_list = _split_potentials(E_flat_cur, phi_v, phi_t)
        last_r_kkt = _compute_kkt_residual(pi, priors, E_list, M_list, eta)
        rel_dJ = abs(J_cur - prev_J) / max(abs(prev_J), eps_abs)
        if rel_dJ < cfg.eps_J and last_r_kkt < cfg.eps_KKT:
            converged = True

    if record_history:
        history["J"].append(J_cur)
        history["r_kkt"].append(last_r_kkt)
        history["gamma"].append(gamma)
        history["R2"].append(1.0 / max(tr_cur, 1e-30))
        history["Phi_V"].append(float(phi_v.item()))

    # Free Gram matrix before computing final density / inverse mapping
    del G2, X_all

    # Stage 4: Global unified-scale exact inverse mapping (Eq. 27)
    weights, c_scale = global_inverse_mapping(part, pi, energy_exponent=cfg.energy_exponent)
    rho_final = rho_cur if rho_cur is not None else compute_global_spectral_density(part.x_hat, pi, part.omega)
    delta_spec = compute_spectral_consistency_error(activations, weights, rho_final)

    return SolverResult(
        status="CONVERGED" if converged else "UNCONVERGED_BUDGET",
        weights=weights,
        pi=pi,
        priors=priors,
        rho=rho_final,
        part=part,
        c_scale=c_scale,
        iterations=iters_done,
        ls_evals=ls_evals,
        eta=eta,
        lambda_mod_eff=lambda_mod_eff,
        beta=beta,
        D0_ub=d0_ub,
        K_cons=k_cons,
        final_J=J_cur,
        final_r_kkt=last_r_kkt,
        delta_spec=delta_spec,
        history=history,
    )
