"""Stage 1: Scale-free active-token partitioning and safety gate (Sec. 3.2 & 4.1)."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch

from .config import ERankEqConfig


@dataclass
class ActivePartitionResult:
    status: str  # "OK" or "FALLBACK_DEGENERATE"
    energies: List[torch.Tensor]  # e_b: shape (T_b,) per sequence
    active_indices: List[torch.Tensor]  # A_b indices per sequence
    active_seq_ids: List[int]  # B_act
    x_hat: List[torch.Tensor]  # unit vectors (|A_b|, d_in) for b in B_act
    v_mask_act: List[torch.Tensor]  # bool mask (|A_b|,) for visual tokens
    t_mask_act: List[torch.Tensor]  # bool mask (|A_b|,) for textual tokens
    omega: torch.Tensor  # normalized sample importance (|B_act|,)
    s_layer: float
    eps_null: float
    dropped_energy_ratio: float
    effective_tau_0: float


def partition_active_tokens(
    activations: List[torch.Tensor],
    v_masks: List[torch.Tensor],
    t_masks: List[torch.Tensor],
    qig_scores: Optional[List[torch.Tensor]] = None,
    ref_weights: Optional[List[torch.Tensor]] = None,
    cfg: Optional[ERankEqConfig] = None,
) -> ActivePartitionResult:
    """Partition calibration tokens into active (A_b) and degenerate (N_b) sets.

    Args:
        activations: list of N tensors, each of shape (T_b, d_in).
        v_masks: list of N boolean tensors of shape (T_b,) marking visual tokens.
        t_masks: list of N boolean tensors of shape (T_b,) marking textual tokens.
        qig_scores: optional list of N non-negative tensors of shape (T_b,).
        ref_weights: optional list of N positive reference weights summing to 1 globally.
        cfg: ERankEqConfig.
    """
    if cfg is None:
        cfg = ERankEqConfig()

    dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
    device = activations[0].device
    eps_mach = float(torch.finfo(dtype).eps)

    N = len(activations)
    total_tokens = sum(int(x.shape[0]) for x in activations)
    if total_tokens == 0:
        return ActivePartitionResult(
            status="FALLBACK_DEGENERATE",
            energies=[],
            active_indices=[],
            active_seq_ids=[],
            x_hat=[],
            v_mask_act=[],
            t_mask_act=[],
            omega=torch.empty(0, dtype=dtype, device=device),
            s_layer=0.0,
            eps_null=0.0,
            dropped_energy_ratio=1.0,
            effective_tau_0=cfg.tau_0,
        )

    energies: List[torch.Tensor] = []
    for x in activations:
        x_cast = x.to(dtype=dtype)
        e_b = torch.sum(x_cast * x_cast, dim=-1)
        energies.append(e_b)

    if ref_weights is None:
        a_list = [torch.full((x.shape[0],), 1.0 / total_tokens, dtype=dtype, device=device) for x in activations]
    else:
        total_a = sum(float(a.to(dtype=dtype).sum().item()) for a in ref_weights)
        a_list = [a.to(dtype=dtype, device=device) / total_a for a in ref_weights]

    # s_layer = sum_{b,t} a_{b,t} e_{b,t} = tr(H_X(a))
    s_layer = sum(float(torch.sum(a_b * e_b).item()) for a_b, e_b in zip(a_list, energies))
    if s_layer <= 0.0 or not torch.isfinite(torch.tensor(s_layer)):
        return ActivePartitionResult(
            status="FALLBACK_DEGENERATE",
            energies=energies,
            active_indices=[torch.empty(0, dtype=torch.long, device=device) for _ in range(N)],
            active_seq_ids=[],
            x_hat=[],
            v_mask_act=[],
            t_mask_act=[],
            omega=torch.empty(0, dtype=dtype, device=device),
            s_layer=s_layer,
            eps_null=0.0,
            dropped_energy_ratio=1.0,
            effective_tau_0=cfg.tau_0,
        )

    all_e = torch.cat(energies, dim=0)
    pos_e = all_e[all_e > 0]
    if pos_e.numel() == 0:
        return ActivePartitionResult(
            status="FALLBACK_DEGENERATE",
            energies=energies,
            active_indices=[torch.empty(0, dtype=torch.long, device=device) for _ in range(N)],
            active_seq_ids=[],
            x_hat=[],
            v_mask_act=[],
            t_mask_act=[],
            omega=torch.empty(0, dtype=dtype, device=device),
            s_layer=s_layer,
            eps_null=0.0,
            dropped_energy_ratio=1.0,
            effective_tau_0=cfg.tau_0,
        )

    m_x_pos = float(torch.median(pos_e).item())
    eps_abs = cfg.c_eps * eps_mach * s_layer

    # Collective drop budget check (Eq. 9) with tau_0 tightening
    tau_cur = cfg.tau_0
    accepted = False
    active_indices: List[torch.Tensor] = []
    dropped_ratio = 1.0
    eps_null = max(tau_cur * m_x_pos, eps_abs)

    while True:
        eps_null = max(tau_cur * m_x_pos, eps_abs)
        active_indices = [torch.nonzero(e_b > eps_null, as_tuple=False).squeeze(-1) for e_b in energies]
        dropped_energy = 0.0
        for a_b, e_b in zip(a_list, energies):
            deg_mask = e_b <= eps_null
            if deg_mask.any():
                dropped_energy += float(torch.sum(a_b[deg_mask] * e_b[deg_mask]).item())
        dropped_ratio = dropped_energy / s_layer
        num_act_seqs = sum(1 for idx in active_indices if idx.numel() > 0)

        if num_act_seqs >= 1 and dropped_ratio <= cfg.eps_drop:
            accepted = True
            break
        if tau_cur <= cfg.min_tau_0:
            break
        tau_cur = max(tau_cur * 0.5, cfg.min_tau_0)
        if tau_cur == cfg.min_tau_0:
            # Final attempt at min_tau_0
            eps_null = max(tau_cur * m_x_pos, eps_abs)
            active_indices = [torch.nonzero(e_b > eps_null, as_tuple=False).squeeze(-1) for e_b in energies]
            dropped_energy = sum(
                float(torch.sum(a_b[e_b <= eps_null] * e_b[e_b <= eps_null]).item())
                for a_b, e_b in zip(a_list, energies)
            )
            dropped_ratio = dropped_energy / s_layer
            num_act_seqs = sum(1 for idx in active_indices if idx.numel() > 0)
            accepted = (num_act_seqs >= 1 and dropped_ratio <= cfg.eps_drop)
            break

    if not accepted:
        return ActivePartitionResult(
            status="FALLBACK_DEGENERATE",
            energies=energies,
            active_indices=active_indices,
            active_seq_ids=[],
            x_hat=[],
            v_mask_act=[],
            t_mask_act=[],
            omega=torch.empty(0, dtype=dtype, device=device),
            s_layer=s_layer,
            eps_null=eps_null,
            dropped_energy_ratio=dropped_ratio,
            effective_tau_0=tau_cur,
        )

    active_seq_ids: List[int] = []
    x_hat_list: List[torch.Tensor] = []
    v_mask_act: List[torch.Tensor] = []
    t_mask_act: List[torch.Tensor] = []
    raw_omega: List[float] = []

    for b in range(N):
        idx = active_indices[b]
        if idx.numel() == 0:
            continue
        active_seq_ids.append(b)
        x_b = activations[b][idx].to(dtype=dtype)
        e_b = energies[b][idx]
        x_hat_b = x_b / torch.sqrt(e_b).unsqueeze(-1)
        x_hat_list.append(x_hat_b)

        vm = v_masks[b][idx].bool().to(device=device)
        tm = t_masks[b][idx].bool().to(device=device)
        # Enforce mutually exclusive partition (V_b cap A_b) sqcup (T_b cap A_b) = A_b
        tm = tm & (~vm)
        # Any token marked neither defaults to textual
        unassigned = (~vm) & (~tm)
        if unassigned.any():
            tm = tm | unassigned
        v_mask_act.append(vm)
        t_mask_act.append(tm)

        if cfg.omega_mode == "equal":
            raw_omega.append(1.0)
        elif cfg.omega_mode == "token":
            raw_omega.append(float(idx.numel()))
        elif cfg.omega_mode == "sensitivity":
            if qig_scores is not None:
                s_val = float(torch.clamp(qig_scores[b][idx].to(dtype=dtype), min=cfg.eps_p).sum().item())
                raw_omega.append(max(s_val, cfg.eps_p))
            else:
                raw_omega.append(float(idx.numel()))
        else:
            raise ValueError(f"Unknown omega_mode: {cfg.omega_mode}")

    omega = torch.tensor(raw_omega, dtype=dtype, device=device)
    omega = omega / omega.sum()

    return ActivePartitionResult(
        status="OK",
        energies=energies,
        active_indices=active_indices,
        active_seq_ids=active_seq_ids,
        x_hat=x_hat_list,
        v_mask_act=v_mask_act,
        t_mask_act=t_mask_act,
        omega=omega,
        s_layer=s_layer,
        eps_null=eps_null,
        dropped_energy_ratio=dropped_ratio,
        effective_tau_0=tau_cur,
    )
