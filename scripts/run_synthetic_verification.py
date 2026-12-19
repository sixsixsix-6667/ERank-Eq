"""Sec. 5.2: Controlled high-dimensional synthetic manifold and theoretical verification.

Reproduces:
  1. Table 2 (tab:synthetic_manifold): Four-pathology synthetic manifold (N=16, d_in=512, mean T=600)
  2. 100:1 Orthogonal Modality-Imbalance Counterexample (lambda_mod sweep)
  3. Convergence (fixed gamma_min vs certified backtracking) and Global Spectral Consistency (FP32 & FP64)
  4. Saves results/synthetic_verification.json for fig_convergence_consistency.tex and cas-dc-sample.tex
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig
from erank_eq.inverse_map import per_sample_inverse_mapping
from erank_eq.solver import solve_erank_eq
from erank_eq.spectral_metrics import (
    compute_global_spectral_density,
    compute_spectral_consistency_error,
    compute_top_k_condition_number,
    compute_weighted_hessian,
)


def build_four_pathology_manifold(
    seed: int = 42,
    N: int = 16,
    d_in: int = 512,
    dtype: torch.dtype = torch.float64,
):
    """Build the N=16 heterogeneous manifold described in Sec. 5.2."""
    g = torch.Generator().manual_seed(seed)
    # Global orthonormal basis for controlled subspaces
    Q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g, dtype=dtype))
    U_bg = Q[:, :3]          # 3D collinear visual background subspace
    U_struct = Q[:, 3:203]   # orthogonal visual structure directions
    U_text = Q[:, 203:453]   # orthogonal textual directions
    U_sink = Q[:, 453:469]   # attention sink directions

    # Heterogeneous lengths in [400, 800] with mean 600
    seq_lengths = [400 + int(round(400 * i / (N - 1))) for i in range(N)]
    assert int(round(sum(seq_lengths) / N)) == 600

    activations, v_masks, t_masks, qig_scores = [], [], [], []
    role_masks = []  # dict of bool masks per sequence: bg, struct, sink, text, deg

    for b, T_b in enumerate(seq_lengths):
        # Scale proportions around nominal (400 bg, 60 struct, 4 sink, 136 text, 8 deg -> 608 total)
        scale_t = T_b / 608.0
        n_sink = 4
        n_deg = 8
        n_struct = max(20, int(round(60 * scale_t)))
        n_text = max(40, int(round(136 * scale_t)))
        n_bg = max(100, T_b - n_sink - n_deg - n_struct - n_text)

        # Heterogeneous sequence energy scale (tests global vs per-sample inverse map)
        seq_scale = 0.7 + 0.12 * (b % 5)

        # (i) Collinear visual background in 3D subspace + eps=0.08 orthogonal noise
        coeff_bg = torch.randn(n_bg, 3, generator=g, dtype=dtype)
        coeff_bg = coeff_bg / torch.linalg.norm(coeff_bg, dim=-1, keepdim=True)
        noise_bg = torch.randn(n_bg, d_in, generator=g, dtype=dtype)
        noise_bg = noise_bg - (noise_bg @ U_bg) @ U_bg.t()
        noise_bg = noise_bg / torch.linalg.norm(noise_bg, dim=-1, keepdim=True)
        x_bg = seq_scale * (coeff_bg @ U_bg.t() + 0.08 * noise_bg)

        # (ii) Sparse mutually orthogonal visual structure tokens
        idx_s = (torch.arange(n_struct) + b * 7) % U_struct.shape[1]
        x_struct = seq_scale * U_struct[:, idx_s].t()

        # (iii) High-norm attention sinks (20x normal median norm)
        idx_k = (torch.arange(n_sink) + b * 2) % U_sink.shape[1]
        x_sink = (20.0 * seq_scale) * U_sink[:, idx_k].t()

        # (iv) Orthogonal textual tokens
        idx_t = (torch.arange(n_text) + b * 11) % U_text.shape[1]
        x_text = seq_scale * U_text[:, idx_t].t()

        # (v) Near-zero degenerate tokens (e < 1e-4 * m_x^+)
        x_deg = (5e-3 * seq_scale) * torch.randn(n_deg, d_in, generator=g, dtype=dtype)
        x_deg = x_deg / torch.clamp(torch.linalg.norm(x_deg, dim=-1, keepdim=True), min=1e-12) * (5e-3 * seq_scale)

        X_b = torch.cat([x_bg, x_struct, x_sink, x_text, x_deg], dim=0)
        T_actual = X_b.shape[0]

        vm = torch.zeros(T_actual, dtype=torch.bool)
        tm = torch.zeros(T_actual, dtype=torch.bool)
        m_bg = torch.zeros(T_actual, dtype=torch.bool)
        m_struct = torch.zeros(T_actual, dtype=torch.bool)
        m_sink = torch.zeros(T_actual, dtype=torch.bool)
        m_text = torch.zeros(T_actual, dtype=torch.bool)
        m_deg = torch.zeros(T_actual, dtype=torch.bool)

        p0 = 0
        p1 = p0 + n_bg
        p2 = p1 + n_struct
        p3 = p2 + n_sink
        p4 = p3 + n_text
        p5 = p4 + n_deg

        m_bg[p0:p1] = True
        m_struct[p1:p2] = True
        m_sink[p2:p3] = True
        m_text[p3:p4] = True
        m_deg[p4:p5] = True

        vm[p0:p2] = True
        tm[p2:p5] = True  # sinks are sequence-initial text sinks; deg assigned to text

        # Simulated marginal task sensitivities w^QIG
        q_b = torch.ones(T_actual, dtype=dtype)
        q_b[m_bg] = 1.0
        q_b[m_struct] = 2.5
        q_b[m_sink] = 0.15
        q_b[m_text] = 3.0
        q_b[m_deg] = 1.0

        activations.append(X_b)
        v_masks.append(vm)
        t_masks.append(tm)
        qig_scores.append(q_b)
        role_masks.append({"bg": m_bg, "struct": m_struct, "sink": m_sink, "text": m_text, "deg": m_deg})

    return activations, v_masks, t_masks, qig_scores, role_masks, U_bg


def evaluate_manifold_scheme(
    activations: List[torch.Tensor],
    weights: List[torch.Tensor],
    role_masks: List[Dict[str, torch.Tensor]],
    U_bg: torch.Tensor,
) -> Dict[str, float]:
    H = compute_weighted_hessian(activations, weights, dtype=torch.float64)
    tr_H = float(torch.trace(H).item())
    H_norm = H / tr_H

    # Top-3 background spectral share: tr(U_bg^T H_norm U_bg)
    top3_bg = 100.0 * float(torch.trace(U_bg.t() @ H_norm @ U_bg).item())

    # Aggregate sink spectral mass & mean scalar sink weight
    sink_mass = 0.0
    struct_text_mass = 0.0
    sink_weights = []
    for x_b, w_b, rm in zip(activations, weights, role_masks):
        e_b = torch.sum(x_b * x_b, dim=-1)
        sink_mass += float(torch.sum(w_b[rm["sink"]] * e_b[rm["sink"]]).item()) / tr_H
        st_mask = rm["struct"] | rm["text"]
        struct_text_mass += float(torch.sum(w_b[st_mask] * e_b[st_mask]).item()) / tr_H
        sink_weights.append(w_b[rm["sink"]])

    mean_ws = float(torch.cat(sink_weights).mean().item())
    r2 = 1.0 / float(torch.sum(H_norm * H_norm).item())
    kappa200 = compute_top_k_condition_number(H, k=200)

    return {
        "top3_bg_pct": top3_bg,
        "sink_mass_pct": 100.0 * sink_mass,
        "mean_ws": mean_ws,
        "struct_text_pct": 100.0 * struct_text_mass,
        "R2": r2,
        "kappa200": kappa200,
    }


def run_all() -> Dict:
    acts, vm, tm, qig, role_masks, U_bg = build_four_pathology_manifold(dtype=torch.float64)
    tot_tokens = sum(x.shape[0] for x in acts)

    # 1. Uniform
    w_unif = [torch.full((x.shape[0],), 1.0 / tot_tokens, dtype=torch.float64) for x in acts]
    m_unif = evaluate_manifold_scheme(acts, w_unif, role_masks, U_bg)

    # 2. Marginal QIG
    q_sum = sum(float(q.sum().item()) for q in qig)
    w_qig = [q / q_sum for q in qig]
    m_qig = evaluate_manifold_scheme(acts, w_qig, role_masks, U_bg)

    # 3. Inverse-Energy (w^QIG / e_{b,t}) on non-degenerate tokens
    w_inv_raw = []
    for x_b, q_b, rm in zip(acts, qig, role_masks):
        e_b = torch.sum(x_b * x_b, dim=-1)
        w_b = torch.zeros_like(e_b)
        act_m = ~rm["deg"]
        w_b[act_m] = q_b[act_m] / e_b[act_m]
        w_inv_raw.append(w_b)
    inv_sum = sum(float(w.sum().item()) for w in w_inv_raw)
    w_inv = [w / inv_sum for w in w_inv_raw]
    m_inv = evaluate_manifold_scheme(acts, w_inv, role_masks, U_bg)

    # 4. ERank-Eq (lambda_mod = 0)
    cfg_nomod = ERankEqConfig(dtype="float64", lambda_mod=0.0, eta_0=0.25, K_max=100)
    res_nomod = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_nomod)
    m_nomod = evaluate_manifold_scheme(acts, res_nomod.weights, role_masks, U_bg)

    # 5. ERank-Eq (Full, lambda_mod = 0.25)
    cfg_full = ERankEqConfig(dtype="float64", lambda_mod=0.25, eta_0=0.25, K_max=100)
    res_full = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_full, record_history=True)
    m_full = evaluate_manifold_scheme(acts, res_full.weights, role_masks, U_bg)

    # Fixed safe step size gamma_min comparison for Fig. convergence
    cfg_fixed = ERankEqConfig(dtype="float64", lambda_mod=0.25, eta_0=0.25, K_max=100, fixed_step_only=True)
    res_fixed = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_fixed, record_history=True)

    # Reference J* computed to ultra-tight precision
    cfg_ref = ERankEqConfig(dtype="float64", lambda_mod=0.25, eta_0=0.25, eps_J=1e-13, eps_KKT=1e-10, K_max=500)
    res_ref = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_ref)
    J_star = res_ref.final_J

    # Global spectral consistency error: FP64, FP32, and Per-sample drift
    w_persample = per_sample_inverse_mapping(res_full.part, res_full.pi)
    delta_spec_persample = compute_spectral_consistency_error(acts, w_persample, res_full.rho)
    delta_spec_fp64 = res_full.delta_spec

    acts_32 = [x.float() for x in acts]
    qig_32 = [q.float() for q in qig]
    cfg_32 = ERankEqConfig(dtype="float32", lambda_mod=0.25, eta_0=0.25, K_max=100)
    res_32 = solve_erank_eq(acts_32, vm, tm, qig_scores=qig_32, cfg=cfg_32)
    delta_spec_fp32 = res_32.delta_spec

    # 100:1 Orthogonal Modality-Imbalance Counterexample
    d_ce = 256
    I_ce = torch.eye(d_ce, dtype=torch.float64)[:101]
    vm_ce = torch.zeros(101, dtype=torch.bool)
    vm_ce[:100] = True
    tm_ce = ~vm_ce
    ce_sweep = []
    for lam in [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]:
        cfg_ce = ERankEqConfig(dtype="float64", lambda_mod=lam, beta=(0.5, 0.5), eta_0=0.25, K_max=200)
        r_ce = solve_erank_eq([I_ce], [vm_ce], [tm_ce], cfg=cfg_ce)
        phi_v_ce = 100.0 * float(r_ce.pi[0][vm_ce].sum().item())
        r2_ce = 1.0 / float(torch.sum(r_ce.rho * r_ce.rho).item())
        ce_sweep.append({"lambda_mod": lam, "Phi_V_pct": phi_v_ce, "R2": r2_ce, "iters": r_ce.iterations})

    out = {
        "table2_manifold": {
            "Uniform": m_unif,
            "QIG": m_qig,
            "InverseEnergy": m_inv,
            "ERankEq_NoMod": m_nomod,
            "ERankEq_Full": m_full,
        },
        "convergence": {
            "J_star": J_star,
            "K_cons": res_full.K_cons,
            "D0_ub": res_full.D0_ub,
            "eta": res_full.eta,
            "backtracking": {
                "iters": res_full.iterations,
                "status": res_full.status,
                "J_subopt": [max(j - J_star, 1e-16) for j in res_full.history["J"]],
                "r_kkt": res_full.history["r_kkt"],
                "gamma": res_full.history["gamma"],
            },
            "fixed_gamma_min": {
                "iters": res_fixed.iterations,
                "status": res_fixed.status,
                "J_subopt": [max(j - J_star, 1e-16) for j in res_fixed.history["J"]],
                "r_kkt": res_fixed.history["r_kkt"],
            },
        },
        "consistency": {
            "delta_spec_persample": delta_spec_persample,
            "delta_spec_fp32": delta_spec_fp32,
            "delta_spec_fp64": delta_spec_fp64,
        },
        "counterexample_100_1": ce_sweep,
    }

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "synthetic_verification.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved synthetic verification results to {out_path}")
    print(json.dumps(out["table2_manifold"], indent=2))
    print("Consistency:", out["consistency"])
    return out


if __name__ == "__main__":
    run_all()
