"""Unit tests verifying Theorems 1-4, Lemma 1, and Proposition 1 of ERank-Eq."""

import math
import torch

from erank_eq.config import ERankEqConfig
from erank_eq.inverse_map import per_sample_inverse_mapping
from erank_eq.solver import solve_erank_eq
from erank_eq.spectral_metrics import (
    compute_global_spectral_density,
    compute_spectral_consistency_error,
    compute_three_way_decomposition,
)


def _make_toy_multimodal(seed: int = 0, N: int = 4, d: int = 64):
    g = torch.Generator().manual_seed(seed)
    acts, v_masks, t_masks, qig = [], [], [], []
    for b in range(N):
        T = 40 + 10 * b
        x = torch.randn(T, d, generator=g, dtype=torch.float64)
        # Make first 20 tokens collinear visual background
        u = torch.randn(1, d, generator=g, dtype=torch.float64)
        x[:20] = u + 0.05 * torch.randn(20, d, generator=g, dtype=torch.float64)
        vm = torch.zeros(T, dtype=torch.bool)
        vm[:25] = True
        tm = ~vm
        s = torch.rand(T, generator=g, dtype=torch.float64) + 0.2
        acts.append(x)
        v_masks.append(vm)
        t_masks.append(tm)
        qig.append(s)
    return acts, v_masks, t_masks, qig


def test_theorem1_three_way_decomposition():
    acts, vm, tm, qig = _make_toy_multimodal()
    cfg = ERankEqConfig(dtype="float64", lambda_mod=0.25, beta=(0.5, 0.5))
    res = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg)
    assert res.status == "CONVERGED"
    decomp = compute_three_way_decomposition(
        res.part.x_hat, res.pi, res.part.omega, res.part.v_mask_act, res.part.t_mask_act
    )
    rho = compute_global_spectral_density(res.part.x_hat, res.pi, res.part.omega)
    tr_direct = float(torch.sum(rho * rho).item())
    assert abs(decomp["tr_rho2"] - tr_direct) < 1e-12
    assert abs((decomp["C_VV"] + decomp["C_TT"] + 2.0 * decomp["C_VT"]) - tr_direct) < 1e-12


def test_theorem2_and_lemma1_monotonic_descent_and_interior_opt():
    acts, vm, tm, qig = _make_toy_multimodal(seed=7)
    cfg = ERankEqConfig(dtype="float64", lambda_mod=0.25, beta=(0.5, 0.5))
    res = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg, record_history=True)
    assert res.status == "CONVERGED"
    assert res.final_r_kkt < cfg.eps_KKT
    # Strict interior optimality
    for pi_b in res.pi:
        assert float(pi_b.min().item()) > 0.0
        assert abs(float(pi_b.sum().item()) - 1.0) < 1e-12
    # Monotonic descent
    J_hist = res.history["J"]
    for i in range(len(J_hist) - 1):
        assert J_hist[i + 1] <= J_hist[i] + 1e-12


def test_theorem4_global_spectral_consistency():
    acts, vm, tm, qig = _make_toy_multimodal(seed=42)
    # Scale sequences differently to create heterogeneous D_b
    for b in range(len(acts)):
        acts[b] = acts[b] * (2.5 ** b)
    cfg = ERankEqConfig(dtype="float64", lambda_mod=0.25, beta=(0.5, 0.5))
    res = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg)
    assert abs(sum(float(w.sum().item()) for w in res.weights) - 1.0) < 1e-12
    assert res.delta_spec < 1e-13
    # Per-sample inverse mapping should exhibit non-negligible drift
    w_persample = per_sample_inverse_mapping(res.part, res.pi)
    drift = compute_spectral_consistency_error(acts, w_persample, res.rho)
    assert drift > 1e-3


def test_proposition1_conditional_rotation_invariance():
    acts, vm, tm, qig = _make_toy_multimodal(seed=99)
    d = acts[0].shape[-1]
    g = torch.Generator().manual_seed(123)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    acts_rot = [x @ Q for x in acts]

    # W3A16 (alpha=0): strictly rotation invariant
    cfg_w3 = ERankEqConfig(dtype="float64", a_bits=16, alpha_w3a16=0.0, lambda_mod=0.25, beta=(0.5, 0.5))
    res1 = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_w3)
    res2 = solve_erank_eq(acts_rot, vm, tm, qig_scores=qig, cfg=cfg_w3)
    for w1, w2 in zip(res1.weights, res2.weights):
        assert float(torch.max(torch.abs(w1 - w2)).item()) < 1e-10

    # W4A8 (alpha>0): coordinate-adaptive (NOT rotation invariant)
    cfg_w4 = ERankEqConfig(dtype="float64", a_bits=8, alpha_w4a8=0.5, lambda_mod=0.25, beta=(0.5, 0.5))
    res3 = solve_erank_eq(acts, vm, tm, qig_scores=qig, cfg=cfg_w4)
    res4 = solve_erank_eq(acts_rot, vm, tm, qig_scores=qig, cfg=cfg_w4)
    max_diff = max(float(torch.max(torch.abs(w3 - w4)).item()) for w3, w4 in zip(res3.weights, res4.weights))
    assert max_diff > 1e-5


def test_100_to_1_orthogonal_counterexample():
    d = 128
    I = torch.eye(d, dtype=torch.float64)
    x = I[:101]  # 100 visual + 1 textual, mutually orthogonal
    vm = torch.zeros(101, dtype=torch.bool)
    vm[:100] = True
    tm = ~vm
    cfg0 = ERankEqConfig(dtype="float64", lambda_mod=0.0, beta=(0.5, 0.5), eta_0=0.25)
    res0 = solve_erank_eq([x], [vm], [tm], cfg=cfg0)
    phi_v0 = float(res0.pi[0][vm].sum().item())
    assert abs(phi_v0 - 100.0 / 101.0) < 1e-3

    cfg1 = ERankEqConfig(dtype="float64", lambda_mod=5.0, beta=(0.5, 0.5), eta_0=0.25)
    res1 = solve_erank_eq([x], [vm], [tm], cfg=cfg1)
    phi_v1 = float(res1.pi[0][vm].sum().item())
    assert phi_v1 < 0.60
