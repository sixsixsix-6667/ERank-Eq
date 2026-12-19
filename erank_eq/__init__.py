"""ERank-Eq: Convex Effective-Rank and Modality-Regularized Calibration Weight Optimization."""

from .config import ERankEqConfig, QuantConfig
from .active_partition import ActivePartitionResult, partition_active_tokens
from .prior import construct_task_prior
from .solver import SolverResult, solve_erank_eq
from .inverse_map import global_inverse_mapping, per_sample_inverse_mapping
from .spectral_metrics import (
    compute_global_spectral_density,
    compute_modality_shares,
    compute_three_way_decomposition,
    compute_modality_diagnostics,
    compute_spectral_consistency_error,
)

__all__ = [
    "ERankEqConfig",
    "QuantConfig",
    "ActivePartitionResult",
    "partition_active_tokens",
    "construct_task_prior",
    "SolverResult",
    "solve_erank_eq",
    "global_inverse_mapping",
    "per_sample_inverse_mapping",
    "compute_global_spectral_density",
    "compute_modality_shares",
    "compute_three_way_decomposition",
    "compute_modality_diagnostics",
    "compute_spectral_consistency_error",
]
