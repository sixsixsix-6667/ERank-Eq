"""Configuration dataclasses matching Table 10 of the ERank-Eq manuscript."""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple


@dataclass
class ERankEqConfig:
    # Stage 1: Active-Set Partition (Sec. 3.2 & 4.1)
    tau_0: float = 1e-2
    c_eps: float = 1e2
    eps_drop: float = 1e-2
    min_tau_0: float = 1e-8

    # Stage 2A: Task-Anchored Prior (Sec. 4.2)
    eps_p: float = 1e-8
    kappa: float = 0.25
    delta: float = 0.05
    c_max: float = 4.0
    a_bits: int = 16  # 16 for W3A16 (alpha=0), 8 for W4A8 (alpha>0)
    alpha_w3a16: float = 0.0
    alpha_w4a8: float = 0.15

    # Stage 2B & 3: Variational Solver (Sec. 4.3 & 4.4)
    eta_0: float = 0.25
    lambda_mod: float = 0.25
    beta: Optional[Tuple[float, float]] = None  # If None, calibrated from QIG sensitivity
    omega_mode: Literal["equal", "token", "sensitivity"] = "equal"
    backtrack_shrink: float = 0.5
    backtrack_grow: float = 1.25
    gamma_cap: float = 10.0
    eps_J: float = 1e-5
    eps_KKT: float = 1e-3
    eps_D: float = 1e-4
    K_max: int = 100
    fixed_step_only: bool = False  # For synthetic fixed-gamma_min vs backtracking comparison
    energy_exponent: float = 1.0  # gamma in w_act = omega * pi / e^gamma (1.0 = exact Thm. 4)

    # Numerical precision
    dtype: str = "float32"  # "float32" or "float64"

    @property
    def alpha(self) -> float:
        return self.alpha_w3a16 if self.a_bits >= 16 else self.alpha_w4a8


@dataclass
class QuantConfig:
    w_bits: int = 3
    a_bits: int = 16
    group_size: int = 128
    sym: bool = False
    gptq_lambda_0: float = 0.01
    cwe_grid_size: int = 20

    @classmethod
    def w3a16(cls) -> "QuantConfig":
        return cls(w_bits=3, a_bits=16, group_size=128, sym=False)

    @classmethod
    def w4a8(cls) -> "QuantConfig":
        return cls(w_bits=4, a_bits=8, group_size=-1, sym=True)
