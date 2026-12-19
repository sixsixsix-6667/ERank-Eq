"""Baseline multimodal attribution modules: MBQ (CVPR 2025) and QIG (CVPR 2026)."""

from .mbq import compute_mbq_weights
from .qig import compute_qig_scores, normalize_qig_weights

__all__ = ["compute_mbq_weights", "compute_qig_scores", "normalize_qig_weights"]
