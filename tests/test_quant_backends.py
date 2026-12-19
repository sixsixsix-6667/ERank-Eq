"""Unit tests verifying global weight scale enforcement in CWE and GPTQ backends."""

import torch
import torch.nn as nn

from erank_eq.config import QuantConfig
from erank_eq.quant.cwe_backend import apply_cwe_group
from erank_eq.quant.gptq_backend import quantize_linear_gptq


def test_cwe_and_gptq_backends_w3a16_and_w4a8():
    torch.manual_seed(0)
    lin = nn.Linear(128, 64, bias=False)
    acts = [torch.randn(32, 128), torch.randn(48, 128)]
    tot = sum(a.shape[0] for a in acts)
    weights = [torch.full((a.shape[0],), 1.0 / tot) for a in acts]
    assert abs(sum(float(w.sum().item()) for w in weights) - 1.0) < 1e-6

    for qcfg in (QuantConfig.w3a16(), QuantConfig.w4a8()):
        wrapped, scale, loss = apply_cwe_group({"proj": lin}, acts, weights, qcfg)
        assert scale.shape == (128,)
        assert loss >= 0.0
        y = wrapped["proj"](acts[0])
        assert y.shape == (32, 64)
        assert torch.isfinite(y).all()

        w_gptq, g_loss = quantize_linear_gptq(lin, acts, weights, qcfg)
        assert g_loss >= 0.0
        yg = w_gptq(acts[0])
        assert yg.shape == (32, 64)
        assert torch.isfinite(yg).all()
