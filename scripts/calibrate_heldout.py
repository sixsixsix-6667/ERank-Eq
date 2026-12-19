"""Held-out calibration split selection for alpha(8) and lambda_mod (Table 10)."""

import argparse
import json
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_vl_7b")
    ap.add_argument("--num_calib", type=int, default=64)
    args = ap.parse_args()

    adapter = load_lvlm(args.model)
    calib = load_calibration_batches(adapter, "ChartQA128", num_samples=args.num_calib, seed=999)
    cached = _collect_layer_inputs_and_grads(adapter, calib, need_grads=True)

    # Grid search lambda_mod and alpha(8) by minimizing held-out W4A8 reconstruction loss
    best = {"lambda_mod": 0.25, "alpha_w4a8": 0.15, "loss": float("inf")}
    records = []
    qcfg = QuantConfig.w4a8()
    for lam in (0.1, 0.25, 0.5):
        for alpha8 in (0.05, 0.15, 0.30):
            ecfg = ERankEqConfig(a_bits=8, lambda_mod=lam, alpha_w4a8=alpha8)
            diag = quantize_lvlm_decoder(
                adapter, calib, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached
            )
            tot_loss = sum(s.get("quant_loss", 0.0) for s in diag["group_stats"])
            records.append({"lambda_mod": lam, "alpha_w4a8": alpha8, "loss": tot_loss})
            if tot_loss < best["loss"]:
                best = {"lambda_mod": lam, "alpha_w4a8": alpha8, "loss": tot_loss}

    out_p = ROOT / "results" / "heldout_calibration.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump({"best": best, "records": records}, f, indent=2)
    print("Held-out calibration best:", best)


if __name__ == "__main__":
    main()
