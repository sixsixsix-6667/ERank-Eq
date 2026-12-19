"""App. B.1: Per-layer evolution of R2^(V), R2^(T), rho_cross, and Phi_V (Fig. app_layer_curves)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--num_calib", type=int, default=128)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_p = res_dir / "layer_diagnostics.json"
    results: Dict[str, Any] = {}
    if out_p.exists():
        with open(out_p) as f:
            results = json.load(f)

    qcfg = QuantConfig.w3a16()
    ecfg = ERankEqConfig(a_bits=16, lambda_mod=0.25)

    for m in args.models:
        if m in results:
            continue
        adapter = load_lvlm(m)
        calib_batches = load_calibration_batches(adapter, "ChartQA128", num_samples=args.num_calib, seed=42)
        cached = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True)
        results[m] = {}
        for w_name in ("uniform", "qig", "erank_eq"):
            diag = quantize_lvlm_decoder(
                adapter, calib_batches, qcfg, backend="cwe", weighting=w_name, ecfg=ecfg, cached_calib=cached
            )
            qkv_layers = [s for s in diag["group_stats"] if s.get("group") == "attn_qkv"]
            results[m][w_name] = [
                {
                    "layer": s["layer"] + 1,
                    "R2_V": s.get("R2_V", 0.0),
                    "R2_T": s.get("R2_T", 0.0),
                    "rho_cross": s.get("rho_cross", 0.0),
                    "Phi_V_pct": 100.0 * s.get("Phi_V", 0.0),
                }
                for s in qkv_layers
            ]
        with open(out_p, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
