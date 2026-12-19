"""Sec. 5.4: Cross-calibration distribution robustness (Table 5: ChartQA128, COCO128, Mixed128)."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.benchmarks import evaluate_all_benchmarks
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder


def run_cross_calib(
    model_key: str = "qwen2_vl_7b",
    num_calib: int = 128,
    seed: int = 42,
    max_eval_samples: int = None,
    lambda_mod: float = 0.25,
    alpha_w4a8: float = 0.15,
    out_path: Path = None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    if out_path is not None and out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    adapter = load_lvlm(model_key)

    for ds_name in ("ChartQA128", "COCO128", "Mixed128"):
        results.setdefault(ds_name, {})
        calib_batches = load_calibration_batches(adapter, ds_name, num_samples=num_calib, seed=seed)
        cached_calib = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True, cache_tag=f"{ds_name}_s{seed}")

        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            results[ds_name].setdefault(reg_name, {})
            for m_name, weighting in [("MBQ", "mbq"), ("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                if m_name in results[ds_name][reg_name]:
                    continue
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=lambda_mod, alpha_w4a8=alpha_w4a8)
                diag = quantize_lvlm_decoder(
                    adapter, calib_batches, qcfg, backend="cwe", weighting=weighting, ecfg=ecfg, cached_calib=cached_calib
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
                qkv_stats = [s for s in diag["group_stats"] if s.get("group") == "attn_qkv"]
                mean_r2_v = statistics.mean([s.get("R2_V", 0.0) for s in qkv_stats]) if qkv_stats else 0.0
                mean_phi_v = 100.0 * statistics.mean([s.get("Phi_V", 0.0) for s in qkv_stats]) if qkv_stats else 0.0

                results[ds_name][reg_name][m_name] = {
                    "scores": scores,
                    "mean_R2_V": mean_r2_v,
                    "mean_Phi_V_pct": mean_phi_v,
                }
                if out_path:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_vl_7b")
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    args = ap.parse_args()

    out_p = ROOT / "results" / f"cross_calib_{args.model}.json"
    run_cross_calib(args.model, num_calib=args.num_calib, max_eval_samples=args.max_eval_samples, out_path=out_p)


if __name__ == "__main__":
    main()
