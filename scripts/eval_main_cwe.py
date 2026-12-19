"""Sec. 5.3: Main zero-shot evaluation on CWE / AWQ / SmoothQuant backend (Table 3)."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.benchmarks import evaluate_all_benchmarks
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder


def run_cwe_for_model(
    model_key: str,
    calib_dataset: str = "ChartQA128",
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
    calib_batches = load_calibration_batches(adapter, calib_dataset, num_samples=num_calib, seed=seed)
    cached_calib = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True)

    # 1. FP16 / BF16 baseline
    if "FP16" not in results:
        adapter.restore_fp_decoder()
        adapter.dispatch_for_inference()
        results["FP16"] = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # 2. W3A16 and W4A8
    regimes = [
        ("W3A16", QuantConfig.w3a16(), [("RTN", "rtn", "none"), ("AWQ", "cwe", "uniform"), ("MBQ", "cwe", "mbq"), ("QIG", "cwe", "qig"), ("ERank-Eq", "cwe", "erank_eq")]),
        ("W4A8", QuantConfig.w4a8(), [("RTN", "rtn", "none"), ("SmoothQuant", "cwe", "uniform"), ("MBQ", "cwe", "mbq"), ("QIG", "cwe", "qig"), ("ERank-Eq", "cwe", "erank_eq")]),
    ]

    for reg_name, qcfg, methods in regimes:
        results.setdefault(reg_name, {})
        for m_name, backend, weighting in methods:
            if m_name in results[reg_name]:
                continue
            ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=lambda_mod, alpha_w4a8=alpha_w4a8)
            diag = quantize_lvlm_decoder(
                adapter, calib_batches, qcfg, backend=backend, weighting=weighting, ecfg=ecfg, cached_calib=cached_calib
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
            results[reg_name][m_name] = {
                "scores": scores,
                "calib_time_s": diag.get("total_time_s", 0.0),
                "erank_extra_time_s": diag.get("erank_extra_time_s", 0.0),
                "peak_extra_mem_d_mb": diag.get("peak_extra_mem_d_mb", 0.0),
                "peak_extra_mem_dff_gb": diag.get("peak_extra_mem_dff_gb", 0.0),
                "group_stats": diag.get("group_stats", []),
            }
            if out_path:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "w") as f:
                    json.dump(results, f, indent=2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    ap.add_argument("--lambda_mod", type=float, default=0.25)
    ap.add_argument("--alpha_w4a8", type=float, default=0.15)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        out_p = res_dir / f"main_cwe_{m}.json"
        run_cwe_for_model(
            m,
            num_calib=args.num_calib,
            seed=args.seed,
            max_eval_samples=args.max_eval_samples,
            lambda_mod=args.lambda_mod,
            alpha_w4a8=args.alpha_w4a8,
            out_path=out_p,
        )


if __name__ == "__main__":
    main()
