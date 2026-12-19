"""Sec. 5.5: Component ablation (Table 6) and hyperparameter sensitivity sweeps (Fig. 3)."""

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


def run_ablations(
    model_key: str = "qwen2_vl_7b",
    num_calib: int = 128,
    seed: int = 42,
    max_eval_samples: int = None,
    out_path: Path = None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {"table6": {}, "sensitivity": {"lambda_mod": [], "eta_0": [], "omega_mode": {}}}
    if out_path is not None and out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    adapter = load_lvlm(model_key)
    calib_batches = load_calibration_batches(adapter, "ChartQA128", num_samples=num_calib, seed=seed)
    cached_calib = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True)

    # 1. Table 6: 6-variant component ablation
    variants = [
        ("1_Uniform", "uniform"),
        ("2_PriorOnly", "prior_only"),
        ("3_ERankOnly", "erank_only"),
        ("4_ERank_TaskKL", "erank_no_mod"),
        ("5_Full_PerSampleInv", "erank_persample"),
        ("6_Full_GlobalInv", "erank_eq"),
    ]
    for v_name, weighting in variants:
        if v_name in results["table6"]:
            continue
        row: Dict[str, Any] = {}
        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
            diag = quantize_lvlm_decoder(
                adapter, calib_batches, qcfg, backend="cwe", weighting=weighting, ecfg=ecfg, cached_calib=cached_calib
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
            dspecs = [s["delta_spec"] for s in diag["group_stats"] if "delta_spec" in s]
            row[reg_name] = {
                "Avg-5": scores["Avg-5"],
                "Avg-7": scores["Avg-7"],
                "max_delta_spec": max(dspecs) if dspecs else 0.0,
            }
        results["table6"][v_name] = row
        if out_path:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # 2. Sensitivity sweep: lambda_mod in {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}
    if not results["sensitivity"]["lambda_mod"]:
        qcfg = QuantConfig.w3a16()
        for lam in [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]:
            ecfg = ERankEqConfig(a_bits=16, lambda_mod=lam, eta_0=0.25)
            diag = quantize_lvlm_decoder(
                adapter, calib_batches, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached_calib
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
            qkv = [s for s in diag["group_stats"] if s.get("group") == "attn_qkv"]
            results["sensitivity"]["lambda_mod"].append(
                {
                    "lambda_mod": lam,
                    "Avg-7": scores["Avg-7"],
                    "mean_R2": statistics.mean([s.get("R2", 0.0) for s in qkv]),
                    "mean_Phi_V_pct": 100.0 * statistics.mean([s.get("Phi_V", 0.0) for s in qkv]),
                }
            )
        if out_path:
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # 3. Sensitivity sweep: eta_0 in {0.05, 0.1, 0.25, 0.5, 1.0}
    if not results["sensitivity"]["eta_0"]:
        qcfg = QuantConfig.w3a16()
        for eta0 in [0.05, 0.1, 0.25, 0.5, 1.0]:
            ecfg = ERankEqConfig(a_bits=16, lambda_mod=0.25, eta_0=eta0)
            diag = quantize_lvlm_decoder(
                adapter, calib_batches, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached_calib
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
            iters = [s.get("iterations", 0) for s in diag["group_stats"]]
            results["sensitivity"]["eta_0"].append(
                {
                    "eta_0": eta0,
                    "Avg-7": scores["Avg-7"],
                    "mean_iters": statistics.mean(iters) if iters else 0.0,
                }
            )
        if out_path:
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # 4. Sample importance omega_b ablation
    if not results["sensitivity"]["omega_mode"]:
        for mode in ("equal", "token", "sensitivity"):
            results["sensitivity"]["omega_mode"][mode] = {}
            for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, omega_mode=mode)
                quantize_lvlm_decoder(
                    adapter, calib_batches, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached_calib
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
                results["sensitivity"]["omega_mode"][mode][reg_name] = scores["Avg-7"]
        if out_path:
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_vl_7b")
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    args = ap.parse_args()

    out_p = ROOT / "results" / f"ablations_{args.model}.json"
    run_ablations(args.model, num_calib=args.num_calib, max_eval_samples=args.max_eval_samples, out_path=out_p)


if __name__ == "__main__":
    main()
