"""Sec. 5.3: Main zero-shot evaluation on GPTQ backend with 3-seed variance (Table 4)."""

import argparse
import json
import statistics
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


def run_gptq_for_model(
    model_key: str,
    seeds: List[int] = (42, 123, 2026),
    num_calib: int = 128,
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

    for seed in seeds:
        s_key = f"seed_{seed}"
        results.setdefault(s_key, {})
        calib_batches = load_calibration_batches(adapter, "ChartQA128", num_samples=num_calib, seed=seed)
        cached_calib = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True, cache_tag=f"ChartQA128_s{seed}")

        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            results[s_key].setdefault(reg_name, {})
            for m_name, weighting in [("Uniform", "uniform"), ("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                if m_name in results[s_key][reg_name]:
                    continue
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=lambda_mod, alpha_w4a8=alpha_w4a8)
                diag = quantize_lvlm_decoder(
                    adapter, calib_batches, qcfg, backend="gptq", weighting=weighting, ecfg=ecfg, cached_calib=cached_calib
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval_samples)
                results[s_key][reg_name][m_name] = {"scores": scores, "group_stats": diag.get("group_stats", [])}
                if out_path:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, "w") as f:
                        json.dump(results, f, indent=2)

    # Aggregate 3-seed Avg-7 mean +/- std
    summary: Dict[str, Any] = {}
    for reg_name in ("W3A16", "W4A8"):
        summary[reg_name] = {}
        for m_name in ("Uniform", "QIG", "ERank-Eq"):
            avg7s = [results[f"seed_{s}"][reg_name][m_name]["scores"]["Avg-7"] for s in seeds]
            summary[reg_name][m_name] = {
                "seed0_scores": results[f"seed_{seeds[0]}"][reg_name][m_name]["scores"],
                "avg7_mean": statistics.mean(avg7s),
                "avg7_std": statistics.stdev(avg7s) if len(avg7s) > 1 else 0.0,
            }
    results["summary"] = summary
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        run_gptq_for_model(
            m,
            seeds=args.seeds,
            num_calib=args.num_calib,
            max_eval_samples=args.max_eval_samples,
            out_path=res_dir / f"main_gptq_{m}.json",
        )


if __name__ == "__main__":
    main()
