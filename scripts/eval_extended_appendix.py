"""App. B.3: Extended 3-seed CWE variance and InternVL2-8B / LLaVA-OV-7B cross-calibration (Table 9)."""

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_p = res_dir / "extended_appendix.json"
    results: Dict[str, Any] = {}
    if out_p.exists():
        with open(out_p) as f:
            results = json.load(f)

    for m in args.models:
        results.setdefault(m, {"cwe_3seed": {}, "cross_calib": {}})
        adapter = load_lvlm(m)

        # 3-seed ChartQA128 CWE variance for QIG and ERank-Eq
        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            if reg_name not in results[m]["cwe_3seed"]:
                qig_scores, ours_scores = [], []
                for seed in args.seeds:
                    cb = load_calibration_batches(adapter, "ChartQA128", num_samples=args.num_calib, seed=seed)
                    cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True)
                    quantize_lvlm_decoder(adapter, cb, qcfg, backend="cwe", weighting="qig", cached_calib=cached)
                    qig_scores.append(evaluate_all_benchmarks(adapter, max_samples=args.max_eval_samples)["Avg-7"])
                    ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
                    quantize_lvlm_decoder(adapter, cb, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached)
                    ours_scores.append(evaluate_all_benchmarks(adapter, max_samples=args.max_eval_samples)["Avg-7"])
                results[m]["cwe_3seed"][reg_name] = {
                    "QIG_mean": statistics.mean(qig_scores),
                    "QIG_std": statistics.stdev(qig_scores) if len(qig_scores) > 1 else 0.0,
                    "ERankEq_mean": statistics.mean(ours_scores),
                    "ERankEq_std": statistics.stdev(ours_scores) if len(ours_scores) > 1 else 0.0,
                }
                with open(out_p, "w") as f:
                    json.dump(results, f, indent=2)

        # Cross-calibration (COCO128, Mixed128) for InternVL2-8B and LLaVA-OV-7B
        if m != "qwen2_vl_7b":
            for ds_name in ("COCO128", "Mixed128"):
                results[m]["cross_calib"].setdefault(ds_name, {})
                cb = load_calibration_batches(adapter, ds_name, num_samples=args.num_calib, seed=42)
                cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True)
                for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
                    if reg_name in results[m]["cross_calib"][ds_name]:
                        continue
                    row = {}
                    for m_name, w in [("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                        ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
                        diag = quantize_lvlm_decoder(adapter, cb, qcfg, backend="cwe", weighting=w, ecfg=ecfg, cached_calib=cached)
                        sc = evaluate_all_benchmarks(adapter, max_samples=args.max_eval_samples)
                        qkv = [s for s in diag["group_stats"] if s.get("group") == "attn_qkv"]
                        row[m_name] = {
                            "Avg-7": sc["Avg-7"],
                            "mean_R2_V": statistics.mean([s.get("R2_V", 0.0) for s in qkv]) if qkv else 0.0,
                        }
                    results[m]["cross_calib"][ds_name][reg_name] = row
                    with open(out_p, "w") as f:
                        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
