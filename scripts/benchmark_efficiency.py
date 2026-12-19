"""Sec. 5.5: Offline calibration overhead and inference efficiency benchmark (Table 7)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder


@torch.no_grad()
def benchmark_inference(adapter, sample_batch: Dict[str, Any], gen_tokens: int = 64, runs: int = 5) -> Dict[str, float]:
    skip_keys = ("labels", "meta", "image_flags") if adapter.model_key == "internvl2_8b" else ("labels", "meta")
    inputs = {
        k: (v.to(adapter.device) if isinstance(v, torch.Tensor) else v)
        for k, v in sample_batch.items()
        if k not in skip_keys
    }
    # Warmup
    _ = adapter.model.generate(**inputs, max_new_tokens=4, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ttfts, decodes = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = adapter.model.generate(**inputs, max_new_tokens=1, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        ttfts.append((t1 - t0) * 1000.0)

        t2 = time.perf_counter()
        _ = adapter.model.generate(**inputs, max_new_tokens=gen_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        decodes.append(gen_tokens / max(t3 - t2, 1e-6))

    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    return {
        "ttft_ms": sum(ttfts) / len(ttfts),
        "decode_tok_s": sum(decodes) / len(decodes),
        "serving_mem_gb": peak_gb,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--num_calib", type=int, default=128)
    args = ap.parse_args()

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_p = res_dir / "efficiency.json"
    results: Dict[str, Any] = {}
    if out_p.exists():
        with open(out_p) as f:
            results = json.load(f)

    for m in args.models:
        if m in results:
            continue
        adapter = load_lvlm(m)
        calib_batches = load_calibration_batches(adapter, "ChartQA128", num_samples=args.num_calib, seed=42)
        cached = _collect_layer_inputs_and_grads(adapter, calib_batches, need_grads=True)
        qcfg = QuantConfig.w4a8()

        # Baseline QIG
        d_qig = quantize_lvlm_decoder(adapter, calib_batches, qcfg, backend="cwe", weighting="qig", cached_calib=cached)
        inf_base = benchmark_inference(adapter, calib_batches[0])

        # ERank-Eq
        ecfg = ERankEqConfig(a_bits=8, lambda_mod=0.25, alpha_w4a8=0.15)
        d_ours = quantize_lvlm_decoder(
            adapter, calib_batches, qcfg, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached
        )
        inf_ours = benchmark_inference(adapter, calib_batches[0])

        qig_min = d_qig["total_time_s"] / 60.0
        extra_s = d_ours["erank_extra_time_s"]
        extra_pct = 100.0 * extra_s / max(d_qig["total_time_s"], 1e-6)

        results[m] = {
            "qig_total_calib_min": qig_min,
            "erank_extra_time_s": extra_s,
            "erank_extra_time_pct": extra_pct,
            "peak_extra_mem_d_mb": d_ours["peak_extra_mem_d_mb"],
            "peak_extra_mem_dff_gb": d_ours["peak_extra_mem_dff_gb"],
            "infer_base": inf_base,
            "infer_ours": inf_ours,
        }
        with open(out_p, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
