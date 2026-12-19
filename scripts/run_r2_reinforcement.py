"""Targeted Round-2 Reinforcement Experiments (X02-01, X02-02, X02-03).

1. X02-01: Expanded 150-question/benchmark evaluation (1,050 questions/checkpoint)
   on Qwen2-VL-7B W4A8 CWE (SmoothQuant, QIG, ERank-Eq) with per-question scores,
   10,000-resample paired bootstrap 95% CIs, and paired permutation p-values.
2. X02-02: GPTQ inverse-energy exponent ablation gamma in {0.0, 0.5, 1.0}
   on Qwen2-VL-7B (W3A16 & W4A8, ChartQA128 seed=42).
3. X02-03: Same-kernel W4A8 inference benchmark (QIG W4A8 vs ERank-Eq W4A8
   using identical QuantLinearWrapper and min_new_tokens=max_new_tokens=64,
   3 warmups + 5 synchronized timed runs taking median) on Qwen2-VL-7B & LLaVA-OV-7B.
"""

import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.benchmarks import BENCHMARK_NAMES, evaluate_all_benchmarks, evaluate_all_benchmarks_detailed
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder

RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def paired_stats(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 2026) -> Dict[str, float]:
    """Compute mean diff (a - b in %), paired bootstrap 95% CI, and two-sided paired sign-flip p-value."""
    assert len(a) == len(b) and len(a) > 0
    rng = random.Random(seed)
    n = len(a)
    diffs = [100.0 * (x - y) for x, y in zip(a, b)]
    obs = sum(diffs) / n

    boot_means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    ci_hi = boot_means[int(0.975 * n_boot)]

    # Paired sign-flip permutation test (two-sided)
    ge = 0
    abs_obs = abs(obs)
    for _ in range(n_boot):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= abs_obs - 1e-12:
            ge += 1
    p_val = (ge + 1.0) / (n_boot + 1.0)
    return {
        "n": n,
        "diff_mean": obs,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "p_value": p_val,
    }


@torch.no_grad()
def benchmark_same_kernel_median(
    adapter,
    sample_batch: Dict[str, Any],
    gen_tokens: int = 64,
    warmups: int = 3,
    runs: int = 5,
) -> Dict[str, float]:
    """Fixed-length (min_new_tokens=max_new_tokens=64) 3-warmup + 5-run median benchmark."""
    skip_keys = ("labels", "meta", "image_flags") if adapter.model_key == "internvl2_8b" else ("labels", "meta")
    inputs = {
        k: (v.to(adapter.device) if isinstance(v, torch.Tensor) else v)
        for k, v in sample_batch.items()
        if k not in skip_keys
    }
    for _ in range(warmups):
        _ = adapter.model.generate(**inputs, min_new_tokens=8, max_new_tokens=8, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ttfts, decodes = [], []
    for _ in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = adapter.model.generate(**inputs, min_new_tokens=1, max_new_tokens=1, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        ttft_s = t1 - t0
        ttfts.append(ttft_s * 1000.0)

        t2 = time.perf_counter()
        out = adapter.model.generate(**inputs, min_new_tokens=gen_tokens, max_new_tokens=gen_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        actual_gen = int(out.shape[1] - inputs["input_ids"].shape[1]) if "input_ids" in inputs else gen_tokens
        dec_time = max((t3 - t2) - ttft_s, 1e-6)
        decodes.append(max(actual_gen - 1, 1) / dec_time)

    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    return {
        "ttft_ms_median": statistics.median(ttfts),
        "decode_tok_s_median": statistics.median(decodes),
        "serving_mem_gb": peak_gb,
        "ttft_ms_runs": ttfts,
        "decode_tok_s_runs": decodes,
    }


def run_all() -> None:
    print("=== Loading qwen2_vl_7b for Round-2 Reinforcement ===", flush=True)
    adapter = load_lvlm("qwen2_vl_7b")
    cb = load_calibration_batches(adapter, "ChartQA128", num_samples=32, seed=42)
    cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True, cache_tag="ChartQA128_s42_r2")

    # ------------------------------------------------------------------
    # 1. X02-01 (Qwen2-VL-7B W4A8 CWE): Expanded 150-sample/benchmark (1,050 Qs) + Paired Stats FIRST!
    # ------------------------------------------------------------------
    exp_path = RES_DIR / "r2_expanded_eval_qwen2_vl_7b.json"
    exp_res = json.loads(exp_path.read_text()) if exp_path.exists() else {"max_samples_per_bench": 150, "methods": {}}
    qcfg_w4a8 = QuantConfig.w4a8()
    for m_name, weighting in [("SmoothQuant", "uniform"), ("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
        if m_name in exp_res["methods"]:
            continue
        print(f"[X02-01] Qwen2-VL-7B W4A8 CWE 150/bench ({m_name})...", flush=True)
        ecfg = ERankEqConfig(a_bits=8, lambda_mod=0.25, alpha_w4a8=0.15)
        quantize_lvlm_decoder(adapter, cb, qcfg_w4a8, backend="cwe", weighting=weighting, ecfg=ecfg, cached_calib=cached)
        det = evaluate_all_benchmarks_detailed(adapter, max_samples=150)
        exp_res["methods"][m_name] = det
        exp_path.write_text(json.dumps(exp_res, indent=2))
        print(f"  -> 150/bench Avg-5={det['scores']['Avg-5']:.2f} Avg-7={det['scores']['Avg-7']:.2f}", flush=True)

    # Compute paired bootstrap 95% CIs & permutation p-values
    if all(m in exp_res["methods"] for m in ("SmoothQuant", "QIG", "ERank-Eq")):
        stats_out = {}
        for base_name in ("SmoothQuant", "QIG"):
            per_b = {}
            pooled_erank, pooled_base = [], []
            for b in BENCHMARK_NAMES:
                a_list = exp_res["methods"]["ERank-Eq"]["per_sample"][b]
                b_list = exp_res["methods"][base_name]["per_sample"][b]
                per_b[b] = paired_stats(a_list, b_list)
                pooled_erank.extend(a_list)
                pooled_base.extend(b_list)
            stats_out[f"ERank-Eq_vs_{base_name}"] = {
                "pooled_all_7": paired_stats(pooled_erank, pooled_base),
                "per_benchmark": per_b,
            }
        exp_res["paired_statistics"] = stats_out
        exp_path.write_text(json.dumps(exp_res, indent=2))
        print("[X02-01] Paired stats saved:", json.dumps({k: v["pooled_all_7"] for k, v in stats_out.items()}, indent=2), flush=True)

    # ------------------------------------------------------------------
    # 2. X02-02 (Qwen2-VL-7B): GPTQ inverse-energy exponent gamma in {0.0, 0.5, 1.0}
    # ------------------------------------------------------------------
    eff_path = RES_DIR / "r2_efficiency_median.json"
    eff_res = json.loads(eff_path.read_text()) if eff_path.exists() else {}
    gam_path = RES_DIR / "r2_gptq_gamma_qwen2_vl_7b.json"
    gam_res = json.loads(gam_path.read_text()) if gam_path.exists() else {}
    for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
        gam_res.setdefault(reg_name, {})
        for gamma in (0.0, 0.5, 1.0):
            g_key = f"gamma_{gamma:.1f}"
            if g_key in gam_res[reg_name]:
                continue
            print(f"[X02-02] Qwen2-VL-7B GPTQ {reg_name} {g_key}...", flush=True)
            ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15, energy_exponent=gamma)
            diag = quantize_lvlm_decoder(
                adapter, cb, qcfg, backend="gptq", weighting="erank_eq", ecfg=ecfg, cached_calib=cached
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=30)
            gstats = diag.get("group_stats", [])
            mean_r2 = statistics.mean(s["R2"] for s in gstats if "R2" in s) if gstats else 0.0
            max_dspec = max((s.get("delta_spec", 0.0) for s in gstats), default=0.0)
            gam_res[reg_name][g_key] = {
                "gamma": gamma,
                "scores": scores,
                "mean_R2": mean_r2,
                "max_delta_spec": max_dspec,
            }
            gam_path.write_text(json.dumps(gam_res, indent=2))
            print(f"  -> Avg-5={scores['Avg-5']:.2f} Avg-7={scores['Avg-7']:.2f} DocVQA={scores['DocVQA']:.2f} R2={mean_r2:.2f}", flush=True)

    # Free Qwen2-VL-7B and run same-kernel median on LLaVA-OV-7B
    del adapter, cached, cb
    torch.cuda.empty_cache()

    if "llava_ov_7b" not in eff_res:
        print("[X02-03] LLaVA-OV-7B same-kernel W4A8 median benchmark...", flush=True)
        adapter_ll = load_lvlm("llava_ov_7b")
        cb_ll = load_calibration_batches(adapter_ll, "ChartQA128", num_samples=16, seed=42)
        cached_ll = _collect_layer_inputs_and_grads(adapter_ll, cb_ll, need_grads=True, cache_tag="ChartQA128_s42_r2_ll")
        quantize_lvlm_decoder(adapter_ll, cb_ll, qcfg_w4a8, backend="cwe", weighting="qig", cached_calib=cached_ll)
        inf_qig = benchmark_same_kernel_median(adapter_ll, cb_ll[0])
        ecfg = ERankEqConfig(a_bits=8, lambda_mod=0.25, alpha_w4a8=0.15)
        quantize_lvlm_decoder(adapter_ll, cb_ll, qcfg_w4a8, backend="cwe", weighting="erank_eq", ecfg=ecfg, cached_calib=cached_ll)
        inf_erank = benchmark_same_kernel_median(adapter_ll, cb_ll[0])
        eff_res["llava_ov_7b"] = {"qig_w4a8": inf_qig, "erank_eq_w4a8": inf_erank}
        eff_path.write_text(json.dumps(eff_res, indent=2))
        print(
            f"  LLaVA-OV-7B median: QIG TTFT={inf_qig['ttft_ms_median']:.1f}ms Dec={inf_qig['decode_tok_s_median']:.2f}tok/s | "
            f"ERank TTFT={inf_erank['ttft_ms_median']:.1f}ms Dec={inf_erank['decode_tok_s_median']:.2f}tok/s",
            flush=True,
        )

    print("=== ALL R2 REINFORCEMENT EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    run_all()
