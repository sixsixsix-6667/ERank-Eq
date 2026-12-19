"""In-process resumable wave runner for Colab L4/A100 execution (zero redundant model reloads)."""

import json
import statistics
from pathlib import Path

from erank_eq.config import ERankEqConfig, QuantConfig
from erank_eq.data.benchmarks import evaluate_all_benchmarks
from erank_eq.data.calibration import load_calibration_batches
from erank_eq.models.lvlm_adapter import _collect_layer_inputs_and_grads, load_lvlm, quantize_lvlm_decoder
from scripts.audit_solver_stats import audit_from_cwe_results
from scripts.benchmark_efficiency import benchmark_inference

RES_DIR = Path("/content/erank_eq/results")


def _qkv_summary(gstats):
    qkv = [s for s in gstats if s.get("group") == "attn_qkv"]
    r2_v = statistics.mean([s.get("R2_V", 0.0) for s in qkv]) if qkv else 0.0
    phi_v = 100.0 * statistics.mean([s.get("Phi_V", 0.0) for s in qkv]) if qkv else 0.0
    return r2_v, phi_v


def run_cwe_wave(model_key: str, num_calib: int = 32, max_eval: int = 30) -> None:
    """Run Main CWE (Table 3) + Solver Audit (Table 8) + Efficiency (Table 7) + LayerDiag (Fig 4)."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Loading {model_key} for CWE Wave ===", flush=True)
    adapter = load_lvlm(model_key)

    cb42 = load_calibration_batches(adapter, "ChartQA128", num_samples=num_calib, seed=42)
    cached42 = _collect_layer_inputs_and_grads(adapter, cb42, need_grads=True, cache_tag="ChartQA128_s42")

    # 1. Table 3: Main CWE
    cwe_path = RES_DIR / f"main_cwe_{model_key}.json"
    cwe_res = json.loads(cwe_path.read_text()) if cwe_path.exists() else {}

    if "FP16" not in cwe_res:
        print(f"[{model_key} CWE] Evaluating FP16...", flush=True)
        adapter.restore_fp_decoder()
        adapter.dispatch_for_inference()
        cwe_res["FP16"] = evaluate_all_benchmarks(adapter, max_samples=max_eval)
        cwe_path.write_text(json.dumps(cwe_res, indent=2))
        print(f"[{model_key} CWE] FP16 Avg-5={cwe_res['FP16']['Avg-5']:.2f} Avg-7={cwe_res['FP16']['Avg-7']:.2f}", flush=True)

    regimes = [
        ("W3A16", QuantConfig.w3a16(), [("RTN", "rtn", "none"), ("AWQ", "cwe", "uniform"), ("MBQ", "cwe", "mbq"), ("QIG", "cwe", "qig"), ("ERank-Eq", "cwe", "erank_eq")]),
        ("W4A8", QuantConfig.w4a8(), [("RTN", "rtn", "none"), ("SmoothQuant", "cwe", "uniform"), ("MBQ", "cwe", "mbq"), ("QIG", "cwe", "qig"), ("ERank-Eq", "cwe", "erank_eq")]),
    ]
    for reg_name, qcfg, methods in regimes:
        cwe_res.setdefault(reg_name, {})
        for m_name, backend, weighting in methods:
            if m_name in cwe_res[reg_name]:
                continue
            print(f"[{model_key} CWE {reg_name}] Running {m_name}...", flush=True)
            ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
            diag = quantize_lvlm_decoder(
                adapter, cb42, qcfg, backend=backend, weighting=weighting, ecfg=ecfg, cached_calib=cached42
            )
            scores = evaluate_all_benchmarks(adapter, max_samples=max_eval)
            cwe_res[reg_name][m_name] = {
                "scores": scores,
                "calib_time_s": diag.get("total_time_s", 0.0),
                "erank_extra_time_s": diag.get("erank_extra_time_s", 0.0),
                "peak_extra_mem_d_mb": diag.get("peak_extra_mem_d_mb", 0.0),
                "peak_extra_mem_dff_gb": diag.get("peak_extra_mem_dff_gb", 0.0),
                "group_stats": diag.get("group_stats", []),
            }
            cwe_path.write_text(json.dumps(cwe_res, indent=2))
            print(f"[{model_key} CWE {reg_name}] {m_name} Avg-5={scores['Avg-5']:.2f} Avg-7={scores['Avg-7']:.2f}", flush=True)

    # 2. Table 8: Solver Audit
    audit_from_cwe_results()

    # 3. Table 7: Efficiency Benchmark (reuse timings from W4A8 QIG/ERank-Eq + measure inference TTFT/decode)
    eff_path = RES_DIR / "efficiency.json"
    eff_res = json.loads(eff_path.read_text()) if eff_path.exists() else {}
    if model_key not in eff_res:
        print(f"[{model_key} Efficiency] Measuring W4A8 inference...", flush=True)
        qcfg = QuantConfig.w4a8()
        # Model is already W4A8 ERank-Eq if last in loop, measure inf_ours first
        inf_ours = benchmark_inference(adapter, cb42[0])
        # Quantize W4A8 QIG to measure inf_base
        d_qig = quantize_lvlm_decoder(adapter, cb42, qcfg, backend="cwe", weighting="qig", cached_calib=cached42)
        inf_base = benchmark_inference(adapter, cb42[0])
        d_ours_info = cwe_res["W4A8"]["ERank-Eq"]
        qig_time_s = cwe_res["W4A8"]["QIG"].get("calib_time_s", d_qig["total_time_s"])
        eff_res[model_key] = {
            "qig_total_calib_min": qig_time_s / 60.0,
            "erank_extra_time_s": d_ours_info.get("erank_extra_time_s", 0.0),
            "erank_extra_time_pct": 100.0 * d_ours_info.get("erank_extra_time_s", 0.0) / max(qig_time_s, 1e-6),
            "peak_extra_mem_d_mb": d_ours_info.get("peak_extra_mem_d_mb", 0.0),
            "peak_extra_mem_dff_gb": d_ours_info.get("peak_extra_mem_dff_gb", 0.0),
            "infer_base": inf_base,
            "infer_ours": inf_ours,
        }
        eff_path.write_text(json.dumps(eff_res, indent=2))
        print(f"[{model_key} Efficiency] Saved.", flush=True)

    # 4. Fig. 4: Per-layer diagnostics
    layer_path = RES_DIR / "layer_diagnostics.json"
    layer_res = json.loads(layer_path.read_text()) if layer_path.exists() else {}
    if model_key not in layer_res:
        layer_res[model_key] = {}
        for label, key in [("uniform", "AWQ"), ("qig", "QIG"), ("erank_eq", "ERank-Eq")]:
            gstats = cwe_res["W3A16"][key]["group_stats"]
            qkv = [s for s in gstats if s.get("group") == "attn_qkv"]
            layer_res[model_key][label] = [
                {
                    "layer": s["layer"] + 1,
                    "R2_V": s.get("R2_V", 0.0),
                    "R2_T": s.get("R2_T", 0.0),
                    "rho_cross": s.get("rho_cross", 0.0),
                    "Phi_V_pct": 100.0 * s.get("Phi_V", 0.0),
                }
                for s in qkv
            ]
        layer_path.write_text(json.dumps(layer_res, indent=2))
        print(f"[{model_key} LayerDiag] Saved.", flush=True)

    print(f"=== {model_key} CWE WAVE COMPLETE ===", flush=True)


def run_gptq_and_ext_wave(model_key: str, num_calib: int = 32, max_eval: int = 30) -> None:
    """Run Main GPTQ 3-seed (Table 4) + Extended Appendix 3-seed CWE & COCO/Mixed (Table 9)."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Loading {model_key} for GPTQ + Extended Wave ===", flush=True)
    adapter = load_lvlm(model_key)

    cwe_path = RES_DIR / f"main_cwe_{model_key}.json"
    cwe_res = json.loads(cwe_path.read_text()) if cwe_path.exists() else {}

    # 1. Table 4: Main GPTQ (3 seeds: 42, 123, 2026)
    gptq_path = RES_DIR / f"main_gptq_{model_key}.json"
    gptq_res = json.loads(gptq_path.read_text()) if gptq_path.exists() else {}
    seeds = [42, 123, 2026]

    for seed in seeds:
        s_key = f"seed_{seed}"
        gptq_res.setdefault(s_key, {})
        need_seed = any(
            m_name not in gptq_res[s_key].get(reg_name, {})
            for reg_name in ("W3A16", "W4A8")
            for m_name in ("Uniform", "QIG", "ERank-Eq")
        )
        if not need_seed:
            continue
        print(f"[{model_key} GPTQ] Collecting ChartQA128 seed={seed}...", flush=True)
        cb = load_calibration_batches(adapter, "ChartQA128", num_samples=num_calib, seed=seed)
        cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True, cache_tag=f"ChartQA128_s{seed}")
        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            gptq_res[s_key].setdefault(reg_name, {})
            for m_name, weighting in [("Uniform", "uniform"), ("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                if m_name in gptq_res[s_key][reg_name]:
                    continue
                print(f"[{model_key} GPTQ] seed={seed} {reg_name} {m_name}...", flush=True)
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
                diag = quantize_lvlm_decoder(
                    adapter, cb, qcfg, backend="gptq", weighting=weighting, ecfg=ecfg, cached_calib=cached
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval)
                gptq_res[s_key][reg_name][m_name] = {
                    "scores": scores,
                    "group_stats": diag.get("group_stats", []),
                }
                gptq_path.write_text(json.dumps(gptq_res, indent=2))
                print(f"  -> Avg-5={scores['Avg-5']:.2f} Avg-7={scores['Avg-7']:.2f}", flush=True)

    summary = {}
    for reg_name in ("W3A16", "W4A8"):
        summary[reg_name] = {}
        for m_name in ("Uniform", "QIG", "ERank-Eq"):
            avg7s = [gptq_res[f"seed_{s}"][reg_name][m_name]["scores"]["Avg-7"] for s in seeds]
            summary[reg_name][m_name] = {
                "seed0_scores": gptq_res[f"seed_{seeds[0]}"][reg_name][m_name]["scores"],
                "avg7_mean": statistics.mean(avg7s),
                "avg7_std": statistics.stdev(avg7s) if len(avg7s) > 1 else 0.0,
            }
    gptq_res["summary"] = summary
    gptq_path.write_text(json.dumps(gptq_res, indent=2))

    # 2. Table 9: Extended Appendix (3-seed CWE + COCO128 + Mixed128)
    ext_path = RES_DIR / "extended_appendix.json"
    ext_res = json.loads(ext_path.read_text()) if ext_path.exists() else {}
    m_ext = ext_res.setdefault(model_key, {})
    s3 = m_ext.setdefault("cwe_3seed", {})
    for reg_name in ("W3A16", "W4A8"):
        s3.setdefault(reg_name, {})
        for m_name in ("QIG", "ERank-Eq"):
            s3[reg_name].setdefault(m_name, {})
            if "42" not in s3[reg_name][m_name] and reg_name in cwe_res and m_name in cwe_res[reg_name]:
                s3[reg_name][m_name]["42"] = cwe_res[reg_name][m_name]["scores"]["Avg-7"]
    ext_path.write_text(json.dumps(ext_res, indent=2))

    for seed in (123, 2026):
        need_seed = any(
            str(seed) not in s3[reg_name][m_name]
            for reg_name in ("W3A16", "W4A8")
            for m_name in ("QIG", "ERank-Eq")
        )
        if not need_seed:
            continue
        cb = load_calibration_batches(adapter, "ChartQA128", num_samples=num_calib, seed=seed)
        cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True, cache_tag=f"ChartQA128_s{seed}")
        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            for m_name, weighting in [("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                if str(seed) in s3[reg_name][m_name]:
                    continue
                print(f"[{model_key} 3-Seed CWE] seed={seed} {reg_name} {m_name}...", flush=True)
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
                quantize_lvlm_decoder(
                    adapter, cb, qcfg, backend="cwe", weighting=weighting, ecfg=ecfg, cached_calib=cached
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval)
                s3[reg_name][m_name][str(seed)] = scores["Avg-7"]
                ext_path.write_text(json.dumps(ext_res, indent=2))

    m_ext["cwe_3seed_summary"] = {}
    for reg_name in ("W3A16", "W4A8"):
        m_ext["cwe_3seed_summary"][reg_name] = {}
        for m_name in ("QIG", "ERank-Eq"):
            vals = [float(s3[reg_name][m_name][str(s)]) for s in (42, 123, 2026) if str(s) in s3[reg_name][m_name]]
            m_ext["cwe_3seed_summary"][reg_name][m_name] = {
                "mean": statistics.mean(vals),
                "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            }
    ext_path.write_text(json.dumps(ext_res, indent=2))

    # Cross-calib COCO128 & Mixed128 for Table 9
    cross_m = m_ext.setdefault("cross_calib", {})
    for ds_name in ("COCO128", "Mixed128"):
        cross_m.setdefault(ds_name, {})
        need_ds = any(
            m_name not in cross_m[ds_name].get(reg_name, {})
            for reg_name in ("W3A16", "W4A8")
            for m_name in ("QIG", "ERank-Eq")
        )
        if not need_ds:
            continue
        cb = load_calibration_batches(adapter, ds_name, num_samples=num_calib, seed=42)
        cached = _collect_layer_inputs_and_grads(adapter, cb, need_grads=True, cache_tag=f"{ds_name}_s42")
        for reg_name, qcfg in [("W3A16", QuantConfig.w3a16()), ("W4A8", QuantConfig.w4a8())]:
            cross_m[ds_name].setdefault(reg_name, {})
            for m_name, weighting in [("QIG", "qig"), ("ERank-Eq", "erank_eq")]:
                if m_name in cross_m[ds_name][reg_name]:
                    continue
                print(f"[{model_key} CrossCalib] {ds_name} {reg_name} {m_name}...", flush=True)
                ecfg = ERankEqConfig(a_bits=qcfg.a_bits, lambda_mod=0.25, alpha_w4a8=0.15)
                diag = quantize_lvlm_decoder(
                    adapter, cb, qcfg, backend="cwe", weighting=weighting, ecfg=ecfg, cached_calib=cached
                )
                scores = evaluate_all_benchmarks(adapter, max_samples=max_eval)
                r2_v, phi_v = _qkv_summary(diag.get("group_stats", []))
                cross_m[ds_name][reg_name][m_name] = {
                    "Avg-7": scores["Avg-7"],
                    "mean_R2_V": r2_v,
                    "mean_Phi_V_pct": phi_v,
                }
                ext_path.write_text(json.dumps(ext_res, indent=2))

    print(f"=== {model_key} GPTQ + EXTENDED WAVE COMPLETE ===", flush=True)
