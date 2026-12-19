"""App. B.2: Audit per-group solver termination and global spectral consistency (Table 8)."""

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]


def audit_from_cwe_results() -> Dict[str, Any]:
    res_dir = ROOT / "results"
    summary: Dict[str, Any] = {}
    for m in ("qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"):
        p = res_dir / f"main_cwe_{m}.json"
        if not p.exists():
            continue
        with open(p) as f:
            data = json.load(f)
        summary[m] = {}
        for reg in ("W3A16", "W4A8"):
            gstats = data.get(reg, {}).get("ERank-Eq", {}).get("group_stats", [])
            n_tot = len(gstats)
            if n_tot == 0:
                continue
            n_conv = sum(1 for s in gstats if s.get("status") == "CONVERGED")
            n_unconv = sum(1 for s in gstats if s.get("status") == "UNCONVERGED_BUDGET")
            n_fb = sum(1 for s in gstats if str(s.get("status", "")).startswith("FALLBACK"))
            iters = [s.get("iterations", 0) for s in gstats if not str(s.get("status", "")).startswith("FALLBACK")]
            conv_kkt = [s.get("final_r_kkt", 0.0) for s in gstats if s.get("status") == "CONVERGED"]
            dspecs = [s.get("delta_spec", 0.0) for s in gstats if not str(s.get("status", "")).startswith("FALLBACK")]
            summary[m][reg] = {
                "total_groups": n_tot,
                "converged_pct": 100.0 * n_conv / n_tot,
                "unconv_budget_pct": 100.0 * n_unconv / n_tot,
                "fallback_pct": 100.0 * n_fb / n_tot,
                "mean_iters": statistics.mean(iters) if iters else 0.0,
                "max_iters": max(iters) if iters else 0,
                "max_r_kkt_conv": max(conv_kkt) if conv_kkt else 0.0,
                "max_delta_spec_fp32": max(dspecs) if dspecs else 0.0,
            }

    out_p = res_dir / "solver_audit.json"
    with open(out_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    audit_from_cwe_results()
