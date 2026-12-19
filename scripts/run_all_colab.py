"""Master Colab GPU orchestrator for ERank-Eq full experiments with checkpointing."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def log_env_info() -> None:
    import transformers

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "env_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print("Environment:", json.dumps(info))


def run_step(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2_vl_7b", "internvl2_8b", "llava_ov_7b"])
    ap.add_argument("--num_calib", type=int, default=128)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    args = ap.parse_args()

    log_env_info()
    py = sys.executable

    # 1. Synthetic verification (Table 2, Fig. 1, Delta_spec)
    run_step([py, str(ROOT / "scripts/run_synthetic_verification.py")])

    extra = ["--num_calib", str(args.num_calib)]
    if args.max_eval_samples is not None:
        extra += ["--max_eval_samples", str(args.max_eval_samples)]

    # 2. Main CWE results (Table 3)
    run_step([py, str(ROOT / "scripts/eval_main_cwe.py"), "--models", *args.models, *extra])

    # 3. Audit solver stats (Table 8)
    run_step([py, str(ROOT / "scripts/audit_solver_stats.py")])

    # 4. Main GPTQ results (Table 4)
    run_step([py, str(ROOT / "scripts/eval_main_gptq.py"), "--models", *args.models, *extra])

    # 5. Cross-calibration robustness (Table 5)
    run_step([py, str(ROOT / "scripts/eval_cross_calib.py"), "--model", "qwen2_vl_7b", *extra])

    # 6. Component ablation + sensitivity sweeps (Table 6, Fig. 3)
    run_step([py, str(ROOT / "scripts/eval_ablations.py"), "--model", "qwen2_vl_7b", *extra])

    # 7. Efficiency benchmark (Table 7)
    run_step([py, str(ROOT / "scripts/benchmark_efficiency.py"), "--models", *args.models, "--num_calib", str(args.num_calib)])

    # 8. Layer diagnostics (Fig. app_layer_curves)
    run_step([py, str(ROOT / "scripts/plot_layer_diagnostics.py"), "--models", *args.models, "--num_calib", str(args.num_calib)])

    # 9. Extended Appendix (Table 9)
    run_step([py, str(ROOT / "scripts/eval_extended_appendix.py"), "--models", *args.models, *extra])


if __name__ == "__main__":
    main()
