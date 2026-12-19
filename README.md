# ERank-Eq: Convex Effective-Rank and Modality-Regularized Calibration Weight Optimization for LVLM PTQ

Official implementation and experimental reproduction suite for the manuscript:

> **ERank-Eq: Convex Effective-Rank and Modality-Regularized Calibration Weight Optimization for Post-Training Quantization of Large Vision-Language Models**  
> Yi Yao, Junchen Liu\*, Xiaoming Du, Haoyang Dong, Mingwei Sun  
> Unmanned Systems & Intelligent Engineering College, Army Engineering University of PLA, Nanjing, 210007, Jiangsu, China

## Overview

`ERank-Eq` formulates multimodal post-training quantization (PTQ) calibration weighting as a strictly convex variational optimization problem on the active-token energy-share simplex, solved via matrix-inversion-free certified entropic mirror descent and mapped back to token weights via a global unified-scale exact inverse mapping ($\frac{H_X(\tilde{w})}{\mathrm{tr}(H_X(\tilde{w}))} \equiv \bar{\rho}_\omega(\tilde{\pi})$).

## Repository Structure

```text
erank_eq/
├── erank_eq/
│   ├── active_partition.py   # Stage 1: Scale-free thresholding & active/degenerate partition
│   ├── prior.py              # Stage 2A: Task-anchored prior & W4A8 crest-factor proxy
│   ├── solver.py             # Stage 2B/3: Certified entropic mirror descent & Gram dual fast path
│   ├── inverse_map.py        # Stage 4: Global unified-scale exact inverse mapping (Theorem 4)
│   ├── spectral_metrics.py   # Rényi-2 effective rank, 3-way decomposition, Delta_spec
│   ├── attribution/          # QIG & MBQ baseline attribution modules
│   ├── quant/                # CWE/AWQ/SmoothQuant and scale-consistent GPTQ backends
│   ├── models/               # Unified LVLM adapter (Qwen2-VL-7B, InternVL2-8B, LLaVA-OneVision-7B)
│   └── data/                 # Calibration loaders (ChartQA128, COCO128, Mixed128) & 7-benchmark eval
├── scripts/                  # Reproduction scripts for Tables 2–10 and Figs. 2–B.1
├── results/                  # All raw measured JSON logs from NVIDIA L4 (24 GB) GPU
└── LICENSE                   # MIT License
```

## Environment

All experiments were verified on a single **NVIDIA L4 (24 GB)** GPU with:
- Python `3.13.16`, PyTorch `2.14.1+cu130`, CUDA `13.0`
- `transformers==5.24.1` (`transformers==4.46.3` for `OpenGVLab/InternVL2-8B` custom modeling compatibility)
- `datasets`, `accelerate`, `timm`, `einops`, `sentencepiece`

## Reproducing Experiments

1. **Synthetic Manifold & Theoretical Verification (Table 2, Fig. 2)**:
   ```bash
   python scripts/run_synthetic_verification.py
   ```
2. **End-to-End LVLM Quantization (Tables 3–5, 8, B.2)**:
   ```bash
   python scripts/eval_main_cwe.py --model qwen2_vl_7b --num_calib 32 --max_eval 30
   python scripts/eval_main_gptq.py --model qwen2_vl_7b --num_calib 32 --max_eval 30
   python scripts/eval_cross_calib.py --model qwen2_vl_7b --num_calib 32 --max_eval 30
   ```
3. **Ablations, Sensitivity, Efficiency & Round-2 Reinforcement (Tables 6–7, Fig. 3)**:
   ```bash
   python scripts/eval_ablations.py --model qwen2_vl_7b --num_calib 32 --max_eval 30
   python scripts/run_r2_reinforcement.py
   ```

## License

Released under the [MIT License](LICENSE).
