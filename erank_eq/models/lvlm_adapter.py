"""Unified adapter for Qwen2-VL-7B, InternVL2-8B, and LLaVA-OneVision-7B.

Handles:
  - Identifying decoder transformer layers and the 4 shared-scale linear groups per block:
      1. Attention QKV (q_proj, k_proj, v_proj or wqkv)
      2. Attention Output (o_proj or wo)
      3. MLP Gate/Up (gate_proj, up_proj or w1, w3)
      4. MLP Down (down_proj or w2)
  - Keeping vision encoder, multimodal projector, and lm_head in FP16/BF16.
  - Extracting mutually exclusive visual/textual token masks (V_b, T_b).
  - Running layer-wise calibration with CWE/AWQ/SmoothQuant or GPTQ under Uniform, MBQ, QIG, or ERank-Eq.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import time
import torch
import torch.nn as nn

from ..attribution.mbq import compute_mbq_weights
from ..attribution.qig import compute_qig_scores, normalize_qig_weights
from ..config import ERankEqConfig, QuantConfig
from ..inverse_map import per_sample_inverse_mapping
from ..quant.cwe_backend import apply_cwe_group
from ..quant.gptq_backend import quantize_linear_gptq
from ..quant.quantizer import QuantLinearWrapper, quantize_weight_tensor
from ..solver import SolverResult, solve_erank_eq
from ..spectral_metrics import compute_modality_diagnostics, compute_spectral_consistency_error


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen2_vl_7b": {
        "hf_id": "Qwen/Qwen2-VL-7B-Instruct",
        "short_name": "Qwen2-VL-7B",
        "num_layers": 28,
        "hidden_size": 3584,
        "groups_per_layer": 4,
    },
    "internvl2_8b": {
        "hf_id": "OpenGVLab/InternVL2-8B",
        "short_name": "InternVL2-8B",
        "num_layers": 32,
        "hidden_size": 4096,
        "groups_per_layer": 4,
    },
    "llava_ov_7b": {
        "hf_id": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "short_name": "LLaVA-OV-7B",
        "num_layers": 28,
        "hidden_size": 3584,
        "groups_per_layer": 4,
    },
}


def _get_parent_and_attr(root: nn.Module, dotted_name: str) -> Tuple[nn.Module, str]:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _set_module(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parent, attr = _get_parent_and_attr(root, dotted_name)
    setattr(parent, attr, new_mod)


class LVLMAdapter:
    """Unified wrapper around a loaded Hugging Face LVLM."""

    def __init__(self, model_key: str, model: nn.Module, processor: Any, device: str = "cuda"):
        self.model_key = model_key
        self.model = model
        self.processor = processor
        self.device = device
        self.layers = self._locate_decoder_layers()
        self._fp_backup: Dict[str, nn.Linear] = {}

    def _locate_decoder_layers(self) -> nn.ModuleList:
        m = self.model
        candidates = [
            ("model", "layers"),
            ("language_model", "model", "layers"),
            ("language_model", "layers"),
            ("model", "language_model", "layers"),
        ]
        for path in candidates:
            cur = m
            ok = True
            for attr in path:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
                return cur
        raise RuntimeError(f"Could not locate decoder layers for model {self.model_key}")

    def get_layer_groups(self, layer: nn.Module) -> List[Tuple[str, Dict[str, nn.Linear]]]:
        """Return the 4 shared-scale linear groups in a decoder block."""
        groups: List[Tuple[str, Dict[str, nn.Linear]]] = []
        named = {n: mod for n, mod in layer.named_modules() if isinstance(mod, nn.Linear)}

        # Group 1: Attention QKV
        qkv = {k: v for k, v in named.items() if any(t in k for t in ("q_proj", "k_proj", "v_proj", "wqkv"))}
        if qkv:
            groups.append(("attn_qkv", qkv))

        # Group 2: Attention Output
        oproj = {k: v for k, v in named.items() if any(t in k for t in ("o_proj", ".wo"))}
        if oproj:
            groups.append(("attn_out", oproj))

        # Group 3: MLP Gate/Up
        gate_up = {k: v for k, v in named.items() if any(t in k for t in ("gate_proj", "up_proj", ".w1", ".w3"))}
        if gate_up:
            groups.append(("mlp_gate_up", gate_up))

        # Group 4: MLP Down
        down = {k: v for k, v in named.items() if any(t in k for t in ("down_proj", ".w2"))}
        if down:
            groups.append(("mlp_down", down))

        return groups

    def backup_fp_decoder(self) -> None:
        """Save original FP16/BF16 decoder linear weights per-layer to fast local SSD (peak RAM < 1 GB)."""
        if self._fp_backup:
            return
        import os
        backup_dir = f"/content/fp_backup_{self.model_key}_layers"
        last_file = os.path.join(backup_dir, f"layer_{len(self.layers) - 1}.pt")
        if not os.path.exists(last_file):
            os.makedirs(backup_dir, exist_ok=True)
            for l_idx, layer in enumerate(self.layers):
                l_state: Dict[str, Any] = {}
                for _, grp in self.get_layer_groups(layer):
                    for name, lin in grp.items():
                        l_state[name] = {
                            "w": lin.weight.detach().cpu(),
                            "b": (lin.bias.detach().cpu() if lin.bias is not None else None),
                        }
                torch.save(l_state, os.path.join(backup_dir, f"layer_{l_idx}.pt"))
                del l_state
        self._fp_backup = {"dir": backup_dir}

    def _remove_hf_hooks(self) -> None:
        try:
            from accelerate.hooks import remove_hook_from_submodules
            remove_hook_from_submodules(self.model)
        except Exception:
            pass

    def dispatch_for_inference(self) -> None:
        """Dispatch model cleanly to GPU (100% on GPU if model fits in VRAM, else accelerate auto-map)."""
        self._remove_hf_hooks()
        if not torch.cuda.is_available():
            return
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters()) + sum(
            b.numel() * b.element_size() for b in self.model.buffers()
        )
        model_gb = model_bytes / 1e9
        if model_gb < vram_gb - 2.5:
            self.model.to(self.device)
        else:
            from accelerate import dispatch_model, infer_auto_device_map
            no_split = getattr(self.model, "_no_split_modules", None) or [type(self.layers[0]).__name__]
            dmap = infer_auto_device_map(
                self.model,
                max_memory={0: f"{max(8, int(vram_gb - 3.5))}GiB", "cpu": "44GiB"},
                no_split_module_classes=no_split,
            )
            dispatch_model(self.model, device_map=dmap, offload_buffers=True)

    def restore_fp_decoder(self) -> None:
        """Restore original FP16/BF16 linear modules on CPU layer-by-layer from SSD backup."""
        if not self._fp_backup:
            return
        import os, gc
        self._remove_hf_hooks()
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        backup_dir = self._fp_backup["dir"]
        for l_idx, layer in enumerate(self.layers):
            l_state = torch.load(
                os.path.join(backup_dir, f"layer_{l_idx}.pt"), map_location="cpu", weights_only=True
            )
            for rel_name, wb in l_state.items():
                w = wb["w"]
                b = wb["b"]
                lin_new = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None), dtype=w.dtype)
                lin_new.weight.data.copy_(w)
                if b is not None:
                    lin_new.bias.data.copy_(b)
                _set_module(layer, rel_name, lin_new)
            del l_state
        gc.collect()

    def extract_modality_masks(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract boolean (visual_mask, textual_mask) of shape (T,) from input_ids."""
        ids = input_ids.view(-1)
        special_img_ids = set()
        cfg = getattr(self.model, "config", None)
        for attr in ("image_token_id", "vision_token_id", "video_token_id", "image_token_index"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val >= 0:
                special_img_ids.add(val)

        tok = getattr(self.processor, "tokenizer", self.processor)
        if hasattr(tok, "convert_tokens_to_ids"):
            for tok_str in ("<|image_pad|>", "<image>", "<IMG_CONTEXT>", "<|video_pad|>"):
                tid = tok.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                    special_img_ids.add(tid)

        v_mask = torch.zeros_like(ids, dtype=torch.bool)
        for tid in special_img_ids:
            v_mask = v_mask | (ids == tid)
        t_mask = ~v_mask
        return v_mask, t_mask


def load_lvlm(model_key: str, device: str = "cuda", dtype: Optional[torch.dtype] = None) -> LVLMAdapter:
    """Load one of the three manuscript LVLMs from Hugging Face on CPU first, then dispatch."""
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key={model_key}. Choose from {list(MODEL_REGISTRY)}")

    if dtype is None:
        is_ampere_plus = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if is_ampere_plus else torch.float16

    import transformers
    _tf_major = int(transformers.__version__.split(".")[0])
    dtype_kw = "dtype" if _tf_major >= 5 else "torch_dtype"
    load_kwargs: Dict[str, Any] = {dtype_kw: dtype, "low_cpu_mem_usage": True}

    hf_id = MODEL_REGISTRY[model_key]["hf_id"]
    if model_key == "qwen2_vl_7b":
        from transformers import Qwen2VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(hf_id, min_pixels=256 * 28 * 28, max_pixels=512 * 28 * 28)
        model = Qwen2VLForConditionalGeneration.from_pretrained(hf_id, **load_kwargs)
    elif model_key == "llava_ov_7b":
        from transformers import LlavaOnevisionForConditionalGeneration

        processor = AutoProcessor.from_pretrained(hf_id)
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(hf_id, **load_kwargs)
    elif model_key == "internvl2_8b":
        # Transformers 5.x expects _tied_weights_keys to be a dict; InternVL2 remote code sets it as a list
        from transformers.modeling_utils import PreTrainedModel
        if hasattr(PreTrainedModel, "all_tied_weights_keys") and not getattr(PreTrainedModel, "_erank_tied_patched", False):
            _orig_tied = PreTrainedModel.all_tied_weights_keys.fget

            def _safe_tied(self):
                for mod in self.modules():
                    tk = getattr(mod, "_tied_weights_keys", None)
                    if isinstance(tk, list):
                        mod._tied_weights_keys = {}
                return _orig_tied(self)

            PreTrainedModel.all_tied_weights_keys = property(_safe_tied)
            PreTrainedModel._erank_tied_patched = True

        processor = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(hf_id, trust_remote_code=True, **load_kwargs)
        if getattr(model, "img_context_token_id", None) is None:
            model.img_context_token_id = processor.convert_tokens_to_ids("<IMG_CONTEXT>")
    else:
        raise ValueError(model_key)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    adapter = LVLMAdapter(model_key=model_key, model=model, processor=processor, device=device)
    adapter.backup_fp_decoder()
    adapter.dispatch_for_inference()
    return adapter


@torch.no_grad()
def _collect_layer_inputs_and_grads(
    adapter: LVLMAdapter,
    calib_batches: List[Dict[str, Any]],
    need_grads: bool = True,
    cache_tag: str = "default",
) -> Tuple[str, List[torch.Tensor], List[torch.Tensor], None]:
    """Run no-grad calibration forward and save per-layer group inputs to SSD (keeps RAM < 18 GB)."""
    import os, gc

    cache_dir = f"/content/calib_cache/{adapter.model_key}_{cache_tag}_{len(calib_batches)}"
    meta_path = os.path.join(cache_dir, "masks.pt")
    num_layers = len(adapter.layers)
    if os.path.exists(meta_path) and os.path.exists(os.path.join(cache_dir, f"layer_{num_layers - 1}.pt")):
        meta = torch.load(meta_path, map_location="cpu", weights_only=True)
        return cache_dir, meta["v_masks"], meta["t_masks"], None

    # Always ensure activations are collected from the exact FP16/BF16 weights
    adapter.restore_fp_decoder()
    adapter.dispatch_for_inference()
    os.makedirs(cache_dir, exist_ok=True)

    # Stream 1 sample at a time to SSD so peak CPU RAM stays < 2 GB even for long-context LVLMs
    cur_sample: Dict[int, Dict[str, torch.Tensor]] = {}
    v_masks_all: List[torch.Tensor] = []
    t_masks_all: List[torch.Tensor] = []

    hooks = []
    for l_idx, layer in enumerate(adapter.layers):
        for g_name, grp in adapter.get_layer_groups(layer):
            rep_lin = next(iter(grp.values()))

            def _make_fwd_hook(li: int, gn: str):
                def _hook(_mod, inp, _out):
                    if gn in cur_sample.get(li, {}):
                        return
                    x = inp[0].detach()
                    if x.dim() == 3:
                        x = x[0]
                    cur_sample.setdefault(li, {})[gn] = x.cpu().to(torch.float16)
                return _hook

            hooks.append(rep_lin.register_forward_hook(_make_fwd_hook(l_idx, g_name)))

    tmp_dir = os.path.join(cache_dir, "_tmp_samples")
    os.makedirs(tmp_dir, exist_ok=True)
    for b_idx, batch in enumerate(calib_batches):
        cur_sample.clear()
        inputs = {
            k: (v.to(adapter.device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
            if k not in ("labels", "meta")
        }
        vm, tm = adapter.extract_modality_masks(inputs["input_ids"])
        v_masks_all.append(vm.cpu())
        t_masks_all.append(tm.cpu())
        if adapter.model_key == "internvl2_8b":
            adapter.model.generate(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=adapter.processor.eos_token_id,
            )
        else:
            adapter.model(**inputs, use_cache=False)
        for l_idx in range(num_layers):
            torch.save(cur_sample[l_idx], os.path.join(tmp_dir, f"l{l_idx}_b{b_idx}.pt"))
        cur_sample.clear()
        del inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for h in hooks:
        h.remove()

    # Merge 1 layer at a time into layer_{l_idx}.pt and delete temp files immediately
    for l_idx in range(num_layers):
        merged: Dict[str, List[torch.Tensor]] = {"attn_qkv": [], "attn_out": [], "mlp_gate_up": [], "mlp_down": []}
        for b_idx in range(len(calib_batches)):
            fp = os.path.join(tmp_dir, f"l{l_idx}_b{b_idx}.pt")
            d = torch.load(fp, map_location="cpu", weights_only=True)
            for gn in merged:
                if gn in d:
                    merged[gn].append(d[gn])
            os.remove(fp)
        torch.save(merged, os.path.join(cache_dir, f"layer_{l_idx}.pt"))
        del merged
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass
    torch.save({"v_masks": v_masks_all, "t_masks": t_masks_all}, meta_path)
    gc.collect()

    return cache_dir, v_masks_all, t_masks_all, None


@torch.no_grad()
def _compute_group_qig_scores(
    grp: Dict[str, nn.Linear],
    acts_gpu: List[torch.Tensor],
    qcfg: QuantConfig,
    eps_p: float = 1e-8,
) -> List[torch.Tensor]:
    """Compute per-token quantization-perturbation sensitivity scores with IQR clipping (QIG)."""
    device = acts_gpu[0].device
    W_cat = torch.cat([lin.weight.detach().float() for lin in grp.values()], dim=0).to(device)
    W_q = quantize_weight_tensor(W_cat, w_bits=qcfg.w_bits, group_size=qcfg.group_size, sym=qcfg.sym)
    dW = W_q - W_cat
    # Compute || dW @ x_{b,t} ||_2 per token via (dW^T dW) or direct matmul
    raw_scores: List[torch.Tensor] = []
    for x_b in acts_gpu:
        dy = x_b @ dW.t()
        s_b = torch.linalg.norm(dy, dim=-1)
        raw_scores.append(torch.clamp(s_b, min=eps_p))
    del W_cat, W_q, dW

    all_s = torch.cat(raw_scores, dim=0)
    q1 = float(torch.quantile(all_s, 0.25).item())
    q3 = float(torch.quantile(all_s, 0.75).item())
    upper = q3 + 1.5 * max(q3 - q1, 1e-8)
    return [torch.clamp(s, min=eps_p, max=upper) for s in raw_scores]


def quantize_lvlm_decoder(
    adapter: LVLMAdapter,
    calib_batches: List[Dict[str, Any]],
    qcfg: QuantConfig,
    backend: str = "cwe",       # "rtn", "cwe", "gptq"
    weighting: str = "erank_eq", # "uniform", "mbq", "qig", "prior_only", "erank_only", "erank_no_mod", "erank_persample", "erank_eq"
    ecfg: Optional[ERankEqConfig] = None,
    cached_calib: Optional[Tuple] = None,
) -> Dict[str, Any]:
    """Quantize all decoder linear groups and return solver/spectral audit diagnostics."""
    if ecfg is None:
        ecfg = ERankEqConfig(a_bits=qcfg.a_bits)

    adapter.restore_fp_decoder()

    if backend == "rtn":
        for layer in adapter.layers:
            for _, grp in adapter.get_layer_groups(layer):
                for name, lin in grp.items():
                    wq = quantize_weight_tensor(
                        lin.weight.detach(), w_bits=qcfg.w_bits, group_size=qcfg.group_size, sym=qcfg.sym
                    )
                    _set_module(layer, name, QuantLinearWrapper(lin, wq, a_bits=qcfg.a_bits))
        adapter.dispatch_for_inference()
        return {"backend": "rtn", "weighting": "none", "group_stats": []}

    need_grads = weighting in ("mbq", "qig", "prior_only", "erank_no_mod", "erank_persample", "erank_eq")
    t_calib_start = time.perf_counter()
    if cached_calib is not None:
        group_acts, v_masks_all, t_masks_all, group_grads = cached_calib
    else:
        adapter.dispatch_for_inference()
        group_acts, v_masks_all, t_masks_all, group_grads = _collect_layer_inputs_and_grads(
            adapter, calib_batches, need_grads=need_grads
        )
        adapter.restore_fp_decoder()

    solver_time_total = 0.0
    peak_mem_d = 0
    peak_mem_dff = 0
    group_stats: List[Dict[str, Any]] = []

    import os, gc
    for l_idx, layer in enumerate(adapter.layers):
        if isinstance(group_acts, str):
            layer_acts = torch.load(
                os.path.join(group_acts, f"layer_{l_idx}.pt"), map_location="cpu", weights_only=True
            )
        else:
            layer_acts = group_acts[l_idx]

        for g_name, grp in adapter.get_layer_groups(layer):
            acts_gpu = [x.to(adapter.device, dtype=torch.float32) for x in layer_acts[g_name]]
            grads_gpu = None
            vm_gpu = [m.to(adapter.device) for m in v_masks_all]
            tm_gpu = [m.to(adapter.device) for m in t_masks_all]
            d_in = acts_gpu[0].shape[-1]

            # Compute token weights according to weighting scheme
            stat: Dict[str, Any] = {"layer": l_idx, "group": g_name, "d_in": d_in}

            if weighting == "uniform":
                tot = sum(x.shape[0] for x in acts_gpu)
                weights = [torch.full((x.shape[0],), 1.0 / tot, device=adapter.device) for x in acts_gpu]
                stat["status"] = "UNIFORM"
            elif weighting == "mbq":
                qig_raw = _compute_group_qig_scores(grp, acts_gpu, qcfg)
                weights, kappa_v = compute_mbq_weights(acts_gpu, vm_gpu, tm_gpu, grad_norms=qig_raw)
                stat["status"] = "MBQ"
                stat["kappa_v"] = kappa_v
            elif weighting == "qig":
                qig_raw = _compute_group_qig_scores(grp, acts_gpu, qcfg)
                weights = normalize_qig_weights(qig_raw)
                stat["status"] = "QIG"
            else:
                # ERank-Eq family
                qig_raw = (
                    None
                    if weighting == "erank_only"
                    else _compute_group_qig_scores(grp, acts_gpu, qcfg, eps_p=ecfg.eps_p)
                )
                run_cfg = ERankEqConfig(**ecfg.__dict__)
                if weighting in ("erank_only", "erank_no_mod"):
                    run_cfg.lambda_mod = 0.0

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    mem_before = torch.cuda.memory_allocated()
                t0 = time.perf_counter()
                res: SolverResult = solve_erank_eq(
                    activations=acts_gpu,
                    v_masks=vm_gpu,
                    t_masks=tm_gpu,
                    qig_scores=qig_raw,
                    cfg=run_cfg,
                    prior_only=(weighting == "prior_only"),
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    extra_mem = max(0, torch.cuda.max_memory_allocated() - mem_before)
                    if d_in <= 4096:
                        peak_mem_d = max(peak_mem_d, extra_mem)
                    else:
                        peak_mem_dff = max(peak_mem_dff, extra_mem)
                solver_time_total += time.perf_counter() - t0

                if weighting == "erank_persample" and res.part is not None and res.pi is not None:
                    weights = per_sample_inverse_mapping(res.part, res.pi)
                    delta_spec = compute_spectral_consistency_error(acts_gpu, weights, res.rho)
                else:
                    weights = res.weights
                    delta_spec = res.delta_spec

                stat.update(
                    {
                        "status": res.status,
                        "iterations": res.iterations,
                        "ls_evals": res.ls_evals,
                        "K_cons": res.K_cons,
                        "final_r_kkt": res.final_r_kkt,
                        "delta_spec": delta_spec,
                        "eta": res.eta,
                        "lambda_mod_eff": res.lambda_mod_eff,
                    }
                )
                del res
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Layer spectral diagnostics on H_X(w) (specifically logged for attn_qkv and all groups)
            if g_name == "attn_qkv":
                diag = compute_modality_diagnostics(acts_gpu, weights, vm_gpu, tm_gpu)
                stat.update(diag)

            # Apply backend quantizer
            if backend == "cwe":
                wrapped, _, best_loss = apply_cwe_group(grp, acts_gpu, weights, qcfg)
                for name, wmod in wrapped.items():
                    _set_module(layer, name, wmod)
                stat["quant_loss"] = best_loss
            elif backend == "gptq":
                total_loss = 0.0
                for name, lin in grp.items():
                    wmod, l_val = quantize_linear_gptq(lin, acts_gpu, weights, qcfg)
                    _set_module(layer, name, wmod)
                    total_loss += l_val
                stat["quant_loss"] = total_loss
            else:
                raise ValueError(f"Unknown backend: {backend}")

            group_stats.append(stat)
            del acts_gpu, grads_gpu, vm_gpu, tm_gpu, weights
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del layer_acts
        gc.collect()
        if l_idx % 7 == 0 or l_idx == len(adapter.layers) - 1:
            print(
                f"  [{adapter.model_key} {backend}/{weighting}] layer {l_idx+1}/{len(adapter.layers)} "
                f"elapsed={time.perf_counter()-t_calib_start:.1f}s erank_extra={solver_time_total:.1f}s",
                flush=True,
            )

    total_time = time.perf_counter() - t_calib_start
    adapter.dispatch_for_inference()
    return {
        "backend": backend,
        "weighting": weighting,
        "total_time_s": total_time,
        "erank_extra_time_s": solver_time_total,
        "peak_extra_mem_d_mb": peak_mem_d / (1024 ** 2),
        "peak_extra_mem_dff_gb": peak_mem_dff / (1024 ** 3),
        "group_stats": group_stats,
    }
