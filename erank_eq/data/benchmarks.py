"""Zero-shot multimodal benchmark evaluation (ChartQA, AI2D, SQA, VizWiz, MMMU, DocVQA, OCRBench)."""

from typing import Any, Dict, List, Optional
import re
import torch
from tqdm import tqdm


AVG5_BENCHMARKS = ["ChartQA", "AI2D", "SQA", "VizWiz", "MMMU"]
DENSE_BENCHMARKS = ["DocVQA", "OCRBench"]
BENCHMARK_NAMES = AVG5_BENCHMARKS + DENSE_BENCHMARKS


def _relaxed_accuracy(pred: str, target: str) -> float:
    """ChartQA relaxed accuracy (5% numeric tolerance or exact lowercase match)."""
    p = pred.strip().lower().rstrip(".")
    t = target.strip().lower().rstrip(".")
    if p == t:
        return 1.0
    try:
        p_num = float(p.replace("%", "").replace(",", ""))
        t_num = float(t.replace("%", "").replace(",", ""))
        if t_num == 0:
            return 1.0 if abs(p_num) < 1e-6 else 0.0
        return 1.0 if abs(p_num - t_num) / abs(t_num) <= 0.05 else 0.0
    except ValueError:
        return 1.0 if t in p else 0.0


def _anls(pred: str, targets: List[str], threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA metric)."""
    p = pred.strip().lower()
    best = 0.0
    for t in targets:
        ts = str(t).strip().lower()
        if not ts and not p:
            best = max(best, 1.0)
            continue
        m, n = len(p), len(ts)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, n + 1):
                cur = dp[j]
                cost = 0 if p[i - 1] == ts[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        sim = 1.0 - dp[n] / max(m, n, 1)
        best = max(best, sim if sim >= threshold else 0.0)
    return best


def _extract_choice(pred: str) -> str:
    m = re.search(r"\b([A-D])\b", pred.upper())
    return m.group(1) if m else pred.strip()[:1].upper()


@torch.no_grad()
def _generate_answer(adapter, image, prompt: str, max_new_tokens: int = 32) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")

    if adapter.model_key == "qwen2_vl_7b":
        messages = [
            {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}
        ]
        text = adapter.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = adapter.processor(text=[text], images=[image], padding=True, return_tensors="pt").to(adapter.device)
        out_ids = adapter.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return adapter.processor.decode(gen, skip_special_tokens=True).strip()

    if adapter.model_key == "llava_ov_7b":
        conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = adapter.processor.apply_chat_template(conv, add_generation_prompt=True)
        inputs = adapter.processor(images=image, text=text, return_tensors="pt").to(adapter.device)
        out_ids = adapter.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return adapter.processor.decode(gen, skip_special_tokens=True).strip()

    if adapter.model_key == "internvl2_8b":
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        transform = T.Compose(
            [
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        pv = transform(image).unsqueeze(0).to(adapter.device, dtype=torch.bfloat16)
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)
        return adapter.model.chat(adapter.processor, pv, prompt, gen_cfg).strip()

    raise ValueError(adapter.model_key)


def evaluate_single_benchmark(
    adapter,
    benchmark: str,
    max_samples: Optional[int] = None,
    return_per_sample: bool = False,
):
    """Evaluate a single zero-shot multimodal benchmark with greedy decoding (returns % or (%, list))."""
    from datasets import load_dataset

    def _ret(scores_list: List[float]):
        avg = 100.0 * sum(scores_list) / max(len(scores_list), 1)
        return (avg, scores_list) if return_per_sample else avg

    if benchmark == "ChartQA":
        ds = load_dataset("lmms-lab/ChartQA", split="test")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="ChartQA", leave=False):
            row = ds[i]
            prompt = f"{row['question']}\nAnswer the question with a single word or phrase."
            pred = _generate_answer(adapter, row["image"], prompt, max_new_tokens=24)
            ans = row["answer"] if isinstance(row["answer"], str) else str(row["answer"][0])
            scores.append(_relaxed_accuracy(pred, ans))
        return _ret(scores)

    if benchmark == "AI2D":
        ds = load_dataset("lmms-lab/ai2d", split="test")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="AI2D", leave=False):
            row = ds[i]
            opts = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(row["options"]))
            prompt = f"{row['question']}\n{opts}\nAnswer with the option's letter from the given choices directly."
            pred = _generate_answer(adapter, row["image"], prompt, max_new_tokens=8)
            gt_idx = int(row["answer"]) if str(row["answer"]).isdigit() else ord(str(row["answer"]).upper()) - 65
            scores.append(1.0 if _extract_choice(pred) == chr(65 + gt_idx) else 0.0)
        return _ret(scores)

    if benchmark == "SQA":
        ds = load_dataset("lmms-lab/ScienceQA", "ScienceQA-IMG", split="test")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="SQA", leave=False):
            row = ds[i]
            opts = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(row["choices"]))
            prompt = f"{row['question']}\n{opts}\nAnswer with the option's letter from the given choices directly."
            pred = _generate_answer(adapter, row["image"], prompt, max_new_tokens=8)
            scores.append(1.0 if _extract_choice(pred) == chr(65 + int(row["answer"])) else 0.0)
        return _ret(scores)

    if benchmark == "VizWiz":
        ds = load_dataset("lmms-lab/VizWiz-VQA", split="val")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="VizWiz", leave=False):
            row = ds[i]
            prompt = (
                f"{row['question']}\nWhen the provided information is insufficient, respond with 'Unanswerable'. "
                "Answer the question using a single word or phrase."
            )
            pred = _generate_answer(adapter, row["image"], prompt, max_new_tokens=16).lower()
            answers = [str(a).strip().lower() for a in row["answers"]]
            matches = sum(1 for a in answers if a == pred)
            scores.append(min(1.0, matches / 3.0))
        return _ret(scores)

    if benchmark == "MMMU":
        ds = load_dataset("lmms-lab/MMMU", split="validation")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="MMMU", leave=False):
            row = ds[i]
            img = row.get("image_1") or row.get("image")
            if img is None:
                continue
            prompt = f"{row['question']}\nOptions: {row['options']}\nAnswer with the option's letter directly."
            pred = _generate_answer(adapter, img, prompt, max_new_tokens=8)
            scores.append(1.0 if _extract_choice(pred) == str(row["answer"]).strip().upper() else 0.0)
        return _ret(scores)

    if benchmark == "DocVQA":
        ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="DocVQA", leave=False):
            row = ds[i]
            prompt = f"{row['question']}\nAnswer the question using a single word or phrase."
            pred = _generate_answer(adapter, row["image"], prompt, max_new_tokens=32)
            scores.append(_anls(pred, row["answers"]))
        return _ret(scores)

    if benchmark == "OCRBench":
        ds = load_dataset("echo840/OCRBench", split="test")
        n = min(len(ds), max_samples) if max_samples else len(ds)
        scores = []
        for i in tqdm(range(n), desc="OCRBench", leave=False):
            row = ds[i]
            pred = _generate_answer(adapter, row["image"], row["question"], max_new_tokens=32).lower()
            answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
            hit = any(str(a).strip().lower() in pred for a in answers)
            scores.append(1.0 if hit else 0.0)
        return _ret(scores)

    raise ValueError(f"Unknown benchmark: {benchmark}")


def evaluate_all_benchmarks_detailed(
    adapter,
    benchmarks: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate all 7 benchmarks returning both aggregate % and per-sample score lists."""
    if benchmarks is None:
        benchmarks = BENCHMARK_NAMES
    scores: Dict[str, float] = {}
    per_sample: Dict[str, List[float]] = {}
    for b in benchmarks:
        avg, lst = evaluate_single_benchmark(adapter, b, max_samples=max_samples, return_per_sample=True)
        scores[b] = avg
        per_sample[b] = lst
    if all(b in scores for b in AVG5_BENCHMARKS):
        scores["Avg-5"] = sum(scores[b] for b in AVG5_BENCHMARKS) / 5.0
    if all(b in scores for b in BENCHMARK_NAMES):
        scores["Avg-7"] = sum(scores[b] for b in BENCHMARK_NAMES) / 7.0
    return {"scores": scores, "per_sample": per_sample}


def evaluate_all_benchmarks(
    adapter,
    benchmarks: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate all 7 benchmarks and compute Avg-5 and Avg-7."""
    if benchmarks is None:
        benchmarks = BENCHMARK_NAMES
    results: Dict[str, float] = {}
    for b in benchmarks:
        results[b] = evaluate_single_benchmark(adapter, b, max_samples=max_samples)
    if all(b in results for b in AVG5_BENCHMARKS):
        results["Avg-5"] = sum(results[b] for b in AVG5_BENCHMARKS) / 5.0
    if all(b in results for b in BENCHMARK_NAMES):
        results["Avg-7"] = sum(results[b] for b in BENCHMARK_NAMES) / 7.0
    return results
