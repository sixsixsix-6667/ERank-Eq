"""Calibration set loaders for ChartQA128, COCO128, and Mixed128 with deterministic seeds."""

from typing import Any, Dict, List
import random
import torch


def _prepare_sample(adapter, image, question: str, answer: str) -> Dict[str, Any]:
    """Convert an (image, question, answer) tuple into model inputs + causal LM labels."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    if adapter.model_key == "qwen2_vl_7b":
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        text = adapter.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = adapter.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        inputs["labels"] = inputs["input_ids"].clone()
        return dict(inputs)

    if adapter.model_key == "llava_ov_7b":
        image = image.resize((384, 384))
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        prompt = adapter.processor.apply_chat_template(conversation, add_generation_prompt=False)
        inputs = adapter.processor(images=image, text=prompt, return_tensors="pt")
        inputs["labels"] = inputs["input_ids"].clone()
        return dict(inputs)

    if adapter.model_key == "internvl2_8b":
        # InternVL2 uses <image>\n + question format with pixel_values
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        transform = T.Compose(
            [
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        pixel_values = transform(image).unsqueeze(0).to(dtype=torch.bfloat16)
        num_img_tokens = getattr(adapter.model, "num_image_token", 256)
        img_str = "<img>" + "<IMG_CONTEXT>" * num_img_tokens + "</img>"
        prompt = f"{img_str}\nUser: {question}\nAssistant: {answer}"
        enc = adapter.processor(prompt, return_tensors="pt")
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "pixel_values": pixel_values,
            "image_flags": torch.ones((1, 1), dtype=torch.long),
            "labels": enc["input_ids"].clone(),
        }

    raise ValueError(f"Unsupported model_key: {adapter.model_key}")


def _load_hf_items(dataset_name: str, count: int, seed: int) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    if dataset_name == "ChartQA128":
        ds = load_dataset("lmms-lab/ChartQA", split="test")
        indices = rng.sample(range(len(ds)), min(count, len(ds)))
        for i in indices:
            row = ds[i]
            ans = row["answer"] if isinstance(row["answer"], str) else str(row["answer"][0])
            items.append({"image": row["image"], "question": row["question"], "answer": ans})

    elif dataset_name == "COCO128":
        ds = load_dataset("lmms-lab/COCO-Caption2017", split="val")
        indices = rng.sample(range(len(ds)), min(count, len(ds)))
        for i in indices:
            row = ds[i]
            ans = row["answer"][0] if isinstance(row["answer"], list) else str(row["answer"])
            items.append({"image": row["image"], "question": "Describe this image in detail.", "answer": ans})

    elif dataset_name == "Mixed128":
        # 43 ChartQA + 42 COCO + 43 DocVQA/InfoVQA (Sec. 5.4)
        c_items = _load_hf_items("ChartQA128", 43, seed)
        coco_items = _load_hf_items("COCO128", 42, seed + 1)
        ds_info = load_dataset("lmms-lab/DocVQA", "InfographicVQA", split="validation")
        indices = rng.sample(range(len(ds_info)), min(43, len(ds_info)))
        info_items = []
        for i in indices:
            row = ds_info[i]
            ans = row["answers"][0] if isinstance(row["answers"], list) else str(row["answers"])
            info_items.append({"image": row["image"], "question": row["question"], "answer": ans})
        items = c_items + coco_items + info_items
        rng.shuffle(items)
    else:
        raise ValueError(f"Unknown calibration dataset: {dataset_name}")

    return items[:count]


def load_calibration_batches(
    adapter,
    dataset_name: str = "ChartQA128",
    num_samples: int = 128,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load and tokenize N=128 multimodal calibration samples."""
    raw_items = _load_hf_items(dataset_name, num_samples, seed)
    batches: List[Dict[str, Any]] = []
    for item in raw_items:
        batches.append(_prepare_sample(adapter, item["image"], item["question"], item["answer"]))
    return batches
