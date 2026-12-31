#!/usr/bin/env python3
"""Evaluate one E6 image stage with FID and CLIP-T, preserving per-sample scores."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-images", type=Path, required=True)
    parser.add_argument("--reference-stats", type=Path, default=None)
    parser.add_argument("--generated-images", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--clip-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    if args.device == "auto":
        import torch

        try:
            import torch_npu  # noqa: F401
        except ImportError:
            pass
        if hasattr(torch, "npu") and torch.npu.is_available():
            args.device = "npu:0"
        elif torch.cuda.is_available():
            args.device = "cuda"
        else:
            args.device = "cpu"
    elif str(args.device).startswith("npu"):
        import torch_npu  # noqa: F401

    rows = load_rows(args.prompts, args.generated_images, args.max_samples)
    fid = calculate_fid(
        args.reference_images,
        args.reference_stats,
        args.generated_images,
        args.batch_size,
        args.device,
        args.max_samples,
    )
    clip_scores = calculate_clip(args.clip_model, rows, args.batch_size, args.device)
    result = {
        "reference_images": str(args.reference_images),
        "generated_images": str(args.generated_images),
        "count": len(rows),
        "fid": fid,
        "clip_t": {
            "mean": mean(clip_scores),
            "std": std(clip_scores),
            "scores": clip_scores,
            "model": str(args.clip_model),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({**result, "clip_t": {k: v for k, v in result["clip_t"].items() if k != "scores"}}, indent=2))
    return 0


def calculate_fid(
    reference: Path,
    reference_stats: Path | None,
    generated: Path,
    batch_size: int,
    device: str,
    max_samples: int | None,
) -> float:
    import numpy as np
    import torch
    from pytorch_fid.fid_score import calculate_activation_statistics, calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    model = InceptionV3([block_idx]).to(torch.device(device))
    if reference_stats and reference_stats.exists():
        stats = np.load(reference_stats)
        mu_reference, sigma_reference = stats["mu"], stats["sigma"]
    else:
        mu_reference, sigma_reference = calculate_variable_size_statistics(
            image_files(reference), model, batch_size, device
        )
        if reference_stats:
            reference_stats.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(reference_stats, mu=mu_reference, sigma=sigma_reference)
    generated_files = image_files(generated)
    if max_samples is not None:
        generated_files = generated_files[:max_samples]
    mu_generated, sigma_generated = calculate_activation_statistics(
        generated_files, model, batch_size, 2048, torch.device(device), 4
    )
    return float(calculate_frechet_distance(mu_reference, sigma_reference, mu_generated, sigma_generated))


def calculate_variable_size_statistics(files: list[str], model, batch_size: int, device: str):
    """Calculate FID statistics without requiring source images to share a size."""
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    activations = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(files), batch_size):
            tensors = []
            for path in files[start : start + batch_size]:
                with Image.open(path) as image:
                    tensor = pil_to_tensor(image.convert("RGB")).float().div_(255.0)
                tensors.append(
                    functional.interpolate(
                        tensor.unsqueeze(0), size=(299, 299), mode="bilinear", align_corners=False
                    ).squeeze(0)
                )
            prediction = model(torch.stack(tensors).to(device))[0]
            if prediction.shape[-2:] != (1, 1):
                prediction = functional.adaptive_avg_pool2d(prediction, output_size=(1, 1))
            activations.append(prediction.flatten(1).cpu().numpy())
            if start % (batch_size * 50) == 0:
                print(f"fid_reference={min(start + len(tensors), len(files))}/{len(files)}", flush=True)
    values = np.concatenate(activations, axis=0)
    return np.mean(values, axis=0), np.cov(values, rowvar=False)


def image_files(root: Path) -> list[str]:
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    return [str(path) for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in extensions]


def calculate_clip(model_root: Path, rows, batch_size: int, device_name: str) -> list[float]:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = torch.device(device_name)
    model = CLIPModel.from_pretrained(str(model_root), local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(str(model_root), local_files_only=True)
    scores = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            images = []
            for row in batch:
                with Image.open(row["path"]) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(
                text=[row["prompt"] for row in batch], images=images, padding=True, truncation=True, return_tensors="pt"
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            output = model(**inputs)
            image_features = output.image_embeds / output.image_embeds.norm(dim=-1, keepdim=True)
            text_features = output.text_embeds / output.text_embeds.norm(dim=-1, keepdim=True)
            scores.extend(float(value) for value in (image_features * text_features).sum(dim=-1).cpu())
            if start % (batch_size * 50) == 0:
                print(f"clip={min(start + len(batch), len(rows))}/{len(rows)}", flush=True)
    return scores


def load_rows(path: Path, image_root: Path, max_samples: int | None = None):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if max_samples is not None and index >= max_samples:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            image = image_root / f"{index:06d}.png"
            if not image.exists():
                raise SystemExit(f"generated image missing: {image}")
            rows.append({"path": image, "prompt": str(row["prompt"])})
    return rows


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values):
    if len(values) < 2:
        return 0.0
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / (len(values) - 1))


if __name__ == "__main__":
    raise SystemExit(main())
