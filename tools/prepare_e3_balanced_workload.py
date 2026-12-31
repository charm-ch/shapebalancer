"""Generate a balanced multi-frame / multi-resolution E3 workload from an OpenVid CSV.

Produces `shared_work_manifest.jsonl`, `logical_batch_schedule.jsonl`, and
`workload_audit.json` compatible with `run_e3_packing_smoke.py --repaired-stack`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


# OpenSora-VAE-v1.2 (micro_frame_size=17, spatial downsample=8) latent frame counts
OPENSORA_VAE_LATENT_FRAMES: dict[int, int] = {
    1: 1,
    16: 4,
    51: 15,
}

# Balanced B1 preset: fits strictly within token_budget=30240 (max sample = 26,880 tokens)
# 30% 1f (image) / 30% 16f (short video) / 40% 51f (long video) across 240p and 360p scales
PRESETS: dict[str, tuple[tuple[int, int, int, float], ...]] = {
    "balanced_b1": (
        (1, 192, 336, 0.15),   # 1,008 tokens
        (1, 256, 448, 0.15),   # 1,792 tokens
        (16, 192, 336, 0.15),  # 4,032 tokens
        (16, 256, 448, 0.15),  # 7,168 tokens
        (51, 192, 336, 0.20),  # 15,120 tokens
        (51, 256, 448, 0.20),  # 26,880 tokens
    ),
    "balanced_b2": (
        (1, 192, 336, 0.10),   # 1,008 tokens
        (1, 256, 448, 0.10),   # 1,792 tokens
        (1, 320, 576, 0.10),   # 2,880 tokens
        (16, 192, 336, 0.12),  # 4,032 tokens
        (16, 256, 448, 0.12),  # 7,168 tokens
        (16, 320, 576, 0.11),  # 11,520 tokens
        (51, 192, 336, 0.12),  # 15,120 tokens
        (51, 256, 448, 0.12),  # 26,880 tokens
        (51, 320, 576, 0.11),  # 43,200 tokens (requires token_budget >= 43200)
    ),
}


@dataclass(frozen=True)
class BalancedWorkItem:
    work_id: str
    dataset_index: int
    source_frames: int
    frames: int
    height: int
    width: int
    token_count: int

    def to_pack_sample_dict(self) -> dict:
        return {
            "sample_id": f"{self.work_id}:{self.frames}",
            "token_count": self.token_count,
            "frames": self.frames,
            "height": self.height,
            "width": self.width,
            "predicted_cost": float(self.token_count),
        }


def latent_token_count(frames: int, height: int, width: int) -> int:
    if frames not in OPENSORA_VAE_LATENT_FRAMES:
        raise ValueError(f"unsupported frame bucket {frames}; expected one of {sorted(OPENSORA_VAE_LATENT_FRAMES)}")
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError(f"height ({height}) and width ({width}) must be divisible by 8")
    return OPENSORA_VAE_LATENT_FRAMES[frames] * (height // 8) * (width // 8)


def _exact_bucket_quotas(total: int, buckets: Sequence[tuple[int, int, int, float]]) -> list[int]:
    raw = [total * weight for _, _, _, weight in buckets]
    quotas = [int(value) for value in raw]
    remainder = total - sum(quotas)
    order = sorted(range(len(buckets)), key=lambda i: raw[i] - quotas[i], reverse=True)
    for idx in order[:remainder]:
        quotas[idx] += 1
    return quotas


def build_balanced_manifest_and_schedule(
    source_csv: Path,
    *,
    seed: int,
    preset: str = "balanced_b1",
    token_budget: int = 30240,
    logical_batch_size: int = 16,
) -> tuple[list[BalancedWorkItem], list[list[dict]], dict]:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    buckets = PRESETS[preset]
    for frames, height, width, _ in buckets:
        tokens = latent_token_count(frames, height, width)
        if tokens > token_budget:
            raise ValueError(
                f"preset {preset} bucket {(frames, height, width)} ({tokens} tokens) "
                f"exceeds token_budget {token_budget}"
            )

    rows: list[tuple[int, int]] = []
    with source_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader):
            source_frames = int(float(row["num_frames"]))
            if source_frames <= 0:
                raise ValueError(f"row {index} has non-positive num_frames: {source_frames}")
            rows.append((index, source_frames))

    total = len(rows)
    if total == 0 or total % logical_batch_size != 0:
        raise ValueError(f"CSV row count {total} must be positive and divisible by {logical_batch_size}")

    # Deterministic assignment respecting source_frames >= target_frames:
    # 1. Assign heaviest frame buckets (51f) first from eligible rows (source_frames >= 51).
    # 2. Then assign 16f from remaining eligible rows (source_frames >= 16).
    # 3. Assign remaining rows to 1f buckets.
    rng = random.Random(seed)
    quotas = _exact_bucket_quotas(total, buckets)
    indexed_buckets = list(enumerate(buckets))
    # Sort buckets by descending frames so eligibility constraints are satisfied greedily
    assignment_order = sorted(indexed_buckets, key=lambda kv: (-kv[1][0], kv[0]))

    available = list(rows)
    rng.shuffle(available)
    items: list[BalancedWorkItem] = []

    for bucket_idx, (frames, height, width, _) in assignment_order:
        need = quotas[bucket_idx]
        eligible = [row for row in available if row[1] >= frames]
        if len(eligible) < need:
            raise ValueError(
                f"not enough source videos with num_frames >= {frames}: "
                f"needed {need}, only {len(eligible)} available"
            )
        chosen = eligible[:need]
        chosen_ids = {row[0] for row in chosen}
        available = [row for row in available if row[0] not in chosen_ids]
        tokens = latent_token_count(frames, height, width)
        for dataset_index, source_frames in chosen:
            items.append(
                BalancedWorkItem(
                    work_id=str(dataset_index),
                    dataset_index=dataset_index,
                    source_frames=source_frames,
                    frames=frames,
                    height=height,
                    width=width,
                    token_count=tokens,
                )
            )

    if available or len(items) != total:
        raise AssertionError("balanced assignment failed to cover all source rows exactly once")

    # Global seeded shuffle so every 16-sample logical batch naturally mixes frames and resolutions.
    rng.shuffle(items)
    schedule: list[list[dict]] = []
    for offset in range(0, total, logical_batch_size):
        batch = items[offset : offset + logical_batch_size]
        schedule.append([item.to_pack_sample_dict() for item in batch])

    frame_counts = Counter(item.frames for item in items)
    shape_counts = Counter(f"{item.frames}x{item.height}x{item.width}" for item in items)
    unique_hw_per_step = Counter(
        len({(s["height"], s["width"]) for s in batch}) for batch in schedule
    )
    unique_f_per_step = Counter(
        len({s["frames"] for s in batch}) for batch in schedule
    )
    audit = {
        "schema_version": 1,
        "preset": preset,
        "seed": seed,
        "source_csv": str(source_csv),
        "token_budget": token_budget,
        "logical_batch_size": logical_batch_size,
        "total_items": total,
        "global_steps": len(schedule),
        "frame_counts": {str(k): v for k, v in sorted(frame_counts.items())},
        "shape_counts": dict(sorted(shape_counts.items())),
        "unique_hw_per_step": {str(k): v for k, v in sorted(unique_hw_per_step.items())},
        "unique_frames_per_step": {str(k): v for k, v in sorted(unique_f_per_step.items())},
        "work_ids_sha256": hashlib.sha256(
            "\n".join(sorted(item.work_id for item in items)).encode("utf-8")
        ).hexdigest(),
    }
    return items, schedule, audit


def _atomic_write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_balanced_workload(
    source_csv: Path,
    output_dir: Path,
    *,
    seed: int,
    preset: str = "balanced_b1",
    token_budget: int = 30240,
    logical_batch_size: int = 16,
) -> dict:
    items, schedule, audit = build_balanced_manifest_and_schedule(
        source_csv,
        seed=seed,
        preset=preset,
        token_budget=token_budget,
        logical_batch_size=logical_batch_size,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_jsonl(
        output_dir / "shared_work_manifest.jsonl",
        [asdict(item) for item in items],
    )
    _atomic_write_jsonl(
        output_dir / "logical_batch_schedule.jsonl",
        [{"step": step, "samples": batch} for step, batch in enumerate(schedule)],
    )
    (output_dir / "workload_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return audit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="balanced_b1")
    parser.add_argument("--token-budget", type=int, default=30240)
    parser.add_argument("--logical-batch-size", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    audit = write_balanced_workload(
        args.source_csv,
        args.output_dir,
        seed=args.seed,
        preset=args.preset,
        token_budget=args.token_budget,
        logical_batch_size=args.logical_batch_size,
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
