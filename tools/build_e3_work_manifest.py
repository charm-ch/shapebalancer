#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from shape_balancer.e3_artifact_contract import write_json_atomic
from shape_balancer.e3_work_manifest import build_work_manifest


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _first(row: dict, *names: str):
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return value
    return None


def load_sources(metadata: Path, csv_path: Path, t5_index: Path) -> list[dict]:
    metadata_rows = _load_jsonl(metadata)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    t5_rows = _load_jsonl(t5_index)

    def identity(row: dict) -> str:
        for name in ("sample_id", "id", "video_id", "path", "video_path", "file_path"):
            value = row.get(name)
            if value in (None, ""):
                continue
            return Path(str(value)).name if name in {"path", "video_path", "file_path"} else str(value)
        raise ValueError("record has no sample identity field")

    csv_by_id = {identity(row): row for row in csv_rows}
    t5_by_id = {identity(row): row for row in t5_rows}
    sources = []
    for metadata_row in metadata_rows:
        sample_id = identity(metadata_row)
        csv_row = csv_by_id.get(sample_id, {})
        t5_row = t5_by_id.get(sample_id)
        if t5_row is None:
            raise ValueError(f"sample {sample_id} is missing from T5 index")
        merged = {**csv_row, **metadata_row}
        frames = int(_first(merged, "frames", "num_frames", "frame_count") or 1)
        height = int(_first(merged, "height", "resolution_height", "target_height"))
        width = int(_first(merged, "width", "resolution_width", "target_width"))
        token_count = int(
            _first(merged, "token_count", "latent_tokens")
            or frames * math.ceil(height / 16) * math.ceil(width / 16)
        )
        caption_hash = _first(t5_row, "caption_sha256", "caption_hash")
        if not caption_hash:
            raise ValueError(f"sample {sample_id} T5 row lacks caption_sha256")
        sources.append(
            {
                "sample_id": sample_id,
                "bucket_id": str(_first(merged, "bucket_id", "bucket") or f"{frames}x{height}x{width}"),
                "frames": frames,
                "height": height,
                "width": width,
                "token_count": token_count,
                "t5_feature_key": f"{sample_id}:{caption_hash}",
            }
        )
    return sources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic E3 fair-work manifest")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--csv", dest="csv_path", type=Path, required=True)
    parser.add_argument("--t5-index", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--logical-steps", type=int, default=1000)
    parser.add_argument("--samples-per-step", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_step % args.world_size:
        raise SystemExit("--samples-per-step must be divisible by --world-size")
    sources = load_sources(args.metadata, args.csv_path, args.t5_index)
    summary = build_work_manifest(
        sources,
        output=args.output,
        seed=args.seed,
        logical_steps=args.logical_steps,
        samples_per_step=args.samples_per_step,
    )
    summary_path = args.output.with_name("WORK_MANIFEST_SUMMARY.json")
    write_json_atomic(summary_path, summary.__dict__)
    print(json.dumps(summary.__dict__, sort_keys=True))


if __name__ == "__main__":
    main()
