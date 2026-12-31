"""Build E1 video training-bucket workloads from real Panda clip paths.

Panda metadata gives real video paths.  E1 video training, however, is defined
over training buckets such as 240p/360p/480p and 17/65/129 frames.  This helper
keeps paths tied to real clips while assigning explicit training crop/sample
specs to produce auditable amplified-tail workloads.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from shape_balancer.metadata import MediaRecord, load_metadata


BUCKETS = {
    "small_17_240": {"height": 240, "width": 320, "frames": 17},
    "mid_65_360": {"height": 360, "width": 640, "frames": 65},
    "large_129_480": {"height": 480, "width": 854, "frames": 129},
}

PRESETS = {
    "real_amplified": {"small_17_240": 0.985, "mid_65_360": 0.005, "large_129_480": 0.010},
    "real_amplified_005": {"small_17_240": 0.990, "mid_65_360": 0.005, "large_129_480": 0.005},
    "real_amplified_012": {"small_17_240": 0.983, "mid_65_360": 0.005, "large_129_480": 0.012},
    "real_amplified_015": {"small_17_240": 0.980, "mid_65_360": 0.005, "large_129_480": 0.015},
    "balanced": {"small_17_240": 1 / 3, "mid_65_360": 1 / 3, "large_129_480": 1 / 3},
    "long_tail": {"small_17_240": 0.94, "mid_65_360": 0.04, "large_129_480": 0.02},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument("--variants", nargs="+", choices=sorted(PRESETS), default=list(PRESETS))
    args = parser.parse_args()

    source = [record for record in load_metadata(args.metadata) if record.media_type == "video"]
    if not source:
        raise SystemExit(f"no video records in {args.metadata}")
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_metadata": str(args.metadata),
        "source_records": len(source),
        "limit": args.limit,
        "seed": args.seed,
        "bucket_specs": BUCKETS,
        "variants": {},
        "note": "Rows use real Panda clip paths with explicit E1 training bucket crop/frame specs.",
    }
    for variant in args.variants:
        records = build_variant(source, PRESETS[variant], limit=args.limit, rng=rng)
        output = args.output_dir / f"{args.prefix}_{variant}.jsonl"
        with output.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        provenance = output.with_suffix(".provenance.json")
        provenance.write_text(
            json.dumps(
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "variant": variant,
                    "source_metadata": str(args.metadata),
                    "source_records": len(source),
                    "output": str(output),
                    "records": len(records),
                    "target_probabilities": PRESETS[variant],
                    "bucket_specs": BUCKETS,
                    "note": "Real Panda paths; height/width/frames are E1 training crop/sample bucket specs.",
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        manifest["variants"][variant] = {"output": str(output), "provenance": str(provenance), "records": len(records)}
    manifest_path = args.output_dir / f"{args.prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "variants": manifest["variants"]}, indent=2, sort_keys=True))
    return 0


def build_variant(
    source: list[MediaRecord],
    probabilities: dict[str, float],
    *,
    limit: int,
    rng: random.Random,
) -> list[MediaRecord]:
    counts = target_counts(probabilities, limit)
    output: list[MediaRecord] = []
    source_index = 0
    for bucket_name, count in counts.items():
        spec = BUCKETS[bucket_name]
        for _ in range(count):
            row = source[source_index % len(source)]
            source_index += 1
            output.append(
                MediaRecord(
                    path=row.path,
                    media_type="video",
                    height=spec["height"],
                    width=spec["width"],
                    frames=spec["frames"],
                    text_tokens=row.text_tokens,
                    bucket_id=bucket_name,
                )
            )
    rng.shuffle(output)
    return output


def target_counts(probabilities: dict[str, float], limit: int) -> dict[str, int]:
    total = sum(probabilities.values())
    raw = {key: probabilities[key] / total * limit for key in probabilities}
    counts = {key: int(value) for key, value in raw.items()}
    remainder = limit - sum(counts.values())
    for key in sorted(raw, key=lambda item: raw[item] - int(raw[item]), reverse=True)[:remainder]:
        counts[key] += 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
