"""Build amplified E1 image training-bucket workloads from LAION metadata."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from shape_balancer.metadata import MediaRecord, load_metadata


BUCKETS = {
    "small_256": {"height": 256, "width": 256},
    "mid_512": {"height": 512, "width": 512},
    "large_1024": {"height": 1024, "width": 1024},
    "large_1536": {"height": 1536, "width": 1536},
    "large_2048": {"height": 2048, "width": 2048},
    "large_3072": {"height": 3072, "width": 3072},
}

PRESETS = {
    "real_amplified": {"small_256": 0.990, "mid_512": 0.005, "large_1024": 0.005},
    "real_amplified_1536": {"small_256": 0.990, "mid_512": 0.005, "large_1536": 0.005},
    "real_amplified_2048": {"small_256": 0.990, "mid_512": 0.005, "large_2048": 0.005},
    "real_amplified_2048_003": {"small_256": 0.992, "mid_512": 0.005, "large_2048": 0.003},
    "real_amplified_3072": {"small_256": 0.990, "mid_512": 0.005, "large_3072": 0.005},
    "balanced_3072": {"small_256": 1 / 3, "mid_512": 1 / 3, "large_3072": 1 / 3},
    "long_tail_3072": {"small_256": 0.94, "mid_512": 0.04, "large_3072": 0.02},
    "balanced_2048": {"small_256": 1 / 3, "mid_512": 1 / 3, "large_2048": 1 / 3},
    "long_tail_2048": {"small_256": 0.94, "mid_512": 0.04, "large_2048": 0.02},
    "balanced_1536": {"small_256": 1 / 3, "mid_512": 1 / 3, "large_1536": 1 / 3},
    "long_tail_1536": {"small_256": 0.94, "mid_512": 0.04, "large_1536": 0.02},
    "balanced": {"small_256": 1 / 3, "mid_512": 1 / 3, "large_1024": 1 / 3},
    "long_tail": {"small_256": 0.94, "mid_512": 0.04, "large_1024": 0.02},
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

    source = [record for record in load_metadata(args.metadata) if record.media_type == "image"]
    if not source:
        raise SystemExit(f"no image records in {args.metadata}")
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
        "note": "Rows use real LAION image paths with explicit E1 training crop specs.",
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
                    "note": "Real LAION paths; height/width are E1 training crop bucket specs.",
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


def build_variant(source: list[MediaRecord], probabilities: dict[str, float], *, limit: int, rng: random.Random) -> list[MediaRecord]:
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
                    media_type="image",
                    height=spec["height"],
                    width=spec["width"],
                    frames=1,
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
