#!/usr/bin/env python3
"""Run E3 OpenSora-style packed block-diagonal experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shape_balancer.e3_packed_runner import run_e3_packed_matrix


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", default=["V1", "V6", "V7"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--gpu-indices", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--token-budget", type=int, default=131_072)
    parser.add_argument("--max-buckets", type=int, default=12)
    parser.add_argument("--max-video-size", type=int, default=768)
    parser.add_argument("--max-video-frames", type=int, default=129)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--temporal-patch-size", type=int, default=1)
    parser.add_argument("--packing-window", type=int, default=16)
    parser.add_argument("--tail-strategy", choices=["none", "isolate_large", "sp_large"], default="none")
    parser.add_argument("--tail-min-tokens", type=int, default=0)
    parser.add_argument("--tail-min-frames", type=int, default=129)
    parser.add_argument("--tail-sp-shards", type=int, default=1)
    parser.add_argument("--no-xformers", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    matrix = run_e3_packed_matrix(
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        systems=args.systems,
        seeds=args.seeds,
        steps=args.steps,
        gpu_indices=args.gpu_indices,
        token_budget=args.token_budget,
        max_buckets=args.max_buckets,
        max_video_size=args.max_video_size,
        max_video_frames=args.max_video_frames,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        temporal_patch_size=args.temporal_patch_size,
        prefer_xformers=not args.no_xformers,
        resume=not args.no_resume,
        packing_window=args.packing_window,
        tail_strategy=args.tail_strategy,
        tail_min_tokens=args.tail_min_tokens or None,
        tail_min_frames=args.tail_min_frames,
        tail_sp_shards=args.tail_sp_shards,
    )
    print(json.dumps({"output_dir": str(args.output_dir), "gates": matrix["gates"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
