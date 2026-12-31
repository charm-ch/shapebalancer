"""Create the shared cost-aware PackPlans used by V7 packed and no-pack runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from integrations.opensora.run_e3_packing_smoke import (
    persist_full_rank_waves,
    validate_paired_v7_waves,
)
from shape_balancer.e3_full_work import (
    load_logical_batch_schedule,
    partition_logical_batch_packs,
)
from shape_balancer.e3_pack_plan import PackPlan, PackSample


def build_paired_v7_waves(
    schedule: Sequence[Sequence[PackSample]],
    *,
    world_size: int,
    token_budget: int,
) -> tuple[list[list[list[PackPlan]]], dict[str, int]]:
    waves = [
        partition_logical_batch_packs(
            batch,
            world_size=world_size,
            token_budget=token_budget,
            mode="cost_aware",
        )
        for batch in schedule
    ]
    audit = validate_paired_v7_waves(
        schedule,
        waves,
        token_budget=token_budget,
    )
    return waves, audit


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-schedule", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=30240)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.world_size <= 0 or args.token_budget <= 0:
        raise ValueError("world size and token budget must be positive")
    schedule = load_logical_batch_schedule(args.shared_schedule)
    waves, audit = build_paired_v7_waves(
        schedule,
        world_size=args.world_size,
        token_budget=args.token_budget,
    )
    args.output_root.mkdir(parents=True, exist_ok=False)
    persist_full_rank_waves(args.output_root / "plans", waves)
    payload: dict[str, Any] = {
        **audit,
        "global_steps": len(waves),
        "world_size": args.world_size,
        "token_budget": args.token_budget,
        "shared_schedule": str(args.shared_schedule),
        "dynamic_pack_sizes": sorted(
            {
                len(plan.samples)
                for wave in waves
                for rank_plans in wave
                for plan in rank_plans
            }
        ),
        "packs_per_rank_step": sorted(
            {len(rank_plans) for wave in waves for rank_plans in wave}
        ),
    }
    (args.output_root / "audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
