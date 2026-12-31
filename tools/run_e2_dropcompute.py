#!/usr/bin/env python3
"""E2 DropCompute baselines (mixed-shape micro-batches, real weights).

Each global optimizer step plans `micro_batches` sub-waves (different buckets per
sub-wave).  A rank executes up to one sample per sub-wave.

- mode=full: ShapeBalancer (execute all micro-batches, one optimizer step).
- mode=dropcompute: fixed-B deferral adaptation of DropCompute — defer the most
  expensive micro-batch (predicted step time) into a per-rank queue, execute the
  remaining micro-batches plus one queued sample from the previous step, then
  one optimizer step.  All ranks execute the same constant count per step, and
  every sample is eventually processed exactly once.
- mode=dropcompute_deadline: original deadline-based DropCompute (Giladi et al.,
  NeurIPS 2023) — sample micro-batches with native matched_random and execute
  sequentially under a per-step wall-clock deadline (`--deadline-ms`, or auto-
  calibrated via `--deadline-ratio` * expected full-step compute time).  Each
  rank always executes at least 1 micro-batch; once elapsed compute time reaches
  the deadline, remaining micro-batches in that step are dropped without
  deferral, gradients are averaged across the actual global executed samples,
  and the resulting dynamic effective batch size, dropped fraction, throughput,
  step latency quantiles, and global bucket KL drift are reported.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from shape_balancer.final_models import (
    FinalE1Config,
    FinalModelBatchProvider,
    _assignment_from_dict,
    _build_final_model,
    _build_optimizer,
    _ddp_device_ids,
    _distributed_backend,
    _execution_assignment,
    _global_max_float,
    _max_memory_allocated_mb,
    _model_label,
    _plan_assignments,
    _reset_peak_memory_stats,
    _run_final_warmup_profile,
    _seed_everything,
    _select_device,
    _synchronize_device,
    _with_final_e1_batch_size,
)
from shape_balancer.cost_model import HardwareDescriptor, OnlineCalibratedCostModel
from shape_balancer.metadata import load_metadata, records_to_buckets
from shape_balancer.scheduler import ShapeAwareScheduler, SchedulerConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--pretrained-dir", type=str, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["full", "dropcompute", "dropcompute_deadline"], required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--world-size", type=int, default=None)
    p.add_argument("--backend", choices=["auto", "cuda", "npu", "cpu"], default="npu")
    p.add_argument("--precision", default="bf16")
    p.add_argument("--device-memory-limit-mb", type=float, default=64000.0)
    p.add_argument("--max-buckets", type=int, default=12)
    p.add_argument("--max-image-size", type=int, default=3072)
    p.add_argument("--execution-max-image-size", type=int, default=1536)
    p.add_argument("--micro-batches", type=int, default=4)
    p.add_argument(
        "--deadline-ms",
        type=float,
        default=0.0,
        help="Per-step compute deadline in ms for mode=dropcompute_deadline (<=0 auto-calibrates from warmup).",
    )
    p.add_argument(
        "--deadline-ratio",
        type=float,
        default=0.75,
        help="Fraction of expected full-step compute time used as deadline when --deadline-ms <= 0.",
    )
    p.add_argument("--lookahead-horizon", type=int, default=4)
    p.add_argument("--distribution-tolerance", type=float, default=0.04)
    p.add_argument("--embed-dim", type=int, default=1152)
    p.add_argument("--depth", type=int, default=28)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--patch-size", type=int, default=2)
    p.add_argument("--text-tokens", type=int, default=120)
    p.add_argument("--caption-channels", type=int, default=4096)
    p.add_argument("--optimizer", default="sgd")
    p.add_argument("--no-official-model", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    world_size = int(os.environ.get("WORLD_SIZE", str(args.world_size or 1)))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    device = _select_device(torch, args.backend, local_rank)
    if distributed:
        torch.distributed.init_process_group(backend=_distributed_backend(device.type))
    _seed_everything(args.seed + rank)
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    config = FinalE1Config(
        metadata_path=str(args.metadata),
        model_family="pixart",
        backend=args.backend,
        steps=args.steps,
        world_size=world_size,
        device_memory_limit_mb=args.device_memory_limit_mb,
        max_buckets=args.max_buckets,
        max_image_size=args.max_image_size,
        seed=args.seed,
        profile_out=str(args.output_dir / "profile.jsonl"),
        summary_out=str(args.output_dir / "summary.json"),
        precision=args.precision,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        text_tokens=args.text_tokens,
        caption_channels=args.caption_channels,
        policy="shape_balancer",
        official_model=not args.no_official_model,
        pretrained_dir=args.pretrained_dir,
        batch_size_per_rank=1,
        lookahead_horizon=args.lookahead_horizon,
        lookahead_beam_width=8,
        strict_cost_matching=True,
        controller_interval=20,
        use_mpc=True,
        execution_max_image_size=args.execution_max_image_size,
        optimizer=args.optimizer,
        warmup_profile_steps_per_bucket=1,
    )

    records = load_metadata(args.metadata)
    buckets, grouped_records = records_to_buckets(
        records,
        max_buckets=args.max_buckets,
        max_image_size=args.max_image_size,
        max_video_size=0,
        max_video_frames=0,
    )
    buckets = _with_final_e1_batch_size(buckets, 1)
    model = _build_final_model(config).to(device)
    if args.precision == "bf16" and device.type in {"cuda", "npu"}:
        model = model.to(dtype=torch.bfloat16)
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=_ddp_device_ids(device.type, local_rank)
        )
    optimizer = _build_optimizer(torch, model, config)
    hw_name = "910b" if device.type == "npu" else "4090"
    is_dc = args.mode in {"dropcompute", "dropcompute_deadline"}
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=OnlineCalibratedCostModel(
            min_records=16,
            refit_interval=16,
            min_scale=0.02,
            hardware=HardwareDescriptor.for_name(hw_name),
        ),
        config=SchedulerConfig(
            world_size=world_size,
            device_memory_limit_mb=args.device_memory_limit_mb,
            strict_cost_matching=not is_dc,
            lookahead_horizon=1 if is_dc else args.lookahead_horizon,
            lookahead_beam_width=8,
            execution_max_image_size=args.execution_max_image_size,
            distribution_tolerance=args.distribution_tolerance,
            wave_cost_cohesion=not is_dc,
            wave_deficit_trigger=1.0 if is_dc else 0.0,
        ),
    )
    provider = FinalModelBatchProvider(
        grouped_records,
        device=device,
        seed=args.seed + rank * 31,
        caption_channels=args.caption_channels,
        text_tokens=args.text_tokens,
    )
    # Run compile-warmed per-bucket cost calibration so BOTH DropCompute
    # (for accurate slow-microbatch selection) and ShapeBalancer use calibrated costs.
    _run_final_warmup_profile(
        torch=torch,
        config=config,
        scheduler=scheduler,
        provider=provider,
        model=model,
        optimizer=optimizer,
        device=device,
        distributed=distributed,
        rank=rank,
    )
    provider = FinalModelBatchProvider(
        grouped_records,
        device=device,
        seed=args.seed + rank * 31,
        caption_channels=args.caption_channels,
        text_tokens=args.text_tokens,
    )

    import random

    deadline_ms: float | None = None
    if args.mode == "dropcompute_deadline":
        if args.deadline_ms > 0.0:
            deadline_ms = float(args.deadline_ms)
        else:
            prob_sum = sum(b.target_probability for b in buckets)
            expected_micro_ms = 0.0
            for b in buckets:
                w = (b.target_probability / prob_sum) if prob_sum > 0 else (1.0 / len(buckets))
                pred = scheduler.cost_model.predict(b.features())
                expected_micro_ms += w * float(pred.step_time_ms)
            deadline_ms = max(1.0, expected_micro_ms * args.micro_batches * args.deadline_ratio)
        if distributed:
            bcast = [deadline_ms]
            torch.distributed.broadcast_object_list(bcast, src=0)
            deadline_ms = float(bcast[0])

    rng = random.Random(args.seed + rank * 17)
    queue: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []
    micro_rows: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    dropped_total = 0
    measured_dropped = 0
    measured_samples = 0
    measured_start = None
    measured_wall = 0.0

    def run_micro(item: dict[str, Any], *, accumulate: int) -> float:
        x = item["x"].to(device)
        text = item["text"].to(device)
        target = item["target"].to(device)
        if args.precision == "bf16" and device.type in {"cuda", "npu"}:
            x = x.to(dtype=torch.bfloat16)
            text = text.to(dtype=torch.bfloat16)
        start = time.perf_counter()
        out = model(x, text)
        loss = torch.nn.functional.mse_loss(out.float(), target.float())
        (loss / accumulate).backward()
        _synchronize_device(torch, device)
        return (time.perf_counter() - start) * 1000.0

    for global_step in range(args.steps):
        if global_step == args.warmup_steps:
            measured_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        _reset_peak_memory_stats(torch, device)
        new_items: list[dict[str, Any]] = []
        plan_policy = "matched_random" if is_dc else "shape_balancer"
        for micro in range(args.micro_batches):
            assignments = _plan_assignments(
                plan_policy,
                global_step * args.micro_batches + micro,
                scheduler,
                rng,
                distributed,
                rank,
            )
            assignment = assignments[rank]
            execution_assignment = _execution_assignment(
                assignment, max_image_size=args.execution_max_image_size
            )
            x, text, target, recs = provider.batch_for_assignment(execution_assignment)
            new_items.append(
                {
                    "assignment": assignment,
                    "execution_assignment": execution_assignment,
                    "x": x,
                    "text": text,
                    "target": target,
                    "records": recs,
                    "origin": "new",
                }
            )

        if args.mode == "dropcompute_deadline":
            assert deadline_ms is not None
            execute = []
            micro_times = []
            local_start = time.perf_counter()
            sync_ctx = model.no_sync() if distributed and hasattr(model, "no_sync") else contextlib.nullcontext()
            with sync_ctx:
                for idx, item in enumerate(new_items):
                    if idx > 0:
                        elapsed_ms = (time.perf_counter() - local_start) * 1000.0
                        if elapsed_ms >= deadline_ms:
                            break
                    # Accumulate unscaled gradients; divide by actual global executed count after all_reduce.
                    micro_times.append(run_micro(item, accumulate=1))
                    execute.append(item)
            _synchronize_device(torch, device)
            local_compute_ms = (time.perf_counter() - local_start) * 1000.0
            executed = len(execute)
            step_dropped = args.micro_batches - executed
            dropped_total += step_dropped
            if global_step >= args.warmup_steps:
                measured_dropped += step_dropped
            comm_start = time.perf_counter()
            if distributed:
                count_tensor = torch.tensor([executed], dtype=torch.float32, device=device)
                torch.distributed.all_reduce(count_tensor, op=torch.distributed.ReduceOp.SUM)
                cluster_executed = int(round(float(count_tensor.item())))
                denom = max(1, cluster_executed)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                        parameter.grad.div_(denom)
                _synchronize_device(torch, device)
            else:
                cluster_executed = executed
                denom = max(1, executed)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(denom)
            comm_ms = (time.perf_counter() - comm_start) * 1000.0
        else:
            if args.mode == "dropcompute":
                # Heavy-first by predicted step time; defer one per rank.
                new_items.sort(key=lambda it: float(it["assignment"].predicted_step_time_ms), reverse=True)
                dropped = new_items[0]
                deferred = new_items[1:]
                if queue:
                    deferred = deferred + [queue.pop(0)]
                queue.append(dropped)
                execute = deferred
                step_dropped = 1
                dropped_total += 1
                if global_step >= args.warmup_steps:
                    measured_dropped += 1
            else:
                execute = new_items
                step_dropped = 0

            executed = len(execute)
            cluster_executed = executed * world_size
            micro_times = []
            local_start = time.perf_counter()
            sync_ctx = model.no_sync() if distributed and hasattr(model, "no_sync") else contextlib.nullcontext()
            with sync_ctx:
                for item in execute:
                    micro_times.append(run_micro(item, accumulate=executed))
            _synchronize_device(torch, device)
            local_compute_ms = (time.perf_counter() - local_start) * 1000.0
            comm_start = time.perf_counter()
            if distributed:
                world = torch.distributed.get_world_size()
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                        parameter.grad.div_(world)
                _synchronize_device(torch, device)
            comm_ms = (time.perf_counter() - comm_start) * 1000.0
        opt_start = time.perf_counter()
        optimizer.step()
        _synchronize_device(torch, device)
        opt_ms = (time.perf_counter() - opt_start) * 1000.0
        local_total_ms = (time.perf_counter() - local_start) * 1000.0
        global_step_ms = _global_max_float(torch, local_total_ms, device) if distributed else local_total_ms
        peak_mb = _max_memory_allocated_mb(torch, device)

        for item, micro_ms in zip(execute, micro_times):
            assignment = item["assignment"]
            micro_rows.append(
                {
                    "global_step": global_step,
                    "seed": args.seed,
                    "mode": args.mode,
                    "bucket_id": assignment.bucket_id,
                    "origin": item["origin"],
                    "micro_ms": round(micro_ms, 6),
                    "predicted_step_time_ms": float(assignment.predicted_step_time_ms),
                }
            )
            bucket_counts[assignment.bucket_id] += 1
        row = {
            "global_step": global_step,
            "executed_micro_batches": executed,
            "cluster_executed_micro_batches": cluster_executed,
            "dropped": step_dropped,
            "queue_len": len(queue) if args.mode == "dropcompute" else 0,
            "deadline_ms": round(deadline_ms, 4) if deadline_ms is not None else None,
            "local_compute_ms": round(local_compute_ms, 6),
            "comm_ms": round(comm_ms, 6),
            "opt_ms": round(opt_ms, 6),
            "local_total_ms": round(local_total_ms, 6),
            "global_step_ms": round(global_step_ms, 6),
            "idle_ms": round(max(0.0, global_step_ms - local_total_ms), 6),
            "peak_memory_mb": round(peak_mb, 4),
            "micro_ms": [round(x, 6) for x in micro_times],
            "buckets": [item["assignment"].bucket_id for item in execute],
        }
        step_rows.append(row)
        if global_step >= args.warmup_steps:
            measured_samples += executed

    # Process the one queued sample at the end (all ranks drop exactly one).
    if args.mode == "dropcompute" and queue:
        item = queue.pop(0)
        optimizer.zero_grad(set_to_none=True)
        local_start = time.perf_counter()
        sync_ctx = model.no_sync() if distributed and hasattr(model, "no_sync") else contextlib.nullcontext()
        with sync_ctx:
            micro_ms = run_micro(item, accumulate=1)
        if distributed:
            world = torch.distributed.get_world_size()
            for parameter in model.parameters():
                if parameter.grad is not None:
                    torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                    parameter.grad.div_(world)
        optimizer.step()
        _synchronize_device(torch, device)
        local_total_ms = (time.perf_counter() - local_start) * 1000.0
        global_step_ms = _global_max_float(torch, local_total_ms, device) if distributed else local_total_ms
        step_rows.append(
            {
                "global_step": args.steps,
                "executed_micro_batches": 1,
                "dropped": 0,
                "queue_len": 0,
                "local_total_ms": round(local_total_ms, 6),
                "global_step_ms": round(global_step_ms, 6),
                "idle_ms": round(max(0.0, global_step_ms - local_total_ms), 6),
                "peak_memory_mb": round(_max_memory_allocated_mb(torch, device), 4),
                "micro_ms": [round(micro_ms, 6)],
                "buckets": [item["assignment"].bucket_id],
                "catch_up": True,
            }
        )
        bucket_counts[item["assignment"].bucket_id] += 1
        micro_rows.append(
            {
                "global_step": args.steps,
                "seed": args.seed,
                "mode": args.mode,
                "bucket_id": item["assignment"].bucket_id,
                "origin": "catch_up",
                "micro_ms": round(micro_ms, 6),
                "predicted_step_time_ms": float(item["assignment"].predicted_step_time_ms),
            }
        )
        if measured_start is not None:
            measured_samples += 1

    if measured_start is not None:
        measured_wall = time.perf_counter() - measured_start

    measured_rows = [r for r in step_rows if r["global_step"] >= args.warmup_steps]
    measured_steps = [r["global_step_ms"] for r in measured_rows]
    micro_times = [r["micro_ms"] for r in micro_rows if r["global_step"] >= args.warmup_steps]

    def pct(values: list[float], p: float) -> float:
        values = sorted(values)
        if not values:
            return 0.0
        idx = p / 100.0 * (len(values) - 1)
        lo = int(idx)
        hi = min(lo + 1, len(values) - 1)
        frac = idx - lo
        return values[lo] * (1 - frac) + values[hi] * frac

    # Aggregate global bucket counts across all ranks for true cluster KL drift
    global_bucket_counts: Counter[str] = Counter(bucket_counts)
    if distributed:
        gathered_counts: list[Any] = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(gathered_counts, dict(bucket_counts))
        global_bucket_counts = Counter()
        for item in gathered_counts:
            if isinstance(item, dict):
                global_bucket_counts.update({str(k): int(v) for k, v in item.items()})

    import math as _math
    ref_p = {b.bucket_id: b.target_probability for b in buckets}
    tot_global = sum(global_bucket_counts.values())
    global_kl = 0.0
    global_md = 0.0
    if tot_global > 0:
        for bid, p in ref_p.items():
            q = global_bucket_counts[bid] / tot_global
            global_md = max(global_md, abs(q - p))
            if q > 0 and p > 0:
                global_kl += q * _math.log(q / p)

    # Aggregate exact per-rank measured samples and dropped counts across all ranks.
    global_measured_samples = measured_samples
    global_measured_dropped = measured_dropped
    global_dropped_total = dropped_total
    if distributed:
        gathered_stats: list[Any] = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(
            gathered_stats,
            {
                "measured_samples": int(measured_samples),
                "measured_dropped": int(measured_dropped),
                "dropped_total": int(dropped_total),
            },
        )
        global_measured_samples = sum(int(s["measured_samples"]) for s in gathered_stats if isinstance(s, dict))
        global_measured_dropped = sum(int(s["measured_dropped"]) for s in gathered_stats if isinstance(s, dict))
        global_dropped_total = sum(int(s["dropped_total"]) for s in gathered_stats if isinstance(s, dict))

    cluster_iph = (global_measured_samples / measured_wall * 3600.0) if measured_wall > 0 else 0.0
    per_rank_sph = cluster_iph / world_size
    num_measured_steps = len(measured_steps)
    mean_cluster_eff_batch = (global_measured_samples / num_measured_steps) if num_measured_steps > 0 else 0.0
    mean_rank_eff_batch = mean_cluster_eff_batch / world_size
    planned_measured_micros = num_measured_steps * world_size * args.micro_batches
    if args.mode == "dropcompute_deadline":
        dropped_fraction = (
            global_measured_dropped / planned_measured_micros if planned_measured_micros > 0 else 0.0
        )
        legacy_drop_fraction = dropped_fraction
        mode_note = (
            "original deadline-based DropCompute (Giladi et al., NeurIPS 2023): "
            "matched_random + per-step runtime deadline truncation without deferral; "
            "dynamic effective batch size; global cluster throughput & KL"
        )
    elif args.mode == "dropcompute":
        dropped_fraction = 0.0
        legacy_drop_fraction = 1.0 / args.micro_batches
        mode_note = (
            "fixed-B deferral adaptation of DropCompute (matched_random + 1-step heavy-microbatch queue); "
            "constant effective batch size; calibrated costs; global cluster throughput & KL"
        )
    else:
        dropped_fraction = 0.0
        legacy_drop_fraction = 0.0
        mode_note = (
            "ShapeBalancer (B=4) with calibrated costs, wave cost cohesion, "
            "and receding-horizon lookahead; global cluster throughput & KL"
        )

    summary = {
        "mode": args.mode,
        "seed": args.seed,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "world_size": world_size,
        "micro_batches": args.micro_batches,
        "deadline_ms": deadline_ms,
        "deadline_ratio": args.deadline_ratio if args.mode == "dropcompute_deadline" else None,
        "drop_fraction": legacy_drop_fraction,
        "dropped_fraction": dropped_fraction,
        "mean_effective_batch_per_rank": mean_rank_eff_batch,
        "mean_cluster_effective_batch": mean_cluster_eff_batch,
        "model_class": _model_label(config.model_family, config.official_model),
        "backend": str(device.type),
        "execution_max_image_size": args.execution_max_image_size,
        "measured_samples": measured_samples,
        "global_measured_samples": global_measured_samples,
        "measured_wall_time_s": measured_wall,
        "samples_per_hour": per_rank_sph,
        "cluster_images_per_hour": cluster_iph,
        "step_times_ms": measured_steps,
        "mean_step_ms": statistics.mean(measured_steps) if measured_steps else 0.0,
        "p50_step_ms": pct(measured_steps, 50),
        "p95_step_ms": pct(measured_steps, 95),
        "p99_step_ms": pct(measured_steps, 99),
        "mean_micro_ms": statistics.mean(micro_times) if micro_times else 0.0,
        "p99_micro_ms": pct(micro_times, 99),
        "peak_memory_mb": max((r["peak_memory_mb"] for r in measured_rows), default=0.0),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "global_bucket_counts": dict(sorted(global_bucket_counts.items())),
        "global_kl_drift": global_kl,
        "global_max_drift": global_md,
        "dropped_micro_batches": global_dropped_total if is_dc else 0,
        "measured_dropped_micro_batches": global_measured_dropped if is_dc else 0,
        "measured_steps": num_measured_steps,
        "note": mode_note,
    }

    if rank == 0:
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        (args.output_dir / "steps.jsonl").write_text(
            "\n".join(json.dumps(r) for r in step_rows) + "\n", encoding="utf-8"
        )
        (args.output_dir / "micro.jsonl").write_text(
            "\n".join(json.dumps(r) for r in micro_rows) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    if distributed:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())