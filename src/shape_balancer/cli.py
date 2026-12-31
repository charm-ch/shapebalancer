"""Command-line entry points for the ShapeBalancer artifact."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

from shape_balancer.benchmark import run_comparison
from shape_balancer.cost_model import OnlineCalibratedCostModel
from shape_balancer.final_models import FinalE1Config, run_final_e1_training
from shape_balancer.metadata import load_metadata, records_to_buckets, scan_media, write_metadata
from shape_balancer.profiler import JSONLProfileWriter
from shape_balancer.replay import load_replay_buckets, run_replay_comparison
from shape_balancer.scheduler import SchedulerConfig, ShapeAwareScheduler
from shape_balancer.torch_training import ActualTrainConfig, run_actual_training
from shape_balancer.workloads import WORKLOADS, load_workload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shape-balancer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic = subparsers.add_parser("synthetic", help="run synthetic random-vs-ShapeBalancer benchmark")
    _add_common_args(synthetic)
    synthetic.add_argument("--profile-out", type=Path, default=None, help="write ShapeBalancer records as JSONL")
    synthetic.add_argument("--json", action="store_true", help="print machine-readable JSON")

    plan = subparsers.add_parser("plan", help="print planned group assignments")
    _add_common_args(plan)
    plan.add_argument("--json", action="store_true", help="print assignments as JSON")

    scan = subparsers.add_parser("scan-media", help="scan real image/video files into metadata JSONL")
    scan.add_argument("roots", nargs="+", help="files or directories to scan")
    scan.add_argument("--output", type=Path, required=True, help="metadata JSONL output path")
    scan.add_argument("--limit", type=int, default=None)
    scan.add_argument("--no-recursive", action="store_true")
    scan.add_argument("--json", action="store_true", help="print machine-readable summary")

    inspect = subparsers.add_parser("inspect-metadata", help="show buckets derived from metadata")
    inspect.add_argument("--metadata", type=Path, required=True)
    inspect.add_argument("--max-buckets", type=int, default=12)
    inspect.add_argument("--json", action="store_true")

    train = subparsers.add_parser("train-actual", help="run metadata-driven PyTorch model training")
    train.add_argument("--metadata", type=Path, required=True)
    train.add_argument("--steps", type=int, default=20)
    train.add_argument("--world-size", type=int, default=1)
    train.add_argument("--ranks-per-group", type=int, default=1)
    train.add_argument("--device-memory-limit-mb", type=float, default=24_000.0)
    train.add_argument("--max-buckets", type=int, default=12)
    train.add_argument("--latent-channels", type=int, default=4)
    train.add_argument("--hidden-channels", type=int, default=24)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=1234)
    train.add_argument("--profile-out", type=Path, default=Path("artifacts/actual_train/profile.jsonl"))
    train.add_argument("--summary-out", type=Path, default=Path("artifacts/actual_train/summary.json"))
    train.add_argument("--distributed", action="store_true")
    train.add_argument("--compile-model", action="store_true")
    train.add_argument("--no-disable-cudnn", action="store_true")
    train.add_argument("--policy", choices=["shape_balancer", "random", "matched_random"], default="shape_balancer")
    train.add_argument("--controller-interval", type=int, default=20)
    train.add_argument("--warmup-profile-steps-per-bucket", type=int, default=0)

    final_e1 = subparsers.add_parser("train-final-e1", help="run PixArt/OpenSora-style final E1 transformer training")
    final_e1.add_argument("--metadata", type=Path, required=True)
    final_e1.add_argument("--model-family", choices=["pixart", "opensora"], required=True)
    final_e1.add_argument("--backend", choices=["auto", "cuda", "npu", "cpu"], default="auto")
    final_e1.add_argument("--steps", type=int, default=20)
    final_e1.add_argument("--world-size", type=int, default=1)
    final_e1.add_argument("--device-memory-limit-mb", type=float, default=24_000.0)
    final_e1.add_argument("--max-buckets", type=int, default=12)
    final_e1.add_argument("--max-image-size", type=int, default=1024)
    final_e1.add_argument("--max-video-size", type=int, default=768)
    final_e1.add_argument("--max-video-frames", type=int, default=32)
    final_e1.add_argument("--seed", type=int, default=2027)
    final_e1.add_argument("--profile-out", type=Path, default=Path("artifacts/e1_final/profile.jsonl"))
    final_e1.add_argument("--summary-out", type=Path, default=Path("artifacts/e1_final/summary.json"))
    final_e1.add_argument("--distributed", action="store_true")
    final_e1.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    final_e1.add_argument("--embed-dim", type=int, default=384)
    final_e1.add_argument("--depth", type=int, default=4)
    final_e1.add_argument("--num-heads", type=int, default=6)
    final_e1.add_argument("--patch-size", type=int, default=2)
    final_e1.add_argument("--temporal-patch-size", type=int, default=1)
    final_e1.add_argument("--text-tokens", type=int, default=77)
    final_e1.add_argument("--caption-channels-real", type=int, default=None, help=argparse.SUPPRESS)
    final_e1.add_argument("--caption-channels", type=int, default=128)
    final_e1.add_argument("--provider-caption-channels", type=int, default=None)
    final_e1.add_argument("--policy", choices=["random", "matched_random", "shape_balancer"], default="random")
    final_e1.add_argument("--vendor-repo", type=str, default="")
    final_e1.add_argument("--official-model", action="store_true")
    final_e1.add_argument("--pretrained-dir", type=str, default="")
    final_e1.add_argument("--pretrained-ckpt", type=str, default="")
    final_e1.add_argument("--batch-size-per-rank", type=int, default=1)
    final_e1.add_argument("--lookahead-horizon", type=int, default=1)
    final_e1.add_argument("--lookahead-beam-width", type=int, default=16)
    final_e1.add_argument("--strict-cost-matching", action="store_true")
    final_e1.add_argument("--controller-interval", type=int, default=0)
    final_e1.add_argument("--no-use-mpc", action="store_true")
    final_e1.add_argument("--use-meta-cost-model", action="store_true")
    final_e1.add_argument("--bucket-batch-autotune", action="store_true")
    final_e1.add_argument("--bucket-gradient-accumulation", type=int, default=0)
    final_e1.add_argument("--global-sample-assignment", action="store_true")
    final_e1.add_argument("--tail-window-steps", type=int, default=0)
    final_e1.add_argument("--tail-heavy-bucket-count", type=int, default=1)
    final_e1.add_argument("--execution-max-image-size", type=int, default=0)
    final_e1.add_argument("--distribution-tolerance", type=float, default=0.04)
    final_e1.add_argument("--distribution-window", type=int, default=1)
    final_e1.add_argument("--no-wave-cost-cohesion", action="store_true")
    final_e1.add_argument("--wave-deficit-trigger", type=float, default=0.0)
    final_e1.add_argument("--exact-wave-guard", action="store_true")
    final_e1.add_argument("--no-cost-calibration", action="store_true")
    final_e1.add_argument("--calibration-time-field", choices=["step_time", "compute_time"], default="step_time")
    final_e1.add_argument("--clamp-calibration-scale", action="store_true")
    final_e1.add_argument("--synthetic-input-mode", choices=["scaled_real", "legacy_tanh"], default="scaled_real")
    final_e1.add_argument("--no-check-finite-loss", action="store_true")
    final_e1.add_argument("--profile-comm-breakdown", action="store_true")
    final_e1.add_argument("--rebuild-after-warmup", action="store_true")
    final_e1.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    final_e1.add_argument("--learning-rate", type=float, default=1e-4)
    final_e1.add_argument("--grad-clip-norm", type=float, default=1.0)
    final_e1.add_argument("--checkpoint-out", type=Path, default=None)
    final_e1.add_argument("--checkpoint-in", type=Path, default=None)
    final_e1.add_argument("--eval-only", action="store_true")
    final_e1.add_argument("--warmup-profile-steps-per-bucket", type=int, default=0)

    replay = subparsers.add_parser("replay-profile", help="compare schedulers by replaying real profile records")
    replay.add_argument("--profile", type=Path, required=True, help="ShapeBalancer profile JSONL")
    replay.add_argument("--steps", type=int, default=200)
    replay.add_argument("--world-size", type=int, default=8)
    replay.add_argument("--seed", type=int, default=7)
    replay.add_argument("--noise", type=float, default=0.03)
    replay.add_argument(
        "--probability",
        action="append",
        default=[],
        metavar="BUCKET=VALUE",
        help="override bucket target probability; repeatable",
    )
    replay.add_argument("--summary-out", type=Path, default=None)
    replay.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "synthetic":
        return _cmd_synthetic(args)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "scan-media":
        return _cmd_scan_media(args)
    if args.command == "inspect-metadata":
        return _cmd_inspect_metadata(args)
    if args.command == "train-actual":
        return _cmd_train_actual(args)
    if args.command == "train-final-e1":
        return _cmd_train_final_e1(args)
    if args.command == "replay-profile":
        return _cmd_replay_profile(args)
    parser.error(f"unknown command: {args.command}")
    return 2


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="long-tail")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--ranks-per-group", type=int, default=1)
    parser.add_argument("--device-memory-limit-mb", type=float, default=24_000.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--controller-interval", type=int, default=100)
    parser.add_argument("--lookahead-horizon", type=int, default=1)


def _cmd_synthetic(args: argparse.Namespace) -> int:
    results = run_comparison(
        load_workload(args.workload),
        steps=args.steps,
        world_size=args.world_size,
        ranks_per_group=args.ranks_per_group,
        device_memory_limit_mb=args.device_memory_limit_mb,
        seed=args.seed,
        controller_interval=args.controller_interval,
        lookahead_horizon=args.lookahead_horizon,
    )
    if args.profile_out:
        with JSONLProfileWriter(args.profile_out) as writer:
            for record in results["shape_balancer"].records:
                writer.write(record)

    payload = {
        "workload": args.workload,
        "world_size": args.world_size,
        "ranks_per_group": args.ranks_per_group,
        "results": {name: run.summary.as_dict() for name, run in results.items()},
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_summary(payload)
    return 0


def _cmd_replay_profile(args: argparse.Namespace) -> int:
    probabilities = _parse_probability_overrides(args.probability)
    buckets = load_replay_buckets(args.profile, probabilities=probabilities)
    results = run_replay_comparison(
        buckets,
        steps=args.steps,
        world_size=args.world_size,
        seed=args.seed,
        noise=args.noise,
    )
    payload = {
        "profile": str(args.profile),
        "steps": args.steps,
        "world_size": args.world_size,
        "buckets": [
            {
                "bucket_id": bucket.bucket_id,
                "target_probability": round(bucket.target_probability, 5),
                "observed_step_time_ms": round(bucket.observed_step_time_ms, 4),
                "observed_peak_memory_mb": round(bucket.observed_peak_memory_mb, 4),
                "shape": bucket.shape.compact_dict(),
            }
            for bucket in buckets
        ],
        "results": {name: run.summary.as_dict() for name, run in results.items()},
        "improvements": _replay_improvements(results),
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"profile={payload['profile']} steps={args.steps} world_size={args.world_size}")
        for name, summary in payload["results"].items():
            print(
                f"  {name:<14} mean={summary['mean_step_time_ms']:<10} "
                f"p95={summary['p95_step_time_ms']:<10} idle={summary['mean_idle_time_ms']:<10} "
                f"tokens/s={summary['latent_tokens_per_second']:<10}"
            )
        for baseline, improvement in payload["improvements"].items():
            print(
                f"  vs {baseline:<11} mean_step_time={improvement['mean_step_time_reduction_pct']}% "
                f"p95={improvement['p95_step_time_reduction_pct']}% "
                f"idle={improvement['mean_idle_reduction_pct']}%"
            )
    return 0


def _parse_probability_overrides(values: list[str]) -> dict[str, float]:
    probabilities = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"invalid --probability value {value!r}; expected BUCKET=VALUE")
        key, raw = value.split("=", 1)
        probabilities[key] = float(raw)
    return probabilities


def _replay_improvements(results: dict[str, object]) -> dict[str, dict[str, float]]:
    shape = results["shape_balancer"].summary
    improvements = {}
    for name, run in results.items():
        if name == "shape_balancer":
            continue
        baseline = run.summary
        improvements[name] = {
            "mean_step_time_reduction_pct": _pct_reduction(baseline.mean_step_time_ms, shape.mean_step_time_ms),
            "p95_step_time_reduction_pct": _pct_reduction(baseline.p95_step_time_ms, shape.p95_step_time_ms),
            "mean_idle_reduction_pct": _pct_reduction(baseline.mean_idle_time_ms, shape.mean_idle_time_ms),
            "throughput_increase_pct": _pct_increase(
                baseline.latent_tokens_per_second,
                shape.latent_tokens_per_second,
            ),
        }
    return improvements


def _pct_reduction(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((before - after) / before * 100.0, 4)


def _pct_increase(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((after - before) / before * 100.0, 4)


def _cmd_scan_media(args: argparse.Namespace) -> int:
    records = scan_media(args.roots, limit=args.limit, recursive=not args.no_recursive)
    write_metadata(records, args.output)
    payload = {
        "output": str(args.output),
        "records": len(records),
        "images": sum(1 for record in records if record.media_type == "image"),
        "videos": sum(1 for record in records if record.media_type == "video"),
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"wrote {payload['records']} records "
            f"({payload['images']} images, {payload['videos']} videos) to {payload['output']}"
        )
    return 0


def _cmd_inspect_metadata(args: argparse.Namespace) -> int:
    records = load_metadata(args.metadata)
    buckets, grouped_records = records_to_buckets(records, max_buckets=args.max_buckets)
    payload = {
        "metadata": str(args.metadata),
        "records": len(records),
        "buckets": [
            {
                "bucket_id": bucket.bucket_id,
                "records": len(grouped_records[bucket.bucket_id]),
                "target_probability": round(bucket.target_probability, 5),
                "batch_size": bucket.batch_size,
                "shape": bucket.shape.compact_dict(),
                "parallel_mode": bucket.parallel_mode,
                "sp_shards": bucket.sp_shards,
            }
            for bucket in buckets
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"metadata={payload['metadata']} records={payload['records']} buckets={len(buckets)}")
        for bucket in payload["buckets"]:
            shape = bucket["shape"]
            print(
                f"  {bucket['bucket_id']:<28} records={bucket['records']:<4} "
                f"p={bucket['target_probability']:<7} batch={bucket['batch_size']:<2} "
                f"{shape['type']} {shape['frames']}x{shape['height']}x{shape['width']} "
                f"mode={bucket['parallel_mode']}/{bucket['sp_shards']}"
            )
    return 0


def _cmd_train_actual(args: argparse.Namespace) -> int:
    config = ActualTrainConfig(
        metadata_path=str(args.metadata),
        steps=args.steps,
        world_size=args.world_size,
        ranks_per_group=args.ranks_per_group,
        device_memory_limit_mb=args.device_memory_limit_mb,
        max_buckets=args.max_buckets,
        latent_channels=args.latent_channels,
        hidden_channels=args.hidden_channels,
        learning_rate=args.learning_rate,
        seed=args.seed,
        profile_out=str(args.profile_out),
        summary_out=str(args.summary_out),
        distributed=args.distributed,
        compile_model=args.compile_model,
        disable_cudnn=not args.no_disable_cudnn,
        policy=args.policy,
        controller_interval=args.controller_interval,
        warmup_profile_steps_per_bucket=args.warmup_profile_steps_per_bucket,
    )
    summary = run_actual_training(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary.as_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_train_final_e1(args: argparse.Namespace) -> int:
    config = FinalE1Config(
        metadata_path=str(args.metadata),
        model_family=args.model_family,
        backend=args.backend,
        steps=args.steps,
        world_size=args.world_size,
        device_memory_limit_mb=args.device_memory_limit_mb,
        max_buckets=args.max_buckets,
        max_image_size=args.max_image_size,
        max_video_size=args.max_video_size,
        max_video_frames=args.max_video_frames,
        seed=args.seed,
        profile_out=str(args.profile_out),
        summary_out=str(args.summary_out),
        distributed=args.distributed,
        precision=args.precision,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        temporal_patch_size=args.temporal_patch_size,
        text_tokens=args.text_tokens,
        caption_channels=args.caption_channels,
        provider_caption_channels=args.provider_caption_channels,
        policy=args.policy,
        vendor_repo=args.vendor_repo,
        official_model=args.official_model,
        pretrained_dir=args.pretrained_dir,
        pretrained_ckpt=args.pretrained_ckpt,
        batch_size_per_rank=args.batch_size_per_rank,
        lookahead_horizon=args.lookahead_horizon,
        lookahead_beam_width=args.lookahead_beam_width,
        strict_cost_matching=args.strict_cost_matching,
        controller_interval=args.controller_interval,
        use_mpc=not args.no_use_mpc,
        use_meta_cost_model=args.use_meta_cost_model,
        bucket_batch_autotune=args.bucket_batch_autotune,
        bucket_gradient_accumulation=args.bucket_gradient_accumulation,
        global_sample_assignment=args.global_sample_assignment,
        tail_window_steps=args.tail_window_steps,
        tail_heavy_bucket_count=args.tail_heavy_bucket_count,
        execution_max_image_size=args.execution_max_image_size,
        distribution_tolerance=args.distribution_tolerance,
        distribution_window=args.distribution_window,
        wave_cost_cohesion=not args.no_wave_cost_cohesion,
        wave_deficit_trigger=args.wave_deficit_trigger,
        exact_wave_guard=args.exact_wave_guard,
        enable_cost_calibration=not args.no_cost_calibration,
        calibration_time_field=args.calibration_time_field,
        clamp_calibration_scale=args.clamp_calibration_scale,
        synthetic_input_mode=args.synthetic_input_mode,
        check_finite_loss=not args.no_check_finite_loss,
        split_comm_timing=args.profile_comm_breakdown,
        rebuild_after_warmup=args.rebuild_after_warmup,
        optimizer=args.optimizer,
        learning_rate=args.learning_rate,
        grad_clip_norm=args.grad_clip_norm,
        checkpoint_out=str(args.checkpoint_out) if args.checkpoint_out else "",
        checkpoint_in=str(args.checkpoint_in) if args.checkpoint_in else "",
        eval_only=args.eval_only,
        warmup_profile_steps_per_bucket=args.warmup_profile_steps_per_bucket,
    )
    summary = run_final_e1_training(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    scheduler = ShapeAwareScheduler(
        load_workload(args.workload),
        cost_model=OnlineCalibratedCostModel(),
        config=SchedulerConfig(
            world_size=args.world_size,
            ranks_per_group=args.ranks_per_group,
            device_memory_limit_mb=args.device_memory_limit_mb,
            lookahead_horizon=args.lookahead_horizon,
        ),
    )
    steps = []
    for _ in range(args.steps):
        assignments = [assignment.as_dict() for assignment in scheduler.plan_step()]
        steps.append({"step": scheduler.step - 1, "assignments": assignments})

    if args.json:
        print(json.dumps(steps, indent=2, sort_keys=True))
    else:
        for step in steps:
            print(f"step {step['step']}")
            for item in step["assignments"]:
                ranks = ",".join(str(rank) for rank in item["rank_ids"])
                print(
                    "  "
                    f"group={item['group_id']} ranks={ranks} "
                    f"bucket={item['bucket_id']} batch={item['batch_size']} "
                    f"ga={item['gradient_accumulation']} "
                    f"pred={item['predicted_step_time_ms']:.1f}ms "
                    f"mem={item['predicted_peak_memory_mb']:.0f}MB"
                )
    return 0


def _print_summary(payload: dict[str, object]) -> None:
    print(
        f"workload={payload['workload']} "
        f"world_size={payload['world_size']} "
        f"ranks_per_group={payload['ranks_per_group']}"
    )
    print(
        "scheduler        mean_ms   p95_ms    p99_ms    idle_ms   p95_idle  "
        "tokens/s     peak_mem  updates"
    )
    results = payload["results"]
    assert isinstance(results, dict)
    for name in ("random", "shape_balancer"):
        row = results[name]
        print(
            f"{name:<15} "
            f"{row['mean_step_time_ms']:>7.1f} "
            f"{row['p95_step_time_ms']:>8.1f} "
            f"{row['p99_step_time_ms']:>8.1f} "
            f"{row['mean_idle_time_ms']:>8.1f} "
            f"{row['p95_idle_time_ms']:>9.1f} "
            f"{row['latent_tokens_per_second']:>10.0f} "
            f"{row['peak_memory_mb']:>9.0f} "
            f"{row['controller_updates']:>7}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
