"""Run targeted E5 ablations for controller, MPC, and meta warmup."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

from shape_balancer.controller import AdaptiveController, ControllerConfig
from shape_balancer.cost_model import (
    AnalyticalPrior,
    CostFeatures,
    HardwareDescriptor,
    MetaCalibratedCostModel,
    OnlineCalibratedCostModel,
    ProfileRecord,
)
from shape_balancer.scheduler import Assignment, BucketSpec, SchedulerConfig, ShapeAwareScheduler
from shape_balancer.shapes import ShapeSpec
from shape_balancer.workloads import load_workload
from tools.run_e4_cost_model import discover_default_profiles


def run_targeted_e5(
    *,
    steps: int,
    seeds: list[int],
    world_size: int,
    few_shot_values: list[int],
    per_file_limit: int,
) -> dict[str, Any]:
    return {
        "experiment": "E5 targeted ablation",
        "config": {
            "steps": steps,
            "seeds": seeds,
            "world_size": world_size,
            "few_shot_values": few_shot_values,
            "per_file_limit": per_file_limit,
            "video_packing_scope": "reused from E3 V1/V6/V7; not rerun here",
        },
        "a3_controller": run_a3_controller(steps=steps, seeds=seeds, world_size=world_size),
        "a4_mpc": run_a4_mpc(steps=steps, seeds=seeds, world_size=world_size),
        "a5_meta_warmup": run_a5_meta_warmup(few_shot_values=few_shot_values, per_file_limit=per_file_limit),
        "a7_memory_fallback": run_a7_memory_fallback(steps=steps, seeds=seeds, world_size=world_size),
    }


def run_a3_controller(*, steps: int, seeds: list[int], world_size: int) -> list[dict[str, Any]]:
    rows = []
    scenarios = [
        {
            "workload": "drift",
            "full_variant": "full_controller",
            "allow_batch_growth": True,
            "use_mpc": True,
            "device_memory_limit_mb": 18_000.0,
        },
        {
            "workload": "burst",
            "full_variant": "full_controller",
            "allow_batch_growth": True,
            "use_mpc": True,
            "device_memory_limit_mb": 18_000.0,
        },
        {
            "workload": "tail-relief",
            "full_variant": "full_controller_tail",
            "allow_batch_growth": False,
            "use_mpc": False,
            "device_memory_limit_mb": 24_000.0,
        },
    ]
    for scenario in scenarios:
        for controller_enabled in [False, True]:
            summaries = []
            for seed in seeds:
                summary = _run_controller_stress(
                    scenario["workload"],
                    steps=steps,
                    world_size=world_size,
                    seed=seed,
                    controller_enabled=controller_enabled,
                    use_mpc=bool(scenario["use_mpc"]),
                    allow_batch_growth=bool(scenario["allow_batch_growth"]),
                    device_memory_limit_mb=float(scenario["device_memory_limit_mb"]),
                    update_interval=5 if scenario["workload"] == "tail-relief" else max(20, steps // 6),
                )
                summaries.append(summary)
            rows.append(
                _aggregate(
                    str(scenario["full_variant"]) if controller_enabled else "no_controller",
                    summaries,
                    extra={
                        "ablation": "A3",
                        "workload": str(scenario["workload"]),
                        "component": "adaptive controller",
                    },
                )
            )
    return rows


def run_a4_mpc(*, steps: int, seeds: list[int], world_size: int) -> list[dict[str, Any]]:
    rows = []
    for workload in ["long-tail", "drift", "burst"]:
        for use_mpc in [False, True]:
            summaries = []
            for seed in seeds:
                summary = _run_controller_stress(
                    workload,
                    steps=steps,
                    world_size=world_size,
                    seed=seed,
                    controller_enabled=True,
                    use_mpc=use_mpc,
                    allow_batch_growth=True,
                    device_memory_limit_mb=18_000.0,
                    update_interval=max(20, steps // 6),
                )
                summaries.append(summary)
            rows.append(
                _aggregate(
                    "mpc" if use_mpc else "heuristic",
                    summaries,
                    extra={
                        "ablation": "A4",
                        "workload": workload,
                        "component": "MPC controller",
                    },
                )
            )
    return rows


def run_a5_meta_warmup(*, few_shot_values: list[int], per_file_limit: int) -> list[dict[str, Any]]:
    rows = [row for row in discover_default_profiles(Path.cwd(), per_file_limit) if row.domain == "image"]
    if len({row.hardware for row in rows}) < 2:
        raise ValueError("A5 requires image profiles from at least two hardware targets")

    output = []
    for few_shot in few_shot_values:
        train, adapt, test = _split_transfer_rows(rows, few_shot=few_shot, seed=2026)
        c2 = OnlineCalibratedCostModel(
            min_records=1,
            refit_interval=max(1, len(adapt)),
            ridge_alpha=0.05,
            min_scale=0.001,
            max_scale=8.0,
        )
        for item in adapt:
            c2.observe(item.record)
        c2.fit()

        c6 = MetaCalibratedCostModel(
            hardware=HardwareDescriptor.for_name("910b"),
            learning_rate=0.16,
            min_scale=0.001,
            max_scale=8.0,
        )
        episodes = [[item.record for item in episode[:200]] for episode in _episodes(train)]
        c6.meta_pretrain(episodes, inner_steps=8, meta_step=0.18)
        c6.adapt([item.record for item in adapt], steps=100)

        for variant, label, predict in [
            ("no_meta_ridge", "A5 no meta warmup: from-scratch ridge", lambda item: c2.predict(item.record.features)),
            ("meta_warmup", "Full: meta-pretrained warmup + few-shot adapt", lambda item: c6.predict(item.record.features)),
        ]:
            output.append(
                _evaluate_transfer(
                    variant,
                    label,
                    test,
                    predict,
                    extra={
                        "ablation": "A5",
                        "component": "meta warmup",
                        "few_shot_records": len(adapt),
                        "train_records": len(train),
                    },
                )
            )
    return output


def run_a7_memory_fallback(*, steps: int, seeds: list[int], world_size: int) -> list[dict[str, Any]]:
    rows = []
    for enabled in [False, True]:
        summaries = [
            _run_memory_fallback_stress(
                steps=steps,
                world_size=world_size,
                seed=seed,
                fallback_enabled=enabled,
                device_memory_limit_mb=18_000.0,
            )
            for seed in seeds
        ]
        rows.append(
            _aggregate_metrics(
                "memory_fallback" if enabled else "no_memory_fallback",
                summaries,
                [
                    "oom_rate_pct",
                    "memory_violation_steps",
                    "mean_peak_memory_mb",
                    "max_peak_memory_mb",
                    "mean_effective_batch_size",
                    "mean_gradient_accumulation",
                    "planned_steps",
                ],
                extra={
                    "ablation": "A7",
                    "workload": "memory-pressure",
                    "component": "memory-aware fallback",
                },
            )
        )
    return rows


def write_outputs(results: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "E5_TARGETED_ABLATION_RESULTS.json"
    markdown_path = output_dir / "E5_TARGETED_ABLATION_RESULTS.md"
    json_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    markdown_path.write_text(render_markdown(results), encoding="utf-8")
    return {"json": json_path, "markdown": markdown_path}


def print_results(results: dict[str, Any]) -> None:
    print("E5 Targeted Ablation Results")
    print(json.dumps(results["config"], indent=2, sort_keys=True))
    print("\nA3 controller targeted stress")
    _print_controller_rows(results["a3_controller"])
    print("\nA4 MPC targeted stress")
    _print_controller_rows(results["a4_mpc"])
    print("\nA5 meta warmup targeted transfer")
    print(f"{'variant':<16} {'few_shot':>8} {'step_mape%':>12} {'mem_mape%':>11} {'lat_us':>10} {'test':>6}")
    for row in results["a5_meta_warmup"]:
        print(
            f"{row['variant']:<16} {row['few_shot_records']:>8} {row['step_time_mape_pct']:>12.4f} "
            f"{row['peak_mem_mape_pct']:>11.4f} {row['predict_latency_us']:>10.4f} {row['test_records']:>6}"
        )
    print("\nA7 memory fallback")
    print(f"{'variant':<20} {'oom%':>10} {'viol_steps':>11} {'peak_mb':>10} {'eff_bs':>8} {'grad_accum':>10}")
    for row in results["a7_memory_fallback"]:
        print(
            f"{row['variant']:<20} {row['oom_rate_pct']['mean']:>10.4f} "
            f"{row['memory_violation_steps']['mean']:>11.2f} {row['max_peak_memory_mb']['mean']:>10.2f} "
            f"{row['mean_effective_batch_size']['mean']:>8.2f} {row['mean_gradient_accumulation']['mean']:>10.2f}"
        )


def render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# E5 Targeted Ablation Results",
        "",
        "Video packing is reused from E3 V1/V6/V7 and is intentionally not rerun here.",
        "",
        "## Config",
        "",
        "```json",
        json.dumps(results["config"], indent=2, sort_keys=True),
        "```",
        "",
    ]
    lines.extend(_controller_table("A3 Controller Drift/Burst", results["a3_controller"]))
    lines.extend(_controller_table("A4 MPC Conflict Workloads", results["a4_mpc"]))
    lines.extend(
        [
            "## A5 Meta Warmup Few-Shot Transfer",
            "",
            "| Variant | Few-shot | Step MAPE % | Peak Mem MAPE % | Predict latency us | Test records |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in results["a5_meta_warmup"]:
        lines.append(
            f"| {row['variant']} | {row['few_shot_records']} | {row['step_time_mape_pct']:.4f} | "
            f"{row['peak_mem_mape_pct']:.4f} | {row['predict_latency_us']:.4f} | {row['test_records']} |"
        )
    lines.extend(
        [
            "",
            "## A7 Memory-Aware Fallback",
            "",
            "| Variant | OOM rate % | Violation steps | Mean peak MB | Max peak MB | Effective batch | Grad accum |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in results["a7_memory_fallback"]:
        lines.append(
            f"| {row['variant']} | {_fmt(row['oom_rate_pct'])} | {_fmt(row['memory_violation_steps'])} | "
            f"{_fmt(row['mean_peak_memory_mb'])} | {_fmt(row['max_peak_memory_mb'])} | "
            f"{_fmt(row['mean_effective_batch_size'])} | {_fmt(row['mean_gradient_accumulation'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--few-shot-values", type=int, nargs="+", default=[6, 30, 60])
    parser.add_argument("--per-file-limit", type=int, default=800)
    args = parser.parse_args(argv)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("artifacts") / f"e5_targeted_ablation_{stamp}"
    results = run_targeted_e5(
        steps=args.steps,
        seeds=args.seeds,
        world_size=args.world_size,
        few_shot_values=args.few_shot_values,
        per_file_limit=args.per_file_limit,
    )
    paths = write_outputs(results, output_dir)
    print_results(results)
    print(f"output_dir={output_dir}")
    print(f"json={paths['json']}")
    print(f"markdown={paths['markdown']}")
    return 0


def _run_controller_stress(
    workload_name: str,
    *,
    steps: int,
    world_size: int,
    seed: int,
    controller_enabled: bool,
    use_mpc: bool,
    allow_batch_growth: bool,
    device_memory_limit_mb: float,
    update_interval: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    buckets = _controller_workload(workload_name)
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=OnlineCalibratedCostModel(),
        config=SchedulerConfig(world_size=world_size, lookahead_horizon=4, device_memory_limit_mb=device_memory_limit_mb),
    )
    controller = AdaptiveController(
        ControllerConfig(
            update_interval=update_interval,
            use_mpc=use_mpc,
            allow_probability_adaptation=False,
            allow_batch_growth=allow_batch_growth,
            mpc_beam_width=16,
            throughput_weight=1.0,
            p99_weight=3.0,
            kl_weight=3.0,
        )
    )
    truth = AnalyticalPrior()
    records: list[ProfileRecord] = []
    step_times: list[float] = []
    step_max_buckets: list[str] = []
    update_timings: list[float] = []
    decisions = 0
    target_after_drift = None
    adaptation_step = None
    window = deque(maxlen=50)

    for step in range(steps):
        _apply_workload_event(workload_name, scheduler.buckets, step, steps)
        assignments = scheduler.plan_step()
        step_records, step_time = _simulate(assignments, scheduler.buckets, truth, rng)
        records.extend(step_records)
        step_times.append(step_time)
        step_max_buckets.append(max(step_records, key=lambda record: record.observed_step_time_ms).bucket_id)
        window.append(step_time)

        for record in step_records:
            scheduler.observe(record)
            if controller_enabled:
                controller.observe(record)

        if workload_name == "drift" and step == steps // 2:
            target_after_drift = statistics.mean(step_times[max(0, step - 100) : step])
        if target_after_drift and adaptation_step is None and step > steps // 2 + 10:
            if statistics.mean(window) <= target_after_drift * 1.05:
                adaptation_step = step - steps // 2

        if controller_enabled and controller.should_update(scheduler.step):
            start = time.perf_counter()
            decision = controller.update(step=scheduler.step, buckets=scheduler.buckets, device_memory_limit_mb=device_memory_limit_mb)
            update_timings.append((time.perf_counter() - start) * 1000.0)
            if decision.changed:
                controller.apply(scheduler, decision)
                decisions += 1
            controller.reset_window()

    idle_values = [record.rank_idle_time_ms for record in records]
    post_start = min(update_interval, len(step_times) - 1) if len(step_times) > 1 else 0
    post_step_times = step_times[post_start:] or step_times
    step_max_counts = Counter(step_max_buckets)
    tail_max_steps = sum(count for bucket_id, count in step_max_counts.items() if "tail" in bucket_id or "vid" in bucket_id)
    return {
        "mean_step_time_ms": statistics.mean(step_times),
        "p95_step_time_ms": _percentile(step_times, 95.0),
        "p99_step_time_ms": _percentile(step_times, 99.0),
        "post_adaptation_p99_step_time_ms": _percentile(post_step_times, 99.0),
        "tail_step_max_share_pct": 100.0 * tail_max_steps / max(1, len(step_max_buckets)),
        "mean_idle_time_ms": statistics.mean(idle_values),
        "p95_idle_time_ms": _percentile(idle_values, 95.0),
        "peak_memory_mb": max(record.observed_peak_memory_mb or 0.0 for record in records),
        "latent_tokens_per_second": _tokens_per_second(records, step_times),
        "adaptation_steps": adaptation_step if adaptation_step is not None else steps,
        "controller_decisions": decisions,
        "update_ms": statistics.mean(update_timings) if update_timings else 0.0,
    }


def _run_memory_fallback_stress(
    *,
    steps: int,
    world_size: int,
    seed: int,
    fallback_enabled: bool,
    device_memory_limit_mb: float,
) -> dict[str, Any]:
    rng = random.Random(seed)
    truth = AnalyticalPrior()
    buckets = _memory_fallback_workload()
    scheduler = ShapeAwareScheduler(
        buckets,
        cost_model=OnlineCalibratedCostModel(),
        config=SchedulerConfig(
            world_size=world_size,
            lookahead_horizon=1,
            distribution_tolerance=1.0,
            device_memory_limit_mb=device_memory_limit_mb,
        ),
    )
    peak_memory_values: list[float] = []
    effective_batches: list[float] = []
    accumulations: list[float] = []
    violations = 0
    planned = 0

    for step in range(steps):
        if fallback_enabled:
            assignments = scheduler.plan_step()
        else:
            assignments = _plan_without_memory_fallback(scheduler, rng)
        planned += len(assignments)
        for assignment in assignments:
            prediction = truth.predict(
                assignment_features(
                    assignment,
                    batch_size=assignment.batch_size,
                    gradient_accumulation=assignment.gradient_accumulation,
                )
            )
            observed_memory = prediction.peak_memory_mb * rng.uniform(0.99, 1.01)
            peak_memory_values.append(observed_memory)
            effective_batches.append(float(assignment.batch_size))
            accumulations.append(float(assignment.gradient_accumulation))
            if prediction.peak_memory_mb > device_memory_limit_mb:
                violations += 1
            else:
                scheduler.observe(
                    ProfileRecord(
                        step=step,
                        bucket_id=assignment.bucket_id,
                        group_id=assignment.group_id,
                        features=assignment_features(assignment),
                        observed_step_time_ms=prediction.step_time_ms,
                        observed_peak_memory_mb=observed_memory,
                    )
                )

    return {
        "oom_rate_pct": 100.0 * violations / max(1, planned),
        "memory_violation_steps": violations,
        "mean_peak_memory_mb": statistics.mean(peak_memory_values),
        "max_peak_memory_mb": max(peak_memory_values),
        "mean_effective_batch_size": statistics.mean(effective_batches),
        "mean_gradient_accumulation": statistics.mean(accumulations),
        "planned_steps": planned,
    }


def _memory_fallback_workload() -> list[BucketSpec]:
    return [
        BucketSpec(
            "img_512_safe",
            ShapeSpec("image", 512, 512, name="512x512"),
            target_probability=0.45,
            batch_size=4,
            min_batch_size=4,
            max_batch_size=4,
        ),
        BucketSpec(
            "vid_32_720p_pressure",
            ShapeSpec("video", 720, 1280, frames=32, name="32f_720p"),
            target_probability=0.30,
            batch_size=4,
            min_batch_size=1,
            max_batch_size=4,
            gradient_accumulation=1,
            max_gradient_accumulation=4,
            parallel_mode="dsp",
            sp_shards=4,
            dsp_enabled=True,
        ),
        BucketSpec(
            "img_2048_pressure",
            ShapeSpec("image", 2048, 2048, name="2048x2048"),
            target_probability=0.25,
            batch_size=4,
            min_batch_size=1,
            max_batch_size=4,
        ),
    ]


def _plan_without_memory_fallback(scheduler: ShapeAwareScheduler, rng: random.Random) -> list[Assignment]:
    plans = []
    for bucket in scheduler.buckets:
        if not bucket.enabled or bucket.target_probability <= 0:
            continue
        features = bucket.features()
        prediction = scheduler.cost_model.predict(features)
        plans.append((bucket, features, prediction))
    if not plans:
        raise RuntimeError("no enabled bucket")
    assignments: list[Assignment] = []
    for group_id in range(scheduler.config.group_count):
        bucket, features, prediction = _weighted_memory_plan(plans, rng)
        assignments.append(
            Assignment(
                step=scheduler.step,
                group_id=group_id,
                rank_ids=(group_id,),
                bucket_id=bucket.bucket_id,
                shape=bucket.shape,
                batch_size=features.batch_size,
                gradient_accumulation=features.gradient_accumulation,
                predicted_step_time_ms=prediction.step_time_ms,
                predicted_peak_memory_mb=prediction.peak_memory_mb,
                parallel_mode=bucket.parallel_mode,
                sp_shards=bucket.sp_shards,
                dsp_enabled=bucket.dsp_enabled,
                model_type=bucket.metadata.get("model_type", "conv3d"),
            )
        )
    scheduler.step += 1
    scheduler.total_assignments += len(assignments)
    scheduler.bucket_counts.update(assignment.bucket_id for assignment in assignments)
    return assignments


def _weighted_memory_plan(
    plans: list[tuple[BucketSpec, CostFeatures, Any]],
    rng: random.Random,
) -> tuple[BucketSpec, CostFeatures, Any]:
    total = sum(bucket.target_probability for bucket, _, _ in plans)
    draw = rng.random() * total
    cumulative = 0.0
    for bucket, features, prediction in plans:
        cumulative += bucket.target_probability
        if draw <= cumulative:
            return bucket, features, prediction
    return plans[-1]


def assignment_features(
    assignment: Assignment,
    *,
    batch_size: int | None = None,
    gradient_accumulation: int | None = None,
) -> CostFeatures:
    return CostFeatures(
        shape=assignment.shape,
        batch_size=batch_size or assignment.batch_size,
        model_type=assignment.model_type,
        parallel_mode=assignment.parallel_mode,
        sp_shards=assignment.sp_shards,
        dsp_enabled=assignment.dsp_enabled,
        gradient_accumulation=gradient_accumulation or assignment.gradient_accumulation,
    )


def _controller_workload(name: str) -> list[BucketSpec]:
    if name == "long-tail":
        return load_workload("long-tail")
    if name in {"drift", "burst"}:
        return load_workload("long-tail")
    if name == "tail-relief":
        return [
            BucketSpec(
                "img_512_square",
                load_workload("long-tail")[0].shape,
                target_probability=0.55,
                batch_size=8,
                min_batch_size=4,
                max_batch_size=8,
            ),
            BucketSpec(
                "img_896_portrait",
                load_workload("long-tail")[1].shape,
                target_probability=0.25,
                batch_size=4,
                min_batch_size=2,
                max_batch_size=4,
            ),
            BucketSpec(
                "vid_32_512_wide_tail",
                load_workload("long-tail")[-1].shape,
                target_probability=0.20,
                batch_size=4,
                min_batch_size=1,
                max_batch_size=4,
                gradient_accumulation=1,
                max_gradient_accumulation=1,
                parallel_mode="dsp",
                sp_shards=4,
                dsp_enabled=True,
            ),
        ]
    raise ValueError(name)


def _apply_workload_event(name: str, buckets: list[BucketSpec], step: int, steps: int) -> None:
    if name == "drift" and step == steps // 2:
        equal = 1.0 / len(buckets)
        for bucket in buckets:
            bucket.target_probability = equal
    if name == "burst":
        in_burst = step % 200 >= 100
        for bucket in buckets:
            if bucket.bucket_id == "vid_32_512_wide":
                bucket.target_probability = 0.22 if in_burst else 0.03
            elif bucket.bucket_id == "img_512_square":
                bucket.target_probability = 0.36 if in_burst else 0.55
        total = sum(bucket.target_probability for bucket in buckets)
        for bucket in buckets:
            bucket.target_probability /= total


def _simulate(
    assignments: list[Assignment],
    buckets: list[BucketSpec],
    truth: AnalyticalPrior,
    rng: random.Random,
) -> tuple[list[ProfileRecord], float]:
    samples = []
    for assignment in assignments:
        bucket = next(bucket for bucket in buckets if bucket.bucket_id == assignment.bucket_id)
        features = bucket.features(batch_size=assignment.batch_size, gradient_accumulation=assignment.gradient_accumulation)
        prediction = truth.predict(features)
        stress = 1.0
        if "vid" in bucket.bucket_id:
            stress += 0.16
        if bucket.batch_size > bucket.min_batch_size:
            stress += 0.035 * (bucket.batch_size - bucket.min_batch_size)
        scale = 0.92 + (sum((i + 1) * ord(ch) for i, ch in enumerate(bucket.bucket_id)) % 29) / 100.0
        observed_time = prediction.step_time_ms * scale * stress * rng.uniform(0.96, 1.06)
        observed_memory = prediction.peak_memory_mb * rng.uniform(0.98, 1.03)
        samples.append((assignment, features, prediction, observed_time, observed_memory))
    step_time = max(row[3] for row in samples)
    records = []
    for assignment, features, prediction, observed_time, observed_memory in samples:
        idle = max(0.0, step_time - observed_time)
        records.append(
            ProfileRecord(
                step=assignment.step,
                bucket_id=assignment.bucket_id,
                group_id=assignment.group_id,
                features=features,
                observed_step_time_ms=observed_time,
                observed_peak_memory_mb=observed_memory,
                observed_compute_time_ms=prediction.compute_time_ms,
                observed_communication_time_ms=prediction.communication_time_ms,
                rank_idle_time_ms=idle,
                all_reduce_wait_ms=prediction.all_reduce_wait_ms + idle,
            )
        )
    return records, step_time


def _split_transfer_rows(rows: list[Any], *, few_shot: int, seed: int) -> tuple[list[Any], list[Any], list[Any]]:
    rng = random.Random(seed)
    train = [row for row in rows if row.hardware == "4090"]
    target = [row for row in rows if row.hardware == "910b"]
    grouped: dict[str, list[Any]] = {}
    for row in target:
        grouped.setdefault(row.record.bucket_id, []).append(row)
    adapt = []
    test = []
    for bucket_rows in grouped.values():
        shuffled = list(bucket_rows)
        rng.shuffle(shuffled)
        take = min(max(1, few_shot // max(1, len(grouped))), max(1, len(shuffled) // 5))
        adapt.extend(shuffled[:take])
        test.extend(shuffled[take:])
    return train, adapt, test


def _episodes(rows: list[Any]) -> list[list[Any]]:
    episodes: dict[tuple[str, str], list[Any]] = {}
    for row in rows:
        episodes.setdefault((row.hardware, row.workload), []).append(row)
    return list(episodes.values())


def _evaluate_transfer(variant: str, label: str, rows: list[Any], predict, *, extra: dict[str, Any]) -> dict[str, Any]:
    time_errors = []
    mem_errors = []
    bucket_time_errors: dict[str, list[float]] = {}
    start = time.perf_counter()
    for row in rows:
        prediction = predict(row)
        observed_time = row.record.observed_step_time_ms
        if observed_time > 0:
            time_error = abs(prediction.step_time_ms - observed_time) / observed_time
            time_errors.append(time_error)
            bucket_time_errors.setdefault(row.record.bucket_id, []).append(time_error)
        observed_mem = row.record.observed_peak_memory_mb
        if observed_mem and observed_mem > 0:
            mem_errors.append(abs(prediction.peak_memory_mb - observed_mem) / observed_mem)
    latency_us = (time.perf_counter() - start) * 1_000_000.0 / max(1, len(rows))
    return {
        "variant": variant,
        "label": label,
        "step_time_mape_pct": round(statistics.mean(time_errors) * 100.0 if time_errors else 0.0, 4),
        "peak_mem_mape_pct": round(statistics.mean(mem_errors) * 100.0 if mem_errors else 0.0, 4),
        "bucket_step_time_mape_pct": {
            bucket_id: round(statistics.mean(errors) * 100.0, 4)
            for bucket_id, errors in sorted(bucket_time_errors.items())
        },
        "predict_latency_us": round(latency_us, 4),
        "test_records": len(rows),
        **extra,
    }


def _aggregate(name: str, summaries: list[dict[str, Any]], *, extra: dict[str, Any]) -> dict[str, Any]:
    row = {"variant": name, **extra}
    for metric in [
        "mean_step_time_ms",
        "p95_step_time_ms",
        "p99_step_time_ms",
        "post_adaptation_p99_step_time_ms",
        "tail_step_max_share_pct",
        "mean_idle_time_ms",
        "p95_idle_time_ms",
        "peak_memory_mb",
        "latent_tokens_per_second",
        "adaptation_steps",
        "controller_decisions",
        "update_ms",
    ]:
        values = [float(summary[metric]) for summary in summaries]
        row[metric] = _mean_std(values)
    return row


def _aggregate_metrics(
    name: str,
    summaries: list[dict[str, Any]],
    metrics: list[str],
    *,
    extra: dict[str, Any],
) -> dict[str, Any]:
    row = {"variant": name, **extra}
    for metric in metrics:
        values = [float(summary[metric]) for summary in summaries]
        row[metric] = _mean_std(values)
    return row


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(values), 6) if values else 0.0,
        "std": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
    }


def _tokens_per_second(records: list[ProfileRecord], step_times: list[float]) -> float:
    total_tokens = sum(record.features.batch_size * record.features.shape.latent_tokens for record in records)
    return total_tokens / max(1e-9, sum(step_times) / 1000.0)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _controller_table(title: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| Workload | Variant | P99 ms | Throughput tokens/s | Mean idle ms | Adapt steps | Decisions | Update ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['workload']} | {row['variant']} | {_fmt(row['p99_step_time_ms'])} | "
            f"{_fmt(row['latent_tokens_per_second'])} | {_fmt(row['mean_idle_time_ms'])} | "
            f"{_fmt(row['adaptation_steps'])} | {_fmt(row['controller_decisions'])} | {_fmt(row['update_ms'])} |"
        )
    lines.append("")
    return lines


def _print_controller_rows(rows: list[dict[str, Any]]) -> None:
    print(f"{'workload':<10} {'variant':<16} {'p99_ms':>12} {'tokens/s':>14} {'idle_ms':>10} {'adapt':>8} {'decisions':>10}")
    for row in rows:
        print(
            f"{row['workload']:<10} {row['variant']:<16} {row['p99_step_time_ms']['mean']:>12.4f} "
            f"{row['latent_tokens_per_second']['mean']:>14.2f} {row['mean_idle_time_ms']['mean']:>10.4f} "
            f"{row['adaptation_steps']['mean']:>8.2f} {row['controller_decisions']['mean']:>10.2f}"
        )


def _fmt(value: dict[str, float]) -> str:
    return f"{value['mean']:.6g} +/- {value.get('std', 0.0):.6g}"


if __name__ == "__main__":
    raise SystemExit(main())
