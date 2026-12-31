#!/usr/bin/env python3
"""Run E2 image main-table experiments.

The runner executes the B1-B10 matrix from EXPERIMENT_PLAN.md using the
PixArt-style final training path.  It is intentionally metadata driven: if a
JourneyDB metadata file is available, pass it via --metadata; otherwise the
same runner can be used for the audited LAION bucket workload used during E1
bring-up.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from shape_balancer.distribution import distribution_guarantee
from shape_balancer.metadata import MediaRecord, load_metadata, records_to_buckets, write_metadata


@dataclass(frozen=True)
class E2System:
    system_id: str
    label: str
    metadata_variant: str
    policy: str
    max_buckets: int
    max_image_size: int
    batch_size_per_rank: int
    lookahead_horizon: int = 1
    strict_cost_matching: bool = False
    controller_interval: int = 0
    use_mpc: bool = True
    use_meta_cost_model: bool = False
    warmup_profile_steps_per_bucket: int = 0
    execution_max_image_size: int = 0
    bucket_batch_autotune: bool = False
    note: str = ""


SYSTEMS: dict[str, E2System] = {
    "B1": E2System("B1", "Fixed-resolution", "fixed512", "matched_random", 1, 512, 1),
    "B2": E2System("B2", "Manual bucket", "manual5", "matched_random", 5, 3072, 1),
    "B3": E2System("B3", "Profiled manual", "manual5", "matched_random", 5, 3072, 1, warmup_profile_steps_per_bucket=1, bucket_batch_autotune=True),
    "B4": E2System("B4", "Random per-rank", "base", "random", 12, 3072, 1),
    "B5": E2System("B5", "PixArt native bucket sampler", "base", "matched_random", 12, 3072, 1),
    "B6": E2System("B6", "Sequence packing proxy", "base", "matched_random", 12, 3072, 2),
    "B7": E2System("B7", "ShapeBalancer greedy-only", "base", "shape_balancer", 12, 3072, 1),
    "B8": E2System("B8", "+ Lookahead K=4", "base", "shape_balancer", 12, 3072, 1, lookahead_horizon=4),
    "B9": E2System(
        "B9",
        "Meta-learned HW cost",
        "base",
        "shape_balancer",
        12,
        3072,
        1,
        lookahead_horizon=4,
        strict_cost_matching=True,
        use_meta_cost_model=True,
        warmup_profile_steps_per_bucket=1,
    ),
    "B10": E2System(
        "B10",
        "ShapeBalancer full(+MPC)",
        "base",
        "shape_balancer",
        12,
        3072,
        1,
        lookahead_horizon=4,
        strict_cost_matching=True,
        use_meta_cost_model=True,
        controller_interval=20,
        use_mpc=True,
        warmup_profile_steps_per_bucket=1,
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--steps", type=int, default=1000, help="measurement steps after warmup")
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--backend", choices=["auto", "cuda", "npu", "cpu"], default="cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="sgd")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--device-memory-limit-mb", type=float, default=24_000.0)
    parser.add_argument("--train-module", default="shape_balancer.cli")
    parser.add_argument("--torchrun", default=None)
    parser.add_argument("--official-model", action="store_true")
    parser.add_argument("--pretrained-dir", default="")
    parser.add_argument("--vendor-repo", default="")
    parser.add_argument("--caption-channels", type=int, default=4096)
    parser.add_argument("--provider-caption-channels", type=int, default=4096)
    parser.add_argument("--text-tokens", type=int, default=120)
    parser.add_argument("--embed-dim", type=int, default=1152)
    parser.add_argument("--depth", type=int, default=28)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--continue-existing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quick", action="store_true", help="run one seed and at most 20 steps")
    args = parser.parse_args()

    if args.quick:
        args.steps = min(args.steps, 20)
        args.warmup_steps = 0
        args.seeds = args.seeds[:1]

    if args.torchrun is None:
        args.torchrun = [sys.executable, "-m", "torch.distributed.run"]
    elif isinstance(args.torchrun, str):
        args.torchrun = args.torchrun.split()

    output_dir = args.output_dir or Path("artifacts") / f"e2_image_main_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.official_model or not args.pretrained_dir:
        raise SystemExit("E2 real-weight runs require --official-model and --pretrained-dir")
    selected = [SYSTEMS[item] for item in args.systems]
    variants = prepare_metadata_variants(args.metadata, output_dir / "metadata")
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_metadata": str(args.metadata),
        "output_dir": str(output_dir),
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "seeds": args.seeds,
        "world_size": args.world_size,
        "official_model": args.official_model,
        "pretrained_dir": args.pretrained_dir,
        "systems": [system.system_id for system in selected],
        "runs": [],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    for system in selected:
        for seed in args.seeds:
            run_dir = output_dir / system.system_id / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            summary = run_dir / "summary.json"
            profile = run_dir / "profile.jsonl"
            command = build_command(args, system, variants[system.metadata_variant], seed, profile, summary)
            run_record = {
                "system": system.system_id,
                "label": system.label,
                "seed": seed,
                "metadata": str(variants[system.metadata_variant]),
                "run_dir": str(run_dir),
                "summary": str(summary),
                "command": command,
                "note": system.note,
            }
            manifest["runs"].append(run_record)
            (run_dir / "command.json").write_text(json.dumps(run_record, indent=2, sort_keys=True), encoding="utf-8")
            if args.continue_existing and summary.exists():
                continue
            if args.dry_run:
                print(" ".join(command), flush=True)
                continue
            print(f"[E2] running {system.system_id} seed={seed}", flush=True)
            env = os.environ.copy()
            env["PYTHONPATH"] = "src" + os.pathsep + env.get("PYTHONPATH", "")
            completed = subprocess.run(command, cwd=Path.cwd(), env=env, text=True)
            if completed.returncode != 0:
                raise SystemExit(completed.returncode)
            (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    results = summarize(output_dir, selected, args.seeds)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    (output_dir / "RESULTS.md").write_text(render_markdown(results), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "results": str(output_dir / "RESULTS.md")}, indent=2))
    return 0


def prepare_metadata_variants(source: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [record for record in load_metadata(source) if record.media_type == "image"]
    if not records:
        raise SystemExit(f"no image records in {source}")
    # E2 B2-B10 must use the same source metadata. Variant-specific resizing
    # would change the workload and confound scheduler-only comparisons.
    variants = {
        "base": records,
        "fixed512": [replace_shape(record, 512, 512) for record in records],
        "manual5": [manual_bucket(record) for record in records],
    }
    paths = {}
    for name, rows in variants.items():
        path = output_dir / f"{source.stem}_{name}.jsonl"
        write_metadata(rows, path)
        paths[name] = path
    return paths


def replace_shape(record: MediaRecord, height: int, width: int) -> MediaRecord:
    return MediaRecord(record.path, "image", height=height, width=width, frames=1, text_tokens=record.text_tokens)


def manual_bucket(record: MediaRecord) -> MediaRecord:
    # Five paper-style aspect buckets anchored at JourneyDB-native shapes so
    # manual bucketing changes the bucket mapping, not the data scale.
    buckets = (
        (1024, 1024),
        (1024, 1536),
        (1536, 1024),
        (896, 1600),
        (1536, 1536),
    )
    ratio = record.width / max(1, record.height)
    height, width = min(buckets, key=lambda item: abs((item[1] / item[0]) - ratio))
    return replace_shape(record, height, width)


def build_command(
    args: argparse.Namespace,
    system: E2System,
    metadata: Path,
    seed: int,
    profile: Path,
    summary: Path,
) -> list[str]:
    command = [
        *args.torchrun,
        "--standalone",
        "--nproc_per_node",
        str(args.world_size),
        "-m",
        args.train_module,
        "train-final-e1",
        "--metadata",
        str(metadata),
        "--model-family",
        "pixart",
        "--backend",
        args.backend,
        *(["--official-model"] if args.official_model else []),
        *(["--pretrained-dir", args.pretrained_dir] if args.pretrained_dir else []),
        *(["--vendor-repo", args.vendor_repo] if args.vendor_repo else []),
        "--caption-channels",
        str(args.caption_channels),
        "--provider-caption-channels",
        str(args.provider_caption_channels),
        "--text-tokens",
        str(args.text_tokens),
        "--steps",
        str(args.steps + args.warmup_steps),
        "--world-size",
        str(args.world_size),
        "--device-memory-limit-mb",
        str(args.device_memory_limit_mb),
        "--max-buckets",
        str(system.max_buckets),
        "--max-image-size",
        str(system.max_image_size),
        "--seed",
        str(seed),
        "--profile-out",
        str(profile),
        "--summary-out",
        str(summary),
        "--distributed",
        "--precision",
        args.precision,
        "--embed-dim",
        str(args.embed_dim),
        "--depth",
        str(args.depth),
        "--num-heads",
        str(args.num_heads),
        "--patch-size",
        str(args.patch_size),
        "--optimizer",
        args.optimizer,
        "--learning-rate",
        str(args.learning_rate),
        "--grad-clip-norm",
        str(args.grad_clip_norm),
        "--policy",
        system.policy,
        "--batch-size-per-rank",
        str(system.batch_size_per_rank),
        "--lookahead-horizon",
        str(system.lookahead_horizon),
        "--lookahead-beam-width",
        "16",
        "--controller-interval",
        str(system.controller_interval),
        "--warmup-profile-steps-per-bucket",
        str(system.warmup_profile_steps_per_bucket),
    ]
    if system.use_meta_cost_model:
        command.append("--use-meta-cost-model")
    if system.bucket_batch_autotune:
        command.append("--bucket-batch-autotune")
    if system.strict_cost_matching:
        command.append("--strict-cost-matching")
    if not system.use_mpc:
        command.append("--no-use-mpc")
    return command


def summarize(output_dir: Path, systems: list[E2System], seeds: list[int]) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    warmup_steps = int(manifest.get("warmup_steps") or 0)
    rows = []
    for system in systems:
        summaries = []
        for seed in seeds:
            path = output_dir / system.system_id / f"seed_{seed}" / "summary.json"
            if path.exists():
                summary = json.loads(path.read_text(encoding="utf-8"))
                command_path = output_dir / system.system_id / f"seed_{seed}" / "command.json"
                if command_path.exists():
                    command_record = json.loads(command_path.read_text(encoding="utf-8"))
                    summary["e2_metadata"] = command_record.get("metadata")
                summary["measurement_aggregate_profile"] = aggregate_profiles_after_warmup(
                    [Path(item) for item in summary.get("profile_files", [])],
                    warmup_steps=warmup_steps,
                )
                measured_losses = losses_after_warmup(
                    [Path(item) for item in summary.get("profile_files", [])],
                    warmup_steps=warmup_steps,
                )
                if measured_losses:
                    summary["mean_loss_rank0"] = sum(measured_losses) / len(measured_losses)
                summaries.append(summary)
        rows.append(aggregate_system(system, summaries))
    gates = gate_check(rows)
    return {
        "output_dir": str(output_dir),
        "warmup_steps": warmup_steps,
        "systems": rows,
        "gate_check": gates,
        "quality_gate": {
            "status": "not_run",
            "reason": "FID/CLIP-T require generated image evaluation checkpoints; this runner covers E2 system metrics and loss only.",
        },
    }


def aggregate_system(system: E2System, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    aggregates = [item.get("measurement_aggregate_profile") or item.get("aggregate_profile") or {} for item in summaries]
    mean_ms = avg([item.get("mean_step_time_ms") for item in aggregates])
    p95_ms = avg([item.get("p95_step_time_ms") for item in aggregates])
    p99_ms = avg([item.get("p99_step_time_ms") for item in aggregates])
    peak_mb = max([float(item.get("peak_memory_mb") or 0.0) for item in aggregates] or [0.0])
    records = avg([item.get("records") for item in aggregates])
    samples = avg([item.get("samples") for item in aggregates]) or records
    throughput = 0.0
    if mean_ms > 0 and records > 0:
        measured_steps = records / max(1, avg([summary.get("world_size") for summary in summaries]))
        throughput = samples / (measured_steps * mean_ms / 1000.0) * 3600.0
    distribution = aggregate_distribution(system, summaries)
    return {
        "system": system.system_id,
        "label": system.label,
        "runs": len(summaries),
        "mean_step_time_ms": round(mean_ms, 4),
        "p95_step_time_ms": round(p95_ms, 4),
        "p99_step_time_ms": round(p99_ms, 4),
        "images_per_hour": round(throughput, 2),
        "peak_memory_mb": round(peak_mb, 4),
        "mean_loss": round(avg([item.get("mean_loss_rank0") for item in summaries]), 6),
        "kl_drift": distribution.get("kl_divergence", 0.0),
        "max_distribution_drift": distribution.get("max_absolute_drift", 0.0),
        "distribution_within_bound": distribution.get("within_bound", False),
        "bucket_counts": distribution.get("bucket_counts", {}),
        "note": system.note,
    }


def aggregate_distribution(system: E2System, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    total = 0
    metadata_path = ""
    for summary in summaries:
        aggregate = summary.get("measurement_aggregate_profile") or summary.get("aggregate_profile") or {}
        counts.update({str(key): int(value) for key, value in (aggregate.get("bucket_counts") or {}).items()})
        total += int(aggregate.get("records") or 0)
        metadata_path = metadata_path or str(summary.get("e2_metadata") or "")
    if not metadata_path or total <= 0:
        return {"bucket_counts": dict(sorted(counts.items()))}
    buckets, _grouped = records_to_buckets(
        [record for record in load_metadata(metadata_path) if record.media_type == "image"],
        max_buckets=system.max_buckets,
        max_image_size=system.max_image_size,
    )
    guarantee = distribution_guarantee(counts, total, buckets).as_dict()
    guarantee["bucket_counts"] = dict(sorted(counts.items()))
    return guarantee


def losses_after_warmup(profile_files: list[Path], *, warmup_steps: int) -> list[float]:
    losses: list[float] = []
    for profile_file in profile_files:
        if not profile_file.exists():
            continue
        with profile_file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if int(item.get("step") or 0) < warmup_steps:
                    continue
                value = (item.get("metadata") or {}).get("loss")
                if value is not None and math.isfinite(float(value)):
                    losses.append(float(value))
    return losses


def aggregate_profiles_after_warmup(profile_files: list[Path], *, warmup_steps: int) -> dict[str, Any]:
    step_times: list[float] = []
    idle_times: list[float] = []
    peak_memory: list[float] = []
    bucket_counts: dict[str, int] = {}
    records = 0
    samples = 0
    for profile_file in profile_files:
        if not profile_file.exists():
            continue
        with profile_file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                if int(item.get("step") or 0) < warmup_steps:
                    continue
                records += 1
                samples += int((item.get("metadata") or {}).get("sample_count") or 1)
                step_times.append(float(item.get("observed_step_time_ms") or 0.0))
                idle_times.append(float(item.get("rank_idle_time_ms") or 0.0))
                peak_memory.append(float(item.get("observed_peak_memory_mb") or 0.0))
                bucket_id = str(item.get("bucket_id") or "")
                bucket_counts[bucket_id] = bucket_counts.get(bucket_id, 0) + 1
    if not records:
        return {}
    return {
        "records": records,
        "samples": samples,
        "mean_step_time_ms": round(sum(step_times) / len(step_times), 4),
        "p95_step_time_ms": round(percentile(step_times, 95.0), 4),
        "p99_step_time_ms": round(percentile(step_times, 99.0), 4),
        "mean_rank_idle_time_ms": round(sum(idle_times) / len(idle_times), 4),
        "p95_rank_idle_time_ms": round(percentile(idle_times, 95.0), 4),
        "peak_memory_mb": round(max(peak_memory), 4),
        "bucket_counts": dict(sorted(bucket_counts.items())),
    }


def gate_check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {row["system"]: row for row in rows}
    b5 = by_id.get("B5") or {}
    b10 = by_id.get("B10") or {}
    if not b5 or not b10:
        return {
            "system_gate": {
                "b10_vs_b5_p99_reduction_pct": None,
                "b10_vs_b5_throughput_gain_pct": None,
                "b10_kl_drift": round(float(b10.get("kl_drift") or 0.0), 8) if b10 else None,
                "p99_pass": False,
                "throughput_pass": False,
                "kl_pass": (float(b10.get("kl_drift", 1.0)) < 0.02) if b10 else False,
                "status": "not_applicable",
                "reason": "B5 and B10 must both be present in the same summary, or combined in the E2 report, to compute the system gate.",
            },
            "final_e2_gate_pass": False,
            "reason": "Quality evaluation is incomplete, and this summary does not contain both B5 and B10 for direct system-gate comparison.",
        }
    p99_reduction = pct_reduction(b5.get("p99_step_time_ms"), b10.get("p99_step_time_ms"))
    throughput_gain = pct_gain(b5.get("images_per_hour"), b10.get("images_per_hour"))
    b10_kl = float(b10.get("kl_drift") or 0.0)
    return {
        "system_gate": {
            "b10_vs_b5_p99_reduction_pct": round(p99_reduction, 4),
            "b10_vs_b5_throughput_gain_pct": round(throughput_gain, 4),
            "b10_kl_drift": round(b10_kl, 8),
            "p99_pass": p99_reduction >= 35.0,
            "throughput_pass": throughput_gain >= 25.0,
            "kl_pass": b10_kl < 0.02,
            "status": "computed",
        },
        "final_e2_gate_pass": False,
        "reason": "System metrics and KL can pass only together with FID difference < 0.5; quality evaluation is not complete in this runner.",
    }


def avg(values: list[Any]) -> float:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def pct_reduction(baseline: Any, improved: Any) -> float:
    baseline = float(baseline or 0.0)
    improved = float(improved or 0.0)
    if baseline <= 0:
        return 0.0
    return (baseline - improved) / baseline * 100.0


def pct_gain(baseline: Any, improved: Any) -> float:
    baseline = float(baseline or 0.0)
    improved = float(improved or 0.0)
    if baseline <= 0:
        return 0.0
    return (improved - baseline) / baseline * 100.0


def render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# E2 Image Main Results",
        "",
        f"Output dir:`{results['output_dir']}`",
        f"Warmup steps excluded from metrics:`{results.get('warmup_steps', 0)}`",
        "",
        "| System | Label | Runs | Mean ms | P95 ms | P99 ms | Images/hour | Peak MB | Loss | KL | Max drift | Note |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results["systems"]:
        lines.append(
            "| {system} | {label} | {runs} | {mean_step_time_ms:.4f} | {p95_step_time_ms:.4f} | {p99_step_time_ms:.4f} | {images_per_hour:.2f} | {peak_memory_mb:.4f} | {mean_loss:.6f} | {kl_drift:.8f} | {max_distribution_drift:.8f} | {note} |".format(
                **row
            )
        )
    gate = results["gate_check"]["system_gate"]
    if gate.get("status") == "not_applicable":
        p99_line = f"- B10 vs B5 P99 reduction:N/A ({gate['reason']})"
        throughput_line = f"- B10 vs B5 throughput gain:N/A ({gate['reason']})"
    else:
        p99_line = f"- B10 vs B5 P99 reduction:{gate['b10_vs_b5_p99_reduction_pct']}% ({'PASS' if gate['p99_pass'] else 'FAIL'})"
        throughput_line = f"- B10 vs B5 throughput gain:{gate['b10_vs_b5_throughput_gain_pct']}% ({'PASS' if gate['throughput_pass'] else 'FAIL'})"
    lines.extend(
        [
            "",
            "## Gate Check",
            "",
            p99_line,
            throughput_line,
            f"- B10 KL drift:{gate['b10_kl_drift']} ({'PASS' if gate['kl_pass'] else 'FAIL'}, threshold < 0.02)",
            "- Quality gate:NOT RUN in this artifact runner; FID/CLIP-T checkpoint evaluation is still required for final E2.",
            "- Final E2 gate:NOT PASSED until system metrics, FID/CLIP-T, and KL drift are all complete.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
