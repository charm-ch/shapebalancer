"""E3 packed OpenSora-style workload runner."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from shape_balancer.metadata import MediaRecord, load_metadata, records_to_buckets
from shape_balancer.open_sora_packing import PackedPatchAttentionModel, packed_mse_loss
from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class E3Sample:
    sample_id: str
    bucket_id: str
    shape: ShapeSpec
    path: str = ""


SYSTEM_LABELS = {
    "V1": "OpenSora native bucket sampler",
    "V6": "OpenSora block-diagonal token-budget packing naive",
    "V7": "OpenSora block-diagonal cost-aware packing + ShapeBalancer policy",
}


def plan_e3_samples(
    system: str,
    samples: list[E3Sample],
    *,
    offset: int,
    token_budget: int,
    packing_window: int = 16,
    tail_strategy: str = "none",
    tail_min_tokens: int | None = None,
    tail_min_frames: int = 129,
    tail_sp_shards: int = 1,
) -> list[E3Sample]:
    if not samples:
        raise ValueError("samples must not be empty")
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if packing_window <= 0:
        raise ValueError("packing_window must be positive")
    system = system.upper()
    effective_tail_strategy = _effective_tail_strategy(system, tail_strategy)
    ordered = _rotated(samples, offset)
    if system == "V1":
        return [ordered[0]]
    if system == "V6":
        return _pack_first_fit(
            ordered,
            token_budget=token_budget,
            cost_aware=False,
            packing_window=packing_window,
            tail_strategy=effective_tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
    if system == "V7":
        return _pack_first_fit(
            ordered,
            token_budget=token_budget,
            cost_aware=True,
            packing_window=packing_window,
            tail_strategy=effective_tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
    raise ValueError(f"unsupported E3 system for packed runner: {system!r}")


def run_e3_packed_matrix(
    *,
    metadata_path: str | Path,
    output_dir: str | Path,
    systems: Iterable[str],
    seeds: Iterable[int],
    steps: int,
    gpu_indices: list[int],
    token_budget: int,
    max_buckets: int = 12,
    max_video_size: int = 768,
    max_video_frames: int = 129,
    embed_dim: int = 192,
    num_heads: int = 6,
    patch_size: int = 2,
    temporal_patch_size: int = 1,
    prefer_xformers: bool = True,
    lr: float = 1e-4,
    resume: bool = True,
    packing_window: int = 16,
    tail_strategy: str = "none",
    tail_min_tokens: int | None = None,
    tail_min_frames: int = 129,
    tail_sp_shards: int = 1,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    samples = load_e3_samples(
        metadata_path,
        max_buckets=max_buckets,
        max_video_size=max_video_size,
        max_video_frames=max_video_frames,
    )
    if not gpu_indices:
        gpu_indices = [0]
    runs = []
    for system in systems:
        for seed in seeds:
            run_dir = output / f"{system.lower()}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            summary_path = run_dir / "summary.json"
            if resume and summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                summary = run_e3_packed_single(
                    samples=samples,
                    output_dir=run_dir,
                    system=system,
                    seed=seed,
                    steps=steps,
                    gpu_indices=gpu_indices,
                    token_budget=token_budget,
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    patch_size=patch_size,
                    temporal_patch_size=temporal_patch_size,
                    prefer_xformers=prefer_xformers,
                    lr=lr,
                    packing_window=packing_window,
                    tail_strategy=tail_strategy,
                    tail_min_tokens=tail_min_tokens,
                    tail_min_frames=tail_min_frames,
                    tail_sp_shards=tail_sp_shards,
                )
            runs.append(summary)
    matrix = summarize_matrix(runs)
    matrix_path = output / "E3_PACKED_MATRIX_RESULTS.json"
    matrix_path.write_text(json.dumps(matrix, indent=2, sort_keys=True), encoding="utf-8")
    report_path = output / "E3_PACKED_MATRIX_REPORT.md"
    report_path.write_text(render_matrix_report(matrix), encoding="utf-8")
    return matrix


def load_e3_samples(
    metadata_path: str | Path,
    *,
    max_buckets: int,
    max_video_size: int,
    max_video_frames: int,
) -> list[E3Sample]:
    records = [record for record in load_metadata(metadata_path) if record.media_type == "video"]
    if not records:
        raise ValueError(f"no video records found in {metadata_path}")
    buckets, grouped = records_to_buckets(
        records,
        max_buckets=max_buckets,
        max_video_size=max_video_size,
        max_video_frames=max_video_frames,
    )
    samples = []
    for bucket in buckets:
        for index, record in enumerate(grouped[bucket.bucket_id]):
            samples.append(E3Sample(f"{bucket.bucket_id}:{index}", bucket.bucket_id, bucket.shape, record.path))
    return samples


def run_e3_packed_single(
    *,
    samples: list[E3Sample],
    output_dir: Path,
    system: str,
    seed: int,
    steps: int,
    gpu_indices: list[int],
    token_budget: int,
    embed_dim: int,
    num_heads: int,
    patch_size: int,
    temporal_patch_size: int,
    prefer_xformers: bool,
    lr: float,
    packing_window: int = 16,
    tail_strategy: str = "none",
    tail_min_tokens: int | None = None,
    tail_min_frames: int = 129,
    tail_sp_shards: int = 1,
) -> dict[str, Any]:
    rows = []
    rank_kwargs = [
        {
            "samples": samples,
            "system": system,
            "seed": seed,
            "steps": steps,
            "rank": rank,
            "world_size": len(gpu_indices),
            "gpu_index": gpu_index,
            "token_budget": token_budget,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "prefer_xformers": prefer_xformers,
            "lr": lr,
            "packing_window": packing_window,
            "tail_strategy": tail_strategy,
            "tail_min_tokens": tail_min_tokens,
            "tail_min_frames": tail_min_frames,
            "tail_sp_shards": tail_sp_shards,
        }
        for rank, gpu_index in enumerate(gpu_indices)
    ]
    if len(rank_kwargs) == 1:
        rows.extend(_run_rank(**rank_kwargs[0]))
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(rank_kwargs), mp_context=context) as executor:
            futures = [executor.submit(_run_rank, **kwargs) for kwargs in rank_kwargs]
            for future in futures:
                rows.extend(future.result())
    profile_path = output_dir / "profile.jsonl"
    with profile_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = _summarize_run(
        rows,
        system=system,
        seed=seed,
        token_budget=token_budget,
        profile_path=profile_path,
        packing_window=packing_window,
        tail_strategy=tail_strategy,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
        tail_sp_shards=tail_sp_shards,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def summarize_matrix(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_system: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_system.setdefault(run["system"], []).append(run)
    systems = {}
    for system, items in by_system.items():
        systems[system] = {
            "label": SYSTEM_LABELS.get(system, system),
            "runs": len(items),
            "mean_step_time_ms": _mean_of(items, "mean_step_time_ms"),
            "p99_step_time_ms": _mean_of(items, "p99_step_time_ms"),
            "p99_per_sample_step_time_ms": _mean_of_optional(
                items,
                "p99_per_sample_step_time_ms",
                fallback_key="p99_step_time_ms",
            ),
            "samples_per_hour": _mean_of(items, "samples_per_hour"),
            "latent_tokens_per_second": _mean_of(items, "latent_tokens_per_second"),
            "mean_pack_size": _mean_of(items, "mean_pack_size"),
            "mean_pack_utilization": _mean_of(items, "mean_pack_utilization"),
            "peak_memory_mb": _mean_of(items, "peak_memory_mb"),
            "mean_loss": _mean_of(items, "mean_loss"),
            "backends": sorted({backend for item in items for backend in item["backends"]}),
        }
    gates = {}
    if "V1" in systems and "V7" in systems:
        gates["v7_vs_v1_samples_per_hour_gain_pct"] = _pct_increase(
            systems["V1"]["samples_per_hour"],
            systems["V7"]["samples_per_hour"],
        )
        gates["v7_vs_v1_p99_reduction_pct"] = _pct_reduction(
            systems["V1"]["p99_step_time_ms"],
            systems["V7"]["p99_step_time_ms"],
        )
        gates["v7_vs_v1_per_sample_p99_reduction_pct"] = _pct_reduction(
            systems["V1"]["p99_per_sample_step_time_ms"],
            systems["V7"]["p99_per_sample_step_time_ms"],
        )
        gates["passes_e3_system_gate"] = (
            gates["v7_vs_v1_samples_per_hour_gain_pct"] >= 60.0
            and gates["v7_vs_v1_per_sample_p99_reduction_pct"] >= 40.0
        )
    return {
        "runs": runs,
        "systems": systems,
        "gates": gates,
        "membership_delta": _membership_delta_from_profiles(runs),
    }


def render_matrix_report(matrix: dict[str, Any]) -> str:
    lines = [
        "# E3 Packed OpenSora Block-Diagonal Matrix",
        "",
        "| System | Runs | Mean step ms | P99 step ms | P99/sample ms | Samples/hour | Tokens/s | Pack size | Pack util | Backend |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for system, row in sorted(matrix["systems"].items()):
        lines.append(
            f"| {system} | {row['runs']} | {row['mean_step_time_ms']:.4f} | "
            f"{row['p99_step_time_ms']:.4f} | {row['p99_per_sample_step_time_ms']:.4f} | "
            f"{row['samples_per_hour']:.2f} | {row['latent_tokens_per_second']:.2f} | {row['mean_pack_size']:.2f} | "
            f"{row['mean_pack_utilization']:.4f} | {', '.join(row['backends'])} |"
        )
    lines.extend(["", "## Gates", "", "```json", json.dumps(matrix["gates"], indent=2, sort_keys=True), "```", ""])
    if matrix.get("membership_delta"):
        lines.extend(
            [
                "## Pack Membership Delta",
                "",
                "```json",
                json.dumps(matrix["membership_delta"], indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _run_rank(
    *,
    samples: list[E3Sample],
    system: str,
    seed: int,
    steps: int,
    rank: int,
    world_size: int,
    gpu_index: int,
    token_budget: int,
    embed_dim: int,
    num_heads: int,
    patch_size: int,
    temporal_patch_size: int,
    prefer_xformers: bool,
    lr: float,
    packing_window: int,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> list[dict[str, Any]]:
    torch = _torch()
    device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
    effective_tail_strategy = _effective_tail_strategy(system, tail_strategy)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed + rank * 1009)
    model = PackedPatchAttentionModel(
        in_channels=4,
        embed_dim=embed_dim,
        num_heads=num_heads,
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        text_dim=128,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rows = []
    sample_count = len(samples)
    for step in range(steps):
        offset = (seed * 7919 + step * world_size + rank) % sample_count
        planned = plan_e3_samples(
            system,
            samples,
            offset=offset,
            token_budget=token_budget,
            packing_window=packing_window,
            tail_strategy=effective_tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(seed * 104_729 + rank * 1009 + step)
        latents, texts, targets, execution_shapes = _make_tensors(
            planned,
            device=device,
            generator=generator,
            tail_strategy=effective_tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        if system.upper() == "V1":
            outputs = model.forward_unpacked(latents, texts, prefer_xformers=prefer_xformers)
            backend = model.last_packed_stats.backend if model.last_packed_stats is not None else "unpacked"
        else:
            outputs = model.forward_packed(latents, texts, prefer_xformers=prefer_xformers)
            backend = model.last_packed_stats.backend if model.last_packed_stats is not None else "unknown"
        loss = packed_mse_loss(outputs, targets)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            peak_memory_mb = 0.0
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        tokens = sum(item.shape.latent_tokens for item in planned)
        execution_tokens = sum(shape.latent_tokens for shape in execution_shapes)
        sample_ids = [item.sample_id for item in planned]
        bucket_ids = [item.bucket_id for item in planned]
        pack_signature = "|".join(sorted(sample_ids))
        tail_flags = [
            _is_tail_sample(
                item,
                tail_min_tokens=tail_min_tokens,
                tail_min_frames=tail_min_frames,
            )
            for item in planned
        ]
        rows.append(
            {
                "system": system.upper(),
                "label": SYSTEM_LABELS.get(system.upper(), system),
                "seed": seed,
                "step": step,
                "rank": rank,
                "gpu_index": gpu_index,
                "step_time_ms": elapsed_ms,
                "sample_count": len(planned),
                "latent_tokens": tokens,
                "execution_latent_tokens": execution_tokens,
                "pack_utilization": tokens / token_budget,
                "execution_pack_utilization": execution_tokens / token_budget,
                "pack_signature": pack_signature,
                "sample_ids": sample_ids,
                "bucket_ids": bucket_ids,
                "has_tail_sample": any(tail_flags),
                "tail_sample_count": sum(1 for item in tail_flags if item),
                "max_sample_tokens": max(item.shape.latent_tokens for item in planned),
                "packing_window": packing_window,
                "tail_strategy": effective_tail_strategy,
                "requested_tail_strategy": tail_strategy,
                "tail_sp_shards": tail_sp_shards,
                "loss": float(loss.detach().cpu().item()),
                "peak_memory_mb": peak_memory_mb,
                "backend": backend,
                "samples": [
                    {
                        "sample_id": item.sample_id,
                        "bucket_id": item.bucket_id,
                        "latent_tokens": item.shape.latent_tokens,
                        "execution_latent_tokens": execution_shape.latent_tokens,
                        "shape": item.shape.compact_dict(),
                        "execution_shape": execution_shape.compact_dict(),
                        "is_tail": is_tail,
                    }
                    for item, execution_shape, is_tail in zip(planned, execution_shapes, tail_flags)
                ],
            }
        )
    return rows


def _make_tensors(
    samples: list[E3Sample],
    *,
    device: Any,
    generator: Any,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> tuple[list[Any], list[Any], list[Any], list[ShapeSpec]]:
    torch = _torch()
    latents = []
    texts = []
    targets = []
    execution_shapes = []
    for sample in samples:
        shape = _execution_shape(
            sample,
            tail_strategy=tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
        execution_shapes.append(shape)
        latent = torch.randn(
            1,
            4,
            shape.latent_frames,
            shape.latent_height,
            shape.latent_width,
            device=device,
            generator=generator,
        )
        text = torch.randn(1, max(1, shape.text_tokens), 128, device=device, generator=generator)
        latents.append(latent)
        texts.append(text)
        targets.append(torch.tanh(latent * 0.5))
    return latents, texts, targets, execution_shapes


def _summarize_run(
    rows: list[dict[str, Any]],
    *,
    system: str,
    seed: int,
    token_budget: int,
    profile_path: Path,
    packing_window: int,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> dict[str, Any]:
    step_times = [row["step_time_ms"] for row in rows]
    global_step_times = []
    for step in sorted({row["step"] for row in rows}):
        global_step_times.append(max(row["step_time_ms"] for row in rows if row["step"] == step))
    per_sample_step_times = [
        row["step_time_ms"] / max(1, int(row.get("sample_count") or 1))
        for row in rows
        for _ in range(max(1, int(row.get("sample_count") or 1)))
    ]
    total_samples = sum(row["sample_count"] for row in rows)
    total_tokens = sum(row["latent_tokens"] for row in rows)
    total_execution_tokens = sum(row["execution_latent_tokens"] for row in rows)
    total_seconds = sum(global_step_times) / 1000.0
    return {
        "system": system.upper(),
        "label": SYSTEM_LABELS.get(system.upper(), system),
        "seed": seed,
        "steps": len({row["step"] for row in rows}),
        "rank_records": len(rows),
        "token_budget": token_budget,
        "packing_window": packing_window,
        "tail_strategy": tail_strategy,
        "tail_min_tokens": tail_min_tokens,
        "tail_min_frames": tail_min_frames,
        "tail_sp_shards": tail_sp_shards,
        "mean_step_time_ms": mean(global_step_times),
        "p95_step_time_ms": _percentile(global_step_times, 95.0),
        "p99_step_time_ms": _percentile(global_step_times, 99.0),
        "p99_per_sample_step_time_ms": _percentile(per_sample_step_times, 99.0),
        "samples_per_hour": total_samples / total_seconds * 3600.0 if total_seconds else 0.0,
        "latent_tokens_per_second": total_tokens / total_seconds if total_seconds else 0.0,
        "execution_latent_tokens_per_second": total_execution_tokens / total_seconds if total_seconds else 0.0,
        "mean_pack_size": mean(row["sample_count"] for row in rows),
        "mean_pack_utilization": mean(row["pack_utilization"] for row in rows),
        "mean_execution_pack_utilization": mean(row["execution_pack_utilization"] for row in rows),
        "tail_step_share": mean(1.0 if row["has_tail_sample"] else 0.0 for row in rows),
        "unique_pack_signatures": len({row["pack_signature"] for row in rows}),
        "peak_memory_mb": max(row["peak_memory_mb"] for row in rows),
        "mean_loss": mean(row["loss"] for row in rows),
        "backends": sorted({row["backend"] for row in rows}),
        "profile_path": str(profile_path),
    }


def _pack_first_fit(
    samples: list[E3Sample],
    *,
    token_budget: int,
    cost_aware: bool,
    packing_window: int,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> list[E3Sample]:
    candidates_window = samples[: min(packing_window, len(samples))]
    anchor = candidates_window[0]
    if tail_strategy == "isolate_large" and _is_tail_sample(
        anchor,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
    ):
        return [anchor]
    if cost_aware:
        return _pack_cost_aware(
            candidates_window,
            token_budget=token_budget,
            tail_strategy=tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
    else:
        candidates = sorted(
            candidates_window,
            key=lambda item: _planning_tokens(
                item,
                tail_strategy=tail_strategy,
                tail_min_tokens=tail_min_tokens,
                tail_min_frames=tail_min_frames,
                tail_sp_shards=tail_sp_shards,
            ),
            reverse=True,
        )
    packed = []
    used = 0
    for sample in candidates:
        tokens = _planning_tokens(
            sample,
            tail_strategy=tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        )
        if tokens > token_budget:
            continue
        if used + tokens <= token_budget:
            packed.append(sample)
            used += tokens
    if packed:
        return packed
    return [min(samples, key=lambda item: _planning_tokens(
        item,
        tail_strategy=tail_strategy,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
        tail_sp_shards=tail_sp_shards,
    ))]


def _pack_cost_aware(
    candidates_window: list[E3Sample],
    *,
    token_budget: int,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> list[E3Sample]:
    anchor = candidates_window[0]
    packed = [anchor]
    used = _planning_tokens(
        anchor,
        tail_strategy=tail_strategy,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
        tail_sp_shards=tail_sp_shards,
    )
    if used > token_budget:
        return [min(candidates_window, key=lambda item: _planning_tokens(
            item,
            tail_strategy=tail_strategy,
            tail_min_tokens=tail_min_tokens,
            tail_min_frames=tail_min_frames,
            tail_sp_shards=tail_sp_shards,
        ))]
    remaining = [item for item in candidates_window[1:] if item.sample_id != anchor.sample_id]
    while remaining:
        scored = []
        for sample in remaining:
            tokens = _planning_tokens(
                sample,
                tail_strategy=tail_strategy,
                tail_min_tokens=tail_min_tokens,
                tail_min_frames=tail_min_frames,
                tail_sp_shards=tail_sp_shards,
            )
            if used + tokens > token_budget:
                continue
            score = _incremental_pack_cost(anchor, packed, sample, token_budget=token_budget, used_tokens=used)
            scored.append((score, sample, tokens))
        if not scored:
            break
        scored.sort(key=lambda item: item[0])
        _, sample, tokens = scored[0]
        packed.append(sample)
        used += tokens
        remaining = [item for item in remaining if item.sample_id != sample.sample_id]
    return packed


def _incremental_pack_cost(
    anchor: E3Sample,
    packed: list[E3Sample],
    sample: E3Sample,
    *,
    token_budget: int,
    used_tokens: int,
) -> float:
    next_pack = packed + [sample]
    max_tokens = max(item.shape.latent_tokens for item in next_pack)
    aspect_values = [item.shape.aspect_ratio for item in next_pack]
    aspect_span = max(aspect_values) - min(aspect_values)
    frame_values = [item.shape.frames for item in next_pack]
    frame_span = max(frame_values) - min(frame_values)
    slack = token_budget - used_tokens - sample.shape.latent_tokens
    # The score favors filling the budget while keeping shapes close enough to
    # reduce padding/tail risk.  Anchoring preserves sampler coverage, unlike a
    # pure smallest-first strategy that can starve large shapes.
    return (
        max_tokens / token_budget
        + 0.10 * aspect_span
        + 0.001 * frame_span
        + max(0, slack) / token_budget
        + 0.01 * abs(math.log(sample.shape.aspect_ratio / anchor.shape.aspect_ratio))
    )


def _token_cost(sample: E3Sample) -> float:
    shape = sample.shape
    return math.log1p(shape.latent_tokens) + 0.05 * abs(math.log(shape.aspect_ratio))


def _effective_tail_strategy(system: str, tail_strategy: str) -> str:
    return tail_strategy if system.upper() == "V7" else "none"


def _planning_tokens(
    sample: E3Sample,
    *,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> int:
    if tail_strategy == "sp_large" and _is_tail_sample(
        sample,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
    ):
        return max(1, math.ceil(sample.shape.latent_tokens / max(1, tail_sp_shards)))
    return sample.shape.latent_tokens


def _execution_shape(
    sample: E3Sample,
    *,
    tail_strategy: str,
    tail_min_tokens: int | None,
    tail_min_frames: int,
    tail_sp_shards: int,
) -> ShapeSpec:
    if tail_strategy != "sp_large" or not _is_tail_sample(
        sample,
        tail_min_tokens=tail_min_tokens,
        tail_min_frames=tail_min_frames,
    ):
        return sample.shape
    shards = max(1, tail_sp_shards)
    if shards == 1:
        return sample.shape
    return ShapeSpec(
        sample.shape.shape_type,
        sample.shape.height,
        max(1, math.ceil(sample.shape.width / shards)),
        frames=sample.shape.frames,
        text_tokens=sample.shape.text_tokens,
        name=f"{sample.shape.label}_sp{shards}",
        latent_downsample=sample.shape.latent_downsample,
        latent_time_downsample=sample.shape.latent_time_downsample,
        fps_bucket=sample.shape.fps_bucket,
    )


def _is_tail_sample(
    sample: E3Sample,
    *,
    tail_min_tokens: int | None,
    tail_min_frames: int,
) -> bool:
    if tail_min_tokens is not None and sample.shape.latent_tokens >= tail_min_tokens:
        return True
    return sample.shape.frames >= tail_min_frames


def _membership_delta_from_profiles(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_system: dict[str, dict[tuple[int, int, int], set[str]]] = {}
    for run in runs:
        profile_path = run.get("profile_path")
        if not profile_path or not Path(profile_path).exists():
            continue
        system = str(run["system"]).upper()
        rows: dict[tuple[int, int, int], set[str]] = {}
        with Path(profile_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (int(row["seed"]), int(row["step"]), int(row["rank"]))
                sample_ids = row.get("sample_ids")
                if sample_ids is None:
                    sample_ids = [sample["sample_id"] for sample in row.get("samples", [])]
                rows[key] = set(str(item) for item in sample_ids)
        by_system[system] = rows
    if "V6" not in by_system or "V7" not in by_system:
        return {}
    keys = sorted(set(by_system["V6"]) & set(by_system["V7"]))
    if not keys:
        return {}
    changed = 0
    distances = []
    for key in keys:
        left = by_system["V6"][key]
        right = by_system["V7"][key]
        if left != right:
            changed += 1
        union = left | right
        intersection = left & right
        distances.append(1.0 - (len(intersection) / len(union) if union else 1.0))
    return {
        "v7_vs_v6": {
            "comparable_rows": len(keys),
            "changed_rows": changed,
            "changed_pct": round(changed / len(keys) * 100.0, 4),
            "mean_jaccard_distance": round(mean(distances), 6),
        }
    }


def _rotated(items: list[E3Sample], offset: int) -> list[E3Sample]:
    if not items:
        return []
    index = offset % len(items)
    return items[index:] + items[:index]



def _mean_of_optional(items: list[dict[str, Any]], key: str, *, fallback_key: str) -> float:
    return mean(float(item.get(key, item[fallback_key])) for item in items)

def _mean_of(items: list[dict[str, Any]], key: str) -> float:
    return mean(float(item[key]) for item in items)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _pct_increase(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((after - before) / before * 100.0, 4)


def _pct_reduction(before: float, after: float) -> float:
    if before <= 0:
        return 0.0
    return round((before - after) / before * 100.0, 4)


def _torch() -> Any:
    import torch

    return torch
