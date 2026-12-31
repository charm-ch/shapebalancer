"""Profile matched packed and singleton-TND OpenSora training steps."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from types import MethodType, SimpleNamespace
from typing import Any, Callable


def summarize_phase_timings(
    rows: Sequence[Mapping[str, Any]], *, warmup_steps: int
) -> dict[str, Any]:
    """Aggregate phase timings after removing the requested warmup prefix."""

    if warmup_steps < 0:
        raise ValueError("warmup_steps must not be negative")
    measured = list(rows[warmup_steps:])
    if not measured:
        raise ValueError("no measured timing rows remain after warmup")
    phase_names = tuple(measured[0].get("phases_ms", {}).keys())
    if not phase_names:
        raise ValueError("timing rows must contain phases_ms")
    expected = set(phase_names)
    if any(set(row.get("phases_ms", {}).keys()) != expected for row in measured):
        raise ValueError("measured timing rows contain inconsistent phases")

    phases = {}
    for name in phase_names:
        values = [float(row["phases_ms"][name]) for row in measured]
        phases[name] = {"total": sum(values), "mean": mean(values), "values": values}
    return {
        "measured_steps": len(measured),
        "samples": sum(int(row["sample_count"]) for row in measured),
        "phases_ms": phases,
    }


class _NpuEventLedger:
    def __init__(self, torch: Any) -> None:
        self.torch = torch
        self.events: list[tuple[str, Any, Any]] = []

    def measure(self, name: str, function: Callable[[], Any]) -> Any:
        start = self.torch.npu.Event(enable_timing=True)
        end = self.torch.npu.Event(enable_timing=True)
        start.record()
        result = function()
        end.record()
        self.events.append((name, start, end))
        return result

    def totals(self) -> dict[str, float]:
        values: dict[str, float] = {}
        for name, start, end in self.events:
            values[name] = values.get(name, 0.0) + float(start.elapsed_time(end))
        return values


def _instrument_adapter(adapter: Any, ledger: _NpuEventLedger) -> dict[str, int]:
    counts: dict[str, int] = {}
    names = {
        "_prepare_sample": "embedding",
        "_spatial_attention": "spatial_attention",
        "_temporal_attention": "temporal_attention",
        "_cross_attention": "cross_attention",
        "_restore_sample": "final_layer",
    }
    for method_name, phase_name in names.items():
        original = getattr(adapter, method_name)

        def wrapped(self: Any, *args: Any, _original=original, _phase=phase_name, **kwargs: Any) -> Any:
            counts[_phase] = counts.get(_phase, 0) + 1
            return ledger.measure(_phase, lambda: _original(*args, **kwargs))

        setattr(adapter, method_name, MethodType(wrapped, adapter))
    return counts


def _read_plan(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        row = json.loads(next(line for line in handle if line.strip()))
    return deserialize_pack_plan(row["pack_plan"])


def deserialize_pack_plan(payload: Mapping[str, Any]) -> Any:
    from shape_balancer.e3_pack_plan import PackPlan, PackSample, plan_signature

    samples = tuple(PackSample(**sample) for sample in payload.get("samples", ()))
    if not samples:
        raise ValueError("serialized PackPlan must contain samples")
    mode = str(payload.get("mode", ""))
    if not mode:
        raise ValueError("serialized PackPlan must contain mode")
    plan = PackPlan(
        samples=samples,
        total_tokens=int(payload["total_tokens"]),
        token_budget=int(payload["token_budget"]),
        mode=mode,
    )
    if plan.total_tokens != sum(sample.token_count for sample in samples):
        raise ValueError("serialized PackPlan total_tokens does not match samples")
    if plan.total_tokens > plan.token_budget:
        raise ValueError("serialized PackPlan exceeds samples token budget")
    if payload.get("signature") is not None and payload["signature"] != plan_signature(plan):
        raise ValueError("serialized PackPlan signature does not match samples")
    return plan


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _profile(args: argparse.Namespace) -> dict[str, Any]:
    from integrations.opensora.run_e3_packing_smoke import (
        RuntimeAssets,
        _load_open_sora_runtime,
        _load_plan_batch,
        _packed_layout,
        _velocity_mse,
    )

    assets = RuntimeAssets(
        opensora_root=args.opensora_root,
        manifest=args.manifest,
        model_checkpoint=args.checkpoint,
        vae_checkpoint=args.vae_checkpoint,
        spatial_vae_checkpoint=args.spatial_vae_checkpoint,
    )
    runtime = _load_open_sora_runtime(assets, seed=args.seed)
    plan = _read_plan(args.plan_file)
    load_start = time.perf_counter()
    samples, model_args, targets = _load_plan_batch(
        runtime, SimpleNamespace(seed=args.seed), plan, step=0
    )
    runtime.torch.npu.synchronize()
    load_ms = (time.perf_counter() - load_start) * 1000.0
    optimizer = runtime.torch.optim.AdamW(runtime.model.parameters(), lr=1e-4)
    rows = []
    total_steps = args.warmup_steps + args.measured_steps

    for step in range(total_steps):
        ledger = _NpuEventLedger(runtime.torch)
        adapter = runtime.adapter_factory(runtime.model, attention_backend="npu_tnd")
        counts = _instrument_adapter(adapter, ledger)
        runtime.torch.npu.synchronize()
        wall_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        layout_start = time.perf_counter()
        layout = _packed_layout(runtime.model, samples)
        layout_ms = (time.perf_counter() - layout_start) * 1000.0

        losses = []
        if args.execution == "packed":
            outputs = ledger.measure(
                "forward", lambda: adapter.forward_packed(samples, model_args, layout)
            )
            loss = ledger.measure(
                "loss",
                lambda: runtime.torch.stack(
                    [_velocity_mse(runtime.torch, output, target) for output, target in zip(outputs, targets)]
                ).mean(),
            )
            ledger.measure("backward", loss.backward)
        else:
            for sample, sample_args, target in zip(samples, model_args, targets):
                single_layout = _packed_layout(runtime.model, [sample])
                output = ledger.measure(
                    "forward",
                    lambda sample=sample, sample_args=sample_args, single_layout=single_layout: adapter.forward_packed(
                        [sample], [sample_args], single_layout
                    )[0],
                )
                sample_loss = ledger.measure(
                    "loss",
                    lambda output=output, target=target: _velocity_mse(runtime.torch, output, target),
                )
                ledger.measure("backward", lambda sample_loss=sample_loss: (sample_loss / len(samples)).backward())
                losses.append(sample_loss.detach())
            loss = runtime.torch.stack(losses).mean()

        ledger.measure("optimizer", optimizer.step)
        runtime.torch.npu.synchronize()
        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        phases = ledger.totals()
        phases["layout_cpu"] = layout_ms
        phases["wall"] = wall_ms
        rows.append(
            {
                "step": step,
                "sample_count": len(samples),
                "latent_tokens": plan.total_tokens,
                "loss": float(loss.detach().cpu()),
                "phases_ms": phases,
                "component_calls": counts,
            }
        )
        _write_json(
            args.output,
            {
                "execution": args.execution,
                "warmup_steps": args.warmup_steps,
                "measured_steps": args.measured_steps,
                "data_load_once_ms": load_ms,
                "plan_signature": row_signature(plan),
                "rows": rows,
            },
        )

    result = {
        "execution": args.execution,
        "warmup_steps": args.warmup_steps,
        "measured_steps": args.measured_steps,
        "data_load_once_ms": load_ms,
        "plan_signature": row_signature(plan),
        "rows": rows,
        "summary": summarize_phase_timings(rows, warmup_steps=args.warmup_steps),
    }
    _write_json(args.output, result)
    return result


def row_signature(plan: Any) -> str:
    from shape_balancer.e3_pack_plan import plan_signature

    return plan_signature(plan)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", choices=("packed", "sequential"), required=True)
    parser.add_argument("--plan-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--opensora-root", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--spatial-vae-checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measured-steps", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    result = _profile(_parse_args())
    print(json.dumps(result["summary"], indent=2, sort_keys=True))
