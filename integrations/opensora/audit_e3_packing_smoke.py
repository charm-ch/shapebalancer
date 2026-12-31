"""Audit strict V6/V7/V7-no-packing smoke artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence


ACTIVE_FORMAL_MARKER = "formal_1000steps_epochfix_20260717"
TND_BACKEND = "torch_npu.npu_fusion_attention.TND"
SINGLETON_TND_BACKEND = f"{TND_BACKEND}.singleton"
XFORMERS_BACKEND = "xformers.BlockDiagonalMask"
REAL_PACKED_BACKENDS = frozenset({TND_BACKEND, XFORMERS_BACKEND})


def validate_output_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if ACTIVE_FORMAL_MARKER.lower() in str(resolved).lower():
        raise ValueError("output root must not be inside the active formal matrix")
    if resolved.is_dir() and (resolved / "planner_contract.json").is_file():
        validate_repaired_output(resolved)
    return resolved


def validate_repaired_output(root: Path) -> dict[str, Any]:
    """Validate the immutable cumulative-stack contract of one repaired run."""
    contract = _load(root / "planner_contract.json")
    summary = _load(root / "summary.json")
    audit = _load(root / "plan_audit.json")
    system = str(contract.get("system"))
    if system not in {"V6_PACK", "V7_PACK"}:
        raise ValueError(f"unsupported repaired system: {system}")
    if contract.get("repaired_stack") is not True or summary.get("repaired_stack") is not True:
        raise ValueError("repaired-stack marker is missing")
    if int(contract.get("lookahead_horizon", 0)) != 4 or int(audit.get("lookahead_horizon", 0)) != 4:
        raise ValueError("repaired E3 requires K=4 lookahead")
    if summary.get("backend") != TND_BACKEND:
        raise ValueError("repaired E3 requires the NPU TND backend")
    if bool(summary.get("oom")) or bool(summary.get("fallback")) or bool(audit.get("forbidden_fallback")):
        raise ValueError("OOM or forbidden fallback is present")
    if int(audit.get("membership_mismatches", -1)) != 0:
        raise ValueError("fixed-work membership audit failed")
    if int(audit.get("budget_violations", -1)) != 0:
        raise ValueError("token-budget audit failed")
    if int(audit.get("empty_rank_steps", 0)) != 0:
        raise ValueError("rank participation audit failed")

    meta_paths = (root / "meta_model.json", root / "meta_source_manifest.json", root / "warmup_adaptation.json")
    mpc_path = root / "mpc_trace.jsonl"
    if system == "V6_PACK":
        if any(path.exists() for path in meta_paths) or mpc_path.exists():
            raise ValueError("V6_PACK must not contain Meta or MPC artifacts")
    else:
        for path in meta_paths:
            if not path.is_file():
                raise ValueError(f"V7_PACK is missing Meta artifact {path.name}")
        sources = _load(root / "meta_source_manifest.json").get("sources", [])
        if not sources or any(int(source.get("seed", -1)) == 2027 for source in sources):
            raise ValueError("V7_PACK Meta sources are missing or leak seed 2027")
        warmup = _load(root / "warmup_adaptation.json")
        if warmup.get("steps") != [0, 1, 2, 3, 4]:
            raise ValueError("V7_PACK warmup adaptation must use exactly steps 0-4")
        expected_mpc = list(range(100, int(audit.get("global_steps", 0)) + 1, 100))
        if expected_mpc:
            if not mpc_path.is_file():
                raise ValueError("V7_PACK is missing the MPC trace")
            actual_mpc = [
                int(json.loads(line)["step"])
                for line in mpc_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if actual_mpc != expected_mpc:
                raise ValueError(f"V7_PACK MPC cadence mismatch: {actual_mpc} != {expected_mpc}")

    expected_checkpoints = [200, 400, 600, 800, 1000]
    if int(audit.get("global_steps", 0)) == 1000:
        actual = sorted(int(value) for value in summary.get("checkpoint_steps", []))
        if actual != expected_checkpoints:
            raise ValueError(f"checkpoint ladder mismatch: {actual}")
    return {"system": system, "passed": True}


def validate_e3_e6_pairing(
    performance_checkpoint: Mapping[str, Any], evaluation_checkpoint: Mapping[str, Any]
) -> None:
    """Reject evaluation rows that do not originate from the repaired checkpoint."""
    perf_sha = str(performance_checkpoint.get("checkpoint_sha256", ""))
    eval_sha = str(evaluation_checkpoint.get("source_checkpoint_sha256", ""))
    if not perf_sha or perf_sha != eval_sha:
        raise ValueError("E6 source checkpoint hash does not match the E3 checkpoint hash")
    run_id = str(performance_checkpoint.get("repaired_run_id", ""))
    if not run_id or run_id != str(evaluation_checkpoint.get("repaired_run_id", "")):
        raise ValueError("E6 repaired run ID does not match the E3 run")
    if int(performance_checkpoint.get("checkpoint_step", -1)) != int(
        evaluation_checkpoint.get("source_checkpoint_step", -2)
    ):
        raise ValueError("E6 checkpoint step does not match the E3 checkpoint step")


def audit_smoke(v6: dict[str, Any], v7: dict[str, Any], no_pack: dict[str, Any]) -> dict[str, Any]:
    _validate_system(v6, "V6_PACK")
    _validate_system(v7, "V7_PACK")
    _validate_system(no_pack, "V7_NO_PACK")
    real_packed_backend = (
        v6["backend"] in REAL_PACKED_BACKENDS
        and v7["backend"] in REAL_PACKED_BACKENDS
        and v6["backend"] == v7["backend"]
    )
    gates = {
        "real_packed_backend": real_packed_backend,
        "packed_backend_tnd": real_packed_backend,
        "packed_mean_size_gt_one": float(v6["mean_pack_size"]) > 1.0 and float(v7["mean_pack_size"]) > 1.0,
        "paired_plan_signatures": v7["plan_signatures"] == no_pack["plan_signatures"],
        "paired_work": all(
            v7[key] == no_pack[key] for key in ("samples", "latent_tokens", "optimizer_updates")
        ),
        "paired_pack_size": float(v7["mean_pack_size"]) == float(no_pack["mean_pack_size"]),
        "no_pack_sequential": no_pack.get("execution") == "sequential"
        and no_pack["backend"] == f"{v7['backend']}.singleton",
        "paired_loss_parity": _paired_relative_error(v7["losses"], no_pack["losses"]) < 1e-3,
        "gradient_parity": _paired_gradient_error(v7, no_pack) < 1e-3,
        "finite_losses": all(math.isfinite(float(value)) for row in (v6, v7, no_pack) for value in row["losses"]),
        "no_oom_or_fallback": not any(bool(row.get(key)) for row in (v6, v7, no_pack) for key in ("oom", "fallback")),
    }
    passed = all(gates.values())
    comparisons = {}
    if passed:
        comparisons = {
            "v7_vs_v6_throughput_gain_pct": _throughput_gain(v6, v7),
            "v7_vs_no_pack_throughput_gain_pct": _throughput_gain(no_pack, v7),
            "v7_vs_no_pack_step_p99_reduction_pct": _p99_reduction(no_pack, v7, "step_times_ms"),
            "v7_vs_no_pack_per_sample_p99_reduction_pct": _p99_reduction(no_pack, v7, "per_sample_times_ms"),
        }
    return {"passed": passed, "gates": gates, "comparisons": comparisons, "systems": {row["system"]: row for row in (v6, v7, no_pack)}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--v7", type=Path, required=True)
    parser.add_argument("--no-pack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit_smoke(_load(args.v6), _load(args.v7), _load(args.no_pack))
    output = validate_output_root(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


def _validate_system(summary: dict[str, Any], expected: str) -> None:
    required = {
        "system", "backend", "execution", "mean_pack_size", "samples", "latent_tokens", "optimizer_updates",
        "losses", "plan_signatures", "wall_time_s", "step_times_ms", "per_sample_times_ms",
    }
    missing = sorted(required - summary.keys())
    if missing:
        raise ValueError(f"{expected} summary is missing: {', '.join(missing)}")
    if summary["system"] != expected:
        raise ValueError(f"expected {expected}, got {summary['system']}")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _paired_relative_error(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return float("inf")
    return max(abs(float(a) - float(b)) / max(abs(float(b)), 1e-12) for a, b in zip(left, right))


def _paired_gradient_error(left: dict[str, Any], right: dict[str, Any]) -> float:
    from integrations.opensora.run_e3_packing_smoke import gradient_sketch_relative_error

    left_sketches = left.get("gradient_sketches", ())
    right_sketches = right.get("gradient_sketches", ())
    if len(left_sketches) != len(right_sketches) or not left_sketches:
        return float("inf")
    return max(
        gradient_sketch_relative_error(actual, expected)
        for actual, expected in zip(right_sketches, left_sketches)
    )


def _throughput_gain(baseline: dict[str, Any], candidate: dict[str, Any]) -> float:
    baseline_rate = float(baseline["samples"]) / float(baseline["wall_time_s"])
    candidate_rate = float(candidate["samples"]) / float(candidate["wall_time_s"])
    return round((candidate_rate / baseline_rate - 1.0) * 100.0, 4)


def _p99_reduction(baseline: dict[str, Any], candidate: dict[str, Any], key: str) -> float:
    baseline_p99 = _percentile(baseline[key], 99.0)
    candidate_p99 = _percentile(candidate[key], 99.0)
    return round((baseline_p99 - candidate_p99) / baseline_p99 * 100.0, 4)


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


if __name__ == "__main__":
    raise SystemExit(main())
