"""Global shape-aware bucket scheduler."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from math import ceil, floor
from random import Random
from typing import Any

from shape_balancer.cost_model import CostFeatures, OnlineCalibratedCostModel, Prediction, ProfileRecord
from shape_balancer.shapes import ShapeSpec


@dataclass
class BucketSpec:
    """A schedulable shape bucket with a long-term data distribution target."""

    bucket_id: str
    shape: ShapeSpec
    target_probability: float
    batch_size: int
    min_batch_size: int = 1
    max_batch_size: int = 8
    gradient_accumulation: int = 1
    max_gradient_accumulation: int = 8
    parallel_mode: str = "dp"
    sp_shards: int = 1
    dsp_enabled: bool = False
    enabled: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bucket_id:
            raise ValueError("bucket_id is required")
        if self.target_probability < 0:
            raise ValueError("target_probability must be non-negative")
        if self.min_batch_size <= 0 or self.max_batch_size <= 0:
            raise ValueError("batch limits must be positive")
        if self.min_batch_size > self.max_batch_size:
            raise ValueError("min_batch_size cannot exceed max_batch_size")
        self.batch_size = min(self.max_batch_size, max(self.min_batch_size, self.batch_size))
        self.gradient_accumulation = max(1, self.gradient_accumulation)
        self.max_gradient_accumulation = max(self.gradient_accumulation, self.max_gradient_accumulation)

    def features(self, *, batch_size: int | None = None, gradient_accumulation: int | None = None) -> CostFeatures:
        return CostFeatures(
            shape=self.shape,
            batch_size=batch_size or self.batch_size,
            model_type=self.metadata.get("model_type", "conv3d"),
            parallel_mode=self.parallel_mode,
            sp_shards=self.sp_shards,
            dsp_enabled=self.dsp_enabled,
            gradient_accumulation=gradient_accumulation or self.gradient_accumulation,
        )


@dataclass(frozen=True)
class SchedulerConfig:
    world_size: int
    ranks_per_group: int = 1
    device_memory_limit_mb: float = 24_000.0
    distribution_tolerance: float = 0.04
    distribution_window: int = 1
    strict_cost_matching: bool = False
    starvation_boost: float = 0.42
    overuse_penalty: float = 0.65
    lookahead_horizon: int = 1
    lookahead_beam_width: int = 16
    tail_window_steps: int = 0
    tail_heavy_bucket_count: int = 1
    tail_p99_fraction: float = 0.01
    execution_max_image_size: int = 0
    wave_cost_cohesion: bool = True
    wave_deficit_trigger: float = 0.0
    exact_wave_guard: bool = False
    strict_effective_batch: int | None = None
    sample_weighted_counts: bool = False

    def __post_init__(self) -> None:
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if self.ranks_per_group <= 0:
            raise ValueError("ranks_per_group must be positive")
        if self.world_size % self.ranks_per_group != 0:
            raise ValueError("world_size must be divisible by ranks_per_group")
        if self.device_memory_limit_mb <= 0:
            raise ValueError("device_memory_limit_mb must be positive")
        if self.lookahead_horizon <= 0:
            raise ValueError("lookahead_horizon must be positive")
        if self.lookahead_beam_width <= 0:
            raise ValueError("lookahead_beam_width must be positive")
        if self.tail_window_steps < 0:
            raise ValueError("tail_window_steps must be non-negative")
        if self.tail_heavy_bucket_count <= 0:
            raise ValueError("tail_heavy_bucket_count must be positive")
        if not 0 < self.tail_p99_fraction < 1:
            raise ValueError("tail_p99_fraction must be between 0 and 1")
        if self.strict_effective_batch is not None and self.strict_effective_batch <= 0:
            raise ValueError("strict_effective_batch must be positive when set")

    @property
    def group_count(self) -> int:
        return self.world_size // self.ranks_per_group


@dataclass(frozen=True)
class Assignment:
    """One planned group-local bucket batch."""

    step: int
    group_id: int
    rank_ids: tuple[int, ...]
    bucket_id: str
    shape: ShapeSpec
    batch_size: int
    gradient_accumulation: int
    predicted_step_time_ms: float
    predicted_peak_memory_mb: float
    parallel_mode: str
    sp_shards: int
    dsp_enabled: bool
    model_type: str = "conv3d"

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "group_id": self.group_id,
            "rank_ids": list(self.rank_ids),
            "bucket_id": self.bucket_id,
            "shape": self.shape.compact_dict(),
            "batch_size": self.batch_size,
            "gradient_accumulation": self.gradient_accumulation,
            "predicted_step_time_ms": round(self.predicted_step_time_ms, 4),
            "predicted_peak_memory_mb": round(self.predicted_peak_memory_mb, 4),
            "parallel_mode": self.parallel_mode,
            "sp_shards": self.sp_shards,
            "dsp_enabled": self.dsp_enabled,
            "model_type": self.model_type,
        }


@dataclass(frozen=True)
class _BucketPlan:
    bucket: BucketSpec
    features: CostFeatures
    prediction: Prediction


class ShapeAwareScheduler:
    """Cost-balanced scheduler that preserves long-term bucket distribution."""

    def __init__(
        self,
        buckets: list[BucketSpec],
        cost_model: OnlineCalibratedCostModel | None = None,
        config: SchedulerConfig | None = None,
    ) -> None:
        if not buckets:
            raise ValueError("at least one bucket is required")
        self.buckets = list(buckets)
        self.cost_model = cost_model or OnlineCalibratedCostModel()
        self.config = config or SchedulerConfig(world_size=1)
        self.step = 0
        self.total_assignments = 0
        self.bucket_counts: Counter[str] = Counter()
        self._tail_window_assignments: list[list[Assignment]] = []
        self._tail_window_index = 0
        self._tail_pending_heavy: Counter[str] = Counter()
        self._normalize_probabilities()

    def plan_step(self) -> list[Assignment]:
        if self.config.tail_window_steps > 1:
            return self._plan_step_from_tail_window()
        if self.config.lookahead_horizon > 1:
            plans = self._eligible_plans()
            if not plans:
                raise RuntimeError("no bucket can fit within the current memory limit")
            wave = self._choose_wave_lookahead(
                plans,
                base_counts=self.bucket_counts,
                base_total=self.total_assignments,
                horizon_remaining=self.config.lookahead_horizon,
            )
            assignments = [
                self._assignment_from_plan(group_id, plan)
                for group_id, plan in enumerate(wave)
            ]
            tmp_counts = Counter()
            delta_total = 0
            for assignment in assignments:
                weight = assignment.batch_size if self.config.sample_weighted_counts else 1
                tmp_counts[assignment.bucket_id] += weight
                delta_total += weight
            self.bucket_counts.update(tmp_counts)
            self.total_assignments += delta_total
            self.step += 1
            return assignments

        plans = self._eligible_plans()
        if not plans:
            raise RuntimeError("no bucket can fit within the current memory limit")

        assignments: list[Assignment] = []
        tmp_counts: Counter[str] = Counter()
        step_max_ms = 0.0
        delta_total = 0
        for group_id in range(self.config.group_count):
            plan = self._choose_plan(
                plans,
                tmp_counts,
                slot_index=group_id,
                current_step_max_ms=step_max_ms,
            )
            weight = plan.features.batch_size if self.config.sample_weighted_counts else 1
            tmp_counts[plan.bucket.bucket_id] += weight
            delta_total += weight
            step_max_ms = max(step_max_ms, plan.prediction.step_time_ms)
            assignments.append(self._assignment_from_plan(group_id, plan))

        self.bucket_counts.update(tmp_counts)
        self.total_assignments += delta_total
        self.step += 1
        return assignments

    def _plan_step_from_tail_window(self) -> list[Assignment]:
        if not self._tail_window_assignments or self._tail_window_index >= len(self._tail_window_assignments):
            self._build_tail_window()
        assignments = self._tail_window_assignments[self._tail_window_index]
        self._tail_window_index += 1
        return assignments

    def _build_tail_window(self) -> None:
        """Build exact quotas and concentrate high-cost buckets."""
        plans = self._eligible_plans()
        if not plans:
            raise RuntimeError("no bucket can fit within the current memory limit")
        window_steps = self.config.tail_window_steps
        groups = self.config.group_count
        slot_count = window_steps * groups
        total_after = self.total_assignments + slot_count
        enabled = [plan for plan in plans if plan.bucket.target_probability > 0]
        raw_quotas = []
        for plan in enabled:
            target = plan.bucket.target_probability
            desired = target * total_after - self.bucket_counts[plan.bucket.bucket_id]
            raw_quotas.append(max(0.0, desired))
        quotas = [int(value) for value in raw_quotas]
        remaining = slot_count - sum(quotas)
        if remaining > 0:
            order = sorted(
                range(len(enabled)),
                key=lambda index: (raw_quotas[index] - quotas[index], enabled[index].bucket.target_probability),
                reverse=True,
            )
            for index in order[:remaining]:
                quotas[index] += 1
        elif remaining < 0:
            order = sorted(
                range(len(enabled)),
                key=lambda index: (raw_quotas[index] - quotas[index], -enabled[index].bucket.target_probability),
            )
            deficit = -remaining
            for index in order:
                removable = min(quotas[index], deficit)
                quotas[index] -= removable
                deficit -= removable
                if deficit == 0:
                    break
        heavy_ids = {
            item.bucket.bucket_id
            for item in sorted(enabled, key=lambda plan: plan.prediction.step_time_ms, reverse=True)[
                : self.config.tail_heavy_bucket_count
            ]
        }
        quota_by_id = {plan.bucket.bucket_id: quotas[index] for index, plan in enumerate(enabled)}

        # Heavy-wave budget. A heavy sample costs ~870ms on every rank that runs
        # it, so the tail latency is decided by the NUMBER OF STEPS containing a
        # heavy sample, not by the number of heavy samples. Accumulate heavy
        # quota across windows and emit a full heavy wave only when >= group_count
        # samples are available; otherwise defer them and let light buckets fill
        # this window. Long-run quotas still converge because observed counts are
        # recomputed from ``self.bucket_counts`` every window.
        emitted_heavy: list[_BucketPlan] = []
        for bucket_id in heavy_ids:
            plan = next(plan for plan in enabled if plan.bucket.bucket_id == bucket_id)
            pending = self._tail_pending_heavy[bucket_id] + quota_by_id.get(bucket_id, 0)
            waves = pending // groups
            emitted_heavy.extend([plan] * (waves * groups))
            self._tail_pending_heavy[bucket_id] = pending - waves * groups

        light_plans = [plan for plan in enabled if plan.bucket.bucket_id not in heavy_ids]
        remaining = slot_count - len(emitted_heavy)
        light_counts: Counter[str] = Counter()
        if light_plans:
            light_total_weight = sum(plan.bucket.target_probability for plan in light_plans)
            for plan in light_plans:
                share = plan.bucket.target_probability / light_total_weight if light_total_weight else 1.0 / len(light_plans)
                light_counts[plan.bucket.bucket_id] = int(remaining * share)
            delta = remaining - sum(light_counts.values())
            if delta:
                order = sorted(light_plans, key=lambda plan: plan.bucket.target_probability, reverse=True)
                for index in range(abs(delta)):
                    plan = order[index % len(order)]
                    light_counts[plan.bucket.bucket_id] += 1 if delta > 0 else -1
        heavy_counts = Counter(plan.bucket.bucket_id for plan in emitted_heavy)
        slots: list[_BucketPlan] = []
        for plan in enabled:
            count = heavy_counts[plan.bucket.bucket_id] + light_counts[plan.bucket.bucket_id]
            slots.extend([plan] * count)
        slots.sort(
            key=lambda plan: (
                0 if plan.bucket.bucket_id in heavy_ids else 1,
                -plan.prediction.step_time_ms,
                plan.bucket.bucket_id,
            )
        )
        rows: list[list[Assignment]] = []
        base_step = self.step
        for offset in range(0, len(slots), groups):
            wave = slots[offset : offset + groups]
            while len(wave) < groups:
                wave.append(slots[-1])
            rows.append(
                [
                    self._assignment_from_plan(group_id, plan, step=base_step + offset // groups)
                    for group_id, plan in enumerate(wave)
                ]
            )
        self._tail_window_assignments = rows
        self._tail_window_index = 0
        self.bucket_counts.update(Counter(plan.bucket.bucket_id for plan in slots))
        self.total_assignments += len(slots)
        self.step += window_steps

    def plan_horizon(self, horizon: int = 4) -> list[list[Assignment]]:
        """Plan a receding-horizon window without mutating scheduler state."""

        if horizon <= 0:
            raise ValueError("horizon must be positive")
        plans = self._eligible_plans()
        if not plans:
            raise RuntimeError("no bucket can fit within the current memory limit")

        simulated_counts = Counter(self.bucket_counts)
        simulated_total = self.total_assignments
        rows: list[list[Assignment]] = []
        for offset in range(horizon):
            remaining = horizon - offset
            wave = self._choose_wave_lookahead(
                plans,
                base_counts=simulated_counts,
                base_total=simulated_total,
                horizon_remaining=remaining,
            )
            rows.append(
                [
                    self._assignment_from_plan(group_id, plan, step=self.step + offset)
                    for group_id, plan in enumerate(wave)
                ]
            )
            simulated_counts.update(plan.bucket.bucket_id for plan in wave)
            simulated_total += len(wave)
        return rows

    def plan_step_random(self, rng: Random) -> list[Assignment]:
        """Plan a distribution-matched random baseline without cost-aware matching."""

        plans = self._eligible_plans()
        if not plans:
            raise RuntimeError("no bucket can fit within the current memory limit")

        assignments: list[Assignment] = []
        tmp_counts: Counter[str] = Counter()
        for group_id in range(self.config.group_count):
            future_total = self.total_assignments + group_id + 1
            candidates = self._distribution_constrained_plans(plans, tmp_counts, future_total)
            plan = _weighted_plan(candidates, rng)
            tmp_counts[plan.bucket.bucket_id] += 1
            assignments.append(self._assignment_from_plan(group_id, plan))

        self.bucket_counts.update(tmp_counts)
        self.total_assignments += len(assignments)
        self.step += 1
        return assignments

    def observe(self, record: ProfileRecord) -> None:
        self.cost_model.observe(record)

    def update_bucket(
        self,
        bucket_id: str,
        *,
        batch_size: int | None = None,
        gradient_accumulation: int | None = None,
        target_probability: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        bucket = self._bucket(bucket_id)
        if batch_size is not None:
            bucket.batch_size = min(bucket.max_batch_size, max(bucket.min_batch_size, batch_size))
        if gradient_accumulation is not None:
            bucket.gradient_accumulation = min(
                bucket.max_gradient_accumulation,
                max(1, gradient_accumulation),
            )
        if target_probability is not None:
            bucket.target_probability = max(0.0, target_probability)
            self._normalize_probabilities()
        if enabled is not None:
            bucket.enabled = enabled

    def distribution_drift(self) -> dict[str, float]:
        if self.total_assignments == 0:
            return {bucket.bucket_id: 0.0 for bucket in self.buckets}
        drift = {}
        for bucket in self.buckets:
            observed_share = self.bucket_counts[bucket.bucket_id] / self.total_assignments
            drift[bucket.bucket_id] = observed_share - bucket.target_probability
        return drift

    def snapshot(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "total_assignments": self.total_assignments,
            "distribution_drift": {key: round(value, 5) for key, value in self.distribution_drift().items()},
            "buckets": [
                {
                    "bucket_id": bucket.bucket_id,
                    "target_probability": round(bucket.target_probability, 5),
                    "batch_size": bucket.batch_size,
                    "gradient_accumulation": bucket.gradient_accumulation,
                    "parallel_mode": bucket.parallel_mode,
                    "sp_shards": bucket.sp_shards,
                    "dsp_enabled": bucket.dsp_enabled,
                    "model_type": bucket.metadata.get("model_type", "conv3d"),
                    "enabled": bucket.enabled,
                }
                for bucket in self.buckets
            ],
        }

    def _assignment_from_plan(self, group_id: int, plan: _BucketPlan, *, step: int | None = None) -> Assignment:
        ranks = tuple(
            range(
                group_id * self.config.ranks_per_group,
                (group_id + 1) * self.config.ranks_per_group,
            )
        )
        bucket = plan.bucket
        return Assignment(
            step=self.step if step is None else step,
            group_id=group_id,
            rank_ids=ranks,
            bucket_id=bucket.bucket_id,
            shape=bucket.shape,
            batch_size=plan.features.batch_size,
            gradient_accumulation=plan.features.gradient_accumulation,
            predicted_step_time_ms=plan.prediction.step_time_ms,
            predicted_peak_memory_mb=plan.prediction.peak_memory_mb,
            parallel_mode=bucket.parallel_mode,
            sp_shards=bucket.sp_shards,
            dsp_enabled=bucket.dsp_enabled,
        )

    def _eligible_plans(self) -> list[_BucketPlan]:
        plans = []
        for bucket in self.buckets:
            if not bucket.enabled or bucket.target_probability <= 0:
                continue
            plan = self._fit_bucket_to_memory(bucket)
            if plan:
                plans.append(plan)
        return plans

    def audit_wave_feasibility(
        self,
        prefix_counts: Counter[str] | dict[str, int],
        prefix_total: int,
        *,
        wave_slots: int | None = None,
        tolerance: float | None = None,
    ) -> dict[str, Any]:
        """Check whether an integer-feasible two-sided C3 wave exists from `prefix_counts`.

        For each enabled bucket b with target share p_b and wave-end total N_t = prefix_total + wave_slots:
            lb[b] = max(0, ceil(N_t * (p_b - eps)) - prefix_counts[b])
            ub[b] = floor(N_t * (p_b + eps)) - prefix_counts[b]
        An exact two-sided C3 wave exists iff lb[b] <= ub[b] and ub[b] >= 0 for all b,
        and sum(lb) <= wave_slots <= sum(ub).
        """
        slots = self.config.group_count if wave_slots is None else wave_slots
        eps = self.config.distribution_tolerance if tolerance is None else tolerance
        wave_end_total = prefix_total + slots
        lb: dict[str, int] = {}
        ub: dict[str, int] = {}
        box_ok = True
        for bucket in self.buckets:
            if not bucket.enabled or bucket.target_probability <= 0:
                continue
            bid = bucket.bucket_id
            prev = int(prefix_counts.get(bid, 0))
            lo_cnt = max(0, ceil(wave_end_total * (bucket.target_probability - eps) - 1e-12))
            hi_cnt = floor(wave_end_total * (bucket.target_probability + eps) + 1e-12)
            req = max(0, lo_cnt - prev)
            cap = hi_cnt - prev
            lb[bid] = req
            ub[bid] = cap
            if cap < 0 or req > cap:
                box_ok = False
        sum_lb = sum(lb.values())
        sum_ub = sum(max(0, value) for value in ub.values())
        feasible = box_ok and (sum_lb <= slots <= sum_ub)
        return {
            "feasible": feasible,
            "box_ok": box_ok,
            "wave_end_total": wave_end_total,
            "wave_slots": slots,
            "sum_lb": sum_lb,
            "sum_ub": sum_ub,
            "lb": lb,
            "ub": ub,
        }

    def _fit_bucket_to_memory(self, bucket: BucketSpec) -> _BucketPlan | None:
        cap = self.config.execution_max_image_size
        strict_b = self.config.strict_effective_batch
        strict_local_batch: int | None = None
        if strict_b is not None:
            if strict_b % self.config.group_count != 0:
                return None
            strict_local_batch = strict_b // self.config.group_count
            if strict_local_batch < bucket.min_batch_size or strict_local_batch > bucket.max_batch_size:
                return None
        batch_candidates = (
            [strict_local_batch]
            if strict_local_batch is not None
            else list(range(bucket.batch_size, bucket.min_batch_size - 1, -1))
        )
        for batch_size in batch_candidates:
            for grad_accum in range(bucket.gradient_accumulation, bucket.max_gradient_accumulation + 1):
                if strict_b is not None and batch_size % grad_accum != 0:
                    # Strict C4 divisibility mask: enforce micro_batch * grad_accum == batch_size exactly.
                    continue
                features = bucket.features(batch_size=batch_size, gradient_accumulation=grad_accum)
                if cap > 0 and not bucket.shape.is_video and (bucket.shape.height > cap or bucket.shape.width > cap):
                    capped = ShapeSpec(
                        bucket.shape.shape_type,
                        height=min(bucket.shape.height, cap),
                        width=min(bucket.shape.width, cap),
                        frames=bucket.shape.frames,
                        text_tokens=bucket.shape.text_tokens,
                        name=bucket.shape.name,
                        latent_downsample=bucket.shape.latent_downsample,
                        latent_time_downsample=bucket.shape.latent_time_downsample,
                        fps_bucket=bucket.shape.fps_bucket,
                    )
                    features = replace(features, shape=capped)
                prediction = self.cost_model.predict(features)
                if prediction.peak_memory_mb <= self.config.device_memory_limit_mb:
                    return _BucketPlan(bucket=bucket, features=features, prediction=prediction)
        return None

    def _choose_wave_lookahead(
        self,
        plans: list[_BucketPlan],
        *,
        base_counts: Counter[str],
        base_total: int,
        horizon_remaining: int,
    ) -> list[_BucketPlan]:
        wave_unit = self._nominal_wave_units(plans)
        first_slot_total = base_total + wave_unit
        if self.config.exact_wave_guard and self.config.distribution_tolerance < 1.0 and not self.config.sample_weighted_counts:
            first_candidates = self._exact_wave_slot_candidates(
                plans,
                Counter(),
                slot_index=0,
                base_counts=base_counts,
                base_total=base_total,
            )
        else:
            first_candidates = self._distribution_constrained_plans(
                plans,
                Counter(),
                first_slot_total,
                base_counts=base_counts,
                base_total=base_total,
                allow_under_sampled=True,
            )
        first_candidates = self._rank_first_slot_candidates(
            first_candidates,
            base_counts=base_counts,
            base_total=base_total,
        )[: self.config.lookahead_beam_width]

        best_wave: list[_BucketPlan] | None = None
        best_score = float("inf")
        for first_plan in first_candidates:
            wave = self._plan_wave(
                plans,
                base_counts=base_counts,
                base_total=base_total,
                forced_first=first_plan,
            )
            score = self._score_wave_with_tail(
                wave,
                plans,
                base_counts=base_counts,
                base_total=base_total,
                horizon_remaining=horizon_remaining,
            )
            if score < best_score:
                best_score = score
                best_wave = wave

        if best_wave is None:
            return self._plan_wave(plans, base_counts=base_counts, base_total=base_total)
        return best_wave

    def _plan_wave(
        self,
        plans: list[_BucketPlan],
        *,
        base_counts: Counter[str],
        base_total: int,
        forced_first: _BucketPlan | None = None,
    ) -> list[_BucketPlan]:
        wave: list[_BucketPlan] = []
        tmp_counts: Counter[str] = Counter()
        step_max_ms = 0.0
        cached_feas = (
            self.audit_wave_feasibility(base_counts, base_total)
            if (self.config.exact_wave_guard and self.config.distribution_tolerance < 1.0 and not self.config.sample_weighted_counts)
            else None
        )
        for group_id in range(self.config.group_count):
            if group_id == 0 and forced_first is not None:
                plan = forced_first
            else:
                plan = self._choose_plan(
                    plans,
                    tmp_counts,
                    slot_index=group_id,
                    current_step_max_ms=step_max_ms,
                    base_counts=base_counts,
                    base_total=base_total,
                    cached_feas=cached_feas,
                )
            weight = plan.features.batch_size if self.config.sample_weighted_counts else 1
            tmp_counts[plan.bucket.bucket_id] += weight
            step_max_ms = max(step_max_ms, plan.prediction.step_time_ms)
            wave.append(plan)
        return wave

    def _score_wave_with_tail(
        self,
        wave: list[_BucketPlan],
        plans: list[_BucketPlan],
        *,
        base_counts: Counter[str],
        base_total: int,
        horizon_remaining: int,
    ) -> float:
        simulated_counts = Counter(base_counts)
        delta_total = 0
        for plan in wave:
            weight = plan.features.batch_size if self.config.sample_weighted_counts else 1
            simulated_counts[plan.bucket.bucket_id] += weight
            delta_total += weight
        simulated_total = base_total + delta_total
        total_step_cost = max(plan.prediction.step_time_ms for plan in wave)

        for _ in range(max(0, horizon_remaining - 1)):
            tail_wave = self._plan_wave(
                plans,
                base_counts=simulated_counts,
                base_total=simulated_total,
            )
            total_step_cost += max(plan.prediction.step_time_ms for plan in tail_wave)
            for plan in tail_wave:
                weight = plan.features.batch_size if self.config.sample_weighted_counts else 1
                simulated_counts[plan.bucket.bucket_id] += weight
                simulated_total += weight

        target_cost = self._target_cost(plans)
        drift_penalty = self._distribution_penalty(simulated_counts, simulated_total)
        # Terminal cost-to-go: account for deferred work pushed beyond the finite horizon
        # so receding-horizon search minimizes true idle/makespan instead of delaying heavy buckets.
        terminal_debt_cost = 0.0
        if self.config.wave_cost_cohesion and self.config.distribution_tolerance < 1.0:
            wave_denom = max(1, self._nominal_wave_units(plans))
            inv_b = 1.0 / wave_denom
            for plan in plans:
                exp_cnt = plan.bucket.target_probability * simulated_total
                obs_cnt = simulated_counts[plan.bucket.bucket_id]
                terminal_debt_cost += (exp_cnt - obs_cnt) * plan.prediction.step_time_ms * inv_b
        return total_step_cost + terminal_debt_cost + target_cost * 100.0 * drift_penalty

    def _rank_first_slot_candidates(
        self,
        candidates: list[_BucketPlan],
        *,
        base_counts: Counter[str],
        base_total: int,
    ) -> list[_BucketPlan]:
        target_cost = self._target_cost(candidates)
        if self.config.distribution_tolerance >= 1.0:
            return sorted(candidates, key=lambda plan: plan.prediction.step_time_ms)
        if self.config.wave_cost_cohesion:
            future_wave_total = base_total + self.config.group_count

            def cohesive_score(plan: _BucketPlan) -> tuple[float, float]:
                observed = base_counts[plan.bucket.bucket_id]
                expected = plan.bucket.target_probability * future_wave_total
                deficit = expected - observed
                return (-deficit, plan.prediction.step_time_ms)

            return sorted(candidates, key=cohesive_score)

        def score(plan: _BucketPlan) -> tuple[float, float]:
            future_total = base_total + 1
            observed = base_counts[plan.bucket.bucket_id]
            expected = plan.bucket.target_probability * future_total
            deficit = expected - observed
            underuse_bonus = max(0.0, deficit / max(1.0, expected))
            cost_gap = abs(plan.prediction.step_time_ms - target_cost) / max(target_cost, 1.0)
            return (cost_gap - self.config.starvation_boost * underuse_bonus, plan.prediction.step_time_ms)

        return sorted(candidates, key=score)

    def _distribution_penalty(self, counts: Counter[str], total: int) -> float:
        if total <= 0 or self.config.distribution_tolerance >= 1.0:
            return 0.0
        penalty = 0.0
        for bucket in self.buckets:
            observed = counts[bucket.bucket_id] / total
            drift = abs(observed - bucket.target_probability)
            excess = max(0.0, drift - self.config.distribution_tolerance)
            penalty += excess * excess
        return penalty

    def _choose_plan(
        self,
        plans: list[_BucketPlan],
        tmp_counts: Counter[str],
        *,
        slot_index: int,
        current_step_max_ms: float,
        base_counts: Counter[str] | None = None,
        base_total: int | None = None,
        cached_feas: dict[str, Any] | None = None,
    ) -> _BucketPlan:
        counts = self.bucket_counts if base_counts is None else base_counts
        total = self.total_assignments if base_total is None else base_total
        nominal_slot_units = self._nominal_slot_units(plans)
        wave_units = self._nominal_wave_units(plans)
        future_total = total + (slot_index + 1) * nominal_slot_units
        future_wave_total = total + wave_units

        # Guard-off mode (distribution_tolerance >= 1.0): pure cost minimization
        if self.config.distribution_tolerance >= 1.0:
            return min(
                plans,
                key=lambda p: (max(current_step_max_ms, p.prediction.step_time_ms), p.prediction.step_time_ms),
            )

        if self.config.exact_wave_guard and not self.config.sample_weighted_counts:
            candidates = self._exact_wave_slot_candidates(
                plans,
                tmp_counts,
                slot_index=slot_index,
                base_counts=counts,
                base_total=total,
                cached_feas=cached_feas,
            )
        else:
            allow_under = (slot_index == 0) or (not self.config.wave_cost_cohesion)
            candidates = self._distribution_constrained_plans(
                plans,
                tmp_counts,
                future_wave_total if self.config.wave_cost_cohesion else future_total,
                base_counts=counts,
                base_total=total,
                allow_under_sampled=allow_under,
            )
        target_cost = self._target_cost(plans)
        best_score = float("inf")
        best_plan = candidates[0]

        if self.config.wave_cost_cohesion:
            cohesion_weight = 2.5 if self.config.strict_cost_matching else 1.8
            slot_scale = float(max(1, nominal_slot_units))
            for plan in candidates:
                bucket = plan.bucket
                predicted = plan.prediction.step_time_ms
                observed = counts[bucket.bucket_id] + tmp_counts[bucket.bucket_id]
                expected_wave = bucket.target_probability * future_wave_total
                # Normalize deficit to slot-equivalent units so Eq. (9)-(10) weights remain scale-invariant under n > 1.
                deficit = (expected_wave - observed) / slot_scale

                if slot_index == 0:
                    # Pick wave anchor: prioritize largest positive deficit (most overdue wave),
                    # breaking ties toward lower cost.
                    score = -deficit + 0.05 * (predicted / max(target_cost, 1.0))
                else:
                    anchor_ms = current_step_max_ms
                    makespan_inc = max(0.0, predicted - anchor_ms) / max(target_cost, 1.0)
                    idle_waste = max(0.0, anchor_ms - predicted) / max(target_cost, 1.0)
                    if deficit >= 0.0:
                        dist_term = -0.18 * min(deficit, float(self.config.group_count))
                    else:
                        dist_term = 0.22 * (-deficit)
                    score = 5.0 * makespan_inc + cohesion_weight * idle_waste + dist_term

                if score < best_score:
                    best_score = score
                    best_plan = plan
            return best_plan

        for plan in candidates:
            bucket = plan.bucket
            predicted = plan.prediction.step_time_ms
            resulting_step_max_ms = max(current_step_max_ms, predicted)
            cost_gap = resulting_step_max_ms / max(target_cost, 1.0)
            if self.config.strict_cost_matching:
                cost_gap *= cost_gap + 0.25

            observed = counts[bucket.bucket_id] + tmp_counts[bucket.bucket_id]
            expected = bucket.target_probability * future_total
            deficit = expected - observed
            normalized_deficit = deficit / max(1.0, expected)
            overuse = max(0.0, -normalized_deficit)
            underuse = max(0.0, normalized_deficit)

            score = (
                cost_gap
                + self.config.overuse_penalty * overuse
                - self.config.starvation_boost * underuse
            )
            if observed == 0:
                score -= self.config.starvation_boost * 0.5
            if score < best_score:
                best_score = score
                best_plan = plan
        return best_plan

    def _distribution_constrained_plans(
        self,
        plans: list[_BucketPlan],
        tmp_counts: Counter[str],
        future_total: int,
        *,
        base_counts: Counter[str] | None = None,
        base_total: int | None = None,
        allow_under_sampled: bool = True,
    ) -> list[_BucketPlan]:
        """Keep cost matching inside the long-term distribution envelope.

        The scheduler is allowed to improve synchronization only after preserving the target data
        distribution. Without this guard, an expensive bucket can be perpetually under-sampled when
        its predicted cost is far from the weighted target cost.
        """

        if self.config.distribution_tolerance >= 1.0:
            return plans

        counts = self.bucket_counts if base_counts is None else base_counts
        total = self.total_assignments if base_total is None else base_total
        current_total = max(1, total + sum(tmp_counts.values()))
        if self.config.wave_deficit_trigger > 0:
            deficit_trigger = self.config.wave_deficit_trigger
        elif self.config.wave_cost_cohesion:
            deficit_trigger = float(self.config.group_count)
        else:
            deficit_trigger = 1.0

        under_sampled = []
        within_upper_bound = []
        for plan in plans:
            bucket_id = plan.bucket.bucket_id
            target = plan.bucket.target_probability
            observed_count = counts[bucket_id] + tmp_counts[bucket_id]
            current_share = observed_count / current_total
            expected_count = target * future_total
            projected_share = (observed_count + 1) / max(1, future_total)
            if expected_count - observed_count >= deficit_trigger or (
                total > 0 and current_share < target - self.config.distribution_tolerance
            ):
                under_sampled.append(plan)
            if projected_share <= target + self.config.distribution_tolerance:
                within_upper_bound.append(plan)

        if allow_under_sampled and under_sampled:
            return under_sampled
        if within_upper_bound:
            return within_upper_bound
        return plans

    def _nominal_slot_units(self, plans: list[_BucketPlan]) -> int:
        if not self.config.sample_weighted_counts:
            return 1
        if self.config.strict_effective_batch is not None:
            return max(1, self.config.strict_effective_batch // self.config.group_count)
        if not plans:
            return 1
        return max(1, round(sum(plan.features.batch_size for plan in plans) / len(plans)))

    def _nominal_wave_units(self, plans: list[_BucketPlan]) -> int:
        if not self.config.sample_weighted_counts:
            return self.config.group_count
        if self.config.strict_effective_batch is not None:
            return self.config.strict_effective_batch
        return self._nominal_slot_units(plans) * self.config.group_count

    def _exact_wave_slot_candidates(
        self,
        plans: list[_BucketPlan],
        tmp_counts: Counter[str],
        *,
        slot_index: int,
        base_counts: Counter[str],
        base_total: int,
        cached_feas: dict[str, Any] | None = None,
    ) -> list[_BucketPlan]:
        feas = cached_feas if cached_feas is not None else self.audit_wave_feasibility(base_counts, base_total)
        lb: dict[str, int] = feas["lb"]
        ub: dict[str, int] = feas["ub"]
        rem_slots = self.config.group_count - slot_index
        if feas["feasible"]:
            rem_req = sum(max(0, lb.get(plan.bucket.bucket_id, 0) - tmp_counts[plan.bucket.bucket_id]) for plan in plans)
            valid = [
                plan
                for plan in plans
                if tmp_counts[plan.bucket.bucket_id] + 1 <= ub.get(plan.bucket.bucket_id, 0)
                and (rem_req < rem_slots or tmp_counts[plan.bucket.bucket_id] < lb.get(plan.bucket.bucket_id, 0))
            ]
            if valid:
                return valid

        # Global integer-infeasible prefix: minimum-violation band-recovery fallback.
        wave_end_total = base_total + self.config.group_count
        rem_lb_plans = [
            plan
            for plan in plans
            if tmp_counts[plan.bucket.bucket_id] < lb.get(plan.bucket.bucket_id, 0)
        ]
        if rem_lb_plans:
            # Among buckets still below lower bound, prefer the most severely under-sampled ones.
            max_shortfall = max(
                (plan.bucket.target_probability * wave_end_total)
                - (base_counts[plan.bucket.bucket_id] + tmp_counts[plan.bucket.bucket_id])
                for plan in rem_lb_plans
            )
            top_under = [
                plan
                for plan in rem_lb_plans
                if (plan.bucket.target_probability * wave_end_total)
                - (base_counts[plan.bucket.bucket_id] + tmp_counts[plan.bucket.bucket_id])
                >= max_shortfall - 1e-9
            ]
            return top_under
        non_over = [
            plan
            for plan in plans
            if tmp_counts[plan.bucket.bucket_id] + 1 <= ub.get(plan.bucket.bucket_id, 0)
        ]
        if non_over:
            return non_over
        # All buckets exceed upper bound (e.g., Wave 1 sum_ub = 7 < 8): pick those with smallest resulting excess.
        best_excess = min(
            (base_counts[plan.bucket.bucket_id] + tmp_counts[plan.bucket.bucket_id] + 1) / wave_end_total
            - (plan.bucket.target_probability + self.config.distribution_tolerance)
            for plan in plans
        )
        return [
            plan
            for plan in plans
            if (base_counts[plan.bucket.bucket_id] + tmp_counts[plan.bucket.bucket_id] + 1) / wave_end_total
            - (plan.bucket.target_probability + self.config.distribution_tolerance)
            <= best_excess + 1e-9
        ]

    def _target_cost(self, plans: list[_BucketPlan]) -> float:
        total_probability = sum(plan.bucket.target_probability for plan in plans)
        if total_probability <= 0:
            return sum(plan.prediction.step_time_ms for plan in plans) / len(plans)
        return sum(
            plan.prediction.step_time_ms * plan.bucket.target_probability for plan in plans
        ) / total_probability

    def _bucket(self, bucket_id: str) -> BucketSpec:
        for bucket in self.buckets:
            if bucket.bucket_id == bucket_id:
                return bucket
        raise KeyError(f"unknown bucket_id: {bucket_id}")

    def _normalize_probabilities(self) -> None:
        total = sum(bucket.target_probability for bucket in self.buckets if bucket.enabled)
        if total <= 0:
            raise ValueError("at least one enabled bucket must have a positive target probability")
        for bucket in self.buckets:
            if bucket.enabled:
                bucket.target_probability = bucket.target_probability / total


def _weighted_plan(plans: list[_BucketPlan], rng: Random) -> _BucketPlan:
    total = sum(plan.bucket.target_probability for plan in plans)
    if total <= 0:
        return plans[int(rng.random() * len(plans)) % len(plans)]
    threshold = rng.random() * total
    cumulative = 0.0
    for plan in plans:
        cumulative += plan.bucket.target_probability
        if threshold <= cumulative:
            return plan
    return plans[-1]
