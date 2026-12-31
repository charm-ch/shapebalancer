"""Adaptive controller for bucket batch size and scheduling strictness."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import log
from statistics import mean

from shape_balancer.cost_model import CostFeatures, OnlineCalibratedCostModel, Prediction, ProfileRecord
from shape_balancer.scheduler import BucketSpec, ShapeAwareScheduler


@dataclass(frozen=True)
class ControllerConfig:
    update_interval: int = 100
    high_tail_multiplier: float = 1.3
    fast_bucket_multiplier: float = 0.85
    memory_headroom_threshold: float = 0.25
    idle_time_threshold_ms: float = 20.0
    allow_probability_adaptation: bool = False
    probability_step: float = 0.02
    allow_batch_growth: bool = True
    use_mpc: bool = True
    mpc_horizon_steps: int = 200
    mpc_beam_width: int = 64
    throughput_weight: float = 1.0
    p99_weight: float = 2.0
    kl_weight: float = 5.0


@dataclass
class BucketRuntimeStats:
    step_times_ms: list[float] = field(default_factory=list)
    peak_memory_mb: list[float] = field(default_factory=list)
    idle_times_ms: list[float] = field(default_factory=list)

    def observe(self, record: ProfileRecord) -> None:
        self.step_times_ms.append(record.observed_step_time_ms)
        if record.observed_peak_memory_mb is not None:
            self.peak_memory_mb.append(record.observed_peak_memory_mb)
        self.idle_times_ms.append(record.rank_idle_time_ms)

    @property
    def count(self) -> int:
        return len(self.step_times_ms)

    @property
    def mean_step_time_ms(self) -> float:
        return mean(self.step_times_ms) if self.step_times_ms else 0.0

    @property
    def p95_step_time_ms(self) -> float:
        return _percentile(self.step_times_ms, 95.0)

    @property
    def mean_peak_memory_mb(self) -> float:
        return mean(self.peak_memory_mb) if self.peak_memory_mb else 0.0

    @property
    def mean_idle_time_ms(self) -> float:
        return mean(self.idle_times_ms) if self.idle_times_ms else 0.0


@dataclass(frozen=True)
class BucketTuning:
    bucket_id: str
    old_batch_size: int
    new_batch_size: int
    old_gradient_accumulation: int
    new_gradient_accumulation: int
    target_probability_delta: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class ControllerDecision:
    step: int
    global_mean_step_time_ms: float
    global_p95_step_time_ms: float
    strict_cost_matching: bool
    tunings: tuple[BucketTuning, ...]

    @property
    def changed(self) -> bool:
        return self.strict_cost_matching or bool(self.tunings)


class AdaptiveController:
    """Periodic bucket controller with MPC or legacy heuristic decisions."""

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self.stats: dict[str, BucketRuntimeStats] = {}
        self._mpc = MPCController(self.config)

    def observe(self, record: ProfileRecord) -> None:
        self.stats.setdefault(record.bucket_id, BucketRuntimeStats()).observe(record)

    def should_update(self, step: int) -> bool:
        return step > 0 and step % self.config.update_interval == 0

    def update(
        self,
        *,
        step: int,
        buckets: list[BucketSpec],
        device_memory_limit_mb: float,
    ) -> ControllerDecision:
        all_times = [time for stats in self.stats.values() for time in stats.step_times_ms]
        if not all_times:
            return ControllerDecision(step, 0.0, 0.0, False, ())

        if self.config.use_mpc:
            return self._mpc.update(
                step=step,
                buckets=buckets,
                stats=self.stats,
                device_memory_limit_mb=device_memory_limit_mb,
            )

        global_mean = mean(all_times)
        global_p95 = _percentile(all_times, 95.0)
        high_idle = any(
            stats.mean_idle_time_ms > self.config.idle_time_threshold_ms
            for stats in self.stats.values()
            if stats.count > 0
        )

        tunings: list[BucketTuning] = []
        for bucket in buckets:
            stats = self.stats.get(bucket.bucket_id)
            if not stats or stats.count == 0:
                continue
            tuning = self._tune_bucket(bucket, stats, global_mean, device_memory_limit_mb)
            if tuning:
                tunings.append(tuning)

        return ControllerDecision(
            step=step,
            global_mean_step_time_ms=global_mean,
            global_p95_step_time_ms=global_p95,
            strict_cost_matching=high_idle,
            tunings=tuple(tunings),
        )

    def apply(self, scheduler: ShapeAwareScheduler, decision: ControllerDecision) -> None:
        scheduler.config = replace(
            scheduler.config,
            strict_cost_matching=decision.strict_cost_matching or scheduler.config.strict_cost_matching,
        )
        for tuning in decision.tunings:
            bucket = _find_bucket(scheduler.buckets, tuning.bucket_id)
            next_probability = bucket.target_probability + tuning.target_probability_delta
            scheduler.update_bucket(
                tuning.bucket_id,
                batch_size=tuning.new_batch_size,
                gradient_accumulation=tuning.new_gradient_accumulation,
                target_probability=next_probability if tuning.target_probability_delta else None,
            )

    def reset_window(self) -> None:
        self.stats.clear()

    def _tune_bucket(
        self,
        bucket: BucketSpec,
        stats: BucketRuntimeStats,
        global_mean: float,
        device_memory_limit_mb: float,
    ) -> BucketTuning | None:
        p95 = stats.p95_step_time_ms
        headroom = 1.0 - (stats.mean_peak_memory_mb / device_memory_limit_mb) if stats.mean_peak_memory_mb else 0.0

        if p95 > global_mean * self.config.high_tail_multiplier:
            if bucket.batch_size > bucket.min_batch_size:
                return BucketTuning(
                    bucket_id=bucket.bucket_id,
                    old_batch_size=bucket.batch_size,
                    new_batch_size=bucket.batch_size - 1,
                    old_gradient_accumulation=bucket.gradient_accumulation,
                    new_gradient_accumulation=bucket.gradient_accumulation,
                    target_probability_delta=self._probability_delta(-1),
                    reason=f"P95 {p95:.1f} ms exceeds {self.config.high_tail_multiplier:.2f}x global mean",
                )
            if bucket.gradient_accumulation < bucket.max_gradient_accumulation:
                return BucketTuning(
                    bucket_id=bucket.bucket_id,
                    old_batch_size=bucket.batch_size,
                    new_batch_size=bucket.batch_size,
                    old_gradient_accumulation=bucket.gradient_accumulation,
                    new_gradient_accumulation=bucket.gradient_accumulation + 1,
                    target_probability_delta=self._probability_delta(-1),
                    reason=f"P95 {p95:.1f} ms high at min batch; increasing accumulation",
                )

        if (
            self.config.allow_batch_growth
            and
            stats.mean_step_time_ms < global_mean * self.config.fast_bucket_multiplier
            and headroom > self.config.memory_headroom_threshold
            and bucket.batch_size < bucket.max_batch_size
        ):
            return BucketTuning(
                bucket_id=bucket.bucket_id,
                old_batch_size=bucket.batch_size,
                new_batch_size=bucket.batch_size + 1,
                old_gradient_accumulation=bucket.gradient_accumulation,
                new_gradient_accumulation=bucket.gradient_accumulation,
                target_probability_delta=self._probability_delta(+1),
                reason=f"mean step time low and memory headroom {headroom:.1%}",
            )

        return None

    def _probability_delta(self, direction: int) -> float:
        if not self.config.allow_probability_adaptation:
            return 0.0
        return direction * self.config.probability_step


@dataclass(frozen=True)
class _BucketControl:
    bucket_id: str
    batch_size: int
    gradient_accumulation: int
    target_probability_delta: float
    prediction: Prediction
    reason: str


class MPCController:
    """Shrinking-horizon model-predictive controller over discrete bucket controls."""

    def __init__(self, config: ControllerConfig | None = None) -> None:
        self.config = config or ControllerConfig()
        self.cost_model = OnlineCalibratedCostModel()

    def update(
        self,
        *,
        step: int,
        buckets: list[BucketSpec],
        stats: dict[str, BucketRuntimeStats],
        device_memory_limit_mb: float,
    ) -> ControllerDecision:
        all_times = [time for row in stats.values() for time in row.step_times_ms]
        if not all_times:
            return ControllerDecision(step, 0.0, 0.0, False, ())

        global_mean = mean(all_times)
        global_p95 = _percentile(all_times, 95.0)
        controls = self._enumerate_controls(buckets)
        baseline = self._score_state(buckets, stats, device_memory_limit_mb, controls=[])

        chosen: list[_BucketControl] = []
        tuned_bucket_ids: set[str] = set()
        for control in controls:
            if control.bucket_id in tuned_bucket_ids:
                continue
            candidate_score = self._score_state(
                buckets,
                stats,
                device_memory_limit_mb,
                controls=chosen + [control],
            )
            if candidate_score < baseline:
                chosen.append(control)
                tuned_bucket_ids.add(control.bucket_id)
                baseline = candidate_score
            if len(chosen) >= self.config.mpc_beam_width:
                break

        tunings = tuple(
            BucketTuning(
                bucket_id=control.bucket_id,
                old_batch_size=_find_bucket(buckets, control.bucket_id).batch_size,
                new_batch_size=control.batch_size,
                old_gradient_accumulation=_find_bucket(buckets, control.bucket_id).gradient_accumulation,
                new_gradient_accumulation=control.gradient_accumulation,
                target_probability_delta=control.target_probability_delta,
                reason=control.reason,
            )
            for control in chosen
        )
        high_idle = any(
            row.mean_idle_time_ms > self.config.idle_time_threshold_ms
            for row in stats.values()
            if row.count > 0
        )
        return ControllerDecision(
            step=step,
            global_mean_step_time_ms=global_mean,
            global_p95_step_time_ms=global_p95,
            strict_cost_matching=high_idle,
            tunings=tunings,
        )

    def _enumerate_controls(self, buckets: list[BucketSpec]) -> list[_BucketControl]:
        controls: list[_BucketControl] = []
        for bucket in buckets:
            for delta_batch in (-1, 0, 1):
                if delta_batch > 0 and not self.config.allow_batch_growth:
                    continue
                next_batch = min(
                    bucket.max_batch_size,
                    max(bucket.min_batch_size, bucket.batch_size + delta_batch),
                )
                for delta_accum in (0, 1):
                    next_accum = min(
                        bucket.max_gradient_accumulation,
                        max(1, bucket.gradient_accumulation + delta_accum),
                    )
                    if next_batch == bucket.batch_size and next_accum == bucket.gradient_accumulation:
                        continue
                    probability_delta = self._probability_delta(delta_batch)
                    features = bucket.features(
                        batch_size=next_batch,
                        gradient_accumulation=next_accum,
                    )
                    prediction = self.cost_model.predict(features)
                    controls.append(
                        _BucketControl(
                            bucket_id=bucket.bucket_id,
                            batch_size=next_batch,
                            gradient_accumulation=next_accum,
                            target_probability_delta=probability_delta,
                            prediction=prediction,
                            reason=self._reason(bucket, next_batch, next_accum, prediction),
                        )
                    )
        controls.sort(key=lambda item: (item.prediction.step_time_ms, item.prediction.peak_memory_mb))
        return controls

    def _score_state(
        self,
        buckets: list[BucketSpec],
        stats: dict[str, BucketRuntimeStats],
        device_memory_limit_mb: float,
        *,
        controls: list[_BucketControl],
    ) -> float:
        control_map = {control.bucket_id: control for control in controls}
        predicted_times = []
        throughput = 0.0
        memory_violation = 0.0
        probability_total = 0.0
        probabilities = []
        for bucket in buckets:
            control = control_map.get(bucket.bucket_id)
            base_prediction = self.cost_model.predict(bucket.features())
            observed = stats.get(bucket.bucket_id)
            memory_scale = 1.0
            if observed and observed.mean_peak_memory_mb > 0 and base_prediction.peak_memory_mb > 0:
                memory_scale = observed.mean_peak_memory_mb / base_prediction.peak_memory_mb
            if control:
                batch_size = control.batch_size
                grad_accum = control.gradient_accumulation
                probability = max(0.0, bucket.target_probability + control.target_probability_delta)
                prediction = control.prediction
            else:
                batch_size = bucket.batch_size
                grad_accum = bucket.gradient_accumulation
                probability = bucket.target_probability
                prediction = self.cost_model.predict(
                    CostFeatures(
                        shape=bucket.shape,
                        batch_size=batch_size,
                        model_type=bucket.metadata.get("model_type", "conv3d"),
                        parallel_mode=bucket.parallel_mode,
                        sp_shards=bucket.sp_shards,
                        dsp_enabled=bucket.dsp_enabled,
                        gradient_accumulation=grad_accum,
                    )
                )

            time_ms = observed.p95_step_time_ms if observed and observed.count else prediction.step_time_ms
            if control:
                scale = control.prediction.step_time_ms / max(
                    1.0,
                    base_prediction.step_time_ms,
                )
                time_ms *= scale
            predicted_times.append(time_ms)
            throughput += batch_size * bucket.shape.latent_tokens / max(1.0, time_ms)
            memory_violation += max(0.0, prediction.peak_memory_mb * memory_scale - device_memory_limit_mb)
            probability_total += probability
            probabilities.append((probability, bucket.target_probability))

        p99 = max(predicted_times) if predicted_times else 0.0
        kl = _probability_kl(probabilities, probability_total)
        throughput_term = self.config.throughput_weight * throughput * 1000.0
        p99_term = self.config.p99_weight * p99
        kl_term = self.config.kl_weight * kl * max(1.0, p99)
        memory_term = memory_violation * 10.0
        churn_term = len(controls) * max(1.0, p99) * 0.02
        return p99_term + kl_term + memory_term + churn_term - throughput_term

    def _probability_delta(self, delta_batch: int) -> float:
        if not self.config.allow_probability_adaptation:
            return 0.0
        if delta_batch > 0:
            return self.config.probability_step
        if delta_batch < 0:
            return -self.config.probability_step
        return 0.0

    @staticmethod
    def _reason(
        bucket: BucketSpec,
        next_batch: int,
        next_accum: int,
        prediction: Prediction,
    ) -> str:
        if next_batch < bucket.batch_size:
            return f"MPC lowers predicted P99 risk to {prediction.step_time_ms:.1f} ms"
        if next_batch > bucket.batch_size:
            return f"MPC uses memory headroom; predicted {prediction.peak_memory_mb:.0f} MB"
        if next_accum > bucket.gradient_accumulation:
            return f"MPC increases accumulation; predicted {prediction.peak_memory_mb:.0f} MB"
        return "MPC no-op"


def _find_bucket(buckets: list[BucketSpec], bucket_id: str) -> BucketSpec:
    for bucket in buckets:
        if bucket.bucket_id == bucket_id:
            return bucket
    raise KeyError(bucket_id)


def _probability_kl(probabilities: list[tuple[float, float]], probability_total: float) -> float:
    if probability_total <= 0:
        return 0.0
    value = 0.0
    for actual, target in probabilities:
        p = actual / probability_total
        q = max(target, 1e-12)
        if p > 0:
            value += p * log(p / q)
    return max(0.0, value)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percentile / 100.0
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
