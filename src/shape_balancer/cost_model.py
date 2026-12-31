"""Cost models for dynamic shape training batches."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil, exp, log, log1p, sqrt
from statistics import mean
from typing import Iterable

from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class HardwareDescriptor:
    """Compact descriptor used to condition calibration on the target accelerator."""

    peak_flops_tf32: float
    peak_flops_bf16: float
    hbm_bandwidth_gb_s: float
    interconnect_bw_gb_s: float
    interconnect_topology: int
    compile_overhead_ms: float

    def __post_init__(self) -> None:
        if self.peak_flops_tf32 <= 0 or self.peak_flops_bf16 <= 0:
            raise ValueError("peak flops must be positive")
        if self.hbm_bandwidth_gb_s <= 0 or self.interconnect_bw_gb_s <= 0:
            raise ValueError("bandwidth values must be positive")
        if self.interconnect_topology < 0:
            raise ValueError("interconnect_topology must be non-negative")
        if self.compile_overhead_ms < 0:
            raise ValueError("compile_overhead_ms must be non-negative")

    @classmethod
    def for_name(cls, name: str) -> "HardwareDescriptor":
        """Return built-in descriptors for common experiment targets."""

        normalized = name.lower().replace("-", "").replace("_", "")
        presets = {
            "4090": cls(165.0, 330.0, 1008.0, 64.0, 0, 45.0),
            "rtx4090": cls(165.0, 330.0, 1008.0, 64.0, 0, 45.0),
            "3090": cls(71.0, 142.0, 936.0, 32.0, 0, 45.0),
            "rtx3090": cls(71.0, 142.0, 936.0, 32.0, 0, 45.0),
            "a100": cls(156.0, 312.0, 2039.0, 600.0, 1, 30.0),
            "a10080g": cls(156.0, 312.0, 2039.0, 600.0, 1, 30.0),
            "a800": cls(156.0, 312.0, 2039.0, 400.0, 1, 30.0),
            "a80080g": cls(156.0, 312.0, 2039.0, 400.0, 1, 30.0),
            "l4": cls(60.5, 121.0, 300.0, 32.0, 0, 40.0),
            "nvidial4": cls(60.5, 121.0, 300.0, 32.0, 0, 40.0),
            "t4": cls(32.5, 65.0, 300.0, 16.0, 0, 50.0),
            "teslat4": cls(32.5, 65.0, 300.0, 16.0, 0, 50.0),
            "910b": cls(160.0, 320.0, 1300.0, 392.0, 2, 55.0),
            "ascend910b": cls(160.0, 320.0, 1300.0, 392.0, 2, 55.0),
        }
        try:
            return presets[normalized]
        except KeyError as exc:
            choices = ", ".join(sorted(presets))
            raise ValueError(f"unknown hardware descriptor {name!r}; choose from {choices}") from exc

    def vector(self) -> list[float]:
        """Six log-normalized hardware features.

        The constants are reference values, not claims about a specific product generation. They
        keep the feature scale stable across commodity GPUs, datacenter GPUs, and Ascend-class
        accelerators.
        """

        return [
            log1p(self.peak_flops_tf32 / 100.0),
            log1p(self.peak_flops_bf16 / 100.0),
            log1p(self.hbm_bandwidth_gb_s / 1000.0),
            log1p(self.interconnect_bw_gb_s / 100.0),
            float(self.interconnect_topology) / 2.0,
            log1p(self.compile_overhead_ms / 10.0),
        ]


@dataclass(frozen=True)
class CostFeatures:
    """Features that affect runtime for one bucket batch on one DP/SP group."""

    shape: ShapeSpec
    batch_size: int
    model_type: str = "dit"
    precision: str = "bf16"
    parallel_mode: str = "dp"
    sp_shards: int = 1
    dsp_enabled: bool = False
    vae_mode: str = "latent"
    gradient_accumulation: int = 1

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.sp_shards <= 0:
            raise ValueError("sp_shards must be positive")
        if self.gradient_accumulation <= 0:
            raise ValueError("gradient_accumulation must be positive")

    @property
    def micro_batch_size(self) -> int:
        return max(1, ceil(self.batch_size / self.gradient_accumulation))

    @property
    def latent_tokens(self) -> int:
        return self.shape.latent_tokens

    @property
    def effective_text_tokens(self) -> int:
        return self.shape.text_tokens

    def calibration_vector(self, hardware: HardwareDescriptor | None = None) -> list[float]:
        """Small, stable feature vector for online ridge calibration."""

        shape = self.shape
        if hardware is not None:
            shape_terms = [
                1.0,
                log1p(self.batch_size),
                log1p(shape.latent_tokens),
                log1p(shape.spatial_tokens),
                log1p(shape.frames),
                1.0 if shape.is_video else 0.0,
            ]
            hardware_terms = hardware.vector()
            cross_terms = [
                shape_terms[2] * hardware_terms[0],
                shape_terms[2] * hardware_terms[1],
                shape_terms[3] * hardware_terms[2],
                shape_terms[4] * hardware_terms[3],
                shape_terms[5] * hardware_terms[4],
                log1p(self.gradient_accumulation) * hardware_terms[5],
            ]
            return shape_terms + hardware_terms + cross_terms

        return [
            1.0,
            log1p(self.batch_size),
            log1p(self.micro_batch_size),
            log1p(shape.latent_tokens),
            log1p(shape.spatial_tokens),
            log1p(shape.frames),
            1.0 if shape.is_video else 0.0,
            log1p(self.sp_shards),
            1.0 if self.dsp_enabled else 0.0,
            log1p(self.gradient_accumulation),
            1.0 if self.model_type == "conv3d" else 0.0,
            1.0 if self.model_type == "patch_attention" else 0.0,
        ]


@dataclass(frozen=True)
class Prediction:
    """Predicted cost for one group-local bucket batch."""

    step_time_ms: float
    peak_memory_mb: float
    compute_time_ms: float
    communication_time_ms: float
    all_reduce_wait_ms: float
    compile_or_graph_cache_hit: bool = True

    def scaled(self, time_scale: float = 1.0, memory_scale: float = 1.0) -> "Prediction":
        return replace(
            self,
            step_time_ms=self.step_time_ms * time_scale,
            peak_memory_mb=self.peak_memory_mb * memory_scale,
            compute_time_ms=self.compute_time_ms * time_scale,
            communication_time_ms=self.communication_time_ms * time_scale,
            all_reduce_wait_ms=self.all_reduce_wait_ms * time_scale,
        )

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "step_time_ms": round(self.step_time_ms, 4),
            "peak_memory_mb": round(self.peak_memory_mb, 4),
            "compute_time_ms": round(self.compute_time_ms, 4),
            "communication_time_ms": round(self.communication_time_ms, 4),
            "all_reduce_wait_ms": round(self.all_reduce_wait_ms, 4),
            "compile_or_graph_cache_hit": self.compile_or_graph_cache_hit,
        }


@dataclass(frozen=True)
class ProfileRecord:
    """Observed runtime sample emitted by a training loop or synthetic benchmark."""

    step: int
    bucket_id: str
    group_id: int
    features: CostFeatures
    observed_step_time_ms: float
    observed_peak_memory_mb: float | None = None
    observed_compute_time_ms: float | None = None
    observed_communication_time_ms: float | None = None
    rank_idle_time_ms: float = 0.0
    all_reduce_wait_ms: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


class AnalyticalPrior:
    """Analytical workload prior for image/video DiT-style training.

    The coefficients are intentionally conservative and interpretable. Real deployments should
    calibrate them with `OnlineCalibratedCostModel` rather than relying on absolute values.
    """

    def __init__(
        self,
        *,
        base_step_time_ms: float = 36.0,
        image_attention_ms_per_unit: float = 1.6e-6,
        video_spatial_attention_ms_per_unit: float = 8.0e-7,
        video_temporal_attention_ms_per_unit: float = 1.2e-6,
        mlp_ms_per_token: float = 0.004,
        base_memory_mb: float = 7200.0,
        activation_mb_per_token: float = 0.0032,
        attention_buffer_mb_per_sqrt_unit: float = 0.16,
        communication_base_ms: float = 4.0,
        communication_ms_per_mtoken: float = 1.2,
    ) -> None:
        self.base_step_time_ms = base_step_time_ms
        self.image_attention_ms_per_unit = image_attention_ms_per_unit
        self.video_spatial_attention_ms_per_unit = video_spatial_attention_ms_per_unit
        self.video_temporal_attention_ms_per_unit = video_temporal_attention_ms_per_unit
        self.mlp_ms_per_token = mlp_ms_per_token
        self.base_memory_mb = base_memory_mb
        self.activation_mb_per_token = activation_mb_per_token
        self.attention_buffer_mb_per_sqrt_unit = attention_buffer_mb_per_sqrt_unit
        self.communication_base_ms = communication_base_ms
        self.communication_ms_per_mtoken = communication_ms_per_mtoken

    def predict(self, features: CostFeatures) -> Prediction:
        shape = features.shape
        micro_batch = features.micro_batch_size
        accum = features.gradient_accumulation
        shard_factor = max(1, features.sp_shards)
        parallel_factor = shard_factor * (1.35 if features.dsp_enabled else 1.0)

        if shape.is_video:
            spatial = shape.spatial_tokens
            frames = shape.latent_frames
            spatial_attention = micro_batch * frames * (spatial**2)
            temporal_attention = micro_batch * spatial * (frames**2)
            attention_ms = (
                spatial_attention * self.video_spatial_attention_ms_per_unit
                + temporal_attention * self.video_temporal_attention_ms_per_unit
            ) / parallel_factor
        else:
            attention_units = micro_batch * (shape.latent_tokens**2)
            attention_ms = attention_units * self.image_attention_ms_per_unit / parallel_factor

        token_work = micro_batch * shape.latent_tokens
        mlp_ms = token_work * self.mlp_ms_per_token / sqrt(shard_factor)
        compute_ms_per_micro = self.base_step_time_ms + attention_ms + mlp_ms

        communication_ms = self._communication_time_ms(features, token_work)
        graph_penalty_ms = 0.0 if self._likely_graph_cache_hit(features) else 25.0
        step_time_ms = accum * compute_ms_per_micro + communication_ms + graph_penalty_ms

        memory_mb = self._memory_mb(features, micro_batch)
        wait_ms = communication_ms * 0.35 if features.parallel_mode != "dp" else communication_ms * 0.15
        return Prediction(
            step_time_ms=step_time_ms,
            peak_memory_mb=memory_mb,
            compute_time_ms=accum * compute_ms_per_micro,
            communication_time_ms=communication_ms,
            all_reduce_wait_ms=wait_ms,
            compile_or_graph_cache_hit=graph_penalty_ms == 0.0,
        )

    def _communication_time_ms(self, features: CostFeatures, token_work: int) -> float:
        mtoken = token_work / 1_000_000
        mode_scale = {
            "dp": 1.0,
            "sp": 1.25,
            "dsp": 1.45,
            "hybrid": 1.55,
        }.get(features.parallel_mode, 1.1)
        if features.dsp_enabled:
            mode_scale = max(mode_scale, 1.45)
        return self.communication_base_ms + self.communication_ms_per_mtoken * mtoken * mode_scale

    def _memory_mb(self, features: CostFeatures, micro_batch: int) -> float:
        dtype_scale = {
            "fp32": 2.0,
            "tf32": 2.0,
            "fp16": 1.0,
            "bf16": 1.0,
            "fp8": 0.58,
        }.get(features.precision, 1.0)
        shape = features.shape
        token_memory = micro_batch * shape.latent_tokens * self.activation_mb_per_token * dtype_scale

        if shape.is_video:
            attention_units = micro_batch * (
                shape.latent_frames * (shape.spatial_tokens**2)
                + shape.spatial_tokens * (shape.latent_frames**2)
            )
        else:
            attention_units = micro_batch * (shape.latent_tokens**2)
        attention_memory = sqrt(attention_units) * self.attention_buffer_mb_per_sqrt_unit * dtype_scale
        shard_divisor = max(1.0, sqrt(features.sp_shards))
        return self.base_memory_mb + token_memory + attention_memory / shard_divisor

    def _likely_graph_cache_hit(self, features: CostFeatures) -> bool:
        shape = features.shape
        if shape.is_video:
            return shape.height % 64 == 0 and shape.width % 64 == 0 and shape.frames in {8, 16, 24, 32}
        return shape.height % 64 == 0 and shape.width % 64 == 0


class OnlineCalibratedCostModel:
    """Online ridge correction on top of an analytical prior."""

    def __init__(
        self,
        prior: AnalyticalPrior | None = None,
        *,
        min_records: int = 8,
        ridge_alpha: float = 0.2,
        refit_interval: int = 16,
        min_scale: float = 0.25,
        max_scale: float = 4.0,
        hardware: HardwareDescriptor | None = None,
        calibration_time_field: str = "step_time",
        clamp_calibration_scale: bool = False,
    ) -> None:
        self.prior = prior or AnalyticalPrior()
        self.min_records = min_records
        self.ridge_alpha = ridge_alpha
        self.refit_interval = refit_interval
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.hardware = hardware
        self.calibration_time_field = calibration_time_field
        self.clamp_calibration_scale = clamp_calibration_scale
        self.records: list[ProfileRecord] = []
        self._time_weights: list[float] | None = None
        self._memory_weights: list[float] | None = None

    def predict(self, features: CostFeatures) -> Prediction:
        base = self.prior.predict(features)
        if not self._time_weights:
            return base
        vector = features.calibration_vector(self.hardware)
        time_scale = self._bounded_scale(exp(_dot(self._time_weights, vector)))
        memory_scale = 1.0
        if self._memory_weights:
            memory_scale = self._bounded_scale(exp(_dot(self._memory_weights, vector)))
        return base.scaled(time_scale=time_scale, memory_scale=memory_scale)

    def observe(self, record: ProfileRecord) -> None:
        self.records.append(record)
        if len(self.records) >= self.min_records and len(self.records) % self.refit_interval == 0:
            self.fit()

    def _calibration_time_ms(self, record: ProfileRecord) -> float:
        if self.calibration_time_field == "compute_time":
            return float(record.observed_compute_time_ms or record.observed_step_time_ms)
        return _effective_time_ms(record)

    def fit(self) -> None:
        usable = [
            record
            for record in self.records
            if not (record.metadata or {}).get("ddp_wait_contaminated", False)
            and self._calibration_time_ms(record) > 0
            and self.prior.predict(record.features).step_time_ms > 0
        ]
        if len(usable) < self.min_records:
            return
        rows = [record.features.calibration_vector(self.hardware) for record in usable]
        y_time = [
            log(self._calibration_time_ms(record) / self.prior.predict(record.features).step_time_ms)
            for record in usable
        ]
        self._time_weights = _ridge_solve(rows, y_time, self.ridge_alpha)

        memory_records = [
            record
            for record in usable
            if record.observed_peak_memory_mb and record.observed_peak_memory_mb > 0
        ]
        if len(memory_records) >= self.min_records:
            memory_rows = [record.features.calibration_vector(self.hardware) for record in memory_records]
            y_memory = [
                log(record.observed_peak_memory_mb / self.prior.predict(record.features).peak_memory_mb)
                for record in memory_records
            ]
            memory_weights = _ridge_solve(memory_rows, y_memory, self.ridge_alpha)
            if memory_rows and all(row == memory_rows[0] for row in memory_rows):
                exact_scale = exp(mean(y_memory))
                # A degenerate all-identical feature matrix is rank-deficient.
                # Use only the intercept, because all nonconstant coefficients
                # are unidentifiable in this setting.
                self._memory_weights = [log(exact_scale)] + [0.0] * (len(memory_weights) - 1)
            else:
                self._memory_weights = memory_weights

    def mean_absolute_percentage_error(self, records: Iterable[ProfileRecord] | None = None) -> float:
        rows = list(records or self.records)
        errors = []
        for record in rows:
            if record.observed_step_time_ms <= 0:
                continue
            prediction = self.predict(record.features).step_time_ms
            errors.append(abs(prediction - record.observed_step_time_ms) / record.observed_step_time_ms)
        return mean(errors) if errors else 0.0

    def _bounded_scale(self, scale: float) -> float:
        if self.clamp_calibration_scale:
            return min(self.max_scale, max(self.min_scale, scale))
        # The online fit is a correction layer, not a hard safety clamp. Clamping
        # memory to 4x can still miss harness-scale realities (for example, tiny
        # validation models whose observed memory is far below the analytical prior).
        # Keep nonpositive and wildly non-finite predictions bounded, but otherwise
        # trust the calibrated ratio.
        if not (scale > 0.0 and scale < float("inf")):
            return self.min_scale
        return scale


class MetaCalibratedCostModel:
    """Hardware-conditioned few-shot calibration with a Reptile-style initializer.

    This intentionally uses small pure-Python SGD instead of a neural dependency. It gives the
    artifact the algorithmic surface from `INNOVATIONS.md` while keeping the runtime lightweight
    enough for unit tests and CPU-only environments.
    """

    def __init__(
        self,
        prior: AnalyticalPrior | None = None,
        hardware: HardwareDescriptor | None = None,
        *,
        learning_rate: float = 0.08,
        weight_decay: float = 1e-4,
        min_scale: float = 0.20,
        max_scale: float = 5.0,
    ) -> None:
        self.prior = prior or AnalyticalPrior()
        self.hardware = hardware or HardwareDescriptor.for_name("4090")
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.records: list[ProfileRecord] = []
        self._time_theta: list[float] | None = None
        self._memory_theta: list[float] | None = None

    def predict(self, features: CostFeatures) -> Prediction:
        base = self.prior.predict(features)
        vector = features.calibration_vector(self.hardware)
        time_scale = 1.0
        memory_scale = 1.0
        if self._time_theta:
            time_scale = self._bounded_scale(exp(_dot(self._time_theta, vector)))
        if self._memory_theta:
            memory_scale = self._bounded_scale(exp(_dot(self._memory_theta, vector)))
        return base.scaled(time_scale=time_scale, memory_scale=memory_scale)

    def observe(self, record: ProfileRecord) -> None:
        self.records.append(record)

    def meta_pretrain(
        self,
        episodes: Iterable[Iterable[ProfileRecord]],
        *,
        inner_steps: int = 5,
        meta_step: float = 0.10,
    ) -> None:
        """Meta-initialize from source-hardware profiling episodes."""

        for episode in episodes:
            records = list(episode)
            if not records:
                continue
            self._ensure_width(records[0].features)
            start = list(self._time_theta or [])
            adapted = self._inner_fit_time(records, steps=inner_steps, init=start)
            self._time_theta = _interpolate(start, adapted, meta_step)

            memory_records = [record for record in records if record.observed_peak_memory_mb]
            if memory_records:
                memory_start = list(self._memory_theta or [0.0 for _ in adapted])
                memory_adapted = self._inner_fit_memory(
                    memory_records,
                    steps=inner_steps,
                    init=memory_start,
                )
                self._memory_theta = _interpolate(memory_start, memory_adapted, meta_step)

    def adapt(self, records: Iterable[ProfileRecord] | None = None, *, steps: int = 100) -> None:
        """Few-shot adapt the meta initialization to the current hardware."""

        rows = list(records if records is not None else self.records)
        if not rows:
            return
        self._ensure_width(rows[0].features)
        self._time_theta = self._inner_fit_time(rows, steps=steps, init=self._time_theta)
        memory_rows = [record for record in rows if record.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._inner_fit_memory(
                memory_rows,
                steps=steps,
                init=self._memory_theta,
            )

    def mean_absolute_percentage_error(self, records: Iterable[ProfileRecord] | None = None) -> float:
        rows = list(records if records is not None else self.records)
        errors = []
        for record in rows:
            if record.observed_step_time_ms <= 0:
                continue
            prediction = self.predict(record.features).step_time_ms
            errors.append(abs(prediction - record.observed_step_time_ms) / record.observed_step_time_ms)
        return mean(errors) if errors else 0.0

    def _ensure_width(self, features: CostFeatures) -> None:
        width = len(features.calibration_vector(self.hardware))
        if self._time_theta is None:
            self._time_theta = [0.0 for _ in range(width)]
        if self._memory_theta is None:
            self._memory_theta = [0.0 for _ in range(width)]

    def _inner_fit_time(
        self,
        records: list[ProfileRecord],
        *,
        steps: int,
        init: list[float] | None,
    ) -> list[float]:
        return _sgd_log_ratio_fit(
            records,
            self.prior,
            self.hardware,
            init,
            steps=steps,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            target="time",
        )

    def _inner_fit_memory(
        self,
        records: list[ProfileRecord],
        *,
        steps: int,
        init: list[float] | None,
    ) -> list[float]:
        return _sgd_log_ratio_fit(
            records,
            self.prior,
            self.hardware,
            init,
            steps=steps,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            target="memory",
        )

    def _bounded_scale(self, scale: float) -> float:
        return min(self.max_scale, max(self.min_scale, scale))


def _dot(weights: list[float], values: list[float]) -> float:
    return sum(weight * value for weight, value in zip(weights, values))


def _interpolate(start: list[float], end: list[float], amount: float) -> list[float]:
    if not start:
        start = [0.0 for _ in end]
    return [old + amount * (new - old) for old, new in zip(start, end)]


def _effective_time_ms(record: ProfileRecord) -> float:
    meta = record.metadata or {}
    uncontended = meta.get("uncontended_step_time_ms")
    if uncontended is not None and float(uncontended) > 0:
        return float(uncontended)
    return float(record.observed_step_time_ms)


def _sgd_log_ratio_fit(
    records: list[ProfileRecord],
    prior: AnalyticalPrior,
    hardware: HardwareDescriptor,
    init: list[float] | None,
    *,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    target: str,
) -> list[float]:
    usable = [
        record
        for record in records
        if not (record.metadata or {}).get("ddp_wait_contaminated", False)
        and _effective_time_ms(record) > 0
        and prior.predict(record.features).step_time_ms > 0
    ]
    if target == "memory":
        usable = [
            record
            for record in usable
            if record.observed_peak_memory_mb
            and record.observed_peak_memory_mb > 0
            and prior.predict(record.features).peak_memory_mb > 0
        ]
    if not usable:
        return list(init or [])

    width = len(usable[0].features.calibration_vector(hardware))
    theta = list(init or [0.0 for _ in range(width)])
    if len(theta) != width:
        theta = [0.0 for _ in range(width)]

    for _ in range(max(1, steps)):
        for record in usable:
            vector = record.features.calibration_vector(hardware)
            base = prior.predict(record.features)
            if target == "memory":
                observed = float(record.observed_peak_memory_mb or 0.0)
                base_value = base.peak_memory_mb
            else:
                observed = _effective_time_ms(record)
                base_value = base.step_time_ms
            desired = log(observed / base_value)
            error = _dot(theta, vector) - desired
            normalizer = max(1.0, sum(value * value for value in vector))
            for index, value in enumerate(vector):
                gradient = error * value / normalizer + weight_decay * theta[index]
                theta[index] -= learning_rate * gradient
    return theta


def _ridge_solve(rows: list[list[float]], y: list[float], alpha: float) -> list[float]:
    if not rows:
        return []
    width = len(rows[0])
    matrix = [[0.0 for _ in range(width)] for _ in range(width)]
    rhs = [0.0 for _ in range(width)]

    for row, target in zip(rows, y):
        for i in range(width):
            rhs[i] += row[i] * target
            for j in range(width):
                matrix[i][j] += row[i] * row[j]
    for i in range(width):
        matrix[i][i] += alpha

    return _gaussian_elimination(matrix, rhs)


def _gaussian_elimination(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    a = [row[:] + [value] for row, value in zip(matrix, rhs)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) < 1e-12:
            continue
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        for item in range(col, n + 1):
            a[col][item] /= divisor
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            if factor == 0:
                continue
            for item in range(col, n + 1):
                a[row][item] -= factor * a[col][item]

    return [a[i][n] if abs(a[i][i]) > 1e-12 else 0.0 for i in range(n)]
