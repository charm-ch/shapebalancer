"""Run E4 cost-model ablation from saved profiler JSONL records."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Iterable

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from shape_balancer.cost_model import (
    AnalyticalPrior,
    CostFeatures,
    HardwareDescriptor,
    OnlineCalibratedCostModel,
    Prediction,
    ProfileRecord,
)
from shape_balancer.shapes import ShapeSpec


@dataclass(frozen=True)
class E4Dataset:
    record: ProfileRecord
    hardware: str
    domain: str
    workload: str
    source_path: Path

    @classmethod
    def from_json_row(
        cls,
        row: dict,
        *,
        hardware: str,
        domain: str,
        workload: str,
        source_path: Path,
    ) -> "E4Dataset":
        shape = _shape_from_row(row.get("shape") or row.get("metadata", {}).get("effective_shape") or {})
        features = CostFeatures(
            shape=shape,
            batch_size=int(row.get("batch_size") or row.get("micro_batch_size") or 1),
            model_type=_model_type(row),
            precision=str(row.get("precision") or row.get("metadata", {}).get("precision") or "bf16"),
            parallel_mode=str(row.get("parallel_mode") or "dp"),
            sp_shards=int(row.get("sp_shards") or 1),
            dsp_enabled=bool(row.get("dsp_enabled") or False),
            gradient_accumulation=int(row.get("gradient_accumulation") or 1),
        )
        record = ProfileRecord(
            step=int(row.get("step") or 0),
            bucket_id=str(row.get("bucket_id") or shape.label),
            group_id=int(row.get("group_id") or 0),
            features=features,
            observed_step_time_ms=float(row.get("observed_step_time_ms") or 0.0),
            observed_peak_memory_mb=_optional_float(row.get("observed_peak_memory_mb")),
            observed_compute_time_ms=_optional_float(row.get("observed_compute_time_ms")),
            observed_communication_time_ms=_optional_float(row.get("observed_communication_time_ms")),
            rank_idle_time_ms=float(row.get("rank_idle_time_ms") or 0.0),
            all_reduce_wait_ms=float(row.get("all_reduce_wait_ms") or 0.0),
            metadata=dict(row.get("metadata") or {}),
        )
        return cls(record=record, hardware=hardware.lower(), domain=domain, workload=workload, source_path=source_path)


@dataclass(frozen=True)
class E4GroupDataset:
    rows: tuple[E4Dataset, ...]
    hardware: str
    domain: str
    workload: str
    step: int
    world_size: int
    feature_vector: tuple[float, ...]
    prior_prediction: Prediction
    observed_step_time_ms: float
    observed_peak_memory_mb: float | None
    source_paths: tuple[Path, ...]


class SklearnCostModel:
    def __init__(self, regressor_factory, hardware: HardwareDescriptor) -> None:
        self.hardware = hardware
        self.time_scaler = StandardScaler()
        self.memory_scaler = StandardScaler()
        self.time_model = regressor_factory()
        self.memory_model = regressor_factory()
        self.prior = AnalyticalPrior()

    def fit(self, rows: list[E4Dataset]) -> None:
        x = [_feature_vector(row) for row in rows]
        y_time = [math.log(row.record.observed_step_time_ms / self.prior.predict(row.record.features).step_time_ms) for row in rows]
        mem_rows = [row for row in rows if row.record.observed_peak_memory_mb and row.record.observed_peak_memory_mb > 0]
        y_mem = [
            math.log(float(row.record.observed_peak_memory_mb) / self.prior.predict(row.record.features).peak_memory_mb)
            for row in mem_rows
        ]
        self.time_model.fit(self.time_scaler.fit_transform(x), y_time)
        self.memory_model.fit(self.memory_scaler.fit_transform([_feature_vector(row) for row in mem_rows]), y_mem)

    def predict(self, row: E4Dataset) -> Prediction:
        base = self.prior.predict(row.record.features)
        x = [_feature_vector(row)]
        time_scale = _bounded_exp(float(self.time_model.predict(self.time_scaler.transform(x))[0]), 0.20, 5.0)
        memory_scale = _bounded_exp(float(self.memory_model.predict(self.memory_scaler.transform(x))[0]), 0.20, 5.0)
        return base.scaled(time_scale=time_scale, memory_scale=memory_scale)


class E4GroupSklearnCostModel:
    def __init__(self, regressor_factory, hardware: HardwareDescriptor) -> None:
        self.hardware = hardware
        self.time_scaler = StandardScaler()
        self.memory_scaler = StandardScaler()
        self.time_model = regressor_factory()
        self.memory_model = regressor_factory()

    def fit(self, rows: list[E4GroupDataset]) -> None:
        x = [row.feature_vector for row in rows]
        y_time = [math.log(row.observed_step_time_ms / row.prior_prediction.step_time_ms) for row in rows]
        memory_rows = [row for row in rows if row.observed_peak_memory_mb and row.observed_peak_memory_mb > 0]
        y_memory = [
            math.log(float(row.observed_peak_memory_mb) / row.prior_prediction.peak_memory_mb) for row in memory_rows
        ]
        self.time_model.fit(self.time_scaler.fit_transform(x), y_time)
        self.memory_model.fit(self.memory_scaler.fit_transform([row.feature_vector for row in memory_rows]), y_memory)

    def predict(self, row: E4GroupDataset) -> Prediction:
        x = [row.feature_vector]
        time_scale = _bounded_exp(float(self.time_model.predict(self.time_scaler.transform(x))[0]), 0.20, 5.0)
        memory_scale = _bounded_exp(float(self.memory_model.predict(self.memory_scaler.transform(x))[0]), 0.20, 5.0)
        return row.prior_prediction.scaled(time_scale=time_scale, memory_scale=memory_scale)


class E4MetaCostModel:
    """Reptile-style linear calibration over the same contextual features as C3/C4."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.16,
        weight_decay: float = 1e-4,
        min_scale: float = 0.20,
        max_scale: float = 5.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.prior = AnalyticalPrior()
        self._time_theta: list[float] | None = None
        self._memory_theta: list[float] | None = None
        self.meta_pretrain_records = 0

    def feature_vector(self, row: E4Dataset) -> list[float]:
        return _feature_vector(row)

    def predict(self, row: E4Dataset) -> Prediction:
        base = self.prior.predict(row.record.features)
        vector = self.feature_vector(row)
        time_scale = self._scale(self._time_theta, vector)
        memory_scale = self._scale(self._memory_theta, vector)
        return base.scaled(time_scale=time_scale, memory_scale=memory_scale)

    def meta_pretrain(
        self,
        episodes: Iterable[Iterable[E4Dataset]],
        *,
        inner_steps: int = 5,
        meta_step: float = 0.10,
    ) -> None:
        for episode in episodes:
            rows = list(episode)
            if not rows:
                continue
            self.meta_pretrain_records += len(rows)
            self._ensure_width(rows[0])
            time_start = list(self._time_theta or [])
            time_adapted = self._fit(rows, target="time", steps=inner_steps, init=time_start)
            self._time_theta = _interpolate(time_start, time_adapted, meta_step)

            memory_rows = [row for row in rows if row.record.observed_peak_memory_mb]
            if memory_rows:
                memory_start = list(self._memory_theta or [])
                memory_adapted = self._fit(memory_rows, target="memory", steps=inner_steps, init=memory_start)
                self._memory_theta = _interpolate(memory_start, memory_adapted, meta_step)

    def adapt(self, rows: Iterable[E4Dataset], *, steps: int = 100) -> None:
        records = list(rows)
        if not records:
            return
        self._ensure_width(records[0])
        self._time_theta = self._fit(records, target="time", steps=steps, init=self._time_theta)
        memory_rows = [row for row in records if row.record.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._fit(memory_rows, target="memory", steps=steps, init=self._memory_theta)

    def _ensure_width(self, row: E4Dataset) -> None:
        width = len(self.feature_vector(row))
        if self._time_theta is None:
            self._time_theta = [0.0 for _ in range(width)]
        if self._memory_theta is None:
            self._memory_theta = [0.0 for _ in range(width)]

    def _fit(
        self,
        rows: list[E4Dataset],
        *,
        target: str,
        steps: int,
        init: list[float] | None,
    ) -> list[float]:
        theta = list(init or [0.0 for _ in self.feature_vector(rows[0])])
        for _ in range(max(1, steps)):
            for row in rows:
                vector = self.feature_vector(row)
                base = self.prior.predict(row.record.features)
                if target == "memory":
                    observed = float(row.record.observed_peak_memory_mb or 0.0)
                    base_value = base.peak_memory_mb
                else:
                    observed = row.record.observed_step_time_ms
                    base_value = base.step_time_ms
                if observed <= 0 or base_value <= 0:
                    continue
                desired = math.log(observed / base_value)
                error = sum(weight * value for weight, value in zip(theta, vector)) - desired
                normalizer = max(1.0, sum(value * value for value in vector))
                for index, value in enumerate(vector):
                    gradient = error * value / normalizer + self.weight_decay * theta[index]
                    theta[index] -= self.learning_rate * gradient
        return theta

    def _scale(self, theta: list[float] | None, vector: list[float]) -> float:
        if not theta:
            return 1.0
        value = math.exp(max(-20.0, min(20.0, sum(weight * item for weight, item in zip(theta, vector)))))
        return min(self.max_scale, max(self.min_scale, value))


class E4MetaRidgeCostModel:
    """Closed-form target adaptation regularized toward a source meta initialization."""

    def __init__(self, *, alpha: float = 1.0, min_scale: float = 0.20, max_scale: float = 5.0) -> None:
        self.alpha = alpha
        self.min_scale = min_scale
        self.max_scale = max_scale
        self._time_theta: list[float] | None = None
        self._memory_theta: list[float] | None = None
        self.meta_pretrain_records = 0

    def meta_pretrain(self, episodes: Iterable[Iterable[E4GroupDataset]]) -> None:
        rows = [row for episode in episodes for row in episode]
        self.meta_pretrain_records = len(rows)
        if not rows:
            return
        self._time_theta = self._ridge_fit(rows, target="time", center=None)
        memory_rows = [row for row in rows if row.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._ridge_fit(memory_rows, target="memory", center=None)

    def adapt(self, rows: Iterable[E4GroupDataset]) -> None:
        records = list(rows)
        if not records:
            return
        self._time_theta = self._ridge_fit(records, target="time", center=self._time_theta)
        memory_rows = [row for row in records if row.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._ridge_fit(memory_rows, target="memory", center=self._memory_theta)

    def predict(self, row: E4GroupDataset) -> Prediction:
        time_scale = self._scale(self._time_theta, row.feature_vector)
        memory_scale = self._scale(self._memory_theta, row.feature_vector)
        return row.prior_prediction.scaled(time_scale=time_scale, memory_scale=memory_scale)

    def _ridge_fit(
        self,
        rows: list[E4GroupDataset],
        *,
        target: str,
        center: list[float] | None,
    ) -> list[float]:
        x = [list(row.feature_vector) for row in rows]
        if target == "memory":
            y = [math.log(float(row.observed_peak_memory_mb or 0.0) / row.prior_prediction.peak_memory_mb) for row in rows]
        else:
            y = [math.log(row.observed_step_time_ms / row.prior_prediction.step_time_ms) for row in rows]
        width = len(x[0])
        center_values = list(center or [0.0 for _ in range(width)])
        centered_y = [target_value - sum(value * weight for value, weight in zip(vector, center_values)) for vector, target_value in zip(x, y)]
        model = Ridge(alpha=self.alpha, fit_intercept=False, solver="cholesky")
        model.fit(x, centered_y)
        delta = [float(value) for value in model.coef_]
        return [base + change for base, change in zip(center_values, delta)]

    def _scale(self, theta: list[float] | None, vector: tuple[float, ...]) -> float:
        if not theta:
            return 1.0
        value = math.exp(max(-20.0, min(20.0, sum(weight * item for weight, item in zip(theta, vector)))))
        return min(self.max_scale, max(self.min_scale, value))


class E4RowMetaRidgeCostModel:
    """Meta-ridge adaptation over the original rank-record feature representation."""

    def __init__(self, *, alpha: float = 1.0, min_scale: float = 0.20, max_scale: float = 5.0) -> None:
        self.alpha = alpha
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.prior = AnalyticalPrior()
        self._time_theta: list[float] | None = None
        self._memory_theta: list[float] | None = None
        self.meta_pretrain_records = 0

    def meta_pretrain(self, episodes: Iterable[Iterable[E4Dataset]]) -> None:
        rows = [row for episode in episodes for row in episode]
        self.meta_pretrain_records = len(rows)
        if not rows:
            return
        self._time_theta = self._ridge_fit(rows, target="time", center=None)
        memory_rows = [row for row in rows if row.record.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._ridge_fit(memory_rows, target="memory", center=None)

    def adapt(self, rows: Iterable[E4Dataset]) -> None:
        records = list(rows)
        if not records:
            return
        self._time_theta = self._ridge_fit(records, target="time", center=self._time_theta)
        memory_rows = [row for row in records if row.record.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._ridge_fit(memory_rows, target="memory", center=self._memory_theta)

    def predict(self, row: E4Dataset) -> Prediction:
        base = self.prior.predict(row.record.features)
        vector = _feature_vector(row)
        return base.scaled(
            time_scale=self._scale(self._time_theta, vector),
            memory_scale=self._scale(self._memory_theta, vector),
        )

    def _ridge_fit(
        self,
        rows: list[E4Dataset],
        *,
        target: str,
        center: list[float] | None,
    ) -> list[float]:
        x = [_feature_vector(row) for row in rows]
        if target == "memory":
            y = [
                math.log(float(row.record.observed_peak_memory_mb or 0.0) / self.prior.predict(row.record.features).peak_memory_mb)
                for row in rows
            ]
        else:
            y = [
                math.log(row.record.observed_step_time_ms / self.prior.predict(row.record.features).step_time_ms)
                for row in rows
            ]
        width = len(x[0])
        center_values = list(center or [0.0 for _ in range(width)])
        centered_y = [target_value - sum(value * weight for value, weight in zip(vector, center_values)) for vector, target_value in zip(x, y)]
        model = Ridge(alpha=self.alpha, fit_intercept=False, solver="cholesky")
        model.fit(x, centered_y)
        return [base + float(change) for base, change in zip(center_values, model.coef_)]

    def _scale(self, theta: list[float] | None, vector: list[float]) -> float:
        if not theta:
            return 1.0
        value = math.exp(max(-20.0, min(20.0, sum(weight * item for weight, item in zip(theta, vector)))))
        return min(self.max_scale, max(self.min_scale, value))


class E4GroupMetaCostModel:
    """Original sequential-SGD meta learner applied to global-step features."""

    def __init__(
        self,
        *,
        learning_rate: float = 0.16,
        weight_decay: float = 1e-4,
        min_scale: float = 0.20,
        max_scale: float = 5.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.min_scale = min_scale
        self.max_scale = max_scale
        self._time_theta: list[float] | None = None
        self._memory_theta: list[float] | None = None
        self.meta_pretrain_records = 0

    def predict(self, row: E4GroupDataset) -> Prediction:
        time_scale = self._scale(self._time_theta, row.feature_vector)
        memory_scale = self._scale(self._memory_theta, row.feature_vector)
        return row.prior_prediction.scaled(time_scale=time_scale, memory_scale=memory_scale)

    def meta_pretrain(
        self,
        episodes: Iterable[Iterable[E4GroupDataset]],
        *,
        inner_steps: int = 5,
        meta_step: float = 0.10,
    ) -> None:
        for episode in episodes:
            rows = list(episode)
            if not rows:
                continue
            self.meta_pretrain_records += len(rows)
            self._ensure_width(rows[0])
            time_start = list(self._time_theta or [])
            time_adapted = self._fit(rows, target="time", steps=inner_steps, init=time_start)
            self._time_theta = _interpolate(time_start, time_adapted, meta_step)
            memory_rows = [row for row in rows if row.observed_peak_memory_mb]
            if memory_rows:
                memory_start = list(self._memory_theta or [])
                memory_adapted = self._fit(memory_rows, target="memory", steps=inner_steps, init=memory_start)
                self._memory_theta = _interpolate(memory_start, memory_adapted, meta_step)

    def adapt(self, rows: Iterable[E4GroupDataset], *, steps: int = 100) -> None:
        records = list(rows)
        if not records:
            return
        self._ensure_width(records[0])
        self._time_theta = self._fit(records, target="time", steps=steps, init=self._time_theta)
        memory_rows = [row for row in records if row.observed_peak_memory_mb]
        if memory_rows:
            self._memory_theta = self._fit(memory_rows, target="memory", steps=steps, init=self._memory_theta)

    def _ensure_width(self, row: E4GroupDataset) -> None:
        width = len(row.feature_vector)
        if self._time_theta is None:
            self._time_theta = [0.0 for _ in range(width)]
        if self._memory_theta is None:
            self._memory_theta = [0.0 for _ in range(width)]

    def _fit(
        self,
        rows: list[E4GroupDataset],
        *,
        target: str,
        steps: int,
        init: list[float] | None,
    ) -> list[float]:
        theta = list(init or [0.0 for _ in rows[0].feature_vector])
        for _ in range(max(1, steps)):
            for row in rows:
                if target == "memory":
                    observed = float(row.observed_peak_memory_mb or 0.0)
                    base_value = row.prior_prediction.peak_memory_mb
                else:
                    observed = row.observed_step_time_ms
                    base_value = row.prior_prediction.step_time_ms
                desired = math.log(observed / base_value)
                error = sum(weight * value for weight, value in zip(theta, row.feature_vector)) - desired
                normalizer = max(1.0, sum(value * value for value in row.feature_vector))
                for index, value in enumerate(row.feature_vector):
                    gradient = error * value / normalizer + self.weight_decay * theta[index]
                    theta[index] -= self.learning_rate * gradient
        return theta

    def _scale(self, theta: list[float] | None, vector: tuple[float, ...]) -> float:
        if not theta:
            return 1.0
        value = math.exp(max(-20.0, min(20.0, sum(weight * item for weight, item in zip(theta, vector)))))
        return min(self.max_scale, max(self.min_scale, value))


def load_profile_jsonl(
    path: Path,
    *,
    hardware: str,
    domain: str,
    workload: str,
    limit: int | None = None,
    skip_contaminated: bool = True,
) -> list[E4Dataset]:
    rows: list[E4Dataset] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if skip_contaminated and bool((row.get("metadata") or {}).get("ddp_wait_contaminated")):
                continue
            item = E4Dataset.from_json_row(row, hardware=hardware, domain=domain, workload=workload, source_path=path)
            if item.record.observed_step_time_ms > 0:
                rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def evaluate_variants(
    rows: list[E4Dataset],
    *,
    target_hardware: str = "910b",
    few_shot: int = 100,
    seed: int = 2026,
    aggregate_steps: bool = False,
    c6_adaptation: str = "sgd",
    c6_alpha: float = 1.0,
    split_mode: str = "few_shot",
    adapt_fraction: float = 0.20,
) -> dict:
    if not rows:
        raise ValueError("no E4 profile records loaded")

    target_hardware = target_hardware.lower()
    if split_mode == "few_shot":
        row_train, row_adapt, row_test = _split_rows(
            rows,
            target_hardware=target_hardware,
            few_shot=few_shot,
            seed=seed,
        )
    elif split_mode == "video_stratified":
        row_train, row_adapt, row_test = _split_rows_video_stratified(
            rows,
            target_hardware=target_hardware,
            adapt_fraction=adapt_fraction,
            seed=seed,
        )
    else:
        raise ValueError(f"unknown split_mode {split_mode!r}")
    if aggregate_steps:
        train = _aggregate_global_steps(row_train)
        adapt = _aggregate_global_steps(row_adapt)
        test = _aggregate_global_steps(row_test)
    else:
        train, adapt, test = row_train, row_adapt, row_test
    if not test:
        raise ValueError(f"no test records for target hardware {target_hardware!r}")

    source_episodes = _group_source_episodes(train) if aggregate_steps else _source_episodes(train)
    target_descriptor = HardwareDescriptor.for_name(target_hardware)
    systems = []

    prior = AnalyticalPrior()
    prior_predict = (lambda row: row.prior_prediction) if aggregate_steps else (lambda row: prior.predict(row.record.features))
    systems.append(_evaluate_system("C1", "AnalyticalPrior only", test, prior_predict))

    if aggregate_steps:
        c2 = E4MetaRidgeCostModel(alpha=1.0)
        c2.adapt(adapt)
        systems.append(_evaluate_system("C2", "Ridge from-scratch few-shot", test, c2.predict))
    else:
        c2 = OnlineCalibratedCostModel(min_records=1, refit_interval=max(1, len(adapt)))
        for row in adapt:
            c2.observe(row.record)
        c2.fit()
        systems.append(_evaluate_system("C2", "Ridge from-scratch few-shot", test, lambda row: c2.predict(row.record.features)))

    model_class = E4GroupSklearnCostModel if aggregate_steps else SklearnCostModel
    c3 = model_class(lambda: GradientBoostingRegressor(random_state=seed, n_estimators=80, max_depth=3), target_descriptor)
    c3.fit(train + adapt)
    systems.append(_evaluate_system("C3", "GBDT sklearn offline", test, c3.predict))

    c4 = model_class(lambda: MLPRegressor(hidden_layer_sizes=(32, 16), random_state=seed, max_iter=700, learning_rate_init=0.01), target_descriptor)
    c4.fit(train + adapt)
    systems.append(_evaluate_system("C4", "MLP 2-layer offline", test, c4.predict))

    if aggregate_steps:
        c5 = E4GroupMetaCostModel(learning_rate=0.16)
        c5.adapt(adapt, steps=100)
    else:
        c5 = E4MetaCostModel(learning_rate=0.16)
        c5.adapt(adapt, steps=100)
    systems.append(_evaluate_system("C5", "HW-conditioned ridge without meta-pretrain", test, c5.predict))

    if c6_adaptation not in {"sgd", "meta_ridge"}:
        raise ValueError(f"unknown c6_adaptation {c6_adaptation!r}")
    if c6_adaptation == "meta_ridge":
        c6 = E4MetaRidgeCostModel(alpha=c6_alpha) if aggregate_steps else E4RowMetaRidgeCostModel(alpha=c6_alpha)
    else:
        c6 = E4GroupMetaCostModel(learning_rate=0.16) if aggregate_steps else E4MetaCostModel(learning_rate=0.16)
    meta_start = time.perf_counter()
    if c6_adaptation == "meta_ridge":
        c6.meta_pretrain(source_episodes)
    else:
        c6.meta_pretrain(source_episodes, inner_steps=8, meta_step=0.18)
    meta_wall_ms = (time.perf_counter() - meta_start) * 1000.0
    if c6_adaptation == "meta_ridge":
        c6.adapt(adapt)
    else:
        c6.adapt(adapt, steps=100)
    c6_label = "Meta-initialized ridge few-shot" if c6_adaptation == "meta_ridge" else "Meta-learned Reptile few-shot"
    c6_row = _evaluate_system("C6", c6_label, test, c6.predict)
    c6_row["meta_pretrain_wall_ms"] = round(meta_wall_ms, 4)
    c6_row["meta_pretrain_records"] = c6.meta_pretrain_records
    systems.append(c6_row)

    adapt_steps = {_sample_group_key(row) for row in adapt}
    test_steps = {_sample_group_key(row) for row in test}

    return {
        "experiment": "E4 cost model precision and overhead",
        "target_hardware": target_hardware,
        "few_shot_records": len(adapt),
        "train_records": len(train),
        "test_records": len(test),
        "split_unit": "domain_workload_global_step",
        "adapt_global_steps": len(adapt_steps),
        "test_global_steps": len(test_steps),
        "split_leakage_groups": len(adapt_steps & test_steps),
        "source_episode_records": sum(len(episode) for episode in source_episodes),
        "sample_unit": "global_step" if aggregate_steps else "rank_record",
        "c6_adaptation": c6_adaptation,
        "c6_alpha": c6_alpha if c6_adaptation == "meta_ridge" else None,
        "split_mode": split_mode,
        "adapt_fraction": adapt_fraction if split_mode == "video_stratified" else None,
        "source_files": sorted({str(row.source_path) for row in rows}),
        "systems": systems,
    }


def write_report(results: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "E4_COST_MODEL_RESULTS.json"
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    report_path = output_dir / "E4_COST_MODEL_REPORT.md"
    lines = [
        "# E4 Cost Model Results",
        "",
        f"Target hardware: `{results['target_hardware']}`",
        f"Train records: {results['train_records']}",
        f"Few-shot records: {results['few_shot_records']}",
        f"Test records: {results['test_records']}",
        "",
        "| Variant | Name | Step MAPE % | Peak Mem MAPE % | Predict latency us | Test records |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in results["systems"]:
        lines.append(
            f"| {row['variant']} | {row['name']} | {row['step_time_mape_pct']:.4f} | "
            f"{row['peak_mem_mape_pct']:.4f} | {row['predict_latency_us']:.4f} | {row['test_records']} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def print_table(results: dict) -> None:
    print("E4 Cost Model Results")
    print(f"target={results['target_hardware']} train={results['train_records']} few_shot={results['few_shot_records']} test={results['test_records']}")
    print(f"{'Variant':<7} {'Step MAPE %':>13} {'Mem MAPE %':>12} {'Latency us':>12}  Name")
    for row in results["systems"]:
        print(
            f"{row['variant']:<7} {row['step_time_mape_pct']:>13.4f} "
            f"{row['peak_mem_mape_pct']:>12.4f} {row['predict_latency_us']:>12.4f}  {row['name']}"
        )


def discover_default_profiles(root: Path, per_file_limit: int | None) -> list[E4Dataset]:
    specs = [
        ("artifacts/profiles/4090/image_balanced/profile.rank0.jsonl", "4090", "image", "balanced"),
        ("artifacts/profiles/4090/image_long_tail/profile.rank0.jsonl", "4090", "image", "long_tail"),
        ("artifacts/profiles/4090/image_real_amplified/profile.rank0.jsonl", "4090", "image", "real_amplified"),
        ("artifacts/profiles/910b/video_balanced/profile.rank0.jsonl", "910b", "video", "balanced"),
        ("artifacts/profiles/910b/video_long_tail/profile.rank0.jsonl", "910b", "video", "long_tail"),
        ("artifacts/profiles/910b/video_real_amplified/profile.rank0.jsonl", "910b", "video", "real_amplified"),
        ("artifacts/profiles/910b/image_balanced/profile.rank0.jsonl", "910b", "image", "balanced"),
        ("artifacts/profiles/910b/image_long_tail/profile.rank0.jsonl", "910b", "image", "long_tail"),
        ("artifacts/profiles/910b/image_real_amplified/profile.rank0.jsonl", "910b", "image", "real_amplified"),
        ("artifacts/profiles/4090/video_balanced/profile.rank0.jsonl", "4090", "video", "balanced"),
        ("artifacts/profiles/4090/video_long_tail/profile.rank0.jsonl", "4090", "video", "long_tail"),
        ("artifacts/profiles/4090/video_real_amplified/profile.rank0.jsonl", "4090", "video", "real_amplified"),
    ]
    rows: list[E4Dataset] = []
    for relpath, hardware, domain, workload in specs:
        path = root / relpath
        if path.exists():
            rows.extend(load_profile_jsonl(path, hardware=hardware, domain=domain, workload=workload, limit=per_file_limit))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-hardware", default="910b")
    parser.add_argument("--few-shot", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-file-limit", type=int, default=800)
    parser.add_argument("--aggregate-steps", action="store_true")
    parser.add_argument("--c6-adaptation", choices=["sgd", "meta_ridge"], default="sgd")
    parser.add_argument("--c6-alpha", type=float, default=1.0)
    parser.add_argument("--split-mode", choices=["few_shot", "video_stratified"], default="few_shot")
    parser.add_argument("--adapt-fraction", type=float, default=0.20)
    parser.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Custom profile spec hardware:domain:workload:path (can be passed multiple times).",
    )
    args = parser.parse_args(argv)

    root = Path.cwd()
    if args.profile:
        rows = []
        for spec in args.profile:
            parts = spec.split(":", 3)
            if len(parts) != 4:
                raise SystemExit(f"Invalid --profile {spec!r}; expected hardware:domain:workload:path")
            hw, dom, wl, p_str = parts
            rows.extend(
                load_profile_jsonl(
                    Path(p_str),
                    hardware=hw,
                    domain=dom,
                    workload=wl,
                    limit=args.per_file_limit,
                    skip_contaminated=True,
                )
            )
    else:
        rows = discover_default_profiles(root, args.per_file_limit)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or root / "artifacts" / f"e4_cost_model_rerun_{stamp}"
    results = evaluate_variants(
        rows,
        target_hardware=args.target_hardware,
        few_shot=args.few_shot,
        seed=args.seed,
        aggregate_steps=args.aggregate_steps,
        c6_adaptation=args.c6_adaptation,
        c6_alpha=args.c6_alpha,
        split_mode=args.split_mode,
        adapt_fraction=args.adapt_fraction,
    )
    report = write_report(results, output_dir)
    print_table(results)
    print(f"output_dir={output_dir}")
    print(f"report={report}")
    return 0


def _shape_from_row(row: dict) -> ShapeSpec:
    shape_type = str(row.get("type") or row.get("shape_type") or "image")
    return ShapeSpec(
        "video" if shape_type == "video" else "image",
        int(row.get("height") or 1),
        int(row.get("width") or 1),
        frames=int(row.get("frames") or 1),
        name=str(row.get("name") or ""),
        fps_bucket=row.get("fps_bucket"),
    )


def _model_type(row: dict) -> str:
    family = str(row.get("metadata", {}).get("model_family") or "").lower()
    if "open" in family or "video" in str(row.get("shape", {}).get("type") or ""):
        return "patch_attention"
    return "dit"


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _bounded_exp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, math.exp(max(-20.0, min(20.0, value)))))


def _feature_vector(row: E4Dataset) -> list[float]:
    hardware = HardwareDescriptor.for_name(row.hardware)
    base = row.record.features.calibration_vector(hardware)
    return base + [
        1.0 if row.domain == "video" else 0.0,
        1.0 if row.workload == "balanced" else 0.0,
        1.0 if row.workload == "long_tail" else 0.0,
        1.0 if row.workload == "real_amplified" else 0.0,
    ]


def _aggregate_global_steps(rows: list[E4Dataset]) -> list[E4GroupDataset]:
    prior = AnalyticalPrior()
    grouped: dict[tuple[str, str, str, int], list[E4Dataset]] = {}
    for row in rows:
        grouped.setdefault((row.hardware, row.domain, row.workload, row.record.step), []).append(row)
    output = []
    for (hardware, domain, workload, step), step_rows in sorted(grouped.items()):
        ordered = tuple(sorted(step_rows, key=lambda row: row.record.group_id))
        prior_predictions = [prior.predict(row.record.features) for row in ordered]
        representative = max(range(len(ordered)), key=lambda index: prior_predictions[index].step_time_ms)
        base = prior_predictions[representative]
        observed_times = [row.record.observed_step_time_ms for row in ordered]
        memory_values = [float(row.record.observed_peak_memory_mb) for row in ordered if row.record.observed_peak_memory_mb]
        output.append(
            E4GroupDataset(
                rows=ordered,
                hardware=hardware,
                domain=domain,
                workload=workload,
                step=step,
                world_size=len(ordered),
                feature_vector=_group_feature_vector(ordered),
                prior_prediction=base,
                observed_step_time_ms=max(observed_times),
                observed_peak_memory_mb=max(memory_values) if memory_values else None,
                source_paths=tuple(sorted({row.source_path for row in ordered}, key=str)),
            )
        )
    return output


def _group_feature_vector(rows: tuple[E4Dataset, ...]) -> tuple[float, ...]:
    hardware = HardwareDescriptor.for_name(rows[0].hardware)
    tokens = sorted(float(row.record.features.shape.latent_tokens) for row in rows)
    spatial = [float(row.record.features.shape.spatial_tokens) for row in rows]
    frames = [float(row.record.features.shape.frames) for row in rows]
    max_tokens = max(tokens)
    mean_tokens = sum(tokens) / len(tokens)
    padded_tokens = tokens + [0.0 for _ in range(max(0, 8 - len(tokens)))]
    return tuple(
        [
            1.0,
            math.log1p(len(rows)),
            math.log1p(max_tokens),
            math.log1p(mean_tokens),
            math.log1p(sum(tokens)),
            math.log1p(max(spatial)),
            math.log1p(sum(spatial) / len(spatial)),
            math.log1p(max(frames)),
            max_tokens / max(1.0, mean_tokens),
            float(len({row.record.bucket_id for row in rows})),
            1.0 if rows[0].domain == "video" else 0.0,
            1.0 if rows[0].workload == "balanced" else 0.0,
            1.0 if rows[0].workload == "long_tail" else 0.0,
            1.0 if rows[0].workload == "real_amplified" else 0.0,
        ]
        + hardware.vector()
        + [math.log1p(value) for value in padded_tokens[:8]]
    )


def _split_rows(
    rows: list[E4Dataset],
    *,
    target_hardware: str,
    few_shot: int,
    seed: int,
) -> tuple[list[E4Dataset], list[E4Dataset], list[E4Dataset]]:
    rng = random.Random(seed)
    source = [row for row in rows if row.hardware != target_hardware]
    target = [row for row in rows if row.hardware == target_hardware]
    grouped: dict[tuple[str, str, int], list[E4Dataset]] = {}
    for row in target:
        grouped.setdefault(_split_group_key(row), []).append(row)
    adapt: list[E4Dataset] = []
    test: list[E4Dataset] = []
    by_stratum: dict[tuple[str, str], list[list[E4Dataset]]] = {}
    for (domain, workload, _), step_rows in grouped.items():
        by_stratum.setdefault((domain, workload), []).append(step_rows)
    target_total = max(1, len(target))
    for stratum, step_groups in sorted(by_stratum.items()):
        rng.shuffle(step_groups)
        stratum_records = sum(len(group) for group in step_groups)
        quota = max(1, round(few_shot * stratum_records / target_total))
        selected: set[int] = set()
        used = 0
        for index, group in enumerate(step_groups):
            if used + len(group) <= quota or not selected:
                selected.add(index)
                used += len(group)
        for index, group in enumerate(step_groups):
            (adapt if index in selected else test).extend(group)
    return source, adapt, test


def _split_rows_video_stratified(
    rows: list[E4Dataset],
    *,
    target_hardware: str,
    adapt_fraction: float,
    seed: int,
) -> tuple[list[E4Dataset], list[E4Dataset], list[E4Dataset]]:
    if not 0.0 < adapt_fraction < 1.0:
        raise ValueError("adapt_fraction must be between 0 and 1")
    source = [row for row in rows if row.hardware != target_hardware]
    target = [row for row in rows if row.hardware == target_hardware]
    if any(row.domain != "video" for row in target):
        raise ValueError("video_stratified split only accepts target video rows")

    step_groups: dict[tuple[str, str, int], list[E4Dataset]] = {}
    for row in target:
        step_groups.setdefault(_split_group_key(row), []).append(row)

    strata: dict[tuple[str, str, tuple[str, ...]], list[list[E4Dataset]]] = {}
    for (domain, workload, _), step_rows in step_groups.items():
        composition = tuple(sorted(row.record.bucket_id for row in step_rows))
        strata.setdefault((domain, workload, composition), []).append(step_rows)

    rng = random.Random(seed)
    adapt: list[E4Dataset] = []
    test: list[E4Dataset] = []
    for stratum, groups in sorted(strata.items()):
        shuffled = list(groups)
        rng.shuffle(shuffled)
        if len(shuffled) < 2:
            raise ValueError(f"video split stratum has fewer than two global steps: {stratum!r}")
        take = min(len(shuffled) - 1, max(1, round(len(shuffled) * adapt_fraction)))
        for index, group in enumerate(shuffled):
            (adapt if index < take else test).extend(group)
    return source, adapt, test


def _source_episodes(rows: list[E4Dataset]) -> list[list[E4Dataset]]:
    episodes: dict[tuple[str, str, str], list[E4Dataset]] = {}
    for row in rows:
        episodes.setdefault((row.hardware, row.domain, row.workload), []).append(row)
    return [episode for episode in episodes.values() if episode]


def _group_source_episodes(rows: list[E4GroupDataset]) -> list[list[E4GroupDataset]]:
    episodes: dict[tuple[str, str, str], list[E4GroupDataset]] = {}
    for row in rows:
        episodes.setdefault((row.hardware, row.domain, row.workload), []).append(row)
    return [episode for episode in episodes.values() if episode]


def _split_group_key(row: E4Dataset) -> tuple[str, str, int]:
    return row.domain, row.workload, row.record.step


def _sample_group_key(row: E4Dataset | E4GroupDataset) -> tuple[str, str, int]:
    if isinstance(row, E4GroupDataset):
        return row.domain, row.workload, row.step
    return _split_group_key(row)


def _interpolate(start: list[float], end: list[float], amount: float) -> list[float]:
    if not start:
        start = [0.0 for _ in end]
    return [old + amount * (new - old) for old, new in zip(start, end)]


def _evaluate_system(name: str, label: str, rows: list[E4Dataset] | list[E4GroupDataset], predict) -> dict:
    time_errors = []
    mem_errors = []
    start = time.perf_counter()
    for row in rows:
        prediction = predict(row)
        observed_time = row.observed_step_time_ms if isinstance(row, E4GroupDataset) else row.record.observed_step_time_ms
        if observed_time > 0:
            time_errors.append(abs(prediction.step_time_ms - observed_time) / observed_time)
        observed_mem = row.observed_peak_memory_mb if isinstance(row, E4GroupDataset) else row.record.observed_peak_memory_mb
        if observed_mem and observed_mem > 0:
            mem_errors.append(abs(prediction.peak_memory_mb - observed_mem) / observed_mem)
    latency_us = (time.perf_counter() - start) * 1_000_000.0 / max(1, len(rows))
    return {
        "variant": name,
        "name": label,
        "step_time_mape_pct": round(mean(time_errors) * 100.0 if time_errors else 0.0, 4),
        "peak_mem_mape_pct": round(mean(mem_errors) * 100.0 if mem_errors else 0.0, 4),
        "predict_latency_us": round(latency_us, 4),
        "test_records": len(rows),
    }


if __name__ == "__main__":
    raise SystemExit(main())
