"""Profile record serialization helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from shape_balancer.cost_model import ProfileRecord


def record_to_dict(record: ProfileRecord) -> dict[str, object]:
    prediction_shape = record.features.shape.compact_dict()
    return {
        "step": record.step,
        "bucket_id": record.bucket_id,
        "group_id": record.group_id,
        "shape": prediction_shape,
        "batch_size": record.features.batch_size,
        "micro_batch_size": record.features.micro_batch_size,
        "gradient_accumulation": record.features.gradient_accumulation,
        "parallel_mode": record.features.parallel_mode,
        "sp_shards": record.features.sp_shards,
        "dsp_enabled": record.features.dsp_enabled,
        "observed_step_time_ms": record.observed_step_time_ms,
        "observed_peak_memory_mb": record.observed_peak_memory_mb,
        "observed_compute_time_ms": record.observed_compute_time_ms,
        "observed_communication_time_ms": record.observed_communication_time_ms,
        "rank_idle_time_ms": record.rank_idle_time_ms,
        "all_reduce_wait_ms": record.all_reduce_wait_ms,
        "metadata": record.metadata,
    }


class JSONLProfileWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")

    def write(self, record: ProfileRecord) -> None:
        self._handle.write(json.dumps(record_to_dict(record), sort_keys=True) + "\n")

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JSONLProfileWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def write_csv(records: Iterable[ProfileRecord], path: str | Path) -> None:
    rows = [record_to_dict(record) for record in records]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "bucket_id",
        "group_id",
        "shape",
        "batch_size",
        "micro_batch_size",
        "gradient_accumulation",
        "parallel_mode",
        "sp_shards",
        "dsp_enabled",
        "observed_step_time_ms",
        "observed_peak_memory_mb",
        "observed_compute_time_ms",
        "observed_communication_time_ms",
        "rank_idle_time_ms",
        "all_reduce_wait_ms",
        "metadata",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["shape"] = json.dumps(row["shape"], sort_keys=True)
            row["metadata"] = json.dumps(row["metadata"], sort_keys=True)
            writer.writerow(row)


def dataclass_dict(obj: object) -> dict[str, object]:
    return asdict(obj)
