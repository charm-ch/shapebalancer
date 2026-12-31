"""Synthetic dynamic-shape workloads used by the artifact benchmark."""

from __future__ import annotations

from collections.abc import Callable

from shape_balancer.scheduler import BucketSpec
from shape_balancer.shapes import ShapeSpec


def balanced_workload() -> list[BucketSpec]:
    return [
        BucketSpec(
            "img_512_square",
            ShapeSpec("image", 512, 512, name="512_square"),
            target_probability=0.25,
            batch_size=8,
            max_batch_size=12,
        ),
        BucketSpec(
            "img_768_square",
            ShapeSpec("image", 768, 768, name="768_square"),
            target_probability=0.25,
            batch_size=4,
            max_batch_size=8,
        ),
        BucketSpec(
            "vid_8_384_square",
            ShapeSpec("video", 384, 384, frames=8, name="8f_384_square"),
            target_probability=0.25,
            batch_size=4,
            max_batch_size=6,
            parallel_mode="sp",
            sp_shards=2,
        ),
        BucketSpec(
            "vid_16_384_wide",
            ShapeSpec("video", 384, 640, frames=16, name="16f_384x640"),
            target_probability=0.25,
            batch_size=2,
            max_batch_size=4,
            parallel_mode="sp",
            sp_shards=2,
        ),
    ]


def long_tail_workload() -> list[BucketSpec]:
    return [
        BucketSpec(
            "img_512_square",
            ShapeSpec("image", 512, 512, name="512_square"),
            target_probability=0.55,
            batch_size=8,
            max_batch_size=12,
        ),
        BucketSpec(
            "img_768_portrait",
            ShapeSpec("image", 896, 640, name="896x640"),
            target_probability=0.20,
            batch_size=4,
            max_batch_size=8,
        ),
        BucketSpec(
            "img_1024_square",
            ShapeSpec("image", 1024, 1024, name="1024_square"),
            target_probability=0.13,
            batch_size=2,
            max_batch_size=4,
        ),
        BucketSpec(
            "vid_16_512_square",
            ShapeSpec("video", 512, 512, frames=16, name="16f_512_square"),
            target_probability=0.09,
            batch_size=2,
            max_batch_size=3,
            parallel_mode="sp",
            sp_shards=2,
        ),
        BucketSpec(
            "vid_32_512_wide",
            ShapeSpec("video", 512, 768, frames=32, name="32f_512x768"),
            target_probability=0.03,
            batch_size=1,
            max_batch_size=2,
            gradient_accumulation=2,
            parallel_mode="dsp",
            sp_shards=4,
            dsp_enabled=True,
        ),
    ]


def realish_workload() -> list[BucketSpec]:
    """A mixed image/video metadata distribution with aspect-ratio skew."""

    return [
        BucketSpec(
            "img_512_square",
            ShapeSpec("image", 512, 512, name="512_square"),
            target_probability=0.30,
            batch_size=8,
            max_batch_size=12,
        ),
        BucketSpec(
            "img_704_portrait",
            ShapeSpec("image", 896, 704, name="896x704"),
            target_probability=0.18,
            batch_size=5,
            max_batch_size=8,
        ),
        BucketSpec(
            "img_704_landscape",
            ShapeSpec("image", 704, 896, name="704x896"),
            target_probability=0.17,
            batch_size=5,
            max_batch_size=8,
        ),
        BucketSpec(
            "img_1024_square",
            ShapeSpec("image", 1024, 1024, name="1024_square"),
            target_probability=0.09,
            batch_size=2,
            max_batch_size=4,
        ),
        BucketSpec(
            "vid_8_384_wide",
            ShapeSpec("video", 384, 640, frames=8, name="8f_384x640"),
            target_probability=0.12,
            batch_size=4,
            max_batch_size=6,
            parallel_mode="sp",
            sp_shards=2,
        ),
        BucketSpec(
            "vid_16_512_square",
            ShapeSpec("video", 512, 512, frames=16, name="16f_512_square"),
            target_probability=0.10,
            batch_size=2,
            max_batch_size=4,
            parallel_mode="sp",
            sp_shards=2,
        ),
        BucketSpec(
            "vid_32_512_wide",
            ShapeSpec("video", 512, 768, frames=32, name="32f_512x768"),
            target_probability=0.04,
            batch_size=1,
            max_batch_size=2,
            gradient_accumulation=2,
            parallel_mode="dsp",
            sp_shards=4,
            dsp_enabled=True,
        ),
    ]


WORKLOADS: dict[str, Callable[[], list[BucketSpec]]] = {
    "balanced": balanced_workload,
    "long-tail": long_tail_workload,
    "realistic": realish_workload,
    "realish": realish_workload,
}


def load_workload(name: str) -> list[BucketSpec]:
    try:
        return WORKLOADS[name]()
    except KeyError as exc:
        choices = ", ".join(sorted(WORKLOADS))
        raise ValueError(f"unknown workload {name!r}; choose from {choices}") from exc

