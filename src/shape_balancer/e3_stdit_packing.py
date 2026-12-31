"""Packed token layouts for mixed-frame STDiT execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class PackedLayout:
    grids: tuple[tuple[int, int, int], ...]
    sample_token_counts: tuple[int, ...]
    sample_offsets: tuple[int, ...]
    token_to_sample: tuple[int, ...]
    spatial_seqlens: tuple[int, ...]
    temporal_seqlens: tuple[int, ...]
    total_tokens: int

    @classmethod
    def from_grids(cls, grids: Sequence[tuple[int, int, int]]) -> "PackedLayout":
        if not grids:
            raise ValueError("grids must not be empty")
        normalized = tuple(_validate_grid(grid) for grid in grids)
        counts = tuple(frames * height * width for frames, height, width in normalized)
        offsets = []
        cursor = 0
        token_to_sample = []
        spatial = []
        temporal = []
        for sample_index, ((frames, height, width), count) in enumerate(zip(normalized, counts)):
            offsets.append(cursor)
            cursor += count
            token_to_sample.extend([sample_index] * count)
            spatial.extend([height * width] * frames)
            temporal.extend([frames] * (height * width))
        return cls(
            grids=normalized,
            sample_token_counts=counts,
            sample_offsets=tuple(offsets),
            token_to_sample=tuple(token_to_sample),
            spatial_seqlens=tuple(spatial),
            temporal_seqlens=tuple(temporal),
            total_tokens=cursor,
        )

    def split_samples(self, values: Sequence[T]) -> list[Sequence[T]]:
        if len(values) != self.total_tokens:
            raise ValueError("values length must equal total_tokens")
        return [
            values[offset : offset + count]
            for offset, count in zip(self.sample_offsets, self.sample_token_counts)
        ]

    def concat_samples(self, chunks: Sequence[Sequence[T]]) -> list[T]:
        if len(chunks) != len(self.grids):
            raise ValueError("chunks must match the number of samples")
        result = []
        for chunk, count in zip(chunks, self.sample_token_counts):
            if len(chunk) != count:
                raise ValueError("chunk length does not match sample token count")
            result.extend(chunk)
        return result


def _validate_grid(grid: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(grid) != 3 or any(int(value) <= 0 for value in grid):
        raise ValueError("each grid must contain positive (T, H, W) values")
    return tuple(int(value) for value in grid)
