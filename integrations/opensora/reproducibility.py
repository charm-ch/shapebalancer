"""Deterministic per-sample randomness for paired packing experiments."""

from __future__ import annotations

import hashlib
import random
from contextlib import contextmanager
from typing import Iterator


def sample_seed(seed: int, step: int, sample_id: str) -> int:
    payload = f"{int(seed)}:{int(step)}:{sample_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & 0xFFFFFFFF


@contextmanager
def deterministic_python_rng(seed: int) -> Iterator[None]:
    state = random.getstate()
    random.seed(int(seed))
    try:
        yield
    finally:
        random.setstate(state)
