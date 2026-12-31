"""Complete, deterministic work planning for full-data E3 runs."""

from __future__ import annotations

import json
import os
import random
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from shape_balancer.e3_pack_plan import PackPlan, PackSample, plan_pack


FRAME_BUCKETS = (51, 16, 1)


@dataclass(frozen=True)
class FullWorkItem:
    work_id: str
    dataset_index: int
    source_frames: int
    frames: int
    height: int
    width: int
    token_count: int

    def to_pack_sample(self) -> PackSample:
        return PackSample(
            sample_id=f"{self.work_id}:{self.frames}",
            token_count=self.token_count,
            frames=self.frames,
            height=self.height,
            width=self.width,
            predicted_cost=float(self.token_count),
        )


def build_work_items(
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int,
    latent_size: Callable[[int, int, int], Sequence[int]],
) -> list[FullWorkItem]:
    items = []
    seen = set()
    for index, row in enumerate(rows):
        work_id = str(row.get("source_id", index))
        if work_id in seen:
            raise ValueError(f"duplicate work ID: {work_id}")
        seen.add(work_id)
        source_frames = int(row["num_frames"])
        height = int(row["height"])
        width = int(row["width"])
        if min(source_frames, height, width) <= 0:
            raise ValueError(f"invalid geometry for work ID {work_id}")
        frames = next((value for value in FRAME_BUCKETS if value <= source_frames), None)
        if frames is None:
            raise ValueError(f"no supported frame bucket for work ID {work_id}")
        latent = tuple(int(value) for value in latent_size(frames, height, width))
        if len(latent) != 3 or min(latent) <= 0:
            raise ValueError(f"invalid latent size for work ID {work_id}: {latent}")
        items.append(
            FullWorkItem(
                work_id=work_id,
                dataset_index=index,
                source_frames=source_frames,
                frames=frames,
                height=height,
                width=width,
                token_count=latent[0] * latent[1] * latent[2],
            )
        )
    random.Random(seed).shuffle(items)
    return items


def plan_complete_work(
    items: Iterable[FullWorkItem],
    *,
    mode: str,
    token_budget: int,
    window: int,
    world_size: int,
) -> list[list[PackPlan]]:
    items = list(items)
    if not items:
        raise ValueError("full work items must not be empty")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    ids = [item.work_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("full work items contain duplicate work IDs")

    if mode == "native":
        plans = [_make_plan((item.to_pack_sample(),), token_budget, "native") for item in items]
    else:
        if mode not in {"naive", "cost_aware"}:
            raise ValueError(f"unsupported full-work planner mode: {mode}")
        queue = [item.to_pack_sample() for item in items]
        plans = []
        while queue:
            plan = plan_pack(queue, token_budget=token_budget, window=window, mode=mode)
            selected = {sample.sample_id for sample in plan.samples}
            queue[:] = [sample for sample in queue if sample.sample_id not in selected]
            plans.append(plan)

    while len(plans) % world_size:
        split_index = next((index for index in range(len(plans) - 1, -1, -1) if len(plans[index].samples) > 1), None)
        if split_index is None:
            raise ValueError("cannot split plans into complete rank waves without padding")
        plan = plans[split_index]
        plans[split_index : split_index + 1] = [
            _make_plan(plan.samples[:-1], plan.token_budget, plan.mode),
            _make_plan(plan.samples[-1:], plan.token_budget, plan.mode),
        ]

    waves = [plans[index : index + world_size] for index in range(0, len(plans), world_size)]
    actual = flatten_work_ids(waves)
    if sorted(actual) != sorted(ids) or len(actual) != len(set(actual)):
        raise AssertionError("complete planner changed full-work membership")
    return waves


def logical_batch_waves(
    items: Iterable[FullWorkItem],
    *,
    world_size: int,
    logical_batch_size: int = 16,
    token_budget: int = 30240,
) -> list[list[list[PackSample]]]:
    """Build one fixed 16-sample schedule shared by every variant."""
    items = list(items)
    if world_size <= 0 or logical_batch_size <= 0:
        raise ValueError("world_size and logical_batch_size must be positive")
    if logical_batch_size % world_size != 0:
        raise ValueError("logical_batch_size must divide evenly across ranks")
    if len(items) % logical_batch_size:
        raise ValueError("dataset size must be divisible by logical_batch_size")
    local_batch = logical_batch_size // world_size
    # Keep the seeded membership deterministic while interleaving H/W groups
    # so each 16-sample batch can be represented by at most eight rank packs.
    groups: OrderedDict[tuple[int, int], list[FullWorkItem]] = OrderedDict()
    for item in items:
        groups.setdefault((item.height, item.width), []).append(item)
    ordered_items: list[FullWorkItem] = []
    queues = list(groups.values())
    while any(queues):
        batch_items: list[FullWorkItem] = []
        for queue in sorted(queues, key=len, reverse=True):
            if not queue:
                continue
            take = min(len(queue), logical_batch_size - len(batch_items))
            batch_items.extend(queue[:take])
            del queue[:take]
            if len(batch_items) == logical_batch_size:
                break
        if batch_items:
            ordered_items.extend(batch_items)
    waves: list[list[PackSample]] = []
    for offset in range(0, len(ordered_items), logical_batch_size):
        batch = [item.to_pack_sample() for item in ordered_items[offset : offset + logical_batch_size]]
        if len({(sample.height, sample.width) for sample in batch}) > world_size:
            raise ValueError("logical batch has more H/W groups than ranks")
        for rank in range(world_size):
            samples = batch[rank * local_batch : (rank + 1) * local_batch]
        waves.append(batch)
    return waves


def save_logical_batch_schedule(path: Path, waves: Iterable[Sequence[Sequence[PackSample]]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        for step, wave in enumerate(waves):
            samples = [asdict(sample) for sample in wave]
            handle.write(json.dumps({"step": step, "samples": samples}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def load_logical_batch_schedule(path: Path) -> list[list[PackSample]]:
    result = []
    with Path(path).open(encoding="utf-8") as handle:
        for expected_step, line in enumerate(handle):
            row = json.loads(line)
            if int(row.get("step", -1)) != expected_step:
                raise ValueError("logical schedule steps are not contiguous")
            samples = [PackSample(**sample) for sample in row.get("samples", ())]
            if len(samples) != 16:
                raise ValueError("each logical schedule step must contain 16 samples")
            result.append(samples)
    if not result:
        raise ValueError("logical schedule must not be empty")
    return result


def partition_logical_batch(
    samples: Sequence[PackSample],
    *,
    world_size: int,
    token_budget: int,
    mode: str,
) -> list[list[PackSample]]:
    """Assign one fixed logical batch to ranks with dynamic pack sizes."""
    if len(samples) != 16:
        raise ValueError("logical batch must contain 16 samples")
    if world_size <= 0 or token_budget <= 0:
        raise ValueError("world_size and token_budget must be positive")
    if mode not in {"native", "naive", "cost_aware"}:
        raise ValueError(f"unsupported partition mode: {mode}")
    remaining = list(samples)
    ranks: list[list[PackSample]] = []
    if mode == "native":
        ranks = [[] for _ in range(world_size)]
        used = [0] * world_size
        for sample in sorted(remaining, key=lambda value: value.sample_id):
            feasible = [rank for rank in range(world_size) if used[rank] + sample.token_count <= token_budget]
            if not feasible:
                raise ValueError("logical batch cannot fit within per-rank token budgets")
            rank = min(feasible, key=lambda candidate: (used[candidate], len(ranks[candidate]), candidate))
            ranks[rank].append(sample)
            used[rank] += sample.token_count
    else:
        groups: OrderedDict[tuple[int, int], list[PackSample]] = OrderedDict()
        for sample in remaining:
            groups.setdefault((sample.height, sample.width), []).append(sample)
        for group in groups.values():
            while group:
                plan = plan_pack(group, token_budget=token_budget, window=len(group), mode=mode)
                ranks.append(list(plan.samples))
                selected = {sample.sample_id for sample in plan.samples}
                group = [sample for sample in group if sample.sample_id not in selected]
        if len(ranks) > world_size:
            # Merge singleton compatible packs only; otherwise this logical batch
            # cannot be represented by one packed forward per rank.
            changed = True
            while len(ranks) > world_size and changed:
                changed = False
                for left in range(len(ranks)):
                    for right in range(left + 1, len(ranks)):
                        combined = ranks[left] + ranks[right]
                        grids = {(sample.height, sample.width) for sample in combined}
                        if len(grids) == 1 and sum(sample.token_count for sample in combined) <= token_budget:
                            ranks[left] = combined
                            ranks.pop(right)
                            changed = True
                            break
                    if changed:
                        break
            if len(ranks) > world_size:
                raise ValueError("logical batch requires more H/W-compatible packs than available ranks")
        while len(ranks) < world_size:
            split_index = max(
                (index for index, rank in enumerate(ranks) if len(rank) > 1),
                key=lambda index: (len(ranks[index]), sum(sample.token_count for sample in ranks[index])),
            )
            rank = ranks.pop(split_index)
            ranks.extend((rank[:-1], rank[-1:]))
    if any(not rank_samples for rank_samples in ranks):
        raise ValueError("logical batch partition left an empty rank")
    return ranks


def partition_logical_batch_packs(
    samples: Sequence[PackSample],
    *,
    world_size: int,
    token_budget: int,
    mode: str,
) -> list[list[PackPlan]]:
    """Build all compatible packs, then balance one or more packs per rank."""
    if len(samples) != 16:
        raise ValueError("logical batch must contain 16 samples")
    if world_size <= 0 or token_budget <= 0:
        raise ValueError("world_size and token_budget must be positive")
    if mode not in {"native", "naive", "cost_aware"}:
        raise ValueError(f"unsupported partition mode: {mode}")

    plans: list[PackPlan] = []
    queue = list(samples)
    while queue:
        if mode == "native":
            selected = queue[:1]
            plan = _make_plan(selected, token_budget, mode)
        else:
            plan = plan_pack(queue, token_budget=token_budget, window=len(queue), mode=mode)
            selected = list(plan.samples)
        selected_ids = {sample.sample_id for sample in selected}
        queue = [sample for sample in queue if sample.sample_id not in selected_ids]
        plans.append(plan)

    # Every rank must participate in the same gradient collective.
    while len(plans) < world_size:
        split_index = max(
            (index for index, plan in enumerate(plans) if len(plan.samples) > 1),
            key=lambda index: (len(plans[index].samples), plans[index].total_tokens),
        )
        plan = plans.pop(split_index)
        plans.extend(
            (
                _make_plan(plan.samples[:-1], token_budget, mode),
                _make_plan(plan.samples[-1:], token_budget, mode),
            )
        )

    ranks: list[list[PackPlan]] = [[] for _ in range(world_size)]
    loads = [0.0] * world_size
    for plan in sorted(
        plans,
        key=lambda value: (sum(sample.predicted_cost for sample in value.samples), value.total_tokens),
        reverse=True,
    ):
        rank = min(range(world_size), key=lambda value: (loads[value], len(ranks[value]), value))
        ranks[rank].append(plan)
        loads[rank] += sum(sample.predicted_cost for sample in plan.samples)

    actual = [sample.sample_id for rank in ranks for plan in rank for sample in plan.samples]
    expected = [sample.sample_id for sample in samples]
    if sorted(actual) != sorted(expected) or len(actual) != len(set(actual)):
        raise AssertionError("logical batch packing changed work membership")
    return ranks


def save_work_manifest(path: Path, items: Iterable[FullWorkItem]) -> None:
    path = Path(path)
    items = list(items)
    _validate_unique_items(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def load_work_manifest(path: Path) -> list[FullWorkItem]:
    items = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                items.append(FullWorkItem(**json.loads(line)))
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"invalid full-work manifest row {line_number}") from exc
    if not items:
        raise ValueError("full-work manifest must not be empty")
    _validate_unique_items(items)
    return items


def rotate_waves(waves: Iterable[Sequence[PackPlan]]) -> list[list[PackPlan]]:
    result = []
    heavy_counts: list[int] | None = None
    token_counts: list[int] | None = None
    for step, wave in enumerate(waves):
        wave = list(wave)
        if not wave:
            raise ValueError("rank wave must not be empty")
        if heavy_counts is None:
            heavy_counts = [0] * len(wave)
            token_counts = [0] * len(wave)
        elif len(wave) != len(heavy_counts):
            raise ValueError("all rank waves must have the same width")

        assigned: list[PackPlan | None] = [None] * len(wave)
        available_ranks = set(range(len(wave)))
        ordered_plans = sorted(
            wave,
            key=lambda plan: (
                max(sample.frames for sample in plan.samples) == 51,
                plan.total_tokens,
            ),
            reverse=True,
        )
        for plan in ordered_plans:
            is_heavy = max(sample.frames for sample in plan.samples) == 51
            rank = min(
                available_ranks,
                key=lambda candidate: (
                    heavy_counts[candidate] if is_heavy else 0,
                    token_counts[candidate],
                    (candidate - step) % len(wave),
                ),
            )
            assigned[rank] = plan
            available_ranks.remove(rank)
            heavy_counts[rank] += int(is_heavy)
            token_counts[rank] += plan.total_tokens
        result.append([plan for plan in assigned if plan is not None])
    return result


def flatten_work_ids(waves: Iterable[Sequence[PackPlan]]) -> list[str]:
    return [
        sample.sample_id.rsplit(":", 1)[0]
        for wave in waves
        for plan in wave
        for sample in plan.samples
    ]


def _make_plan(samples: Sequence[PackSample], token_budget: int, mode: str) -> PackPlan:
    samples = tuple(samples)
    if not samples:
        raise ValueError("pack plan must contain at least one sample")
    return PackPlan(
        samples=samples,
        total_tokens=sum(sample.token_count for sample in samples),
        token_budget=token_budget,
        mode=mode,
    )


def _validate_unique_items(items: Sequence[FullWorkItem]) -> None:
    ids = [item.work_id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("full-work manifest contains duplicate work IDs")
