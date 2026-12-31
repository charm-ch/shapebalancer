"""Online fixed-work planning for repaired formal E3 V1/V6/V7 variants."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Callable, Sequence

from shape_balancer.e3_full_work import partition_logical_batch_packs
from shape_balancer.e3_pack_plan import PackPlan, PackSample


@dataclass(frozen=True)
class PlanningWeights:
    makespan: float = 1.0
    hccl_wait: float = 1.0
    mixed_hw: float = 0.15
    token_slack: float = 0.05
    strict_rank_balance: bool = True


@dataclass(frozen=True)
class PlannerObservation:
    step: int
    rank: int
    work_ids: tuple[str, ...]
    compute_time_ms: float
    hccl_time_ms: float
    step_time_ms: float
    peak_memory_mb: float | None = None


@dataclass(frozen=True)
class PlannerDecision:
    step: int
    system: str
    lookahead_horizon: int
    inspected_work_ids: tuple[tuple[str, ...], ...]
    work_ids: tuple[str, ...]
    rank_plans: tuple[tuple[PackPlan, ...], ...]
    predicted_rank_loads_ms: tuple[float, ...]
    weights: PlanningWeights
    decision_sha256: str


@dataclass(frozen=True)
class MPCAction:
    makespan: float
    hccl_wait: float
    mixed_hw: float
    token_slack: float
    strict_rank_balance: bool

    def as_dict(self) -> dict[str, float | bool]:
        return asdict(self)

    def weights(self) -> PlanningWeights:
        return PlanningWeights(**self.as_dict())


@dataclass(frozen=True)
class MPCDecision:
    step: int
    action: MPCAction
    changed: bool
    previous_score: float
    selected_score: float
    candidate_count: int


class OnlineE3Planner:
    """Plan one immutable 16-work logical step with K=4 lookahead."""

    def __init__(
        self,
        *,
        system: str,
        world_size: int,
        token_budget: int,
        lookahead_horizon: int,
        predict_cost: Callable[[PackSample], float] | None = None,
        weights: PlanningWeights | None = None,
        mpc_update_interval: int = 100,
    ) -> None:
        if system not in {"V1", "V6_PACK", "V7_PACK"}:
            raise ValueError("online E3 planner supports only V1, V6_PACK and V7_PACK")
        if world_size <= 0 or token_budget <= 0:
            raise ValueError("world_size and token_budget must be positive")
        if lookahead_horizon != 4:
            raise ValueError("formal repaired E3 requires lookahead_horizon=4")
        if mpc_update_interval <= 0:
            raise ValueError("mpc_update_interval must be positive")
        if system == "V7_PACK" and predict_cost is None:
            raise ValueError("V7_PACK requires a calibrated cost predictor")
        self.system = system
        self.world_size = world_size
        self.token_budget = token_budget
        self.lookahead_horizon = lookahead_horizon
        self.predict_cost = predict_cost
        self.weights = weights or PlanningWeights()
        self.mpc_update_interval = mpc_update_interval
        self.observations: list[PlannerObservation] = []
        self.heavy_rank_counts = [0] * world_size
        self.allocation_index = 0

    @property
    def meta_enabled(self) -> bool:
        return self.system == "V7_PACK"

    @property
    def mpc_enabled(self) -> bool:
        return self.system == "V7_PACK"

    def set_predictor(self, predict_cost: Callable[[PackSample], float]) -> None:
        if self.system != "V7_PACK":
            raise ValueError("V6_PACK cannot install a Meta predictor")
        self.predict_cost = predict_cost

    def base_order(
        self, schedule: Sequence[Sequence[PackSample]], step: int
    ) -> tuple[PackSample, ...]:
        batches = self._window(schedule, step)
        current = list(batches[0])
        future_batches = batches[1:]
        future_shape_counts: dict[tuple[int, int, int], int] = {}
        future_shape_costs: dict[tuple[int, int, int], float] = {}
        future_total_samples = 0
        for batch in future_batches:
            for sample in batch:
                key = (sample.frames, sample.height, sample.width)
                future_shape_counts[key] = future_shape_counts.get(key, 0) + 1
                future_shape_costs[key] = future_shape_costs.get(key, 0.0) + self._ordering_cost(sample)
                future_total_samples += 1

        def score(sample: PackSample) -> tuple[float, float, float, str]:
            cost = self._ordering_cost(sample)
            key = (sample.frames, sample.height, sample.width)
            if future_total_samples > 0 and key in future_shape_counts:
                density = future_shape_counts[key] / future_total_samples
                mean_future_cost = future_shape_costs[key] / future_shape_counts[key]
                lookahead_bonus = 0.05 * density * mean_future_cost
            else:
                lookahead_bonus = 0.0
            # Prioritize high calibrated cost first; future K-1 shape pressure resolves
            # close-cost ties without moving work across steps.
            return (-(cost + lookahead_bonus), -cost, -sample.token_count, sample.sample_id)

        return tuple(sorted(current, key=score))

    def plan_step(
        self, schedule: Sequence[Sequence[PackSample]], step: int
    ) -> PlannerDecision:
        if self.system == "V1":
            current = tuple(self._window(schedule, step)[0])
            rank_plans = partition_logical_batch_packs(
                current,
                world_size=self.world_size,
                token_budget=self.token_budget,
                mode="native",
            )
            ordered = current
            # V1 has no learned cost predictor; keep predicted loads neutral.
            loads = [0.0] * self.world_size
        else:
            ordered = self.base_order(schedule, step)
            if self.system == "V6_PACK":
                plans = self._pack_naive(ordered)
                plan_cost = lambda plan: float(plan.total_tokens)
                rank_plans, loads = self._allocate_global(plans, plan_cost)
            elif self.weights.strict_rank_balance and len(ordered) >= self.world_size:
                rank_plans, loads = self._assign_and_pack_balanced(
                    ordered, weights=self.weights, mutate_state=True
                )
            else:
                plans = self._pack_cost_aware(ordered)
                rank_plans, loads = self._allocate_global(plans, self._predicted_pack_cost)
        work_ids = tuple(sample.sample_id for sample in ordered)
        actual_ids = [
            sample.sample_id
            for rank in rank_plans
            for plan in rank
            for sample in plan.samples
        ]
        if sorted(actual_ids) != sorted(work_ids) or len(actual_ids) != len(set(actual_ids)):
            raise AssertionError("online planner changed current-step membership")
        inspected = tuple(
            tuple(sample.sample_id for sample in batch) for batch in self._window(schedule, step)
        )
        payload = {
            "step": step,
            "system": self.system,
            "work_ids": work_ids,
            "rank_plans": [
                [[sample.sample_id for sample in plan.samples] for plan in rank]
                for rank in rank_plans
            ],
            "loads": loads,
            "weights": asdict(self.weights),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return PlannerDecision(
            step=step,
            system=self.system,
            lookahead_horizon=self.lookahead_horizon,
            inspected_work_ids=inspected,
            work_ids=work_ids,
            rank_plans=tuple(tuple(rank) for rank in rank_plans),
            predicted_rank_loads_ms=tuple(loads),
            weights=self.weights,
            decision_sha256=digest,
        )

    def pack_ordered(self, samples: Sequence[PackSample]) -> PlannerDecision:
        """Pack an already-computed V5 order; useful for stage-isolation audits."""
        if self.system == "V1":
            rank_plans = partition_logical_batch_packs(
                samples,
                world_size=self.world_size,
                token_budget=self.token_budget,
                mode="native",
            )
            # V1 has no learned cost predictor; keep predicted loads neutral.
            loads = [0.0] * self.world_size
        else:
            if self.system == "V6_PACK":
                plans = self._pack_naive(samples)
                rank_plans, loads = self._allocate_global(
                    plans, lambda plan: float(plan.total_tokens)
                )
            elif self.weights.strict_rank_balance and len(samples) >= self.world_size:
                rank_plans, loads = self._assign_and_pack_balanced(
                    samples, weights=self.weights, mutate_state=True
                )
            else:
                plans = self._pack_cost_aware(samples)
                rank_plans, loads = self._allocate_global(plans, self._predicted_pack_cost)
        work_ids = tuple(sample.sample_id for sample in samples)
        payload = {
            "system": self.system,
            "work_ids": work_ids,
            "rank_plans": [
                [[sample.sample_id for sample in plan.samples] for plan in rank]
                for rank in rank_plans
            ],
            "loads": loads,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return PlannerDecision(
            step=-1,
            system=self.system,
            lookahead_horizon=self.lookahead_horizon,
            inspected_work_ids=(work_ids,),
            work_ids=work_ids,
            rank_plans=tuple(tuple(rank) for rank in rank_plans),
            predicted_rank_loads_ms=tuple(loads),
            weights=self.weights,
            decision_sha256=digest,
        )

    def observe(self, observation: PlannerObservation) -> None:
        for value in (
            observation.compute_time_ms,
            observation.hccl_time_ms,
            observation.step_time_ms,
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError("planner observations must contain finite non-negative times")
        self.observations.append(observation)

    def maybe_update_mpc(
        self, step: int, *, future_batches: Sequence[Sequence[PackSample]]
    ) -> MPCDecision | None:
        if not self.mpc_enabled or step <= 0 or step % self.mpc_update_interval:
            return None
        current = MPCAction(**asdict(self.weights))
        current_score = self._mpc_score(current, future_batches)
        candidates = self._mpc_actions()
        selected = min(candidates, key=lambda action: (self._mpc_score(action, future_batches), tuple(action.as_dict().values())))
        selected_score = self._mpc_score(selected, future_batches)
        changed = selected_score + 1e-6 < current_score
        if changed:
            self.weights = selected.weights()
        self.observations.clear()
        return MPCDecision(
            step=step,
            action=selected if changed else current,
            changed=changed,
            previous_score=current_score,
            selected_score=selected_score if changed else current_score,
            candidate_count=len(candidates),
        )

    def _window(
        self, schedule: Sequence[Sequence[PackSample]], step: int
    ) -> tuple[tuple[PackSample, ...], ...]:
        if step < 0 or step >= len(schedule):
            raise IndexError("step is outside the logical schedule")
        result = tuple(
            tuple(batch)
            for batch in schedule[step : min(len(schedule), step + self.lookahead_horizon)]
        )
        for batch in result:
            ids = [sample.sample_id for sample in batch]
            if len(batch) != 16 or len(ids) != len(set(ids)):
                raise ValueError("each logical schedule batch must contain 16 unique samples")
        return result

    def _pack_naive(self, samples: Sequence[PackSample]) -> list[PackPlan]:
        original = {sample.sample_id: index for index, sample in enumerate(samples)}
        ordered = sorted(
            samples,
            key=lambda sample: (-sample.token_count, original[sample.sample_id], sample.sample_id),
        )
        groups: list[list[PackSample]] = []
        for sample in ordered:
            if sample.token_count > self.token_budget:
                raise ValueError(f"sample {sample.sample_id} exceeds token budget")
            target = next(
                (
                    group
                    for group in groups
                    if sum(value.token_count for value in group) + sample.token_count
                    <= self.token_budget
                ),
                None,
            )
            if target is None:
                groups.append([sample])
            else:
                target.append(sample)
        return [self._plan(group, "naive") for group in groups]

    def _assign_and_pack_balanced(
        self,
        samples: Sequence[PackSample],
        *,
        weights: PlanningWeights,
        mutate_state: bool = True,
    ) -> tuple[list[list[PackPlan]], list[float]]:
        """Global cross-rank makespan-balanced assignment followed by intra-rank packing.

        Matches the paper's §4.2 + §4.4 hierarchy: first balance expected compute across
        synchronized ranks (preferring pack-compatible & same-H/W placement), then pack
        each rank's assigned samples within `token_budget`.
        """
        ordered = list(samples)
        for sample in ordered:
            if sample.token_count > self.token_budget:
                raise ValueError(f"sample {sample.sample_id} exceeds token budget")

        rank_samples: list[list[PackSample]] = [[] for _ in range(self.world_size)]
        rank_packs: list[list[list[PackSample]]] = [[] for _ in range(self.world_size)]
        rank_loads = [0.0] * self.world_size
        heavy_counts = self.heavy_rank_counts if mutate_state else list(self.heavy_rank_counts)
        rotation = self.allocation_index % self.world_size
        if mutate_state:
            self.allocation_index += 1

        total_cost = sum(self._sample_cost(sample) for sample in ordered)
        target_rank_cost = total_cost / max(1, self.world_size)
        extra_pack_overhead = 0.05 * target_rank_cost

        def simulate_rank_add(rank_idx: int, sample: PackSample) -> tuple[int, float]:
            """Find best intra-rank pack slot (or new pack) and resulting rank cost."""
            packs = rank_packs[rank_idx]
            best_slot = -1
            best_load = float("inf")
            base_other = rank_loads[rank_idx]
            # Try fitting into an existing pack on this rank
            for slot, grp in enumerate(packs):
                if sum(item.token_count for item in grp) + sample.token_count <= self.token_budget:
                    old_grp_cost = self._group_cost(grp, weights=weights)
                    new_grp_cost = self._group_cost(grp + [sample], weights=weights)
                    cand_load = base_other - old_grp_cost + new_grp_cost
                    if cand_load < best_load:
                        best_load = cand_load
                        best_slot = slot
            # Also evaluate opening a new pack on this rank (incurs extra launch overhead)
            new_pack_load = base_other + self._sample_cost(sample) + (
                extra_pack_overhead if packs else 0.0
            )
            if best_slot == -1 or new_pack_load + 1e-6 < best_load:
                return -1, new_pack_load
            return best_slot, best_load

        for sample in ordered:
            is_heavy = sample.frames == 51
            current_makespan = max(rank_loads)
            best_rank = -1
            best_slot = -1
            best_key = None
            best_new_load = 0.0
            for rank_idx in range(self.world_size):
                slot, cand_load = simulate_rank_add(rank_idx, sample)
                new_makespan = max(current_makespan, cand_load)
                overflow = max(0.0, cand_load - target_rank_cost)
                objective = (
                    weights.makespan * new_makespan
                    + weights.hccl_wait * (cand_load + overflow)
                )
                key = (
                    0 if not rank_samples[rank_idx] else 1,
                    round(objective, 6),
                    heavy_counts[rank_idx] if is_heavy else 0,
                    len(rank_packs[rank_idx]),
                    (rank_idx - rotation) % self.world_size,
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_rank = rank_idx
                    best_slot = slot
                    best_new_load = cand_load
            rank_samples[best_rank].append(sample)
            if best_slot == -1:
                rank_packs[best_rank].append([sample])
            else:
                rank_packs[best_rank][best_slot].append(sample)
            rank_loads[best_rank] = best_new_load
            if is_heavy:
                heavy_counts[best_rank] += 1

        rank_plans: list[list[PackPlan]] = [
            [self._plan(group, "cost_aware") for group in packs]
            for packs in rank_packs
        ]
        # Recompute clean predicted loads using _predicted_pack_cost
        final_loads = [
            sum(self._predicted_pack_cost(plan, weights=weights) for plan in plans)
            for plans in rank_plans
        ]
        if any(not plans for plans in rank_plans):
            raise AssertionError("balanced rank assignment left an empty rank")
        return rank_plans, final_loads

    def _pack_cost_aware(
        self,
        samples: Sequence[PackSample],
        *,
        weights: PlanningWeights | None = None,
    ) -> list[PackPlan]:
        active_weights = weights or self.weights
        ordered = list(samples)
        for sample in ordered:
            if sample.token_count > self.token_budget:
                raise ValueError(f"sample {sample.sample_id} exceeds token budget")

        total_cost = sum(self._sample_cost(sample) for sample in ordered)
        target_rank_cost = total_cost / max(1, self.world_size)

        if active_weights.strict_rank_balance and len(ordered) >= self.world_size:
            # Makespan-aware balanced bin packing: seed one pack per rank with the heaviest
            # samples so heavy items spread across ranks instead of stacking onto half the cluster.
            groups: list[list[PackSample]] = [[sample] for sample in ordered[: self.world_size]]
            group_tokens = [sample.token_count for sample in ordered[: self.world_size]]
            for sample in ordered[self.world_size :]:
                feasible_indices = [
                    index
                    for index in range(len(groups))
                    if group_tokens[index] + sample.token_count <= self.token_budget
                ]
                if not feasible_indices:
                    groups.append([sample])
                    group_tokens.append(sample.token_count)
                    continue
                current_costs = [
                    self._group_cost(group, weights=active_weights) for group in groups
                ]
                current_makespan = max(current_costs)
                best_index = min(
                    feasible_indices,
                    key=lambda index: (
                        self._balanced_bin_objective(
                            groups[index],
                            sample,
                            current_makespan=current_makespan,
                            target_rank_cost=target_rank_cost,
                            weights=active_weights,
                        ),
                        current_costs[index],
                        index,
                    ),
                )
                groups[best_index].append(sample)
                group_tokens[best_index] += sample.token_count
            return [self._plan(group, "cost_aware") for group in groups]

        remaining = list(ordered)
        groups = []
        while remaining:
            anchor = remaining.pop(0)
            group = [anchor]
            while remaining:
                used_tokens = sum(value.token_count for value in group)
                feasible = [
                    sample
                    for sample in remaining
                    if used_tokens + sample.token_count <= self.token_budget
                ]
                if not feasible:
                    break
                candidate = min(
                    feasible,
                    key=lambda sample: (
                        self._candidate_objective(
                            group,
                            sample,
                            target_rank_cost=target_rank_cost,
                            weights=active_weights,
                        ),
                        sample.sample_id,
                    ),
                )
                group.append(candidate)
                remaining.remove(candidate)
            groups.append(group)
        return [self._plan(group, "cost_aware") for group in groups]

    def _balanced_bin_objective(
        self,
        group: Sequence[PackSample],
        candidate: PackSample,
        *,
        current_makespan: float,
        target_rank_cost: float,
        weights: PlanningWeights,
    ) -> float:
        values = list(group) + [candidate]
        pack_cost = self._group_cost(values, weights=weights)
        new_makespan = max(current_makespan, pack_cost)
        overflow = max(0.0, pack_cost - target_rank_cost)
        balance_gap = abs(pack_cost - target_rank_cost)
        mixed = len({(sample.height, sample.width) for sample in values}) - 1
        slack = (self.token_budget - sum(sample.token_count for sample in values)) / self.token_budget
        return (
            weights.makespan * new_makespan
            + weights.hccl_wait * (overflow + 0.5 * balance_gap)
            + weights.mixed_hw * mixed * target_rank_cost
            + weights.token_slack * slack * target_rank_cost
        )

    def _candidate_objective(
        self,
        group: Sequence[PackSample],
        candidate: PackSample,
        *,
        target_rank_cost: float | None = None,
        weights: PlanningWeights | None = None,
    ) -> float:
        active_weights = weights or self.weights
        values = list(group) + [candidate]
        predicted = [self._sample_cost(sample) for sample in values]
        total_cost = sum(predicted)
        mixed = len({(sample.height, sample.width) for sample in values}) - 1
        pack_cost = total_cost * (1.0 + active_weights.mixed_hw * mixed)
        target = target_rank_cost if target_rank_cost is not None else total_cost
        overflow = max(0.0, pack_cost - target)
        frame_gap = abs(candidate.frames - group[0].frames) / max(1, group[0].frames)
        slack = (self.token_budget - sum(sample.token_count for sample in values)) / self.token_budget
        return (
            active_weights.makespan * pack_cost
            + active_weights.hccl_wait * overflow
            + active_weights.mixed_hw * (mixed + 0.1 * frame_gap) * total_cost
            + active_weights.token_slack * slack * max(1.0, target)
        )

    def _allocate_global(
        self,
        plans: list[PackPlan],
        cost: Callable[[PackPlan], float],
        *,
        mutate_state: bool = True,
    ) -> tuple[list[list[PackPlan]], list[float]]:
        working_plans = list(plans)
        while len(working_plans) < self.world_size:
            splittable = [plan for plan in working_plans if len(plan.samples) > 1]
            if not splittable:
                raise ValueError("not enough plans to keep every rank non-empty")
            plan = max(splittable, key=lambda value: (cost(value), len(value.samples), value.total_tokens))
            working_plans.remove(plan)
            working_plans.extend(
                [self._plan(plan.samples[:-1], plan.mode), self._plan(plan.samples[-1:], plan.mode)]
            )
        ranks: list[list[PackPlan]] = [[] for _ in range(self.world_size)]
        loads = [0.0] * self.world_size
        heavy_counts = self.heavy_rank_counts if mutate_state else list(self.heavy_rank_counts)
        rotation = self.allocation_index % self.world_size
        if mutate_state:
            self.allocation_index += 1
        for plan in sorted(working_plans, key=lambda value: (cost(value), value.total_tokens), reverse=True):
            is_heavy = any(sample.frames == 51 for sample in plan.samples)
            rank = min(
                range(self.world_size),
                key=lambda index: (
                    0 if not ranks[index] else 1,
                    loads[index],
                    heavy_counts[index] if is_heavy else 0,
                    len(ranks[index]),
                    (index - rotation) % self.world_size,
                ),
            )
            ranks[rank].append(plan)
            loads[rank] += cost(plan)
            if is_heavy:
                heavy_counts[rank] += 1
        if any(not rank for rank in ranks):
            raise AssertionError("global allocation left an empty rank")
        return ranks, loads

    def _group_cost(
        self,
        samples: Sequence[PackSample],
        *,
        weights: PlanningWeights | None = None,
    ) -> float:
        active_weights = weights or self.weights
        values = [self._sample_cost(sample) for sample in samples]
        mixed = len({(sample.height, sample.width) for sample in samples}) - 1
        return sum(values) * (1.0 + active_weights.mixed_hw * mixed)

    def _predicted_pack_cost(
        self, plan: PackPlan, *, weights: PlanningWeights | None = None
    ) -> float:
        return self._group_cost(plan.samples, weights=weights)

    def _ordering_cost(self, sample: PackSample) -> float:
        if self.predict_cost is not None:
            return self._sample_cost(sample)
        return float(sample.predicted_cost)

    def _sample_cost(self, sample: PackSample) -> float:
        assert self.predict_cost is not None
        value = float(self.predict_cost(sample))
        if not math.isfinite(value) or value <= 0:
            raise ValueError("cost predictor must return a finite positive value")
        return value

    def _plan(self, samples: Sequence[PackSample], mode: str) -> PackPlan:
        return PackPlan(
            samples=tuple(samples),
            total_tokens=sum(sample.token_count for sample in samples),
            token_budget=self.token_budget,
            mode=mode,
        )

    def _mpc_actions(self) -> list[MPCAction]:
        # Bounded discrete action space anchored around nominal weights + current action
        # (prevents unbounded geometric drift across updates).
        candidates: list[MPCAction] = [MPCAction(**asdict(self.weights))]
        for makespan, hccl_wait in ((1.0, 0.5), (1.0, 1.0), (1.0, 1.5), (1.25, 1.0)):
            for mixed_hw in (0.02, 0.15):
                for strict in (True, False):
                    action = MPCAction(
                        makespan=makespan,
                        hccl_wait=hccl_wait,
                        mixed_hw=mixed_hw,
                        token_slack=0.05,
                        strict_rank_balance=strict,
                    )
                    if action not in candidates:
                        candidates.append(action)
        return candidates

    def _mpc_score(
        self, action: MPCAction, future_batches: Sequence[Sequence[PackSample]]
    ) -> float:
        observed_step = mean(row.step_time_ms for row in self.observations) if self.observations else 0.0
        observed_hccl = mean(row.hccl_time_ms for row in self.observations) if self.observations else 0.0
        hccl_ratio = observed_hccl / max(observed_step, 1e-6) if observed_step > 0 else 0.25
        # Higher observed barrier wait amplifies the preference for low cross-rank skew.
        wait_emphasis = 1.0 + min(2.0, max(0.0, hccl_ratio * 2.0))

        action_weights = action.weights()
        if not future_batches:
            return observed_step + wait_emphasis * observed_hccl

        step_makespans: list[float] = []
        step_skews: list[float] = []
        step_mixed_penalties: list[float] = []
        step_pack_overheads: list[float] = []
        for batch_index in range(len(future_batches)):
            ordered = self.base_order(future_batches, batch_index)
            if action_weights.strict_rank_balance and len(ordered) >= self.world_size:
                rank_plans, loads = self._assign_and_pack_balanced(
                    ordered, weights=action_weights, mutate_state=False
                )
            else:
                plans = self._pack_cost_aware(ordered, weights=action_weights)
                rank_plans, loads = self._allocate_global(
                    plans,
                    lambda plan: self._predicted_pack_cost(plan, weights=action_weights),
                    mutate_state=False,
                )
            # Evaluate every candidate under a neutral physical cost metric so MPC
            # cannot "cheat" by shrinking objective weights.
            true_loads = []
            mixed_packs = 0
            total_packs = 0
            for rank in rank_plans:
                rank_load = 0.0
                for plan in rank:
                    total_packs += 1
                    mixed = len({(sample.height, sample.width) for sample in plan.samples}) - 1
                    if mixed > 0:
                        mixed_packs += mixed
                    rank_load += sum(self._sample_cost(sample) for sample in plan.samples) * (
                        1.0 + 0.02 * mixed
                    )
                true_loads.append(rank_load)
            makespan = max(true_loads)
            skew = makespan - mean(true_loads)
            step_makespans.append(makespan)
            step_skews.append(skew)
            step_mixed_penalties.append(mixed_packs * 0.01 * makespan)
            extra_packs = max(0, total_packs - self.world_size)
            step_pack_overheads.append(extra_packs * 0.01 * makespan)

        current = MPCAction(**asdict(self.weights))
        change_penalty = 0.002 * mean(step_makespans) if action != current else 0.0
        return (
            mean(step_makespans)
            + 0.25 * max(step_makespans)
            + wait_emphasis * mean(step_skews)
            + mean(step_mixed_penalties)
            + mean(step_pack_overheads)
            + change_penalty
        )
