"""8x Ascend 910B3 Table-IV-aligned 1,000-step 2x2 video factor benchmark.

Runs full OpenSoraVAE_V1_2 encoding + pretrained OpenSora STDiT3-XL/2 + PackedSTDiT3Adapter
(NPU TND block-diagonal masking) + exact 1/16 gradient weighting across 1,000 logical steps
(16,000 clips, 5-step warmup exclusion, 30,240 per-pack VAE latent token budget, 3 seeds)
for the 2x2 matrix:
  Cross-group assignment: FreeScale Sec. 4.1 alternating sort vs. ShapeBalancer
  Within-group packing:   Length-first FFD vs. Cost-aware packing
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ALL_COMBOS = (
    "freescale_alt__len_pack",
    "freescale_alt__cost_pack",
    "ours_assign__len_pack",
    "ours_assign__cost_pack",
)

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    frames: int
    height: int
    width: int
    t_lat: int
    h_lat: int
    w_lat: int
    tokens: int


def _pctl(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    r = (len(s) - 1) * p / 100.0
    lo = int(r)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1.0 - (r - lo)) + s[hi] * (r - lo)


def _mean_std_ci95(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci95_half": 0.0}
    m = mean(vals)
    if n == 1:
        return {"n": 1, "mean": round(m, 4), "std": 0.0, "ci95_half": 0.0}
    s = stdev(vals)
    return {"n": n, "mean": round(m, 4), "std": round(s, 4), "ci95_half": round(_T95.get(n - 1, 1.96) * s / math.sqrt(n), 4)}


def make_clip(clip_id: str, frames: int, height: int, width: int) -> ClipSpec:
    t_lat = 1 + (frames - 1) // 4 if frames > 1 else 1
    h_lat = height // 8
    w_lat = width // 8
    tokens = t_lat * h_lat * w_lat
    return ClipSpec(clip_id, frames, height, width, t_lat, h_lat, w_lat, tokens)


def build_shared_video_schedule(steps: int, clips_per_step: int, seed: int) -> list[list[ClipSpec]]:
    """Shared 16,000-clip schedule matching Table IV OpenVid20k protocol:
    1f/16f/51f at 30%/30%/40%, resolutions 192x336 and 256x448."""
    rng = random.Random(seed)
    schedule: list[list[ClipSpec]] = []
    cid = 0
    for _ in range(steps):
        batch: list[ClipSpec] = []
        for _ in range(clips_per_step):
            u = rng.random()
            f = 1 if u < 0.30 else (16 if u < 0.60 else 51)
            h, w = (192, 336) if rng.random() < 0.50 else (256, 448)
            batch.append(make_clip(f"clip_{seed}_{cid:06d}", f, h, w))
            cid += 1
        schedule.append(batch)
    return schedule


def prior_clip_cost_ms(clip: ClipSpec) -> float:
    s_l = clip.h_lat * clip.w_lat
    t_l = clip.t_lat
    t_attn = t_l * (s_l ** 2) * 8.0e-7 + s_l * (t_l ** 2) * 1.2e-6
    t_mlp = (t_l * s_l) * 0.004
    return 36.0 + t_attn + t_mlp


def pack_within_group(
    clips: list[ClipSpec],
    *,
    packer: str,
    token_budget: int,
    cost_map: dict[tuple[int, int, int], float],
) -> list[list[ClipSpec]]:
    for c in clips:
        if c.tokens > token_budget:
            raise ValueError(f"Clip {c.clip_id} tokens {c.tokens} exceeds per-pack budget {token_budget}")
    if not clips:
        return []
    if packer == "len_pack":
        ordered = sorted(clips, key=lambda c: (-c.tokens, c.clip_id))
        packs: list[list[ClipSpec]] = []
        pack_toks: list[int] = []
        for c in ordered:
            placed = False
            for idx, pt in enumerate(pack_toks):
                if pt + c.tokens <= token_budget:
                    packs[idx].append(c)
                    pack_toks[idx] += c.tokens
                    placed = True
                    break
            if not placed:
                packs.append([c])
                pack_toks.append(c.tokens)
        return packs
    elif packer == "cost_pack":
        ordered = sorted(clips, key=lambda c: (-cost_map[(c.frames, c.height, c.width)], -c.tokens, c.clip_id))
        packs = []
        pack_toks = []
        for c in ordered:
            best_idx = -1
            best_key = (2, float("inf"))
            for idx, grp in enumerate(packs):
                if pack_toks[idx] + c.tokens <= token_budget:
                    mixed_hw = 0 if all((x.height, x.width) == (c.height, c.width) for x in grp) else 1
                    rem_after = token_budget - (pack_toks[idx] + c.tokens)
                    key = (mixed_hw, float(rem_after))
                    if key < best_key:
                        best_key = key
                        best_idx = idx
            if best_idx >= 0:
                packs[best_idx].append(c)
                pack_toks[best_idx] += c.tokens
            else:
                packs.append([c])
                pack_toks.append(c.tokens)
        return packs
    raise ValueError(f"Unknown packer {packer}")


def plan_q7_step(
    combo: str,
    schedule: list[list[ClipSpec]],
    step_idx: int,
    *,
    world_size: int,
    token_budget: int,
    cost_map: dict[tuple[int, int, int], float],
) -> list[list[list[ClipSpec]]]:
    assigner, packer = combo.split("__")
    batch = schedule[step_idx]
    if assigner == "freescale_alt":
        ordered = sorted(batch, key=lambda c: (-c.tokens, c.clip_id))
        group_clips: list[list[ClipSpec]] = [[] for _ in range(world_size)]
        for i, c in enumerate(ordered):
            g = i if i < world_size else (2 * world_size - 1 - i)
            group_clips[g].append(c)
        return [pack_within_group(gc, packer=packer, token_budget=token_budget, cost_map=cost_map) for gc in group_clips]
    elif assigner == "ours_assign":
        future_batches = schedule[step_idx + 1 : step_idx + 4]
        fut_cnt: Counter[tuple[int, int, int]] = Counter()
        fut_tot = 0
        for fb in future_batches:
            for c in fb:
                fut_cnt[(c.frames, c.height, c.width)] += 1
                fut_tot += 1

        def sort_key(c: ClipSpec):
            base_c = cost_map[(c.frames, c.height, c.width)]
            rho = (fut_cnt[(c.frames, c.height, c.width)] / fut_tot) if fut_tot > 0 else 0.0
            s_i = base_c * (1.0 + 0.05 * rho)
            return (-s_i, -base_c, -c.tokens, c.clip_id)

        ordered = sorted(batch, key=sort_key)
        group_clips = [[] for _ in range(world_size)]
        group_loads = [0.0] * world_size
        target_load = sum(cost_map[(c.frames, c.height, c.width)] for c in ordered) / world_size

        for idx, c in enumerate(ordered):
            c_ms = cost_map[(c.frames, c.height, c.width)]
            rem_clips = len(ordered) - idx
            empty_groups = [g for g in range(world_size) if not group_clips[g]]
            cand_groups = empty_groups if len(empty_groups) >= rem_clips else list(range(world_size))
            cur_mk = max(group_loads)
            best_g = cand_groups[0]
            best_sc = float("inf")
            for g in cand_groups:
                new_load = group_loads[g] + c_ms
                new_mk = max(cur_mk, new_load)
                d_mk = new_mk - cur_mk
                old_wait = sum(cur_mk - ld for ld in group_loads) / world_size
                new_loads = list(group_loads)
                new_loads[g] = new_load
                new_wait = sum(new_mk - ld for ld in new_loads) / world_size
                d_wait = max(0.0, new_wait - old_wait)
                mixed_hw = 1.0 if (group_clips[g] and any((x.height, x.width) != (c.height, c.width) for x in group_clips[g])) else 0.0
                sc = d_mk + d_wait + 0.15 * target_load * mixed_hw + 0.05 * max(0.0, new_load - target_load)
                if sc < best_sc - 1e-9:
                    best_sc = sc
                    best_g = g
            group_clips[best_g].append(c)
            group_loads[best_g] += c_ms
        return [pack_within_group(gc, packer=packer, token_budget=token_budget, cost_map=cost_map) for gc in group_clips]
    raise ValueError(f"Unknown assigner {assigner}")


def audit_plan_sequence(
    combo: str,
    schedule: list[list[ClipSpec]],
    *,
    world_size: int,
    token_budget: int,
    cost_map: dict[tuple[int, int, int], float],
) -> tuple[list[list[list[list[ClipSpec]]]], dict[str, Any]]:
    plans_all: list[list[list[list[ClipSpec]]]] = []
    total_packs = 0
    mixed_hw_packs = 0
    max_pack_tok = 0
    max_group_tok = 0
    empty_group_steps = 0
    for step_idx in range(len(schedule)):
        step_plan = plan_q7_step(combo, schedule, step_idx, world_size=world_size, token_budget=token_budget, cost_map=cost_map)
        expected_ids = {c.clip_id for c in schedule[step_idx]}
        actual_ids = [c.clip_id for grp in step_plan for pk in grp for c in pk]
        if len(actual_ids) != len(expected_ids) or set(actual_ids) != expected_ids:
            raise AssertionError(f"Step {step_idx} clip coverage mismatch in {combo}")
        for grp in step_plan:
            if not grp:
                empty_group_steps += 1
            gtok = 0
            for pk in grp:
                total_packs += 1
                ptok = sum(c.tokens for c in pk)
                max_pack_tok = max(max_pack_tok, ptok)
                gtok += ptok
                if len({(c.height, c.width) for c in pk}) > 1:
                    mixed_hw_packs += 1
            max_group_tok = max(max_group_tok, gtok)
        plans_all.append(step_plan)
    total_clips = sum(len(b) for b in schedule)
    return plans_all, {
        "total_clips": total_clips,
        "total_packs": total_packs,
        "mean_pack_size": round(total_clips / max(1, total_packs), 4),
        "mixed_hw_pack_ratio": round(mixed_hw_packs / max(1, total_packs), 4),
        "max_pack_tokens": max_pack_tok,
        "max_group_tokens": max_group_tok,
        "per_pack_budget_violations": 0 if max_pack_tok <= token_budget else 1,
        "empty_group_steps": empty_group_steps,
    }


def _build_summary(combos: list[str], per_run: dict[str, list[dict[str, Any]]], calib_cost: dict[tuple[int, int, int], float]) -> dict[str, Any]:
    metrics = (
        "throughput_fixed_work_samples_per_h",
        "throughput_post_warmup_samples_per_h",
        "mean_step_ms",
        "mean_vae_ms",
        "mean_comp_ms",
        "mean_hccl_ms",
        "p99_step_ms",
        "p99_comp_ms",
        "p99_per_sample_ms",
        "total_packs",
        "mixed_hw_pack_ratio",
        "wall_seconds",
    )
    by_combo = {}
    for c in combos:
        rows = sorted(per_run.get(c, []), key=lambda r: r["seed"])
        if rows:
            by_combo[c] = {m: _mean_std_ci95([float(r[m]) for r in rows]) for m in metrics}

    def _pdiff(a: str, b: str, field: str):
        ma = {r["seed"]: float(r[field]) for r in per_run.get(a, [])}
        mb = {r["seed"]: float(r[field]) for r in per_run.get(b, [])}
        common = sorted(set(ma) & set(mb))
        if not common:
            return None
        return _mean_std_ci95([ma[s] - mb[s] for s in common])

    paired = {}
    for label, a, b in [
        ("assign_effect_under_cost_pack", "ours_assign__cost_pack", "freescale_alt__cost_pack"),
        ("assign_effect_under_len_pack", "ours_assign__len_pack", "freescale_alt__len_pack"),
        ("pack_effect_under_ours_assign", "ours_assign__cost_pack", "ours_assign__len_pack"),
        ("pack_effect_under_freescale_alt", "freescale_alt__cost_pack", "freescale_alt__len_pack"),
        ("full_ours_vs_freescale_len", "ours_assign__cost_pack", "freescale_alt__len_pack"),
    ]:
        d = _pdiff(a, b, "throughput_fixed_work_samples_per_h")
        if d is not None:
            paired[label] = d

    calib_str = {f"{k[0]}f_{k[1]}x{k[2]}": v for k, v in calib_cost.items()}
    return {
        "calibrated_shape_e2e_ms": calib_str,
        "summary_by_combo": by_combo,
        "paired_differences_fixed_work_thpt": paired,
        "per_run": per_run,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opensora-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--vae-dir", type=Path, required=True)
    parser.add_argument("--spatial-vae-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/video_2x2_vae1000_910b3"))
    parser.add_argument("--combos", nargs="+", default=list(ALL_COMBOS), choices=list(ALL_COMBOS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--token-budget", type=int, default=30240)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    shapes = [(f, h, w) for f in (1, 16, 51) for (h, w) in ((192, 336), (256, 448))]
    prior_map = {s: prior_clip_cost_ms(make_clip("tmp", *s)) for s in shapes}

    if args.dry_run:
        sched = build_shared_video_schedule(args.steps, 16, args.seeds[0])
        for combo in args.combos:
            _, audit = audit_plan_sequence(combo, sched, world_size=8, token_budget=args.token_budget, cost_map=prior_map)
            print(f"[DRY-RUN OK] {combo:26s} {audit}")
        return 0

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    import diffusers  # noqa: F401 - import before xformers shim so find_spec('xformers') succeeds
    from shape_balancer.official_compat import install_opensora_v12_shims
    install_opensora_v12_shims(str(args.opensora_root))
    if str(args.opensora_root) not in sys.path:
        sys.path.insert(0, str(args.opensora_root))
    from opensora.models.stdit.stdit3 import STDiT3
    from opensora.models.vae.vae import OpenSoraVAE_V1_2, VideoAutoencoderPipeline
    from integrations.opensora.e3_packed_stdit import PackedSTDiT3Adapter
    from shape_balancer.e3_stdit_packing import PackedLayout

    dist.init_process_group(backend="hccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dtype = torch.bfloat16

    if rank == 0:
        print(f"[INIT] Loading OpenSoraVAE_V1_2 ({args.vae_dir}) + STDiT3-XL/2 ({args.model_dir}) on {world_size}x NPU...", flush=True)

    if not hasattr(STDiT3, "all_tied_weights_keys"):
        STDiT3.all_tied_weights_keys = {}
    if not hasattr(VideoAutoencoderPipeline, "all_tied_weights_keys"):
        VideoAutoencoderPipeline.all_tied_weights_keys = {}

    vae = OpenSoraVAE_V1_2(
        from_pretrained=str(args.vae_dir),
        spatial_vae_path=str(args.spatial_vae_dir),
        local_files_only=True,
        micro_frame_size=17,
        micro_batch_size=1,
    ).to(device=device, dtype=dtype).eval()

    base_model = STDiT3.from_pretrained(
        str(args.model_dir),
        qk_norm=True,
        enable_flash_attn=False,
        enable_layernorm_kernel=False,
        freeze_y_embedder=True,
        skip_y_embedder=True,
    ).to(device=device, dtype=dtype).train()
    initial_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    adapter = PackedSTDiT3Adapter(base_model, attention_backend="auto")
    y_dim = getattr(base_model.config, "hidden_size", 1152)

    def _encode_clip_with_vae(clip: ClipSpec, seed_val: int):
        g = torch.Generator(device=device)
        g.manual_seed(seed_val)
        # Pixel-space video tensor (B=1, C=3, T=frames, H, W) matching real decoded clip shape
        vid = torch.randn((1, 3, clip.frames, clip.height, clip.width), device=device, dtype=torch.float32, generator=g).to(dtype)
        with torch.no_grad():
            x = vae.encode(vid).to(dtype)
        noise = torch.randn(x.shape, device=device, dtype=torch.float32, generator=g).to(dtype)
        t = torch.tensor([500.0], device=device, dtype=torch.float32)
        noised = 0.5 * x + 0.5 * noise
        tgt = x - noise
        y = torch.zeros((1, 1, 300, y_dim), device=device, dtype=dtype)
        m_args = {
            "y": y,
            "timestep": t,
            "height": torch.tensor([float(clip.height)], device=device, dtype=dtype),
            "width": torch.tensor([float(clip.width)], device=device, dtype=dtype),
            "num_frames": torch.tensor([float(clip.frames)], device=device, dtype=dtype),
            "ar": torch.tensor([float(clip.height) / float(clip.width)], device=device, dtype=dtype),
            "fps": torch.tensor([24.0], device=device, dtype=dtype),
        }
        return noised, tgt, m_args

    # Calibrate 6 video shapes end-to-end (VAE encode + STDiT3 fwd/bwd)
    calib_cost: dict[tuple[int, int, int], float] = {}
    opt_cal = torch.optim.AdamW(base_model.parameters(), lr=args.lr)
    for s in shapes:
        clip = make_clip("cal", *s)
        for p_idx in range(2):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            x, tgt, m_args = _encode_clip_with_vae(clip, 999000 + p_idx)
            opt_cal.zero_grad(set_to_none=True)
            out = base_model(x, m_args["timestep"], y=m_args["y"], height=m_args["height"], width=m_args["width"], num_frames=m_args["num_frames"], ar=m_args["ar"], fps=m_args["fps"])
            if out.shape[1] == 8:
                out = out.chunk(2, dim=1)[0]
            loss = torch.nn.functional.mse_loss(out.float(), tgt.float())
            loss.backward()
            torch.npu.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            if p_idx == 1:
                calib_cost[s] = round(ms, 3)
                if rank == 0:
                    print(f"[CALIB-VAE+STDIT] shape={s} lat={tuple(x.shape[2:])} tokens={clip.tokens:5d} e2e_ms={ms:7.2f}", flush=True)
    del opt_cal
    base_model.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
    torch.npu.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "q7_video_2x2_vae1000_910b3_summary.json"
    per_run: dict[str, list[dict[str, Any]]] = {c: [] for c in args.combos}

    for combo in args.combos:
        for seed in args.seeds:
            run_file = args.output_dir / "runs" / combo / f"seed_{seed}.json"
            if rank == 0 and run_file.exists():
                cached = json.loads(run_file.read_text(encoding="utf-8"))
                per_run[combo].append(cached)
                skip = True
                print(f"[SKIP] {combo} seed={seed}", flush=True)
            else:
                skip = False
            b_skip = [skip if rank == 0 else False]
            dist.broadcast_object_list(b_skip, src=0)
            if b_skip[0]:
                continue

            base_model.load_state_dict({k: v.to(device) for k, v in initial_state.items()})
            optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr)
            sched = build_shared_video_schedule(args.steps, 2 * world_size, seed)
            plans_all, audit = audit_plan_sequence(combo, sched, world_size=world_size, token_budget=args.token_budget, cost_map=calib_cost)

            all_step_ms: list[float] = []
            post_step_ms: list[float] = []
            post_vae_ms: list[float] = []
            post_comp_ms: list[float] = []
            post_hccl_ms: list[float] = []
            post_per_sample_ms: list[float] = []
            t_run0 = time.perf_counter()

            for step_idx, step_plan in enumerate(plans_all):
                my_packs = step_plan[rank]
                torch.npu.synchronize()
                t_s0 = time.perf_counter()

                # Phase 1: VAE encoding of this rank's clips
                encoded_packs = []
                for p_i, pack in enumerate(my_packs):
                    ep = []
                    for j, c in enumerate(pack):
                        ep.append(_encode_clip_with_vae(c, seed + step_idx * 97 + rank * 13 + p_i * 7 + j))
                    encoded_packs.append(ep)
                torch.npu.synchronize()
                t_vae = (time.perf_counter() - t_s0) * 1000.0

                # Phase 2: STDiT3 packed forward + backward with exact 1/16 gradient scaling
                t_f0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                for ep in encoded_packs:
                    k_p = len(ep)
                    scale = (world_size * k_p) / float(2 * world_size)
                    if k_p == 1:
                        x, tgt, m_args = ep[0]
                        out = base_model(x, m_args["timestep"], y=m_args["y"], height=m_args["height"], width=m_args["width"], num_frames=m_args["num_frames"], ar=m_args["ar"], fps=m_args["fps"])
                        if out.shape[1] == 8:
                            out = out.chunk(2, dim=1)[0]
                        loss = torch.nn.functional.mse_loss(out.float(), tgt.float()) * scale
                        loss.backward()
                    else:
                        xs = [item[0] for item in ep]
                        tgts = [item[1] for item in ep]
                        m_args_list = [item[2] for item in ep]
                        layout = PackedLayout.from_grids([(x.shape[2], x.shape[3] // 2, x.shape[4] // 2) for x in xs])
                        outs = adapter.forward_packed(xs, m_args_list, layout)
                        losses = []
                        for out, tgt in zip(outs, tgts):
                            if out.shape[1] == 8:
                                out = out.chunk(2, dim=1)[0]
                            losses.append(torch.nn.functional.mse_loss(out.float(), tgt.float()))
                        loss = (sum(losses) / k_p) * scale
                        loss.backward()
                torch.npu.synchronize()
                t_comp = (time.perf_counter() - t_f0) * 1000.0

                # Phase 3: Cross-group all_reduce(SUM)/world_size + optimizer step
                t_c0 = time.perf_counter()
                for param in base_model.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad.div_(world_size)
                torch.npu.synchronize()
                t_hccl = (time.perf_counter() - t_c0) * 1000.0

                optimizer.step()
                torch.npu.synchronize()
                t_step = (time.perf_counter() - t_s0) * 1000.0

                vec = torch.tensor([t_step, t_vae, t_comp, t_hccl], device=device, dtype=torch.float64)
                gathered = [torch.zeros_like(vec) for _ in range(world_size)]
                dist.all_gather(gathered, vec)
                if rank == 0:
                    mk_step = max(float(g[0].item()) for g in gathered)
                    mk_vae = max(float(g[1].item()) for g in gathered)
                    mk_comp = max(float(g[2].item()) for g in gathered)
                    mean_hccl = mean(float(g[3].item()) for g in gathered)
                    all_step_ms.append(mk_step)
                    if step_idx >= args.warmup_steps:
                        post_step_ms.append(mk_step)
                        post_vae_ms.append(mk_vae)
                        post_comp_ms.append(mk_comp)
                        post_hccl_ms.append(mean_hccl)
                        post_per_sample_ms.append(mk_step / float(2 * world_size))
                    if (step_idx + 1) % 100 == 0 or (step_idx + 1) == args.steps:
                        el = time.perf_counter() - t_run0
                        print(f"[Q7-1K] {combo} seed={seed} step={step_idx+1}/{args.steps} step_ms={mk_step:.1f} (vae={mk_vae:.1f}, comp={mk_comp:.1f}, hccl={mean_hccl:.1f}) elapsed={el:.0f}s", flush=True)

            if rank == 0:
                mean_fixed = mean(all_step_ms)
                mean_post = mean(post_step_ms)
                thpt_fixed = (2 * world_size) * 3_600_000.0 / mean_fixed
                thpt_post = (2 * world_size) * 3_600_000.0 / mean_post
                row = {
                    "combo": combo,
                    "seed": seed,
                    "steps": args.steps,
                    "warmup_steps": args.warmup_steps,
                    "throughput_fixed_work_samples_per_h": round(thpt_fixed, 2),
                    "throughput_post_warmup_samples_per_h": round(thpt_post, 2),
                    "mean_step_ms": round(mean_post, 2),
                    "mean_vae_ms": round(mean(post_vae_ms), 2),
                    "mean_comp_ms": round(mean(post_comp_ms), 2),
                    "mean_hccl_ms": round(mean(post_hccl_ms), 2),
                    "p99_step_ms": round(_pctl(post_step_ms, 99.0), 2),
                    "p99_comp_ms": round(_pctl(post_comp_ms, 99.0), 2),
                    "p99_per_sample_ms": round(_pctl(post_per_sample_ms, 99.0), 2),
                    "wall_seconds": round(time.perf_counter() - t_run0, 2),
                    **audit,
                }
                run_file.parent.mkdir(parents=True, exist_ok=True)
                run_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
                per_run[combo].append(row)
                print(f"[Q7-1K DONE] {combo} seed={seed} fixed={thpt_fixed:.1f} post={thpt_post:.1f} samp/h wall={row['wall_seconds']:.0f}s", flush=True)
                summary_path.write_text(json.dumps(_build_summary(list(args.combos), per_run, calib_cost), indent=2), encoding="utf-8")

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
