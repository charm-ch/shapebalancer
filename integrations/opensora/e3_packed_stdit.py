"""Import-light packed execution adapter for an initialized OpenSora STDiT3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from shape_balancer.open_sora_packing import variable_length_attention


@dataclass(frozen=True)
class AttentionCall:
    kind: str
    backend: str
    q_seqlens: tuple[int, ...]
    kv_seqlens: tuple[int, ...]


@dataclass
class _SampleState:
    tokens: Any
    text: Any
    timestep: Any
    timestep_mlp: Any
    grid: tuple[int, int, int]
    raw_shape: tuple[int, int, int]


class PackedSTDiT3Adapter:
    """Run mixed-frame and mixed-spatial-shape STDiT3 samples in one packed graph."""

    def __init__(self, model: Any, *, attention_backend: str = "auto") -> None:
        self.model = model
        self.attention_backend = attention_backend
        self.last_layout_signature: str | None = None
        self.last_attention_calls: tuple[AttentionCall, ...] = ()
        self._attention_calls: list[AttentionCall] = []
        self._validate_model()

    def forward_packed(
        self,
        samples: Sequence[Any],
        model_args: Sequence[Mapping[str, Any]],
        layout: Any,
    ) -> list[Any]:
        """Execute spatial, temporal, and cross attention with sample-local boundaries."""

        args = self._validate_inputs(samples, model_args, layout)
        states = [self._prepare_sample(sample, sample_args) for sample, sample_args in zip(samples, args)]
        self._validate_layout(states, layout)
        self._attention_calls = []

        token_blocks = [state.tokens for state in states]
        text_blocks = [state.text for state in states]
        timestep_mlp = _torch().stack([state.timestep_mlp for state in states])
        for spatial_block, temporal_block in zip(self.model.spatial_blocks, self.model.temporal_blocks):
            token_blocks = self._forward_block(
                spatial_block,
                token_blocks,
                text_blocks,
                timestep_mlp,
                layout,
                kind="spatial",
            )
            token_blocks = self._forward_block(
                temporal_block,
                token_blocks,
                text_blocks,
                timestep_mlp,
                layout,
                kind="temporal",
            )

        outputs = [self._restore_sample(tokens, state) for tokens, state in zip(token_blocks, states)]
        self.last_layout_signature = _layout_signature(layout)
        self.last_attention_calls = tuple(self._attention_calls)
        return outputs

    def forward_sequential(
        self,
        samples: Sequence[Any],
        model_args: Sequence[Mapping[str, Any]],
        layout: Any,
    ) -> list[Any]:
        """Execute the exact layout membership through the original model one sample at a time."""

        args = self._validate_inputs(samples, model_args, layout)
        states = [self._prepare_sample(sample, sample_args) for sample, sample_args in zip(samples, args)]
        self._validate_layout(states, layout)
        outputs = [self.model(sample, **dict(sample_args)) for sample, sample_args in zip(samples, args)]
        self.last_layout_signature = _layout_signature(layout)
        self.last_attention_calls = ()
        return outputs

    def _validate_model(self) -> None:
        required = (
            "x_embedder",
            "pos_embed",
            "t_embedder",
            "fps_embedder",
            "t_block",
            "spatial_blocks",
            "temporal_blocks",
            "final_layer",
            "unpatchify",
            "get_dynamic_size",
        )
        missing = [name for name in required if not hasattr(self.model, name)]
        if missing:
            raise TypeError(f"model is missing STDiT3 attributes: {', '.join(missing)}")
        if getattr(self.model, "enable_sequence_parallelism", False):
            raise ValueError("packed STDiT3 adapter does not support sequence parallelism")
        if len(self.model.spatial_blocks) != len(self.model.temporal_blocks):
            raise ValueError("spatial and temporal block counts must match")

    def _validate_inputs(
        self,
        samples: Sequence[Any],
        model_args: Sequence[Mapping[str, Any]],
        layout: Any,
    ) -> tuple[Mapping[str, Any], ...]:
        if not samples:
            raise ValueError("samples must not be empty")
        args = tuple(model_args)
        if len(args) != len(samples):
            raise ValueError("model_args must contain one mapping per sample")
        if len(getattr(layout, "grids", ())) != len(samples):
            raise ValueError("layout grids must contain one grid per sample")
        for sample, sample_args in zip(samples, args):
            if getattr(sample, "ndim", None) != 5 or int(sample.shape[0]) != 1:
                raise ValueError("each sample must have shape [1, C, T, H, W]")
            if not isinstance(sample_args, Mapping):
                raise TypeError("each model_args entry must be a mapping")
            missing = [name for name in ("timestep", "y", "fps", "height", "width") if name not in sample_args]
            if missing:
                raise ValueError(f"model_args entry is missing: {', '.join(missing)}")
            if sample_args.get("x_mask") is not None:
                raise ValueError("x_mask is not supported by the packed adapter")
        return args

    def _prepare_sample(self, sample: Any, args: Mapping[str, Any]) -> _SampleState:
        dtype = self.model.x_embedder.proj.weight.dtype
        sample = sample.to(dtype)
        timestep = args["timestep"].to(dtype)
        text = args["y"].to(dtype)
        raw_shape = tuple(int(value) for value in sample.shape[-3:])
        grid = tuple(int(value) for value in self.model.get_dynamic_size(sample))
        frames, height, width = grid
        spatial = height * width

        resolution = (float(args["height"].reshape(-1)[0]) * float(args["width"].reshape(-1)[0])) ** 0.5
        pos = self.model.pos_embed(
            sample,
            height,
            width,
            scale=resolution / float(self.model.input_sq_size),
            base_size=round(spatial**0.5),
        )
        tokens = self.model.x_embedder(sample).reshape(1, frames, spatial, -1)
        tokens = (tokens + pos).reshape(frames * spatial, -1)

        timestep_embedding = self.model.t_embedder(timestep, dtype=sample.dtype)
        fps = args["fps"].to(dtype).reshape(-1, 1)
        timestep_embedding = timestep_embedding + self.model.fps_embedder(fps, 1)
        timestep_mlp = self.model.t_block(timestep_embedding)
        text_tokens = self._encode_text(text, args.get("mask"))
        return _SampleState(
            tokens=tokens,
            text=text_tokens,
            timestep=timestep_embedding.squeeze(0),
            timestep_mlp=timestep_mlp.squeeze(0),
            grid=grid,
            raw_shape=raw_shape,
        )

    def _encode_text(self, text: Any, mask: Any | None) -> Any:
        if getattr(self.model.config, "skip_y_embedder", False):
            tokens = text
            length = int(mask.reshape(-1)[0]) if mask is not None else int(tokens.shape[-2])
        else:
            tokens, lengths = self.model.encode_text(text, mask)
            length = int(lengths[0])
        if tokens.ndim == 4:
            tokens = tokens.squeeze(0).squeeze(0)
        elif tokens.ndim == 3:
            tokens = tokens.squeeze(0)
        if tokens.ndim != 2:
            raise ValueError("encoded text must resolve to [tokens, hidden]")
        return tokens[:length]

    def _validate_layout(self, states: Sequence[_SampleState], layout: Any) -> None:
        grids = tuple(state.grid for state in states)
        if tuple(layout.grids) != grids:
            raise ValueError(f"layout grids {tuple(layout.grids)} do not match embedded grids {grids}")

    def _forward_block(
        self,
        block: Any,
        token_blocks: list[Any],
        text_blocks: list[Any],
        timestep_mlp: Any,
        layout: Any,
        *,
        kind: str,
    ) -> list[Any]:
        modulation = block.scale_shift_table[None] + timestep_mlp.reshape(len(token_blocks), 6, -1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=1)
        normalized = [
            _modulate(block.norm1(tokens.unsqueeze(0)), shift_msa[index : index + 1], scale_msa[index : index + 1]).squeeze(0)
            for index, tokens in enumerate(token_blocks)
        ]

        if kind == "spatial":
            attended = self._spatial_attention(block.attn, normalized, layout)
        else:
            attended = self._temporal_attention(block.attn, normalized, layout)
        token_blocks = [
            tokens + block.drop_path(gate_msa[index] * attention)
            for index, (tokens, attention) in enumerate(zip(token_blocks, attended))
        ]

        cross = self._cross_attention(block.cross_attn, token_blocks, text_blocks)
        token_blocks = [tokens + value for tokens, value in zip(token_blocks, cross)]
        mlp_values = [
            block.mlp(
                _modulate(block.norm2(tokens.unsqueeze(0)), shift_mlp[index : index + 1], scale_mlp[index : index + 1])
            ).squeeze(0)
            for index, tokens in enumerate(token_blocks)
        ]
        return [
            tokens + block.drop_path(gate_mlp[index] * value)
            for index, (tokens, value) in enumerate(zip(token_blocks, mlp_values))
        ]

    def _spatial_attention(self, attention: Any, token_blocks: list[Any], layout: Any) -> list[Any]:
        sequences = []
        for tokens, (frames, height, width) in zip(token_blocks, layout.grids):
            sequences.extend(tokens.reshape(frames, height * width, -1).unbind(0))
        attended = self._self_attention(attention, sequences, layout.spatial_seqlens, kind="spatial", apply_rope=False)
        return _split_tensor(attended, layout.sample_token_counts)

    def _temporal_attention(self, attention: Any, token_blocks: list[Any], layout: Any) -> list[Any]:
        attended = grouped_temporal_attention(attention, token_blocks, layout.grids)
        self._attention_calls.append(
            AttentionCall(
                kind="temporal",
                backend="native_grouped",
                q_seqlens=tuple(int(value) for value in layout.temporal_seqlens),
                kv_seqlens=tuple(int(value) for value in layout.temporal_seqlens),
            )
        )
        return attended

    def _self_attention(
        self,
        attention: Any,
        sequences: Sequence[Any],
        seqlens: Sequence[int],
        *,
        kind: str,
        apply_rope: bool,
    ) -> Any:
        torch = _torch()
        heads = int(attention.num_heads)
        head_dim = int(getattr(attention, "head_dim", sequences[0].shape[-1] // heads))
        q_blocks = []
        k_blocks = []
        v_blocks = []
        for sequence in sequences:
            qkv = attention.qkv(sequence).reshape(sequence.shape[0], 3, heads, head_dim)
            q, k, v = qkv.unbind(1)
            q_blocks.append(_call_optional(attention, "q_norm", q))
            k_blocks.append(_call_optional(attention, "k_norm", k))
            v_blocks.append(v)
        q = torch.cat(q_blocks, dim=0)
        k = torch.cat(k_blocks, dim=0)
        v = torch.cat(v_blocks, dim=0)
        if apply_rope:
            q, k = _apply_rope(attention, q, k, seqlens)
        output = variable_length_attention(q, k, v, seqlens, backend=self.attention_backend)
        projected = []
        cursor = 0
        for length in seqlens:
            value = output[cursor : cursor + int(length)].reshape(int(length), -1)
            value = attention.proj(value)
            projected.append(_call_optional(attention, "proj_drop", value))
            cursor += int(length)
        self._record_attention(kind, seqlens, seqlens)
        return torch.cat(projected, dim=0)

    def _cross_attention(self, attention: Any, token_blocks: list[Any], text_blocks: list[Any]) -> list[Any]:
        torch = _torch()
        q_lengths = tuple(int(tokens.shape[0]) for tokens in token_blocks)
        kv_lengths = tuple(int(tokens.shape[0]) for tokens in text_blocks)
        heads = int(attention.num_heads)
        head_dim = int(getattr(attention, "head_dim", token_blocks[0].shape[-1] // heads))
        q_blocks = [
            attention.q_linear(tokens).reshape(tokens.shape[0], heads, head_dim)
            for tokens in token_blocks
        ]
        kv_blocks = [
            attention.kv_linear(tokens).reshape(tokens.shape[0], 2, heads, head_dim)
            for tokens in text_blocks
        ]
        q = torch.cat(q_blocks, dim=0)
        k = torch.cat([value[:, 0] for value in kv_blocks], dim=0)
        v = torch.cat([value[:, 1] for value in kv_blocks], dim=0)
        output = variable_length_attention(
            q,
            k,
            v,
            q_lengths,
            kv_lengths,
            backend=self.attention_backend,
        )
        projected = []
        cursor = 0
        for length in q_lengths:
            value = output[cursor : cursor + length].reshape(length, -1)
            value = attention.proj(value)
            projected.append(_call_optional(attention, "proj_drop", value))
            cursor += length
        self._record_attention("cross", q_lengths, kv_lengths)
        return projected

    def _record_attention(self, kind: str, q_seqlens: Sequence[int], kv_seqlens: Sequence[int]) -> None:
        self._attention_calls.append(
            AttentionCall(
                kind=kind,
                backend=self.attention_backend,
                q_seqlens=tuple(int(value) for value in q_seqlens),
                kv_seqlens=tuple(int(value) for value in kv_seqlens),
            )
        )

    def _restore_sample(self, tokens: Any, state: _SampleState) -> Any:
        frames, height, width = state.grid
        raw_frames, raw_height, raw_width = state.raw_shape
        output = self.model.final_layer(
            tokens.unsqueeze(0),
            state.timestep.unsqueeze(0),
            None,
            None,
            frames,
            height * width,
        )
        output = self.model.unpatchify(output, frames, height, width, raw_frames, raw_height, raw_width)
        return output.to(_torch().float32)


def grouped_temporal_attention(
    attention: Any,
    token_blocks: Sequence[Any],
    grids: Sequence[tuple[int, int, int]],
) -> list[Any]:
    """Run native temporal attention sample-locally and restore token order."""

    if len(token_blocks) != len(grids) or not token_blocks:
        raise ValueError("token_blocks and grids must have the same non-zero length")
    restored: list[Any | None] = [None] * len(token_blocks)
    for sample_index, (tokens, grid) in enumerate(zip(token_blocks, grids)):
        frames, height, width = (int(value) for value in grid)
        spatial = height * width
        if int(tokens.shape[0]) != frames * spatial:
            raise ValueError("temporal token count does not match its grid")
        sequences = tokens.reshape(frames, spatial, -1).permute(1, 0, 2)
        attended = attention(sequences)
        restored[sample_index] = attended.permute(1, 0, 2).reshape(frames * spatial, -1)

    return [value for value in restored if value is not None]




def _modulate(value: Any, shift: Any, scale: Any) -> Any:
    return value * (1 + scale) + shift


def _call_optional(owner: Any, name: str, value: Any) -> Any:
    function = getattr(owner, name, None)
    return function(value) if function is not None else value


def _apply_rope(attention: Any, q: Any, k: Any, seqlens: Sequence[int]) -> tuple[Any, Any]:
    rope = getattr(attention, "rotary_emb", None) or getattr(attention, "rope", None)
    if rope is None:
        return q, k
    q_blocks = []
    k_blocks = []
    cursor = 0
    for length in seqlens:
        q_block = q[cursor : cursor + length].permute(1, 0, 2).unsqueeze(0)
        k_block = k[cursor : cursor + length].permute(1, 0, 2).unsqueeze(0)
        q_blocks.append(rope(q_block).squeeze(0).permute(1, 0, 2))
        k_blocks.append(rope(k_block).squeeze(0).permute(1, 0, 2))
        cursor += int(length)
    return _torch().cat(q_blocks, dim=0), _torch().cat(k_blocks, dim=0)


def _split_tensor(value: Any, lengths: Sequence[int]) -> list[Any]:
    result = []
    cursor = 0
    for length in lengths:
        result.append(value[cursor : cursor + int(length)])
        cursor += int(length)
    return result


def _layout_signature(layout: Any) -> str:
    return "|".join(
        f"{frames}x{height}x{width}:{count}"
        for (frames, height, width), count in zip(layout.grids, layout.sample_token_counts)
    )


def _torch() -> Any:
    import torch

    return torch
