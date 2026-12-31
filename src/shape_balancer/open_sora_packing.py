"""Packed video attention helpers using OpenSora-style block-diagonal masking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def variable_length_attention(
    q: Any,
    k: Any,
    v: Any,
    q_seqlens: Sequence[int],
    kv_seqlens: Sequence[int] | None = None,
    *,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    backend: str = "auto",
) -> Any:
    """Apply sample-isolated variable-length self or cross attention."""

    kv_lengths = tuple(int(length) for length in (kv_seqlens or q_seqlens))
    q_lengths = tuple(int(length) for length in q_seqlens)
    _validate_variable_length_inputs(q, k, v, q_lengths, kv_lengths)
    resolved_backend = _resolve_variable_length_attention_backend(q, backend)
    if resolved_backend == "npu_tnd":
        return _npu_variable_length_attention(
            q,
            k,
            v,
            q_lengths,
            kv_lengths,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
        )
    if resolved_backend == "cuda_xformers":
        return _xformers_variable_length_attention(
            q,
            k,
            v,
            q_lengths,
            kv_lengths,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
        )
    return _reference_variable_length_attention(
        q,
        k,
        v,
        q_lengths,
        kv_lengths,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
    )


def variable_length_attention_backend(q: Any, *, backend: str = "auto") -> str:
    resolved = _resolve_variable_length_attention_backend(q, backend)
    if resolved == "cuda_xformers":
        return "xformers.BlockDiagonalMask"
    return resolved


def block_diagonal_attention(
    q: Any,
    k: Any,
    v: Any,
    seqlens: Sequence[int],
    *,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    prefer_xformers: bool = True,
) -> Any:
    """Apply self-attention independently within each packed sequence block.

    Tensors use the xFormers memory-efficient attention layout without the batch
    dimension: ``[total_tokens, heads, head_dim]``.  When xFormers is available
    on CUDA, this calls the same ``BlockDiagonalMask`` primitive used by
    OpenSora.  CPU tests and environments without xFormers use an equivalent
    PyTorch reference implementation.
    """

    _validate_attention_inputs(q, k, v, seqlens)
    if prefer_xformers and _can_use_xformers(q):
        return _xformers_block_diagonal_attention(
            q,
            k,
            v,
            seqlens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
        )
    return _torch_block_diagonal_attention(q, k, v, seqlens, dropout_p=dropout_p, softmax_scale=softmax_scale)


def block_diagonal_attention_backend(q: Any | None = None, *, prefer_xformers: bool = True) -> str:
    if q is not None and prefer_xformers and _can_use_xformers(q):
        return "xformers.BlockDiagonalMask"
    return "torch.reference_block_diagonal"


@dataclass(frozen=True)
class PackedForwardStats:
    samples: int
    seqlens: tuple[int, ...]
    total_tokens: int
    backend: str


class PackedPatchAttentionModel:
    """Small OpenSora/STDiT-like patch-attention module with packed forward support.

    This is intentionally narrow: it isolates the packed attention behavior for
    E3 smoke/parity runs without changing the existing final E1/E2 trainer path.
    """

    def __new__(
        cls,
        *,
        in_channels: int,
        embed_dim: int,
        num_heads: int,
        patch_size: int,
        temporal_patch_size: int,
        text_dim: int = 128,
    ) -> Any:
        torch = _torch()

        class _PackedPatchAttentionModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                if embed_dim % num_heads != 0:
                    raise ValueError("embed_dim must be divisible by num_heads")
                self.in_channels = in_channels
                self.embed_dim = embed_dim
                self.num_heads = num_heads
                self.head_dim = embed_dim // num_heads
                self.patch_size = patch_size
                self.temporal_patch_size = temporal_patch_size
                patch_dim = in_channels * patch_size * patch_size * temporal_patch_size
                self.patch_proj = torch.nn.Linear(patch_dim, embed_dim)
                self.text_proj = torch.nn.Linear(text_dim, embed_dim)
                self.qkv = torch.nn.Linear(embed_dim, embed_dim * 3)
                self.proj = torch.nn.Linear(embed_dim, embed_dim)
                self.norm = torch.nn.LayerNorm(embed_dim)
                self.head = torch.nn.Linear(embed_dim, in_channels)
                self.last_packed_stats: PackedForwardStats | None = None

            def forward_unpacked(
                self,
                latents: Sequence[Any],
                texts: Sequence[Any],
                *,
                prefer_xformers: bool = True,
            ) -> list[Any]:
                self._validate_batch(latents, texts)
                outputs = []
                for latent, text in zip(latents, texts):
                    tokens = self._sample_tokens(latent, text)
                    attended = self._attend_flat_tokens(tokens, [tokens.shape[0]], prefer_xformers=prefer_xformers)
                    backend = block_diagonal_attention_backend(
                        tokens.view(-1, self.num_heads, self.head_dim),
                        prefer_xformers=prefer_xformers,
                    )
                    self.last_packed_stats = PackedForwardStats(
                        samples=1,
                        seqlens=(int(tokens.shape[0]),),
                        total_tokens=int(tokens.shape[0]),
                        backend=backend,
                    )
                    outputs.append(self._tokens_to_latent(attended, latent))
                return outputs

            def forward_packed(
                self,
                latents: Sequence[Any],
                texts: Sequence[Any],
                *,
                prefer_xformers: bool = True,
            ) -> list[Any]:
                self._validate_batch(latents, texts)
                sample_tokens = [self._sample_tokens(latent, text) for latent, text in zip(latents, texts)]
                seqlens = [tokens.shape[0] for tokens in sample_tokens]
                packed = torch.cat(sample_tokens, dim=0)
                attended = self._attend_flat_tokens(packed, seqlens, prefer_xformers=prefer_xformers)
                backend = block_diagonal_attention_backend(packed.view(-1, self.num_heads, self.head_dim), prefer_xformers=prefer_xformers)
                self.last_packed_stats = PackedForwardStats(
                    samples=len(latents),
                    seqlens=tuple(int(length) for length in seqlens),
                    total_tokens=int(sum(seqlens)),
                    backend=backend,
                )
                outputs = []
                cursor = 0
                for latent, length in zip(latents, seqlens):
                    outputs.append(self._tokens_to_latent(attended[cursor : cursor + length], latent))
                    cursor += length
                return outputs

            def _validate_batch(self, latents: Sequence[Any], texts: Sequence[Any]) -> None:
                if not latents:
                    raise ValueError("latents must not be empty")
                if len(latents) != len(texts):
                    raise ValueError("latents and texts must have the same length")
                for latent in latents:
                    if latent.ndim != 5:
                        raise ValueError("each latent must have shape [1, C, T, H, W]")
                    if latent.shape[0] != 1:
                        raise ValueError("packed mixed-shape forward expects one sample per latent tensor")
                    if latent.shape[1] != self.in_channels:
                        raise ValueError("latent channel count does not match model")

            def _sample_tokens(self, latent: Any, text: Any) -> Any:
                tokens = self._patchify_one(latent)
                cond = self.text_proj(text).mean(dim=1)
                return tokens + cond.reshape(1, -1)

            def _patchify_one(self, latent: Any) -> Any:
                bsz, channels, frames, height, width = latent.shape
                del bsz
                pt, ph, pw = self.temporal_patch_size, self.patch_size, self.patch_size
                pad_t = (pt - frames % pt) % pt
                pad_h = (ph - height % ph) % ph
                pad_w = (pw - width % pw) % pw
                if pad_t or pad_h or pad_w:
                    latent = torch.nn.functional.pad(latent, (0, pad_w, 0, pad_h, 0, pad_t))
                _, _, frames_padded, height_padded, width_padded = latent.shape
                grid_t = frames_padded // pt
                grid_h = height_padded // ph
                grid_w = width_padded // pw
                tokens = latent.view(1, channels, grid_t, pt, grid_h, ph, grid_w, pw)
                tokens = tokens.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous()
                tokens = tokens.view(grid_t * grid_h * grid_w, channels * pt * ph * pw)
                return self.patch_proj(tokens)

            def _attend_flat_tokens(self, tokens: Any, seqlens: Sequence[int], *, prefer_xformers: bool) -> Any:
                qkv = self.qkv(tokens).view(tokens.shape[0], 3, self.num_heads, self.head_dim)
                q, k, v = qkv.unbind(dim=1)
                attended = block_diagonal_attention(q, k, v, seqlens, prefer_xformers=prefer_xformers)
                return self.proj(attended.reshape(tokens.shape[0], self.embed_dim))

            def _tokens_to_latent(self, tokens: Any, latent: Any) -> Any:
                pred = self.head(self.norm(tokens)).mean(dim=0)
                return pred.reshape(1, self.in_channels, 1, 1, 1).expand_as(latent)

        return _PackedPatchAttentionModel()


def packed_mse_loss(outputs: Sequence[Any], targets: Sequence[Any]) -> Any:
    if len(outputs) != len(targets):
        raise ValueError("outputs and targets must have the same length")
    torch = _torch()
    losses = [torch.nn.functional.mse_loss(output.float(), target.float()) for output, target in zip(outputs, targets)]
    if not losses:
        raise ValueError("outputs must not be empty")
    return torch.stack(losses).mean()


def _torch_block_diagonal_attention(
    q: Any,
    k: Any,
    v: Any,
    seqlens: Sequence[int],
    *,
    dropout_p: float,
    softmax_scale: float | None,
) -> Any:
    torch = _torch()
    if dropout_p:
        raise ValueError("dropout_p is only supported by the xFormers backend")
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    outputs = []
    cursor = 0
    for length in seqlens:
        q_block = q[cursor : cursor + length]
        k_block = k[cursor : cursor + length]
        v_block = v[cursor : cursor + length]
        scores = torch.einsum("qhd,khd->hqk", q_block * scale, k_block)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        outputs.append(torch.einsum("hqk,khd->qhd", probs, v_block))
        cursor += length
    return torch.cat(outputs, dim=0)


def _reference_variable_length_attention(
    q: Any,
    k: Any,
    v: Any,
    q_seqlens: Sequence[int],
    kv_seqlens: Sequence[int],
    *,
    dropout_p: float,
    softmax_scale: float | None,
) -> Any:
    torch = _torch()
    if dropout_p:
        raise ValueError("dropout_p is not supported by the reference backend")
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    outputs = []
    q_cursor = 0
    kv_cursor = 0
    for q_length, kv_length in zip(q_seqlens, kv_seqlens):
        q_block = q[q_cursor : q_cursor + q_length]
        k_block = k[kv_cursor : kv_cursor + kv_length]
        v_block = v[kv_cursor : kv_cursor + kv_length]
        q_batch = q_block.permute(1, 0, 2).unsqueeze(0) * scale
        k_batch = k_block.permute(1, 0, 2).unsqueeze(0)
        v_batch = v_block.permute(1, 0, 2).unsqueeze(0)
        scores = q_batch @ k_batch.transpose(-2, -1)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        outputs.append((probs @ v_batch).squeeze(0).permute(1, 0, 2))
        q_cursor += q_length
        kv_cursor += kv_length
    return torch.cat(outputs, dim=0)


def _npu_variable_length_attention(
    q: Any,
    k: Any,
    v: Any,
    q_seqlens: Sequence[int],
    kv_seqlens: Sequence[int],
    *,
    dropout_p: float,
    softmax_scale: float | None,
) -> Any:
    try:
        import torch_npu
    except ImportError as exc:
        raise RuntimeError("NPU TND attention requires torch_npu") from exc
    keep_prob = 1.0 - float(dropout_p)
    if not 0.0 < keep_prob <= 1.0:
        raise ValueError("dropout_p must be in [0, 1) for NPU TND attention")
    scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
    output, *_ = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.shape[1],
        "TND",
        scale=scale,
        keep_prob=keep_prob,
        actual_seq_qlen=_cumulative_lengths(q_seqlens),
        actual_seq_kvlen=_cumulative_lengths(kv_seqlens),
    )
    return output


def _xformers_variable_length_attention(
    q: Any,
    k: Any,
    v: Any,
    q_seqlens: Sequence[int],
    kv_seqlens: Sequence[int],
    *,
    dropout_p: float,
    softmax_scale: float | None,
) -> Any:
    try:
        import xformers.ops
    except ImportError as exc:
        raise RuntimeError("CUDA variable-length attention requires xformers") from exc
    if not 0.0 <= dropout_p < 1.0:
        raise ValueError("dropout_p must be in [0, 1) for xFormers attention")
    attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens(
        list(q_seqlens), list(kv_seqlens)
    )
    kwargs: dict[str, Any] = {"attn_bias": attn_bias, "p": dropout_p}
    if softmax_scale is not None:
        kwargs["scale"] = softmax_scale
    output = xformers.ops.memory_efficient_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), **kwargs
    )
    return output.squeeze(0)


def _resolve_variable_length_attention_backend(q: Any, backend: str) -> str:
    allowed = {"auto", "reference", "npu_tnd", "cuda_xformers"}
    if backend not in allowed:
        raise ValueError(f"backend must be one of {sorted(allowed)}")
    if backend != "auto":
        return backend
    device = getattr(q, "device", None)
    device_type = getattr(device, "type", None)
    if device_type == "npu":
        return "npu_tnd"
    if device_type == "cuda":
        return "cuda_xformers"
    return "reference"


def _validate_variable_length_inputs(
    q: Any,
    k: Any,
    v: Any,
    q_seqlens: Sequence[int],
    kv_seqlens: Sequence[int],
) -> None:
    if not q_seqlens or any(length <= 0 for length in q_seqlens):
        raise ValueError("q_seqlens must contain positive lengths")
    if not kv_seqlens or any(length <= 0 for length in kv_seqlens):
        raise ValueError("kv_seqlens must contain positive lengths")
    if len(q_seqlens) != len(kv_seqlens):
        raise ValueError("q_seqlens and kv_seqlens must contain the same number of sequences")
    if sum(q_seqlens) != q.shape[0]:
        raise ValueError("sum(q_seqlens) must equal the q token count")
    if sum(kv_seqlens) != k.shape[0] or k.shape != v.shape:
        raise ValueError("sum(kv_seqlens) must match identical k and v token counts")
    if q.ndim != 3 or k.ndim != 3 or q.shape[1:] != k.shape[1:]:
        raise ValueError("q, k, and v must use [tokens, heads, head_dim] layout")


def _cumulative_lengths(lengths: Sequence[int]) -> list[int]:
    result = []
    cursor = 0
    for length in lengths:
        cursor += int(length)
        result.append(cursor)
    return result


def _xformers_block_diagonal_attention(
    q: Any,
    k: Any,
    v: Any,
    seqlens: Sequence[int],
    *,
    dropout_p: float,
    softmax_scale: float | None,
) -> Any:
    import xformers.ops

    attn_bias = xformers.ops.fmha.BlockDiagonalMask.from_seqlens(list(seqlens))
    kwargs: dict[str, Any] = {"attn_bias": attn_bias, "p": dropout_p}
    if softmax_scale is not None:
        kwargs["scale"] = softmax_scale
    output = xformers.ops.memory_efficient_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), **kwargs)
    return output.squeeze(0)


def _validate_attention_inputs(q: Any, k: Any, v: Any, seqlens: Sequence[int]) -> None:
    if not seqlens:
        raise ValueError("seqlens must not be empty")
    if any(length <= 0 for length in seqlens):
        raise ValueError("all sequence lengths must be positive")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have identical shapes")
    if len(q.shape) != 3:
        raise ValueError("q, k, and v must have shape [total_tokens, heads, head_dim]")
    if sum(seqlens) != q.shape[0]:
        raise ValueError("sum(seqlens) must equal total token count")


def _can_use_xformers(q: Any) -> bool:
    if not getattr(q, "is_cuda", False):
        return False
    try:
        import xformers.ops  # noqa: F401
    except Exception:
        return False
    return True


def _torch() -> Any:
    import torch

    return torch
