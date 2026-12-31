from types import SimpleNamespace

import torch

from integrations.opensora.e3_packed_stdit import PackedSTDiT3Adapter


def test_adapter_accepts_mixed_spatial_patch_grids():
    adapter = PackedSTDiT3Adapter.__new__(PackedSTDiT3Adapter)
    states = [
        SimpleNamespace(grid=(4, 24, 42)),
        SimpleNamespace(grid=(4, 20, 48)),
    ]
    layout = SimpleNamespace(grids=((4, 24, 42), (4, 20, 48)))

    adapter._validate_layout(states, layout)


class RecordingLinear(torch.nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=False)
        self.input_lengths = []

    def forward(self, value):
        self.input_lengths.append(int(value.shape[0]))
        return super().forward(value)


def test_self_attention_keeps_qkv_and_projection_sequence_local():
    adapter = PackedSTDiT3Adapter.__new__(PackedSTDiT3Adapter)
    adapter.attention_backend = "reference"
    adapter._attention_calls = []
    attention = SimpleNamespace(
        num_heads=2,
        head_dim=2,
        qkv=RecordingLinear(4, 12),
        q_norm=torch.nn.Identity(),
        k_norm=torch.nn.Identity(),
        proj=RecordingLinear(4, 4),
        proj_drop=torch.nn.Identity(),
    )

    adapter._self_attention(
        attention,
        [torch.randn(2, 4), torch.randn(3, 4)],
        (2, 3),
        kind="spatial",
        apply_rope=False,
    )

    assert attention.qkv.input_lengths == [2, 3]
    assert attention.proj.input_lengths == [2, 3]


def test_cross_attention_keeps_query_key_value_and_projection_sample_local():
    adapter = PackedSTDiT3Adapter.__new__(PackedSTDiT3Adapter)
    adapter.attention_backend = "reference"
    adapter._attention_calls = []
    attention = SimpleNamespace(
        num_heads=2,
        head_dim=2,
        q_linear=RecordingLinear(4, 4),
        kv_linear=RecordingLinear(4, 8),
        proj=RecordingLinear(4, 4),
        proj_drop=torch.nn.Identity(),
    )

    adapter._cross_attention(
        attention,
        [torch.randn(2, 4), torch.randn(3, 4)],
        [torch.randn(4, 4), torch.randn(5, 4)],
    )

    assert attention.q_linear.input_lengths == [2, 3]
    assert attention.kv_linear.input_lengths == [4, 5]
    assert attention.proj.input_lengths == [2, 3]
