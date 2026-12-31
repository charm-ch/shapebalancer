import unittest

import torch

from shape_balancer.open_sora_packing import (
    PackedPatchAttentionModel,
    block_diagonal_attention,
    packed_mse_loss,
)


class OpenSoraPackingTest(unittest.TestCase):
    def test_block_diagonal_attention_matches_per_sample_attention(self):
        torch.manual_seed(11)
        seqlens = [3, 5, 2]
        total = sum(seqlens)
        heads = 2
        dim = 4
        q = torch.randn(total, heads, dim)
        k = torch.randn(total, heads, dim)
        v = torch.randn(total, heads, dim)

        packed = block_diagonal_attention(q, k, v, seqlens, prefer_xformers=False)

        expected = []
        cursor = 0
        scale = dim**-0.5
        for length in seqlens:
            q_block = q[cursor : cursor + length]
            k_block = k[cursor : cursor + length]
            v_block = v[cursor : cursor + length]
            scores = torch.einsum("qhd,khd->hqk", q_block, k_block) * scale
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            expected.append(torch.einsum("hqk,khd->qhd", probs, v_block))
            cursor += length

        self.assertTrue(torch.allclose(packed, torch.cat(expected, dim=0), atol=1e-6, rtol=1e-6))

    def test_packed_model_matches_unpacked_model_for_mixed_shapes(self):
        torch.manual_seed(23)
        model = PackedPatchAttentionModel(
            in_channels=4,
            embed_dim=16,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=1,
            text_dim=8,
        )
        latents = [
            torch.randn(1, 4, 2, 4, 4),
            torch.randn(1, 4, 3, 4, 6),
        ]
        texts = [
            torch.randn(1, 5, 8),
            torch.randn(1, 7, 8),
        ]

        packed_outputs = model.forward_packed(latents, texts, prefer_xformers=False)
        unpacked_outputs = model.forward_unpacked(latents, texts)

        self.assertEqual([tuple(item.shape) for item in packed_outputs], [tuple(item.shape) for item in latents])
        for packed, unpacked in zip(packed_outputs, unpacked_outputs):
            self.assertTrue(torch.allclose(packed, unpacked, atol=1e-6, rtol=1e-6))

    def test_packed_loss_accepts_variable_shapes(self):
        outputs = [torch.ones(1, 4, 1, 2, 2), torch.zeros(1, 4, 2, 2, 2)]
        targets = [torch.zeros_like(outputs[0]), torch.ones_like(outputs[1])]

        loss = packed_mse_loss(outputs, targets)

        self.assertAlmostEqual(float(loss), 1.0)


if __name__ == "__main__":
    unittest.main()
