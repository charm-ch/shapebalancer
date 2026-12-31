import unittest
import torch

from integrations.opensora.run_e3_packing_smoke import _full_gradient_scales
from shape_balancer.open_sora_packing import PackedPatchAttentionModel


class VideoGradientParityTest(unittest.TestCase):
    def _run_parity(self, dtype: torch.dtype) -> tuple[float, float]:
        torch.manual_seed(2027)
        base = PackedPatchAttentionModel(
            in_channels=4, embed_dim=16, num_heads=4, patch_size=2, temporal_patch_size=1, text_dim=8
        ).to(dtype)
        shapes = [
            (1, 4, 1, 4, 4), (1, 4, 2, 4, 6), (1, 4, 3, 4, 4), (1, 4, 1, 6, 4),
            (1, 4, 2, 4, 4), (1, 4, 3, 4, 6), (1, 4, 1, 4, 6), (1, 4, 2, 6, 4),
        ] * 2
        latents = [torch.randn(s, dtype=dtype) for s in shapes]
        texts = [torch.randn(1, 4 + (i % 4), 8, dtype=dtype) for i in range(16)]
        targets = [torch.randn_like(x) for x in latents]

        m_ref = PackedPatchAttentionModel(
            in_channels=4, embed_dim=16, num_heads=4, patch_size=2, temporal_patch_size=1, text_dim=8
        ).to(dtype)
        m_ref.load_state_dict(base.state_dict())
        m_ref.zero_grad()
        for x_i, t_i, y_i in zip(latents, texts, targets):
            out = m_ref.forward_unpacked([x_i], [t_i])[0]
            (torch.nn.functional.mse_loss(out.float(), y_i.float()) / 16.0).backward()
        g_ref = torch.cat([p.grad.detach().float().reshape(-1) for p in m_ref.parameters()])

        # Uneven 8-rank packs including multi-pack ranks and an empty rank
        rank_packs = [[[0, 1, 2], [3, 4]], [], [[5, 6], [7]], [[8, 9]], [[10]], [[11, 12]], [[13, 14]], [[15]]]
        m_pk = PackedPatchAttentionModel(
            in_channels=4, embed_dim=16, num_heads=4, patch_size=2, temporal_patch_size=1, text_dim=8
        ).to(dtype)
        m_pk.load_state_dict(base.state_dict())
        _, seq_scale = _full_gradient_scales(local_samples=1, global_samples=16, world_size=8)
        accum = [torch.zeros_like(p, dtype=dtype) for p in m_pk.parameters()]
        for packs in rank_packs:
            m_pk.zero_grad()
            for pk in packs:
                outs = m_pk.forward_packed([latents[i] for i in pk], [texts[i] for i in pk], prefer_xformers=False)
                loss = torch.stack([torch.nn.functional.mse_loss(o.float(), targets[i].float()) for o, i in zip(outs, pk)]).mean()
                (loss * (seq_scale * len(pk))).backward()
            for idx, p in enumerate(m_pk.parameters()):
                if p.grad is not None:
                    accum[idx] += p.grad.detach()
        g_pk = torch.cat([(g / 8.0).detach().float().reshape(-1) for g in accum])
        rel_err = float((g_ref - g_pk).norm().item() / max(1e-12, g_ref.norm().item()))
        max_abs = float((g_ref - g_pk).abs().max().item())
        return rel_err, max_abs

    def test_video_16sample_gradient_parity_fp64_fp32_bf16(self):
        rel64, abs64 = self._run_parity(torch.float64)
        rel32, _ = self._run_parity(torch.float32)
        rel16, _ = self._run_parity(torch.bfloat16)
        self.assertLessEqual(abs64, 1e-12)
        self.assertLessEqual(rel64, 1e-12)
        self.assertLessEqual(rel32, 1e-5)
        self.assertLessEqual(rel16, 2e-2)


if __name__ == "__main__":
    unittest.main()
