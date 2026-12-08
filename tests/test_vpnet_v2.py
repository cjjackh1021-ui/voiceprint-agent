import unittest

import torch
import torch.nn.functional as F

from voiceprint.vpnet_v2 import (
    ConvNeXt1DBlock,
    Res2AFF2DBlock,
    SharedRoutedMoE,
    SubCenterAAMSoftmax,
    VPNET_V2_DEFAULT_CONFIG,
    VPNetV2,
    upcycle_dense_to_moe,
)


class TestVPNetV2(unittest.TestCase):
    def test_parameter_budgets_across_variants(self):
        dense = VPNetV2(**VPNET_V2_DEFAULT_CONFIG)
        convnext_cfg = {**VPNET_V2_DEFAULT_CONFIG, 'mixer': 'convnext'}
        convnext = VPNetV2(**convnext_cfg)
        moe = upcycle_dense_to_moe(dense, moe_stages=(1, 2, 3), num_routed_experts=6, top_k=2, noise_std=1e-3, seed=0)

        p_dense = dense.count_parameters()
        p_conv = convnext.count_parameters()
        p_moe = moe.count_parameters()

        self.assertGreaterEqual(p_dense['total'], 15_000_000)
        self.assertLessEqual(p_dense['total'], 20_500_000)
        self.assertEqual(p_dense['total'], p_dense['active'])

        self.assertGreaterEqual(p_conv['total'], 15_000_000)
        self.assertLessEqual(p_conv['total'], 20_500_000)

        self.assertGreaterEqual(p_moe['total'], 28_000_000)
        self.assertLessEqual(p_moe['total'], 36_000_000)
        self.assertLess(p_moe['active'], 22_000_000)

    def test_variable_length_forward_and_l2_norm(self):
        torch.manual_seed(11)
        # Compact config for fast CPU multi-length forward verification
        small_cfg = dict(
            n_mels=80,
            emb=192,
            d_model=128,
            c2d=(16, 24, 32, 48),
            pool_strides=(2, 2, 4, 4),
            mixer='bimamba2',
            ffn_hidden=256,
            d_state=16,
            headdim=32,
            chunk_size=64,
        )
        dense = VPNetV2(**small_cfg).eval()
        conv = VPNetV2(**{**small_cfg, 'mixer': 'convnext'}).eval()
        moe = upcycle_dense_to_moe(dense, moe_stages=(1, 2, 3), num_routed_experts=6, top_k=2, noise_std=1e-3, seed=1).eval()

        for name, net in (('dense', dense), ('convnext', conv), ('moe', moe)):
            for frames in (101, 151, 301, 501):
                with self.subTest(model=name, frames=frames), torch.no_grad():
                    x = torch.randn(2, 80, frames)
                    emb, aux = net(x, return_aux=True)
                    self.assertEqual(emb.shape, (2, 192))
                    self.assertTrue(torch.isfinite(emb).all())
                    norms = emb.norm(dim=-1)
                    self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))
                    self.assertTrue(torch.isfinite(aux['lb_loss']))
                    self.assertTrue(torch.isfinite(aux['z_loss']))
                    if name == 'moe':
                        frac = aux['expert_fraction']
                        self.assertEqual(frac.shape[-1], 6)
                        self.assertTrue(torch.allclose(frac.sum(dim=-1), torch.ones_like(frac.sum(dim=-1)), atol=1e-5))

    def test_upcycle_dense_to_moe_function_preserving(self):
        torch.manual_seed(23)
        small_cfg = dict(
            n_mels=80,
            emb=192,
            d_model=128,
            c2d=(16, 24, 32, 48),
            pool_strides=(2, 2, 4, 4),
            mixer='bimamba2',
            ffn_hidden=256,
            d_state=16,
            headdim=32,
            chunk_size=64,
        )
        dense = VPNetV2(**small_cfg).eval()
        x = torch.randn(2, 80, 151)

        moe_exact = upcycle_dense_to_moe(
            dense, moe_stages=(1, 2, 3), num_routed_experts=6, top_k=2, noise_std=0.0, seed=0
        ).eval()
        moe_noisy = upcycle_dense_to_moe(
            dense, moe_stages=(1, 2, 3), num_routed_experts=6, top_k=2, noise_std=1e-3, seed=42
        ).eval()

        with torch.no_grad():
            y_dense = dense(x)
            y_exact = moe_exact(x)
            y_noisy = moe_noisy(x)

        cos_exact = float(F.cosine_similarity(y_dense, y_exact, dim=-1).min())
        err_exact = float((y_dense - y_exact).abs().max())
        self.assertGreater(cos_exact, 0.9999, f'cos_exact={cos_exact}')
        self.assertLess(err_exact, 1e-4, f'err_exact={err_exact}')

        cos_noisy = float(F.cosine_similarity(y_dense, y_noisy, dim=-1).min())
        err_noisy = float((y_dense - y_noisy).abs().max())
        self.assertGreater(cos_noisy, 0.999, f'cos_noisy={cos_noisy}')
        self.assertLess(err_noisy, 1e-2, f'err_noisy={err_noisy}')

        # Verify routed experts actually broke symmetry under noise_std > 0
        moe_block = moe_noisy.stages[1].ffn
        self.assertIsInstance(moe_block, SharedRoutedMoE)
        diff01 = float((moe_block.experts[0].w_down.weight - moe_block.experts[1].w_down.weight).detach().abs().max())
        self.assertGreater(diff01, 0.0)

    def test_subcenter_aam_softmax_margin_and_grad(self):
        torch.manual_seed(99)
        head = SubCenterAAMSoftmax(emb=192, n_spk=20, sub_centers=3, scale=32.0, margin=0.0)
        emb = F.normalize(torch.randn(8, 192), dim=-1).detach().requires_grad_(True)
        labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)

        loss0, cos0 = head(emb, labels)
        self.assertTrue(torch.isfinite(loss0))
        self.assertEqual(cos0.shape, (8, 20))

        head.margin = 0.2
        loss2, _ = head(emb, labels)
        head.margin = 0.45
        loss45, _ = head(emb, labels)

        self.assertGreater(float(loss2.detach()), float(loss0.detach()))
        self.assertGreater(float(loss45.detach()), float(loss2.detach()))

        loss45.backward()
        self.assertIsNotNone(emb.grad)
        self.assertTrue(torch.isfinite(emb.grad).all())
        self.assertGreater(float(emb.grad.abs().max()), 0.0)
        self.assertIsNotNone(head.weight.grad)
        self.assertTrue(torch.isfinite(head.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
