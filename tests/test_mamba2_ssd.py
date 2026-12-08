import math
import unittest

import torch
import torch.nn.functional as F

from voiceprint.mamba2_ssd import (
    BiMamba2Layer,
    Mamba2Core,
    has_mamba_cuda_kernels,
    ssd_chunked_pytorch,
)


def _naive_recurrent_ssm(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference O(T) step-by-step SSM recurrence in fp64 for exact parity checks.

    Shapes:
      x:  (batch, seqlen, nheads, headdim)
      dt: (batch, seqlen, nheads)
      A:  (nheads,)  -- negative decay rate per head
      B:  (batch, seqlen, ngroups, dstate)
      C:  (batch, seqlen, ngroups, dstate)
      D:  (nheads,) or None
    """
    batch, seqlen, nheads, headdim = x.shape
    ngroups = B.shape[2]
    dstate = B.shape[3]
    heads_per_group = nheads // ngroups

    x64 = x.double()
    dt64 = dt.double()
    A64 = A.double()
    B64 = B.double().repeat_interleave(heads_per_group, dim=2)
    C64 = C.double().repeat_interleave(heads_per_group, dim=2)
    D64 = D.double() if D is not None else None

    state = torch.zeros(batch, nheads, headdim, dstate, dtype=torch.float64, device=x.device)
    outs = []
    for t in range(seqlen):
        dA = torch.exp(dt64[:, t, :] * A64[None, :])[:, :, None, None]
        # dB * x: (batch, nheads, headdim, dstate)
        dBx = (dt64[:, t, :, None, None] * x64[:, t, :, :, None]) * B64[:, t, :, None, :]
        state = dA * state + dBx
        y_t = torch.einsum('bhpn,bhn->bhp', state, C64[:, t, :, :])
        if D64 is not None:
            y_t = y_t + D64[None, :, None] * x64[:, t, :, :]
        outs.append(y_t)
    return torch.stack(outs, dim=1).to(x.dtype)


class TestMamba2SSD(unittest.TestCase):
    def test_ssd_chunked_matches_naive_recurrent_ssm(self):
        torch.manual_seed(42)
        batch, nheads, headdim, ngroups, dstate = 2, 8, 16, 1, 32
        for seqlen in (17, 64, 100, 151):
            with self.subTest(seqlen=seqlen):
                x = torch.randn(batch, seqlen, nheads, headdim) * 0.3
                dt = F.softplus(torch.randn(batch, seqlen, nheads) - 1.0)
                A = -torch.exp(torch.randn(nheads) * 0.5)
                B = torch.randn(batch, seqlen, ngroups, dstate) * 0.2
                C = torch.randn(batch, seqlen, ngroups, dstate) * 0.2
                D = torch.randn(nheads) * 0.5

                ref = _naive_recurrent_ssm(x, dt, A, B, C, D=D)
                out = ssd_chunked_pytorch(x, dt, A, B, C, chunk_size=64, D=D)
                self.assertEqual(out.shape, ref.shape)
                max_err = float((out - ref).abs().max())
                self.assertLess(max_err, 1e-4, f'seqlen={seqlen} max_err={max_err}')

    def test_bimamba2_variable_lengths_and_backward_no_pad_leak(self):
        torch.manual_seed(7)
        layer = BiMamba2Layer(d_model=128, d_state=32, d_conv=4, headdim=32, chunk_size=64)
        for seqlen in (26, 50, 75, 101, 151):
            with self.subTest(seqlen=seqlen):
                x = torch.randn(2, seqlen, 128, requires_grad=True)
                y = layer(x, force_pytorch=True)
                self.assertEqual(y.shape, (2, seqlen, 128))
                self.assertTrue(torch.isfinite(y).all())
                loss = y.square().mean()
                loss.backward()
                self.assertIsNotNone(x.grad)
                self.assertTrue(torch.isfinite(x.grad).all())
                for name, p in layer.named_parameters():
                    self.assertIsNotNone(p.grad, f'missing grad for {name}')
                    self.assertTrue(torch.isfinite(p.grad).all(), f'non-finite grad for {name}')
                layer.zero_grad(set_to_none=True)

        # Symmetry test: identical fwd & bwd weights -> flipping input flips output exactly
        # (proves right-padding for chunk alignment never pollutes backward valid frames).
        sym = BiMamba2Layer(d_model=64, d_state=16, d_conv=4, headdim=16, chunk_size=64).eval()
        sym.bwd.load_state_dict(sym.fwd.state_dict())
        with torch.no_grad():
            half = sym.out_proj.weight.shape[1] // 2
            sym.out_proj.weight[:, half:].copy_(sym.out_proj.weight[:, :half])
            x_odd = torch.randn(2, 75, 64)
            y1 = sym(x_odd, force_pytorch=True)
            y2 = sym(torch.flip(x_odd, dims=[1]), force_pytorch=True)
            diff = float((y1 - torch.flip(y2, dims=[1])).abs().max())
            self.assertLess(diff, 1e-5, f'backward pad leak detected: diff={diff}')

    def test_cuda_triton_parity_if_available(self):
        if not (torch.cuda.is_available() and has_mamba_cuda_kernels()):
            self.skipTest('CUDA + mamba_ssm Triton kernels not available on this host')
        torch.manual_seed(123)
        layer = BiMamba2Layer(d_model=512, d_state=64, d_conv=4, headdim=64, chunk_size=64).cuda().eval()
        for seqlen in (26, 64, 151):
            with self.subTest(seqlen=seqlen), torch.no_grad():
                x = torch.randn(2, seqlen, 512, device='cuda', dtype=torch.float32)
                y_cuda = layer(x, force_pytorch=False)
                y_pt = layer(x, force_pytorch=True)
                max_err = float((y_cuda - y_pt).abs().max())
                cos = float(F.cosine_similarity(y_cuda.flatten(1), y_pt.flatten(1), dim=-1).min())
                self.assertLess(max_err, 1e-3, f'seqlen={seqlen} max_err={max_err}')
                self.assertGreater(cos, 0.9999, f'seqlen={seqlen} cos={cos}')


if __name__ == '__main__':
    unittest.main()
