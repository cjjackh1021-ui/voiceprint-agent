import ctypes
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from voiceprint.audio import file_digest
from voiceprint.embed import (
    VPNET_V2_CKPT,
    VPNET_V2_MOE_CKPT,
    VPNetV2Embedder,
    load_embedder,
)
from voiceprint.features import SR
from voiceprint.scoring import PROFILES
from voiceprint.vpnet_v2 import VPNetV2, upcycle_dense_to_moe
from voice_eval.audit import run_all as audit_run_all
from voice_eval.dims._sandbox import ephemeral_sandbox_dpapi_if_needed


def _write_sine_wav(path: Path, seconds: float, freq: float = 220.0) -> Path:
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float32) / SR
    wav = (0.3 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, SR)
    return path


class TestVPNetV2Integration(unittest.TestCase):
    def test_vpnet_v2_embedder_fp16_weights_only_cpu_and_short_long_audio(self):
        torch.manual_seed(5)
        small_cfg = dict(
            n_mels=80,
            emb=192,
            d_model=64,
            c2d=(8, 16, 16, 32),
            pool_strides=(2, 2, 4, 4),
            mixer='bimamba2',
            ffn_hidden=128,
            d_state=16,
            headdim=32,
            chunk_size=64,
        )
        dense = VPNetV2(**small_cfg).eval()
        moe = upcycle_dense_to_moe(dense, moe_stages=(1, 2, 3), num_routed_experts=4, top_k=2, seed=0).eval()

        with tempfile.TemporaryDirectory(prefix='vpv2_int_') as tmp:
            tmp_dir = Path(tmp)
            short_wav = _write_sine_wav(tmp_dir / 'short_1_2s.wav', 1.2, 210.0)
            long_wav = _write_sine_wav(tmp_dir / 'long_7_0s.wav', 7.0, 210.0)

            for name, net in (('vpnet_v2', dense), ('vpnet_v2_moe', moe)):
                ckpt = tmp_dir / f'{name}.pt'
                fp16_sd = {
                    k: (v.half() if torch.is_floating_point(v) else v)
                    for k, v in net.state_dict().items()
                }
                torch.save(
                    {
                        'arch': 'vpnet_v2',
                        'config': net.config_dict(),
                        'dtype': 'fp16',
                        'model': fp16_sd,
                    },
                    ckpt,
                )
                embedder = VPNetV2Embedder(ckpt, name=name)
                self.assertEqual(embedder.name, name)
                self.assertEqual(embedder.dim, 192)
                self.assertEqual(embedder.model_id, file_digest(str(ckpt)))

                for wav_path in (short_wav, long_wav):
                    vec = embedder.embed_file(str(wav_path))
                    self.assertEqual(vec.shape, (192,))
                    self.assertEqual(vec.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(vec)))
                    self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_load_embedder_missing_v2_checkpoint_raises_clear_error(self):
        self.assertIn('vpnet_v2', PROFILES)
        self.assertIn('vpnet_v2_moe', PROFILES)
        if not VPNET_V2_CKPT.exists():
            with self.assertRaises(FileNotFoundError):
                load_embedder('vpnet_v2')
        if not VPNET_V2_MOE_CKPT.exists():
            with self.assertRaises(FileNotFoundError):
                load_embedder('vpnet_v2_moe')
        v1 = load_embedder('vpnet')
        self.assertEqual(v1.name, 'vpnet')

    def test_dpapi_sandbox_restores_on_exception_and_audit_passes(self):
        import voiceprint.security as sec_mod
        import voiceprint.store as store_mod

        orig_sec_p = sec_mod.dpapi_protect
        orig_sec_u = sec_mod.dpapi_unprotect
        orig_st_p = store_mod.dpapi_protect
        orig_st_u = store_mod.dpapi_unprotect

        with self.assertRaises(RuntimeError):
            with ephemeral_sandbox_dpapi_if_needed():
                if sys.platform != 'win32' and not hasattr(ctypes, 'windll'):
                    self.assertIsNot(sec_mod.dpapi_protect, orig_sec_p)
                raise RuntimeError('intentional failure inside sandbox')

        self.assertIs(sec_mod.dpapi_protect, orig_sec_p)
        self.assertIs(sec_mod.dpapi_unprotect, orig_sec_u)
        self.assertIs(store_mod.dpapi_protect, orig_st_p)
        self.assertIs(store_mod.dpapi_unprotect, orig_st_u)

        res = audit_run_all()
        self.assertTrue(res['ok'], f'audit failed: {res["errors"]}')

    def test_cli_and_eval_argparsers_accept_v2_embedders(self):
        # Verify CLI help / parser registration without spawning heavy workloads
        for mod, extra in (
            ('agent.cli', ['--help']),
            ('agent.mcp_server', ['--help']),
            ('voice_eval', ['run', '--help']),
            ('voice_eval', ['sim-bench', '--help']),
            ('voice_eval.isolated_worker', ['--help']),
            ('voice_eval.tune', ['--help']),
        ):
            proc = subprocess.run(
                [sys.executable, '-m', mod, *extra],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('vpnet_v2', proc.stdout, f'missing vpnet_v2 in {mod} {extra}')
            self.assertIn('vpnet_v2_moe', proc.stdout, f'missing vpnet_v2_moe in {mod} {extra}')


if __name__ == '__main__':
    unittest.main()
