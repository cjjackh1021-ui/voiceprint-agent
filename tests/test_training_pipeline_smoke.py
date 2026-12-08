import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from training.data_prep import build_bilingual_manifests
from training.eval_cnceleb import evaluate_cnceleb_trials
from training.train_v2 import export_inference_checkpoint, train_stage
from voiceprint.embed import VPNetV2Embedder
from voiceprint.features import SR


def _make_speaker_wav(path: Path, freq: float, seconds: float = 2.5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float32) / SR
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t) + 0.05 * np.sin(2.0 * np.pi * 2.5 * freq * t)).astype(np.float32)
    sf.write(str(path), wav, SR)
    return path


class TestTrainingPipelineSmoke(unittest.TestCase):
    def test_train_dense_upcycle_lmft_and_export_roundtrip_cpu(self):
        with tempfile.TemporaryDirectory(prefix='vp_train_smoke_') as tmp:
            root = Path(tmp)
            libri = root / 'LibriSpeech'
            for s in range(6):
                for u in range(6):
                    _make_speaker_wav(
                        libri / 'train-clean-100' / f'{200 + s}' / '1' / f'{200 + s}-1-{u:04d}.wav',
                        freq=160.0 + 35.0 * s,
                        seconds=2.2,
                    )

            manifest_dir = root / 'manifests'
            build_bilingual_manifests(libri, None, manifest_dir, mini_val_speakers=2, seed=0)

            tiny_model_cfg = {
                'n_mels': 80,
                'emb': 192,
                'd_model': 64,
                'c2d': [8, 16, 16, 32],
                'pool_strides': [2, 2, 4, 4],
                'mixer': 'bimamba2',
                'ffn_hidden': 128,
                'moe_stages': [],
                'num_routed_experts': 4,
                'top_k': 2,
                'd_state': 16,
                'd_conv': 4,
                'headdim': 32,
                'chunk_size': 64,
            }

            drive_dir = root / 'drive'
            # Stage 1: Dense 1 epoch
            res1 = train_stage(
                stage='dense',
                run_name='smoke_dense',
                manifest_dir=manifest_dir,
                drive_dir=drive_dir,
                model_cfg=tiny_model_cfg,
                epochs=1,
                batch_size=4,
                seconds=1.5,
                max_utts_per_speaker=4,
                lr=1e-3,
                num_workers=0,
                amp=False,
                val_every=1,
            )
            self.assertTrue(Path(res1['latest_ckpt']).exists())
            self.assertTrue(Path(res1['best_ckpt']).exists())

            # Resume Dense for epoch 2
            res1_resume = train_stage(
                stage='dense',
                run_name='smoke_dense',
                manifest_dir=manifest_dir,
                drive_dir=drive_dir,
                model_cfg=tiny_model_cfg,
                epochs=2,
                batch_size=4,
                seconds=1.5,
                max_utts_per_speaker=4,
                lr=1e-3,
                num_workers=0,
                amp=False,
                resume=True,
                val_every=1,
            )
            self.assertEqual(res1_resume['completed_epochs'], 2)

            # Stage 2: Sparse Upcycling to MoE
            res2 = train_stage(
                stage='upcycle',
                run_name='smoke_moe',
                manifest_dir=manifest_dir,
                drive_dir=drive_dir,
                model_cfg=tiny_model_cfg,
                init_from=Path(res1_resume['best_ckpt']),
                moe_stages=(1, 2, 3),
                num_routed_experts=4,
                top_k=2,
                epochs=1,
                batch_size=4,
                seconds=1.5,
                max_utts_per_speaker=4,
                lr=3e-4,
                num_workers=0,
                amp=False,
                val_every=1,
            )
            self.assertIn('max_expert_share', res2['last_metrics'])
            self.assertGreater(res2['last_metrics']['max_expert_share'], 0.0)
            self.assertLessEqual(res2['last_metrics']['max_expert_share'], 1.0)

            # Stage 3: LMFT + Export fp16 inference checkpoint + VPNetV2Embedder load
            res3 = train_stage(
                stage='lmft',
                run_name='smoke_moe_lmft',
                manifest_dir=manifest_dir,
                drive_dir=drive_dir,
                model_cfg=tiny_model_cfg,
                init_from=Path(res2['best_ckpt']),
                epochs=1,
                batch_size=4,
                seconds=1.8,
                max_utts_per_speaker=4,
                lr=5e-5,
                margin_end=0.45,
                num_workers=0,
                amp=False,
                val_every=1,
                export_name='vpnet_v2_moe_smoke.pt',
            )
            exported = Path(res3['export_path'])
            self.assertTrue(exported.exists())

            embedder = VPNetV2Embedder(exported, name='vpnet_v2_moe')
            sample_wav = next((libri / 'train-clean-100').rglob('*.wav'))
            vec = embedder.embed_file(str(sample_wav))
            self.assertEqual(vec.shape, (192,))
            self.assertTrue(np.all(np.isfinite(vec)))

    def test_eval_cnceleb_trials_on_synthetic_pairs(self):
        with tempfile.TemporaryDirectory(prefix='vp_cn_eval_') as tmp:
            root = Path(tmp)
            eval_root = root / 'eval'
            enroll_dir = eval_root / 'enroll'
            test_dir = eval_root / 'test'
            enroll_map = eval_root / 'lists' / 'enroll.map'
            trials_path = eval_root / 'lists' / 'trials.lst'
            enroll_map.parent.mkdir(parents=True, exist_ok=True)

            # 3 synthetic speakers with distinct frequencies
            map_lines = []
            for s in range(3):
                e_wav = _make_speaker_wav(enroll_dir / f'spk{s}-enroll.wav', 180.0 + 90.0 * s, seconds=2.0)
                _make_speaker_wav(test_dir / f'spk{s}-test.wav', 180.0 + 90.0 * s, seconds=2.0)
                map_lines.append(f'spk{s} enroll/{e_wav.name}')
            enroll_map.write_text('\n'.join(map_lines) + '\n', encoding='utf-8')

            trial_lines = []
            for s in range(3):
                for t in range(3):
                    label = 1 if s == t else 0
                    trial_lines.append(f'spk{s} test/spk{t}-test.wav {label}')
            trials_path.write_text('\n'.join(trial_lines) + '\n', encoding='utf-8')

            from voice_eval.dims._sandbox import ToneEmbedder

            metrics = evaluate_cnceleb_trials(
                ToneEmbedder(),
                eval_root=eval_root,
                enroll_map_path=enroll_map,
                trials_path=trials_path,
            )
            self.assertEqual(metrics['n_trials'], 9)
            self.assertGreaterEqual(metrics['eer'], 0.0)
            self.assertLessEqual(metrics['eer'], 1.0)
            self.assertGreaterEqual(metrics['min_dcf_norm'], 0.0)
            self.assertLessEqual(metrics['min_dcf_norm'], 1.0)


if __name__ == '__main__':
    unittest.main()
