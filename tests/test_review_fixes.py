import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from training.data_prep import (
    BilingualSpeakerDataset,
    build_bilingual_manifests,
    make_variable_length_collate,
)
from training.eval_cnceleb import evaluate_cnceleb_trials
from training.train_v2 import train_stage
from voiceprint.features import SR
from voiceprint.mamba2_ssd import BiMamba2Layer


def _write_wav(path: Path, seconds: float = 2.0, freq: float = 220.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float32) / SR
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, SR)
    return path


class TestReviewFixes(unittest.TestCase):
    def test_fix1_cnceleb_excludes_eval_speakers_via_dev_lst_and_eval_lists(self):
        with tempfile.TemporaryDirectory(prefix='vp_fix1_') as tmp:
            root = Path(tmp)
            cn = root / 'cnceleb'
            # Simulate real OpenSLR 82 layout: CN-Celeb_flac/data contains BOTH dev (id00000..id00005)
            # AND eval (id00800..id00801) speakers!
            for sid in ('id00000', 'id00001', 'id00002', 'id00003', 'id00004', 'id00005', 'id00800', 'id00801'):
                for u in range(5):
                    _write_wav(cn / 'CN-Celeb_flac' / 'data' / sid / f'interview-01-{u:03d}.flac', 1.8)
            dev_lst = cn / 'CN-Celeb_flac' / 'dev' / 'dev.lst'
            dev_lst.parent.mkdir(parents=True, exist_ok=True)
            dev_lst.write_text('id00000\nid00001\nid00002\nid00003\nid00004\nid00005\n', encoding='utf-8')
            eval_lst = cn / 'CN-Celeb_flac' / 'eval' / 'lists' / 'enroll.lst'
            eval_lst.parent.mkdir(parents=True, exist_ok=True)
            eval_lst.write_text(
                'id00800-enroll enroll/id00800-enroll.flac\nid00801-enroll enroll/id00801-enroll.flac\n',
                encoding='utf-8',
            )

            out = root / 'manifests'
            info = build_bilingual_manifests(None, cn, out, mini_val_speakers=2, seed=0)
            spk_data = json.loads((out / 'speakers.json').read_text(encoding='utf-8'))
            all_used = set(spk_data['speakers']) | set(spk_data['mini_val_speakers'])
            self.assertNotIn('cn:id00800', all_used)
            self.assertNotIn('cn:id00801', all_used)
            self.assertEqual(info['n_train_speakers'] + info['n_mini_val_speakers'], 6)

    def test_fix2_mamba2_bf16_dtype_preservation_and_conv_weight_cast(self):
        layer = BiMamba2Layer(d_model=64, d_state=16, d_conv=4, headdim=16, chunk_size=64).eval()
        # Simulate CPU BF16 autocast: linear outputs bf16 while conv1d weights stay fp32
        x = torch.randn(2, 40, 64, dtype=torch.bfloat16)
        with torch.no_grad(), torch.amp.autocast(device_type='cpu', dtype=torch.bfloat16):
            y = layer(x, force_pytorch=True)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(y).all())

    def test_fix3_eval_cnceleb_reads_enroll_lst_by_default(self):
        with tempfile.TemporaryDirectory(prefix='vp_fix3_') as tmp:
            root = Path(tmp)
            eval_root = root / 'eval'
            _write_wav(eval_root / 'enroll' / 'id00800-enroll.flac', 1.8, 200.0)
            _write_wav(eval_root / 'enroll' / 'id00801-enroll.flac', 1.8, 350.0)
            _write_wav(eval_root / 'test' / 'id00800-01-001.flac', 1.8, 200.0)
            _write_wav(eval_root / 'test' / 'id00801-01-001.flac', 1.8, 350.0)
            lists = eval_root / 'lists'
            lists.mkdir(parents=True, exist_ok=True)
            # Standard OpenSLR 82 enroll.lst format (no enroll.map needed!)
            (lists / 'enroll.lst').write_text(
                'id00800-enroll enroll/id00800-enroll.flac\nid00801-enroll enroll/id00801-enroll.flac\n',
                encoding='utf-8',
            )
            (lists / 'trials.lst').write_text(
                'id00800-enroll test/id00800-01-001.wav 1\n'
                'id00800-enroll test/id00801-01-001.wav 0\n'
                'id00801-enroll test/id00801-01-001.wav 1\n'
                'id00801-enroll test/id00800-01-001.wav 0\n',
                encoding='utf-8',
            )
            from voice_eval.dims._sandbox import ToneEmbedder

            res = evaluate_cnceleb_trials(ToneEmbedder(), eval_root=eval_root)
            self.assertEqual(res['n_trials'], 4)
            self.assertEqual(res['eer'], 0.0)

    def test_fix4_and_9_best_pt_not_overwritten_on_non_val_epoch_and_has_no_optimizer(self):
        with tempfile.TemporaryDirectory(prefix='vp_fix4_') as tmp:
            root = Path(tmp)
            libri = root / 'LibriSpeech'
            for s in range(6):
                for u in range(5):
                    _write_wav(libri / 'train-clean-100' / f'{400 + s}' / '1' / f'{400 + s}-1-{u:04d}.wav', 1.8, 160.0 + 30 * s)
            m_dir = root / 'manifests'
            build_bilingual_manifests(libri, None, m_dir, mini_val_speakers=2, seed=0)
            drive = root / 'drive'
            tiny_cfg = {
                'n_mels': 80, 'emb': 192, 'd_model': 64, 'c2d': [8, 16, 16, 32],
                'pool_strides': [2, 2, 4, 4], 'mixer': 'bimamba2', 'ffn_hidden': 128,
                'moe_stages': [], 'num_routed_experts': 4, 'top_k': 2,
                'd_state': 16, 'd_conv': 4, 'headdim': 32, 'chunk_size': 64,
            }
            # Run 3 epochs with val_every=2 -> epoch 1 (idx 1) has val_eer, epoch 2 (idx 2) is last epoch so also has val_eer;
            # let's test 4 epochs with val_every=2 -> epoch 0 (no val), epoch 1 (val), epoch 2 (no val), epoch 3 (val)
            res = train_stage(
                stage='dense', run_name='fix4_run', manifest_dir=m_dir, drive_dir=drive,
                model_cfg=tiny_cfg, epochs=3, batch_size=4, seconds=1.5, max_utts_per_speaker=4,
                lr=1e-3, num_workers=0, amp=False, val_every=2,
            )
            best_ckpt = torch.load(res['best_ckpt'], map_location='cpu', weights_only=True)
            latest_ckpt = torch.load(res['latest_ckpt'], map_location='cpu', weights_only=True)
            # Fix 9: best.pt must NOT bloat Drive with optimizer state, latest.pt MUST keep it
            self.assertNotIn('optimizer', best_ckpt)
            self.assertIn('optimizer', latest_ckpt)
            # Fix 4: best.pt epoch must be one that actually had a val_eer computed (epoch 1 or 2, not overwritten blindly)
            self.assertIsNotNone(best_ckpt['metrics']['val_eer'])

    def test_fix6_collate_fn_is_picklable(self):
        collate = make_variable_length_collate(short_crop_prob=0.2, seed=7)
        blob = pickle.dumps(collate)
        restored = pickle.loads(blob)
        batch = [(torch.randn(SR * 2), 0), (torch.randn(SR * 2), 1)]
        wavs, labels = restored(batch)
        self.assertEqual(wavs.size(0), 2)
        self.assertEqual(labels.tolist(), [0, 1])

    def test_fix8_zero_epoch_cu_budget_guard_does_not_crash_on_export(self):
        with tempfile.TemporaryDirectory(prefix='vp_fix8_') as tmp:
            root = Path(tmp)
            libri = root / 'LibriSpeech'
            for s in range(6):
                for u in range(5):
                    _write_wav(libri / 'train-clean-100' / f'{500 + s}' / '1' / f'{500 + s}-1-{u:04d}.wav', 1.8, 160.0 + 30 * s)
            m_dir = root / 'manifests'
            build_bilingual_manifests(libri, None, m_dir, mini_val_speakers=2, seed=0)
            drive = root / 'drive'
            tiny_cfg = {
                'n_mels': 80, 'emb': 192, 'd_model': 64, 'c2d': [8, 16, 16, 32],
                'pool_strides': [2, 2, 4, 4], 'mixer': 'bimamba2', 'ffn_hidden': 128,
                'moe_stages': [], 'num_routed_experts': 4, 'top_k': 2,
                'd_state': 16, 'd_conv': 4, 'headdim': 32, 'chunk_size': 64,
            }
            # max_cu_budget=0.0 triggers immediate budget break on epoch 0; must return cleanly without FileNotFoundError
            res = train_stage(
                stage='dense', run_name='fix8_zero', manifest_dir=m_dir, drive_dir=drive,
                model_cfg=tiny_cfg, epochs=2, batch_size=4, seconds=1.5, max_utts_per_speaker=4,
                lr=1e-3, num_workers=0, amp=False, export_name='should_skip.pt',
                max_cu_budget=0.0, session_start_ts=0.0,
            )
            self.assertEqual(res['completed_epochs'], 0)
            self.assertIsNone(res['export_path'])

    def test_fix5_parse_best_tune_profile_enforces_fa_guard(self):
        from training.colab_pipeline import _parse_best_tune_profile

        sample = (
            'vpnet_v2 (v3): cohort 251, validation trials 40, current alpha 0.30 band 0.25\n'
            'alpha 0.15 band 0.00 auto 0.950 strict 0.950 fa 0.050 fr 0.050 review 0.000\n'
            'alpha 0.25 band 0.20 auto 0.970 strict 0.925 fa 0.000 fr 0.050 review 0.050\n'
            'alpha 0.35 band 0.20 auto 0.960 strict 0.900 fa 0.000 fr 0.050 review 0.050\n'
        )
        best = _parse_best_tune_profile(sample)
        self.assertIsNotNone(best)
        self.assertEqual(best['alpha'], 0.25)
        self.assertEqual(best['band'], 0.20)

    def test_fix7_random_segment_reader_handles_long_musan_wav(self):
        import random
        from training.data_prep import _load_random_segment_16k

        with tempfile.TemporaryDirectory(prefix='vp_fix7_') as tmp:
            long_wav = _write_wav(Path(tmp) / 'long_musan.wav', seconds=10.0, freq=300.0)
            seg = _load_random_segment_16k(str(long_wav), SR * 2, random.Random(0))
            self.assertEqual(seg.shape, (SR * 2,))
            self.assertTrue(np.all(np.isfinite(seg)))


if __name__ == '__main__':
    unittest.main()
