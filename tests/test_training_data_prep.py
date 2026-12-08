import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from training.data_prep import (
    BilingualSpeakerDataset,
    apply_spec_augment,
    build_bilingual_manifests,
    simulate_telephone_8khz_mulaw,
)
from voiceprint.features import SR


def _make_wav(path: Path, seconds: float = 3.5, freq: float = 200.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float32) / SR
    wav = (0.25 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), wav, SR)
    return path


class TestTrainingDataPrep(unittest.TestCase):
    def test_manifest_rejects_test_clean_and_cnceleb_eval_leakage(self):
        with tempfile.TemporaryDirectory(prefix='vp_leak_') as tmp:
            root = Path(tmp)
            # Case 1: forbidden LibriSpeech test-clean directory passed directly
            bad_libri = root / 'LibriSpeech' / 'test-clean'
            _make_wav(bad_libri / '1089' / '134686' / '1089-134686-0000.flac')
            with self.assertRaises(ValueError):
                build_bilingual_manifests(bad_libri, None, root / 'out1')

            # Case 2: forbidden CN-Celeb eval path passed
            bad_cn = root / 'CN-Celeb_flac' / 'eval'
            _make_wav(bad_cn / 'enroll' / 'id00800-enroll.flac')
            with self.assertRaises(ValueError):
                build_bilingual_manifests(None, bad_cn, root / 'out2')

            # Case 3: forbidden speaker overlap
            good_libri = root / 'LibriSpeech_ok'
            _make_wav(good_libri / 'train-clean-100' / '19' / '198' / '19-198-0000.flac')
            with self.assertRaises(ValueError):
                build_bilingual_manifests(
                    good_libri, None, root / 'out3', forbidden_speakers={'libri:19'}
                )

    def test_manifest_builds_balanced_dataset_and_3x_speed_perturb_labels(self):
        with tempfile.TemporaryDirectory(prefix='vp_bal_') as tmp:
            root = Path(tmp)
            libri = root / 'LibriSpeech'
            cn = root / 'CN-Celeb_flac'
            # Create 4 LibriSpeech speakers + 4 CN-Celeb speakers, 8 utts each
            for s in range(4):
                for u in range(8):
                    _make_wav(
                        libri / 'train-clean-100' / f'{100 + s}' / '1' / f'{100 + s}-1-{u:04d}.wav',
                        seconds=2.5,
                        freq=180.0 + 15.0 * s,
                    )
                    _make_wav(
                        cn / 'data' / f'id00{s:03d}' / f'singing-01-{u:03d}.wav',
                        seconds=2.5,
                        freq=240.0 + 15.0 * s,
                    )

            out_dir = root / 'manifests'
            info = build_bilingual_manifests(
                libri, cn, out_dir, mini_val_speakers=2, seed=0
            )
            self.assertEqual(info['n_train_speakers'], 6)
            self.assertEqual(info['n_mini_val_speakers'], 2)

            ds = BilingualSpeakerDataset(
                out_dir / 'train_manifest.jsonl',
                out_dir / 'speakers.json',
                seconds=2.0,
                max_utts_per_speaker=4,
                speed_perturb=True,
                aug_prob=0.5,
                phone_prob=0.2,
                short_crop_prob=0.0,
                seed=0,
            )
            self.assertEqual(ds.num_classes, 6 * 3)
            ds.set_epoch(0)
            self.assertEqual(len(ds), 6 * 4)

            seen_speed_buckets = set()
            for ep in range(3):
                ds.set_epoch(ep)
                for idx in range(len(ds)):
                    wav, label = ds[idx]
                    self.assertEqual(wav.shape, (int(2.0 * SR),))
                    self.assertTrue(torch.isfinite(wav).all())
                    self.assertGreaterEqual(label, 0)
                    self.assertLess(label, 18)
                    seen_speed_buckets.add(label // 6)
            self.assertEqual(seen_speed_buckets, {0, 1, 2})

    def test_telephone_8khz_mulaw_and_spec_augment(self):
        rng = np.random.default_rng(7)
        t = np.arange(SR * 2, dtype=np.float32) / SR
        wav = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        tel = simulate_telephone_8khz_mulaw(wav, sr=SR)
        self.assertEqual(tel.shape, wav.shape)
        self.assertEqual(tel.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(tel)))
        self.assertLessEqual(float(np.max(np.abs(tel))), 1.05)

        feat = torch.randn(4, 80, 200)
        aug = apply_spec_augment(feat, rng=rng, freq_masks=2, max_f=8, time_masks=2, max_t=15)
        self.assertEqual(aug.shape, feat.shape)
        self.assertTrue(torch.isfinite(aug).all())
        self.assertGreater(int((aug == 0).sum()), 0)


if __name__ == '__main__':
    unittest.main()
