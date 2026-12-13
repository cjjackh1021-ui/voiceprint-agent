from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
import torch

from meeting.asr import flags_for, normalize, pairs, recognizers
from meeting.audio import BLOCK, RATE, Gap, Ring, demo_blocks, wav_blocks
from meeting.engine import Engine
from meeting.evaluate import reference, score
from meeting.speakers import Speakers, UNKNOWN
from meeting.timeline import Segment, Timeline
from voiceprint.audio_quality import analyze_audio_quality, analyze_pcm_quality
from voiceprint.embed import VPNetV2Embedder, VPNET_V2_MOE_CKPT


class Model:
    def embed_pcm(self, pcm):
        peak = np.argmax(np.abs(np.fft.rfft(pcm[:RATE])))
        return np.array([1.0, 0.0, 0.0] if peak < 500 else [0.0, 1.0, 0.0])


class PcmTests(unittest.TestCase):
    def test_quality_equivalent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.wav"
            for x in (
                np.zeros(18001, np.int16),
                np.full(RATE, 32767, np.int16),
                np.arange(12345, dtype=np.int16),
            ):
                sf.write(path, x, RATE)
                self.assertEqual(analyze_audio_quality(path), analyze_pcm_quality(x))
            self.assertFalse(
                analyze_pcm_quality(np.array([np.nan])).passed_enroll_quality
            )

    @unittest.skipUnless(VPNET_V2_MOE_CKPT.exists(), "No MoE checkpoint")
    def test_file_and_batch_equivalent(self):
        before = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, before)
        torch.set_num_threads(4)
        model = VPNetV2Embedder(VPNET_V2_MOE_CKPT)
        with tempfile.TemporaryDirectory() as tmp:
            waves = [
                np.random.default_rng(i).integers(-10000, 10000, n, dtype=np.int16)
                for i, n in enumerate((5600, 16000, 24500, 85000))
            ]
            batch = model.embed_pcm_batch(waves)
            self.assertFalse(model._cache)
            for i, wav in enumerate(waves):
                path = Path(tmp) / f"{i}.wav"
                sf.write(path, wav, RATE)
                expected = model.embed_file(str(path))
                np.testing.assert_allclose(model.embed_pcm(wav), expected, atol=1e-5)
                np.testing.assert_allclose(batch[i], expected, atol=2e-5)
            self.assertEqual(model.embed_pcm_batch([]).shape, (0, 192))
            with self.assertRaises(ValueError):
                model.embed_pcm(np.array([np.inf]))

    def test_synthetic_wav_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meeting.wav"
            audio = np.concatenate(list(demo_blocks()))
            sf.write(path, audio, RATE)
            np.testing.assert_array_equal(np.concatenate(list(wav_blocks(path))), audio)
            sf.write(path, audio, 8000)
            with self.assertRaises(ValueError):
                list(wav_blocks(path))

    def test_ring_wrap(self):
        ring = Ring()
        data = np.arange(61 * RATE, dtype=np.int16)
        ring.write(data[:RATE])
        ring.write(data[RATE:])
        np.testing.assert_array_equal(ring.read(1000, 61000), data[RATE:])
        with self.assertRaises(ValueError):
            ring.read(0, 100)


class EngineTests(unittest.TestCase):
    def test_lock_frontier_and_guards(self):
        t = Timeline()
        t.update(Segment(4200, 5000, "十五万"))
        t.update(Segment(5000, 5400, "不对"))
        self.assertEqual(t.advance(7999), [])
        locked = t.advance(8000)[0]
        self.assertEqual(len(t.provisional_tail), 1)
        self.assertEqual(t.advance(8400)[0].seq_id, 2)
        with self.assertRaises(FrozenInstanceError):
            setattr(locked, "speaker", "C")
        for w in [locked, replace(locked, seq_id=0)]:
            with self.assertRaises(AssertionError):
                t.update(w)
        with self.assertRaises(TypeError):
            t.locked_segments[0] = replace(locked, text="篡改")
        t.provisional_tail[0] = locked
        with self.assertRaises(AssertionError):
            t.delta(2)

    def test_gate_centering_and_recurrence(self):
        speakers = Speakers(Model())
        x = np.concatenate(list(demo_blocks()))
        a, b = x[:40000], x[4 * RATE : 4 * RATE + 40000]
        for signal in [a[:-1], np.zeros_like(a), np.full_like(a, 32767)]:
            self.assertEqual(speakers.identify(signal), UNKNOWN)
        self.assertEqual(speakers.identify(a, True), UNKNOWN)
        self.assertFalse(speakers.centers)
        self.assertEqual([speakers.identify(x) for x in (a, b, a)], ["A", "B", "A"])
        mean = speakers.mean
        self.assertGreater(mean[1], 0)
        self.assertEqual(speakers.identify(a[:6400]), UNKNOWN)
        speakers.clear()
        self.assertFalse(speakers.centers)
        self.assertFalse(mean.any())

    def test_itn_and_three_triggers(self):
        self.assertEqual(
            normalize("恩踢恩 二点一 G 赫兹，三分贝，百分之十五", {"恩踢恩": "NTN"}),
            "NTN 2.1 GHz，3 dB，15%",
        )
        self.assertEqual(pairs("一百零二万元，五十万"), ["1020000元", "500000"])
        for a, b, overlap, low in [
            ("3 dB", "3 dB", True, False),
            ("3元", "3元", False, True),
            ("2 MHz", "2 GHz", False, False),
            ("十五万", "五十万", False, False),
        ]:
            self.assertIn("数字存疑", flags_for(a, b, overlap, low))
        self.assertEqual(flags_for("三分贝", "3 dB"), ())
        self.assertEqual(flags_for("不对", "不对", True, True), ("重叠",))

    def test_turns_gap_and_monologue(self):
        e = Engine(Model(), *recognizers(True), paced=False)
        self.addCleanup(e.close)
        for x in demo_blocks():
            e.feed(x)
        e.feed(Gap(2 * BLOCK))
        for _ in range(150):
            e.feed(next(demo_blocks()))
        e.finish()
        rows = e.timeline.locked_segments
        self.assertEqual(
            [w.speaker for w in rows[:11]],
            ["A"] * 3 + [UNKNOWN] + ["B"] * 3 + ["A"] * 3 + [UNKNOWN],
        )
        self.assertEqual(rows[3].text, "不对")
        self.assertIn("重叠", rows[10].flags)
        self.assertEqual(rows[11].text, "[采集缺口]")
        self.assertEqual(rows[11].end_ms - rows[11].start_ms, 200)
        self.assertEqual(len({w.turn for w in rows[12:]}), 3)
        self.assertFalse(e.speakers.centers)

    def test_missing_models_explicit(self):
        with self.assertRaisesRegex(RuntimeError, "requirements-meeting"):
            recognizers(False)


class EvaluationTests(unittest.TestCase):
    def test_pairing_duration_missing_and_cer(self):
        refs = [
            dict(start_ms=a, end_ms=b, speaker=s, text=t)
            for a, b, s, t in [
                (0, 2100, "甲", "测试。"),
                (2100, 6100, "乙", "上行2 GHz"),
                (6100, 8500, "乙", "缺少"),
            ]
        ]
        rows = [
            dict(
                r,
                speaker="A",
                flags=[],
                first_render_wall_ms=r["end_ms"] + 100,
                locked_wall_ms=r["end_ms"] + 3000,
            )
            for r in refs[:2]
        ]
        rows[0]["text"] = "测，试"
        rows[1]["text"] = "上行2 MHz"
        result = score(refs, dict(started=0, rows=rows, browser=True))
        self.assertEqual(result["pairing"], {"A": "乙"})
        self.assertEqual(result["attribution"]["wrong"]["n"], 1)
        self.assertEqual(result["attribution"]["missing"]["n"], 1)
        self.assertEqual(result["pair_error"]["rate"], 1)
        self.assertEqual(result["cer"]["n"], 3)
        self.assertEqual(result["first_render_ms"]["p95"], 100)
        self.assertEqual(result["locked_ms"]["p50"], 3000)
        self.assertEqual(result["unrendered"]["n"], 1)

    def test_textgrid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.TextGrid"
            path.write_text(
                'item [1]: name = "A" intervals [1]: xmin = 0 xmax = 2.4 text = "好" '
                'item [2]: name = "B" intervals [1]: xmin = 1 xmax = 3 text = "行"',
                encoding="utf-8",
            )
            refs = reference(path)
            self.assertEqual([r["end_ms"] for r in refs], [2400, 3000])
            self.assertTrue(all(r["overlap"] for r in refs))
