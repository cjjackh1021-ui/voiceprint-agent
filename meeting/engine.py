"""Bounded inference scheduling. Only the audio consumer mutates transcript state."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from voiceprint.audio_quality import analyze_pcm_quality

from .asr import flags_for, normalize
from .audio import Detector, Gap, Ring, Segmentation
from .speakers import Speakers, UNKNOWN
from .timeline import Segment, Timeline


@dataclass
class Turn:
    start: int
    end: int
    overlap: bool = False
    low: bool = False
    speaker: str = UNKNOWN
    checked: int = 0


class Engine:
    def __init__(self, model, stream, refiner, terms=None, detector=None, paced=True):
        self.stream, self.refiner = stream, refiner
        self.detector: Segmentation = detector or Detector()
        self.speakers = Speakers(model)
        self.ring = Ring()
        self.timeline = Timeline()
        self.terms = terms or {}
        self.paced = paced
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.turns: deque[Turn] = deque()
        self.frames: deque = deque()
        self.first: dict = {}
        self.revised: dict = {}
        self.voice_job = self.asr_job = None
        self.last_refine = -1000
        self.level = self.latency = 0.0
        self.boundary = 0

    def _observe(self, frames):
        for f in frames:
            self.frames.append(f)
            if not f.speech:
                continue
            if (
                not self.turns
                or f.change
                or f.start_ms - self.turns[-1].end >= 160
                or f.start_ms - self.turns[-1].start >= 7000
            ):
                self.turns.append(Turn(f.start_ms, f.start_ms))
            current = self.turns[-1]
            current.end = min(self.ring.now, f.start_ms + 20)
            current.overlap |= f.overlap >= 0.72
            current.low |= f.snr < 5
        while self.frames and self.frames[0].start_ms < self.ring.now - 10000:
            self.frames.popleft()
        while self.turns and self.turns[0].end < self.ring.now - 10000:
            self.turns.popleft()

    def _accept(self, words):
        for word in words:
            a, b = word.start_ms, word.end_ms
            if not (self.boundary <= a < b <= self.ring.now and word.text.strip()):
                continue
            if self.first.get(a) == word:
                continue
            for key, old in list(self.first.items()):
                if old.start_ms < b and a < old.end_ms:
                    self.first.pop(key)
                    self.revised.pop(key, None)
                    self.timeline.provisional_tail.pop(key, None)
            self.first[a] = word

    def _collect(self, wait=False):
        if self.voice_job:
            job, turn = self.voice_job
            if wait or job.done():
                turn.speaker = job.result()
                self.voice_job = None
        if self.asr_job:
            job, inputs = self.asr_job
            if wait or job.done():
                for w in job.result():
                    if (
                        self.first.get(w.start_ms) == inputs.get(w.start_ms)
                        and w.text.strip()
                    ):
                        self.revised[w.start_ms] = w.text
                self.asr_job = None

    def _schedule(self, final=False):
        now = self.ring.now
        if not self.voice_job:
            for t in self.turns:
                duration = t.end - t.start
                if t.overlap or t.low or t.checked >= 2500 or duration < 1000:
                    continue
                if duration >= 2500 or (not t.checked and self.speakers.centers):
                    t.checked = duration
                    audio = self.ring.read(t.start, t.end)
                    self.voice_job = self.pool.submit(self.speakers.identify, audio), t
                    break
        if self.first and not self.asr_job and (final or now - self.last_refine >= 500):
            start = max(self.boundary, now - 3000)
            inputs = {k: w for k, w in self.first.items() if w.end_ms > start}
            if inputs:
                self.last_refine = now
                job = self.pool.submit(
                    self.refiner.refine,
                    self.ring.read(start, now),
                    start,
                    list(inputs.values()),
                    self.terms,
                )
                self.asr_job = job, inputs

    def _fuse(self, final=False):
        for a, word in sorted(self.first.items()):
            b = word.end_ms
            turns = [t for t in self.turns if t.start < b and t.end > a]
            frames = [f for f in self.frames if a <= f.start_ms < b and f.speech]
            overlap = any(f.overlap >= 0.72 for f in frames)
            q = analyze_pcm_quality(self.ring.read(a, b))
            low = (
                q.clipping_ratio > 0
                or q.silence_ratio > 0.4
                or not frames
                or any(f.snr < 5 for f in frames)
            )
            speaker = UNKNOWN
            if len(turns) == 1 and not (low or overlap):
                speaker = turns[0].speaker
            text = self.revised.get(a, word.text)
            first = normalize(word.text, self.terms)
            flags = flags_for(first, text, overlap, low)
            self.timeline.update(
                Segment(a, b, text, speaker, flags, turns[0].start if turns else a)
            )
        added = self.timeline.advance(self.ring.now, final)
        for w in added:
            self.boundary = max(self.boundary, w.end_ms)
            self.first.pop(w.start_ms, None)
            self.revised.pop(w.start_ms, None)
        return added

    def feed(self, block):
        start = perf_counter()
        now = self.ring.now
        if isinstance(block, Gap):
            self._accept(self.stream.finish())
            self._collect(True)
            self._schedule(True)
            self._collect(True)
            added = self._fuse()
            self.ring.write(np.zeros(min(block.samples, len(self.ring.data)), np.int16))
            self.ring.sample_idx += max(0, block.samples - len(self.ring.data))
            self.timeline.update(Segment(now, self.ring.now, "[采集缺口]", turn=now))
            self.boundary = self.ring.now
            self.turns.clear()
            self.frames.clear()
            self.first.clear()
            self.revised.clear()
            return added + self.timeline.advance(self.ring.now)
        self.ring.write(block)
        self.level = float(np.sqrt(np.mean(block.astype(float) ** 2)) / 32768)
        detect = self.pool.submit(self.detector.detect, block, now)
        fast = self.pool.submit(self.stream.feed, block, now)
        self._collect()
        self._observe(detect.result())
        self._accept(fast.result())
        self._schedule()
        self._collect(not self.paced)
        added = self._fuse()
        self.latency = round((perf_counter() - start) * 1000, 1)
        return added

    def finish(self):
        try:
            self._accept(self.stream.finish())
            self._collect(True)
            self._schedule(True)
            self._collect(True)
            return self._fuse(True)
        finally:
            self.close()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.speakers.clear()
        self.turns.clear()
        self.frames.clear()
        self.voice_job = self.asr_job = None
