"""All in-process audio uses mono signed PCM16, indexed by absolute sample."""

import threading
from typing import Protocol
from dataclasses import dataclass

import numpy as np
import soundfile as sf

RATE = 16000
BLOCK = 1600
FRAME = 320


class Ring:
    def __init__(self):
        self.data: np.ndarray = np.zeros(60 * RATE, np.int16)
        self.sample_idx = 0

    @property
    def now(self):
        return self.sample_idx // 16

    def write(self, pcm):
        self.sample_idx += len(pcm)
        tail = pcm[-len(self.data) :]
        start = (self.sample_idx - len(tail)) % len(self.data)
        n = min(len(tail), len(self.data) - start)
        self.data[start : start + n] = tail[:n]
        self.data[: len(tail) - n] = tail[n:]

    def read(self, start_ms, end_ms):
        a, b = start_ms * 16, end_ms * 16
        if not max(0, self.sample_idx - len(self.data)) <= a <= b <= self.sample_idx:
            raise ValueError("音频不在缓冲区")
        i = a % len(self.data)
        n = min(b - a, len(self.data) - i)
        return np.concatenate((self.data[i : i + n], self.data[: b - a - n]))

    def clear(self):
        self.data.fill(0)


def devices():
    try:
        import sounddevice as sd

        return {
            str(i): d["name"]
            for i, d in enumerate(sd.query_devices())
            if d["max_input_channels"] > 0
        }
    except (ImportError, OSError, RuntimeError):
        return {}


@dataclass(frozen=True)
class Gap:
    samples: int


def microphone(device, stop: threading.Event):
    """Raw PortAudio input, no voice processing or browser AGC/NS."""
    import queue
    import sounddevice as sd

    pending: queue.Queue = queue.Queue(maxsize=30)
    dropped = 0
    last_end = None

    def capture(data, frames, timing, status):
        nonlocal dropped, last_end
        adc = timing.inputBufferAdcTime
        if status.input_overflow:
            lost = round((adc - last_end) * RATE) if last_end else 0
            dropped += max(lost, BLOCK)
        last_end = adc + frames / RATE
        try:
            pending.put_nowait((dropped, np.frombuffer(data, np.int16).copy()))
            dropped = 0
        except queue.Full:
            dropped += frames

    with sd.RawInputStream(
        device=int(device),
        samplerate=RATE,
        channels=1,
        dtype="int16",
        blocksize=BLOCK,
        callback=capture,
    ) as stream:
        while not stop.is_set():
            try:
                missing, pcm = pending.get(timeout=1)
            except queue.Empty:
                if not stream.active or not stop.is_set():
                    raise OSError("采集超时")
                break
            if missing:
                yield Gap(missing)
            yield pcm


def wav_blocks(path):
    with sf.SoundFile(path) as source:
        if source.samplerate != RATE:
            raise ValueError("请使用 16 kHz WAV")
        for block in source.blocks(blocksize=BLOCK, dtype="int16", always_2d=True):
            yield block[:, 0].copy()


# Tones encode a tiny deterministic vocabulary. No ground truth is read by ASR.
def demo_blocks():
    for hz, count in [
        (200, 30),
        (0, 3),
        (550, 4),
        (0, 3),
        (1000, 30),
        (0, 3),
        (200, 30),
        (0, 3),
        (750, 10),
        (0, 50),
    ]:
        t = np.arange(BLOCK) / RATE
        wave = 6000 * np.sin(2 * np.pi * hz * t)
        if hz == 750:
            wave += 5500 * np.sin(2 * np.pi * 430 * t)
        rng = np.random.default_rng(2)
        for _ in range(count):
            signal = wave + rng.normal(0, 1200, BLOCK) if hz == 1000 else wave
            yield signal.astype(np.int16)


@dataclass(frozen=True)
class Frame:
    start_ms: int
    speech: bool
    change: bool
    overlap: float
    snr: float


class Segmentation(Protocol):
    def detect(self, pcm: np.ndarray, start_ms: int) -> list[Frame]: ...


class Detector:
    """Conservative DSP baseline. Two strong non-harmonic peaks suggest overlap."""

    def __init__(self):
        self.previous = None
        self.noise = 30.0
        self.window = np.hanning(FRAME)

    def detect(self, pcm, start_ms):
        frames = []
        for i in range(0, len(pcm), FRAME):
            x = pcm[i : i + FRAME].astype(float)
            rms = np.sqrt(np.mean(x * x))
            snr = float(20 * np.log10(max(rms, 1) / self.noise))
            speech = bool(rms > max(100, self.noise * 1.5))
            change, overlap = False, 0.0
            if speech:
                spec = np.abs(np.fft.rfft(x * self.window[: len(x)], n=FRAME))[1:81]
                spec /= max(np.linalg.norm(spec), 1.0)
                if self.previous is not None:
                    change = bool(spec @ self.previous < 0.18 and spec.max() > 0.72)
                self.previous = spec
                first = int(spec.argmax())
                spec2 = spec.copy()
                spec2[max(first - 2, 0) : first + 3] = 0
                second = int(spec2.argmax())
                lo, hi = sorted([first + 1, second + 1])
                if abs(hi / lo - round(hi / lo)) > 0.12:
                    overlap = float(spec2[second] / max(spec[first], 1e-6))
            else:
                self.noise = max(10.0, 0.95 * self.noise + 0.05 * rms)
                self.previous = None
            frames.append(Frame(start_ms + i // 16, speech, change, overlap, snr))
        return frames
