"""Local-only recognizers. All times are absolute offsets in the input stream."""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import RATE

INSTALL = (
    "真实录音需安装 .venv/bin/pip install -r requirements-meeting.txt，"
    "并指定本地 --vosk 和 --mlx 模型目录。可直接选择合成演示。"
)
DIGITS = dict(zip("零一二三四五六七八九两〇", "012345678920"))
POWERS = dict(zip("十百千万亿", (10, 100, 1000, 10000, 100000000)))
UNITS = {
    "G赫兹": "GHz",
    "吉赫兹": "GHz",
    "M赫兹": "MHz",
    "兆赫兹": "MHz",
    "千赫兹": "kHz",
    "赫兹": "Hz",
    "分贝": "dB",
    "毫秒": "ms",
    "千米": "km",
    "公斤": "kg",
    "千克": "kg",
    "公里": "km",
    "摄氏度": "°C",
    "伏特": "V",
    "瓦特": "W",
}
UNIT = "|".join(
    sorted(
        set(UNITS.values())
        | {
            "%",
            "元",
            "米",
            "秒",
            "分钟",
            "小时",
            "次",
            "个",
            "倍",
            "人",
            "Mbps",
            "Gbps",
            "MHz",
            "万元",
            "毫米",
            "m",
            "s",
        },
        key=len,
        reverse=True,
    )
)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:\s*(?:" + UNIT + r")(?![a-zA-Z]))?", re.I)
MEASURE = re.compile(r"(?<![a-zA-Z])(?:" + UNIT + r")(?![a-zA-Z])", re.I)
CN = re.compile(
    r"(百分之)?(负)?([零〇一二两三四五六七八九十百千万亿]+)(?:点([零〇一二两三四五六七八九]+))?"
)


def integer(s):
    for power in "亿万":
        if power in s:
            high, low = s.split(power, 1)
            return (integer(high) if high else 1) * POWERS[power] + integer(low)
    result = current = 0
    for char in s:
        if char in DIGITS:
            current = current * 10 + int(DIGITS[char])
        else:
            result += (current or 1) * POWERS[char]
            current = 0
    return result + current


def normalize(text, terms=None):
    def convert(match):
        percent, negative, whole, frac = match.groups()
        if (
            len(whole) == 1
            and not (percent or negative or frac)
            and whole != match.string.strip()
        ):
            rest = match.string[match.end() :].lstrip()
            if not MEASURE.match(rest) and not rest.startswith(tuple(UNITS)):
                return whole
        number = str(integer(whole))
        if frac:
            number += "." + "".join(DIGITS[x] for x in frac)
        return ("-" if negative else "") + number + ("%" if percent else "")

    for alias, canonical in sorted((terms or {}).items(), key=lambda p: -len(p[0])):
        text = re.sub(re.escape(alias), lambda _: canonical, text, flags=re.I)
    text = re.sub(r"([GM])\s+赫兹", r"\1赫兹", text, flags=re.I)
    text = CN.sub(convert, text)
    for alias, canonical in UNITS.items():
        text = re.sub(re.escape(alias), canonical, text, flags=re.I)
    return re.sub(r"(\d)\s*(GHz|MHz|kHz|Hz|dB|Mbps|Gbps)(?![a-zA-Z])", r"\1 \2", text)


def pairs(text):
    return [re.sub(r"\s+", "", m[0]) for m in NUMBER.finditer(normalize(text))]


def fields(text):
    text = normalize(text)
    return pairs(text), MEASURE.findall(text), CN.findall(text)


def flags_for(first, final, overlap=False, low=False):
    flags = ["重叠"] if overlap else []
    a, b = fields(first), fields(final)
    if (any(a) or any(b)) and (overlap or low or a != b):
        flags.append("数字存疑")
    return tuple(flags)


@dataclass(frozen=True)
class Word:
    start_ms: int
    end_ms: int
    text: str


class Streaming(Protocol):
    def feed(self, pcm: np.ndarray, start_ms: int) -> list[Word]: ...
    def finish(self) -> list[Word]: ...


class Refinement(Protocol):
    def refine(
        self, pcm: np.ndarray, start_ms: int, words: list[Word], terms: dict[str, str]
    ) -> list[Word]: ...


class ToneStream:
    vocab = {
        200: ["今天看 NTN", "上行用了二点一 G 赫兹", "预算五十万"],
        1000: ["高铁进隧道", "信噪比提高了三分贝", "请复核"],
        550: ["不对"],
        750: ["五十万元"],
    }

    def __init__(self):
        self.previous = self.elapsed = 0

    def feed(self, pcm, start_ms):
        freq = int(np.argmax(np.abs(np.fft.rfft(pcm))) * RATE / len(pcm))
        if freq != self.previous:
            self.previous, self.elapsed = freq, 0
        self.elapsed += len(pcm) // 16
        if freq in self.vocab and self.elapsed % 1000 == (400 if freq == 550 else 0):
            duration = 400 if freq == 550 else 1000
            end = start_ms + len(pcm) // 16
            return [
                Word(
                    end - duration,
                    end,
                    self.vocab[freq][
                        ((self.elapsed - 1) // 1000) % len(self.vocab[freq])
                    ],
                )
            ]
        return []

    def finish(self):
        self.previous = self.elapsed = 0
        return []


class ToneRefiner:
    def refine(self, pcm, start_ms, words, terms):
        return [
            replace(
                w, text=normalize(w.text.replace("预算五十万", "预算十五万"), terms)
            )
            for w in words
        ]


class VoskStream:
    def __init__(self, path):
        import vosk

        vosk.SetLogLevel(-1)
        self.model = vosk.Model(str(path))
        self.recognizer = None

    def _words(self, payload, key):
        return [
            Word(
                self.base + round(w["start"] * 1000),
                self.base + round(w["end"] * 1000),
                w["word"],
            )
            for w in json.loads(payload).get(key, [])
            if w["word"].strip()
        ]

    def feed(self, pcm, start_ms):
        if self.recognizer is None:
            from vosk import KaldiRecognizer

            self.base = start_ms
            self.recognizer = KaldiRecognizer(self.model, RATE)
            self.recognizer.SetWords(True)
            self.recognizer.SetPartialWords(True)
        r = self.recognizer
        if r.AcceptWaveform(pcm.tobytes()):
            return self._words(r.Result(), "result")
        return self._words(r.PartialResult(), "partial_result")

    def finish(self):
        if not self.recognizer:
            return []
        words = self._words(self.recognizer.FinalResult(), "result")
        self.recognizer = None
        return words


class MLXRefiner:
    def __init__(self, path):
        import mlx_whisper

        self.transcribe = mlx_whisper.transcribe
        self.path = str(Path(path).resolve())
        self.refine(np.zeros(RATE, np.int16), 0, [Word(0, 1000, "预热")], {})

    def refine(self, pcm, start_ms, words, terms):
        # MLX accepts a local directory. Never fall back to a remote model id.
        if not Path(self.path).is_dir():
            raise RuntimeError(INSTALL)
        result = self.transcribe(
            pcm.astype(np.float32) / 32768,
            path_or_hf_repo=self.path,
            language="zh",
            initial_prompt="，".join(terms.values()),
            word_timestamps=True,
            verbose=None,
            temperature=0.0,
        )
        # Attach decoded tokens to stable first-pass time anchors.
        pieces: dict[int, list[str]] = {}
        for segment in result["segments"]:
            for token in segment.get("words", []):
                a = start_ms + round(token["start"] * 1000)
                b = start_ms + round(token["end"] * 1000)
                weight, key = max(
                    (min(b, w.end_ms) - max(a, w.start_ms), w.start_ms) for w in words
                )
                if weight > 0:
                    pieces.setdefault(key, []).append(token["word"])
        return [
            replace(w, text=normalize("".join(pieces[w.start_ms]).strip(), terms))
            for w in words
            if w.start_ms in pieces
        ]


def recognizers(demo, vosk=None, mlx=None) -> tuple[Streaming, Refinement]:
    if demo:
        return ToneStream(), ToneRefiner()
    if not all(p and Path(p).is_dir() for p in (vosk, mlx)):
        raise RuntimeError(INSTALL)
    try:
        return VoskStream(vosk), MLXRefiner(mlx)
    except (ImportError, OSError) as exc:
        raise RuntimeError(INSTALL) from exc
