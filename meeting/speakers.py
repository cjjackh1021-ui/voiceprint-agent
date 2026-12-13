"""One session only. Raw centroids share a common moving coordinate system."""

import numpy as np
import torch

from voiceprint.audio_quality import analyze_pcm_quality
from voiceprint.embed import VPNetV2Embedder, VPNET_V2_MOE_CKPT

UNKNOWN = "未知"


def load_model():
    torch.set_num_threads(4)
    model = VPNetV2Embedder(VPNET_V2_MOE_CKPT, name="vpnet_v2_moe")
    model.embed_pcm(np.zeros(16000, np.int16))
    return model


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def label(index):
    name = ""
    while index >= 0:
        name = chr(65 + index % 26) + name
        index = index // 26 - 1
    return name


class Speakers:
    def __init__(self, model):
        self.model = model
        self.centers: dict[str, np.ndarray] = {}
        self.mean = None

    def identify(self, pcm, overlap=False, low=False):
        if overlap or low or len(pcm) < 16000:
            return UNKNOWN
        quality = analyze_pcm_quality(pcm)
        if (
            not quality.passed_enroll_quality
            or quality.clipping_ratio
            or quality.silence_ratio > 0.15
        ):
            return UNKNOWN
        x = unit(self.model.embed_pcm(pcm))
        if not np.isfinite(x).all() or np.linalg.norm(x) < 0.9:
            return UNKNOWN

        def score(c):
            raw = float(x @ c)
            # With only one speaker the centered centroid is degenerate.
            if len(self.centers) < 2:
                return raw
            centered = float(unit(x - self.mean) @ unit(c - self.mean))
            return 0.55 * raw + 0.45 * centered

        ranked = sorted(((score(c), k) for k, c in self.centers.items()), reverse=True)
        confidence, best = ranked[0] if ranked else (-1.0, "")
        if confidence >= 0.62 and (
            len(ranked) == 1 or confidence - ranked[1][0] > 0.12
        ):
            if quality.active_seconds < 2.5:
                return best
            self.centers[best] = unit(0.9 * self.centers[best] + 0.1 * x)
        elif quality.active_seconds >= 2.5 and confidence < 0.45:
            best = label(len(self.centers))
            self.centers[best] = x.copy()
        else:
            return UNKNOWN
        self.mean = x.copy() if self.mean is None else 0.85 * self.mean + 0.15 * x
        return best

    def clear(self):
        for c in self.centers.values():
            c.fill(0)
        self.centers.clear()
        if self.mean is not None:
            self.mean.fill(0)
            self.mean = None
