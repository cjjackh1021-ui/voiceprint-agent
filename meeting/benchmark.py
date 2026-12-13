"""Measure CPU MoE inference while both ASR passes and segmentation run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import platform
import resource
from time import perf_counter

import numpy as np

from .asr import Word, recognizers
from .audio import BLOCK, RATE, Detector, demo_blocks, wav_blocks
from .evaluate import quantiles
from .health import speed_limit
from .speakers import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--wav")
    p.add_argument("--vosk")
    p.add_argument("--mlx")
    args = p.parse_args()
    if args.runs < 1:
        p.error("runs > 0")
    model = load_model()
    stream, refine = recognizers(not args.wav, args.vosk, args.mlx)
    source = wav_blocks(args.wav) if args.wav else demo_blocks()
    try:
        x = np.concatenate(list(islice(source, 30)))
    finally:
        source.close()
    if len(x) < 3 * RATE:
        p.error("至少需要 3 秒音频")
    detect = Detector()

    def timed(fn, *params):
        start = perf_counter()
        fn(*params)
        return (perf_counter() - start) * 1000

    def fast():
        for i in range(0, len(x), BLOCK):
            stream.feed(x[i : i + BLOCK], i // 16)
        stream.finish()

    with ThreadPoolExecutor(max_workers=4) as pool:
        for seconds in (1, 2):
            durations: dict[str, list] = {
                name: [] for name in ("vpnet", "stream", "refine", "detector")
            }
            limits = [speed_limit()]
            i = -3
            start = perf_counter()
            while i < args.runs or perf_counter() - start < args.seconds / 2:
                tasks = [
                    pool.submit(timed, model.embed_pcm, x[: seconds * RATE]),
                    pool.submit(timed, fast),
                    pool.submit(
                        timed, refine.refine, x, 0, [Word(0, 3000, "测试")], {}
                    ),
                    pool.submit(timed, detect.detect, x, 0),
                ]
                for key, task in zip(durations, tasks):
                    result = task.result()
                    if i >= 0:
                        durations[key].append(result)
                i += 1
            print(
                json.dumps(
                    dict(
                        platform=platform.machine(),
                        threads=4,
                        seconds=seconds,
                        asr="local" if args.wav else "tone",
                        cpu_limit_percent=limits + [speed_limit()],
                        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        ms={k: quantiles(v) for k, v in durations.items()},
                        first20=quantiles(durations["vpnet"][:20]),
                        last20=quantiles(durations["vpnet"][-20:]),
                    )
                )
            )


if __name__ == "__main__":
    main()
