"""Replay and score one meeting. Ground truth never enters the recognition path."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment

from .asr import normalize, pairs, recognizers
from .audio import RATE, demo_blocks, wav_blocks
from .engine import Engine
from .speakers import UNKNOWN, load_model
from .timeline import wall_ms


def reference(path=None):
    if path is None:
        return [
            dict(start_ms=a, end_ms=b, speaker=s, text=text, overlap=s == "AB")
            for a, b, s, text in [
                (0, 3000, "甲", "今天看 NTN 上行用了2.1 GHz 预算150000"),
                (3300, 3700, "丙", "不对"),
                (4000, 7000, "乙", "高铁进隧道 信噪比提高了3 dB 请复核"),
                (7300, 10300, "甲", "今天看 NTN 上行用了2.1 GHz 预算150000"),
                (10600, 11600, "AB", "500000元"),
            ]
        ]
    raw = Path(path).read_bytes()
    text = raw.decode(
        "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    )
    if str(path).lower().endswith(".json"):
        data = json.loads(text)
        return data["rows"] if isinstance(data, dict) else data
    # AliMeeting and AISHELL-4 long Praat TextGrid, one IntervalTier per speaker.
    refs = []
    for tier in re.split(r"item\s*\[\d+\]\s*:", text)[1:]:
        name = re.search(r'name\s*=\s*"([^"]+)"', tier)
        if name is None:
            continue
        for start, end, label in re.findall(
            r"intervals\s*\[\d+\]\s*:\s*xmin\s*=\s*([\d.e+-]+)\s*"
            r'xmax\s*=\s*([\d.e+-]+)\s*text\s*=\s*"((?:[^"]|"")*)"',
            tier,
        ):
            if label.strip() and label.strip() not in ("<sil>", "<noise>"):
                refs.append(
                    dict(
                        start_ms=round(float(start) * 1000),
                        end_ms=round(float(end) * 1000),
                        speaker=name[1],
                        text=label.replace('""', '"'),
                    )
                )
    if not refs:
        raise ValueError("未读取到 TextGrid 标注")
    refs.sort(key=lambda r: r["start_ms"])
    for i, r in enumerate(refs):
        for j in range(i + 1, len(refs)):
            if refs[j]["start_ms"] >= r["end_ms"]:
                break
            r["overlap"] = refs[j]["overlap"] = True
    return refs


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def chars(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", normalize(text))
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def quantiles(values):
    if not values:
        return None
    return dict(
        n=len(values),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        max=float(max(values)),
    )


def ratio(n, total):
    return dict(n=n, total=total, rate=n / total if total else None)


def score(refs, report, terms=()):
    rows = report["rows"]
    buckets: list[list] = [[] for _ in refs]
    labels = sorted({w["speaker"] for w in rows} - {UNKNOWN})
    people = sorted({r["speaker"] for r in refs if not r.get("overlap")})
    weights = np.zeros((len(labels), len(people)))
    extra = []
    # Sweep in timestamp order. Attribute each word's duration to every intersected
    # interval for the global assignment, but score its text only once.
    order = sorted(range(len(refs)), key=lambda i: refs[i]["start_ms"])
    active: list[int] = []
    cursor = 0
    for word in sorted(rows, key=lambda w: w["start_ms"]):
        if word["text"] == "[采集缺口]":
            continue
        while cursor < len(order) and refs[order[cursor]]["start_ms"] < word["end_ms"]:
            active.append(order[cursor])
            cursor += 1
        active = [i for i in active if refs[i]["end_ms"] > word["start_ms"]]
        intersections = []
        for i in active:
            ref = refs[i]
            length = min(word["end_ms"], ref["end_ms"]) - max(
                word["start_ms"], ref["start_ms"]
            )
            if length <= 0:
                continue
            intersections.append((length, i))
            if (
                word["speaker"] in labels
                and not ref.get("overlap")
                and ref.get("snr", 10) >= 5
            ):
                weights[
                    labels.index(word["speaker"]), people.index(ref["speaker"])
                ] += length
        if intersections:
            buckets[max(intersections)[1]].append(word)
        else:
            extra.append(word["text"])
    a, b = linear_sum_assignment(weights, maximize=True)
    mapping = {labels[i]: people[j] for i, j in zip(a, b)}
    stats: Counter = Counter()
    latencies: dict[str, list] = {"first": [], "lock": []}
    speeds = report.get("speed", 1.0)
    start = report["started"]
    strata: dict[str, Counter] = {}
    singles = Counter(r["speaker"] for r in refs)
    for r, group in zip(refs, buckets):
        duration = r["end_ms"] - r["start_ms"]
        clear = r.get("snr", 10) >= 5
        overlap = r.get("overlap", False)
        eligible = clear and duration >= 1000
        votes: Counter = Counter()
        for w in group:
            votes[w["speaker"]] += min(w["end_ms"], r["end_ms"]) - max(
                w["start_ms"], r["start_ms"]
            )
        who = votes.most_common(1)[0][0] if votes else None
        status = (
            "missing"
            if not who
            else "unknown"
            if who == UNKNOWN
            else "correct"
            if mapping.get(who) == r["speaker"]
            else "wrong"
        )
        for key, enabled in [
            ("regular", clear and not overlap and duration >= 2000),
            ("short", duration < 1000),
            ("weak", not clear),
            ("overlap", overlap),
            ("single", singles[r["speaker"]] == 1),
        ]:
            if enabled:
                strata.setdefault(key, Counter())[status] += 1
        if eligible:
            stats["eligible"] += 1
            for key, field in [
                ("first", "first_render_wall_ms"),
                ("lock", "locked_wall_ms"),
            ]:
                if group and all(w.get(field) is not None for w in group):
                    # Accelerated runs report wall delay against the scheduled playback time.
                    delta = max(w[field] for w in group) - start - r["end_ms"] / speeds
                    latencies[key].append(max(0.0, delta))
        if not clear or overlap:
            stats["overlap_pairs"] += len(pairs(r["text"])) if overlap else 0
            continue
        truth = r["text"]
        hyp = "".join(w["text"] for w in group)
        stats["edits"] += distance(chars(truth), chars(hyp))
        stats["chars"] += len(chars(truth))
        expected, actual = pairs(truth), pairs(hyp)
        stats["pairs"] += len(expected)
        stats["pair_errors"] += distance(expected, actual)
        stats["suspect"] += sum(
            max(1, len(pairs(w["text"]))) for w in group if "数字存疑" in w["flags"]
        )
        for term in terms:
            stats["terms"] += truth.count(term)
            stats["term_ok"] += min(truth.count(term), hyp.count(term))
    stats["edits"] += sum(len(chars(x)) for x in extra)
    stats["pair_errors"] += sum(len(pairs(x)) for x in extra)
    regular = strata.get("regular", Counter())
    return dict(
        speakers=len(people),
        pairing=mapping,
        attribution={
            k: ratio(regular[k], sum(regular.values()))
            for k in ("correct", "wrong", "unknown", "missing")
        },
        strata=strata,
        cer=ratio(stats["edits"], stats["chars"]),
        pair_error=ratio(stats["pair_errors"], stats["pairs"]),
        suspect=ratio(stats["suspect"], stats["pairs"]),
        overlap_pairs=stats["overlap_pairs"],
        terminology=ratio(stats["term_ok"], stats["terms"]),
        first_render_ms=quantiles(latencies["first"]),
        locked_ms=quantiles(latencies["lock"]),
        first_over_1s=ratio(
            sum(v > 1000 for v in latencies["first"]), len(latencies["first"])
        ),
        unrendered=ratio(stats["eligible"] - len(latencies["first"]), stats["eligible"])
        if report.get("browser")
        else None,
        speed=speeds,
    )


def replay(args):
    stream, refine = recognizers(not args.wav or args.tone_wav, args.vosk, args.mlx)
    engine = Engine(
        load_model(), stream, refine, {t: t for t in args.term}, paced=args.speed == 1
    )
    blocks = wav_blocks(args.wav) if args.wav else demo_blocks()
    started = wall_ms()
    origin = time.monotonic()
    try:
        for block in blocks:
            target = origin + (engine.ring.sample_idx + len(block)) / RATE / args.speed
            time.sleep(max(0.0, target - time.monotonic()))
            engine.feed(block)
        engine.finish()
        return dict(
            started=started,
            speed=args.speed,
            rows=[asdict(w) for w in engine.timeline.locked_segments],
        )
    finally:
        engine.close()
        engine.ring.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--wav", type=Path)
    source.add_argument("--review", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--tone-wav", action="store_true", help="仅对合成测试信号使用音调解码器"
    )
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--vosk")
    p.add_argument("--mlx")
    p.add_argument("--term", action="append", default=[])
    args = p.parse_args()
    if args.tone_wav and not args.wav:
        p.error("--tone-wav 需同时指定 --wav")
    if (
        not np.isfinite(args.speed)
        or args.speed <= 0
        or args.wav
        and not args.reference
        and not args.tone_wav
    ):
        p.error("加速倍率必须为正，WAV 需独立标注")
    refs = reference(args.reference)
    if args.review:
        report = json.loads(args.review.read_text(encoding="utf-8"))
        report["browser"] = True
    else:
        report = replay(args)
    result = score(refs, report, args.term)
    result["backend"] = (
        "browser"
        if args.review
        else ("tone" if args.tone_wav or not args.wav else "vosk+mlx")
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
