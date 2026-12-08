"""Offline CN-Celeb.E Chinese speaker verification benchmark evaluator (EER & minDCF)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from voice_eval.dims.task import MINDCF_PARAMS, compute_eer, compute_mindcf
from voiceprint.embed import VPNetV2Embedder, _normalize, load_embedder


def _resolve_audio(eval_root: Path, rel_path: str) -> Path:
    """Resolve CN-Celeb list paths transparently across .wav/.flac and enroll/data layouts."""
    candidates = [
        eval_root / rel_path,
        eval_root / 'enroll' / rel_path,
        eval_root.parent / 'data' / rel_path,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
        for alt_ext in ('.flac', '.wav'):
            alt = cand.with_suffix(alt_ext)
            if alt.is_file():
                return alt
    raise FileNotFoundError(f'CN-Celeb eval audio not found for {rel_path!r} under {eval_root}')


def _parse_enroll_map(enroll_map_path: Path) -> dict[str, list[str]]:
    enroll: dict[str, list[str]] = {}
    for raw in enroll_map_path.read_text(encoding='utf-8').splitlines():
        parts = raw.strip().split()
        if len(parts) < 2:
            continue
        spk_id = parts[0]
        enroll[spk_id] = parts[1:]
    return enroll


def _parse_trials(trials_path: Path, max_trials: int | None = None) -> list[tuple[str, str, int]]:
    trials: list[tuple[str, str, int]] = []
    for raw in trials_path.read_text(encoding='utf-8').splitlines():
        parts = raw.strip().split()
        if len(parts) < 3:
            continue
        spk_id, test_rel, label_tok = parts[0], parts[1], parts[2]
        label = 1 if label_tok in ('1', 'target', 'true', 'True') else 0
        trials.append((spk_id, test_rel, label))
        if max_trials is not None and len(trials) >= max_trials:
            break
    return trials


def evaluate_cnceleb_trials(
    embedder,
    *,
    eval_root: Path,
    enroll_map_path: Path | None = None,
    trials_path: Path | None = None,
    max_trials: int | None = None,
) -> dict[str, Any]:
    """Evaluate speaker verification EER and normalized minDCF on CN-Celeb.E trials."""
    eval_root = Path(eval_root)
    if enroll_map_path is not None:
        emap_path = enroll_map_path
    elif (eval_root / 'lists' / 'enroll.lst').is_file():
        # OpenSLR 82 cn-celeb_v2.tar.gz standard enrollment list (`id00800-enroll enroll/id00800-enroll.flac`)
        emap_path = eval_root / 'lists' / 'enroll.lst'
    else:
        emap_path = eval_root / 'lists' / 'enroll.map'
    t_path = trials_path or (eval_root / 'lists' / 'trials.lst')

    enroll_map = _parse_enroll_map(emap_path)
    trials = _parse_trials(t_path, max_trials=max_trials)
    if not trials:
        raise ValueError(f'No trials loaded from {t_path}')

    needed_spks = sorted({spk for spk, _, _ in trials})
    needed_tests = sorted({test_rel for _, test_rel, _ in trials})

    # Compute speaker enrollment centroids (mean of L2-normalized enroll utterances -> L2-norm)
    spk_idx = {s: i for i, s in enumerate(needed_spks)}
    enroll_vecs = []
    for spk in needed_spks:
        rels = enroll_map[spk]
        vecs = [embedder.embed_file(str(_resolve_audio(eval_root, r))) for r in rels]
        centroid = _normalize(np.mean(vecs, axis=0))
        enroll_vecs.append(centroid)
    enroll_mat = np.stack(enroll_vecs, axis=0).astype(np.float32)  # (N_spk, D)

    # Embed each unique test utterance once
    test_idx = {p: i for i, p in enumerate(needed_tests)}
    test_vecs = [embedder.embed_file(str(_resolve_audio(eval_root, rel))) for rel in needed_tests]
    test_mat = np.stack(test_vecs, axis=0).astype(np.float32)  # (N_test, D)

    # Vectorized cosine scoring across all trials
    s_ids = np.fromiter((spk_idx[s] for s, _, _ in trials), dtype=np.int64, count=len(trials))
    t_ids = np.fromiter((test_idx[t] for _, t, _ in trials), dtype=np.int64, count=len(trials))
    labels = np.fromiter((y for _, _, y in trials), dtype=np.int64, count=len(trials))

    scores = np.sum(enroll_mat[s_ids] * test_mat[t_ids], axis=-1, dtype=np.float32)
    eer, eer_thr = compute_eer(scores.tolist(), labels.tolist())
    dcf = compute_mindcf(scores.tolist(), labels.tolist(), **MINDCF_PARAMS)

    return {
        'benchmark': 'CN-Celeb.E',
        'embedder': embedder.name,
        'model_id': getattr(embedder, 'model_id', ''),
        'n_enroll_speakers': len(needed_spks),
        'n_test_utterances': len(needed_tests),
        'n_trials': len(trials),
        'n_target': int(np.sum(labels == 1)),
        'n_nontarget': int(np.sum(labels == 0)),
        'eer': None if eer is None else float(eer),
        'eer_threshold': None if eer_thr is None else float(eer_thr),
        'min_dcf_norm': None if dcf.get('min_dcf_norm') is None else float(dcf['min_dcf_norm']),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='Evaluate speaker embedder on CN-Celeb.E')
    p.add_argument('--embedder', required=True, choices=['vpnet', 'vpnet_v2', 'vpnet_v2_moe', 'ecapa', 'stats'])
    p.add_argument('--checkpoint', default=None, type=Path)
    p.add_argument('--eval-root', required=True, type=Path)
    p.add_argument('--max-trials', default=None, type=int)
    p.add_argument('--out', default=None, type=Path)
    args = p.parse_args(argv)

    if args.checkpoint is not None and args.embedder in ('vpnet_v2', 'vpnet_v2_moe'):
        embedder = VPNetV2Embedder(args.checkpoint, name=args.embedder)
    else:
        embedder = load_embedder(args.embedder)

    result = evaluate_cnceleb_trials(embedder, eval_root=args.eval_root, max_trials=args.max_trials)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text, flush=True)


if __name__ == '__main__':
    main()
