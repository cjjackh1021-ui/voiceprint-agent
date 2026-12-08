"""Bilingual streaming dataset downloader, zero-leakage manifest builder, and 3D-Speaker augmentations."""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as spsig
import soundfile as sf
import torch
from torch.utils.data import Dataset

from voiceprint.features import SR

AUDIO_EXTS = {'.flac', '.wav'}
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    'dev-clean',
    'dev-other',
    'test-clean',
    'test-other',
    '/eval/',
    '\\eval\\',
)
FORBIDDEN_DIR_NAMES = {'dev-clean', 'dev-other', 'test-clean', 'test-other', 'eval'}

OPENSLR_URLS = {
    'train-clean-100': 'https://www.openslr.org/resources/12/train-clean-100.tar.gz',
    'train-clean-360': 'https://www.openslr.org/resources/12/train-clean-360.tar.gz',
    'train-other-500': 'https://www.openslr.org/resources/12/train-other-500.tar.gz',
    'test-clean': 'https://www.openslr.org/resources/12/test-clean.tar.gz',
    'cn-celeb1': 'https://www.openslr.org/resources/82/cn-celeb_v2.tar.gz',
    'cn-celeb2_parts': (
        'https://www.openslr.org/resources/82/cn-celeb2_v2.tar.gzaa',
        'https://www.openslr.org/resources/82/cn-celeb2_v2.tar.gzab',
        'https://www.openslr.org/resources/82/cn-celeb2_v2.tar.gzac',
    ),
    'musan': 'https://www.openslr.org/resources/17/musan.tar.gz',
    'rirs_noises': 'https://www.openslr.org/resources/28/rirs_noises.zip',
}


def _assert_path_allowed(path: Path) -> None:
    norm = path.as_posix().lower()
    parts = {p.lower() for p in path.parts}
    if parts & FORBIDDEN_DIR_NAMES:
        raise ValueError(f'Forbidden evaluation/dev path detected (zero-leakage guard): {path}')
    for token in FORBIDDEN_PATH_TOKENS:
        if token.replace('\\', '/') in norm:
            raise ValueError(f'Forbidden path token {token!r} detected in {path}')


def _scan_librispeech_train(libri_root: Path) -> dict[str, list[str]]:
    _assert_path_allowed(libri_root)
    allowed_splits = ('train-clean-100', 'train-clean-360', 'train-other-500')
    split_dirs = [libri_root / s for s in allowed_splits if (libri_root / s).is_dir()]
    if not split_dirs:
        # Caller may have passed a specific train-* directory directly
        split_dirs = [libri_root]

    speakers: dict[str, list[str]] = defaultdict(list)
    for sdir in split_dirs:
        _assert_path_allowed(sdir)
        for root, dirs, files in os.walk(sdir):
            root_p = Path(root)
            if {p.lower() for p in root_p.parts} & FORBIDDEN_DIR_NAMES:
                raise ValueError(f'Forbidden LibriSpeech directory encountered: {root_p}')
            dirs.sort()
            for fname in sorted(files):
                if Path(fname).suffix.lower() not in AUDIO_EXTS:
                    continue
                fpath = root_p / fname
                _assert_path_allowed(fpath)
                # Standard LibriSpeech layout: <split>/<speaker_id>/<chapter>/<utt>.flac
                rel = fpath.relative_to(sdir)
                spk_id = rel.parts[0] if len(rel.parts) >= 2 else fpath.stem.split('-')[0]
                speakers[f'libri:{spk_id}'].append(str(fpath))
    return dict(speakers)


def _extract_cnceleb_eval_speakers(cn_base: Path) -> set[str]:
    """Extract all CN-Celeb.E evaluation speaker IDs (e.g. id00800..id00999) to enforce zero leakage."""
    eval_spks: set[str] = set()
    lists_dir = cn_base / 'eval' / 'lists'
    if lists_dir.is_dir():
        for fname in ('enroll.lst', 'enroll.map', 'trials.lst'):
            fpath = lists_dir / fname
            if not fpath.is_file():
                continue
            for raw in fpath.read_text(encoding='utf-8').splitlines():
                parts = raw.strip().split()
                if not parts:
                    continue
                for tok in parts[:2]:
                    stem = Path(tok).stem
                    spk = stem.split('-')[0]
                    if spk.startswith('id'):
                        eval_spks.add(spk)
    enroll_dir = cn_base / 'eval' / 'enroll'
    if enroll_dir.is_dir():
        for p in enroll_dir.iterdir():
            if p.is_file():
                spk = p.stem.split('-')[0]
                if spk.startswith('id'):
                    eval_spks.add(spk)
    return eval_spks


def _extract_cnceleb_dev_whitelist(cn_base: Path) -> set[str] | None:
    """Read CN-Celeb_flac/dev/dev.lst whitelist of training speakers when present."""
    dev_lst = cn_base / 'dev' / 'dev.lst'
    if not dev_lst.is_file():
        return None
    allowed: set[str] = set()
    for raw in dev_lst.read_text(encoding='utf-8').splitlines():
        tok = raw.strip().split()[0] if raw.strip() else ''
        if not tok:
            continue
        spk = tok.split('/')[0].split('-')[0]
        allowed.add(spk)
    return allowed or None


def _scan_cnceleb_train(cnceleb_root: Path) -> dict[str, list[str]]:
    _assert_path_allowed(cnceleb_root)
    candidate_bases = [
        (cnceleb_root / 'CN-Celeb_flac', cnceleb_root / 'CN-Celeb_flac' / 'data'),
        (cnceleb_root / 'CN-Celeb2_flac', cnceleb_root / 'CN-Celeb2_flac' / 'data'),
        (cnceleb_root, cnceleb_root / 'data'),
    ]
    data_pairs = [(base, ddir) for base, ddir in candidate_bases if ddir.is_dir()]
    if not data_pairs:
        data_pairs = [(cnceleb_root, cnceleb_root)]

    speakers: dict[str, list[str]] = defaultdict(list)
    all_eval_spks: set[str] = set()
    for base, ddir in data_pairs:
        _assert_path_allowed(ddir)
        eval_spks = _extract_cnceleb_eval_speakers(base)
        all_eval_spks.update(eval_spks)
        dev_whitelist = _extract_cnceleb_dev_whitelist(base)

        for root, dirs, files in os.walk(ddir):
            root_p = Path(root)
            if {p.lower() for p in root_p.parts} & FORBIDDEN_DIR_NAMES:
                raise ValueError(f'Forbidden CN-Celeb eval directory encountered: {root_p}')
            dirs.sort()
            for fname in sorted(files):
                if Path(fname).suffix.lower() not in AUDIO_EXTS:
                    continue
                fpath = root_p / fname
                _assert_path_allowed(fpath)
                rel = fpath.relative_to(ddir)
                spk_id = rel.parts[0] if len(rel.parts) >= 2 else fpath.stem.split('-')[0]
                if spk_id in eval_spks:
                    continue
                if dev_whitelist is not None and spk_id not in dev_whitelist:
                    continue
                speakers[f'cn:{spk_id}'].append(str(fpath))

    # Hard post-scan assertion: zero eval speaker leakage possible
    leaked = [f'cn:{s}' for s in all_eval_spks if f'cn:{s}' in speakers]
    if leaked:
        raise ValueError(f'CN-Celeb eval speakers leaked into training set: {leaked[:5]}')
    return dict(speakers)


def build_bilingual_manifests(
    libri_root: Path | None,
    cnceleb_root: Path | None,
    out_dir: Path,
    *,
    forbidden_speakers: set[str] | None = None,
    mini_val_speakers: int = 40,
    min_utts_per_speaker: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Scan training corpora with strict zero-leakage checks and write deterministic manifests."""
    speakers: dict[str, list[str]] = {}
    if libri_root is not None:
        speakers.update(_scan_librispeech_train(Path(libri_root)))
    if cnceleb_root is not None:
        speakers.update(_scan_cnceleb_train(Path(cnceleb_root)))

    if not speakers:
        raise ValueError('No training utterances found in provided roots')

    forb = set(forbidden_speakers or ())
    overlap = sorted(set(speakers) & forb)
    if overlap:
        raise ValueError(f'Forbidden speakers leaked into training corpus: {overlap[:5]}')

    # Filter speakers with enough utterances
    eligible = {
        spk: sorted(paths)
        for spk, paths in speakers.items()
        if len(paths) >= min_utts_per_speaker
    }
    if not eligible:
        raise ValueError('No speakers satisfy min_utts_per_speaker')

    rng = random.Random(seed)
    libri_spks = sorted(s for s in eligible if s.startswith('libri:'))
    cn_spks = sorted(s for s in eligible if s.startswith('cn:'))

    # Hold out a small balanced mini-val speaker set (strictly disjoint from training labels)
    n_val = min(mini_val_speakers, max(0, len(eligible) - 2))
    val_spks: list[str] = []
    if n_val > 0:
        if libri_spks and cn_spks:
            n_l = min(n_val // 2, max(1, len(libri_spks) - 1))
            n_c = min(n_val - n_l, max(1, len(cn_spks) - 1))
            val_spks = sorted(rng.sample(libri_spks, n_l) + rng.sample(cn_spks, n_c))
        else:
            pool = libri_spks or cn_spks
            val_spks = sorted(rng.sample(pool, min(n_val, max(1, len(pool) - 1))))

    val_set = set(val_spks)
    train_spks = sorted(s for s in eligible if s not in val_set)
    spk_to_id = {spk: idx for idx, spk in enumerate(train_spks)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = out_dir / 'train_manifest.jsonl'
    speakers_path = out_dir / 'speakers.json'
    val_trials_path = out_dir / 'mini_val_trials.jsonl'

    n_train_utts = 0
    with train_manifest.open('w', encoding='utf-8') as f:
        for spk in train_spks:
            sid = spk_to_id[spk]
            lang = 'en' if spk.startswith('libri:') else 'zh'
            for path in eligible[spk]:
                f.write(json.dumps({'path': path, 'speaker': spk, 'label': sid, 'lang': lang}, ensure_ascii=False) + '\n')
                n_train_utts += 1

    speakers_path.write_text(
        json.dumps(
            {
                'speakers': train_spks,
                'n_base_speakers': len(train_spks),
                'mini_val_speakers': val_spks,
                'seed': seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )

    # Build deterministic open-set bilingual mini-val trials (same-lang + cross-speaker negatives)
    trials: list[dict[str, Any]] = []
    val_rng = random.Random(seed + 1009)
    for spk in val_spks:
        files = eligible[spk]
        if len(files) < 2:
            continue
        lang = 'en' if spk.startswith('libri:') else 'zh'
        picks = val_rng.sample(files, min(len(files), 6))
        for i in range(len(picks) - 1):
            trials.append({'wav1': picks[i], 'wav2': picks[i + 1], 'label': 1, 'lang': lang})
        others = [o for o in val_spks if o != spk]
        if others:
            for i in range(len(picks) - 1):
                neg_spk = val_rng.choice(others)
                neg_wav = val_rng.choice(eligible[neg_spk])
                trials.append({'wav1': picks[i], 'wav2': neg_wav, 'label': 0, 'lang': lang})

    with val_trials_path.open('w', encoding='utf-8') as f:
        for t in trials:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')

    return {
        'train_manifest': str(train_manifest),
        'speakers_path': str(speakers_path),
        'mini_val_trials': str(val_trials_path),
        'n_train_speakers': len(train_spks),
        'n_train_utterances': n_train_utts,
        'n_mini_val_speakers': len(val_spks),
        'n_mini_val_trials': len(trials),
    }


def _mirror_urls(url: str) -> list[str]:
    """Return dual OpenSLR mirrors (EU ELDA + US primary) for multi-source aria2c acceleration."""
    mirrors = [url]
    if 'www.openslr.org/' in url:
        mirrors.insert(0, url.replace('www.openslr.org/', 'openslr.elda.org/'))
    return mirrors


def _aria2_available() -> bool:
    return subprocess.run(['which', 'aria2c'], capture_output=True).returncode == 0


def _aria2_download(url: str, out_dir: Path, out_name: str, retries: int = 3) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / out_name
    mirrors = _mirror_urls(url)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                [
                    'aria2c', '-x', '16', '-s', '16', '-k', '4M',
                    '--continue=true', '--allow-overwrite=true',
                    '--console-log-level=warn', '--summary-interval=60',
                    '-d', str(out_dir), '-o', out_name,
                    *mirrors,
                ],
                check=True,
            )
            return target
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if attempt < retries:
                print(f'[download] aria2c attempt {attempt}/{retries} failed for {out_name}, retrying...', flush=True)
    assert last_err is not None
    raise last_err


def _stream_tar_gz(urls: tuple[str, ...] | str, dest: Path, marker: Path, retries: int = 3) -> None:
    if marker.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    url_list = (urls,) if isinstance(urls, str) else tuple(urls)

    # Prefer multi-mirror aria2c (-x16 -s16, ~5-10x faster than single-stream curl) + immediate archive cleanup
    if _aria2_available():
        tmp_dl = dest / '.tmp_dl'
        downloaded: list[Path] = []
        try:
            for idx, u in enumerate(url_list):
                fname = f'{marker.stem}_part{idx}_{Path(u).name}'
                downloaded.append(_aria2_download(u, tmp_dl, fname, retries=retries))
            if len(downloaded) == 1:
                subprocess.run(['tar', '-xzf', str(downloaded[0]), '-C', str(dest)], check=True)
            else:
                parts = ' '.join(f'"{p}"' for p in downloaded)
                subprocess.run(['bash', '-o', 'pipefail', '-c', f'cat {parts} | tar -xz -C "{dest}"'], check=True)
            marker.write_text('ok\n', encoding='utf-8')
            return
        finally:
            for p in downloaded:
                p.unlink(missing_ok=True)

    # Fallback: pure streaming curl | tar (zero retained archive)
    curl_chain = ' && '.join(f'curl -fSL --connect-timeout 30 "{_mirror_urls(u)[0]}"' for u in url_list)
    cmd = f'({curl_chain}) | tar -xz -C "{dest}"'
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(['bash', '-o', 'pipefail', '-c', cmd], check=True)
            marker.write_text('ok\n', encoding='utf-8')
            return
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if attempt < retries:
                print(f'[download] attempt {attempt}/{retries} failed for {marker.name}, retrying...', flush=True)
    assert last_err is not None
    raise last_err


def stream_download_openslr(
    data_root: Path,
    *,
    include_cnceleb: bool = True,
    include_cnceleb2: bool = True,
    include_aug: bool = True,
    libri_splits: tuple[str, ...] = ('train-clean-100', 'train-clean-360', 'train-other-500'),
) -> dict[str, Path]:
    """Download & extract OpenSLR corpora into ``data_root`` with parallel dual-mirror aria2c."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    markers = root / '.markers'
    markers.mkdir(exist_ok=True)

    cn_root = root / 'cnceleb'
    if include_cnceleb and include_cnceleb2:
        # Extract largest split (CN-Celeb2 ~65GB) FIRST while SSD is emptiest, then delete archives immediately
        _stream_tar_gz(OPENSLR_URLS['cn-celeb2_parts'], cn_root, markers / 'cn-celeb2.done')

    jobs: list[tuple[tuple[str, ...] | str, Path, Path]] = []
    if include_cnceleb:
        jobs.append((OPENSLR_URLS['cn-celeb1'], cn_root, markers / 'cn-celeb1.done'))
    for split in libri_splits:
        if split not in ('train-clean-100', 'train-clean-360', 'train-other-500'):
            raise ValueError(f'Refusing to download non-training LibriSpeech split here: {split}')
        jobs.append((OPENSLR_URLS[split], root, markers / f'{split}.done'))

    musan_root = root / 'musan'
    rirs_root = root / 'RIRS_NOISES'
    if include_aug:
        jobs.append((OPENSLR_URLS['musan'], root, markers / 'musan.done'))

    # Download up to 2 archives concurrently to saturate OpenSLR mirrors without exceeding disk budget
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_stream_tar_gz, urls, dest, mk) for urls, dest, mk in jobs]
        for fut in futs:
            fut.result()

    if include_aug:
        rirs_marker = markers / 'rirs_noises.done'
        if not rirs_marker.exists():
            if _aria2_available():
                zip_path = _aria2_download(OPENSLR_URLS['rirs_noises'], root, 'rirs_noises.zip')
            else:
                zip_path = root / 'rirs_noises.zip'
                subprocess.run(
                    ['curl', '-fSL', '--retry', '5', '--retry-delay', '5', '-o', str(zip_path), _mirror_urls(OPENSLR_URLS['rirs_noises'])[0]],
                    check=True,
                )
            subprocess.run(['unzip', '-q', '-o', str(zip_path), '-d', str(root)], check=True)
            zip_path.unlink(missing_ok=True)
            rirs_marker.write_text('ok\n', encoding='utf-8')

    return {
        'libri_root': root / 'LibriSpeech',
        'cnceleb_root': cn_root,
        'musan_root': musan_root,
        'rirs_root': rirs_root,
    }


def stream_download_librispeech_test_clean(data_root: Path) -> Path:
    """Download LibriSpeech test-clean strictly for post-training voice_eval evaluation."""
    root = Path(data_root)
    markers = root / '.markers'
    markers.mkdir(parents=True, exist_ok=True)
    _stream_tar_gz(OPENSLR_URLS['test-clean'], root, markers / 'test-clean.done')
    return root / 'LibriSpeech' / 'test-clean'


def index_augmentation_files(
    musan_root: Path | None, rirs_root: Path | None
) -> tuple[dict[str, list[str]], list[str]]:
    """Index MUSAN (noise/music/speech) and RIRS_NOISES wav paths."""
    musan: dict[str, list[str]] = {'noise': [], 'music': [], 'speech': []}
    if musan_root is not None and Path(musan_root).is_dir():
        for cat in ('noise', 'music', 'speech'):
            cdir = Path(musan_root) / cat
            if cdir.is_dir():
                musan[cat] = sorted(str(p) for p in cdir.rglob('*.wav'))
    rirs: list[str] = []
    if rirs_root is not None and Path(rirs_root).is_dir():
        sim_dir = Path(rirs_root) / 'simulated_rirs'
        search_root = sim_dir if sim_dir.is_dir() else Path(rirs_root)
        rirs = sorted(str(p) for p in search_root.rglob('*.wav'))
    return musan, rirs


def simulate_telephone_8khz_mulaw(wav: np.ndarray, sr: int = SR) -> np.ndarray:
    """Simulate 8 kHz G.711 mu-law telephone channel degradation."""
    x = np.asarray(wav, dtype=np.float32)
    n = x.shape[0]
    if n < 16:
        return x.copy()
    # Downsample 16 kHz -> 8 kHz (anti-aliased polyphase)
    x8 = spsig.resample_poly(x, 1, 2).astype(np.float32) if sr == 16000 else x.copy()
    peak = float(np.max(np.abs(x8)))
    scale = max(peak, 1e-4)
    norm = np.clip(x8 / scale, -1.0, 1.0)
    mu = 255.0
    encoded = np.sign(norm) * np.log1p(mu * np.abs(norm)) / math.log1p(mu)
    q = np.round((encoded + 1.0) * 127.5) / 127.5 - 1.0
    decoded = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu
    x8_q = (decoded * scale).astype(np.float32)
    if sr == 16000:
        x16 = spsig.resample_poly(x8_q, 2, 1).astype(np.float32)
        if x16.shape[0] >= n:
            return np.ascontiguousarray(x16[:n], dtype=np.float32)
        return np.ascontiguousarray(np.pad(x16, (0, n - x16.shape[0])), dtype=np.float32)
    return np.ascontiguousarray(x8_q, dtype=np.float32)


def apply_spec_augment(
    feat: torch.Tensor,
    rng: np.random.Generator,
    *,
    freq_masks: int = 2,
    max_f: int = 8,
    time_masks: int = 2,
    max_t: int = 15,
) -> torch.Tensor:
    """Apply lightweight SpecAugment masking to log-mel batch ``(B, F, T)``."""
    out = feat.clone()
    batch, n_mels, n_frames = out.shape
    for b in range(batch):
        for _ in range(freq_masks):
            w = int(rng.integers(0, min(max_f, n_mels) + 1))
            if w > 0:
                f0 = int(rng.integers(0, n_mels - w + 1))
                out[b, f0:f0 + w, :] = 0.0
        for _ in range(time_masks):
            w = int(rng.integers(0, min(max_t, n_frames) + 1))
            if w > 0:
                t0 = int(rng.integers(0, n_frames - w + 1))
                out[b, :, t0:t0 + w] = 0.0
    return out


def _load_mono_16k(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype='float32', always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        g = math.gcd(sr, SR)
        wav = spsig.resample_poly(wav, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _load_random_segment_16k(path: str, target_n: int, rng: random.Random) -> np.ndarray:
    """Read only a random local window from potentially long audio (e.g. 10-min MUSAN files)."""
    try:
        info = sf.info(path)
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        if sr <= 0 or total_frames <= 0:
            return _crop_or_repeat(_load_mono_16k(path), target_n, rng)
        need_frames = int(math.ceil(target_n * (sr / SR))) + 16
        if total_frames > need_frames:
            start = rng.randrange(0, total_frames - need_frames + 1)
            wav, _ = sf.read(path, start=start, frames=need_frames, dtype='float32', always_2d=False)
        else:
            wav, _ = sf.read(path, dtype='float32', always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            g = math.gcd(sr, SR)
            wav = spsig.resample_poly(wav, SR // g, sr // g).astype(np.float32)
        return _crop_or_repeat(np.ascontiguousarray(wav, dtype=np.float32), target_n, rng)
    except Exception:
        return _crop_or_repeat(_load_mono_16k(path), target_n, rng)


def _crop_or_repeat(wav: np.ndarray, target_n: int, rng: random.Random) -> np.ndarray:
    n = wav.shape[0]
    if n == 0:
        return np.zeros(target_n, dtype=np.float32)
    if n < target_n:
        reps = (target_n + n - 1) // n
        wav = np.tile(wav, reps)
        n = wav.shape[0]
    start = rng.randrange(0, n - target_n + 1)
    return np.ascontiguousarray(wav[start:start + target_n], dtype=np.float32)


def _mix_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    c_pow = float(np.mean(clean.astype(np.float64) ** 2)) + 1e-12
    n_pow = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    gain = math.sqrt(c_pow / (n_pow * (10.0 ** (snr_db / 10.0))))
    mixed = clean + np.float32(gain) * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * np.float32(0.99 / peak)
    return np.ascontiguousarray(mixed, dtype=np.float32)


class BilingualSpeakerDataset(Dataset):
    """Balanced bilingual speaker dataset with 3x speed perturbation & 3D-Speaker augmentations."""

    def __init__(
        self,
        manifest_path: Path,
        speakers_path: Path,
        *,
        seconds: float = 3.0,
        max_utts_per_speaker: int = 60,
        speed_perturb: bool = True,
        aug_prob: float = 0.7,
        phone_prob: float = 0.15,
        short_crop_prob: float = 0.2,
        musan_files: dict[str, list[str]] | None = None,
        rir_files: list[str] | None = None,
        seed: int = 0,
    ):
        self.seconds = float(seconds)
        self.target_n = int(round(self.seconds * SR))
        self.max_utts_per_speaker = int(max_utts_per_speaker)
        self.speed_perturb = bool(speed_perturb)
        self.aug_prob = float(aug_prob)
        self.phone_prob = float(phone_prob)
        self.short_crop_prob = float(short_crop_prob)
        self.musan_files = musan_files or {'noise': [], 'music': [], 'speech': []}
        self.rir_files = rir_files or []
        self.seed = int(seed)
        self.epoch = 0

        spk_meta = json.loads(Path(speakers_path).read_text(encoding='utf-8'))
        self.n_base_speakers = int(spk_meta['n_base_speakers'])
        self.num_classes = self.n_base_speakers * (3 if self.speed_perturb else 1)

        by_spk: dict[int, list[str]] = defaultdict(list)
        with Path(manifest_path).open('r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                by_spk[int(row['label'])].append(row['path'])
        self.by_spk = dict(by_spk)
        self.items: list[tuple[str, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = random.Random(self.seed + 7919 * self.epoch)
        epoch_items: list[tuple[str, int]] = []
        for label in sorted(self.by_spk):
            paths = self.by_spk[label]
            if self.max_utts_per_speaker > 0 and len(paths) > self.max_utts_per_speaker:
                chosen = rng.sample(paths, self.max_utts_per_speaker)
            else:
                chosen = list(paths)
            epoch_items.extend((p, label) for p in chosen)
        rng.shuffle(epoch_items)
        self.items = epoch_items

    def __len__(self) -> int:
        return len(self.items)

    def _apply_speed_perturb(self, wav: np.ndarray, speed_idx: int) -> np.ndarray:
        if speed_idx == 1:
            return wav
        # 0 -> 0.9x (slower, 10/9 samples), 2 -> 1.1x (faster, 10/11 samples)
        up, down = (10, 9) if speed_idx == 0 else (10, 11)
        return spsig.resample_poly(wav, up, down).astype(np.float32)

    def _apply_reverb(self, wav: np.ndarray, rng: random.Random) -> np.ndarray:
        if not self.rir_files:
            return wav
        rir = _load_mono_16k(rng.choice(self.rir_files))
        if rir.size == 0:
            return wav
        rir = rir / (float(np.sqrt(np.sum(rir.astype(np.float64) ** 2))) + 1e-8)
        rev = spsig.fftconvolve(wav, rir, mode='full')[:wav.shape[0]].astype(np.float32)
        return np.ascontiguousarray(rev, dtype=np.float32)

    def _apply_musan_or_gauss(
        self, wav: np.ndarray, rng: random.Random, np_rng: np.random.Generator
    ) -> np.ndarray:
        avail = [k for k in ('noise', 'music', 'speech') if self.musan_files.get(k)]
        if not avail:
            # Lightweight synthetic fallback when MUSAN is absent (e.g. unit tests / smoke)
            snr = rng.uniform(5.0, 20.0)
            noise = np_rng.standard_normal(wav.shape[0]).astype(np.float32)
            return _mix_snr(wav, noise, snr)

        cat = rng.choice(avail)
        files = self.musan_files[cat]
        if cat == 'speech':
            # Babble: sum 3-5 interfering speakers via fast local segment reads (never full-file decode)
            k = rng.randint(3, min(5, len(files)))
            babble = np.zeros_like(wav)
            for p in rng.sample(files, k):
                babble += _load_random_segment_16k(p, wav.shape[0], rng)
            return _mix_snr(wav, babble, rng.uniform(5.0, 15.0))
        snr = rng.uniform(0.0, 15.0) if cat == 'noise' else rng.uniform(5.0, 15.0)
        noise = _load_random_segment_16k(rng.choice(files), wav.shape[0], rng)
        return _mix_snr(wav, noise, snr)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, base_label = self.items[index]
        # Deterministic per-(epoch, index) RNG so multi-worker DataLoader is reproducible
        item_seed = self.seed + self.epoch * 1_000_003 + index * 31
        rng = random.Random(item_seed)
        np_rng = np.random.default_rng(item_seed)

        wav = _load_mono_16k(path)
        label = base_label
        if self.speed_perturb:
            speed_idx = rng.randrange(3)  # 0=0.9x, 1=1.0x, 2=1.1x
            wav = self._apply_speed_perturb(wav, speed_idx)
            if speed_idx == 0:
                label = base_label + self.n_base_speakers
            elif speed_idx == 2:
                label = base_label + 2 * self.n_base_speakers

        clip = _crop_or_repeat(wav, self.target_n, rng)

        if rng.random() < self.aug_prob:
            choice = rng.random()
            if choice < 0.30 and self.rir_files:
                clip = self._apply_reverb(clip, rng)
            elif choice < 0.75:
                clip = self._apply_musan_or_gauss(clip, rng, np_rng)
            else:
                if self.rir_files:
                    clip = self._apply_reverb(clip, rng)
                clip = self._apply_musan_or_gauss(clip, rng, np_rng)

        if rng.random() < self.phone_prob:
            clip = simulate_telephone_8khz_mulaw(clip, sr=SR)

        # Random gain jitter (+/- 6 dB)
        gain = 10.0 ** (rng.uniform(-6.0, 6.0) / 20.0)
        clip = np.clip(clip * np.float32(gain), -1.0, 1.0)
        return torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32)), label


class VariableLengthCollate:
    """Top-level picklable collate functor for batch-level short-window cropping without zero-padding."""

    def __init__(
        self,
        *,
        short_crop_prob: float = 0.2,
        min_short_s: float = 1.2,
        max_short_s: float = 2.0,
        seed: int = 0,
    ):
        self.short_crop_prob = float(short_crop_prob)
        self.min_short_s = float(min_short_s)
        self.max_short_s = float(max_short_s)
        self.seed = int(seed)
        self._call_count = 0

    def __call__(self, batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        self._call_count += 1
        wavs = torch.stack([b[0] for b in batch], dim=0)
        labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
        if self.short_crop_prob > 0.0:
            rng = random.Random(self.seed + 104729 * self._call_count + os.getpid())
            if rng.random() < self.short_crop_prob:
                max_n = wavs.size(1)
                lo = min(int(round(self.min_short_s * SR)), max_n)
                hi = min(int(round(self.max_short_s * SR)), max_n)
                if hi > lo:
                    crop_n = rng.randint(lo, hi)
                    start = rng.randrange(0, max_n - crop_n + 1)
                    wavs = wavs[:, start:start + crop_n].contiguous()
        return wavs, labels


def make_variable_length_collate(
    *,
    short_crop_prob: float = 0.2,
    min_short_s: float = 1.2,
    max_short_s: float = 2.0,
    seed: int = 0,
) -> VariableLengthCollate:
    """Factory returning a picklable VariableLengthCollate instance."""
    return VariableLengthCollate(
        short_crop_prob=short_crop_prob,
        min_short_s=min_short_s,
        max_short_s=max_short_s,
        seed=seed,
    )
