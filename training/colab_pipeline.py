"""Single-session Colab orchestrator for VPNet-v2 (Stage 0 smoke & continuous A100 full chain)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from training.data_prep import (
    build_bilingual_manifests,
    stream_download_librispeech_test_clean,
    stream_download_openslr,
)
from training.eval_cnceleb import evaluate_cnceleb_trials
from training.train_v2 import train_stage
from voiceprint.embed import VPNetV2Embedder, load_embedder
from voiceprint.features import SR
from voiceprint.mamba2_ssd import has_mamba_cuda_kernels
from voiceprint.vpnet_v2 import VPNET_V2_DEFAULT_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_smoke(drive_dir: Path) -> dict[str, Any]:
    """Stage 0: verify CUDA Triton vs PyTorch parity + 2-epoch synthetic train/resume/upcycle/lmft."""
    print(
        f'[Stage 0] torch={torch.__version__} cuda={torch.cuda.is_available()} '
        f'mamba_cuda_kernels={has_mamba_cuda_kernels()}',
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            '-W', 'error',
            '-W', 'ignore::DeprecationWarning:triton',
            '-m', 'unittest', 'tests/test_mamba2_ssd.py', 'tests/test_vpnet_v2.py', '-v',
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    if torch.cuda.is_available() and not has_mamba_cuda_kernels():
        raise RuntimeError('CUDA is available on Colab, but mamba_ssm Triton kernels failed to import!')

    # Full-size model forward + backward + Drive resume smoke on tiny synthetic audio
    with tempfile.TemporaryDirectory(prefix='vp_stage0_') as tmp:
        root = Path(tmp)
        libri = root / 'LibriSpeech'
        for s in range(6):
            for u in range(6):
                p = libri / 'train-clean-100' / f'{300 + s}' / '1' / f'{300 + s}-1-{u:04d}.wav'
                p.parent.mkdir(parents=True, exist_ok=True)
                t = np.arange(int(2.2 * SR), dtype=np.float32) / SR
                wav = (0.25 * np.sin(2.0 * np.pi * (170.0 + 30.0 * s) * t)).astype(np.float32)
                sf.write(str(p), wav, SR)

        m_dir = root / 'manifests'
        build_bilingual_manifests(libri, None, m_dir, mini_val_speakers=2, seed=0)
        smoke_drive = drive_dir / 'stage0_smoke'

        r1 = train_stage(
            stage='dense',
            run_name='stage0_dense',
            manifest_dir=m_dir,
            drive_dir=smoke_drive,
            model_cfg=VPNET_V2_DEFAULT_CONFIG,
            epochs=1,
            batch_size=8,
            seconds=2.0,
            max_utts_per_speaker=4,
            lr=1e-3,
            num_workers=2,
            amp=True,
            val_every=1,
        )
        r1_res = train_stage(
            stage='dense',
            run_name='stage0_dense',
            manifest_dir=m_dir,
            drive_dir=smoke_drive,
            model_cfg=VPNET_V2_DEFAULT_CONFIG,
            epochs=2,
            batch_size=8,
            seconds=2.0,
            max_utts_per_speaker=4,
            lr=1e-3,
            num_workers=2,
            amp=True,
            resume=True,
            val_every=1,
        )
        r2 = train_stage(
            stage='upcycle',
            run_name='stage0_moe',
            manifest_dir=m_dir,
            drive_dir=smoke_drive,
            model_cfg=VPNET_V2_DEFAULT_CONFIG,
            init_from=Path(r1_res['best_ckpt']),
            epochs=1,
            batch_size=8,
            seconds=2.0,
            max_utts_per_speaker=4,
            lr=3e-4,
            num_workers=2,
            amp=True,
            val_every=1,
            export_name='stage0_moe.pt',
        )
        emb = VPNetV2Embedder(Path(r2['export_path']), name='vpnet_v2_moe')
        sample = next((libri / 'train-clean-100').rglob('*.wav'))
        vec = emb.embed_file(str(sample))
        assert vec.shape == (192,) and np.all(np.isfinite(vec))
        return {'status': 'ok', 'dense_resume_epochs': r1_res['completed_epochs'], 'moe_export': r2['export_path']}


def _parse_best_tune_profile(tune_stdout: str) -> dict[str, float] | None:
    """Parse `voice_eval.tune` output and pick the best validation (alpha, band) with FA <= 0.02."""
    pattern = re.compile(
        r'alpha\s+([0-9.]+)\s+band\s+([0-9.]+)\s+auto\s+([0-9.]+)\s+strict\s+([0-9.]+)\s+fa\s+([0-9.]+)',
        re.IGNORECASE,
    )
    rows = []
    for line in tune_stdout.splitlines():
        m = pattern.search(line)
        if m:
            rows.append({
                'alpha': float(m.group(1)),
                'band': float(m.group(2)),
                'auto': float(m.group(3)),
                'strict': float(m.group(4)),
                'fa': float(m.group(5)),
            })
    if not rows:
        return None
    feasible = [r for r in rows if r['fa'] <= 0.02] or rows
    best = max(feasible, key=lambda r: (r['strict'], -r['fa'], r['auto']))
    return best


def _apply_calibrated_profiles_in_repo(calibrated: dict[str, dict[str, float]]) -> None:
    """Update validation-calibrated alpha/band for vpnet_v2/moe in voiceprint/scoring.py before final eval."""
    scoring_path = REPO_ROOT / 'voiceprint' / 'scoring.py'
    text = scoring_path.read_text(encoding='utf-8')
    for name, prof in calibrated.items():
        pat = re.compile(rf"('{re.escape(name)}':\s*\{{[^}}]*?'alpha':\s*)[0-9.]+([^}}]*?'band':\s*)[0-9.]+")
        text = pat.sub(rf"\g<1>{prof['alpha']:.2f}\g<2>{prof['band']:.2f}", text, count=1)
    scoring_path.write_text(text, encoding='utf-8')


def _run_isolated_ecapa_eval(cn_eval_root: Path, drive_dir: Path) -> dict[str, Any]:
    """Install speechbrain in an isolated Colab venv (never touching main repo requirements) and run ECAPA eval."""
    venv_dir = Path('/content/venv_ecapa')
    py_bin = venv_dir / 'bin' / 'python'
    if not py_bin.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv_dir)], check=True)
        subprocess.run(
            [str(py_bin), '-m', 'pip', 'install', '-q', 'speechbrain', 'huggingface_hub'],
            check=True,
        )
    # Pre-fetch pinned ECAPA weights online BEFORE strict_offline_env() in voice_eval
    subprocess.run(
        [str(py_bin), '-c', 'from voiceprint.embed import load_embedder; load_embedder("ecapa")'],
        cwd=str(REPO_ROOT),
        check=True,
    )
    out: dict[str, Any] = {}
    if cn_eval_root.is_dir():
        ecapa_cn_json = drive_dir / 'exports' / 'cnceleb_ecapa.json'
        subprocess.run(
            [
                str(py_bin), '-m', 'training.eval_cnceleb',
                '--embedder', 'ecapa', '--eval-root', str(cn_eval_root), '--out', str(ecapa_cn_json),
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
        out['cnceleb'] = json.loads(ecapa_cn_json.read_text(encoding='utf-8'))

    subprocess.run(
        [str(py_bin), '-m', 'voice_eval', 'run', '--embedder', 'ecapa', '--split', 'both', '--skip-mixture'],
        cwd=str(REPO_ROOT),
        check=True,
    )
    out['voice_eval_completed'] = True
    return out


def _elapsed_cu(t0: float, cu_per_hour: float) -> float:
    return ((time.time() - t0) / 3600.0) * cu_per_hour


def _run_full_chain(
    *,
    data_root: Path,
    drive_dir: Path,
    max_cu_budget: float,
    cu_per_hour: float,
    batch_size: int,
    dense_epochs: int,
    dense_max_epochs: int,
    upcycle_epochs: int,
    lmft_epochs: int,
    ablation_epochs: int,
    max_utts_per_speaker: int,
    num_workers: int,
    include_cnceleb2: bool = True,
) -> dict[str, Any]:
    """Single continuous GPU session: download once -> Stage 1/2/3 -> Ablation -> Full Cloud Eval."""
    t0 = time.time()
    drive_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {'started_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'stages': {}}

    print('[Full Chain] Step 1/6: Streaming OpenSLR training corpora to local NVMe...', flush=True)
    paths = stream_download_openslr(
        data_root, include_cnceleb=True, include_cnceleb2=include_cnceleb2, include_aug=True
    )

    manifest_dir = drive_dir / 'manifests'
    if not (manifest_dir / 'train_manifest.jsonl').is_file():
        m_info = build_bilingual_manifests(
            paths['libri_root'],
            paths['cnceleb_root'],
            manifest_dir,
            mini_val_speakers=40,
            seed=0,
        )
        print(f'[Full Chain] Built manifests: {m_info}', flush=True)

    # Step 2: Stage 1 Dense VPNet-v2
    print('[Full Chain] Step 2/6: Stage 1 Dense VPNet-v2 (Bi-Mamba2)...', flush=True)
    s1 = train_stage(
        stage='dense',
        run_name='vpnet_v2_dense',
        manifest_dir=manifest_dir,
        drive_dir=drive_dir,
        model_cfg=VPNET_V2_DEFAULT_CONFIG,
        musan_root=paths['musan_root'],
        rirs_root=paths['rirs_root'],
        epochs=dense_epochs,
        batch_size=batch_size,
        seconds=3.0,
        max_utts_per_speaker=max_utts_per_speaker,
        lr=6e-4,
        min_lr=1e-5,
        margin_end=0.20,
        num_workers=num_workers,
        amp=True,
        resume=True,
        val_every=2,
        max_cu_budget=max_cu_budget * 0.55,
        cu_per_hour=cu_per_hour,
        session_start_ts=t0,
    )
    # Elastic extension check: if EER improved >5% over last 10 epochs and budget allows, extend up to dense_max_epochs
    eer_hist = s1.get('eer_history') or []
    if len(eer_hist) >= 2 and dense_max_epochs > dense_epochs:
        prev_eer = eer_hist[-2][1]
        curr_eer = eer_hist[-1][1]
        rel_drop = (prev_eer - curr_eer) / max(prev_eer, 1e-6)
        used_cu = _elapsed_cu(t0, cu_per_hour)
        if rel_drop > 0.05 and used_cu < max_cu_budget * 0.50:
            print(
                f'[Full Chain] Stage 1 EER still dropping ({prev_eer:.4f} -> {curr_eer:.4f}, -{rel_drop*100:.1f}%); '
                f'extending to {dense_max_epochs} epochs...',
                flush=True,
            )
            s1 = train_stage(
                stage='dense',
                run_name='vpnet_v2_dense',
                manifest_dir=manifest_dir,
                drive_dir=drive_dir,
                model_cfg=VPNET_V2_DEFAULT_CONFIG,
                musan_root=paths['musan_root'],
                rirs_root=paths['rirs_root'],
                epochs=dense_max_epochs,
                batch_size=batch_size,
                seconds=3.0,
                max_utts_per_speaker=max_utts_per_speaker,
                lr=6e-4,
                min_lr=1e-5,
                margin_end=0.20,
                num_workers=num_workers,
                amp=True,
                resume=True,
                val_every=2,
                max_cu_budget=max_cu_budget * 0.62,
                cu_per_hour=cu_per_hour,
                session_start_ts=t0,
            )
    summary['stages']['stage1_dense'] = s1

    # Step 3: Stage 2 Sparse Upcycling MoE
    print('[Full Chain] Step 3/6: Stage 2 Sparse Upcycling VPNet-v2-MoE...', flush=True)
    s2 = train_stage(
        stage='upcycle',
        run_name='vpnet_v2_moe',
        manifest_dir=manifest_dir,
        drive_dir=drive_dir,
        model_cfg=VPNET_V2_DEFAULT_CONFIG,
        init_from=Path(s1['best_ckpt']),
        musan_root=paths['musan_root'],
        rirs_root=paths['rirs_root'],
        epochs=upcycle_epochs,
        batch_size=batch_size,
        seconds=3.0,
        max_utts_per_speaker=max_utts_per_speaker,
        lr=3e-4,
        min_lr=1e-5,
        margin_end=0.20,
        num_workers=num_workers,
        amp=True,
        resume=True,
        val_every=3,
        max_cu_budget=max_cu_budget * 0.74,
        cu_per_hour=cu_per_hour,
        session_start_ts=t0,
    )
    summary['stages']['stage2_moe'] = s2

    # Step 4: Stage 3 5s LMFT for Dense and MoE symmetrically
    print('[Full Chain] Step 4/6: Stage 3 5.0s LMFT (Dense & MoE)...', flush=True)
    s3_dense = train_stage(
        stage='lmft',
        run_name='vpnet_v2_dense_lmft',
        manifest_dir=manifest_dir,
        drive_dir=drive_dir,
        model_cfg=VPNET_V2_DEFAULT_CONFIG,
        init_from=Path(s1['best_ckpt']),
        musan_root=paths['musan_root'],
        rirs_root=paths['rirs_root'],
        epochs=lmft_epochs,
        batch_size=max(64, batch_size // 2),
        seconds=5.0,
        max_utts_per_speaker=max(30, max_utts_per_speaker // 2),
        lr=5e-5,
        min_lr=5e-6,
        margin_end=0.45,
        num_workers=num_workers,
        amp=True,
        resume=True,
        val_every=2,
        export_name='vpnet_v2.pt',
        max_cu_budget=max_cu_budget * 0.80,
        cu_per_hour=cu_per_hour,
        session_start_ts=t0,
    )
    s3_moe = train_stage(
        stage='lmft',
        run_name='vpnet_v2_moe_lmft',
        manifest_dir=manifest_dir,
        drive_dir=drive_dir,
        model_cfg=VPNET_V2_DEFAULT_CONFIG,
        init_from=Path(s2['best_ckpt']),
        musan_root=paths['musan_root'],
        rirs_root=paths['rirs_root'],
        epochs=lmft_epochs,
        batch_size=max(64, batch_size // 2),
        seconds=5.0,
        max_utts_per_speaker=max(30, max_utts_per_speaker // 2),
        lr=5e-5,
        min_lr=5e-6,
        margin_end=0.45,
        num_workers=num_workers,
        amp=True,
        resume=True,
        val_every=2,
        export_name='vpnet_v2_moe.pt',
        max_cu_budget=max_cu_budget * 0.86,
        cu_per_hour=cu_per_hour,
        session_start_ts=t0,
    )
    summary['stages']['stage3_dense_lmft'] = s3_dense
    summary['stages']['stage3_moe_lmft'] = s3_moe

    # Step 5: Core Ablation (ConvNeXt1D matched params) if budget permits
    convnext_export: Path | None = None
    if ablation_epochs > 0 and _elapsed_cu(t0, cu_per_hour) < max_cu_budget * 0.88:
        print('[Full Chain] Step 5/6: Core Ablation VPNet-v2-ConvNeXt...', flush=True)
        conv_cfg = {**VPNET_V2_DEFAULT_CONFIG, 'mixer': 'convnext'}
        s_abl = train_stage(
            stage='dense',
            run_name='vpnet_v2_convnext',
            manifest_dir=manifest_dir,
            drive_dir=drive_dir,
            model_cfg=conv_cfg,
            musan_root=paths['musan_root'],
            rirs_root=paths['rirs_root'],
            epochs=ablation_epochs,
            batch_size=batch_size,
            seconds=3.0,
            max_utts_per_speaker=max_utts_per_speaker,
            lr=6e-4,
            min_lr=1e-5,
            margin_end=0.20,
            num_workers=num_workers,
            amp=True,
            resume=True,
            val_every=5,
            export_name='vpnet_v2_convnext.pt',
            max_cu_budget=max_cu_budget * 0.94,
            cu_per_hour=cu_per_hour,
            session_start_ts=t0,
        )
        summary['stages']['ablation_convnext'] = s_abl
        if s_abl.get('export_path'):
            convnext_export = Path(s_abl['export_path'])

    # Step 6: Post-training Cloud Evaluation (CN-Celeb.E + LibriSpeech test-clean 7-dim voice_eval)
    print('[Full Chain] Step 6/6: Post-Training Evaluation (CN-Celeb.E + LibriSpeech 7-dim gate)...', flush=True)
    ckpt_dest = REPO_ROOT / 'voiceprint' / 'checkpoints'
    ckpt_dest.mkdir(parents=True, exist_ok=True)
    v2_export = Path(s3_dense['export_path']) if s3_dense.get('export_path') else None
    moe_export = Path(s3_moe['export_path']) if s3_moe.get('export_path') else None
    if v2_export is not None and v2_export.is_file():
        shutil.copy2(v2_export, ckpt_dest / 'vpnet_v2.pt')
    if moe_export is not None and moe_export.is_file():
        shutil.copy2(moe_export, ckpt_dest / 'vpnet_v2_moe.pt')

    # 6a. CN-Celeb.E benchmark
    cn_eval_root = paths['cnceleb_root'] / 'CN-Celeb_flac' / 'eval'
    cn_results: dict[str, Any] = {}
    if cn_eval_root.is_dir():
        eval_targets = [('vpnet', load_embedder('vpnet'))]
        if v2_export is not None and v2_export.is_file():
            eval_targets.append(('vpnet_v2', VPNetV2Embedder(v2_export, name='vpnet_v2')))
        if moe_export is not None and moe_export.is_file():
            eval_targets.append(('vpnet_v2_moe', VPNetV2Embedder(moe_export, name='vpnet_v2_moe')))
        if convnext_export is not None and convnext_export.is_file():
            eval_targets.append(('vpnet_v2_convnext', VPNetV2Embedder(convnext_export, name='vpnet_v2_convnext')))
        for tag, emb in eval_targets:
            cn_results[tag] = evaluate_cnceleb_trials(emb, eval_root=cn_eval_root)
        (drive_dir / 'exports' / 'cnceleb_eval.json').write_text(
            json.dumps(cn_results, ensure_ascii=False, indent=2), encoding='utf-8'
        )
    summary['cnceleb_eval'] = cn_results

    # 6b. Download LibriSpeech test-clean strictly AFTER training & symlink into repo data/LibriSpeech
    stream_download_librispeech_test_clean(data_root)
    repo_libri = REPO_ROOT / 'data' / 'LibriSpeech'
    repo_libri.parent.mkdir(parents=True, exist_ok=True)
    if repo_libri.is_symlink() and not repo_libri.exists():
        repo_libri.unlink()
    if not repo_libri.exists():
        os.symlink(paths['libri_root'], repo_libri)

    subprocess.run([sys.executable, '-m', 'voice_eval', 'audit'], cwd=str(REPO_ROOT), check=True)
    subprocess.run([sys.executable, '-m', 'voice_eval', 'build'], cwd=str(REPO_ROOT), check=True)

    # Validation-only ZT-Norm calibration BEFORE running validation/locked suites
    tune_out: dict[str, Any] = {}
    calibrated_profiles: dict[str, dict[str, float]] = {}
    for emb_name in ('vpnet_v2', 'vpnet_v2_moe'):
        if not (ckpt_dest / f'{emb_name}.pt').is_file():
            continue
        p = subprocess.run(
            [sys.executable, '-m', 'voice_eval.tune', '--embedder', emb_name],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        best_prof = _parse_best_tune_profile(p.stdout)
        tune_out[emb_name] = {'stdout': p.stdout, 'selected': best_prof}
        if best_prof is not None:
            calibrated_profiles[emb_name] = best_prof
    if calibrated_profiles:
        _apply_calibrated_profiles_in_repo(calibrated_profiles)
    (drive_dir / 'exports' / 'tune_validation.json').write_text(
        json.dumps(tune_out, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    # Run 7-dim voice_eval on validation first, then one-shot locked
    active_embs = ['vpnet'] + [e for e in ('vpnet_v2', 'vpnet_v2_moe') if (ckpt_dest / f'{e}.pt').is_file()]
    for sp in ('validation', 'locked'):
        for emb_name in active_embs:
            subprocess.run(
                [sys.executable, '-m', 'voice_eval', 'run', '--embedder', emb_name, '--split', sp, '--skip-mixture'],
                cwd=str(REPO_ROOT),
                check=True,
            )

    # Isolated ECAPA-TDNN baseline comparison (in separate /content/venv_ecapa)
    ecapa_ok = False
    try:
        ecapa_res = _run_isolated_ecapa_eval(cn_eval_root, drive_dir)
        summary['ecapa_eval'] = ecapa_res
        if 'cnceleb' in ecapa_res:
            cn_results['ecapa'] = ecapa_res['cnceleb']
            (drive_dir / 'exports' / 'cnceleb_eval.json').write_text(
                json.dumps(cn_results, ensure_ascii=False, indent=2), encoding='utf-8'
            )
        ecapa_ok = True
    except Exception as exc:
        print(f'[WARN] Isolated ECAPA baseline eval failed: {exc}', flush=True)
        summary['ecapa_eval_error'] = str(exc)

    compare_pairs = [('vpnet', 'vpnet_v2'), ('vpnet', 'vpnet_v2_moe'), ('vpnet_v2', 'vpnet_v2_moe')]
    if ecapa_ok:
        compare_pairs.extend([('ecapa', 'vpnet_v2'), ('ecapa', 'vpnet_v2_moe')])
    for base, cand in compare_pairs:
        if base not in active_embs + (['ecapa'] if ecapa_ok else []) or cand not in active_embs:
            continue
        for sp in ('validation', 'locked'):
            subprocess.run(
                [sys.executable, '-m', 'voice_eval', 'compare', '--base', base, '--cand', cand, '--split', sp],
                cwd=str(REPO_ROOT),
                check=True,
            )

    # Simulation benchmark check on new embedders
    for emb_name in ('vpnet_v2', 'vpnet_v2_moe'):
        if (ckpt_dest / f'{emb_name}.pt').is_file():
            subprocess.run(
                [sys.executable, '-m', 'voice_eval', 'sim-bench', '--embedder', emb_name, '--synthesizer', 'acoustic'],
                cwd=str(REPO_ROOT),
                check=True,
            )

    # Copy all voice_eval reports to Drive exports
    reports_src = REPO_ROOT / 'reports' / 'voice_eval'
    reports_dst = drive_dir / 'exports' / 'voice_eval_reports'
    if reports_src.is_dir():
        shutil.copytree(reports_src, reports_dst, dirs_exist_ok=True)

    summary['estimated_cu_used'] = round(_elapsed_cu(t0, cu_per_hour), 2)
    (drive_dir / 'exports' / 'pipeline_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description='VPNet-v2 Colab pipeline orchestrator')
    p.add_argument('--mode', required=True, choices=['smoke', 'full'])
    p.add_argument('--data-root', type=Path, default=Path('/content/local_data'))
    p.add_argument('--drive-dir', type=Path, default=Path('/content/drive/MyDrive/voiceprint-v2'))
    p.add_argument('--max-cu-budget', type=float, default=90.0)
    p.add_argument('--cu-per-hour', type=float, default=12.0)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--dense-epochs', type=int, default=40)
    p.add_argument('--dense-max-epochs', type=int, default=60)
    p.add_argument('--upcycle-epochs', type=int, default=12)
    p.add_argument('--lmft-epochs', type=int, default=6)
    p.add_argument('--ablation-epochs', type=int, default=30)
    p.add_argument('--max-utts-per-speaker', type=int, default=60)
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--skip-cnceleb2', action='store_true')
    args = p.parse_args(argv)

    if args.mode == 'smoke':
        res = _run_smoke(args.drive_dir)
    else:
        res = _run_full_chain(
            data_root=args.data_root,
            drive_dir=args.drive_dir,
            max_cu_budget=args.max_cu_budget,
            cu_per_hour=args.cu_per_hour,
            batch_size=args.batch_size,
            dense_epochs=args.dense_epochs,
            dense_max_epochs=args.dense_max_epochs,
            upcycle_epochs=args.upcycle_epochs,
            lmft_epochs=args.lmft_epochs,
            ablation_epochs=args.ablation_epochs,
            max_utts_per_speaker=args.max_utts_per_speaker,
            num_workers=args.num_workers,
            include_cnceleb2=not args.skip_cnceleb2,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
