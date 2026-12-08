"""Three-stage BF16 trainer for VPNet-v2 (Dense -> Sparse Upcycling MoE -> 5s LMFT).

Features:
  - Sub-Center AAM-Softmax (K=3) with 3D-Speaker margin warmup & 5s LMFT
  - Function-preserving Sparse Upcycling with Switch LB Loss + Router Z-Loss + load logging
  - Atomic Drive checkpointing & seamless resume (`latest.pt` / `best.pt`)
  - Pure inference fp16/fp32 safe export (`weights_only=True`)
  - Wall-time / CU budget guard to prevent runaway Colab billing
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from training.data_prep import (
    BilingualSpeakerDataset,
    apply_spec_augment,
    index_augmentation_files,
    make_variable_length_collate,
)
from voice_eval.dims.task import compute_eer
from voiceprint.features import SR, fbank_batch, mel_matrix
from voiceprint.vpnet_v2 import (
    SubCenterAAMSoftmax,
    VPNET_V2_DEFAULT_CONFIG,
    VPNetV2,
    upcycle_dense_to_moe,
)


def _save_atomic(payload: dict[str, Any], path: Path) -> None:
    """Stage torch.save on local NVMe /tmp first, then atomically replace destination (avoids Drive FUSE stalls)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = path.with_name(path.name + '.tmp')
    with tempfile.NamedTemporaryFile(prefix='vpckpt_', suffix='.pt', delete=False) as tf:
        local_tmp = Path(tf.name)
    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, tmp_dest)
        os.replace(tmp_dest, path)
    finally:
        local_tmp.unlink(missing_ok=True)


def export_inference_checkpoint(
    net: VPNetV2,
    out_path: Path,
    *,
    dtype: str = 'fp16',
    meta: dict[str, Any] | None = None,
) -> Path:
    """Export a clean inference-only, ``weights_only=True``-safe checkpoint."""
    out_path = Path(out_path)
    sd = {}
    for k, v in net.state_dict().items():
        t = v.detach().cpu()
        if torch.is_floating_point(t):
            if dtype == 'fp16':
                t = t.half()
            elif dtype == 'bf16':
                t = t.bfloat16()
            else:
                t = t.float()
        sd[k] = t

    payload = {
        'arch': 'vpnet_v2',
        'config': net.config_dict(),
        'dtype': dtype,
        'model': sd,
        'params': net.count_parameters(),
        'meta': dict(meta or {}),
    }
    _save_atomic(payload, out_path)
    return out_path


@torch.no_grad()
def evaluate_mini_val_eer(
    net: VPNetV2,
    trials_path: Path,
    mel: torch.Tensor,
    device: torch.device,
    max_seconds: float = 5.0,
) -> float | None:
    """Compute open-set EER on the held-out bilingual mini-validation trials."""
    if not trials_path.is_file():
        return None
    trials = [
        json.loads(line)
        for line in trials_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    if not trials:
        return None

    was_training = net.training
    net.eval()
    unique_paths = sorted({t['wav1'] for t in trials} | {t['wav2'] for t in trials})
    embs: dict[str, np.ndarray] = {}
    max_n = int(round(max_seconds * SR))

    for p in unique_paths:
        wav, sr = sf.read(p, dtype='float32', always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if wav.shape[0] > max_n:
            start = (wav.shape[0] - max_n) // 2
            wav = wav[start:start + max_n]
        w_t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).unsqueeze(0).to(device)
        feat = fbank_batch(w_t, mel)
        vec = net(feat).squeeze(0).float().cpu().numpy()
        embs[p] = vec

    scores = [float(np.dot(embs[t['wav1']], embs[t['wav2']])) for t in trials]
    labels = [int(t['label']) for t in trials]
    eer, _ = compute_eer(scores, labels)
    if was_training:
        net.train()
    return None if eer is None else float(eer)


def _margin_for_epoch(stage: str, epoch: int, margin_end: float) -> float:
    if stage == 'lmft':
        return float(margin_end)
    if stage == 'upcycle':
        return float(margin_end)
    # Dense 3D-Speaker margin warmup: 0.0 for ep 0..2, linear ramp ep 3..9, flat thereafter
    if epoch <= 2:
        return 0.0
    if epoch < 10:
        return float(margin_end) * float(epoch - 2) / 7.0
    return float(margin_end)


def _load_init_network(
    stage: str,
    model_cfg: dict[str, Any],
    init_from: Path | None,
    moe_stages: tuple[int, ...],
    num_routed_experts: int,
    top_k: int,
    noise_std: float,
    seed: int,
) -> tuple[VPNetV2, dict[str, Any] | None]:
    """Initialize network (and optional AAM head state) according to stage."""
    if stage == 'dense':
        net = VPNetV2(**model_cfg)
        return net, None

    if init_from is None or not Path(init_from).is_file():
        raise FileNotFoundError(f'stage={stage} requires valid init_from checkpoint, got: {init_from}')

    ckpt = torch.load(init_from, map_location='cpu', weights_only=True)
    src_cfg = dict(ckpt.get('config') or model_cfg)
    src_net = VPNetV2(**src_cfg)
    src_sd = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in ckpt['model'].items()}
    src_net.load_state_dict(src_sd, strict=True)
    head_sd = ckpt.get('head')

    if stage == 'upcycle':
        moe_net = upcycle_dense_to_moe(
            src_net,
            moe_stages=moe_stages,
            num_routed_experts=num_routed_experts,
            top_k=top_k,
            noise_std=noise_std,
            seed=seed,
        )
        return moe_net, head_sd
    if stage == 'lmft':
        return src_net, head_sd
    raise ValueError(f'unknown stage: {stage!r}')


def train_stage(
    *,
    stage: str,
    run_name: str,
    manifest_dir: Path,
    drive_dir: Path,
    model_cfg: dict[str, Any] | None = None,
    init_from: Path | None = None,
    musan_root: Path | None = None,
    rirs_root: Path | None = None,
    epochs: int = 40,
    batch_size: int = 256,
    seconds: float = 3.0,
    max_utts_per_speaker: int = 60,
    lr: float = 6e-4,
    min_lr: float = 1e-5,
    warmup_epochs: int = 2,
    weight_decay: float = 1e-2,
    margin_end: float = 0.20,
    sub_centers: int = 3,
    scale: float = 32.0,
    lb_weight: float = 0.01,
    z_weight: float = 1e-3,
    moe_stages: tuple[int, ...] = (1, 2, 3),
    num_routed_experts: int = 6,
    top_k: int = 2,
    upcycle_noise_std: float = 1e-3,
    speed_perturb: bool = True,
    aug_prob: float | None = None,
    phone_prob: float | None = None,
    short_crop_prob: float | None = None,
    use_spec_augment: bool | None = None,
    num_workers: int = 4,
    amp: bool = True,
    resume: bool = False,
    val_every: int = 5,
    seed: int = 0,
    export_name: str | None = None,
    max_cu_budget: float | None = None,
    cu_per_hour: float = 12.0,
    session_start_ts: float | None = None,
) -> dict[str, Any]:
    """Run one stage (dense / upcycle / lmft) with Drive persistence and budget guard."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = bool(amp and device.type == 'cuda')
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    manifest_dir = Path(manifest_dir)
    drive_dir = Path(drive_dir)
    ckpt_dir = drive_dir / 'checkpoints' / run_name
    log_dir = drive_dir / 'logs' / run_name
    export_dir = drive_dir / 'exports'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    latest_path = ckpt_dir / 'latest.pt'
    best_path = ckpt_dir / 'best.pt'
    log_path = log_dir / 'metrics.jsonl'

    # Stage-aware augmentation defaults
    eff_aug_prob = (0.35 if stage == 'lmft' else 0.70) if aug_prob is None else aug_prob
    eff_phone_prob = (0.10 if stage == 'lmft' else 0.15) if phone_prob is None else phone_prob
    eff_short_prob = (0.0 if stage == 'lmft' else 0.20) if short_crop_prob is None else short_crop_prob
    eff_spec_aug = (False if stage == 'lmft' else True) if use_spec_augment is None else use_spec_augment

    musan_files, rir_files = index_augmentation_files(musan_root, rirs_root)
    dataset = BilingualSpeakerDataset(
        manifest_dir / 'train_manifest.jsonl',
        manifest_dir / 'speakers.json',
        seconds=seconds,
        max_utts_per_speaker=max_utts_per_speaker,
        speed_perturb=speed_perturb,
        aug_prob=eff_aug_prob,
        phone_prob=eff_phone_prob,
        short_crop_prob=0.0,  # handled at batch collate level to avoid zero-padding
        musan_files=musan_files,
        rir_files=rir_files,
        seed=seed,
    )

    cfg_use = dict(VPNET_V2_DEFAULT_CONFIG if model_cfg is None else model_cfg)
    start_epoch = 0
    best_eer = float('inf')
    best_loss = float('inf')

    if resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location='cpu', weights_only=True)
        net = VPNetV2(**saved['config']).to(device)
        net.load_state_dict(saved['model'], strict=True)
        head = SubCenterAAMSoftmax(
            emb=net.config_dict()['emb'],
            n_spk=dataset.num_classes,
            sub_centers=sub_centers,
            scale=scale,
            margin=margin_end,
        ).to(device)
        head.load_state_dict(saved['head'], strict=True)
        start_epoch = int(saved['epoch']) + 1
        best_eer = float(saved.get('best_eer', float('inf')))
        best_loss = float(saved.get('best_loss', float('inf')))
        saved_opt = saved.get('optimizer')
    else:
        net, init_head_sd = _load_init_network(
            stage, cfg_use, init_from, moe_stages, num_routed_experts, top_k, upcycle_noise_std, seed
        )
        net = net.to(device)
        head = SubCenterAAMSoftmax(
            emb=net.config_dict()['emb'],
            n_spk=dataset.num_classes,
            sub_centers=sub_centers,
            scale=scale,
            margin=margin_end,
        ).to(device)
        if init_head_sd is not None and init_head_sd['weight'].shape == head.weight.shape:
            head.load_state_dict(init_head_sd, strict=True)
        saved_opt = None

    # Differential LR for Sparse Upcycling: lower LR on converged 2D+AFF stem, higher on MoE + head
    if stage == 'upcycle':
        moe_params, base_params = [], []
        for pname, p in net.named_parameters():
            if '.ffn.' in pname:
                moe_params.append(p)
            else:
                base_params.append(p)
        param_groups = [
            {'params': base_params, 'lr': lr / 3.0},
            {'params': moe_params, 'lr': lr},
            {'params': list(head.parameters()), 'lr': lr},
        ]
    else:
        param_groups = [{'params': list(net.parameters()) + list(head.parameters()), 'lr': lr}]

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    if saved_opt is not None:
        optimizer.load_state_dict(saved_opt)

    # Restore historical val_eer records on resume so elastic extension logic survives reconnects
    eer_history: list[tuple[int, float]] = []
    if resume and log_path.is_file():
        for raw_line in log_path.read_text(encoding='utf-8').splitlines():
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
                if rec.get('val_eer') is not None:
                    eer_history.append((int(rec['epoch']) + 1, float(rec['val_eer'])))
            except Exception:
                pass

    # Smooth LR scheduling with linear warmup (prevents early SwiGLU/Mamba2 activation explosion)
    eff_warmup = warmup_epochs if stage == 'dense' else 0
    if resume and start_epoch > 0 and epochs > start_epoch:
        prev_epochs = int(saved.get('planned_epochs', start_epoch)) if latest_path.is_file() else start_epoch
        if epochs > prev_epochs and start_epoch >= prev_epochs:
            ext_lr = min(lr * 0.2, 1.2e-4)
            for pg in optimizer.param_groups:
                pg['lr'] = ext_lr
                pg['initial_lr'] = ext_lr
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - start_epoch), eta_min=min_lr
            )
            eff_warmup = 0
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=min_lr, last_epoch=start_epoch - 1
            )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=min_lr, last_epoch=start_epoch - 1
        )
    base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))
    mel = mel_matrix().to(device)
    collate_fn = make_variable_length_collate(short_crop_prob=eff_short_prob, seed=seed)

    val_trials_path = manifest_dir / 'mini_val_trials.jsonl'
    has_val_trials = val_every > 0 and val_trials_path.is_file() and bool(val_trials_path.read_text(encoding='utf-8').strip())

    is_moe = bool(net.config_dict().get('moe_stages'))
    t_session = time.time() if session_start_ts is None else session_start_ts
    last_metrics: dict[str, Any] = {}
    completed_epochs = start_epoch

    for epoch in range(start_epoch, epochs):
        if max_cu_budget is not None:
            elapsed_cu = ((time.time() - t_session) / 3600.0) * cu_per_hour
            if elapsed_cu >= max_cu_budget * 0.92:
                print(
                    f'[{run_name}] CU budget guard reached ({elapsed_cu:.2f}/{max_cu_budget:.2f} CU); stopping cleanly at epoch {epoch}',
                    flush=True,
                )
                break

        dataset.set_epoch(epoch)
        head.margin = _margin_for_epoch(stage, epoch, margin_end)
        loader = DataLoader(
            dataset,
            batch_size=min(batch_size, max(1, len(dataset))),
            shuffle=True,
            drop_last=(len(dataset) >= batch_size),
            num_workers=num_workers,
            pin_memory=(device.type == 'cuda'),
            collate_fn=collate_fn,
            persistent_workers=False,
        )

        net.train()
        head.train()
        spec_rng = np.random.default_rng(seed + 1009 * (epoch + 1))
        total_loss = 0.0
        total_aam = 0.0
        total_lb = 0.0
        total_z = 0.0
        correct = 0
        seen = 0
        frac_acc: torch.Tensor | None = None
        frac_steps = 0
        ep_t0 = time.time()

        n_batches = max(1, len(loader))
        for step_idx, (wav, labels) in enumerate(loader):
            if eff_warmup > 0 and epoch < eff_warmup:
                total_warm = max(1, eff_warmup * n_batches)
                cur_step = epoch * n_batches + step_idx + 1
                scale_lr = max(0.02, min(1.0, cur_step / total_warm))
                for pg, blr in zip(optimizer.param_groups, base_lrs):
                    pg['lr'] = blr * scale_lr
            wav = wav.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            feat = fbank_batch(wav, mel)
            if eff_spec_aug:
                feat = apply_spec_augment(feat, spec_rng)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                emb, aux = net(feat, return_aux=True)
                aam_loss, cosine = head(emb, labels)
                loss = aam_loss
                if is_moe:
                    loss = loss + lb_weight * aux['lb_loss'] + z_weight * aux['z_loss']

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(head.parameters()), 5.0)
            scaler.step(optimizer)
            scaler.update()

            bs = int(labels.size(0))
            total_loss += float(loss.detach()) * bs
            total_aam += float(aam_loss.detach()) * bs
            total_lb += float(aux['lb_loss'].detach()) * bs
            total_z += float(aux['z_loss'].detach()) * bs
            correct += int((cosine.argmax(dim=-1) == labels).sum())
            seen += bs
            if is_moe and aux['expert_fraction'].numel() > 0:
                f_cpu = aux['expert_fraction'].detach().float().cpu()
                frac_acc = f_cpu if frac_acc is None else (frac_acc + f_cpu)
                frac_steps += 1

        if eff_warmup <= 0 or epoch >= eff_warmup:
            scheduler.step()
        completed_epochs = epoch + 1
        avg_loss = total_loss / max(seen, 1)
        avg_aam = total_aam / max(seen, 1)
        train_acc = correct / max(seen, 1)

        val_eer: float | None = None
        if val_every > 0 and ((epoch + 1) % val_every == 0 or (epoch + 1) == epochs):
            val_eer = evaluate_mini_val_eer(net, manifest_dir / 'mini_val_trials.jsonl', mel, device)
            if val_eer is not None:
                eer_history.append((epoch + 1, val_eer))

        metrics: dict[str, Any] = {
            'run_name': run_name,
            'stage': stage,
            'epoch': epoch,
            'margin': round(head.margin, 4),
            'lr': optimizer.param_groups[-1]['lr'],
            'loss': round(avg_loss, 5),
            'aam_loss': round(avg_aam, 5),
            'train_acc': round(train_acc, 5),
            'val_eer': None if val_eer is None else round(val_eer, 5),
            'seconds': round(time.time() - ep_t0, 2),
        }
        if is_moe and frac_acc is not None and frac_steps > 0:
            mean_frac = frac_acc / frac_steps  # (n_moe_stages, E)
            max_share = float(mean_frac.max())
            p_clamped = mean_frac.clamp_min(1e-8)
            norm_entropy = float(
                (-(p_clamped * torch.log(p_clamped)).sum(dim=-1) / math.log(mean_frac.size(-1))).mean()
            )
            metrics['lb_loss'] = round(total_lb / max(seen, 1), 5)
            metrics['z_loss'] = round(total_z / max(seen, 1), 5)
            metrics['max_expert_share'] = round(max_share, 4)
            metrics['routing_entropy'] = round(norm_entropy, 4)
            if max_share > 0.35:
                print(f'[WARN] [{run_name}] MoE max_expert_share={max_share:.3f} > 0.35', flush=True)

        last_metrics = metrics
        with log_path.open('a', encoding='utf-8') as lf:
            lf.write(json.dumps(metrics, ensure_ascii=False) + '\n')
        print(json.dumps(metrics, ensure_ascii=False), flush=True)

        base_payload = {
            'arch': 'vpnet_v2',
            'stage': stage,
            'run_name': run_name,
            'epoch': epoch,
            'planned_epochs': epochs,
            'config': net.config_dict(),
            'model': {k: v.detach().cpu() for k, v in net.state_dict().items()},
            'head': {k: v.detach().cpu() for k, v in head.state_dict().items()},
            'best_eer': best_eer,
            'best_loss': best_loss,
            'metrics': metrics,
        }
        latest_payload = {**base_payload, 'optimizer': optimizer.state_dict()}
        _save_atomic(latest_payload, latest_path)

        improved = False
        if has_val_trials:
            # Never overwrite best.pt using stale training loss on non-validation epochs!
            if val_eer is not None and val_eer < best_eer:
                best_eer = val_eer
                improved = True
        else:
            if avg_loss < best_loss:
                best_loss = avg_loss
                improved = True

        if improved or not best_path.exists():
            # Strip ~300 MB optimizer state from best.pt (only latest.pt needs optimizer for resume)
            best_payload = {**base_payload, 'best_eer': best_eer, 'best_loss': best_loss}
            _save_atomic(best_payload, best_path)

    export_path: Path | None = None
    if export_name and best_path.is_file():
        best_state = torch.load(best_path, map_location='cpu', weights_only=True)
        export_net = VPNetV2(**best_state['config'])
        export_net.load_state_dict(best_state['model'], strict=True)
        export_path = export_inference_checkpoint(
            export_net,
            export_dir / export_name,
            dtype='fp16',
            meta={
                'run_name': run_name,
                'stage': stage,
                'completed_epochs': completed_epochs,
                'best_mini_val_eer': None if not math.isfinite(best_eer) else best_eer,
            },
        )

    return {
        'run_name': run_name,
        'stage': stage,
        'completed_epochs': completed_epochs,
        'latest_ckpt': str(latest_path),
        'best_ckpt': str(best_path),
        'log_path': str(log_path),
        'export_path': None if export_path is None else str(export_path),
        'best_eer': None if not math.isfinite(best_eer) else best_eer,
        'eer_history': eer_history,
        'last_metrics': last_metrics,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Train VPNet-v2 (dense / upcycle / lmft)')
    p.add_argument('--stage', required=True, choices=['dense', 'upcycle', 'lmft'])
    p.add_argument('--run-name', required=True)
    p.add_argument('--manifest-dir', required=True, type=Path)
    p.add_argument('--drive-dir', required=True, type=Path)
    p.add_argument('--mixer', default='bimamba2', choices=['bimamba2', 'convnext'])
    p.add_argument('--init-from', default=None, type=Path)
    p.add_argument('--musan-root', default=None, type=Path)
    p.add_argument('--rirs-root', default=None, type=Path)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--seconds', type=float, default=3.0)
    p.add_argument('--max-utts-per-speaker', type=int, default=60)
    p.add_argument('--lr', type=float, default=1.5e-3)
    p.add_argument('--min-lr', type=float, default=1e-5)
    p.add_argument('--margin-end', type=float, default=0.20)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--export-name', default=None)
    p.add_argument('--max-cu-budget', type=float, default=None)
    p.add_argument('--cu-per-hour', type=float, default=12.0)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg = {**VPNET_V2_DEFAULT_CONFIG, 'mixer': args.mixer}
    res = train_stage(
        stage=args.stage,
        run_name=args.run_name,
        manifest_dir=args.manifest_dir,
        drive_dir=args.drive_dir,
        model_cfg=cfg,
        init_from=args.init_from,
        musan_root=args.musan_root,
        rirs_root=args.rirs_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seconds=args.seconds,
        max_utts_per_speaker=args.max_utts_per_speaker,
        lr=args.lr,
        min_lr=args.min_lr,
        margin_end=args.margin_end,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        resume=args.resume,
        export_name=args.export_name,
        max_cu_budget=args.max_cu_budget,
        cu_per_hour=args.cu_per_hour,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
