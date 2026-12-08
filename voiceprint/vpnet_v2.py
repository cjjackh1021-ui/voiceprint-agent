"""VPNet-v2: ReDimNet2-style Time-Pooled 2D<->1D + ERes2NetV2 AFF + Bi-Mamba2 + Sparse-Upcycled MoE.

Supports three unified configurations sharing the same 2D+AFF stem and ReDimNet2 scaffolding:
  - ``VPNet-v2`` (Dense, ``mixer='bimamba2'``, ``moe_stages=()``): ~18-19M params
  - ``VPNet-v2-ConvNeXt`` (Ablation, ``mixer='convnext'``, ``moe_stages=()``): ~18-19M params
  - ``VPNet-v2-MoE`` (Sparse-Upcycled, ``moe_stages=(1, 2, 3)``): ~30-32M total / ~21M active
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from voiceprint.mamba2_ssd import BiMamba2Layer

VPNET_V2_DEFAULT_CONFIG: dict[str, Any] = {
    'n_mels': 80,
    'emb': 192,
    'd_model': 512,
    'c2d': (32, 64, 96, 128),
    'pool_strides': (2, 2, 4, 4),
    'mixer': 'bimamba2',
    'ffn_hidden': 1024,
    'moe_stages': (),
    'num_routed_experts': 6,
    'top_k': 2,
    'd_state': 64,
    'd_conv': 4,
    'headdim': 64,
    'chunk_size': 64,
}


class AFF2D(nn.Module):
    """ERes2NetV2-style Attentive Feature Fusion (local + global channel attention)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        fused = x + residual
        w = torch.sigmoid(self.local_att(fused) + self.global_att(fused))
        return w * x + (1.0 - w) * residual


class Res2AFF2DBlock(nn.Module):
    """Multi-scale 2D Res2Net block with Attentive Feature Fusion."""

    def __init__(self, channels: int, scale: int = 4):
        super().__init__()
        if channels % scale != 0:
            raise ValueError(f'channels ({channels}) must be divisible by scale ({scale})')
        self.scale = scale
        self.width = channels // scale
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(self.width, self.width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(self.width),
                nn.SiLU(inplace=True),
            )
            for _ in range(scale - 1)
        ])
        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.aff = AFF2D(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        splits = torch.split(out, self.width, dim=1)
        ys = [splits[0]]
        for idx, branch in enumerate(self.branches):
            inp = splits[idx + 1] if idx == 0 else splits[idx + 1] + ys[-1]
            ys.append(branch(inp))
        out = self.conv3(torch.cat(ys, dim=1))
        return self.act(self.aff(out, x))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.d_model = d_model
        self.hidden = hidden
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SharedRoutedMoE(nn.Module):
    """MECT / DeepSeek-MoE style 1-Shared + N-Routed Top-K sparse MoE block."""

    def __init__(
        self,
        d_model: int,
        expert_hidden: int,
        num_routed_experts: int = 6,
        top_k: int = 2,
    ):
        super().__init__()
        if top_k < 1 or top_k > num_routed_experts:
            raise ValueError(f'top_k ({top_k}) must be in [1, {num_routed_experts}]')
        self.d_model = d_model
        self.expert_hidden = expert_hidden
        self.num_routed_experts = num_routed_experts
        self.top_k = top_k
        self.shared = SwiGLU(d_model, expert_hidden)
        self.experts = nn.ModuleList([SwiGLU(d_model, expert_hidden) for _ in range(num_routed_experts)])
        self.router = nn.Linear(d_model, num_routed_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: (B, T, D)
        batch, seqlen, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tokens = x_flat.size(0)

        logits = self.router(x_flat).float()  # (N, E) in fp32 for stable routing under BF16
        probs = F.softmax(logits, dim=-1)
        z_loss = torch.logsumexp(logits, dim=-1).square().mean()

        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (N, K)
        topk_weights = (topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        # Switch load-balancing loss: E * sum_e (f_e * P_e)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_routed_experts).float()  # (N, K, E)
        expert_fraction = one_hot.mean(dim=(0, 1))  # sums to 1 across experts
        mean_prob = probs.mean(dim=0)
        lb_loss = self.num_routed_experts * torch.sum(expert_fraction * mean_prob)

        routed_out = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            mask = topk_idx == e_idx  # (N, K)
            if not bool(mask.any()):
                continue
            token_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            exp_y = expert(x_flat[token_pos])
            w = topk_weights[token_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, token_pos, exp_y * w)

        out = self.shared(x) + routed_out.view(batch, seqlen, dim)
        aux = {
            'lb_loss': lb_loss,
            'z_loss': z_loss,
            'expert_fraction': expert_fraction.detach(),
        }
        return out, aux


class _GRN1D(nn.Module):
    """Global Response Normalization from ConvNeXt-V2 (operates on (B, T, C))."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x.float(), p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return x + (self.gamma * (x * nx.to(x.dtype)) + self.beta)


class _ConvNeXt1DSubBlock(nn.Module):
    def __init__(self, d_model: int, hidden: int, kernel_size: int = 7):
        super().__init__()
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, hidden)
        self.grn = _GRN1D(hidden)
        self.pw2 = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(y)
        y = self.pw2(self.grn(F.gelu(self.pw1(y))))
        return x + y


class ConvNeXt1DBlock(nn.Module):
    """Parameter-matched ConvNeXt-V2 1D mixer for Bi-Mamba2 ablation."""

    def __init__(self, d_model: int = 512, kernel_size: int = 7):
        super().__init__()
        # Sized so 2 stacked sub-blocks match BiMamba2Layer (~1.7M at d_model=512)
        hidden = int(round(d_model * 1.625))
        self.blocks = nn.Sequential(
            _ConvNeXt1DSubBlock(d_model, hidden, kernel_size=kernel_size),
            _ConvNeXt1DSubBlock(d_model, hidden, kernel_size=kernel_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class ReDimStage(nn.Module):
    """Single ReDimNet2-style stage: 2D Res2AFF <-> Time-Pooled 1D Mixer + FFN/MoE."""

    def __init__(
        self,
        in_c2d: int,
        out_c2d: int,
        freq_dim: int,
        d_model: int,
        pool_stride: int,
        downsample_freq: bool,
        mixer: str,
        ffn_hidden: int,
        use_moe: bool,
        num_routed_experts: int,
        top_k: int,
        d_state: int,
        d_conv: int,
        headdim: int,
        chunk_size: int,
    ):
        super().__init__()
        self.freq_dim = freq_dim
        self.out_c2d = out_c2d
        self.pool_stride = pool_stride
        self.use_moe = use_moe

        if downsample_freq:
            self.down2d: nn.Module = nn.Sequential(
                nn.Conv2d(in_c2d, out_c2d, kernel_size=3, stride=(2, 1), padding=1, bias=False),
                nn.BatchNorm2d(out_c2d),
                nn.SiLU(inplace=True),
            )
        else:
            self.down2d = nn.Identity()

        self.blocks2d = nn.Sequential(
            Res2AFF2DBlock(out_c2d, scale=4),
            Res2AFF2DBlock(out_c2d, scale=4),
        )

        flat_dim = out_c2d * freq_dim
        self.to_1d = nn.Conv1d(flat_dim, d_model, kernel_size=1, bias=False)
        self.norm_in1d = nn.LayerNorm(d_model)
        self.norm_mixer = nn.LayerNorm(d_model)

        if mixer == 'bimamba2':
            self.mixer: nn.Module = BiMamba2Layer(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                headdim=headdim,
                chunk_size=chunk_size,
            )
        elif mixer == 'convnext':
            self.mixer = ConvNeXt1DBlock(d_model=d_model, kernel_size=7)
        else:
            raise ValueError(f'unknown mixer: {mixer!r}')

        self.norm_ffn = nn.LayerNorm(d_model)
        if use_moe:
            if ffn_hidden % 2 != 0:
                raise ValueError(f'ffn_hidden ({ffn_hidden}) must be even for shared+routed split')
            self.ffn: nn.Module = SharedRoutedMoE(
                d_model=d_model,
                expert_hidden=ffn_hidden // 2,
                num_routed_experts=num_routed_experts,
                top_k=top_k,
            )
        else:
            self.ffn = SwiGLU(d_model, ffn_hidden)

        self.to_2d = nn.Conv1d(d_model, flat_dim, kernel_size=1, bias=False)
        self.gamma_2d = nn.Parameter(torch.full((1, out_c2d, 1, 1), 1e-2))
        self.ls_mixer = nn.Parameter(torch.full((1, 1, d_model), 0.1))
        self.ls_ffn = nn.Parameter(torch.full((1, 1, d_model), 0.1))
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self, x2d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        x2d = self.blocks2d(self.down2d(x2d))
        batch, channels, freq, seqlen = x2d.shape
        x_flat = x2d.reshape(batch, channels * freq, seqlen)
        x1d = self.to_1d(x_flat)
        if self.pool_stride > 1:
            x1d = F.avg_pool1d(x1d, kernel_size=self.pool_stride, stride=self.pool_stride, ceil_mode=True)
        h = self.norm_in1d(x1d.transpose(1, 2))  # (B, T_s, D)
        h = h + self.ls_mixer * self.mixer(self.norm_mixer(h))

        aux: dict[str, torch.Tensor] | None = None
        if self.use_moe:
            ffn_out, aux = self.ffn(self.norm_ffn(h))
            h = h + self.ls_ffn * ffn_out
        else:
            h = h + self.ls_ffn * self.ffn(self.norm_ffn(h))

        h = self.norm_out(h)
        h_ct = h.transpose(1, 2)  # (B, D, T_s)
        fb = self.to_2d(h_ct)
        if fb.size(-1) != seqlen:
            fb = F.interpolate(fb, size=seqlen, mode='linear', align_corners=False)
        x2d_out = x2d + self.gamma_2d * fb.reshape(batch, channels, freq, seqlen)
        return x2d_out, h_ct, aux


class ChannelAttentiveStatsPool(nn.Module):
    """Channel-dependent attentive statistics pooling (mean + std)."""

    def __init__(self, channels: int, attn_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, attn_dim, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(attn_dim, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        w = torch.softmax(self.attn(x), dim=-1)
        mean = torch.sum(w * x, dim=-1)
        var = torch.sum(w * (x - mean.unsqueeze(-1)).square(), dim=-1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)


class VPNetV2(nn.Module):
    """Self-designed ReDim-BiMamba2 + AFF speaker encoder with optional Sparse-Upcycled MoE."""

    def __init__(
        self,
        n_mels: int = 80,
        emb: int = 192,
        d_model: int = 512,
        c2d: tuple[int, ...] | list[int] = (32, 64, 96, 128),
        pool_strides: tuple[int, ...] | list[int] = (2, 2, 4, 4),
        mixer: str = 'bimamba2',
        ffn_hidden: int = 1024,
        moe_stages: tuple[int, ...] | list[int] = (),
        num_routed_experts: int = 6,
        top_k: int = 2,
        d_state: int = 64,
        d_conv: int = 4,
        headdim: int = 64,
        chunk_size: int = 64,
    ):
        super().__init__()
        c2d_t = tuple(int(c) for c in c2d)
        pool_t = tuple(int(p) for p in pool_strides)
        moe_t = tuple(sorted(int(s) for s in moe_stages))
        if len(c2d_t) != 4 or len(pool_t) != 4:
            raise ValueError('VPNetV2 expects exactly 4 stages in c2d and pool_strides')

        self._config: dict[str, Any] = {
            'n_mels': int(n_mels),
            'emb': int(emb),
            'd_model': int(d_model),
            'c2d': list(c2d_t),
            'pool_strides': list(pool_t),
            'mixer': str(mixer),
            'ffn_hidden': int(ffn_hidden),
            'moe_stages': list(moe_t),
            'num_routed_experts': int(num_routed_experts),
            'top_k': int(top_k),
            'd_state': int(d_state),
            'd_conv': int(d_conv),
            'headdim': int(headdim),
            'chunk_size': int(chunk_size),
        }

        self.stem = nn.Sequential(
            nn.Conv2d(1, c2d_t[0], kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(c2d_t[0]),
            nn.SiLU(inplace=True),
        )

        # Compute exact frequency dimensions after stem and per-stage stride-(2,1) downsampling
        freq = (n_mels + 1) // 2
        stages = []
        for s in range(4):
            if s > 0:
                freq = (freq + 1) // 2
            stages.append(
                ReDimStage(
                    in_c2d=c2d_t[s - 1] if s > 0 else c2d_t[0],
                    out_c2d=c2d_t[s],
                    freq_dim=freq,
                    d_model=d_model,
                    pool_stride=pool_t[s],
                    downsample_freq=(s > 0),
                    mixer=mixer,
                    ffn_hidden=ffn_hidden,
                    use_moe=(s in moe_t),
                    num_routed_experts=num_routed_experts,
                    top_k=top_k,
                    d_state=d_state,
                    d_conv=d_conv,
                    headdim=headdim,
                    chunk_size=chunk_size,
                )
            )
        self.stages = nn.ModuleList(stages)

        self.mfa_proj = nn.Sequential(
            nn.Conv1d(d_model * 4, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.pool = ChannelAttentiveStatsPool(d_model, attn_dim=128)
        self.head_bn1 = nn.BatchNorm1d(d_model * 2)
        self.head_fc = nn.Linear(d_model * 2, emb, bias=False)
        # Non-affine BN centers embeddings to zero-mean/unit-var per dim without a learnable collapse bias
        self.head_bn2 = nn.BatchNorm1d(emb, affine=False)

    def config_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._config)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        inactive = 0
        for stage in self.stages:
            if isinstance(stage.ffn, SharedRoutedMoE):
                expert_params = sum(p.numel() for p in stage.ffn.experts[0].parameters())
                inactive += expert_params * (stage.ffn.num_routed_experts - stage.ffn.top_k)
        return {'total': int(total), 'active': int(total - inactive)}

    def forward(
        self, feats: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # feats: (B, n_mels, T)
        x2d = self.stem(feats.unsqueeze(1))
        target_t = max(1, math.ceil(feats.size(-1) / 2))

        stage_outs: list[torch.Tensor] = []
        lb_losses: list[torch.Tensor] = []
        z_losses: list[torch.Tensor] = []
        fracs: list[torch.Tensor] = []

        for stage in self.stages:
            x2d, h_ct, aux = stage(x2d)
            if h_ct.size(-1) != target_t:
                h_aligned = F.interpolate(h_ct, size=target_t, mode='linear', align_corners=False)
            else:
                h_aligned = h_ct
            stage_outs.append(h_aligned)
            if aux is not None:
                lb_losses.append(aux['lb_loss'])
                z_losses.append(aux['z_loss'])
                fracs.append(aux['expert_fraction'])

        mfa = self.mfa_proj(torch.cat(stage_outs, dim=1))
        pooled = self.pool(mfa)
        emb = self.head_bn2(self.head_fc(self.head_bn1(pooled)))
        emb = F.normalize(emb.float(), dim=-1).to(feats.dtype)

        if not return_aux:
            return emb

        device = feats.device
        zero = torch.zeros((), device=device, dtype=torch.float32)
        aux_out = {
            'lb_loss': torch.stack(lb_losses).mean() if lb_losses else zero,
            'z_loss': torch.stack(z_losses).mean() if z_losses else zero,
            'expert_fraction': torch.stack(fracs, dim=0) if fracs else torch.empty(0, device=device),
        }
        return emb, aux_out


def upcycle_dense_to_moe(
    dense_net: VPNetV2,
    moe_stages: tuple[int, ...] = (1, 2, 3),
    num_routed_experts: int = 6,
    top_k: int = 2,
    noise_std: float = 1e-3,
    seed: int = 0,
) -> VPNetV2:
    """Function-preserving Sparse Upcycling from a Dense VPNetV2 to SharedRoutedMoE.

    Splits each target Dense SwiGLU(D -> H -> D) along hidden dim H into:
      - Half A [0 : H/2] -> ``shared`` expert (always active)
      - Half B [H/2 : H] -> every routed expert (+ optional ``noise_std * std``)
    At ``noise_std == 0.0``, since top-k softmax weights sum to 1, the upcycled network
    is mathematically identical to ``dense_net`` at Step 0.
    """
    cfg = dense_net.config_dict()
    if cfg['moe_stages']:
        raise ValueError('dense_net is already a MoE model')
    cfg['moe_stages'] = list(sorted(int(s) for s in moe_stages))
    cfg['num_routed_experts'] = int(num_routed_experts)
    cfg['top_k'] = int(top_k)

    moe_net = VPNetV2(**cfg)
    moe_net.to(device=next(dense_net.parameters()).device, dtype=next(dense_net.parameters()).dtype)

    dense_sd = dense_net.state_dict()
    moe_sd = moe_net.state_dict()
    for key, val in dense_sd.items():
        if key in moe_sd and moe_sd[key].shape == val.shape:
            moe_sd[key].copy_(val)
    moe_net.load_state_dict(moe_sd, strict=True)

    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)

    with torch.no_grad():
        for s in cfg['moe_stages']:
            src_ffn = dense_net.stages[s].ffn
            dst_moe = moe_net.stages[s].ffn
            assert isinstance(src_ffn, SwiGLU) and isinstance(dst_moe, SharedRoutedMoE)
            half = src_ffn.hidden // 2

            # Half A -> shared expert
            dst_moe.shared.w_gate.weight.copy_(src_ffn.w_gate.weight[:half])
            dst_moe.shared.w_up.weight.copy_(src_ffn.w_up.weight[:half])
            dst_moe.shared.w_down.weight.copy_(src_ffn.w_down.weight[:, :half])

            # Half B -> all routed experts (+ small symmetry-breaking noise)
            gate_b = src_ffn.w_gate.weight[half:]
            up_b = src_ffn.w_up.weight[half:]
            down_b = src_ffn.w_down.weight[:, half:]

            for exp in dst_moe.experts:
                exp.w_gate.weight.copy_(gate_b)
                exp.w_up.weight.copy_(up_b)
                exp.w_down.weight.copy_(down_b)
                if noise_std > 0.0:
                    for p in (exp.w_gate.weight, exp.w_up.weight, exp.w_down.weight):
                        sigma = float(p.float().std()) * noise_std
                        noise = torch.randn(p.shape, generator=gen, dtype=torch.float32).to(
                            device=p.device, dtype=p.dtype
                        )
                        p.add_(noise * sigma)

            # Small symmetric router initialization to start near uniform routing
            nn.init.normal_(dst_moe.router.weight, mean=0.0, std=1e-2)

    return moe_net


class SubCenterAAMSoftmax(nn.Module):
    """Sub-Center Additive Angular Margin Softmax (Deng et al. / 3D-Speaker recipe).

    Resists noisy labels in wild corpora (e.g., CN-Celeb) by maintaining ``sub_centers``
    prototypes per speaker and applying the angular margin to the best-matching sub-center.
    """

    def __init__(
        self,
        emb: int,
        n_spk: int,
        sub_centers: int = 3,
        scale: float = 32.0,
        margin: float = 0.2,
    ):
        super().__init__()
        self.emb = int(emb)
        self.n_spk = int(n_spk)
        self.sub_centers = int(sub_centers)
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(torch.empty(self.n_spk * self.sub_centers, self.emb))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self, embedding: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Disable autocast explicitly: F.linear inside BF16 autocast otherwise downcasts fp32 inputs!
        with torch.amp.autocast(device_type=embedding.device.type, enabled=False):
            emb_f = F.normalize(embedding.float(), dim=-1)
            w_f = F.normalize(self.weight.float(), dim=-1)
            cosine_all = F.linear(emb_f, w_f)  # (B, n_spk * K)
            cosine = cosine_all.view(-1, self.n_spk, self.sub_centers).max(dim=-1).values

            if self.margin <= 0.0:
                return F.cross_entropy(self.scale * cosine, labels), cosine.detach()

            cosine_clamped = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            idx = torch.arange(labels.size(0), device=labels.device)
            target_cos = cosine_clamped[idx, labels]
            theta = torch.acos(target_cos)
            phi = torch.cos(theta + self.margin)
            # Easy-margin monotonic fallback when theta + margin > pi
            sin_m = math.sin(self.margin)
            th = math.cos(math.pi - self.margin)
            mm = sin_m * self.margin
            phi = torch.where(target_cos > th, phi, target_cos - mm)

            logits = cosine_clamped.clone()
            logits[idx, labels] = phi
            loss = F.cross_entropy(self.scale * logits, labels)
            return loss, cosine.detach()
