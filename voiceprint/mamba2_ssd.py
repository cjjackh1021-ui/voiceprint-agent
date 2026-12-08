"""Dual-backend Mamba-2 Structured State Space Duality (SSD) and Bidirectional Mamba-2.

Uses fused Triton/CUDA kernels from ``mamba_ssm`` when running on CUDA with ``mamba_ssm``
installed, and transparently falls back to a numerically equivalent pure-PyTorch chunked
SSD implementation on CPU / macOS / hosts without CUDA extensions. Both paths share the
exact same ``state_dict`` parameter names and tensor shapes.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_MAMBA_CHUNK_SCAN = None
_CAUSAL_CONV1D = None
_MAMBA_PROBED = False


def _import_triton_ssd_abiresilient():
    """Import pure-Triton ``mamba_chunk_scan_combined`` even if Mamba-1 C++ ``.so`` has a PyTorch ABI mismatch."""
    try:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
        return mamba_chunk_scan_combined
    except Exception:
        pass
    # Fallback: locate installed mamba_ssm package directory without running mamba_ssm/__init__.py
    # (which eagerly imports Mamba-1's selective_scan_cuda C++ extension).
    for base in sys.path:
        if not base:
            continue
        pkg_root = Path(base) / 'mamba_ssm'
        ssd_file = pkg_root / 'ops' / 'triton' / 'ssd_combined.py'
        if ssd_file.is_file():
            for mod_name, mod_dir in (
                ('mamba_ssm', pkg_root),
                ('mamba_ssm.ops', pkg_root / 'ops'),
                ('mamba_ssm.ops.triton', pkg_root / 'ops' / 'triton'),
            ):
                if mod_name not in sys.modules:
                    stub = types.ModuleType(mod_name)
                    stub.__path__ = [str(mod_dir)]
                    sys.modules[mod_name] = stub
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            return mamba_chunk_scan_combined
    return None


def _probe_mamba_kernels() -> None:
    global _MAMBA_CHUNK_SCAN, _CAUSAL_CONV1D, _MAMBA_PROBED
    if _MAMBA_PROBED:
        return
    _MAMBA_PROBED = True
    try:
        _MAMBA_CHUNK_SCAN = _import_triton_ssd_abiresilient()
    except Exception:
        _MAMBA_CHUNK_SCAN = None
    try:
        from causal_conv1d import causal_conv1d_fn
        _CAUSAL_CONV1D = causal_conv1d_fn
    except Exception:
        _CAUSAL_CONV1D = None


def has_mamba_cuda_kernels() -> bool:
    """Return True if ``mamba_ssm`` Triton SSD scan kernels can be imported."""
    _probe_mamba_kernels()
    return _MAMBA_CHUNK_SCAN is not None


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Compute stable lower-triangular cumulative segment sums along the last axis.

    Input ``x`` has shape ``(..., T)``; output has shape ``(..., T, T)`` where entry
    ``(..., l, s)`` equals ``sum_{k=s+1}^{l} x[..., k]`` for ``l >= s`` and ``-inf`` for ``l < s``.
    """
    seqlen = x.size(-1)
    x_cumsum = torch.cumsum(x, dim=-1)
    diff = x_cumsum.unsqueeze(-1) - x_cumsum.unsqueeze(-2)
    mask = torch.tril(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool), diagonal=0)
    return diff.masked_fill(~mask, float('-inf'))


def ssd_chunked_pytorch(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    D: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact pure-PyTorch chunked Mamba-2 SSD scan (Dao & Gu, ICML 2024).

    Args:
        x:  ``(batch, seqlen, nheads, headdim)``
        dt: ``(batch, seqlen, nheads)`` positive time-step deltas (post-softplus)
        A:  ``(nheads,)`` negative decay rates
        B:  ``(batch, seqlen, ngroups, dstate)``
        C:  ``(batch, seqlen, ngroups, dstate)``
        chunk_size: block size ``Q`` for chunked SSD duality
        D:  optional skip connection ``(nheads,)``

    Returns:
        ``(batch, seqlen, nheads, headdim)`` in ``x.dtype``.
    """
    orig_dtype = x.dtype
    batch, seqlen, nheads, headdim = x.shape
    ngroups = B.shape[2]
    dstate = B.shape[3]
    if nheads % ngroups != 0:
        raise ValueError(f'nheads ({nheads}) must be divisible by ngroups ({ngroups})')
    heads_per_group = nheads // ngroups

    x_f = x.float()
    dt_f = dt.float()
    A_f = A.float()
    B_f = B.float()
    C_f = C.float()
    if heads_per_group > 1:
        B_f = B_f.repeat_interleave(heads_per_group, dim=2)
        C_f = C_f.repeat_interleave(heads_per_group, dim=2)

    x_dt = x_f * dt_f.unsqueeze(-1)
    dA = dt_f * A_f.view(1, 1, nheads)

    pad_len = (chunk_size - (seqlen % chunk_size)) % chunk_size
    if pad_len > 0:
        x_dt = F.pad(x_dt, (0, 0, 0, 0, 0, pad_len))
        dA = F.pad(dA, (0, 0, 0, pad_len))
        B_f = F.pad(B_f, (0, 0, 0, 0, 0, pad_len))
        C_f = F.pad(C_f, (0, 0, 0, 0, 0, pad_len))

    padded_len = seqlen + pad_len
    nchunks = padded_len // chunk_size

    x_c = x_dt.view(batch, nchunks, chunk_size, nheads, headdim)
    dA_c = dA.view(batch, nchunks, chunk_size, nheads)
    B_c = B_f.view(batch, nchunks, chunk_size, nheads, dstate)
    C_c = C_f.view(batch, nchunks, chunk_size, nheads, dstate)

    # Permute dA to (batch, nheads, nchunks, chunk_size) for cumulative sums
    dA_bhcl = dA_c.permute(0, 3, 1, 2).contiguous()
    dA_cumsum = torch.cumsum(dA_bhcl, dim=-1)

    # 1. Intra-chunk (diagonal block) outputs
    L_mat = torch.exp(_segsum(dA_bhcl))  # (batch, nheads, nchunks, Q, Q)
    y_diag = torch.einsum('bclhn,bcshn,bhcls,bcshp->bclhp', C_c, B_c, L_mat, x_c)

    # 2. End-of-chunk hidden states
    decay_states = torch.exp(dA_cumsum[..., -1:] - dA_cumsum)  # (batch, nheads, nchunks, Q)
    states = torch.einsum('bclhn,bhcl,bclhp->bchpn', B_c, decay_states, x_c)

    # 3. Inter-chunk state recurrence
    init_state = torch.zeros(batch, 1, nheads, headdim, dstate, device=x.device, dtype=torch.float32)
    states_pad = torch.cat([init_state, states], dim=1)  # (batch, nchunks+1, nheads, headdim, dstate)
    chunk_decay = F.pad(dA_cumsum[..., -1], (1, 0))  # (batch, nheads, nchunks+1)
    decay_chunk = torch.exp(_segsum(chunk_decay))  # (batch, nheads, nchunks+1, nchunks+1)
    all_states = torch.einsum('bhzc,bchpn->bzhpn', decay_chunk, states_pad)
    prev_states = all_states[:, :-1]  # (batch, nchunks, nheads, headdim, dstate)

    # 4. State-to-output (off-diagonal block) outputs
    state_decay_out = torch.exp(dA_cumsum)  # (batch, nheads, nchunks, Q)
    y_off = torch.einsum('bclhn,bchpn,bhcl->bclhp', C_c, prev_states, state_decay_out)

    y = (y_diag + y_off).reshape(batch, padded_len, nheads, headdim)[:, :seqlen]
    if D is not None:
        y = y + D.float().view(1, 1, nheads, 1) * x_f
    return y.to(orig_dtype)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return ((x.float() * rms) * self.weight.float()).to(x.dtype)


class Mamba2Core(nn.Module):
    """Single-direction Mamba-2 SSD core with CUDA/PyTorch weight-identical execution."""

    def __init__(
        self,
        d_model: int = 512,
        d_inner: int = 512,
        d_state: int = 64,
        d_conv: int = 4,
        headdim: int = 64,
        chunk_size: int = 64,
        ngroups: int = 1,
    ):
        super().__init__()
        if d_inner % headdim != 0:
            raise ValueError(f'd_inner ({d_inner}) must be divisible by headdim ({headdim})')
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.d_conv = d_conv
        self.headdim = headdim
        self.chunk_size = chunk_size
        self.ngroups = ngroups
        self.nheads = d_inner // headdim
        if self.nheads % ngroups != 0:
            raise ValueError(f'nheads ({self.nheads}) must be divisible by ngroups ({ngroups})')

        self.xbc_dim = d_inner + 2 * ngroups * d_state
        proj_dim = d_inner + self.xbc_dim + self.nheads
        self.in_proj = nn.Linear(d_model, proj_dim, bias=False)
        self.conv1d = nn.Conv1d(
            self.xbc_dim,
            self.xbc_dim,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.xbc_dim,
            bias=True,
        )

        # Standard Mamba-2 parameter initialization: log-uniform dt in [0.001, 0.1] and A in [1, 16]
        dt_init = torch.exp(torch.empty(self.nheads).uniform_(math.log(0.001), math.log(0.1)))
        dt_bias = dt_init + torch.log(-torch.expm1(-dt_init))
        self.dt_bias = nn.Parameter(dt_bias)
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1.0, 16.0)))
        self.D_skip = nn.Parameter(torch.ones(self.nheads))
        self.norm = _RMSNorm(d_inner)

    def _causal_conv_silu(self, xbc: torch.Tensor, use_cuda_kernel: bool) -> torch.Tensor:
        # xbc: (batch, seqlen, xbc_dim)
        seqlen = xbc.size(1)
        xbc_t = xbc.transpose(1, 2).contiguous()
        if use_cuda_kernel and _CAUSAL_CONV1D is not None and self.d_conv in (2, 3, 4):
            w = self.conv1d.weight.squeeze(1).to(xbc_t.dtype)
            b = self.conv1d.bias.to(xbc_t.dtype) if self.conv1d.bias is not None else None
            out = _CAUSAL_CONV1D(xbc_t, w, b, activation='silu')
            return out.transpose(1, 2).contiguous()
        out = self.conv1d(xbc_t)[:, :, :seqlen]
        return F.silu(out).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor, force_pytorch: bool = False) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``(batch, seqlen, d_model)``
            force_pytorch: if True, always run the pure-PyTorch chunked SSD path.
        Returns:
            ``(batch, seqlen, d_inner)``
        """
        batch, seqlen, _ = x.shape
        use_cuda = (not force_pytorch) and x.is_cuda and has_mamba_cuda_kernels()

        zxbcdt = self.in_proj(x)
        z, xbc, dt_raw = torch.split(zxbcdt, [self.d_inner, self.xbc_dim, self.nheads], dim=-1)
        xbc = self._causal_conv_silu(xbc, use_cuda_kernel=use_cuda)
        x_ssm, B_ssm, C_ssm = torch.split(
            xbc,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        x_heads = x_ssm.view(batch, seqlen, self.nheads, self.headdim)
        B_grp = B_ssm.view(batch, seqlen, self.ngroups, self.d_state)
        C_grp = C_ssm.view(batch, seqlen, self.ngroups, self.d_state)
        dt = F.softplus(dt_raw.float() + self.dt_bias.float()).to(x_heads.dtype)
        A = -torch.exp(self.A_log.float())

        if use_cuda and _MAMBA_CHUNK_SCAN is not None:
            pad_len = (self.chunk_size - (seqlen % self.chunk_size)) % self.chunk_size
            if pad_len > 0:
                x_in = F.pad(x_heads, (0, 0, 0, 0, 0, pad_len))
                dt_in = F.pad(dt, (0, 0, 0, pad_len))
                B_in = F.pad(B_grp, (0, 0, 0, 0, 0, pad_len))
                C_in = F.pad(C_grp, (0, 0, 0, 0, 0, pad_len))
            else:
                x_in, dt_in, B_in, C_in = x_heads, dt, B_grp, C_grp
            y_heads = _MAMBA_CHUNK_SCAN(
                x_in.contiguous(),
                dt_in.contiguous(),
                A,
                B_in.contiguous(),
                C_in.contiguous(),
                chunk_size=self.chunk_size,
                D=self.D_skip.float(),
                z=None,
                dt_bias=None,
                dt_softplus=False,
            )[:, :seqlen]
        else:
            y_heads = ssd_chunked_pytorch(
                x_heads,
                dt,
                A,
                B_grp,
                C_grp,
                chunk_size=self.chunk_size,
                D=self.D_skip,
            )

        y = y_heads.reshape(batch, seqlen, self.d_inner)
        return self.norm(y * F.silu(z))


class BiMamba2Layer(nn.Module):
    """Bidirectional Mamba-2 sequence mixer (forward + flipped backward SSD)."""

    def __init__(
        self,
        d_model: int = 512,
        d_state: int = 64,
        d_conv: int = 4,
        headdim: int = 64,
        chunk_size: int = 64,
        ngroups: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.fwd = Mamba2Core(
            d_model=d_model,
            d_inner=d_model,
            d_state=d_state,
            d_conv=d_conv,
            headdim=headdim,
            chunk_size=chunk_size,
            ngroups=ngroups,
        )
        self.bwd = Mamba2Core(
            d_model=d_model,
            d_inner=d_model,
            d_state=d_state,
            d_conv=d_conv,
            headdim=headdim,
            chunk_size=chunk_size,
            ngroups=ngroups,
        )
        self.out_proj = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor, force_pytorch: bool = False) -> torch.Tensor:
        y_fwd = self.fwd(x, force_pytorch=force_pytorch)
        y_bwd = torch.flip(
            self.bwd(torch.flip(x, dims=[1]), force_pytorch=force_pytorch),
            dims=[1],
        )
        return self.out_proj(torch.cat([y_fwd, y_bwd], dim=-1))
