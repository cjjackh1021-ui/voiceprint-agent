# VPNet-v2（ReDim-BiMamba2 + AFF → Sparse Upcycling MoE）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, test, train on Colab A100 (bilingual LibriSpeech 960h + CN-Celeb 1+2), and integrate a self-designed `VPNet-v2` (~16–18M Dense) and Sparse-Upcycled `VPNet-v2-MoE` (~31–34M total / ~19.5M active) speaker verification model with dual-backend CUDA/PyTorch Mamba-2 SSD parity, full 7-dimension `voice_eval` gating, and `CN-Celeb.E` + `ConvNeXt` ablation reports.

**Architecture:** `VPNetV2` pairs a 2D Res2Net+AFF spectrogram branch with 4 ReDimNet2-style time-pooled 2D↔1D dimension-reshaping stages driven by bidirectional Mamba-2 SSD (`voiceprint/mamba2_ssd.py`, CUDA `mamba-ssm` kernels with bit-compatible pure-PyTorch chunked SSD fallback) and SwiGLU FFN, which is losslessly upcycled into a `1 Shared + 6 Routed (Top-2)` MoE via half-channel splitting. Existing `vpnet` (v1) remains untouched while `vpnet_v2` and `vpnet_v2_moe` are registered alongside it with a non-Windows eval-only DPAPI sandbox for full Colab Linux `voice_eval` execution.

**Tech Stack:** Python 3.12+, PyTorch 2.11+, `numpy`, `scipy`, `soundfile`, `cryptography` (main repo); optional CUDA `mamba-ssm` + `causal-conv1d` and isolated `speechbrain` (Colab VM only).

**Spec:** [docs/superpowers/specs/2026-12-08-vpnet-v2-bimamba2-moe-design.md](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/docs/superpowers/specs/2026-12-08-vpnet-v2-bimamba2-moe-design.md)

## Global Constraints

- Input features MUST reuse `voiceprint.features.fbank_batch` (16 kHz, 80-dim log-mel, `N_FFT=512, HOP=160, WIN=400`, time mean-normalized); output embedding MUST be L2-normalized `192`-dim float32.
- All checkpoints MUST load via `torch.load(..., map_location='cpu', weights_only=True)` with no arbitrary Python object deserialization; new `*.pt` files stay gitignored (`.gitignore` already ignores `*.pt` except `vpnet_posttrain.pt`).
- `voiceprint/security.py` production code MUST NOT be modified; non-Windows DPAPI sandboxing is strictly confined to `voice_eval` temporary evaluation contexts.
- Main repo `requirements.txt` MUST NOT add `mamba-ssm`, `speechbrain`, `modelscope`, or `wespeaker`; `mamba-ssm` is an optional runtime acceleration import.
- Zero data leakage: training manifests MUST assert exclusion of `LibriSpeech dev-clean`, `dev-other`, `test-clean`, `test-other`, and `CN-Celeb eval/`; `PROFILES` tuning in `voiceprint/scoring.py` uses `validation` split only; `locked` split is run once at final report time.
- Colab CU budget: Stage 0 smoke `~1–2 CU` (stop immediately after); continuous A100 main chain target `45–65 CU`, hard cap `≤ 90 CU`; every run syncs checkpoints/logs (`<15 GB`) to Google Drive and stops the Colab runtime immediately on exit (`0.00/hr`).
- All existing regression tests must continue passing cleanly under `.venv/bin/python -W error -m unittest discover -s tests -v`.

## Review Focus

- **Non-multiple-of-64 & ultra-short sequences in Bi-Mamba2:** Audio clips of `1.0 s` (`T=101`, pooled `T_s=26` at stride 4) or arbitrary odd lengths must pad/truncate cleanly without leaking trailing zeros into the backward SSD scan (tested in Task 1 & Task 2).
- **fp16 checkpoint loaded on CPU (`weights_only=True`):** Exported compact `fp16` checkpoints (~35–63 MB) must load safely via `weights_only=True`, cast to `fp32` on CPU without `Half` conv/norm crashes, and produce identical `model_id` SHA-256 digests (tested in Task 3).
- **Sparse Upcycling Step-0 drift & MoE routing collapse:** Splitting a converged Dense SwiGLU (`hidden=1024`) into `1 Shared (512) + 6 Routed (512, Top-2)` must preserve output within `cos > 0.999` at zero perturbation and keep aux load-balance + router z-loss finite under `bf16` (tested in Task 2 & Task 5).
- **Data leakage & CN-Celeb2 peak disk overflow:** Manifest builder must hard-fail if any `test-clean` or `CN-Celeb eval/` path sneaks in, and streaming download must never keep raw archives on disk alongside extracted audio (tested in Task 4).
- **Non-Windows DPAPI sandbox leaking into production calls:** `_ephemeral_sandbox_dpapi_if_needed()` must always restore original `voiceprint.security` & `voiceprint.store` functions in `finally:` even when an exception occurs inside `voice_eval` (tested in Task 3).

---

### Task 1: Dual-Backend Mamba-2 SSD Core & Bidirectional Layer

**Files:**
- Create: `voiceprint/mamba2_ssd.py`
- Test: `tests/test_mamba2_ssd.py`

**Interfaces:**
- Consumes: `torch`, `torch.nn`, `torch.nn.functional`; optional `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined` and `causal_conv1d.causal_conv1d_fn`
- Produces:
  - `has_mamba_cuda_kernels() -> bool`
  - `ssd_chunked_pytorch(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, chunk_size: int = 64, D: Tensor | None = None) -> Tensor`
  - `class Mamba2Core(nn.Module)` with `__init__(self, d_model: int = 512, d_inner: int = 512, d_state: int = 64, d_conv: int = 4, headdim: int = 64, chunk_size: int = 64, ngroups: int = 1)` and `forward(self, x: Tensor, force_pytorch: bool = False) -> Tensor` (`x: (B, T, d_model) -> (B, T, d_inner)`)
  - `class BiMamba2Layer(nn.Module)` with `__init__(self, d_model: int = 512, d_state: int = 64, d_conv: int = 4, headdim: int = 64, chunk_size: int = 64)` and `forward(self, x: Tensor, force_pytorch: bool = False) -> Tensor` (`x: (B, T, d_model) -> (B, T, d_model)`)

- [ ] **Step 1: Write failing unit tests in `tests/test_mamba2_ssd.py`**

Include tests:
- `test_ssd_chunked_matches_naive_recurrent_ssm`: verifies `ssd_chunked_pytorch` against an explicit step-by-step recurrent SSM loop for `T in (17, 64, 100, 151)` (`max_abs_err < 1e-4` in fp32).
- `test_bimamba2_variable_lengths_and_backward_no_pad_leak`: checks `(B=2, T, 512)` for `T in (26, 50, 75, 101, 151)` returns exact `(B, T, 512)`, finite gradients on all params, and verifying reversing input `x` produces reversed output for symmetric fwd/bwd weights (proving backward scan never mixes right-padding into valid frames).
- `test_cuda_triton_parity_if_available`: skipped cleanly on non-CUDA/no-`mamba_ssm` hosts; when available on CUDA, asserts `BiMamba2Layer(x, force_pytorch=False)` vs `BiMamba2Layer(x, force_pytorch=True)` has `max_abs_err < 1e-3` and `cosine > 0.9999` for `T in (26, 64, 151)`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -W error -m unittest tests/test_mamba2_ssd.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'voiceprint.mamba2_ssd'`

- [ ] **Step 3: Implement `voiceprint/mamba2_ssd.py`**

Implement:
- `has_mamba_cuda_kernels()` probing `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined` lazily.
- `ssd_chunked_pytorch(x, dt, A, B, C, chunk_size=64, D=None)`: exact Mamba-2 structured state-space duality (intra-chunk lower-triangular decay matrix + chunk-end state accumulation + inter-chunk state recurrence + off-diagonal output), auto-padding `T` to a multiple of `chunk_size` and slicing back to `T`.
- `Mamba2Core`: declares all learnable parameters directly (`in_proj`, depthwise causal `conv1d`, `dt_bias`, `A_log`, `D_skip`, `RMSNorm`/`GroupNorm` over `d_inner`) so CUDA and PyTorch paths share the exact same `state_dict`. Uses `mamba_chunk_scan_combined` when `x.is_cuda and not force_pytorch and has_mamba_cuda_kernels()`, otherwise `ssd_chunked_pytorch`.
- `BiMamba2Layer`: runs `self.fwd(x)` and `torch.flip(self.bwd(torch.flip(x, dims=[1])), dims=[1])` (so padding in backward path only touches the flipped tail after reversing valid frames), concatenates `(B, T, 2 * d_inner)` and projects back via `out_proj` to `(B, T, d_model)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -W error -m unittest tests/test_mamba2_ssd.py -v`
Expected: PASS (with CUDA parity test skipped on Mac CPU and active on Colab GPU).

- [ ] **Step 5: Commit**

```bash
git add voiceprint/mamba2_ssd.py tests/test_mamba2_ssd.py
git commit -m "feat(vpnet_v2): add dual-backend Bi-Mamba2 SSD core with PyTorch fallback"
```

---

### Task 2: `VPNetV2` Architecture, `SubCenterAAMSoftmax`, & Function-Preserving Sparse Upcycling

**Files:**
- Create: `voiceprint/vpnet_v2.py`
- Test: `tests/test_vpnet_v2.py`

**Interfaces:**
- Consumes: `voiceprint.mamba2_ssd.BiMamba2Layer`
- Produces:
  - `VPNET_V2_DEFAULT_CONFIG: dict` (`n_mels=80, emb=192, d_model=512, c2d=(32, 64, 96, 128), pool_strides=(2, 2, 4, 4), mixer='bimamba2', ffn_hidden=1024, moe_stages=(), num_routed_experts=6, top_k=2`)
  - `class Res2AFF2DBlock(nn.Module)` (multi-scale 2D Res2Net + ERes2NetV2 local/global AFF)
  - `class ConvNeXt1DBlock(nn.Module)` (ablation 1D mixer matching Bi-Mamba2 param budget)
  - `class SharedRoutedMoE(nn.Module)` returning `(out: Tensor, aux: dict[str, Tensor])` with `aux['lb_loss']`, `aux['z_loss']`, `aux['expert_fraction']`
  - `class VPNetV2(nn.Module)` with:
    - `forward(self, feats: Tensor, return_aux: bool = False) -> Tensor | tuple[Tensor, dict]` (`feats: (B, 80, T) -> emb: (B, 192)` L2-normalized)
    - `config_dict(self) -> dict`
    - `count_parameters(self) -> dict[str, int]` (`total`, `active`)
  - `upcycle_dense_to_moe(dense_net: VPNetV2, moe_stages: tuple[int, ...] = (1, 2, 3), num_routed_experts: int = 6, top_k: int = 2, noise_std: float = 1e-3, seed: int = 0) -> VPNetV2`
  - `class SubCenterAAMSoftmax(nn.Module)` with `__init__(self, emb: int, n_spk: int, sub_centers: int = 3, scale: float = 32.0, margin: float = 0.2)` and `forward(self, embedding: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]` (`loss, max_subcenter_cosine`)

- [ ] **Step 1: Write failing unit tests in `tests/test_vpnet_v2.py`**

Include tests:
- `test_parameter_budgets_across_variants`: builds `VPNetV2(mixer='bimamba2')`, `VPNetV2(mixer='convnext')`, and `upcycle_dense_to_moe(...)`; asserts Dense total in `[15_000_000, 20_500_000]`, ConvNeXt total in `[15_000_000, 20_500_000]`, MoE total in `[28_000_000, 36_000_000]`, and MoE active `< 22_000_000`.
- `test_variable_length_forward_and_l2_norm`: runs `(2, 80, T)` for `T in (101, 151, 301, 501)` across Dense, ConvNeXt, and MoE; asserts output shape `(2, 192)`, L2 norm `≈ 1.0` (`atol=1e-5`), all finite, and `return_aux=True` returns finite `lb_loss`, `z_loss`, and `expert_fraction` summing to `1.0`.
- `test_upcycle_dense_to_moe_function_preserving`: creates a random Dense `VPNetV2` in eval mode, upcycles with `noise_std=0.0` (asserts output cosine `> 0.9999`, `max_abs_err < 1e-4`) and with `noise_std=1e-3` (asserts output cosine `> 0.999`, `max_abs_err < 1e-2`, and confirms routed experts have distinct weights).
- `test_subcenter_aam_softmax_margin_and_grad`: tests `margin=0.0` vs `margin=0.2` vs `margin=0.45` with `sub_centers=3`, verifying finite loss, higher loss at larger margin on same logits, and non-zero gradients to both embeddings and weights.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -W error -m unittest tests/test_vpnet_v2.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'voiceprint.vpnet_v2'`

- [ ] **Step 3: Implement `voiceprint/vpnet_v2.py`**

Implement:
- `Res2AFF2DBlock`: 4-way split 3×3 multi-scale 2D convolutions with AFF (local 1×1 conv attention + global adaptive avg-pool attention producing gate `α ∈ (0, 1)` fusing skip and transformed branch).
- `SwiGLU`: `w_gate`, `w_up`, `w_down` (`d_model -> hidden -> d_model`).
- `SharedRoutedMoE`: `shared: SwiGLU(512 -> 512 -> 512)` + `experts: nn.ModuleList([SwiGLU(512 -> 512 -> 512) for _ in range(num_routed_experts)])` + `router: nn.Linear(512, num_routed_experts, bias=False)`. Top-k softmax weights normalized to sum to 1 over the selected experts; computes Switch load-balancing loss `N * sum(f_i * P_i)` and router z-loss `mean(logsumexp(logits)^2)`.
- `ConvNeXt1DBlock`: stacked 2× depthwise-k7 + LayerNorm + GRN/MLP blocks sized to match `BiMamba2Layer` parameter count (~1.6–1.7M per stage) for clean ablation.
- `VPNetV2`: 2D stem (`s=(2,1)`) → 4 ReDim stages (`C=[32,64,96,128], F=[40,20,10,5], P=[2,2,4,4]`) with 2D→1D reshape, `AvgPool1d(P_s, ceil_mode=True)` time pooling, 1D mixer + FFN/MoE, linear upsample 1D→2D feedback scaled by learnable `gamma_s` (init `1e-2`), MFA concat on common `T/2` grid, Channel-Dependent Attentive Statistics Pooling (ASP, `attn=128`), `BN(1024) -> Linear(1024, 192, bias=False) -> BN(192) -> L2`.
- `upcycle_dense_to_moe()`: splits each dense `SwiGLU` at `s in moe_stages` along hidden dim `[0:512]` → `shared` and `[512:1024]` → all `num_routed_experts` (+ Gaussian noise `noise_std * w.std()`), preserving exact output when `noise_std == 0.0`.
- `SubCenterAAMSoftmax`: weight `(n_spk * sub_centers, emb)`, cosine reshaped `(B, n_spk, sub_centers).max(dim=-1).values`, additive angular margin applied stably in fp32 (preventing bf16 `acos` NaN).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -W error -m unittest tests/test_vpnet_v2.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add voiceprint/vpnet_v2.py tests/test_vpnet_v2.py
git commit -m "feat(vpnet_v2): implement ReDim-BiMamba2+AFF, SharedRoutedMoE upcycling, and SubCenterAAM"
```

---

### Task 3: Main Repo Integration, Safe `VPNetV2Embedder`, & Non-Windows Eval DPAPI Sandbox

**Files:**
- Modify: `voiceprint/embed.py:18-26,117-154,209-226`
- Modify: `voiceprint/scoring.py:12-21`
- Modify: `agent/cli.py:19`
- Modify: `agent/mcp_server.py:619`
- Modify: `voice_eval/dims/_sandbox.py` (append shared `ephemeral_sandbox_dpapi_if_needed`)
- Modify: `voice_eval/dims/simulation.py:37-73,116` (import shared helper)
- Modify: `voice_eval/audit.py:40-66` (wrap `security_checks()` in `ephemeral_sandbox_dpapi_if_needed()` on non-Windows)
- Modify: `voice_eval/runner.py:454-460` (enter `ephemeral_sandbox_dpapi_if_needed()` inside `run_split`)
- Modify: `voice_eval/__main__.py:32,47`
- Modify: `voice_eval/isolated_worker.py:250-272`
- Modify: `voice_eval/tune.py:55`
- Test: `tests/test_vpnet_v2_integration.py`

**Interfaces:**
- Consumes: `voiceprint.vpnet_v2.VPNetV2`, `voiceprint.features.fbank_batch`, `voiceprint.features.mel_matrix`
- Produces:
  - `VPNET_V2_CKPT = CKPT_DIR / 'vpnet_v2.pt'`
  - `VPNET_V2_MOE_CKPT = CKPT_DIR / 'vpnet_v2_moe.pt'`
  - `class VPNetV2Embedder(Embedder)` accepting `(checkpoint: Path, name: str = 'vpnet_v2')`
  - `load_embedder(name: str)` supporting `'vpnet_v2'` and `'vpnet_v2_moe'` (plus existing `'auto'`, `'stats'`, `'vpnet'`, `'ecapa'`)
  - `ephemeral_sandbox_dpapi_if_needed()` in `voice_eval/dims/_sandbox.py`
  - `PROFILES['vpnet_v2']` and `PROFILES['vpnet_v2_moe']` in `voiceprint/scoring.py`

- [ ] **Step 1: Write failing integration tests in `tests/test_vpnet_v2_integration.py`**

Include tests:
- `test_vpnet_v2_embedder_fp16_weights_only_cpu_and_short_long_audio`: exports a tiny/full `VPNetV2` and `VPNetV2-MoE` checkpoint in `fp16` to a temp file, loads via `VPNetV2Embedder(ckpt, name=...)` on CPU (`weights_only=True`), runs on a `1.2 s` wav (no zero-pad path) and a `7.0 s` wav (3-crop 5.0 s path), asserts `(192,)` L2-normalized finite embeddings and SHA-256 `model_id`.
- `test_load_embedder_missing_v2_checkpoint_raises_clear_error`: asserts `load_embedder('vpnet_v2')` / `load_embedder('vpnet_v2_moe')` raises `FileNotFoundError` pointing to expected path when checkpoint absent, and `load_embedder('vpnet')` stays unaffected.
- `test_dpapi_sandbox_restores_on_exception_and_audit_passes`: on non-Windows, verifies `ephemeral_sandbox_dpapi_if_needed()` restores `voiceprint.security.dpapi_protect` & `voiceprint.store.dpapi_protect` after an exception inside the `with` block, and verifies `voice_eval.audit.run_all()['ok']` is `True`.
- `test_cli_and_eval_argparsers_accept_v2_embedders`: verifies `--embedder vpnet_v2` and `--embedder vpnet_v2_moe` are accepted by `agent/cli.py`, `agent/mcp_server.py`, `voice_eval/__main__.py`, `voice_eval/isolated_worker.py`, and `voice_eval/tune.py`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -W error -m unittest tests/test_vpnet_v2_integration.py -v`
Expected: FAIL with `ImportError` / `ValueError: unknown embedder`

- [ ] **Step 3: Implement `VPNetV2Embedder`, CLI/eval registration, and shared DPAPI eval sandbox**

- In `voiceprint/embed.py`:
  - Add `VPNET_V2_CKPT`, `VPNET_V2_MOE_CKPT`, and `VPNetV2Embedder(checkpoint, name='vpnet_v2')`.
  - Validate `state.get('arch') == 'vpnet_v2'`, `config['emb'] == 192`, `config['n_mels'] == 80`; build `VPNetV2(**config)`, load `state['model']` (casting weights to fp32 when `device.type == 'cpu'`), compute `model_id = file_digest(str(checkpoint))`.
  - `_embed(path)`: `win = 5 * SR`; if `len(wav) <= win`: single full-length pass (no zero-pad); else 3 crops `[0, (N-win)//2, N-win]`, mean-pool and L2-normalize.
  - Register `'vpnet_v2'` and `'vpnet_v2_moe'` in `load_embedder()`.
- In `voiceprint/scoring.py`: add initial `'vpnet_v2'` and `'vpnet_v2_moe'` entries in `PROFILES` (marked with comment as placeholder until calibrated on `validation` via `voice_eval.tune`).
- Move `_ephemeral_sandbox_dpapi_if_needed` → `ephemeral_sandbox_dpapi_if_needed` in `voice_eval/dims/_sandbox.py` (keep alias in `simulation.py`), and apply it in `voice_eval/audit.py::security_checks()` and `voice_eval/runner.py::run_split()` (never modifying `voiceprint/security.py`).
- Extend `--embedder` choices in `agent/cli.py`, `agent/mcp_server.py`, `voice_eval/__main__.py`, `voice_eval/isolated_worker.py` (support `checkpoint` override for `vpnet_v2` & `vpnet_v2_moe`), and `voice_eval/tune.py`.

- [ ] **Step 4: Run new tests AND full existing regression suite**

Run: `.venv/bin/python -W error -m unittest discover -s tests -v`
Expected: ALL tests PASS with zero warnings.

- [ ] **Step 5: Commit**

```bash
git add voiceprint/embed.py voiceprint/scoring.py agent/cli.py agent/mcp_server.py voice_eval/ tests/test_vpnet_v2_integration.py
git commit -m "feat(integration): wire vpnet_v2/moe embedders and non-Windows eval DPAPI sandbox"
```

---

### Task 4: Bilingual Streaming Data Prep, Zero-Leakage Manifest, & Online Augmentation Pipeline

**Files:**
- Create: `training/__init__.py`
- Create: `training/data_prep.py`
- Test: `tests/test_training_data_prep.py`

**Interfaces:**
- Consumes: `voiceprint.features.SR`, `soundfile`, `numpy`, `scipy.signal`, `torch`
- Produces:
  - `FORBIDDEN_PATH_TOKENS: tuple[str, ...]` (`'dev-clean'`, `'dev-other'`, `'test-clean'`, `'test-other'`, `'/eval/'`, `'\\eval\\'`)
  - `build_bilingual_manifests(libri_root: Path | None, cnceleb_root: Path | None, out_dir: Path, forbidden_speakers: set[str] | None = None) -> dict` (writes `train_manifest.jsonl`, `mini_val_trials.jsonl`, `speakers.json`; raises `ValueError` on any forbidden path or speaker overlap)
  - `stream_download_openslr(data_root: Path, include_cnceleb: bool = True, include_aug: bool = True) -> dict[str, Path]` (streams `curl -sL | tar -xz` with zero retained tarballs to keep peak disk `< 145 GB`)
  - `simulate_telephone_8khz_mulaw(wav: np.ndarray, sr: int = 16000) -> np.ndarray`
  - `apply_spec_augment(feat: Tensor, rng: np.random.Generator, freq_masks: int = 2, max_f: int = 8, time_masks: int = 2, max_t: int = 15) -> Tensor`
  - `class BilingualSpeakerDataset(Dataset)` with `__init__(self, manifest_path: Path, speakers_path: Path, *, seconds: float = 3.0, max_utts_per_speaker: int = 60, speed_perturb: bool = True, aug_prob: float = 0.7, phone_prob: float = 0.15, short_crop_prob: float = 0.2, musan_files: dict[str, list[str]] | None = None, rir_files: list[str] | None = None, seed: int = 0)` and `set_epoch(self, epoch: int)` (resamples balanced per-speaker subset deterministically per epoch)

- [ ] **Step 1: Write failing unit tests in `tests/test_training_data_prep.py`**

Include tests:
- `test_manifest_rejects_test_clean_and_cnceleb_eval_leakage`: builds synthetic folder trees containing `test-clean` or `CN-Celeb_flac/eval/` and asserts `build_bilingual_manifests` raises `ValueError`.
- `test_manifest_builds_balanced_dataset_and_3x_speed_perturb_labels`: builds a clean synthetic bilingual tree (6 speakers × 10 wavs), verifies `set_epoch(e)` caps utterances per speaker (`max_utts_per_speaker=4`), and verifies 3× speed perturbation maps `0.9x / 1.0x / 1.1x` into 3 disjoint label ranges `[0..N-1]`, `[N..2N-1]`, `[2N..3N-1]`.
- `test_telephone_8khz_mulaw_and_spec_augment`: checks `simulate_telephone_8khz_mulaw` preserves length and finite bounds in `[-1, 1]`, and `apply_spec_augment` masks without introducing NaNs.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -W error -m unittest tests/test_training_data_prep.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'training'`

- [ ] **Step 3: Implement `training/data_prep.py`**

Implement:
- `build_bilingual_manifests`: scans `LibriSpeech/train-{clean-100,clean-360,other-500}` and `CN-Celeb_flac/data` + `CN-Celeb2_flac/data`, strictly asserts none match `FORBIDDEN_PATH_TOKENS` or `forbidden_speakers`, holds out a small deterministic mini-val set (e.g., 20 train-excluded LibriSpeech speakers from `train-other-500` or 40 CN-Celeb dev speakers excluded from training labels) to track open-set EER every 5 epochs without ever touching `test-clean` or `CN-Celeb.E`.
- `stream_download_openslr`: uses `subprocess` `curl -fSL <url> | tar -xz -C <dest>` for `train-clean-100`, `train-clean-360`, `train-other-500`, `cn-celeb_v2`, `cn-celeb2_v2` (piping split parts directly `cat/curl ... | tar -xz` without storing archives), `musan`, and `rirs_noises`, checking idempotent `.done` markers.
- `BilingualSpeakerDataset`: deterministic per-epoch balanced speaker sampling (`max_utts_per_speaker=60` → ~300k utts/epoch on full corpus), online 3× speed perturbation via `scipy.signal.resample_poly`, online RIR convolution, MUSAN noise/music/babble mixing, `simulate_telephone_8khz_mulaw`, and variable-length batch collation (bucketed or per-batch random short duration `1.2–2.0 s` @ 20% probability so batches never mix zero-padding into short clips).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -W error -m unittest tests/test_training_data_prep.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add training/__init__.py training/data_prep.py tests/test_training_data_prep.py
git commit -m "feat(training): add streaming bilingual data prep, leakage guards, and 3D-Speaker augmentations"
```

---

### Task 5: Three-Stage BF16 Trainer, `CN-Celeb.E` Evaluator, & Continuous Colab Orchestrator

**Files:**
- Create: `training/train_v2.py`
- Create: `training/eval_cnceleb.py`
- Create: `training/colab_pipeline.py`
- Test: `tests/test_training_pipeline_smoke.py`

**Interfaces:**
- Consumes: `voiceprint.vpnet_v2.*`, `training.data_prep.*`, `voiceprint.embed.VPNetV2Embedder`, `voice_eval.dims.task.{compute_eer, compute_mindcf}`
- Produces:
  - `export_inference_checkpoint(net: VPNetV2, out_path: Path, *, dtype: str = 'fp16', meta: dict) -> Path` (atomic write, `weights_only=True` safe payload with `arch='vpnet_v2'`, `config=net.config_dict()`, `dtype`, `model`, `meta`)
  - `train_stage(cfg: dict) -> dict` (CLI entry `python -m training.train_v2 --stage dense|upcycle|lmft ...` supporting Drive checkpoint resume, BF16 AMP, Sub-Center AAM margin schedule, MoE aux losses + expert entropy/max-share logging, wall-time/CU budget guard, and mini-val EER evaluation)
  - `evaluate_cnceleb_trials(embedder, trials_path: Path, enroll_dir: Path, test_dir: Path, max_trials: int | None = None) -> dict` (CLI entry `python -m training.eval_cnceleb ...`)
  - `training/colab_pipeline.py` (`--mode smoke` for Stage 0 L4/T4 validation; `--mode full` for single continuous A100 session running data prep → Stage 1 Dense [40ep, auto-extending to 60ep if mini-val EER improves >5% within CU budget] → Stage 2 MoE Upcycling → Stage 3 5s LMFT → ConvNeXt ablation → `CN-Celeb.E` + full `voice_eval` 7-dim gate & isolated `ECAPA` comparison → Drive sync)

- [ ] **Step 1: Write failing smoke tests in `tests/test_training_pipeline_smoke.py`**

Include tests:
- `test_train_dense_upcycle_lmft_and_export_roundtrip_cpu`: on a tiny synthetic bilingual dataset (4 speakers × 6 wavs) using a small `VPNetV2` config (`d_model=64, c2d=(8,16,16,32), ffn_hidden=128`), runs 1 epoch `dense` → resumes from `latest.pt` → runs 1 epoch `upcycle` (verifying `expert_fraction` & `lb_loss` logged) → runs 1 epoch `lmft` → exports `fp16` checkpoint → loads it via `VPNetV2Embedder` and produces valid `(192,)` embeddings.
- `test_eval_cnceleb_trials_on_synthetic_pairs`: runs `evaluate_cnceleb_trials` on synthetic enroll/test wavs + trial list, asserting finite `eer` and `min_dcf_norm` in `[0.0, 1.0]`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -W error -m unittest tests/test_training_pipeline_smoke.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `training/train_v2.py`, `training/eval_cnceleb.py`, and `training/colab_pipeline.py`**

- `training/train_v2.py`:
  - Supports `--stage dense|upcycle|lmft`, `--mixer bimamba2|convnext`, `--init-from`, `--resume`, `--drive-dir`, `--max-cu-budget` (tracks elapsed GPU hours × configured CU/hr rate and saves cleanly before breaching cap).
  - Margin warmup in `dense`: `0.0` for epochs `0..2`, linear ramp `0.0 -> 0.20` over epochs `3..9`, `0.20` thereafter; `lmft`: fixed `0.45`, SpecAugment off, `seconds=5.0`.
  - Computes and logs MoE `max_expert_share` and normalized routing entropy per stage; warns if `max_expert_share > 0.35`.
  - Atomic checkpoint save (`tmp` + `os.replace`) copied immediately to `drive_dir/checkpoints/{run_name}/`.
- `training/eval_cnceleb.py`:
  - Computes speaker enrollment centroid embeddings (average of L2-normalized enroll utterances → L2-normalize), scores all `CN-Celeb.E` trial pairs via batched matrix multiply (handles 3.48M pairs in seconds), reports EER and `minDCF (p_target=0.01)` in JSON + Markdown.
- `training/colab_pipeline.py`:
  - `--mode smoke`: verifies CUDA `mamba-ssm` vs PyTorch SSD parity (`cos > 0.9999`), runs 2-epoch synthetic/mini-shard smoke + Drive resume test, exits cleanly.
  - `--mode full`: executes the entire continuous A100 chain in order, downloads `LibriSpeech test-clean` ONLY after all training stages complete, runs `voice_eval audit/build/tune(validation)/run(validation,locked)/compare` + `eval_cnceleb` + `sim-bench` (installing `speechbrain` into a separate venv `/content/venv_ecapa` or isolated step for `ecapa` comparison), and syncs all exports + reports to Google Drive.

- [ ] **Step 4: Run smoke tests and full local regression suite**

Run: `.venv/bin/python -W error -m unittest discover -s tests -v`
Expected: ALL tests PASS with zero warnings.

- [ ] **Step 5: Commit**

```bash
git add training/train_v2.py training/eval_cnceleb.py training/colab_pipeline.py tests/test_training_pipeline_smoke.py
git commit -m "feat(training): add 3-stage BF16 trainer, CN-Celeb.E evaluator, and Colab orchestrator"
```

---

### Task 6: Colab Execution (Stage 0 Smoke → Continuous A100 Chain → Reports, Calibration & Auto-Shutdown)

**Files:**
- Modify: `voiceprint/scoring.py` (update `PROFILES['vpnet_v2']` & `PROFILES['vpnet_v2_moe']` from `validation`-only `voice_eval.tune`)
- Create: `reports/voice_eval/vpnet_v2_ablation_report.md`
- Local gitignored weights downloaded from Colab/Drive: `voiceprint/checkpoints/vpnet_v2.pt`, `voiceprint/checkpoints/vpnet_v2_moe.pt`

**Interfaces:**
- Consumes: `colab-monitor` MCP tools (`create_colab_runtime`, `run_colab_shell`, `colab_upload_file`, `colab_download_file`, `stop_colab_runtime`, `get_colab_status`) and Tasks 1–5 code
- Produces: trained `fp16` weights (`vpnet_v2.pt`, `vpnet_v2_moe.pt`), calibrated `PROFILES`, full 7-dim English gate reports (`validation` + one-shot `locked`), Chinese `CN-Celeb.E` benchmark report, `ConvNeXt` vs `Bi-Mamba2` ablation report, and `0.00/hr` confirmed Colab status.

- [ ] **Step 1: Stage 0 Colab Smoke & CUDA Parity Verification (`~1–2 CU`, L4/T4)**

- Provision `L4` (or `T4`) via `create_colab_runtime`, mount Google Drive, sync repo code, install matching prebuilt `mamba-ssm` + `causal-conv1d` wheel.
- Run `pytest`/unittest `tests/test_mamba2_ssd.py` (confirming CUDA Triton vs PyTorch SSD parity `cos > 0.9999` NOT skipped!) and `python -m training.colab_pipeline --mode smoke`.
- **Immediately call `stop_colab_runtime`** and confirm `get_colab_status` shows `Rate: 0.00/hr`.

- [ ] **Step 2: Launch Continuous A100 Main Training, Ablation & Cloud Eval Chain (`45–65 CU` target, `≤ 90 CU` hard cap)**

- Provision `A100` via `create_colab_runtime`, mount Google Drive (`/content/drive/MyDrive/voiceprint-v2/`), install `mamba-ssm` + `causal-conv1d`.
- Run `python -m training.colab_pipeline --mode full --drive-dir /content/drive/MyDrive/voiceprint-v2 --max-cu-budget 90`.
- Monitor stage gates (Stage 1 Dense → optional 60ep extension if EER improves >5% within budget → Stage 2 MoE Upcycling with max expert share < 35% → Stage 3 5s LMFT → ConvNeXt ablation → `CN-Celeb.E` + full `voice_eval` 7-dim gate + `sim-bench`).

- [ ] **Step 3: Retrieve Exports & Reports and Immediately Shut Down Colab Runtime**

- Download `vpnet_v2.pt`, `vpnet_v2_moe.pt`, `tune_validation.json`, `voice_eval` comparison reports, and `cnceleb_eval.json` locally via `colab_download_file` (confirming copies also exist on Google Drive).
- **Call `stop_colab_runtime`** and call `get_colab_status` to verify `Active: 0` and `Rate: 0.00/hr`.

- [ ] **Step 4: Apply `validation`-Only ZT-Norm Profile, Assemble Final Report & Verify Locally**

- Update `PROFILES['vpnet_v2']` and `PROFILES['vpnet_v2_moe']` in `voiceprint/scoring.py` using the `validation`-split `voice_eval.tune` outputs.
- Write `reports/voice_eval/vpnet_v2_ablation_report.md` summarizing the full 5-way comparison (`VPNet-v1`, `VPNet-v2-ConvNeXt`, `VPNet-v2`, `VPNet-v2-MoE`, `ECAPA-TDNN`) across English 7-dim gate (`validation` + `locked`), 7-axis robustness, Chinese `CN-Celeb.E`, and Mac CPU / CUDA Warm RTF.
- Run local verification: `.venv/bin/python -W error -m unittest discover -s tests -v` + `.venv/bin/python -W error -m voice_eval sim-bench --embedder vpnet_v2 --synthesizer acoustic` + `git status` (confirming zero `.pt` bloat tracked in git).

- [ ] **Step 5: Commit Final Calibration & Documentation**

```bash
git add voiceprint/scoring.py README.md
git commit -m "chore(vpnet_v2): calibrate validation ZT-Norm profiles and document VPNet-v2 results"
```
