# VPNet-v2（ReDim-BiMamba2 + AFF → Sparse Upcycling MoE）自研声纹大模型设计文档

- **日期**：2026-12-08
- **状态**：已批准（Approved 2026-12-08）
- **目标仓库**：`voiceprint-agent`
- **工作规模**：完整项目级升级（新自研多阶段模型架构 + CUDA/CPU 双后端等价算子 + Colab A100 中英双语全量训练与消融管线 + 主仓无破坏集成与七维门禁验证）

---

## 1. 背景与动机（Intent & The Why）

当前主仓的自研声纹模型 [voiceprint/vpnet.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/vpnet.py)（`VPNet-v1`）是一个仅 **38.8 万参数（0.39M）** 的纯 1D 空洞 TCN 网络，训练语料也只覆盖了 LibriSpeech `train-clean-100` 的 251 位说话人（每人 16 条，仅高斯白噪声增强），开发集闭集准确率约 `63.9%`。它虽然轻巧、能跑通全仓流程，但在开集 EER、短语音（1.0–1.5 s）、8 kHz 电话信道和强噪/混响下与外部预训练基线（SpeechBrain `ECAPA-TDNN`，~20.8M）存在明显代差，也无法胜任中文真实语音场景。

随着 Google Colab 云端 GPU 算力（账户当前可用 **179.05 CU**，支持 **A100 / L4 / T4**）就位，本项目希望**从零自训**一套架构足够前沿、工程足够扎实、且具备清晰演进与消融叙事的「自研声纹大模型」：

1. **在架构上对齐 2025–2026 最前沿声纹范式**：融合 **ReDimNet2（Interspeech 2026）** 的 2D↔1D 时间池化维度重塑、**阿里 3D-Speaker ERes2NetV2** 的 AFF 多尺度局部/全局特征融合、**MASV / Mamba-2（SSD）** 的线性复杂度双向状态空间建模（CUDA 自定义算子加速 + 纯 PyTorch 等价回退），以及 **MECT（2026.09）** 启发的函数保持型 **Sparse Upcycling 稀疏 MoE**。
2. **在数据与训练上采用工业级双语配方**：摆脱 251 人小样本瓶颈，使用中英双语开源大规模语料 + 3D-Speaker 工业级增强与大 Margin 后训练，真正释放 16M→32M 参数的开集表征能力。
3. **在系统上实现无破坏共存演进**：完整接入现有 `voiceprint-agent` 的安全加载、ZT-Norm 校准与七维三级发布门禁体系，产出可复现的中英双榜单与消融报告，用于项目核心能力升级与对外技术展示。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals, Anti-Goals）

### Goals（成功标准）
1. **双轨精度达标**：
   - 在项目现有英文七维门禁（[voice_eval/protocol.json](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/protocol.json) `validation` split）上，Tier 1 红线 100% 通过，Tier 2 相对 `vpnet`（v1）取得大幅显著提升，并**逼近或超越 SpeechBrain `ECAPA-TDNN`**（尤其在 `1.0s/1.5s` 短语音、8 kHz 信道、混响与多噪声轴上表现强劲）；`locked` split 仅作最终一次性报告、绝不参与调参。
   - 在标准中文声纹评测集 **`CN-Celeb.E`**（跨场景、多体裁中文真实语音）上报告独立 EER / minDCF，验证中英双语通用能力。
2. **双形态自研架构与清晰消融证据**：
   - 交付 `VPNet-v2`（稠密版，~16M–18M）与 `VPNet-v2-MoE`（Sparse Upcycling 稀疏版，总参 ~32M–34M / 激活 ~16M–18M），并在同数据同配方下完成 1 组核心架构消融（`ReDim-ConvNeXt` vs `ReDim-BiMamba2`），形成 `VPNet-v1 (0.39M) → VPNet-v2-ConvNeXt (~16M) → VPNet-v2-BiMamba2 (~16M) → VPNet-v2-MoE (~33M/激活17M)` + 外部基线 `ECAPA-TDNN` 的完整实验对照表。
3. **跨平台安全可用**：
   - 同一份 `weights_only=True` checkpoint 在 Colab / Windows NVIDIA GPU 上自动启用 `mamba-ssm` / Triton CUDA 自定义核，在 macOS / 无卡 CPU 上自动回退至数学等价的纯 PyTorch 分块 SSD 实现；主仓现有全部 `unittest` 零警告、零回归。

### Non-Goals（明确不做）
- 不替换或删除原有 `vpnet`（v1）权重和代码路径；不做强制覆盖。
- 不引入重型第三方推理框架（如 `speechbrain`、`modelscope`、`wespeaker`）到主仓默认 `requirements.txt` 中；`mamba-ssm` 仅作为可选 CUDA 加速依赖。
- 不做 100M+ 超大自监督语音基座（如 WavLM-Large 全量微调）或 100ms 因果流式重写（本轮聚焦离线/短窗高精度声纹表征，流式改造留作后续独立课题）。
- 不进行 RDINO / SDPN 无监督预训练（在已有 1,500h 全标注双语语料下，算力优先投入有监督 + Sparse Upcycling + LMFT + 核心架构消融）。

### Anti-Goals（即使技术跑通也视为失败的红线）
- **数据泄漏**：训练或调参阶段读取 `LibriSpeech dev-clean / test-clean` 或 `CN-Celeb.E` 评测音频。
- **MoE 路由坍塌**：Upcycling 后的 MoE 专家负载严重倾斜（如单个专家吃掉 >70% token）或指标不如同预算稠密模型。
- **CUDA 与 CPU 数值漂移**：同一份权重在 CUDA `mamba-ssm` 核与纯 PyTorch SSD 回退路径下输出嵌入余弦相似度低于 `0.9999`（fp32 下最大绝对误差超过 `1e-3`）。
- **算力失控或产物丢失**：Colab 运行结束后忘记停机导致空烧 CU，或未同步 Google Drive 导致 VM 回收丢权重。
- **污染 Git 仓库**：把几十 MB 的新 `.pt` 模型权重或原始音频提交进 Git 历史。

---

## 3. 硬约束（Constraints）

1. **输入输出接口契约**：
   - 沿用 [voiceprint/features.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/features.py) 的 `16 kHz`、`80`-dim Log-Mel（`N_FFT=512, HOP=160, WIN=400`，逐句时间均值归一化），输出 L2 归一化 `192`-dim 浮点嵌入向量，与现有模板加密、ZT-Norm 队列及 `model_id`（checkpoint SHA-256）机制完全对齐。
2. **安全加载契约**：
   - 所有模型加载必须使用 `torch.load(..., map_location='cpu', weights_only=True)`，checkpoint 仅包含张量与基础标量/字典元数据，绝不允许反序列化任意 Python 对象。
3. **评测门禁与防过拟合约束**：
   - 严格遵守 [voice_eval/protocol.json](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/protocol.json)：ZT-Norm 参数（`PROFILES`）只在 `validation` split 上通过 `voice_eval.tune` 标定；`locked` split 只在最终报告时跑一次。
   - 关注 Tier 3 观察项（Warm RTF、RSS 内存、鲁棒性各轴），虽然 Tier 3 为告警而非硬拒，但应控制激活参数在 ~16M–18M 内，避免 CPU 推理不可用。
4. **Colab 算力与存储纪律**：
   - **弹性预算目标：默认 45–65 CU，硬顶不超过 ~90 CU**（账户余额 179.05 CU；冒烟阶段用 L4/T4 仅耗 1–2 CU；若 Stage 1 验证 EER 仍在显著下降允许追加轮次全力冲刺 `ECAPA-TDNN` 基线）。
   - **Drive 轻量持久化（<15 GB）+ 单次连续 A100 链式会话**：Google Drive 仅存放 manifests、每 epoch 实时同步的 checkpoints、训练日志与导出权重（绝不塞入 125+ GB 原始语料）；正式训练采用**单次连续 A100 会话**，用流式 `curl | tar` 一次性将数据解压到本地 NVMe SSD，串联执行 `Stage 1 → Stage 2 → Stage 3 → 云端评测/消融`，避免跨阶段反复停机重下空烧 I/O CU；整条链结束后**立刻调用 `stop_colab_runtime` 并确认 burn rate 为 `0.00/hr`**。
5. **非 Windows 评测沙箱约束**：
   - 严格保持 `voiceprint/security.py` 生产逻辑零改动；为支持在 Colab Linux 上闭环跑完完整七维门禁（含 `voice_eval audit/run/compare`），仅在 `voice_eval` 评测层复用 [voice_eval/dims/simulation.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/dims/simulation.py) 已有的 `_ephemeral_sandbox_dpapi_if_needed()` 临时沙箱模式（仅作用于非 Windows 评测临时目录）。
6. **Git 仓库约束**：
   - `.gitignore` 已默认忽略除 `vpnet_posttrain.pt` 外的全部 `*.pt`；新模型交付权重默认导出紧凑 `fp16`（约 32–65 MB）存放于本地 `voiceprint/checkpoints/` 与 Google Drive / GitHub Release，不提交至 Git。

---

## 4. 方案比选与最终决策（Approaches）

在头脑风暴与逐层解构中，我们评估了四类代表性架构方案：

| 候选路线 | 核心结构 | 优势 | 劣势 / 风险 | 结论 |
|---|---|---|---|---|
| **方案 1（已选）：渐进双形态 `ReDim-BiMamba2 + AFF → Sparse Upcycling MoE`** | ReDimNet2 2D↔1D 时间池化骨干 + ERes2NetV2 AFF 多尺度融合 + 双向 Mamba-2（CUDA 核 + PyTorch SSD 回退）→ 函数保持型 Sparse Upcycling 扩展为 Shared+Routed 稀疏 MoE | 融合 2026 最新三大范式（ReDimNet2 + Mamba-2 + MoE）；先稳训稠密再扩展 MoE 彻底规避冷启动坍塌；天然产出完整三代消融表 | 实现和验证需保证双后端数值等价及 Upcycling 稳定 | **采纳** |
| **方案 2：纯稠密 `ReDim-BiMamba2 + AFF`** | 同方案 1 第一阶段，不做 MoE 扩展 | 工程最简、收敛最稳、CPU 内存更小 | 缺少 2026.09 MECT 稀疏大模型叙事和参数量级跨越（停留在 16M） | 作为方案 1 的 Stage 1 里程碑保留 |
| **方案 3：端到端冷启动 MoE / MECT-Mamba** | 从第 1 epoch 起即带稀疏 MoE，或放弃 2D↔1D 改用 CNN+Transformer/Mamba+MoE | 一步到位 | 中英混合语料冷启动 MoE 极易路由坍塌；若放弃 2D↔1D 则削弱 8 kHz 与短语音频域归纳偏置 | 放弃 |
| **方案 4：纯 3D-Speaker 经典骨干复现（ERes2NetV2 / CAM++）** | 纯 CNN/TDNN 工业经典架构从头训 | 最稳妥、社区配方现成 | 架构属于 2023–2024 代际，创新展示度不足 | 仅吸收其 **AFF 模块** 与 **工业训练配方** |

---

## 5. 核心模型架构规格（Architecture Specification）

### 5.1 模块总览与张量流（`VPNetV2`）

输入：`feats ∈ R^(B, 80, T)`（16 kHz、100 fps Log-Mel；训练主窗 3.0 s → `T=301`，LMFT 5.0 s → `T=501`，推理支持任意变长 `T ≥ 50`）。

```text
Input (B, 80, T)
  └─► Unsqueeze -> (B, 1, 80, T)
  └─► Stem2D: Conv2d(1→32, k=3, s=(2,1), p=1) + BN + SiLU ──► x2d: (B, 32, 40, T)

For stage s in [0, 1, 2, 3]:
  [2D Stream]
    1. Stage Downsample (s > 0): Conv2d(C_{s-1}→C_s, k=3, s=(2,1), p=1) + BN + SiLU
       (Channels C_s = [32, 64, 96, 128]; Freq F_s = [40, 20, 10, 5]; Time T kept intact)
    2. 2 × Res2AFF2DBlock(C_s, scale=4):
       - 多尺度分组 3×3 卷积（Res2Net 分支）
       - ERes2NetV2 风格 AFF（局部点卷积注意力 + 全局池化注意力加权融合残差与当前分支）

  [Time-Pooled 2D → 1D Dimension Reshape (ReDimNet2 核心)]
    3. Flatten C×F: (B, C_s, F_s, T) → (B, C_s·F_s, T)
       (C_s·F_s = [1280, 1280, 960, 640])
    4. 1D Channel Project: Conv1d(C_s·F_s → D=512, k=1) + LayerNorm
    5. Time Pooling: AvgPool1d / Strided Depthwise Conv1d with stride P_s = [2, 2, 4, 4]
       → x1d: (B, 512, T_s), where T_s = ceil(T / P_s)
       (避免高维 1D 通道下的算力爆炸，同时为 Bi-Mamba2 提供紧凑序列长度)

  [1D Sequence Modeling + FFN / MoE]
    6. Sequence Mixer (可配置切换以支持消融):
       - 主线 (`mixer='bimamba2'`): PreNorm + BiMamba2Layer(d_model=512, d_state=64, d_conv=4, headdim=64, chunk_size=64) + Residual
       - 消融 (`mixer='convnext'`): PreNorm + ConvNeXt1DBlock(d_model=512, k=7, grn=True) + Residual（匹配相同参数量）
    7. Channel Mixer (FFN / Sparse MoE):
       - Dense 模式 (`VPNet-v2`): PreNorm + SwiGLU(512 → 1024 → 512) + Residual
       - MoE 模式 (`VPNet-v2-MoE`, 仅 s ∈ {1, 2, 3} 或 {2, 3}, 见 5.3): PreNorm + SharedRoutedMoE + Residual
    8. Save stage 1D representation `h_s` (upsampled to common time grid T/2) for MFA

  [Time-Upsampled 1D → 2D Residual Feedback]
    9. Project back: Conv1d(512 → C_s·F_s, k=1)
   10. Linear Upsample: (B, C_s·F_s, T_s) → (B, C_s·F_s, T)
   11. Reshape to (B, C_s, F_s, T) + learnable LayerScale γ_s (init 1e-2) → Add back to x2d

[Multi-Stage Aggregation & Embedding Head]
  └─► Concat MFA: [h_0, h_1, h_2, h_3] along channel → (B, 2048, T/2)
  └─► Conv1d(2048 → 512, k=1) + BN + SiLU
  └─► Channel-Dependent Attentive Statistics Pooling (ASP, attn_dim=128) → (B, 1024)
  └─► BN1d(1024) → Linear(1024 → 192, bias=False) → BN1d(192) → L2 Normalize
  └─► Output embedding ∈ R^(B, 192)
```

### 5.2 双向 Mamba-2（Bi-Mamba2）与 CUDA/CPU 双后端等价设计

新建独立模块 `voiceprint/mamba2_ssd.py`，实现单个共享参数结构的 `Mamba2Core` 与双向封装 `BiMamba2Layer`：

- **双向设计（避免参数膨胀）**：
  - 将输入 `x ∈ R^(B, T, D)`（`D = 512`）分别送入前向 `Mamba2Core(d_model=512, d_inner=512, d_state=64, headdim=64, d_conv=4)` 与时间翻转后的后向 `Mamba2Core`（每个方向 `expand=1`，双向合起来总内部宽度 `2×512 = 1024`，等价于标准 `expand=2` 的容量），再通过门控残差线性层 `out_proj(cat([y_fwd, flip(y_bwd)]))` 融合回 `D = 512`。
  - **为什么不用单向 Mamba**：声纹是整句级（utterance-level）非因果表征任务，双向扫描确保句首帧同样能感知整句全局韵律与信道统计。
- **双后端无缝切换契约（同一份 `state_dict`）**：
  - 全部可学习参数（`in_proj`、`conv1d`、`dt_bias`、`A_log`、`D_skip`、`norm`、`out_proj`）均由我们自己的 `Mamba2Core` 直接声明为标准 `nn.Parameter` / `nn.Module`。
  - **CUDA 加速路径**：当 `x.is_cuda` 且环境已安装 `mamba_ssm` 时，直接调用 `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined`（以及可选 `causal_conv1d_fn`）执行 Triton/CUDA 融合核。
  - **纯 PyTorch 分块 SSD 回退路径**：当运行在 macOS / CPU / MPS 或未安装 `mamba_ssm` 时，自动调用纯 PyTorch 实现的 `ssd_chunked_pytorch(...)`（利用 Mamba-2 的结构化状态空间对偶公式：块内下三角矩阵乘 + 块间状态传递，完全不依赖任何 CUDA 扩展）。
  - **变长序列填充约定**：当 `T_s` 不是 `chunk_size=64` 的整数倍时，在输入端按需右侧零填充至 `ceil(T_s / 64) * 64`，并在 `out_proj` 前严格截断回 `T_s`（反向分支先截断/只在有效长度 `T_s` 上翻转后再填充，确保前向与反向都不会把尾部 padding 混入有效状态）。
  - **数值一致性硬测试**：单元测试必须校验随机输入与真实音频长度（含非 64 倍数长度，如 `1.0s`, `1.5s`, `3.0s`, `4.0s`）在 CUDA 核与纯 PyTorch SSD 回退路径下的前向输出最大绝对误差 `< 1e-3`（fp32）、余弦相似度 `> 0.9999`。

### 5.3 函数保持型 Sparse Upcycling MoE（`VPNet-v2-MoE`）

借鉴 **MECT（2026.09）** 与 **DeepSeek-MoE / Sparse Upcycling** 思想，确保从 Stage 1 稠密模型平滑扩展到 Stage 2 稀疏大模型、彻底消除冷启动坍塌：

- **替换位置**：将深层 3 个阶段（`s ∈ {1, 2, 3}`）的 `SwiGLU(512 → 1024 → 512)` 升级为 **Shared + Routed 混合专家层**：
  - **1 个共享专家（Shared Expert）**：`SwiGLU(512 → 512 → 512)`，每帧必激活，负责稳定提取通用说话人基础特征。
  - **6 个路由专家（Routed Experts）**：每个均为 `SwiGLU(512 → 512 → 512)`，每帧由轻量线性路由器 `Router: Linear(512 → 6)` 按 **Top-2**（或 **Top-1**，见下述参数测算）稀疏激活。
- **函数保持型权重初始化（Step-0 无损继承）**：
  - 取 Stage 1 收敛的稠密 `SwiGLU(512 → 1024 → 512)`，沿隐藏维 `1024` 对半切分为 `Half_A (0..512)` 和 `Half_B (512..1024)`：
    - `Shared Expert` 直接载入 `Half_A`；
    - 全部 6 个 `Routed Experts` 载入 `Half_B` 并叠加极小高斯微扰（`std = 1e-3 * weight.std()`）打破对称性；
    - 路由器选 **Top-2** 时，对选出的 2 个专家权重做 Softmax 归一化（和为 1），则 Step-0 时 `Shared(x) + Σ_{i∈Top2} w_i · Routed_i(x) ≈ Half_A(x) + Half_B(x) = Dense_FFN(x)`，**在 Upcycling 第 0 步几乎完全保持 Dense 模型的已有精度！**
- **防坍塌正则损失**：
  - **Switch Load-Balancing Loss**（系数 `λ_lb = 0.01`）：鼓励各专家在 batch 内的路由概率与分配比例均衡，避免单专家垄断。
  - **Router Z-Loss**（系数 `λ_z = 1e-3`）：抑制路由器 logits 数值爆炸，保障 BF16 混合精度稳定训练。
  - 训练日志每个 epoch 必须打印各层专家负载均衡熵 / 最大专家占比（目标：所有专家占比落在 `10%–28%` 健康区间）。

### 5.4 参数量与权重体积测算

| 模型形态 | 2D Stem + Res2AFF2D | 2D↔1D 投影 | 4× 序列混合器 | 4× FFN / MoE | MFA + ASP + 192d 投影 | 总参数量 | 单帧激活参数 | fp16 导出体积 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VPNet-v1`（现有基线） | — | — | 8× TCN | — | ASP + Linear | **0.39 M** | 0.39 M | 1.7 MB (fp32) |
| `VPNet-v2-ConvNeXt`（消融） | ~1.5 M | ~1.8 M | ~6.5 M | ~6.3 M | ~1.5 M | **~17.6 M** | ~17.6 M | ~35 MB |
| `VPNet-v2`（Dense 主线） | ~1.5 M | ~1.8 M | ~6.8 M | ~6.3 M | ~1.5 M | **~17.9 M** | ~17.9 M | ~36 MB |
| `VPNet-v2-MoE`（Upcycled） | ~1.5 M | ~1.8 M | ~6.8 M | ~19.7 M（s0 稠密 + s1/2/3 各 1 共享+6 路由） | ~1.5 M | **~31.3 M** | **~19.5 M** | ~63 MB |

> 注：精确参数量以代码实现后实际统计为准，允许 ±15% 微调（保持 Dense 在 `15M–20M`、MoE 总参在 `30M–36M`、激活参数 `< 22M`）。

---

## 6. 数据配方、增强管线与防泄漏协议

### 6.1 训练集与评测集严格隔离清单

| 用途 | 数据集 | 规模（原始） | 来源 | 泄漏防护规则 |
|---|---|---:|---|---|
| **英文训练** | LibriSpeech `train-clean-100` + `train-clean-360` + `train-other-500` | ~2,338 人 / ~960h | `openslr.org/12` | Manifest 构建脚本硬断言路径不含 `dev-clean`、`dev-other`、`test-clean`、`test-other`，且验证说话人 ID 集合与 `test-clean` 交集为空 |
| **中文训练** | CN-Celeb1 (`dev`) + CN-Celeb2 | ~2,793 人 / ~600h | `openslr.org/82` | Manifest 硬断言仅纳入 `CN-Celeb_flac/data` 训练说话人（排除 `eval/` 全部 200 位评测说话人） |
| **声学增强库** | MUSAN（noise / music / babble）+ RIRS_NOISES（真实/仿真房间脉冲） | ~12 GB | `openslr.org/17`, `openslr.org/28` | 纯背景噪/冲激响应，不含目标评测说话人 |
| **英文验证与锁定评测** | LibriSpeech `test-clean`（前 20 人 `validation` / 后 20 人 `locked`） | 40 人 | 现有 `voice_eval` | 完全按 [protocol.json](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/protocol.json) 执行；`validation` 用于 ZT-Norm 调参与门禁对比，`locked` 仅最终报告一次 |
| **中文评测基准** | `CN-Celeb.E`（CN-Celeb1 官方 `eval` split，200 人 / 348 万试次） | 200 人 | `openslr.org/82` | 独立脚本 `training/eval_cnceleb.py` 计算 EER 与 minDCF（`p_target=0.01`），绝不参与训练与调参 |

### 6.2 工业级在线数据增强管线（吸收 3D-Speaker 配方 + 针对本项目七维评测定向强化）

1. **3× Speed Perturbation（0.9× / 1.0× / 1.1×）**：
   - 改变语速与基频，将 0.9× 与 1.1× 视作全新说话人类别 → 总训练说话人类别从 **~5,131 类直接扩增至 ~15,393 类**（强力抑制 18M–33M 参数过拟合）。
2. **中英均衡采样（Balanced Speaker Sampling）**：
   - 每个 epoch 按说话人均匀采样（或限制单说话人最大句数上限），防止 LibriSpeech 长语料或 CN-Celeb 超高频说话人主导梯度。
3. **在线波形级失真增强（单样本独立按概率组合触发，总增强率约 70%）**：
   - **RIR 混响卷积**（覆盖 RT60 0.2–0.8 s，对齐 `robustness_reverb`）。
   - **MUSAN 加噪**：白/环境噪声（SNR 0–15 dB）、音乐（SNR 5–15 dB）、多人人声 Babble（随机叠加 3–5 条背景语音，SNR 5–15 dB，对齐 `robustness_noise`）。
   - **8 kHz 电话信道 + G.711 μ-law 量化仿真**（概率 15%：低通下采样至 8 kHz → μ-law 8-bit 压扩 → 重采样回 16 kHz，直击 `robustness_channel`）。
   - **随机增益与短窗裁剪混合**：Stage 1 以 3.0 s 为主窗，按 20% 概率随机裁剪 1.2–2.0 s 短窗（右侧按批内动态对齐或独立 batch，避免零填充污染——呼应 [embed.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/embed.py) 中记录的短语音零填充退化教训），直击 `robustness_duration`。
4. **频谱级 SpecAugment**：
   - 轻量频率掩码（最多 1–2 条，宽 ≤ 8 bins）+ 轻量时间掩码（最多 1–2 条，宽 ≤ 15 frames），仅在 Stage 1/2 启用，Stage 3 LMFT 关闭。

### 6.3 Colab 临时盘流式解压与 Google Drive 轻量持久化架构

- **Google Drive 持久目录（总占用控制在 < 15 GB）**：`/content/drive/MyDrive/voiceprint-v2/`
  - `manifests/`：预处理后的 JSONL 索引与 speaker-id 映射表（保证意外断线重连后类别 ID 100% 稳定一致）。
  - `checkpoints/{run_name}/`：每个 epoch 自动原子覆盖 `latest.pt`（含 optimizer / scheduler / scaler / epoch，支持断点续训）并保留最优验证 `best.pt`。
  - `logs/{run_name}/`：JSONL 训练指标日志（loss、AAM acc、val EER、专家负载均衡统计、吞吐量）。
  - `exports/`：剥离分类头与优化器后的纯推理 `fp16` / `fp32` 安全权重（`weights_only=True`）及七维门禁、`CN-Celeb.E` 评测报告。
- **Colab 本地 NVMe SSD（`/content/local_data/`）与防爆盘流式解压**：
  - 全量训练语料（LibriSpeech 960h FLAC ~60 GB + CN-Celeb1+2 FLAC ~60 GB + MUSAN/RIR ~17 GB）解压后实占约 **125–135 GB**。为避免 `CN-Celeb2` 三分卷先落盘再解压导致磁盘峰值触及 180+ GB 爆盘，下载脚本统一采用 **流式管道解压**（如 `curl -sL <url> | tar -xz -C /content/local_data/` 或边下边解并立即删除分片压缩包），把本地盘峰值稳控在 **< 145 GB**（留足 ~60 GB 以上缓冲）。
  - 全部正式训练与云端评测阶段串联在**同一次连续 A100 会话**内完成，只下载解压一次数据，避免相邻阶段间停机重下白烧 25–40 CU；若中途发生 Colab 意外断连，重连后依赖 Drive 里的 `manifests/` 与 `latest.pt` 自动续训。

---

## 7. 三阶段训练、损失函数与 Colab 算力预算规划

### 7.1 损失函数设计
- **Sub-Center AAM-Softmax（`K = 3`, `scale = 32.0`）**：
  - 每个说话人类别配备 `K = 3` 个子中心，前向取最大余弦子中心施加角度间隔 `margin`。相比单中心 AAM-Softmax，对 CN-Celeb 真实采集中的噪声样本/偶发错标极具容错性。
- **Margin 渐进预热（3D-Speaker 配方）**：
  - Stage 1 前 3 个 epoch 保持 `margin = 0.0`（稳住初始梯度），第 4–10 epoch 线性/余弦升至 `margin = 0.20`，之后保持 `0.20`。
- **MoE 复合损失（仅 Stage 2 & Stage 3-MoE）**：
  - `L_total = L_subcenter_aam + 0.01 * L_load_balance + 0.001 * L_router_z`。

### 7.2 「1 Epoch」步数口径与分阶段链式执行预算（弹性目标：45–65 CU，硬顶 ≤ 90 CU）

- **每 Epoch 均衡采样口径**：全量双语原始音频约 91.3 万条（~5,131 位基础说话人，3× 在线变速后 15,393 类）。为兼顾说话人均衡与算力效率，定义 **1 个训练 Epoch = 每基础说话人均衡抽样上限 60 条 ≈ 30 万条音频**（`batch = 256` 下约 **~1,170 steps/epoch**；在线随机施加 0.9×/1.0×/1.1× 变速并映射到对应 15,393 类别）。
- **弹性追投规则**：Stage 1 默认规划 **40 epochs（~4.7 万步）**；若第 40 epoch 结束时迷你中英验证 EER 较第 30 epoch 仍有明显下降（相对降幅 > 5%），且总已耗 CU 预计仍在硬顶以内，允许自动延长 Stage 1 至 **60 epochs（~7.0 万步）** 全力冲刺 `ECAPA-TDNN` 基线，**全程累计总消耗严格不超过 ~90 CU**。

| 阶段 | 会话形态与配置 | 推荐硬件 | 预估耗时 / CU | 阶段出口验收（Pass Gate） |
|---|---|---|---:|---|
| **Stage 0：本地 + 云端冒烟** | 独立短会话：本地 Mac 跑完单元与回退测试；Colab 装 `mamba-ssm` 跑 CUDA vs PyTorch 数值等价测试 + 小分片 2 epoch 收敛冒烟 + Drive 续训验证，**结束后立即停机** | 本地 + Colab L4/T4 | ~0.3h / **~1–2 CU** | CUDA/CPU 余弦相似度 > 0.9999；Drive 断点续训成功；小样本 loss 单调下降 |
| **Stage 1：Dense 全量从头训（`VPNet-v2`）** | **连续 A100 主会话（Step 1）**：流式下载解压 1 次数据后启动；~30 万条/epoch，3.0 s 切片，Batch=256（BF16），AdamW (`lr=1.5e-3`, `wd=1e-2`, Cosine 到 `1e-5`)，默认 **40 epochs**（可弹性延至 60 epochs），每 epoch 同步 Drive | Colab A100 | ~2.0–3.0h / **~24–36 CU**（若延至 60ep 约 +12–16 CU） | 验证 EER 持续收敛并大幅优于 `VPNet-v1`；`best_dense.pt` 落盘 Drive |
| **Stage 2：Sparse Upcycling（`VPNet-v2-MoE`）** | **连续 A100 主会话（Step 2，复用本地盘）**：从 `best_dense.pt` 函数保持初始化为 Shared+6 Routed (Top-2) MoE；底 2D+AFF `lr=1e-4`、路由器与新专家 `lr=3e-4`，加 LB + Z-Loss，训 **12 epochs**（~1.4 万步） | 同上 A100 | ~0.6–0.9h / **~7–11 CU** | 专家最大占比 < 35% 无坍塌；验证 EER 优于或持平 Stage 1 Dense |
| **Stage 3：5s 长窗 LMFT（Dense & MoE 各自精调）** | **连续 A100 主会话（Step 3，复用本地盘）**：切片拉长至 **5.0 s**，关闭 SpecAugment、轻量化强噪，提升 `margin = 0.45`，低 LR (`5e-5 → 5e-6`)，分别对 `Dense` 和 `MoE` 精调 **6 epochs**（每 epoch ~15 万条，~600 steps）并导出 `fp16` 推理权重 | 同上 A100 | ~0.5–0.8h / **~6–10 CU** | LMFT 后 EER 较 Stage 1/2 进一步下降；导出 `vpnet_v2.pt` 与 `vpnet_v2_moe.pt` 到 Drive |
| **Ablation + 全云端评测闭环** | **连续 A100 主会话（Step 4，复用本地盘，跑完立刻停机归零）**：① 跑 1 组核心架构消融 `VPNet-v2-ConvNeXt`（同 30 万条/epoch 跑 30–40 epochs，按剩余预算自适应）；② 拉取 `LibriSpeech test-clean` + 隔离安装 `speechbrain`，一键跑完 `CN-Celeb.E` 中文评测与完整英文七维门禁（`vpnet` / `ecapa` / `vpnet_v2` / `vpnet_v2_moe`），全量报告同步 Drive 并下载回本地 | 同上 A100 | ~1.0–1.5h / **~12–18 CU** | 全部报告与权重同步至 Drive 并回传本地；**立即调用 `stop_colab_runtime` 确认 `0.00/hr`** |

> **算力保护机制**：
> 1. Stage 0 任何一项数值等价、流式解压或断点续训检查不通过，绝不启动 A100 主会话。
> 2. 连续 A100 主会话内每个 epoch 自动实时备份 `latest.pt` / `best.pt` 和日志到 Drive，且内置累计 CU 预算守卫（接近 90 CU 硬顶自动收尾导出与评测），任务一结束立刻停机并验证 `0.00/hr`。

---

## 8. 主仓集成、推理策略与评测交付物

### 8.1 推理滑窗与短语音处理（`VPNetV2Embedder`）
- 沿用并优化 [voiceprint/embed.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/embed.py) 的无零填充变长推理策略：
  - 音频长度 `≤ 5.0 s`（与 LMFT 训练窗一致）：整段原长直接前向推理（绝不做尾部零填充，保护 1.0–1.5 s 短语音精度）。
  - 音频长度 `> 5.0 s`：提取均匀分布的 3 段 `5.0 s` 滑窗（首、中、尾），分别计算 L2 嵌入后取均值再 L2 归一化。
- `fp16` 权重加载策略：
  - `weights_only=True` 加载后，若运行在 CPU 上自动 `.float()`（保证 CPU 算子全兼容与最高精度）；若运行在 CUDA 上支持 `bf16/fp16` 推理或 `fp32` 推理（默认 `fp32` 保证与 CPU 评测完全一致）。

### 8.2 代码改动边界（精确到文件）
1. **新增模型与算子模块**：
   - `voiceprint/mamba2_ssd.py`：双后端 `Mamba2Core` + `BiMamba2Layer`（CUDA `mamba-ssm` 核 + 纯 PyTorch 分块 SSD 回退）。
   - `voiceprint/vpnet_v2.py`：`Res2AFF2DBlock`、`ConvNeXt1DBlock`（消融用）、`SharedRoutedMoE`、`VPNetV2`（统一配置驱动，支持 `dense` / `moe` / `convnext` 三种变体）、`SubCenterAAMSoftmax` 与 `upcycle_dense_to_moe()` 工具函数。
2. **新增训练与云端脚本目录（`training/`）**：
   - `training/data_prep.py`：OpenSLR 自动下载校验、防泄漏断言、Manifest 生成、3× 变速与在线增强数据集（MUSAN + RIR + 8 kHz G.711 + SpecAugment）。
   - `training/train_v2.py`：支持 `--stage dense|upcycle|lmft`、BF16、Drive 断点续训、专家负载监控、纯推理 `fp16` 权重导出。
   - `training/eval_cnceleb.py`：`CN-Celeb.E` 中文标准 EER / minDCF 离线评测脚本。
3. **主仓无缝接入（保留 `vpnet` 零破坏）**：
   - [voiceprint/embed.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/embed.py)：新增 `VPNetV2Embedder`（从 checkpoint `arch` / `config` 重建模型并校验 `emb == 192, n_mels == 80`），在 `load_embedder()` 注册 `'vpnet_v2'`（默认读 `voiceprint/checkpoints/vpnet_v2.pt`）与 `'vpnet_v2_moe'`（默认读 `voiceprint/checkpoints/vpnet_v2_moe.pt`）；原 `'vpnet'` 及 `default_embedder_name()` 行为保持向后兼容（仅当用户显式指定或通过门禁决定切换时才启用新模型）。
   - [voiceprint/scoring.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voiceprint/scoring.py)：在 `PROFILES` 中新增 `'vpnet_v2'` 与 `'vpnet_v2_moe'` 条目（训练完成后严格按 `voice_eval.tune` 在 `validation` split 上标定填入）。
   - [agent/cli.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/agent/cli.py)、[agent/mcp_server.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/agent/mcp_server.py)、[voice_eval/__main__.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/__main__.py)、[voice_eval/isolated_worker.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/isolated_worker.py)、[voice_eval/tune.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/tune.py)：扩展 `--embedder` 选项列表加入 `'vpnet_v2'` 与 `'vpnet_v2_moe'`，并在 `isolated_worker.py` 支持自定义 `--checkpoint` 路径传入新模型。
   - **非 Windows 评测沙箱复用（仅改评测层，零改动 `voiceprint/security.py`）**：将 [voice_eval/dims/simulation.py](file:///Users/cjjackh/.gemini/antigravity/scratch/voiceprint-agent/voice_eval/dims/simulation.py) 中现有的 `_ephemeral_sandbox_dpapi_if_needed()` 抽提到 `voice_eval/dims/_sandbox.py`，供 `voice_eval/runner.py`、`voice_eval/audit.py` 及 `simulation.py` 共享，仅在非 Windows 平台的临时评测沙箱中启用，确保可在 Colab Linux 上直接跑通 `voice_eval audit/build/run/compare` 与隔离环境 `ECAPA-TDNN` 全套七维门禁对比（主仓 `requirements.txt` 仍不加入 `speechbrain`）。
4. **新增单元测试（`tests/`）**：
   - `tests/test_vpnet_v2_and_ssd.py`：覆盖 `VPNetV2`（Dense / MoE / ConvNeXt）多长度输入（含非 64 倍数短音频）、参数量区间断言、Step-0 Upcycling 函数保持误差断言、`weights_only=True` 存取与 `VPNetV2Embedder` 接入、`mamba-ssm` 不可用时的纯 PyTorch SSD 回退路径测试。

### 8.3 最终交付评测与展示报告
1. **英文七维三级门禁报告**（`voice_eval run` + `voice_eval compare`）：
   - `validation`：`vpnet` vs `vpnet_v2`、`vpnet_v2` vs `vpnet_v2_moe`、`ecapa` vs `vpnet_v2_moe`。
   - `locked`：最终一次性只读报告，展示零泄漏泛化成绩。
2. **中文 `CN-Celeb.E` 评测报告**：对比 `vpnet_v1`、`vpnet_v2-ConvNeXt`、`vpnet_v2`、`vpnet_v2_moe`（及可选外部基线 `ECAPA-TDNN`）的 EER 与 minDCF。
3. **生成-鉴伪闭环 `sim-bench` 抽检**：确认新模型与现有 16-bit 扩频水印防伪、Self-Refine 声音模拟闭环兼容无异常。
4. **一站式中文技术演进与消融报告**（`reports/voice_eval/vpnet_v2_ablation_report.md`）：可直接用于项目 README 更新、答辩 PPT 与简历技术深挖。

---

## 9. 留给实施者自行决定的细节（Left to the Builder）

以下实现细节不影响整体架构、预算与验收契约，由实施阶段按工程最佳实践自行敲定：
- `Res2AFF2DBlock` 内部具体瓶颈缩减比（如 `r=4`）、Dropout / DropPath 比例及 LayerScale 初始值微调。
- `DataLoader` 的 `num_workers`、prefetch factor、音频读取后端（`soundfile` / `torchaudio`）与 WebDataset/LMDB 缓存格式优化（以吃满 A100 利用率为准）。
- 迷你验证集（每 5 epoch 监控用）的抽样脚本（须从训练外单独预留的说话人或 `CN-Celeb` 小验证子集构造，且严禁触碰 `LibriSpeech test-clean`）。
- 梯度裁剪阈值、EMA 权重平滑开关与学习率 warmup 步数细节。
- Colab 上 `mamba-ssm` / `causal-conv1d` 的具体预编译 wheel 版本选择（按 Colab 当时 PyTorch / CUDA 版本自动匹配，避免耗时从源码编译）。
