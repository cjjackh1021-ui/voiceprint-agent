# 本地会议记录 MVP

在仓库根目录使用已有的 Python 3.12 虚拟环境和 `voiceprint/checkpoints/vpnet_v2_moe.pt`。

```sh
.venv/bin/python -m meeting
```

macOS 首次启动时需允许访问登录钥匙串。服务自动打开带随机授权片段的回环页面。请勿转发页面地址。勾选同意后选择“合成演示”，约 17 秒即可看到短插话、重叠、两遍数值分歧与回听。演示使用预设音调词表和实际 MoE 权重，仅验证流程。关闭页面不停止采集，重新打开同一地址即可接续。会中点锁定原文可手动标记尚在 60 秒缓冲中的片段。回听范围会继续补足至片段结束后 5 秒，散会时截断。点击停止后再导出完整稿。终端按 Ctrl+C 退出服务。

## 真实输入

```sh
.venv/bin/python -m pip install -r requirements-meeting.txt
.venv/bin/python -m meeting --vosk /path/to/vosk-cn --mlx /path/to/mlx-whisper --wav /path/to/meeting.wav
```

- 使用完整的本地 Vosk 中文模型目录和支持多语言的 MLX Whisper 权重目录。程序不下载模型。缺少模型时仍可选择合成演示。录音需系统麦克风权限。使用 PortAudio 原始输入，无浏览器或软件 AGC 和降噪。硬件或系统自行施加的处理取决于输入设备。
- `--wav` 可省略。回放读取 16 kHz WAV 的第一通道。真实音频使用 Vosk 提供时间锚点，MLX 每隔约 500 ms 复核最近 3 秒。第一遍未检测到的词可能漏录。分割使用 20 ms 能量与频谱启发式判据，尚需在真实远场语料上校准。
- 术语表可以是 UTF-8 TXT（每行一个标准写法或 `别名=标准写法`）、JSON 字符串列表或别名到标准写法的对象。用户更正和标签合并独立存储。复核 JSON 包含原始标签、锁定原文、首显与锁定时间、注释和合并记录，可在本地另存副本并逐句校正为参考标注。
- 私有目录为 `~/Library/Application Support/VoiceprintMeeting`。自动草稿和回听分块均通过 AES-256-GCM 认证加密。启动先清理过期文件，再从钥匙串读取密钥与恢复最近草稿。标记确认时解除对应引用并删除不再被引用的分块。复核不会延长 24 小时到期时间。导出的 Markdown 与 JSON 由用户保管。

## 回放与基准

```sh
.venv/bin/python -m meeting.evaluate --speed 1 --term NTN
.venv/bin/python -m meeting.evaluate --speed 10
.venv/bin/python -m meeting.evaluate --review /path/to/review.json --reference /path/to/reference.json
.venv/bin/python -m meeting.evaluate --wav /path/to/meeting.wav --reference /path/to/meeting.TextGrid --vosk /path/to/vosk-cn --mlx /path/to/mlx-whisper
.venv/bin/python -m meeting.benchmark --runs 20
.venv/bin/python -m meeting.benchmark --seconds 1800 --wav /path/to/meeting.wav --vosk /path/to/vosk-cn --mlx /path/to/mlx-whisper
```

回放默认使用内置合成会议。也可将 `meeting.audio.demo_blocks()` 拼接成 PCM16 WAV 后传入 `--wav ... --tone-wav`。外部参考支持 AliMeeting / AISHELL-4 常用的长格式 Praat TextGrid（每位说话人一个 IntervalTier）或 UTF-8 JSON 数组。每行需含 `start_ms`、`end_ms`、`speaker` 和 `text`，可选 `snr`（dB，缺省按清晰处理）、`overlap`（布尔值）。参考内容不会传给识别器。请使用独立人工标注作为准确率基准。

全场按交叠时长做一次一对一匹配。分母为零的比例返回 null。只有浏览器复核导出的 JSON 含实际绘制回执。无浏览器的命令行回放将首显延迟留空。评估合成演示导出稿时省略 `--reference` 即使用内置参考。原速模式用于端到端计时，加速模式按目标回放时刻计算墙钟延迟并等待推理完成。停止时提前封存最后 3 秒。并发压测固定 CPU 4 线程，每个输入时长预热 3 次，返回各支路墙钟毫秒分位数、首末样本、峰值 RSS 与系统可提供的 CPU 速度上限。默认压测使用合成识别器，真实 ASR 负载需显式传入 WAV 与两套本地模型。
