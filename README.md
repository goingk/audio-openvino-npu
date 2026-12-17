# Qwen3 ASR / TTS OpenVINO NPU 本地优化

在 Intel Core Ultra X7 358H（Arc B390 GPU + Intel AI Boost NPU）Windows 本机上，用 OpenVINO GenAI 运行 Qwen3-ASR-0.6B 与 Qwen3-TTS-12Hz-0.6B-Base（声音克隆），并记录 NPU 适配、数值与性能优化过程。

## 目录

| 目录 | 内容 | 文档 |
|---|---|---|
| [asr/](asr/README.md) | Qwen3-ASR-0.6B 语音识别：官方 `ASRPipeline`（OpenVINO GenAI）+ 多后端基准；NPU 预览栈构建与热缓存缺陷定位 | [asr/README.md](asr/README.md)、[asr/benchmark/README.md](asr/benchmark/README.md)、[asr/preview/README.md](asr/preview/README.md)、[asr/OPENVINO-NPU-CASE-STUDY.md](asr/OPENVINO-NPU-CASE-STUDY.md) |
| [tts/](tts/README.md) | Qwen3-TTS-0.6B 声音克隆：OpenVINO GenAI 主路径、PyTorch 参考、流式输出、NPU 全链路本地补丁与验收 | [tts/README.md](tts/README.md)、[tts/benchmark/README.md](tts/benchmark/README.md)、[tts/benchmark/diagnostics/README.md](tts/benchmark/diagnostics/README.md) |

## 主要结果

- **ASR**：NPU 最初无法在稳定版 OpenVINO 2026.4.1 上编译 Qwen3-ASR。项目从 OpenVINO #39312 与 GenAI #4760 固定提交源码构建预览环境 `openvino-pre`，定位了 NPU 热缓存反序列化遗漏模型类型标志导致的首次推理崩溃（修复建议已提交到上游 PR 审查），并完成 int4 权重 + `MAX_PROMPT_LEN=192` 优化：10.16 秒中文样本 NPU 中位耗时约 **0.52 秒**（fp16 基线 1.35 秒；GPU int4 约 0.37 秒，CPU int4 约 0.85 秒）。复盘见 [asr/OPENVINO-NPU-CASE-STUDY.md](asr/OPENVINO-NPU-CASE-STUDY.md)。
- **TTS**：通过本进程加载的 GenAI 本地补丁（[tts/runtime/qwen3-tts-genai.patch](tts/runtime/qwen3-tts-genai.patch)）在 NPU 跑通 Qwen3-TTS 声音克隆，默认 `full` profile（Talker、Code Predictor、编解码器与嵌入在 NPU，梅尔前处理在 CPU），交替配对各 20 次：p50 **3.81 秒**、p95 **3.92 秒**；`hybrid` 作为已验证备选。支持原生分块回调的流式输出（[tts/streaming_tts.py](tts/streaming_tts.py)）。

## 环境与模型

- 环境由 Conda 管理，Python 依赖统一用 pip 安装，详见各目录 `README.md` 与 `requirements.txt`。
- 模型不随仓库分发，使用 ModelScope 下载到 `asr/models` 与 `tts/models`：
  - `Qwen/Qwen3-ASR-0.6B`
  - `Qwen/Qwen3-TTS-12Hz-0.6B-Base`
- TTS 默认参考音色 `tts/Voice Repository/八重神子.wav`（文字稿与元数据见 [tts/assets/reference.json](tts/assets/reference.json)）及 ASR 基准样本 `asr/benchmark/sample.wav` 同样不随仓库分发，复现前需本地自备。
- NPU 路径需要预览环境（OpenVINO 未合入 PR + 本地修复），构建与恢复步骤见各目录文档；稳定版 OpenVINO 2026.4.1 无法运行 ASR NPU 路径。

## 仓库范围

仓库只保留源码、文档、基准脚本与结果 JSON、运行时补丁/配置：

- **不提交**：模型权重与 IR、WAV 音频、`runs/` 实验产物、`outputs/`、`asr/preview/` 下克隆的 OpenVINO 源码与构建产物、`ov_cache/`、DLL/pyd、`__pycache__`、日志。
- 文档中引用的运行日志、实验报告与构建日志保留在本机原始工作目录，未包含在本仓库中。
- `AGENTS.md` 等本机协作约束不进入仓库。
