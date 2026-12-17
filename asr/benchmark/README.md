# 后端速度测试

使用 `sample.wav`：Windows 中文合成语音，重采样后时长 10.161 秒。使用本地 ModelScope 官方 Qwen3-ASR-0.6B 权重、中文提示、最多生成 128 个 token、batch size 1。每个后端先预热一次，再测量三次端到端识别耗时，包含音频特征处理、编码、解码和文本生成，不包含模型加载、读取音频及重采样。RTF 为耗时除以音频时长。样本仅有一条合成语音，且测试次数较少，不能据此推断其他音频或配置下的排名。

## 官方 OpenVINO GenAI 管线（INT4 当前默认，FP16 基线）

模型用 optimum-intel 2.2.0 从本地权重导出为 stateful IR，经 `ASRPipeline` 推理。日常主路径使用 `openvino-pre` 与 INT4 模型；FP16 基线和稳定版数据保留用于对照。两套栈：

- **stable**（兼容环境，仅需时重建）：conda 环境 `qwen3-asr`，openvino 2026.4.1 + openvino-genai 2026.4.1.0。
- **preview**：conda 环境 `openvino-pre`，从未合并 PR 源码构建（openvino `7f05cd89fde` / genai `6f2e701382e`，版本号 2026.5.0-1），含一处本仓库发现的热缓存反序列化修复，见 [preview/README.md](../preview/README.md)。

| 栈 | 设备 | 中位耗时 | RTF | 加载耗时 | 峰值内存 |
| --- | --- | ---: | ---: | ---: | ---: |
| stable | CPU | 1.603 秒 | 0.158 | 3.27 秒 | 4.0 GB |
| stable | GPU | 0.418 秒 | 0.041 | 16.25 秒（冷编译） | 2.4 GB |
| stable | NPU | 编译失败 | — | — | — |
| preview | CPU | 1.452 秒 | 0.143 | 4.82 秒 | 4.0 GB |
| preview | GPU | 0.419 秒 | 0.041 | 18.40 秒（冷编译） | 2.4 GB |
| preview | NPU 冷缓存 | 1.392 秒 | 0.137 | 16.01 秒（含编译） | 3.4 GB |
| preview | NPU 热缓存 | 1.347 秒 | 0.133 | 1.48 秒 | 2.9 GB |

要点：

- **NPU 已跑通（仅 preview）**。stable 2026.4.1 在 `ASRPipeline` 初始化即失败：`Reshape node 'aten::view/Reshape': expected exactly 1 dynamic output bound dimension, got 3`（NPU 编译器拒绝无上界动态形状）。preview PR 用静态单 chunk 编码器 + NPUW 解码器路径解决；NPU 音频按 ≤60 秒分段。
- **速度排序：GPU ≫ NPU ≈ CPU**。GPU（Arc B390）约 0.42 秒，是日常首选；NPU 约 1.35–1.39 秒，推理主体在 NPU 上执行（本次未测量 CPU 占用与功耗）。NPU 首跑编译约 16 秒，`CACHE_DIR` 缓存命中后加载降至约 1.5 秒。
- **文本**：五个成功配置三次输出全部一致，为「今天天气不错，我们一起测试语音识别模型的运行速度。这个测试会比较不同的推理后端。」与 FP32 参考仅首句标点不同（句号→逗号），属 FP16 数值差异；JSON 中 `text_matches_reference=false` 记录的就是这一差异。
- 加载耗时含设备编译，冷/热不可直接比较；峰值内存为进程峰值工作集（psutil）。

重跑（基准脚本 `genai_benchmark.py`，结果写 `genai_<label>_<device>_result.json`，缓存在 `ov_cache/<label>_<device>`）。日常环境使用 preview 与 INT4：

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\openvino-pre\python.exe"
& $py benchmark/genai_benchmark.py --device GPU --label int4gpu --model-dir models/Qwen3-ASR-0.6B-ov-int4
& $py benchmark/genai_benchmark.py --device CPU --label int4cpu --model-dir models/Qwen3-ASR-0.6B-ov-int4
& $py benchmark/genai_benchmark.py --device NPU --label int4npu --model-dir models/Qwen3-ASR-0.6B-ov-int4 --prop MAX_PROMPT_LEN=192
```

导出命令（先重建 `qwen3-asr`，如需重新导出）：

```powershell
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'
optimum-cli export openvino --model models/Qwen3-ASR-0.6B --task automatic-speech-recognition-with-past --weight-format fp16 models/Qwen3-ASR-0.6B-ov-fp16
```

## 推理优化（infopt run asr-infopt-20261114）

在 fp16 基线上做了两项有效改动，选定组合候选 candidate-004：**int4_sym 权重（group 128，int8_sym 备份，无校准）+ NPU 静态 prefill 形状 MAX_PROMPT_LEN=192**。完整实验记录、淘汰候选与判据见 [runs/asr-infopt-20261114/experiments/index.md](../runs/asr-infopt-20261114/experiments/index.md)。

| 栈/模型 | 设备 | 中位耗时 | RTF | 加载（热） | 峰值内存 |
| --- | --- | ---: | ---: | ---: | ---: |
| preview fp16（基线） | NPU 热 | 1.347 秒 | 0.133 | 1.48 秒 | 2.9 GB |
| preview fp16 + MPL192 | NPU 热 | 0.645 秒 | 0.064 | 1.50 秒 | 2.6 GB |
| preview int4 + MPL192 | NPU 热 | 0.518 秒 | 0.051 | 1.08 秒 | 1.0 GB |
| preview int4 + MPL192 | NPU 冷 | 0.507 秒 | 0.050 | 23.3 秒（编译） | 1.4 GB |
| preview fp16（基线） | GPU | 0.419 秒 | 0.041 | 18.4 秒（冷编译） | 2.4 GB |
| preview int4 | GPU | 0.366 秒 | 0.036 | 19.9 秒（冷编译） | 1.3 GB |
| preview fp16（基线） | CPU | 1.452 秒 | 0.143 | 4.82 秒 | 4.0 GB |
| preview int4 | CPU | 0.853 秒 | 0.084 | 3.41 秒 | 1.5 GB |

要点：

- **MAX_PROMPT_LEN 是 NPU 专用属性**（CPU/GPU 插件会报 Unsupported property）。PR 默认按 60 秒音频上限推出 1024 的静态 prefill 形状；10.16 秒样本实际 prompt 只有 161 token（143 音频 + 18 模板，tokenizer 实测），按满形状计算浪费约 6 倍。192 档支持 ≤13 秒音频，256 档 ≤18 秒，默认 1024 档 60 秒；超限显式报错，不会静默截断。档位按音频长度选择。
- **int4 在 NPUW 上走原生低带宽路径**（TPOT 27.8→13.1ms），而 int8 只是存储压缩、推理前解压回 f16，反而更慢（+21.8%，已淘汰）。int4 导出需 --group-size-fallback adjust（rotary_emb 的 MatMul 无法按 128 分组）。
- 三个设备文本与 fp16 基线逐字一致。另做 40 条中文短句 CER 评测（fp16/int4 × NPU/GPU/CPU）：fp16 平均 CER 0.119%、int4 0.304%，int4 唯一差异是一条句子多一对引号（文字零错误），无识别内容退化；详见 runs/asr-infopt-20261114/validation/quality-multi.md。int4 无校准，真实/噪声/长音频 WER 仍未测。int4 冷编译 23.3 秒比 fp16 的 16 秒长，热加载反而更快（1.08 秒）。
- 日常推荐不变：GPU 最快（int4 后热缓存约 0.36 秒；冷编译首跑约 0.42 秒，与 fp16 相当，收益要缓存命中后才显现）；NPU 适合把推理移出 GPU/CPU 的场景，int4+192 档后 0.518 秒已接近 GPU。
- JSON 的 `precision` 字段是脚本硬编码的 `float16`，不反映量化权重；实际精度以 `model_dir` 与导出日志为准（int4 模型目录为 `Qwen3-ASR-0.6B-ov-int4`）。
- 超过所选 MAX_PROMPT_LEN 档位的音频不会崩溃：GenAI 侧保护（本仓库在 preview PR 上补的第二个本地修复）返回以 `[ERROR]` 开头的说明文本并写 stderr；修复前该场景是原生崩溃 0xC0000005。调用方应检查结果文本是否以 `[ERROR]` 开头。

重跑（preview 环境）：

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\openvino-pre\python.exe"
# NPU 短音频档（≤13s）：冷编译后复制缓存目录再跑热缓存
& $py benchmark/genai_benchmark.py --device NPU --label cand004 --model-dir models/Qwen3-ASR-0.6B-ov-int4 --prop MAX_PROMPT_LEN=192
# GPU / CPU 不需要 --prop
& $py benchmark/genai_benchmark.py --device GPU --label cand004gpu --model-dir models/Qwen3-ASR-0.6B-ov-int4
```

int4 导出命令（先重建 `qwen3-asr`，需 `PYTHONUTF8=1` 避免 GBK 控制台编码错误）：

```powershell
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; $env:PYTHONUTF8='1'
optimum-cli export openvino --model models/Qwen3-ASR-0.6B --task automatic-speech-recognition-with-past --weight-format int4 --sym --backup-precision int8_sym --group-size-fallback adjust models/Qwen3-ASR-0.6B-ov-int4
```

## 旧 FP32 后端比较（遗留）

以下为迁移前的 FP32 测试，与上表 FP16 数据不可直接对比。ONNX 和 OpenVINO 使用从同一份权重导出的 FP32 图，解码实现与 PyTorch 不同；PyTorch 使用 16 个线程。

| 后端 | 中位耗时 | RTF | 加载耗时 |
| --- | ---: | ---: | ---: |
| PyTorch 2.15.0 CPU | 1.896 秒 | 0.187 | 1.390 秒 |
| ONNX Runtime 1.31.1 CPU | 3.148 秒 | 0.310 | 6.150 秒 |
| OpenVINO 2026.4.1 CPU | 1.699 秒 | 0.167 | 4.211 秒 |

三者输出相同的识别文本（首句为句号）。原始计时在 `pytorch_result.json`、`onnxruntime_cpu_result.json`、`openvino_cpu_result.json`。

ONNX 转换使用外部项目 [Qwen3-ASR-onnx](https://github.com/Wasser1462/Qwen3-ASR-onnx)。旧的 `onnx-export` 和原运行器临时目录均已清理，该路径不再维护；如需重跑，必须重新导出并取得同一外部运行器。当时 NPU 编译失败的原因是导出编码器含无上界动态维度；此问题在官方管线 + preview PR 中已解决。PyTorch 基准可在重建 `qwen3-asr` 后独立重跑：`python benchmark/pytorch_benchmark.py`。
