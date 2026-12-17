# 后端速度测试

固定中文句子"今天天气真不错，我们下午一起去公园散步吧。"，参考音频为 `Voice Repository/八重神子.wav`（AGENTS.md 默认克隆音色），文字稿见 `assets/reference.json`。使用本地 ModelScope 官方 Qwen3-TTS-12Hz-0.6B-Base 权重，batch size 1。XPU 用 bfloat16，CPU 用 float32，注意力均为 SDPA，PyTorch 16 线程。

每个后端先预热一次，再测量三次端到端 `generate_voice_clone` 耗时，包含参考音频特征提取与语音生成，不包含模型加载。RTF 为耗时除以输出音频时长。模型加载耗时另行记录。XPU 计时前后调用 `torch.xpu.synchronize()` 以确保异步内核完成。

| 后端 | 精度 | 中位耗时 | 中位 RTF | 加载耗时 |
| --- | --- | ---: | ---: | ---: |
| XPU（Arc B390） | bfloat16 | 50.474 秒 | 9.635 | 4.329 秒 |
| CPU（Ultra X7 358H） | float32 | 20.595 秒 | 4.291 | 3.450 秒 |

三轮原始耗时（秒）：XPU 26.410 / 50.474 / 52.414，CPU 20.595 / 14.442 / 32.693。对应输出音频时长（秒）：XPU 4.56 / 4.72 / 5.44，CPU 4.80 / 4.48 / 4.96。

上表为原始首轮测量（仅预热 1 次）。后续受控诊断表明该"XPU 慢一倍"主要是测量假象：预热不足（首轮含 SYCL 内核编译）叠加机器负载/降频。充分预热后 XPU 与 CPU 端到端基本打平（约 16s vs 17s，每帧 262.7 vs 259.1 ms），GPU 峰值算力为 CPU 的 20–38 倍，但 batch=1 自回归解码受逐算子提交开销限制（约占每次 forward 的 95%）无法发挥，code_predictor 每帧 15 次串行 forward 是最大瓶颈。bf16 在该 GPU 上无速度收益，greedy 路径不可用。完整数据与结论见 [diagnostics/README.md](diagnostics/README.md)。两后端输出文本一致（同一固定句子），音色克隆质量需人耳试听。

原始计时与音频在 `xpu_result.json`、`cpu_result.json` 及 `*_benchmark.wav`。执行：

```powershell
conda activate qwen3-tts
python benchmark/benchmark.py --device all
```

`--device` 可选 `all|xpu|cpu`。XPU 不可用或失败时写入 `xpu_skipped.json` 记录原因，并继续 CPU。

## OpenVINO GenAI 基准（主路径）

`benchmark_ov.py` 在 `openvino-pre` 环境运行 fp16 IR（`models/Qwen3-TTS-12Hz-0.6B-Base-ov`），协议与上表一致：同句同参考（重采样 24kHz）、预热 1 + 计时 3、seed=1234，冷/热加载分开记录（`CACHE_DIR=ov_cache/<device>`）。

| 设备 | 中位耗时 | 中位 RTF | 冷加载 | 热加载 |
| --- | ---: | ---: | ---: | ---: |
| GPU（Arc B390） | 6.074 秒 | 1.106 | 14.559 秒 | 2.880 秒 |
| CPU | 10.017 秒 | 2.408 | 1.165 秒 | 0.595 秒 |

GPU 三轮 6.074 / 6.726 / 5.985 秒（音频 5.6 / 6.08 / 4.8 秒），CPU 三轮 10.017 / 10.270 / 9.740 秒（音频均 4.16 秒）。同 dtype 同 seed 下 OV 输出时长稳定，波动远小于 PyTorch 路径。OpenVINO GPU 相对 PyTorch 最好路径约快 3 倍；PyTorch 的主要损失仍是逐算子提交开销。

## NPU 最终配对与选型

`runtime/npu_profile.json` 当前默认 profile 为 `full`（F），`hybrid`（H1/NNG）保留为已验证备选。2026-11-15 的最终配对按 NNG/F/F/NNG 交替运行，每个候选 2 轮、每轮 3 次预热 + 10 次计时，合并 20 个样本；batch=1、并发 1、seed=1234、`max_new_tokens=256`、checkpoint 默认采样。F 的帧数固定为 58，H1 为 56，两者均全部以 EOS 结束。

| 候选 | profile | p50 | p95 | 结论 |
| --- | --- | ---: | ---: | --- |
| F | 全 NPU | 3.806992 秒 | 3.916524 秒 | 默认且已独立验收 |
| H1/NNG | Talker+Predictor NPU，Decoder GPU，参考编码 CPU | 3.492241 秒 | 3.587228 秒 | 备选 |

F/H1 = **1.0901285**（109.0129%），不超过 110%，满足全 NPU 优先规则。独立 Reviewer 使用全新缓存再次交替复测，F p50=3.757788s、H1 p50=3.433799s，比值 **1.094353**，同样通过。F 已发布为默认 `full` profile；`validation/review.md` 等早期轮次的选型结论由冻结配对和最终独立报告取代。

质量与系统门：F 为 8/8 通过，双方 CER 均为 0/248；对照/候选的音色余弦均值为 0.987194/0.985378，最大降幅 0.003298，低于 0.05。20 次连续稳健性零失败且零串扰；40 次热进程 RSS 增加 5.3 MB；强制 231/232/255 帧分别输出 443520/445440/489600 个样本。ASR 隔离 PASS：npu-hot p50 +0.15%、CPU p50 -0.64%、GPU p50 -3.34%；首轮 hot p95 +10.14%，按原阈值冷却复测为 -0.73%，两轮均保留。

## 工具口径与开销

- `benchmark/npu_bench.py` 的端到端计时从读取/重采样参考音频开始，到生成 WAV 样本在内存中就绪结束；模型加载及 WAV 序列化另计。正式选型使用上述交替 2×10 样本协议，不用单次未预热数字。
- `--profile` 和 `OV_GENAI_QWEN_TTS_PERF` 在每个同步 `InferRequest::infer()` 外计时，包含驱动提交、同步及进入该调用的数据边界，不等于硬件 kernel 纯计算时间。未归因差额包括采样、张量拷贝、Python 和参考读取。
- F 的 CLI smoke 使用热缓存，加载 1.78 秒，不进入 p50；生成 4.311 秒、输出 4.64 秒音频、RTF=0.929、`stop_reason=eos`、有限样本且无削波，进程峰值工作集 3639.9 MB。
- 39 次热缓存稳态请求中，F 首条 4.356 秒，随后 3.715–3.983 秒，均值 3.891 秒；第 39 次生命周期峰值 3647.2 MB。WAV 写出约 2.5–7.7 ms。冷缓存编译曾为 172–252 秒（当前正式轮 F 冷加载 206.478 秒），必须与热缓存 p50、稳态内存分开报告。
- Windows `peak_wset` 是进程生命周期峰值；跨候选内存比较必须每个候选独立进程运行，不能在同一进程连续跑 G/H1/F 后直接比较。

## 阶段占比与瓶颈

F 两轮阶段画像的同步插桩占比范围为：**Predictor NPU 约 54%–57%，Talker 约 21%–22%，Decoder 约 13%–14%，其余约 8%**。Predictor 是第一瓶颈：静态路径因两 token 预填充拆成两次 `[1,1]` 推理，每帧调用约 16 次；Talker 是第二热点。百分比按同次请求的插桩总时间归一化，不能把各阶段独立分位数直接相加，也不能用诊断轮的 p50 重做 110% 选型。

静态 Predictor 图直接编译到 GPU/NPU 后，单次同步推理 p50 为 2.08/2.20 ms，说明当前 GPU 动态图的额外耗时主要来自图路径与逐 token 提交，而非 GPU 纯算力不足。Predictor INT8 已做可行性筛查：权重由 220.2 MB 压到 110.2 MB，但端到端样本波动且 Talker 回退，未达到 p50 改善至少 5% 的门槛，已淘汰并保留原 FP16 IR。F 满足 110% 优先规则，但现有结果不能据此宣称整套链路已达 IR 实现上限。

## 同图设备交替网格

`diagnosis/alternation-grid-20261115-fixed.json` 保留同一静态 Predictor 的单进程交替试验：`NN/NG/GN/GG`、块大小 1/16/64，每格 500 次同步推理，所有 12 格 `status=ok`。p50/p95 单位均为 ms。

| 顺序 | 块大小 | p50 | p95 |
| --- | ---: | ---: | ---: |
| NN | 1 | 2.5849 | 4.72928 |
| NN | 16 | 2.5655 | 4.46513 |
| NN | 64 | 2.5725 | 4.18534 |
| NG | 1 | 3.1849 | 6.744465 |
| NG | 16 | 3.45295 | 5.03032 |
| NG | 64 | 2.91955 | 4.381565 |
| GN | 1 | 3.2477 | 4.71973 |
| GN | 16 | 3.40395 | 4.246945 |
| GN | 64 | 2.6494 | 4.41966 |
| GG | 1 | 2.48045 | 4.30623 |
| GG | 16 | 2.49865 | 4.266005 |
| GG | 64 | 2.5027 | 4.40365 |

同设备 NN/GG 的 p50 大多在 2.5–2.6 ms；NPU/GPU 交替的 NG/GN 多数抬升到约 2.9–3.5 ms。该网格留下的是交替调度开销的证据，不能把不同块大小或顺序按均值混成一个“跨引擎性能”。

## CUDA Graph 等价尝试

Level Zero GPU 的 record/replay 已构建并测试，但没有得到可用的 CUDA Graph 等价方案。实际 Predictor 开启 record/replay 时，在图支持检查阶段被拒绝：`[GPU] Record and replay is not supported on the provided model`。关闭 SDPA 后，请求虽进入提交阶段，却在 `zeCommandListImmediateAppendCommandListsWithParameters` 处返回 `ZE_RESULT_ERROR_UNSUPPORTED_VERSION (78000002)`；用合成的 ReLU 模型复测仍返回 78000002，排除了仅由 Predictor 算子组合触发的问题。

本机是 Intel NPU/Arc，没有 CUDA/PTX 执行栈。TTS 热循环同时跨越 NPU、GPU 和逐 token 控制流，无法把整段链路统一捕获为一个图；因此当前没有 CUDA Graph 等价的端到端 record/replay 数据，阶段热点仍通过上述同步插桩和同图交替网格解释。

## CLI、边界与复现

`--device NPU` 的 `--npu-profile auto|full|hybrid` 由 `runtime/npu_profile.json` 解析，当前 `auto -> full`。`full` 只接受默认参考音频及文字稿；full 使用非默认参考，或 hybrid 使用非默认参考却没有 `--ref-text`，均在模型加载前以退出码 1 拒绝且不写输出。CLI 请求超过 256 token 同样提前报错并写 `no output was written`。内部边界脚本直接请求 300 帧时，管线仍硬限到 255 帧并返回 `max_new_tokens`；这是内部压力路径，与 CLI 的“>256 请求直接拒绝”不同。

```powershell
conda activate openvino-pre
python benchmark/benchmark_ov.py --device all
python benchmark/npu_bench.py --candidates F,H1 --tag final-pair --rounds 2 --warmup 3 --timed 10
python synthesize_ov.py --device NPU --text "今天天气真不错，我们下午一起去公园散步吧。" --out outputs/ov_npu.wav
```

原始数据：`ov_cpu_result.json`、`ov_gpu_result.json`、`ov_npu_skipped.json`（补丁前历史）及 `ov_*_benchmark.wav`；当前 NPU 证据位于 `runs/tts-npu-20261114/validation/final-pair-20261115.json` 和 `runs/tts-npu-20261114/validate/`。

## 流式首响优化（H1P4N2，未发布）

`streaming_tts.py` 的 `StreamingTTS.generate_stream` 支持原生 2/4/8 帧 codec 回调（`native_chunk_frames`，默认 4）；PCM 交付块仍为 4/8 帧。候选 H1P4N2 仅把原生回调粒度降到 2 帧，使解码提前约 2 帧启动，输出与 4 帧对照逐样本一致（五组含取消/截断/短流的 PCM SHA 相同）。三轮交替配对（`runs/tts-firstaudible-20261116/pair/`）在干净样本上复现首响提前（短文本约 −85~−105ms），独立 Reviewer 八项复核通过；但三个测量窗口机器均有背景负载，零欠载门未过，按协议未选型。默认 `runtime/npu_profile.json` 保持 `full`，流式默认配置未变更。候选运行库与复测入口见 `runs/tts-firstaudible-20261116/experiments/H1P4N2/change.md`。
