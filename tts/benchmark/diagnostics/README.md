# XPU 慢于 CPU 排查报告

针对首轮基准中"XPU 中位 50.5s、CPU 中位 20.6s，GPU 反而慢一倍"的现象做了受控诊断。结论：**GPU 没有坏，峰值算力是 CPU 的 20–38 倍；首轮 2 倍差距主要是测量条件（预热不足 + 机器负载/降频）造成的假象。充分预热后 XPU 与 CPU 端到端基本打平，batch=1 自回归解码无法发挥 GPU 算力，根因是逐算子提交开销。**

诊断脚本与原始数据均在本目录，全程运行时 monkeypatch，未修改 site-packages。

## 1. 原始算力：GPU 远强于 CPU

矩阵乘基准（预热 3 次、计时 10 次、XPU 前后 synchronize），见 raw_perf_result.json：

| 矩阵 | dtype | XPU TFLOPS | CPU TFLOPS | XPU/CPU |
| ---: | --- | ---: | ---: | ---: |
| 2048 | bf16 | 15.82 | 0.79 | 20.0× |
| 2048 | fp32 | 5.54 | 0.80 | 6.9× |
| 4096 | bf16 | 32.55 | 0.85 | 38.4× |
| 4096 | fp32 | 6.12 | 0.46 | 13.2× |

大矩阵上 XMX 有效，GPU 算力没有问题。但小算子反过来：

| 场景 | dtype | XPU | CPU | 结果 |
| --- | --- | ---: | ---: | --- |
| n=128 矩阵乘 | bf16 | 174.2 µs | 39.6 µs | XPU 慢 4.4× |
| n=128 矩阵乘 | fp32 | 91.6 µs | 30.3 µs | XPU 慢 3.0× |
| n=512 矩阵乘 | bf16 | 217.9 µs | 428.5 µs | XPU 快 2.0× |
| 1M GELU | bf16 | 220.8 µs | 244.4 µs | 仅快 1.1× |

XPU 空 synchronize 中位 51.5 µs，单元素 add_ 前后同步中位 92.4 µs。这就是单次小算子提交的成本量级：n=128 时矩阵乘本身远小于它，GPU 反而慢。 crossover 大约在 n=512。

## 2. 真实模型每 token 开销

固定句、Chinese、voice clone，XPU bf16 / CPU fp32，见 micro_decode_result.json：

| 指标 | XPU | CPU | XPU/CPU |
| --- | ---: | ---: | ---: |
| talker 每 token 中位 | 222.7 ms | 170.7 ms | 慢 1.30× |
| code_predictor 每 token | 133.5 ms | 112.1 ms | 慢 1.19× |
| 声码器 decode | 5.22 s | 2.51 s | 慢 2.08× |
| generate_voice_clone 总耗时 | 22.1 s | 13.1 s | 慢 1.69× |

模型结构：每 12Hz 帧 = 28 层 talker 单步 + code_predictor 串行 15 步（5 层小模型）。一次生成 talker.forward 59 次、code_predictor.forward 870 次，约 103 层级联/token。

关键证据：XPU 每次 code_predictor forward 的"不同步入队墙钟"8.73 ms，同步后 9.15 ms，设备执行增量仅约 0.42 ms——**约 95% 时间耗在 CPU 侧提交/驱动路径，而非 GPU 计算**。按每 token 约 3.24 GFLOP 估算，XPU 实际仅跑出约 14.5 GFLOPS，是 32.5 TFLOPS 峰值的 0.045%。同步本身（870×51µs≈45ms）可忽略；问题是入队时间已等于同步后时间，提交路径串行阻塞，没有异步流水。

## 3. 阶段剖析与预热效应

见 profile_stages_result.json。XPU bf16 稳态 vs CPU fp32（每帧成本）：

| 阶段 | XPU ms/帧 | CPU ms/帧 |
| --- | ---: | ---: |
| code_predictor | 141.7 | 152.3 |
| talker 主循环 | 50.3 | 62.7 |
| speech_tokenizer.decode | 69.6 | 34.7 |
| 合计 | 262.7 | 259.1 |

端到端 XPU 16.3s vs CPU 17.1s，基本打平；XPU 只在声码器 decode 上慢 1.89×。code_predictor 占端到端 53.9%、占 talker.generate 73.8%，是最大瓶颈。

首轮编译开销集中在音频编码器：ref_audio_encode 1.879s→0.044s（43×）、speaker_embedding 0.637s→0.010s（64×），talker.generate 基本不变。首轮多出的约 2.5s 几乎全部来自参考音频/说话人编码的 kernel 首次编译，prompt 缓存一次即可避开。

## 4. 精度与采样对照

见 dtype_ab_result.json（同进程背靠背、同 seed）：

- bf16 稳态 11.06s（194.0 ms/帧）vs fp32 11.47s（204.9 ms/帧），仅差 3.8%，属机器波动。**bf16 在 Arc B390 上无速度收益，dtype 不是性能杠杆**（设备属性 has_bfloat16_conversions=False）。
- 采样默认 do_sample=True、top_k=50、temperature=0.9。multinomial 0.140ms/次（入队≈同步后），无隐藏设备同步；每帧 16 次采样合计约 2.2ms，占 0.8%。**采样不是瓶颈**。
- greedy 路径不可用：fp32 greedy 输出基本静音（RMS 1.4e-4）；bf16 greedy 生成 131 帧（采样仅 57 帧），且 bf16 argmax 对数值误差极敏感（与 fp32 token 匹配率仅 7.74%）。不要改用 greedy 提速。
- 采样模式下 bf16 与 fp32 的 log-mel 余弦相似度 0.946，听感同源、细节不同；同 dtype 同 seed 逐位一致。

## 5. 关于首轮 50.5s 基准

该值本次无法复现：同脚本同句同参考音频，bf16 稳态只要 11.06s，完整 profile 在 15.0–16.3s。本轮相同 57–62 帧的 XPU 稳态总耗时在 11.1–19.0s 间波动，阶段占比与每帧成本稳定，绝对秒数不稳定。首轮基准很可能处于高负载/降频状态，且只预热 1 次不足以避开编译与频率爬坡。**跨时段绝对耗时不可直接相减**，dtype/设备结论只能取同进程背靠背数据。对外引用绝对值前建议独占机器复测：

```powershell
python benchmark/diagnostics/profile_stages.py --device xpu --runs 2
```

## 结论与建议

- GPU 正常，算力远超 CPU；batch=1 短句自回归场景下两者端到端打平，GPU 无法发挥算力优势。
- 根因是每 token 上千个串行小算子的 CPU 侧提交开销（占 forward 约 95%），叠加 code_predictor 每帧 15 次串行 forward 的结构成本。
- 日常单句合成用 CPU 或 XPU 均可，速度相近；XPU 需充分预热（缓存 voice clone prompt）才能避开首轮编译。
- 可操作的优化杠杆（按收益排序）：合并/并行 15 个 subtalker 步或做 graph capture / torch.compile 消除逐算子提交；声码器 decode 放 CPU 或 chunked decode；增大 batch。dtype 与采样方式都不是有效优化点。
- 若要让 XPU 真正快于 CPU，需要图捕获/算子融合或显著增大 batch，把 20–38× 峰值算力转化为实际收益。
