# OpenVINO Qwen3-ASR NPU 缓存恢复缺陷复盘

2026-11-16｜技术复盘与面试材料

在 Windows 上验证 Qwen3-ASR 的 NPU 推理时，发现一个只在复用磁盘缓存时出现的问题：首次从空缓存编译、推理都正常；重启 Python 进程后，管线能加载同一份缓存，却在第一次转写时崩溃。问题出在 OpenVINO 的 NPU 插件：导入缓存时读回了配置，但没有用它恢复 Qwen3-ASR 的模型类型标志，导致推理请求选错。只补一行就能恢复原有缓存的可用性。修复建议通过 [OpenVINO #39312 的 PR 审查](https://github.com/openvinotoolkit/openvino/pull/39312#pullrequestreview-5903185030) 提交，同样的一行随后进入 PR 分支；截至本文日期，该 PR 尚未合并。

## 1. 背景：为什么要从源码验证 NPU

项目要在 Intel Core Ultra X7 358H 的 NPU 上运行 Qwen3-ASR-0.6B。稳定版 OpenVINO 2026.4.1 在这套环境上能让官方 `ASRPipeline` 跑 CPU/GPU，但 NPU 在编译模型时拒绝了动态形状。为了验证原生 NPU 路径，项目从两个配套的未合并 PR 构建：OpenVINO `7f05cd89fde`（[#39312](https://github.com/openvinotoolkit/openvino/pull/39312)）和 GenAI `6f2e701382e`（[#4760](https://github.com/openvinotoolkit/openvino.genai/pull/4760)）。

首轮验证使用 FP16 OpenVINO IR、Python 3.12.16、NPU 驱动 `32.0.100.4841`，输入是同一段 10.161 秒的中文样本。首次完整推理成功只能证明“刚编译出的模型可用”。实际应用会设置 `CACHE_DIR`，下一次启动直接载入编译产物，因此还要单独验证重启后的首次推理。环境和构建细节见 [预览环境说明](preview/README.md)。

## 2. 问题发现：加载成功不代表缓存可用

复现时固定模型、设备、音频和生成参数，只改变启动时是否已有磁盘缓存。下面的调用在两个独立 Python 进程里各执行一次；第一次从空目录开始，第二次保留同一个目录。`audio_16k` 是同一段音频重采样到 16 kHz 后的采样值。

```python
import openvino_genai as genai

pipe = genai.ASRPipeline(model_dir, "NPU", CACHE_DIR=cache_dir)
result = pipe.generate(audio_16k, language="Chinese", max_new_tokens=128)
```

空缓存启动完成编译和转写。第二个进程约 **1.55 秒**就构造完管线，说明失败点不在 Python 构造调用；进入第一次 `generate()` 后，日志显示编码器已处理完 11 个分块，之后进程以 `0xC0000005`（Windows 访问违例）退出，没有可捕获的 Python 异常。用另一个进程复跑也出现同样的故障。[首次复现日志](preview/warm-repro-1.log) · [第二次复现日志](preview/warm-repro-2-debug.log)

之所以必须重启进程，是因为对同一个 `pipe` 连续调用，验证的是已在内存中构造好的请求，不能证明磁盘里的编译产物能够恢复出等价的请求。另一个关键点是测试要跑到转写：只检查 `ASRPipeline(...)` 能否返回，会漏掉这次缺陷。

## 3. 定位与修复：对照冷编译和缓存导入

两条路径用的是相同输入，差别发生在编译模型和从缓存重建模型之间。沿着 NPUW 的 `LLMCompiledModel` 对照这两条路径，可以看到一个明确的状态不一致：

| 路径 | `m_is_qwen3_asr` 从哪里来 | 后续选择的请求 |
|---|---|---|
| 冷编译 | 构造时从 `m_cfg` 读取 `NPUW_QWEN3_ASR` | `Qwen3ASRInferRequest` |
| 缓存导入（修复前） | `deserialize()` 读回 `m_cfg`，却没有恢复此成员，保留默认值 `false` | 通用 `LLMInferRequest` |

Qwen3-ASR 的解码器要处理音频编码特征，并按专用布局准备 prompt、注意力掩码和位置编号。通用 LLM 请求没有这套处理方式，因此即使缓存能顺利读入，选错请求后也无法正确执行模型。源码能直接确认的是**导入后选错请求类型**；`0xC0000005` 是旧本地构建上观察到的退出码。这次报告不依赖对具体哪条指令触发访问违例的推测。[修复前的反序列化代码](https://github.com/openvinotoolkit/openvino/blob/7f05cd89fdea02373befb92fe614b01620a0e8d1/src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp#L2010-L2037)

修复是在 `deserialize()` 读回 `m_cfg` 后执行与冷编译路径相同的赋值：

```cpp
compiled->m_is_qwen3_asr = compiled->m_cfg.get<::intel_npu::NPUW_QWEN3_ASR>();
```

`NPUW_QWEN3_ASR` 已是随编译产物保存的配置项。这里从已有配置恢复一个运行时成员，因此无需给缓存文件新增字段或改变格式。验证时只增量重建了 NPU 插件 DLL，GenAI wheel 和模型保持原样，并特意复用了修复前生成的缓存。[插件构建日志](preview/build-npu-plugin-warmfix.log)

## 4. 测试：验证旧缓存、首次推理和冷启动

成功的基准运行先预热一次，再计时三次。表中的“加载”是管线构造时间，冷运行包含编译；“推理中位数”只统计后三次转写，不含加载或预热。

| 场景 | 管线加载 | 推理中位数 | 结果 |
|---|---:|---:|---|
| 修复前，复用已有缓存 | 1.551 秒 | — | 首次 `generate()` 访问违例 |
| 修复后，新进程复用旧缓存（第 1 次） | 1.497 秒 | 1.369 秒 | 转写成功，文本与冷启动一致 |
| 修复后，新进程复用旧缓存（第 2 次） | 1.480 秒 | 1.347 秒 | 转写成功，文本与冷启动一致 |
| 修复后，从空缓存目录重新编译 | 16.008 秒 | 1.392 秒 | 转写成功，冷路径也通过 |

第二次热启动前后缓存目录都为 `389062778` 字节，冷启动则从 0 写到了相同大小。结合进程隔离、复用原缓存和构造时间，证据支持缓存确实发挥了作用。本机样本的热加载比冷加载快约 **10.8 倍**；修复恢复的是已有缓存的可用性，这个数字是冷/热**加载**之差，不能说成补丁把模型推理提速了 10 倍。文本一致指冷、热路径相互一致；和脚本中另一份参考串相比，首句有逗号与句号的差异。这次测试也不能代表不同模型、驱动或音频上的识别质量。

记录：[第一次热启动](preview/benchmark-warm-npu-after-fix.log) · [第二次热启动](preview/benchmark-warm-npu-after-fix-run2.log) · [冷启动日志](preview/benchmark-cold-npu-after-fix.log) · [热启动 JSON](benchmark/genai_preview_warm_npu_result.json) · [冷启动 JSON](benchmark/genai_preview_npu_result.json)。

如果要把它固化成回归测试，最有针对性的断言是：在实体 NPU 上用同一个模型和输入，分别测试冷编译后的首次推理、导出并重新导入后的首次推理，确认两者都成功且输出一致。若在插件层写单测，还可以直接验证导入前后选中相同的请求类型。这里是建议的测试设计，不把它写成自己已向上游提交的测试。

## 5. 为什么只向上游报告一个缺陷

后续为了缩小 NPU 的静态 prefill 形状，测试了 `MAX_PROMPT_LEN=192`。一段 20 秒音频产生了 278 个 prompt token，旧本地 wheel 同样以 `0xC0000005` 崩溃。相同的退出码很容易让人把两起问题归到同一类，但现场证据不同：

1. 在 NPUW 的 `ov::AssertFailure::create` 处断下，确认 prompt 长度断言会在拷贝前触发，错误里明确写着 `Input prompt length (278) exceeds NPUW_LLM_MAX_PROMPT_LEN (192)`。这个案例没有执行到最初怀疑的越界写。
2. 原生调用栈显示致命点在 `PyErr_SetString` 下方的 `python312!get_state`。本地 wheel 为启用 UTF-8，把 MSVC 的 `CMAKE_CXX_FLAGS` 整体覆写成了 `/utf-8`，丢掉 `/EHsc`；实际构建日志报 `C4530`。在这份构建里，异常经过绑定时没有正常析构负责恢复 GIL 的对象，导致异常翻译访问了空线程状态。
3. 在隔离环境中保持源码提交、模型和 NPU 插件相同，移除临时的 `[ERROR]` 返回兜底，只加回 `/EHsc` 后重建。20 秒超限样本变成可捕获的 `RuntimeError`，10.16 秒短样本继续正常转写，文本不变。于是修正本地构建配置，未把这个崩溃报告成 GenAI #4760 的上游缺陷。

证据：[原生栈和构建对照报告](runs/asr-infopt-20261114/crash-analysis/root-cause.md) · [超限结果](runs/asr-infopt-20261114/crash-analysis/ehsc/result_overlimit.json) · [正常样本结果](runs/asr-infopt-20261114/crash-analysis/ehsc/result_short.json)。

## 6. 上游结果与个人贡献

11 月 14 日，`goingk` 在 OpenVINO #39312 提交了正式的 **Comment** 审查，附冷/热两进程复现、源码位置、一行补丁和回归建议，并披露了 AI 辅助。后续在提交 [`fe6c850`](https://github.com/openvinotoolkit/openvino/commit/fe6c850f841773f7da16b6e2bbf4a7cbd65e7590) 中已能看到相同赋值，其提交说明记录了在实体 NPU 上验证解码器 blob 的导出和导入。截至 11 月 16 日，[PR 当前代码仍保留该修复](https://github.com/openvinotoolkit/openvino/blob/a72d54f0d377ad2692742559875ba7dc2956ced4/src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp#L2043-L2048)，[PR 仍为 Open](https://github.com/openvinotoolkit/openvino/pull/39312)。提交说明没有直接引用这条审查，所以可验证的表述是：**我提交了复现和经验证的修复建议，随后相同改动进入了上游 PR 分支。**

面试时可以这样讲，之后按追问展开：

> 我在 Windows 上验证 Qwen3-ASR 的 NPU 支持时，发现空缓存能转写，重启后加载已有缓存却在第一次推理崩溃。我用两个独立进程固定输入做对照，定位到 OpenVINO 反序列化遗漏了模型类型标志，导致缓存路径走错了推理请求。补上配置恢复后，我只重建了 NPU 插件，验证旧缓存能直接复用，两次热启动的转写都和冷启动一致。随后我把复现步骤、根因和一行补丁发到上游 PR 审查，同样的改动后来进入了 PR 分支。另外一个看起来一样的崩溃，我用原生栈和编译选项对照证明是本地构建问题，所以没有报给上游。

如果被问到最有价值的经验，可以回答：**缓存导入的测试要覆盖首次实际调用；而同一个崩溃码不能替代根因证据。** 本案例的两个对照正好验证了这两点。
