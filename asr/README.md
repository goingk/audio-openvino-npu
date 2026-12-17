# Qwen3-ASR 0.6B 本地环境

模型位于 `models/Qwen3-ASR-0.6B`，来源为 ModelScope 的 `Qwen/Qwen3-ASR-0.6B`。

## 环境

日常推理与测试使用 Conda 环境 `openvino-pre`。该环境由固定 PR 提交源码构建，NPU 插件包含本地修复，构建和恢复方法见 [preview/README.md](preview/README.md)。

```powershell
conda activate openvino-pre
python -m pip check
```

`qwen3-asr` 仅用于 PyTorch、模型导出或稳定版对照；需要时再按以下命令通过清华大学镜像创建并安装 `requirements.txt`：

```powershell
conda create -n qwen3-asr python=3.12 pip -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate qwen3-asr
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
python -m pip check
```

这里的 Conda 安装仅用于创建 Python 与 pip 的基础环境；项目应用依赖通过 pip 安装。pip 的环境级镜像设置可能被环境变量或命令行参数覆盖，因此安装命令显式指定镜像。

## 推理（官方 OpenVINO GenAI 管线）

日常推理使用 `ASRPipeline`（由 optimum-intel 从本地权重导出 IR）。**推荐 GPU**（Arc B390）：fp16 IR 约 0.42 秒/10 秒音频，int4 IR（`models/Qwen3-ASR-0.6B-ov-int4`）约 0.37 秒且内存减半：

```powershell
conda activate openvino-pre
python benchmark/genai_benchmark.py --device GPU --label int4gpu --model-dir models/Qwen3-ASR-0.6B-ov-int4
python benchmark/genai_benchmark.py --device CPU --label int4cpu --model-dir models/Qwen3-ASR-0.6B-ov-int4
```

CPU 同样可用（fp16 约 1.6 秒，int4 约 0.85 秒）。在代码中直接调用：

```python
import openvino_genai as genai
pipe = genai.ASRPipeline("models/Qwen3-ASR-0.6B-ov-int4", "GPU", CACHE_DIR="benchmark/ov_cache/int4_gpu")
result = pipe.generate(audio_samples_16k, language="Chinese", max_new_tokens=128)
# NPU（preview 环境，≤13 秒短音频档）：
# pipe = genai.ASRPipeline("models/Qwen3-ASR-0.6B-ov-int4", "NPU", CACHE_DIR="...", MAX_PROMPT_LEN=192)
```

基准与导出方法见 [benchmark/README.md](benchmark/README.md)。

## Intel NPU

NPU（Intel AI Boost，驱动 32.0.100.4841）**已在预览栈上跑通完整 Qwen3-ASR 推理**：

- 稳定版 openvino 2026.4.1 无法在 NPU 上运行该模型：NPU 编译器拒绝动态形状（`Reshape ... expected exactly 1 dynamic output bound dimension`）。官方 NPU 支持目前只存在于未合并 PR（openvino#39312 + genai#4760），无任何已发布版本可用。
- 本仓库从这两个 PR 的固定提交源码构建了独立环境 `openvino-pre`，并修复了一处热缓存反序列化崩溃（PR 原代码缺陷）。fp16 基线约 1.35 秒/10 秒音频；经 infopt 优化（int4 权重 + NPU 静态 prefill 形状 MAX_PROMPT_LEN=192，短音频档 ≤13 秒）后约 **0.52 秒**，热加载约 1.1 秒，峰值内存约 1 GB，已接近 GPU 速度。优化记录见 [runs/asr-infopt-20261114](runs/asr-infopt-20261114/experiments/index.md)。超过档位长度的音频会返回 `[ERROR]` 说明文本而非崩溃（本仓库在 PR 上补的 GenAI 侧保护；修复前是原生崩溃）。CPU 占用与功耗未单独测量。
- 构建步骤、固定提交、wheel 哈希、已知问题与重跑方法见 [preview/README.md](preview/README.md)。注意：预览环境的 NPU 插件 DLL 含本地修复，重装 openvino wheel 会覆盖它。

检查可用设备：

```powershell
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

各设备实测数据与结论见 [benchmark/README.md](benchmark/README.md)。

完整的优化过程、两个原生崩溃的定位、量化实验与独立评审记录见
[docs/asr-optimization.md](../docs/asr-optimization.md)。
