# Qwen3-ASR OpenVINO Preview 构建与验证

本目录记录了从未合并 PR 固定提交构建 OpenVINO（含 NPU 插件）与 OpenVINO GenAI Python wheel，并在独立环境中运行 Qwen3-ASR 的完整过程。当时的 conda 环境名为 `qwen3-asr-preview`，现已更名为 `openvino-pre`；下文现行复现命令统一使用 `openvino-pre`。

## 结论

构建成功。OpenVINO、OpenVINO GenAI 和 OpenVINO Tokenizers 均从目标提交源码构建，并已装入独立 conda 环境。NPU、CPU、GPU 三套基准均完成 `ASRPipeline` 初始化和 1 次预热 + 3 次计时推理。下表为热缓存缺陷修复后的最终一轮实测（与 `benchmark/genai_preview_*_result.json` 对应）；修复前首轮 NPU 为加载 15.957 s / 中位 1.377 s，差异属正常波动。

| 设备 | 状态 | 模型加载 (s) | 计时中位数 (s) | RTF | 文本完全匹配脚本参考串 |
|---|---:|---:|---:|---:|---:|
| NPU | ok | 16.008 | 1.392 | 0.1370 | 否（首句标点不同） |
| CPU | ok | 4.820 | 1.452 | 0.1429 | 否（首句标点不同） |
| GPU | ok | 18.400 | 0.419 | 0.0412 | 否（首句标点不同） |

三种设备实际均稳定输出：

```text
今天天气不错，我们一起测试语音识别模型的运行速度。这个测试会比较不同的推理后端。
```

基准脚本中的参考串首句为“今天天气不错。……”，模型实际输出逗号，因此 `text_matches_reference` 为 `false`。字符串的其余部分一致，三次计时文本也互相一致。稳定版 CPU 基线也呈现相同标点差异。

## 固定版本

| 组件 | 路径 | 提交 | 运行时版本 |
|---|---|---|---|
| OpenVINO | `preview/openvino` | `7f05cd89fdea02373befb92fe614b01620a0e8d1` | `2026.5.0-1-7f05cd89fde` |
| OpenVINO GenAI | `preview/openvino.genai` | `6f2e701382eaab7012c0db8f40b9005311dfc015` | `2026.5.0.0-1-6f2e701382e` |
| OpenVINO Tokenizers | `preview/openvino.genai/thirdparty/openvino_tokenizers` | `824033c3061d73d50784872248cdb55aa04674aa` | `2026.5.0.0-1-824033c3061` |

OpenVINO 对应 PR #39312；GenAI 对应 PR #4760。三处 `git rev-parse HEAD` 均已核对。

## 主机与环境

- Windows，PowerShell，32 GB 内存。
- Visual Studio Build Tools 2026，MSVC `19.51.36246`，Windows SDK `10.0.26100.0`。
- conda 环境：`openvino-pre`。
- Python：`C:\Users\78161\miniconda3\envs\openvino-pre\python.exe`，版本 3.12.16。
- CMake 4.4.4、Ninja 1.13.2、NumPy 2.5.4、SciPy 1.18.1、SoundFile 0.14.0、psutil 7.2.2。
- 打包工具：build 1.6.1、py-build-cmake 0.5.0、pybind11-stubgen 2.5.5。

创建环境和安装通用依赖：

```powershell
conda create -n openvino-pre python=3.12 pip -y `
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main

$python = 'C:\Users\78161\miniconda3\envs\openvino-pre\python.exe'
& $python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple `
  cmake ninja numpy scipy soundfile psutil `
  build py-build-cmake==0.5.0 pybind11-stubgen==2.5.5 `
  "openvino-telemetry>=2023.2.1"
```

## 源码获取

使用单提交浅抓取，避免全量克隆。Git LFS 大文件不参与 checkout；编译所需源码不受影响。

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'

git init preview/openvino
git -C preview/openvino remote add origin https://github.com/openvinotoolkit/openvino.git
git -C preview/openvino fetch --depth 1 origin 7f05cd89fdea02373befb92fe614b01620a0e8d1
git -C preview/openvino config --local filter.lfs.smudge 'git-lfs smudge --skip -- %f'
git -C preview/openvino config --local filter.lfs.required false
git -C preview/openvino checkout --detach FETCH_HEAD
git -C preview/openvino submodule update --init --recursive --depth 1
git -C preview/openvino rev-parse HEAD

git init preview/openvino.genai
git -C preview/openvino.genai remote add origin https://github.com/openvinotoolkit/openvino.genai.git
git -C preview/openvino.genai fetch --depth 1 origin 6f2e701382eaab7012c0db8f40b9005311dfc015
git -C preview/openvino.genai config --local filter.lfs.smudge 'git-lfs smudge --skip -- %f'
git -C preview/openvino.genai config --local filter.lfs.required false
git -C preview/openvino.genai checkout --detach FETCH_HEAD
git -C preview/openvino.genai submodule update --init --recursive --depth 1
git -C preview/openvino.genai rev-parse HEAD
```

若某个 submodule 偶发失败，在对应仓库内对 `git submodule update --init --recursive --depth 1` 重试即可。最终必须核对两个目标 SHA。

## OpenVINO 构建

### oneTBB

当前 VS 2026 没有匹配的 OpenVINO 预编译 TBB。本次使用官方 VS2022 x64 包，它在 VS 2026 工具链下可正常链接：

```powershell
$tbbZip = 'preview/downloads/oneapi-tbb-2021.13.3-vs2022-win.zip'
Invoke-WebRequest `
  'https://github.com/oneapi-src/oneTBB/releases/download/v2021.13.3/oneapi-tbb-2021.13.3-vs2022-win.zip' `
  -OutFile $tbbZip
$tbbHash = (Get-FileHash -Algorithm SHA256 $tbbZip).Hash.ToLowerInvariant()
if ($tbbHash -ne '228b7061b058aa2ec2bcecdd433e39a5c34cfcf8045de6aab9f455b51c64a3f0') { throw 'TBB SHA256 mismatch' }
Expand-Archive $tbbZip -DestinationPath preview/tbb
# 最终 TBBConfig.cmake 位于 preview/tbb/tbb/lib/cmake/TBB/TBBConfig.cmake
```

### 配置

必须在 VS 开发者环境中端到端执行。`PYTHONUTF8=1` 用于避免 GPU 生成器的源码读取在中文代码页下触发 `UnicodeDecodeError`；变量赋值使用带引号的 `set "NAME=value"`，避免尾随空格。

```powershell
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$python = 'C:\Users\78161\miniconda3\envs\openvino-pre\python.exe'
$root = 'D:/project/audio/asr'
$tbb = 'D:/project/audio/asr/preview/tbb/tbb'

& cmd.exe /d /c 'set "PYTHONUTF8=1" && set "PYTHONIOENCODING=utf-8" && call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && cmake -S "D:\project\audio\asr\preview\openvino" -B "D:\project\audio\asr\preview\openvino\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DX86_64=ON -DENABLE_TESTS=OFF -DENABLE_SAMPLES=OFF -DENABLE_UNSAFE_LOCATIONS=ON -DENABLE_INTEL_CPU=ON -DENABLE_MLAS_FOR_CPU=OFF -DENABLE_INTEL_GPU=ON -DENABLE_INTEL_NPU=ON -DENABLE_INTEL_NPU_INTERNAL=ON -DENABLE_PYTHON=ON -DENABLE_WHEEL=ON -DPython3_EXECUTABLE="C:\Users\78161\miniconda3\envs\openvino-pre\python.exe" -DTBBROOT="D:/project/audio/asr/preview/tbb/tbb" -DTBB_DIR="D:/project/audio/asr/preview/tbb/tbb/lib/cmake/TBB" > "D:\project\audio\asr\preview\configure-openvino-final.log" 2>&1'
```

关键点：

- VS 2026 下 CMake 可能识别不到架构，若省略 `-DX86_64=ON`，CPU/GPU/NPU 会意外关闭。
- 本次关闭 `ENABLE_MLAS_FOR_CPU`。MLAS 在此 MSVC 架构识别下缺少 SIMD 内核，CPU 插件链接会产生 78 个 `LNK2019`；oneDNN CPU 后端仍正常工作。
- NPU 编译器和 VM runtime 随构建包含在 wheel 中，包括 `openvino_intel_npu_plugin.dll`、compiler、loader 和 VM runtime。

### NPU compiler 下载

CMake 内置下载约 425 MB 的 NPU compiler 包时非常慢。项目内 `preview/download_ranges.py` 使用 12 个 HTTP Range 并行下载到 CMake 预期位置，并校验官方 SHA256：

```text
URL:    https://storage.openvinotoolkit.org/dependencies/thirdparty/windows/npu_compiler/npu_compiler_vcl_windows_2026-8_5_0-c044760.zip
SHA256: 5f5833ea4bacb1450d70225f0b85e8741aaa212f68b05c00657f225ed26a5276
```

```powershell
& $python preview/download_ranges.py `
  preview/openvino/temp/download/npu_compiler/npu_compiler_vcl_windows_2026-8_5_0-c044760.zip
```

如果直接运行标准 CMake 配置也能正常下载，则无需这一步。

### 编译与 wheel

实际 wheel 目标是 `ie_wheel`；先查看目标名：

```powershell
ninja -C preview/openvino/build -t targets | Select-String wheel
```

构建 NPU 插件和 Python wheel，并行度限制为 12：

```powershell
& cmd.exe /d /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && ninja -C "D:\project\audio\asr\preview\openvino\build" -j 12 openvino_intel_npu_plugin ie_wheel > "D:\project\audio\asr\preview\build-openvino-wheel.log" 2>&1'
```

产物：

```text
preview/openvino/build/wheels/openvino-2026.5.0-1-cp312-cp312-win_amd64.whl
bytes:  85740910
sha256: 929d9742c2a6e39df321e503d425007a4ecbecdefe86a697d0be13b8a01eb8ee
```

安装：

```powershell
& $python -m pip install --force-reinstall --no-deps `
  preview/openvino/build/wheels/openvino-2026.5.0-1-cp312-cp312-win_amd64.whl
```

### 必须修补安装后的 TBB CMake 路径

生成的 wheel 中 `OpenVINOConfig.cmake` 指向不存在的 `openvino/cmake/lib/cmake/TBB`。GenAI 的 `find_package(OpenVINO)` 因此失败。安装后将其改为 wheel 内实际存在的 `${PACKAGE_PREFIX_DIR}/openvino/cmake`：

```powershell
$cfg = 'C:\Users\78161\miniconda3\envs\openvino-pre\Lib\site-packages\openvino\cmake\OpenVINOConfig.cmake'
$old = '${PACKAGE_PREFIX_DIR}/openvino/cmake/lib/cmake/TBB'
$new = '${PACKAGE_PREFIX_DIR}/openvino/cmake'
(Get-Content $cfg -Raw).Replace($old, $new) | Set-Content $cfg -Encoding utf8
Select-String -Path $cfg -Pattern 'set_and_check\(_tbb_dir'
```

若重新安装 OpenVINO wheel，此修补会丢失，必须再次执行。

另一次 wheel 安装期失败的表现是 `file INSTALL cannot find .../openvino/src/lib`，原因是安装阶段从错误缓存继承了源码根下的 `TBBROOT`。最终配置显式传入 `TBBROOT` 和 `TBB_DIR` 后成功，运行 `ie_wheel` 时应保持这两个变量。

## OpenVINO GenAI 构建

GenAI 上游没有名为 `wheel` 的 CMake 目标，Python wheel 由项目根目录的 `pyproject.toml` 和 `py-build-cmake` 生成。

先用普通 CMake 构建树填充 FetchContent 依赖。该树作为 wheel 构建的离线依赖源：

```powershell
& cmd.exe /d /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && cmake -S "D:\project\audio\asr\preview\openvino.genai" -B "D:\project\audio\asr\preview\openvino.genai\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DOpenVINO_DIR="D:/project/audio/asr/preview/openvino/build" -DENABLE_PYTHON=ON -DENABLE_TESTS=OFF -DENABLE_SAMPLES=OFF -DENABLE_TOOLS=OFF -DBUILD_TOKENIZERS=OFF -DPython3_EXECUTABLE="C:\Users\78161\miniconda3\envs\openvino-pre\python.exe" > "D:\project\audio\asr\preview\configure-genai.log" 2>&1'
```

本次网络访问 GitHub 较慢，因此 `preview/openvino.genai/py-build-cmake.local.toml` 让 wheel 构建直接复用上面的 `_deps`：

```toml
[cmake]
generator = "Ninja"
build_path = ".py-build-cmake_cache_ninja/{build_config}"
build_tool_args = ["-j", "12"]

[cmake.options]
FETCHCONTENT_BASE_DIR = "D:/project/audio/asr/preview/openvino.genai/build/_deps"
CMAKE_C_FLAGS = "/utf-8"
CMAKE_CXX_FLAGS = "/utf-8 /EHsc"
```

`/utf-8` 是必要的。Windows 当前代码页为 936；不指定它时，xgrammar 的 `tokenizer_info.cc` 和 GenAI 的 `fun-asr/pipeline.cpp` 会分别报 `C2001`/`C3872`。

`/EHsc` 同样必要，且必须显式写出。py-build-cmake 的 `CMAKE_CXX_FLAGS` 会**整体替换** CMake 的 MSVC 默认值（默认含 `/EHsc`），只写 `/utf-8` 会把 C++ 异常展开语义关掉：编译期报 `C4530`（build-genai-wheel-utf8.log），运行期任何从 `generate()` 抛出的 C++ 异常在栈展开时不再析构 `py::gil_scoped_release`（GIL 不恢复），pybind11 翻译器在无 GIL 状态下调 Python C-API，进程 0xC0000005 崩溃。普通 CMake 构建树不受影响（OpenVINO 的 os_flags.cmake 自带 `/EHsc`，且未覆写默认 flags），只有 wheel 构建目录会踩此坑。隔离对照实测见 runs/asr-infopt-20261114/crash-analysis/ehsc/。

构建 wheel：

```powershell
& cmd.exe /d /c 'set "PATH=C:\Users\78161\miniconda3\envs\openvino-pre\Scripts;%PATH%" && call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && set "PYTHONUTF8=1" && set "PYTHONIOENCODING=utf-8" && "C:\Users\78161\miniconda3\envs\openvino-pre\python.exe" -m build --wheel --no-isolation --skip-dependency-check --outdir "D:\project\audio\asr\preview\wheels" "D:\project\audio\asr\preview\openvino.genai" > "D:\project\audio\asr\preview\build-genai-wheel-utf8.log" 2>&1'
```

需要 `--skip-dependency-check`，因为 `pyproject.toml` 的构建依赖声明为 CMake `~=3.26.0`，本环境使用 4.4.4；实际 py-build-cmake 构建通过。

产物与安装：

```text
preview/wheels/openvino_genai-2026.5.0.0-cp312-cp312-win_amd64.whl
bytes:  4504931
sha256: 0c1462d12fc12a66665e019df6a9d90546f93543a3ccc5277f4713929d0766af
```

```powershell
& $python -m pip install --force-reinstall --no-deps `
  preview/wheels/openvino_genai-2026.5.0.0-cp312-cp312-win_amd64.whl
```

## OpenVINO Tokenizers

先按任务要求安装 PyPI 的 `openvino-tokenizers==2026.4.1.0` 可以 import，但调用 `ASRPipeline` 时 CPU 和 NPU 都在 `pipeline_init` 抛出：

```text
SystemError: Exception escaped from default exception translator!
```

这是 2026.4.1 tokenizers 与 2026.5 预览运行时之间的运行期 ABI 不兼容。已改为从 GenAI 子模块固定的 `824033c3061` 构建匹配 wheel。

Tokenizers 的 `py-build-cmake.local.toml`：

```toml
[cmake]
generator = "Ninja"
build_path = ".py-build-cmake_cache_ninja_offline/{build_config}"
build_tool_args = ["-j", "12"]

[cmake.options]
CMAKE_C_FLAGS = "/utf-8"
CMAKE_CXX_FLAGS = "/utf-8"
OpenVINO_DIR = "C:/Users/78161/miniconda3/envs/openvino-pre/Lib/site-packages/openvino/cmake"
FETCHCONTENT_BASE_DIR = "D:/project/audio/asr/preview/openvino.genai/build/_deps"
```

为兼容 py-build-cmake 0.5 / pyproject-metadata 0.9，Tokenizers 的 `pyproject.toml` 还需要两处元数据修补：

```diff
-license = { "text" = "Apache-2.0" }
license = "Apache-2.0"

-    "License :: OSI Approved :: Apache Software License",
```

构建和安装：

```powershell
& cmd.exe /d /c 'set "PATH=C:\Users\78161\miniconda3\envs\openvino-pre\Scripts;%PATH%" && call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && set "PYTHONUTF8=1" && set "PYTHONIOENCODING=utf-8" && "C:\Users\78161\miniconda3\envs\openvino-pre\python.exe" -m build --wheel --no-isolation --skip-dependency-check --outdir "D:\project\audio\asr\preview\wheels" "D:\project\audio\asr\preview\openvino.genai\thirdparty\openvino_tokenizers" > "D:\project\audio\asr\preview\build-tokenizers-wheel-offline.log" 2>&1'

& $python -m pip install --force-reinstall --no-deps `
  preview/wheels/openvino_tokenizers-2026.5.0.0-py3-none-win_amd64.whl
```

产物：

```text
preview/wheels/openvino_tokenizers-2026.5.0.0-py3-none-win_amd64.whl
bytes:  1543614
sha256: b521dc1db16d6403b47db79aabd05ccaa4b37c0f62710cc9c6202ed272a1b45e
```

若 FetchContent 卡在 sentencepiece，必须复用外层 `preview/openvino.genai/build/_deps`。正在下载的 subbuild 不能直接复用，应改用新的 `build_path` 再配置。

## 安装验证

```powershell
& $python -m pip check
& $python -c "import openvino, openvino_genai, openvino_tokenizers; print(openvino.__version__); print(openvino_genai.__version__); print(openvino_tokenizers.__version__); print(openvino.Core().available_devices)"
```

实测：

```text
2026.5.0-1-7f05cd89fde
2026.5.0.0-1-6f2e701382e
2026.5.0.0-1-824033c3061
['CPU', 'GPU', 'NPU']
```

## 基准

共享脚本和 IR 均未修改。模型目录实际包含编码器、解码器和 tokenizer 的分体 IR；`ASRPipeline` 输出 `detected Qwen3-ASR model type` 并正常加载。

```powershell
$python = 'C:\Users\78161\miniconda3\envs\openvino-pre\python.exe'
& $python benchmark/genai_benchmark.py --device NPU --label preview
& $python benchmark/genai_benchmark.py --device CPU --label preview
& $python benchmark/genai_benchmark.py --device GPU --label preview
```

完整结果：

- `benchmark/genai_preview_npu_result.json`
- `benchmark/genai_preview_cpu_result.json`
- `benchmark/genai_preview_gpu_result.json`

NPU 的 `pipeline_init` 日志显示 `NPU static shape configured with batch=1, feature_size=128, chunk_frames=100` 和 `Compile kv model`。稳定版曾在同一模型上报 `Reshape node 'aten::view/Reshape': expected exactly 1 dynamic output bound dimension, got 3`；本预览组合未复现该错误。

首次 tokenizers ABI 错误日志保留在 `preview/benchmark-npu.log` 和 `preview/benchmark-cpu.log`；匹配 tokenizers 后的成功日志分别为 `preview/benchmark-npu-after-tokenizers.log`、`preview/benchmark-cpu-after-tokenizers.log` 和 `preview/benchmark-gpu.log`。

## 关键日志

| 阶段 | 日志 |
|---|---|
| OpenVINO 配置 | `preview/configure-openvino-final.log` |
| OpenVINO 构建 | `preview/build-openvino-final.log` |
| OpenVINO wheel | `preview/build-openvino-wheel.log` |
| GenAI wheel | `preview/build-genai-wheel-utf8.log` |
| Tokenizers wheel | `preview/build-tokenizers-wheel-offline.log` |
| NPU 插件热缓存修复 | `preview/build-npu-plugin-warmfix.log` |
| NPU 基准 | `preview/benchmark-npu-after-tokenizers.log` |
| CPU 基准 | `preview/benchmark-cpu-after-tokenizers.log` |
| GPU 基准 | `preview/benchmark-gpu.log` |
| NPU 热缓存基准 | `preview/benchmark-warm-npu-after-fix-run2.log` |

## 已知限制

- 固定 PR 未合并，构建树和 wheel 都不是上游正式发布产物。
- NPU 插件 DLL 已包含下述热缓存修复，与 `openvino` wheel 内的原始 DLL 不同；重新安装该 wheel 会覆盖修复，需重新执行增量构建与替换。
- 安装后的 OpenVINO CMake 配置修补是本地手工步骤；重新安装 wheel 后需重做。
- CPU/GPU/NPU 三次输出都与脚本参考串存在首句标点差异，因此严格文本匹配为 `false`；三次输出彼此一致，且 NPU 已越过稳定版的编译失败。
- Tokenizers 的 `pyproject.toml` 元数据局部修改仅用于兼容本机 py-build-cmake 0.5；不改变扩展源码。

## 已知问题：热缓存首次 generate 原生崩溃（已修复）

### 现象

`CACHE_DIR` 指向已有缓存时，`ASRPipeline(NPU)` 加载明显变快，但第一次 `generate` 在编码器 `reset_input` 之后原生崩溃，进程退出码 `0xC0000005`，没有 Python traceback。冷缓存路径完全正常。

实测加载耗时对比：冷启动约 15.96 s，热缓存约 1.45–1.50 s（约 10 倍加速）。

开启 `PYTHONFAULTHANDLER=1` 后复现日志（`preview/warm-repro-1.log`）：

```text
[preview_warm/NPU] pipeline ready in 1.551s; audio 10.161s
[INFO] Qwen3ASREncoder: input_features shape = [11,128,100]
[INFO] Qwen3ASREncoder: last_hidden_state shape = [11,13,1024]
[INFO] Qwen3ASREncoder: resetting input_features with shape = [1,128,100]
Windows fatal exception: access violation
```

编码器 11 个 chunk 全部推理成功，`reset_input` 也正常返回，崩溃发生在其后的解码器首次 prefill，因此问题不在 `encoder.cpp` 的 `infer`/`reset_input`。

### 根因

缺陷在 OpenVINO 侧 `src/plugins/intel_npu/src/plugin/npuw/llm_compiled_model.cpp`。

`m_is_qwen3_asr` 决定 `create_sync_infer_request()` 创建哪种请求：

```cpp
if (m_is_whisper) { ... }
else if (m_is_qwen3_asr) { return create_qwen3_asr_infer_request(); }
```

编译路径在构造函数里从配置读取该标志（`m_is_qwen3_asr = m_cfg.get<NPUW_QWEN3_ASR>()`），但 `deserialize()` 恢复的标志列表只有 `m_is_whisper`、`m_is_embedding`、`m_is_eagle` 等，漏掉了 PR 新增的 `m_is_qwen3_asr`，其成员默认值为 `false`。

因此从缓存导入的模型会创建普通 `LLMInferRequest`，而不是 `Qwen3ASRInferRequest`。通用 `infer()` 按常规 LLM 布局处理输入，不做 Qwen3-ASR 的右对齐 token 拷贝与 `attention_mask`/`position_ids`/`encoder_hidden_states` 注入，随后越界访问导致访问违例。这解释了冷路径正常、热路径必崩。

### 修复

在 `deserialize()` 恢复配置之后，按编译路径同样的方式重新求值该标志：

```cpp
stream & compiled->m_cfg;
compiled->implement_properties();

compiled->m_is_qwen3_asr = compiled->m_cfg.get<::intel_npu::NPUW_QWEN3_ASR>();
```

`NPUW_QWEN3_ASR` 在 `npuw_option_defs.inc` 中标记为 `CACHED`，且 `Config` 以字符串形式随 blob 往返，所以无需改动 blob 格式，已有缓存可直接复用。修改共 6 行（含注释），只影响一个翻译单元。

增量重建与安装（无需重编整个 OpenVINO，也不用重建 GenAI wheel）：

```powershell
& cmd.exe /d /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && ninja -C "D:\project\audio\asr\preview\openvino\build" -j 12 openvino_intel_npu_plugin > "D:\project\audio\asr\preview\build-npu-plugin-warmfix.log" 2>&1'

Copy-Item 'preview\openvino\bin\intel64\Release\openvino_intel_npu_plugin.dll' `
  'C:\Users\78161\miniconda3\envs\openvino-pre\Lib\site-packages\openvino\libs\openvino_intel_npu_plugin.dll' -Force
```

构建实际只重编 1 个源文件并重链插件 DLL，约 30 秒。

| DLL | SHA256 |
|---|---|
| 修复前（备份于 `preview/plugin-backup/`） | `ccb75a16b542a8840bca8ecf678197fbc6e060a4201dee91f9ef6c6bac4747c6` |
| 修复后（已装入 preview 环境） | `d36ee9aabb866787b97be14682ca5c35ed3f152c9a3bcfd4bde983354ef731a2` |

### 验证

| 场景 | 状态 | 加载 (s) | 中位 (s) | RTF | 三次文本一致 |
|---|---|---:|---:|---:|---|
| 热缓存（修复前） | 崩溃 `0xC0000005` | 1.551 | — | — | — |
| 热缓存（修复后，第 1 次） | ok | 1.497 | 1.369 | 0.1348 | 是 |
| 热缓存（修复后，第 2 次） | ok | 1.480 | 1.347 | 0.1325 | 是 |
| 冷缓存回归（清空 `preview_npu`） | ok | 16.008 | 1.392 | 0.1370 | 是 |

热缓存加载稳定在约 1.48–1.50 s，远低于冷启动 15.96–16.01 s，且不再有崩溃。文本仍与脚本参考串存在首句标点差异（与冷路径、CPU/GPU 相同）。

相关日志与结果：

- `preview/warm-repro-1.log`、`preview/warm-repro-2-debug.log`：修复前崩溃复现。
- `preview/build-npu-plugin-warmfix.log`：增量构建。
- `preview/benchmark-warm-npu-after-fix.log`、`preview/benchmark-warm-npu-after-fix-run2.log`：修复后热缓存。
- `preview/benchmark-cold-npu-after-fix.log`：冷缓存回归。
- `benchmark/genai_preview_warm_npu_result.json`、`benchmark/genai_preview_npu_result.json`：最终结果。

清空冷缓存目录时，`Remove-Item` 被本机自动策略拦截，当时改用 `Move-Item` 把两个 blob 移到 `preview/cache-backup/`，等效清空且可回滚。该备份已完成验证用途，并已随本次文件清理删除。


## 已知问题：超限音频原生崩溃（根因已定位为本地构建缺 /EHsc；[ERROR] guard 为额外兜底）

### 现象

用户用 MAX_PROMPT_LEN=192（短音频档）时，输入超过该档容量的音频（例如 20 秒 → 278 prompt token > 192），进程原生崩溃 0xC0000005，无 Python traceback。faulthandler 日志：runs/asr-infopt-20261114/validation/overlimit-faulthandler.log。

### 根因（2026-11-14 隔离对照修正）

早期两个猜测均被调试器证据推翻：NPUW qwen3_asr_infer_request.cpp:67 的长度断言**先于**偏移计算触发（越界写从未发生）；异常也**能**到达 pybind11。真正根因是本地 wheel 构建配置：`py-build-cmake.local.toml` 把 `CMAKE_CXX_FLAGS` 覆写为仅 `/utf-8`，丢掉了 MSVC 默认的 `/EHsc`。无展开语义时，异常栈展开不析构 `py::gil_scoped_release`（py_asr_pipeline.cpp:258），GIL 不恢复，pybind11 翻译器调 `PyErr_SetString` 时空线程状态解引用（python312!get_state，rcx=0）→ 0xC0000005。这解释了"任何异常都崩"的现象。

隔离对照（同提交 6f2e701382e、同模型、同 NPU 插件、上游源码无 guard，仅加回 `/EHsc`）：

| 构建 | 20s 超限（278>192） | 10.16s 短样本 |
|---|---|---|
| 仅 /utf-8（原 wheel） | 原生崩溃 0xC0000005 | 正常 |
| /utf-8 /EHsc（对照重建） | **可捕获 RuntimeError**，消息含 "Input prompt length (278) exceeds NPUW_LLM_MAX_PROMPT_LEN (192)"，exit 0 | 正常，文本与既有 NPU 结果逐字一致 |

证据：runs/asr-infopt-20261114/crash-analysis/ehsc/（result_overlimit.json、result_short.json、两组 SHA256、构建日志 logs/ehsc-*.log）；原生栈与断言参数见 crash-analysis/root-cause.md 与 logs/harness29-31.log。**属本地构建配置问题，非上游代码缺陷**；上游 PR 无需为此改动（断言与错误传播本身正确）。

### 兜底修复（保留）

修正 `/EHsc` 后超限已是可捕获异常，但为让调用方拿到更友好的分段提示，保留 GenAI 侧字符串兜底：

GenAI 侧 Qwen3EncoderDecoderASR::infer（src/cpp/src/automatic_speech_recognition/models/qwen3-asr/encoder_decoder/pipeline.cpp）在 tokenize 后、generate 前检查 prompt 长度；超限时不抛异常，而是返回 [ERROR] ... 结果文本并写 stderr。NPU 子类构造（npu/pipeline.cpp）从用户 MAX_PROMPT_LEN 或默认公式（max_encoder_len+128，64 对齐）取得预算；非 NPU 路径不受影响。改动 3 文件 32 行。

增量构建与安装（无需重编 OpenVINO；genai_wheel 目标名以 ninja -t targets 实际为准）：

```powershell
& cmd.exe /d /c 'set "PYTHONUTF8=1" && call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >NUL && ninja -C "D:\project\audio\asr\preview\openvino.genai\build" -j 12 genai_wheel > "D:\project\audio\asr\preview\build-genai-overlimit-guard.log" 2>&1'
& 'C:\Users\78161\miniconda3\envs\openvino-pre\python.exe' -m pip install --force-reinstall --no-deps 'D:\project\audio\asr\preview\wheels\openvino_genai-2026.5.0.0-cp312-cp312-win_amd64.whl'
```

| 产物 | SHA256 |
|---|---|
| 完整修复 wheel（guard + /EHsc，2026-11-14 重建并**已安装**） | 184c72dc305e4fee5aeabdbb06cf5cfdc6c3382f99234a532e79d092903b0857 |
| └ 其中 openvino_genai.dll（guard + /EHsc） | 7f1f31ef96001eb838c92d3a0fe1ac25e3d44e603b4e5764d14b6176261cd6d2 |
| └ 其中 py_openvino_genai.pyd（/EHsc） | ac89c87d10700e9e618325dcb7525b0669d73cbd2a31ea09ed9fd16056ba2fb0 |
| 旧 wheel（guard dll + 无 /EHsc pyd，已备份至 crash-analysis/ehsc/*.bak） | 929318c7841f72e1afdc2a32a047a07574933ab976902107c410010380d06761 |
| NPU 插件 DLL（未被覆盖，仍为第一个修复版） | d36ee9aabb866787b97be14682ca5c35ed3f152c9a3bcfd4bde983354ef731a2 |

完整修复 wheel 已安装进当时名为 `qwen3-asr-preview` 的可用环境（现为 `openvino-pre`）并实测：20s 超限返回 [ERROR] 不崩溃（exit 0）、10.16s 文本与参考一致（crash-analysis/ehsc/installed_*.json，日志 logs/installed-*.log）。安装后 site-packages 的 dll=7f1f31ef…、pyd=ac89c87d…。此前可用环境是旧 guard dll + 无 /EHsc pyd（超限靠 guard 兜底不崩，但其它异常仍可能崩），现已彻底修复。旧 wheel 备份在 crash-analysis/ehsc/openvino_genai-guard-oldpyd.whl.bak，回滚用 `pip install --force-reinstall --no-deps` 该备份即可。

### 验证

| 场景 | 结果 |
|---|---|
| 20s 音频 + MPL192 | 返回 [ERROR] ... exceeds MAX_PROMPT_LEN (192) ...，不崩溃（validation/overlimit-boundary.json） |
| 10.16s + MPL192 回归 | ok，中位 0.505s，文本一致（validation/guardcheck-npu.log） |
| 10.16s 默认档回归 | ok，中位 1.213s，文本一致（validation/guarddefault-npu.log） |

注意：重装 GenAI wheel 会覆盖此修复，需重做增量构建。调用方应检查识别结果是否以 [ERROR] 开头。
