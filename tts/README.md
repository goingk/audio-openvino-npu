# Qwen3-TTS 0.6B 本地环境（声音克隆）

模型为 `Qwen/Qwen3-TTS-12Hz-0.6B-Base`（声音克隆变体），位于 `models/Qwen3-TTS-12Hz-0.6B-Base`，来源为 ModelScope，约 2.4GB，已内置 speech_tokenizer，无需单独下载 Tokenizer。主路径是 OpenVINO GenAI（fp16 IR），官方 `qwen-tts` PyTorch 包保留为参考实现。`runtime/npu_profile.json` 当前把全 NPU `full` 设为默认 profile；候选 F 已通过独立质量、性能、稳健性和 ASR 隔离验收并完成发布冒烟。

默认克隆音色遵循 AGENTS.md：`Voice Repository/八重神子.wav`（5.195 秒，48kHz 单声道）。其文字稿由本机 Qwen3-ASR-0.6B 转录得到，与音频元数据一并记录在 `assets/reference.json`：

> 哎呀，小家伙，你对我的口味了解得很清楚吗？

## 环境

当前交付只使用 `openvino-pre`；`openvino` 是正式环境，本机不再保留
`qwen3-tts`。下面仅保留历史 IR 重新导出所需的环境重建配方，不是当前 NPU
运行或验收的前置步骤。

使用 Conda 管理独立环境，Python 依赖使用 pip 安装。以下命令会重建仅用于
IR 导出的 `qwen3-tts` 环境，并通过清华大学镜像安装依赖：

```powershell
conda create -n qwen3-tts python=3.12 pip -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate qwen3-tts
python -m pip config --site set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

PyTorch 需要 Intel GPU（XPU）专用构建，国内无镜像，从 PyTorch 官方源单独安装（这是对"优先国内镜像"的唯一例外）：

```powershell
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/xpu
python -m pip check
```

钉住 torch 2.11.0 与 OpenVINO GenAI 的 Qwen3-TTS 导出要求一致，为后续 NPU 探索留路。本机 torch 2.11.0+xpu 已能识别 Arc B390，未触发 2.15.0 升级。若更换机器后 `torch.xpu.is_available()` 为 False，可改装 `torch==2.15.0 torchaudio==2.15.0`（同一 XPU 源）。

实际安装版本：Python 3.12.16、torch 2.11.0+xpu、torchaudio 2.11.0+xpu、transformers 4.57.3、qwen-tts 0.1.1、modelscope 1.40.3。`pip check` 通过。不安装 flash-attn（仅支持 CUDA），推理使用 SDPA 注意力。

## 模型下载

```powershell
modelscope download --model Qwen/Qwen3-TTS-12Hz-0.6B-Base --local_dir D:\project\audio\tts\models\Qwen3-TTS-12Hz-0.6B-Base
```

## OpenVINO 推理（推荐）

复用 ASR 项目的 `openvino-pre` 环境（OpenVINO 2026.5 preview 构建，含本地 NPU 插件修复，**不要在该环境重装 openvino wheel**）。IR 位于 `models/Qwen3-TTS-12Hz-0.6B-Base-ov`（fp16，10 对 XML/BIN，约 1.73GiB），历史上由 `qwen3-tts` 环境导出；该环境已在本次交付完成后删除，现有运行不需要它。

```powershell
conda activate openvino-pre
python synthesize_ov.py --device NPU --text "今天天气真不错，我们下午一起去公园散步吧。" --out outputs/ov_smoke_zh_npu.wav
python synthesize_ov.py --device GPU --text "今天天气真不错，我们下午一起去公园散步吧。" --out outputs/ov_smoke_zh_gpu.wav
python benchmark/benchmark_ov.py --device all
```

`synthesize_ov.py` 参数：`--device CPU|GPU|NPU`、`--npu-profile auto|full|hybrid`、`--text`、`--language`、`--ref-audio`、`--ref-text`、`--seed`、`--max-new-tokens`、`--cache-dir`、`--out`。`--npu-profile` 只对 `--device NPU` 生效；`auto` 读取 `runtime/npu_profile.json`，当前解析为 `full`。参考音频自动重采样到 24kHz（OV GenAI 不做重采样）；ICL 克隆模式使用 `ref_audio + ref_text`；模型缓存默认在 `benchmark/ov_cache/<device>`。

基础对照（同句同参考，预热 1 + 计时 3，seed=1234）如下。NPU 的最终选型数据见后文和 [benchmark/README.md](benchmark/README.md)，两组协议不同，不能混作同一轮 p50：

| 设备 | 中位耗时 | 中位 RTF | 冷加载 | 热加载 |
| --- | ---: | ---: | ---: | ---: |
| GPU（Arc B390） | 6.07 秒 | 1.106 | 14.56 秒 | 2.88 秒 |
| CPU | 10.02 秒 | 2.408 | 1.17 秒 | 0.60 秒 |

NPU 最终交替配对各取 20 次：默认候选 `full`（F）p50=3.806992s、p95=3.916524s；备选 `hybrid`（H1）p50=3.492241s、p95=3.587228s。F/H1=1.0901285，满足“最慢不超过最快合格 NPU 候选 110%”时的全 NPU 优先规则。完整协议、加载/写出开销、阶段瓶颈和同图试验见 benchmark 文档。

### IR 导出（重建时）

导出在 `qwen3-tts` 环境进行。optimum-intel 需含 Qwen3-TTS 导出器的版本（PyPI 2.2.0 及更早不含；本机从官方提交 c46fb912 安装 2.3.0.dev0，`--no-deps` 保护 XPU torch 栈）：

```powershell
conda activate qwen3-tts
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple "optimum-intel[openvino] @ git+https://github.com/huggingface/optimum-intel.git@c46fb912366bc9d25b8395621d885a457369228d" --no-deps
optimum-cli export openvino --model models\Qwen3-TTS-12Hz-0.6B-Base --trust-remote-code --weight-format fp16 models\Qwen3-TTS-12Hz-0.6B-Base-ov
```

导出约 44 秒。导出后 transformers 必须保持 4.57.3、torch 2.11.0+xpu。

## PyTorch 用法（参考实现）

`synthesize.py` 默认使用 `Voice Repository/八重神子.wav` 及其文字稿作为参考，设备默认 auto（XPU 可用则用 XPU）：

```powershell
conda activate qwen3-tts
python synthesize.py --text "今天天气真不错，我们下午一起去公园散步吧。" --language Chinese --out outputs/smoke_zh.wav
python synthesize.py --text "Hello, this is a voice cloning test with Qwen3 TTS." --language English --out outputs/smoke_en.wav
```

参数：`--device auto|xpu|cpu`、`--text`、`--language`（默认 Chinese）、`--ref-audio`、`--ref-text`、`--out`。设备策略：XPU 优先用 bfloat16，失败则 XPU float32 重试，再失败回退 CPU float32；CPU 固定 float32（与 ASR 基准口径一致）。脚本打印 JSON（设备、精度、采样率、音频时长、加载/生成耗时、RTF、样本有限性），并对非有限样本或时长 ≤1 秒的输出以退出码 2 报错。

首次 XPU 运行会触发 SYCL 内核编译，耗时数分钟属正常。运行时提示找不到 `sox` 命令为非致命警告，不影响 WAV 写出。

## 测试结果

冒烟测试（XPU/bfloat16，无回退）：

| 用例 | 音频 | 时长 | 采样率 | 生成耗时 | RTF |
| --- | --- | ---: | ---: | ---: | ---: |
| 中文 | outputs/smoke_zh.wav | 4.96 秒 | 24kHz | 64.77 秒 | 13.06 |
| 英文 | outputs/smoke_en.wav | 5.36 秒 | 24kHz | 60.29 秒 | 11.25 |

两个 WAV 样本均为有限值、能量正常。音色是否接近参考音频需人耳试听确认。

后端速度基准（固定中文句 + 固定参考音频，预热 1 次 + 计时 3 次）见 [benchmark/README.md](benchmark/README.md)。PyTorch 路径充分预热后 XPU 与 CPU 端到端基本打平（约 16s vs 17s）：GPU 峰值算力实为 CPU 的 20–38 倍，但 batch=1 自回归解码受逐算子提交开销限制无法发挥，诊断见 [benchmark/diagnostics/README.md](benchmark/diagnostics/README.md)。OpenVINO GenAI 是当前主路径；NPU 最终配对的默认候选为全 NPU。

完整的优化过程、PyTorch 诊断、NPU 补丁、设备编排、流式与融合实验见
[docs/tts-optimization.md](../docs/tts-optimization.md)。

## Intel NPU

已通过 TTS 本地补丁 GenAI（`runtime/openvino_genai`，仅该进程内加载，不改 openvino-pre 环境）在 NPU 跑通声音克隆。`full` 把 Talker、Code Predictor、音频编解码器和嵌入放到 NPU 静态路径，仅梅尔前处理留在 CPU；`hybrid` 保留为已验证备选（Talker+Predictor NPU，解码 GPU，参考编码 CPU）。

独立验收结论：F 音质 8/8 通过，候选与 GPU 对照 CER 均为 0/248；对照/候选的音色余弦均值为 0.987194/0.985378，最大降幅 0.003298（门限 0.05）。连续 20 次稳健性为零失败且零串扰；40 次热进程 RSS 增加 5.3 MB；强制 231/232/255 帧分别得到 443520/445440/489600 个样本。ASR 隔离 PASS，修订版 payload 与运行时哈希未变，正常转写全匹配，超限输入返回 `[ERROR]`。冻结配对 F/H1=109.01%，Reviewer 新缓存复测 109.44%，均满足 110% 的全 NPU 优先规则。

```powershell
conda activate openvino-pre
# 默认 NPU（auto 当前读取 full；仅默认参考音频）
python synthesize_ov.py --device NPU --text "今天天气真不错，我们下午一起去公园散步吧。" --out outputs/ov_npu.wav
# 显式选择已验证备选 hybrid（非默认参考音频需同时提供 --ref-text）
python synthesize_ov.py --device NPU --npu-profile hybrid --text "..." --out outputs/ov_npu_hybrid.wav
# 回退 GPU（原始 IR + 原版 GenAI，不加载本地补丁）
python synthesize_ov.py --device GPU --text "..." --out outputs/ov_gpu.wav
```

`--npu-profile auto|full|hybrid` 仅对 `--device NPU` 生效；`auto` 读取 `runtime/npu_profile.json` 并解析为 `full`。NPU 路径自动把 `runtime/openvino_genai` 置于 sys.path 首位并指向 openvino-pre 的匹配 Tokenizers DLL；最终 ASR 守卫的 6 个模式均以 `status=ok` 完成。

输入范围：预填充 <=192 token；NPU 生成上限为 256 token。CLI 请求 `--max-new-tokens > 256` 会在加载模型前明确报错 `[error] NPU max_new_tokens request ... exceeds the validated cap 256; no output was written`，退出码 1 且不写 WAV。若合法请求在 256 token 处未产出 EOS，CLI 同样以错误结束且不写输出。`full` 只接受默认参考音频及文字稿；full 换参考、或 hybrid 换参考但未给 `--ref-text`，都会在加载前以退出码 1 拒绝且不写输出。换参考时使用 hybrid/GPU，并显式提供 `--ref-text`。

`full` 的固定中文 smoke 以 `npu_profile=full` 自动解析成功，输出 4.64s、`stop_reason=eos`，热缓存加载 1.78s。冷缓存编译、首条和稳态开销差异较大，分别记录，不能把编译峰值计入 p50；详见 [benchmark/README.md](benchmark/README.md)。

修复要点（详见 `runs/tts-npu-20261114/diagnosis/trace.md`）：Code Predictor 五维 GQA 注意力改写为四维交错（h=2g+r，Tile 需先 Unsqueeze 单例内轴）；Talker 走 NPUW 静态预填充（SHARED_HEAD=YES）；codec encoder cdist 改写为 max(0,‖x‖²+‖book‖²−2x·book) 并接受 f16 码本；静态嵌入按 192 分块支持长文本。补丁 `runtime/qwen3-tts-genai.patch` 可重放，构建脚本 `runs/tts-npu-20261114/build-genai.ps1`。

最终证据：`runs/tts-npu-20261114/validation/review-F-20261115-final.md`、`validation/gate.json`、`validate/reviewer-final-20261115-r1/pair/reviewer-final-pair.json`、`validate/reviewer-final-20261115-r1/quality/quality_independent.json`、`validate/reviewer-final-20261115-r1/robustness/`、`validate/reviewer-asr-20261115/asr-comparison.json` 和 `validate/final-F-cli-smoke-20261115.json`。
