# safeline

[English](README.md) | 简体中文

> **开发中（Work in Progress）**：本仓库仍在持续开发，接口、脚本与训练配置可能随实验迭代发生变化；生产使用前请先核对当前源码与 [CHANGE.md](CHANGE.md)。

`safeline` 是一个面向**多模态决策任务**的训练与推理框架，基于 JEV System-1 决策范式实现，覆盖：

- 多模型家族（Qwen3.5 / Qwen3.8 / Qwen4 / Gemma4 / Gemma4-Unified / Muse-Glimmer）；
- 三阶段训练流程（warmup → SFT → RLCD 强化学习）；
- 图像 + 文本多模态输入；
- 43 槽决策头协议（支持最多 32 个 choice 选项）；
- LoRA 与全量微调、FSDP2 分布式训练、断点续训；
- 兼容 TypeSafe System One API 的推理服务。

---

## 目录

- [核心功能](#核心功能)
- [系统模块](#系统模块)
- [环境与安装](#环境与安装)
- [数据获取与格式](#数据获取与格式)
- [快速开始](#快速开始)
- [训练阶段说明](#训练阶段说明)
- [命令行参数](#命令行参数)
- [决策头协议](#决策头协议)
- [模型家族支持](#模型家族支持)
- [推理部署](#推理部署)
- [评测](#评测)
- [测试](#测试)
- [项目状态与路线图](#项目状态与路线图)
- [许可证](#许可证)

---

## 核心功能

### 1. 三阶段训练

| 阶段 | 说明 | 可训练参数 | 支持模式 |
|---|---|---|---|
| `warmup` | 冻结多模态 backbone，仅训练决策头（替代 `lm_head` 的判别头），使头在预训练表征上拟合教师分布 | 决策头 | full（仅头） |
| `sft` | 监督蒸馏 `KL(teacher‖model) + rps_w·RPS(score)`，训练 backbone + 决策头 | backbone + 决策头 | LoRA / full |
| `rl` | RLCD（Reinforcement Learning for Calibrated Decisions）：恰当评分奖励 + GRPO/REINFORCE + SFT 锚定 + 可选参考模型 KL，训练 backbone + 决策头 | backbone + 决策头 | LoRA / full |

### 2. 多模态输入

- 每条样本包含图像路径 + 问题 + 选项/等级 + 目标分布；
- 按家族自动选择图像占位符与图像处理器预算：
  - Qwen：`<|vision_start|><|image_pad|><|vision_end|>`，按像素预算缩放；
  - Gemma4：`<|image|>`，按 `max_soft_tokens` 控制视觉 token 数；
  - Muse：`<|patch|>`，按 `max_image_tokens` 控制；
- Prompt 永不截断：超出 `--max_len` 直接报错，避免静默丢失视觉 token。

### 3. 多模型家族

自动识别 Hugging Face 配置中的 `model_type`，统一封装为家族类，屏蔽 processor、视觉塔、logit 变换、checkpoint 键名等差异。

### 4. 32 选项 / 43 槽决策协议

- 43 槽固定布局：`noul` 0–1、`score` 2–10（9 级）、`choice` 11–42（32 个标签 `A..Z` + `AA..AF`）；
- verbalizer token id 按 tokenizer 动态解析，不写死词表；
- 决策头从底座 `lm_head` 对应行初始化，保证第 0 步复现受限的预训练分布；
- 自动对齐 Gemma4/Muse 的 `final_logit_softcapping` 与 Muse `output_multiplier`。

### 5. 分布式与训练效率

- FSDP2 逐层分片 + 根模块分片，支持 `--cpu_offload`（参数/梯度/优化器状态放主机内存）；
- Gradient checkpointing、多模态 micro-batch 按真实 token 预算打包；
- 图像编码线程池并行（`--workers`），数据准备与当前步计算重叠；
- 超大叶模块（如 Qwen4 的 20B 参数 n-gram embedding）单独分片、常驻 GPU；
- 流式 safetensors 加载（仅 rank0 按张量/行分块/分片读取后广播），无需实例化完整大模型；
- 断点续训（DCP 状态 + RNG + meta），`--save_state_every` / `--resume`。

### 6. 推理服务

- 兼容 TypeSafe System One `POST /v1/systemone` 与 `GET /health`；
- 支持 JSON（`data_base64` 内嵌图片）与 `multipart/form-data` 图片上传；
- 支持 noul（0–1 概率）、choice（2–32 选项）、score（2–9 等级）题型；
- 直接加载 safeline checkpoint（LoRA adapter 或全量权重 + `head.pt`）。

---

## 系统模块

```text
safeline/
├── __init__.py            # 包入口与版本
├── data.py                # Vision-Decision 数据加载、prompt 模板、43 槽协议常量
├── losses.py              # 监督损失：KL + 有序 RPS（+ 可选 Brier）
├── rlcd.py                # RLCD：恰当评分奖励、优势、策略损失、KL/锚定项
├── metrics.py             # 指标：KL、top1、ECE、AUROC、score MAE
├── resume.py              # 断点续训：DCP 模型/优化器状态、RNG、meta
├── train.py               # 三阶段统一训练入口（warmup/sft/rl × lora/full）
├── eval.py                # 独立评测入口
├── serve.py               # System One 推理服务
├── assets.py              # 请求图片资产解析（base64 / multipart，安全校验）
└── modeling/              # 多家族建模包
    ├── __init__.py        # 统一导出
    ├── protocol.py        # verbalizer 解析、43 槽 DecisionHead、last_hidden
    ├── encoder_mixin.py   # MultimodalEncodingMixin：processor 加载、编码、collate
    ├── fsdp_mixin.py      # FSDPShardingMixin：逐层 shard、非持久 buffer 重建
    ├── weight_mixin.py    # WeightLoadingMixin：流式 safetensors 权重加载
    ├── base.py            # SafelineFamily（组合上述 Mixin）
    ├── families.py        # Qwen3_5Family/Qwen4Family/Gemma4Family/
    │                      # Gemma4UnifiedFamily/MuseFamily 与 FAMILIES 注册表
    ├── checkpoint.py      # load_sharded_body、LoRA/全量/头加载与保存、推理加载
    └── utils.py           # 路径解析 resolve_base_dir、键名规范化
scripts/                 # 全部可运行入口（约定见 scripts/README.md）
├── run_warmup.sh          # 原语：阶段 1 warmup 启动器
├── run_sft.sh             # 原语：阶段 2 SFT 启动器（LoRA / full）
├── run_rl.sh              # 原语：阶段 3 RLCD 启动器（LoRA / full）
├── run_pipeline.sh        # 工作流：prepare→warmup(1)→sft(2)→验证集分析→rl(2)→测试集报告
├── prepare_data.py        # 工具：强随机 8:2 train/test 切分（默认 seed=2030）
├── analyze_sft.py         # 工具：留出验证/测试集报告（base / warmup / SFT / RL）
├── calibrate.sh           # 工具：吞吐/显存校准（确定流水线 batch/micro 默认值）
├── serve.sh               # 部署推理服务
└── query.sh               # curl 请求示例（支持 url/file/model/transport）
tests/
├── test_core.py           # 协议/损失/指标/RLCD 数学单测
├── test_modeling.py       # 家族识别与包结构测试
├── test_scripts.py        # 调度脚本默认值与参数转发测试
└── test_integration.py    # 真实模型集成冒烟测试（缺少模型时跳过）
output/
├── models/                # 训练产出模型（best/last/stepNNNNN）
└── logs/                  # 训练与部署日志
```

### `scripts/` 目录内部

全部可运行的 shell/python 入口集中在 `scripts/`（约定详见 `scripts/README.md`），分两层：

- **单阶段启动原语**（`run_warmup.sh` / `run_sft.sh` / `run_rl.sh` / `serve.sh` /
  `query.sh`）：每个脚本只封装一个操作，纯环境变量参数转发，不含编排逻辑；
- **工作流与工具**（`run_pipeline.sh`、`prepare_data.py`、`analyze_sft.py`、
  `calibrate.sh`）：数据准备、组合原语的多阶段流水线、效果分析与参数校准。
  模型、数据与运行名一律由参数传入（如 `--base`），不写死。

### 模块职责与继承关系

- `SafelineFamily(MultimodalEncodingMixin, FSDPShardingMixin, WeightLoadingMixin)`：所有家族包装类的公共基类，提供 processor/编码/collate、FSDP2 分片与非持久 buffer 重建、流式权重加载及决策头初始化行提取。
- `Qwen3_5Family`：Qwen3.5 / Qwen3.8（`model.visual + model.language_model`）。
- `Qwen4Family`：Qwen4-A3B MoE；离线 processor 使用仓库自带 `tokenizer-compat` + 内置 `Qwen3VLProcessor`，避免依赖 `xgrammar/tvm_ffi`。
- `Gemma4Family`：Gemma4（含视觉塔，裁剪未使用的 audio tower）。
- `Gemma4UnifiedFamily(Gemma4Family)`：Gemma4-12B encoder-free 视觉嵌入，重写 checkpoint 键名映射。
- `MuseFamily`：Muse-Glimmer-1.5（视觉塔 + adapter/projector，logit softcap + output multiplier）。
- `get_family(base)`：读取 `config.json` 的 `model_type` 并实例化对应家族；支持嵌套权重目录自动定位。

---

## 环境与安装

### 系统要求

- Linux，Python 3.10+（仓库自带 `.venv` 使用 Python 3.12）；
- 建议 NVIDIA GPU（CUDA）用于训练/推理；CPU 可用于单元测试；
- 大规模模型（27B/30B/35B）单机训练需配合 `--cpu_offload` 与较小 `--micro_tokens`；
- 离线环境默认 `USE_HUB_KERNELS=0`，不访问 Hugging Face Hub 下载内核。

### 安装依赖

```bash
cd safeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 可编辑安装（暴露 safeline 包及可选 extras）
pip install -e .
```

主要依赖：

| 依赖 | 用途 |
|---|---|
| `torch>=2.6` | 训练与推理核心（FSDP2 / DTensor） |
| `transformers>=5.17,<6` | 多模态模型与 processor |
| `peft>=0.21` | LoRA 适配器 |
| `accelerate>=1.0` | 设备与分布式辅助 |
| `safetensors>=0.4` | 流式权重读取与保存 |
| `pyarrow` / `pandas` | Vision-Decision parquet 数据 |
| `pillow>=10` | 图像解码与预处理 |
| `scikit-learn` | AUROC 等指标计算 |
| `flash-linear-attention>=0.5.2` | Qwen3.5 Gated DeltaNet Triton 内核（推荐 CUDA） |
| `fastapi` / `uvicorn` / `python-multipart` / `httpx` | System One 推理服务与请求示例 |
| `tiktoken` | Qwen4 原始 tokenizer 可选依赖（默认使用兼容 tokenizer） |

可选依赖组（`pip install -e ".[serve]"`、`".[dev]"`）：

| Extra | 包含包 |
|---|---|
| `serve` | `fastapi`、`uvicorn`、`python-multipart`、`httpx` |
| `dev` | `pytest`、`ruff` |
| `qwen` | `tiktoken`、`flash-linear-attention` |

### 验证安装

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_modeling.py tests/test_scripts.py -q
```

---

## 数据获取与格式

**数据下载**：数据集托管于 Hugging Face：<https://huggingface.co/datasets/ZJUICSR/JEV-Vision>。

```bash
# 方式一：使用 huggingface-cli（推荐）
huggingface-cli download ZJUICSR/JEV-Vision --repo-type dataset --local-dir data/Vision-Decision

# 方式二：git clone（需要 git-lfs）
git lfs install
git clone https://huggingface.co/datasets/ZJUICSR/JEV-Vision data/Vision-Decision
```

下载后数据目录包含 `train.parquet` 与 `images/` 图片目录，训练时通过 `--data`（或脚本环境变量 `DATA`）指向 `train.parquet`。

默认（本机）训练数据：`/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet`（可通过 `--data` 覆盖）。

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | 标量 | 样本 ID |
| `kind` | 字符串 | `noul` / `score` / `choice` |
| `file` / `modality` / `state` | 字符串 | 图片路径（新版用 `file` + `modality`，如 `image`；旧版用 `state`） |
| `question` | 字符串 | 问题文本 |
| `criteria` | list/dict/JSON 字符串 | 选项或等级文本 |
| `target` | list/float/JSON 字符串 | 目标分布；noul 单值为 P(肯定) |
| `source` / `lang` / `version` | 字符串 | 来源、语言与数据版本（v1–v5）元数据（可选） |

题型约束：

- `noul`：2 个 criteria + 1 个 target（P(肯定)），规范化为 `options=["false","true"]`, `target=[1-p, p]`；
- `score`：2–9 个有序等级，保留顺序，损失中加入有序 RPS 项；
- `choice`：2–32 个自由文本选项，渲染为 `A) ...` … `AF) ...`。

划分与增强：

- 按图片划分 train/val（`--val_images` 张图、`--val_n` 条上限），避免同图题目泄漏；
- 训练按 epoch 做题型分层无放回打乱（各题型轮转交错），随机种子由 epoch 决定，多卡可复现；
- choice 默认 50% 概率做选项顺序置换（`--perm`），target 同步重排。

---

## 快速开始

以下示例假设使用 GPU 0,1 与默认数据路径；模型路径按本地实际位置修改。

### 1. warmup（1 epoch，仅训练决策头）

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
BATCH=128 MICRO_TOKENS=8192 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EPOCHS=1 EVAL_EVERY=250 VAL_IMAGES=40 VAL_N=120 \
SAVE_STATE_EVERY=250 WORKERS=16 \
bash scripts/run_warmup.sh
```

产物：`output/models/warmup/best`（`head.pt` + `safeline_meta.json`），日志：`output/logs/warmup.log`。

### 2. SFT（LoRA，2 epoch）

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
MODE=lora INIT=output/models/warmup/best \
BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EPOCHS=2 LR=1e-4 HEAD_LR=2e-4 \
EVAL_EVERY=500 VAL_IMAGES=40 VAL_N=120 \
SAVE_STATE_EVERY=500 WORKERS=16 \
bash scripts/run_sft.sh
```

全量微调示例：

```bash
GPUS=0,1 MODE=full BASE=/hub/models/Qwen/Qwen3.8-27B/Qwen/Qwen3___8-27B \
  CPU_OFFLOAD=1 BATCH=64 MICRO_TOKENS=2048 MAX_PIXELS=65536 IMAGE_TOKENS=64 \
  bash scripts/run_sft.sh
```

### 3. RLCD（LoRA，2 epoch）

```bash
GPUS=0,1 \
BASE=/hub/models/Qwen/Qwen3.5-9B \
MODE=lora INIT=output/models/sft/best \
ALGO=grpo GROUP_SIZE=4 REWARD=brier KL_W=0.2 SFT_W=0.5 \
EPOCHS=2 LR=1e-5 HEAD_LR=2e-5 \
BATCH=128 MICRO_TOKENS=4096 MAX_LEN=4096 \
MAX_PIXELS=131072 IMAGE_TOKENS=128 \
EVAL_EVERY=500 WORKERS=16 \
bash scripts/run_rl.sh
```

常用脚本环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `GPUS` | `0,1` | 参与训练的 GPU 列表（同时决定 `nproc_per_node`） |
| `BASE` | `/hub/models/Qwen/Qwen3.5-4B` | 底座模型目录 |
| `DATA` | Vision-Decision `train.parquet` | 训练数据 |
| `INIT` | 空 / `output/models/sft/best`（RL） | 初始化 checkpoint |
| `MODE` | `lora`（warmup 为 full） | `lora` 或 `full` |
| `NAME` / `OUT` | 阶段名 / `output/models/$NAME` | 输出模型目录 |
| `LOG_DIR` | `output/logs` | 日志目录 |
| `BATCH` | `64` | 每优化步全局样本数 |
| `MICRO_TOKENS` | `4096` | 每卡 micro-batch token 预算 |
| `EPOCHS` / `STEPS` | `0` / `0` | 训练轮数 / 显式步数（`--steps` 优先；默认轮数：warmup/SFT 为 1，RL 为 3） |
| `LORA_R` / `LORA_ALPHA` / `LORA_DROPOUT` | `32` / `32` / `0.05` | LoRA 配置 |
| `LR` / `HEAD_LR` | `0`（阶段默认） | backbone / 决策头学习率 |
| `CPU_OFFLOAD` | `0` | 设为 `1` 开启 FSDP2 CPU offload |
| `NO_GC` | `0` | 设为 `1` 关闭 gradient checkpointing |
| `RESUME` | `0` | 设为 `1` 从 `<out>/state` 续训（无状态时退出码 2） |
| `WORKERS` | `2` | 图像编码线程数 |

### 一键流水线：`scripts/run_pipeline.sh`

LoRA 配方（准备数据 → warmup 1 epoch → SFT 2 epochs → 自动验证集分析 →
RL 2 epochs → 测试集报告）在 GPU 0,1 上串成无人值守流水线。**模型不写死，
必须用 `--base` 传入**；各阶段可用 `--stages` 单独执行：

```bash
bash scripts/run_pipeline.sh --base /hub/models/Qwen/Qwen3.8-27B    # 全部阶段
bash scripts/run_pipeline.sh --base $BASE --stages sft,rl           # 从 SFT 续跑
bash scripts/run_pipeline.sh --base /path/to/small-model --name smoke --stages warmup
SMOKE=1 bash scripts/run_pipeline.sh --base $BASE                   # 每阶段 3 步冒烟
```

命令行参数：`--base PATH`（必填）、`--data 源parquet`（默认
`/hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet`）、`--stages warmup|sft|rl|all`、
`--name NAME`（默认取 base 目录名小写）、`--seed`（2030）、`--train-ratio`（0.8）、
`--split-by image|row`。

* **阶段 0 —— `scripts/prepare_data.py` 每次强制执行**（按 seed 确定性生成 +
  原子写入，重复运行安全且可自愈）：重建 **seed 2030** 的强随机 **8:2 切分**，
  输出 `output/data/{train,test}.parquet` 与 `manifest.json`。默认 `--by image`
  将同一图片的 noul/score/choice 三行保持在同一侧（避免 test 集视觉泄漏）；
  `--by row` 为字面行级切分。
* 三个阶段（warmup、sft、rl）均在**随机顺序**的 80% 训练集上训练
  （`RANDOM_ORDER=1` → `--random_order`，每 epoch 全表统一洗牌）。
* 被选中且已有 `last/` checkpoint 的阶段自动跳过；`RESUME=1` 从各阶段保存的
  优化器状态续训。
* 同时选中 SFT 与 RL 时，SFT 结束后自动输出 `output/logs/<name>-sft-analysis.md`
  （base / warmup / SFT 的 KL / top-1 / ECE 对比），随后**无需确认**自动进入 RL；
  RL 完成后在**留出测试集**上做 base/warmup/SFT/RL 四向终评
  （`output/logs/<name>-test-report.md`）。
* 所有超参仍为环境变量（`BATCH_SFT`、`MICRO_SFT`、`EPOCHS_RL`、`SEED`、
  `TRAIN_RATIO`、`SPLIT_BY`……），见脚本头部注释。
* 校准结论（`scripts/calibrate.sh`，2×96GB）：更大 batch 不提升行吞吐（瓶颈为跨卡
  FSDP all-gather），默认 `BATCH=128`，`MICRO_TOKENS` 分别为 8192/6144/4096，
  峰值显存 32/43/68 GB，无需 CPU offload。

### 单独准备数据切分

```bash
.venv/bin/python scripts/prepare_data.py \
    --data /hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet \
    --outdir output/data --seed 2030 --train_ratio 0.8 --by image
```

随后以 `output/data/train.parquet` 训练任意阶段（传 `--random_order`
或设 `RANDOM_ORDER=1`，`scripts/run_*.sh` 现已默认开启）。

### 直接调用训练入口

```bash
torchrun --nproc_per_node 2 -m safeline.train \
  --base /hub/models/Qwen/Qwen3.5-9B \
  --data /hub/datasets/image/ZJUICSR/Vision-Decision/train.parquet \
  --out output/models/sft-qwen35-9b \
  --stage sft --mode lora --epochs 2 \
  --batch 128 --micro_tokens 4096 --image_tokens 128 --max_pixels 131072
```

---

## 训练阶段说明

### warmup

- backbone 全部参数冻结，前向在 `torch.no_grad()` 下执行；
- 仅更新 43 槽 fp32 决策头，学习率默认 `2e-3`（`HEAD_LR`）；
- 损失：`KL(teacher‖model) + rps_w·RPS(score)`；
- 输出仅包含 `head.pt` 与 `safeline_meta.json`。

### sft

- backbone（LoRA adapter 或全量参数）+ 决策头联合训练；
- 默认学习率：LoRA backbone `1e-4`、head `2e-4`；full backbone `2e-5`、head `2e-4`；RL LoRA backbone `1e-5`、head `2e-5`；
- 3% 线性 warmup + cosine 衰减到 0.02×；
- 默认 `rps_w=0.5`，可选 `brier_w`（仅 full 模式支持）。

### rl（RLCD）

- 从决策头分布采样决策 `a ~ π`，用严格恰当评分规则（默认 Brier，另有 `log` / `spherical`）计算奖励；
- 优势估计：`grpo`（组内中心化 `g − mean(g)`，不做标准差缩放以保留奖励差异幅度，`--group_size` 为每题采样数）或 `reinforce`（批均值基线）；
- 损失：策略梯度 `-E[A·log π(a)]` + `sft_w·(KL(teacher‖π) + rps_w·RPS(score))` + `kl_w·KL(π‖ref)`；
- `--kl_w > 0` 时额外构建冻结参考模型（LoRA 模式下为 base + 冻结 adapter）；
- GRPO 校验 `--batch % (world * group_size) == 0`。

### 断点续训

```bash
# 首次运行写入 <out>/state
SAVE_STATE_EVERY=500 bash scripts/run_sft.sh
# 恢复（需使用相同世界大小与模型配置）
RESUME=1 bash scripts/run_sft.sh
```

---

## 命令行参数

`safeline/train.py` 主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--base` | 必填 | 底座模型目录 |
| `--data` | Vision-Decision parquet | 训练数据路径 |
| `--init` | 空 | 上一阶段 checkpoint 目录 |
| `--out` | 必填 | 输出目录（模型、history、state） |
| `--stage` | `sft` | `warmup` / `sft` / `rl` |
| `--mode` | 阶段决定 | `lora` / `full`（warmup 固定为 full/仅头） |
| `--steps` / `--epochs` | `0` / `0` | 显式步数 / 训练轮数（优先级：`steps` > `epochs` > 默认轮数：warmup/SFT 为 1，RL 为 3） |
| `--max_steps` | `0` | 提前停止（冒烟测试） |
| `--batch` | `64` | 每优化步全局样本数 |
| `--micro_tokens` | `4096` | 每卡 micro-batch 真实 token 预算 |
| `--max_len` | `4096` | 最大 prompt 长度（超长报错） |
| `--max_pixels` | `262144` | Qwen 图像像素预算（其他家族忽略） |
| `--image_tokens` | `0` | 视觉 token 预算（0 用家族默认） |
| `--lora_r` / `--lora_alpha` / `--lora_dropout` | `32` / `32` / `0.05` | LoRA 配置（`target_modules="all-linear"`） |
| `--lr` / `--head_lr` | `0` | backbone / 决策头学习率（0 用阶段默认） |
| `--rps_w` / `--brier_w` | `0.5` / `0.0` | 有序 RPS 权重 / Brier 辅助损失权重 |
| `--perm` | `0.5` | choice 选项置换增强概率 |
| `--clip_grad` | `5.0` | 全局梯度范数裁剪阈值（`<=0` 关闭裁剪） |
| `--reward` | `brier` | RL 恰当评分：`brier` / `log` / `spherical` |
| `--algo` | `grpo` | `grpo` / `reinforce` |
| `--group_size` | `4` | GRPO 每题采样数 |
| `--kl_w` / `--sft_w` | `0.0` / `0.5` | 参考 KL 权重 / SFT 锚定权重（脚本默认 `KL_W=0.2`） |
| `--eval_every` | `100` | 验证频率（步） |
| `--val_images` / `--val_n` | `100` / `300` | 验证图片数 / 验证样本上限 |
| `--seed` | `0` | 全局随机种子 |
| `--no_gc` | 关闭 | 禁用 gradient checkpointing |
| `--cpu_offload` | 关闭 | FSDP2 CPU offload |
| `--save_steps` | 关闭 | 额外保存 stepNNNNN checkpoint |
| `--save_state_every` | `0` | 每 N 步写续训状态 |
| `--resume` | 关闭 | 从 `<out>/state` 恢复 |
| `--workers` | `2` | 行编码线程数 |

---

## 决策头协议

| 题型 | 槽位范围 | 槽数 | 说明 |
|---|---:|---:|---|
| `noul` | 0–1 | 2 | `false` / `true` |
| `score` | 2–10 | 9 | 等级 `0..8` |
| `choice` | 11–42 | 32 | 标签 `A..Z`, `AA..AF` |

- 总槽数：**43**；
- 初始化：从底座 `lm_head`（无 `lm_head` 时取输入 embedding）的 verbalizer token 行向量拷贝；
- Gemma4/Muse 的 `final_logit_softcapping` 与 Muse `output_multiplier` 由 `DecisionHead` 在 logit 变换时对齐；
- checkpoint 结构：
  - 通用：`head.pt`、`safeline_meta.json`；
  - LoRA：`adapter_model.safetensors`、`adapter_config.json`；
  - full：`model.safetensors`；
  - warmup：仅 `head.pt` + `safeline_meta.json`。

---

## 模型家族支持

| 家族 | 代表模型（本地路径示例） | HF `model_type` | 视觉占位符 | 说明 |
|---|---|---|---|---|
| Qwen3.5 / Qwen3.8 | `Qwen3.5-4B`、`Qwen3.5-9B`、`Qwen3.8-27B/Qwen/Qwen3___8-27B` | `qwen3_5` | `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` | 视觉塔 + 语言模型 |
| Qwen4 | `Qwen4-35B-A3B` | `qwen4_moe` | 同上 | MoE；离线 processor 用 `tokenizer-compat` |
| Gemma4 | `gemma-4-E2B-it`、`E4B-it`、`26B-A4B-it` | `gemma4` | `<\|image\|>` | 视觉塔 + `embed_vision` |
| Gemma4-Unified | `gemma-4-12B-it` | `gemma4_unified` | `<\|image\|>` | encoder-free 视觉嵌入 |
| Muse | `Muse-Glimmer-1.5-30B` | `muse_glimmer` | `<\|patch\|>` | 视觉塔 + adapter + projector |

说明：

- Gemma4 系列会裁剪未使用的 `audio_tower` / `embed_audio` 模块；
- Qwen4 的 20B 级 n-gram embedding 在 FSDP2 中单独分片并常驻 GPU；
- 各家族 processor 的图像预算参数不同，框架已统一封装为 `--max_pixels` / `--image_tokens`。

---

## 推理部署

### 启动服务

```bash
GPUS=0 \
BASE=/hub/models/google/gemma-4-12B-it \
CKPT=output/models/gemma-4-12b-sft/best \
NAME=gemma-4-12b-jev \
HOST=0.0.0.0 PORT=20190 IMAGE_TOKENS=70 MAX_LEN=4096 \
bash scripts/serve.sh
```

### 发送请求

```bash
# 默认 multipart 上传（--url 指定服务地址、--file 指定图片、--model 指定模型名）
bash scripts/query.sh --url http://127.0.0.1:20190 \
  --file /path/to/photo.jpg --model gemma-4-12b-jev

# base64 JSON 传输
bash scripts/query.sh --url http://127.0.0.1:20190 \
  --file /path/to/photo.jpg --model gemma-4-12b-jev --transport base64

# 位置参数形式
bash scripts/query.sh http://host:20190 /path/to/photo.jpg
```

请求体示例（`POST /v1/systemone`）：

```json
{
  "model": "gemma-4-12b-jev",
  "state": "photo",
  "assets": {"photo": {"type": "image", "part": "photo-file"}},
  "questions": {
    "has_animal": {"type": "noul", "instructions": "图中是否有动物？"},
    "main_object": {
      "type": "choice",
      "instructions": "图中最主要的是什么？",
      "criteria": {"狗": "", "猫": "", "鸟": "", "其他": ""}
    },
    "clarity": {
      "type": "score",
      "instructions": "请评估图片清晰程度。",
      "criteria": ["完全模糊", "比较模糊", "中等", "比较清晰", "极其锐利"]
    }
  }
}
```

- `assets` 可用 `part`（multipart 文件字段名）或 `data_base64`（JSON 内嵌，可带 data URL 前缀）；
- 响应包含 `answers`（各题概率/置信度/离散答案）、`usage.input_tokens`、`latency_ms`；
- 限制：choice 2–32 选项、score 2–9 等级、单请求最多 `--max_images` 张图片、请求体 ≤ 32 MiB。

---

## 评测

```bash
.venv/bin/python -m safeline.eval \
  --base /hub/models/Qwen/Qwen3.5-9B \
  --ckpt output/models/qwen3.5-9b-sft/best \
  --val_images 100 --val_n 300 \
  --image_tokens 128 --max_pixels 131072 \
  --out output/eval.json
```

同时会在各阶段自动执行验证（`--eval_every`），指标包括：按题型 KL、top1 准确率、ECE、noul AUROC、score MAE，以及全局 ECE。

---

## 测试

```bash
.venv/bin/python -m pytest tests/test_core.py tests/test_modeling.py tests/test_scripts.py -q
# 集成冒烟测试（需要本地模型与数据；可通过 SAFELINE_TEST_GPUS 指定 GPU）
SAFELINE_TEST_GPUS=1 .venv/bin/python -m pytest tests/test_integration.py -q
```

- CPU 单测覆盖：43 槽/32 选项协议、prompt、决策头与 softcap、KL/RPS、指标、RLCD、家族识别、脚本默认值；
- 集成测试覆盖：Qwen3.5-4B warmup / SFT LoRA / SFT full / warmup→SFT→RL 链路、Gemma4-E2B SFT LoRA。

---

## 项目状态与路线图

**当前状态：开发中（WIP）**，已完成并在 9 个目标模型上做过 1 step 冒烟验证，但以下方面仍在持续迭代：

- 完整 epoch 训练的超参调优与稳定性（尤其 RLCD 的 KL/lr/步数配置）；
- 更大规模模型（27B/30B/35B）在单机多卡与 CPU offload 下的吞吐优化；
- 推理服务的批处理、并发调度与性能优化；
- 更完善的指标与数据质量检查工具。

详见 [CHANGE.md](CHANGE.md) 中的变更与验证记录。

---

## 许可证

本项目基于 Apache License 2.0 发布，见 [LICENSE](LICENSE)。
