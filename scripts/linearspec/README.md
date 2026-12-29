# 三组独立训练：两个 TP=1 vLLM 副本 + 两 rank 训练

三个脚本分别包含完整参数和预处理命令，不依赖 common.sh；它们调用同一个 Python 启动器，公共训练参数默认一致。每个脚本独立创建 vLLM exporter、Ray、TQ owner、CPU producer 和 DDP consumer，结束或失败后清理本次子进程。脚本须在 Linux / CUDA 环境运行；三个实验请顺序运行。

| 脚本 | 草稿 |
| --- | --- |
| `01_baseline_gqa.sh` | 现有 DSpark/GQA，随机初始化可训练骨干 |
| `02_gdn_no_inherit.sh` | LinearSpec/GDN，可训练骨干随机初始化 |
| `03_gdn_inherit.sh` | LinearSpec/GDN，继承教师末四层 |

支持 dense Qwen3.5 文本骨干。运行环境需有项目原有 `verl` 依赖、vLLM **0.30.x**（实测 0.30.0）、HF Transformers **5.12.1–5.12.x**、CUDA PyTorch、TransferQueue **0.1.10** 与 Ray。使用 `uv pip install -e '.[linearspec,transfer-queue]'` 安装项目可选依赖；vLLM、Torch 和 CUDA 需按所在机器已有兼容环境安装，`PYTHON_BIN`、`PATH` 应指向该环境。FlashInfer Python/cubin 版本须匹配，不要跳过版本检查。

## 四卡运行

在仓库根目录设置：

```bash
export PYTHON_BIN=/path/to/environment/bin/python
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export MODEL_PATH=/nas/disk1/model_inference/Qwen3.5-9B
export TRAIN_FILE=/model/ljh/dataset/opb-cmb_zh-mix-qwen3.5-9b-draft.jsonl
# TARGET_ID 可选；未设置时在 CPU 上计算 config/权重 SHA256。
export INFERENCE_DEVICES=0,1
export TRAINING_DEVICES=2,3
export STEPS=1000
export MAX_LENGTH=1024
export LR=1e-4
export TIMEOUT=7200

OUTPUT_DIR=/outputs/baseline bash scripts/linearspec/01_baseline_gqa.sh
OUTPUT_DIR=/outputs/gdn-random bash scripts/linearspec/02_gdn_no_inherit.sh
OUTPUT_DIR=/outputs/gdn-inherit bash scripts/linearspec/03_gdn_inherit.sh
```

每次使用空输出目录。GPU0/1 各启动一个 native vLLM `LLM` 引擎，TP 固定为 1；GPU2/3 各启动一个训练 rank，NCCL 同步。每卡 batch=1，无梯度累积，四卡配置的有效 batch=2。CPU producer 按 `step*world_size+rank` 分配样本，同一 DP step 的两个导出请求并行分配给两个推理副本，再通过 TQ 发送、更新后确认。vLLM 引擎由脚本管理，不需手动 `vllm serve`，也不使用 OpenAI HTTP 接口；所有进程需要访问同一文件系统。

三个 shell 脚本直接读取上述 JSONL，先在 CPU 上应用教师 tokenizer/chat template，按 MAX_LENGTH 截断，再生成各自 OUTPUT_DIR/input/documents.pt；训练结果在 OUTPUT_DIR/run/。支持 text、messages、conversation/conversations、prompt 与可选字符串 response；其他 schema 或非文本内容会报告具体行号并停止，不会静默跳过。当前未读取用户该路径的实际文件，不能宣称已验证其 schema。短于等于 BLOCK_SIZE 的文档会计数跳过。已有聊天回复按数据原样使用，不在线生成新回复。

**训练传输固定使用真实 TransferQueue 0.1.10 + SimpleStorage，不使用 Mooncake。** 原生 vLLM 到 CPU producer 的本地 tensor 文件平面仍保留；随后 producer→训练 consumer 走 TQ。如提供 TARGET_ID，应是实际不可变权重版本；否则自动计算本地权重摘要，9B/NAS 上这一步会产生一次完整权重读取，且在占用 GPU 前完成。

公共默认参数：3 steps、MAX_LENGTH=1024、seed=42、AdamW、LR=1e-4、betas=(0.9,0.999)、weight_decay=0.01、clip=1、warmup=0、cosine 到 0、BF16、4 个草稿层、D-PACE alpha=0.5、HEAD_RANK=8。`BLOCK_SIZE=4` 表示 anchor + 3 个预测槽；DSpark 内部使用预测 block-size=3。两组 GDN 使用 ENTRY_RANK=8、RIDGE_SAMPLES=4，successor/pointer/sequential head 开启，继承学习率倍率显式为 1，避免学习率与继承开关混杂。可用同名环境变量统一覆盖三组公共参数，见各脚本的完整参数。

GDN 不继承组仍保留目标前缀 GDN/conv/KV 状态复用；冻结的 embedding/norm/输出头和 prefix-KV 接口投影仍来自教师。baseline 使用 DSpark 的 CE/D-PACE（CE alpha=1，L1/confidence 关闭）和 vanilla Markov head；LinearSpec 另有权重 0.1 的入口特征损失。算法与头结构本身不同，公共优化参数对齐不表示 loss 数值可以直接比较。

## 两卡冒烟

```bash
export INFERENCE_DEVICES=1 TRAINING_DEVICES=0
export STEPS=3 MAX_LENGTH=32 TIMEOUT=300
# JSONL 将自动按 MAX_LENGTH=32 分词截断
OUTPUT_DIR=/outputs/smoke-gdn bash scripts/linearspec/03_gdn_inherit.sh
```

此前三组已在真实 Qwen3.5-2B、预分词数据上通过 3 步 GPU 冒烟；本次用户指定的 Qwen3.5-9B / JSONL 尚未 GPU 实测。额外验证了 baseline 两 rank CPU/Gloo 的梯度同步、参数完全一致和逐 rank 确认；默认四卡计划通过 dry-run。**尚未实测四卡 GPU/NCCL、多推理 GPU 同时工作、长训练或性能/质量。**

输出目录包含 `launch.json`、各推理副本日志 `vllm-<gpu>.log`、`training.log`、TQ 配置、`success.json` 和 `checkpoint/`。`--dry-run` 可展开四卡计划，不加载模型，但会读取数据并写输出目录；正式运行需换一个空目录。

## 快照模式与边界

导出器复用 vLLM worker extension，不改调度器或 CUDA 核心。对每个 anchor 独立做完整 prefix prefill，立即复制 FP32 recurrent state，将 vLLM 的 `[H,V,K]` 转为 `[H,K,V]`；用原始 QKV 投影末四行恢复 HF 卷积历史，从实际 attention 输入捕获 post-RoPE prefix KV，并采集 pre-RoPE K/V 行和 residual 合并后的入口 hidden。监督来自另一次 native prefill 的归一化输出与冻结教师输出头。

使用 eager、禁用 prefix cache、关闭 chunked prefill、单请求 prefill；检测到不符合长度或批次条件时直接失败。快照以本地共享文件传递，RPC 仅传控制信息。CPU producer 只加载教师权重做草稿初始化和输出投影，**不使用 HF forward 生成训练状态**。

这是明确的 native vLLM replay/export 模式，未实现在线 decode anchor、continuous batching、图像、多机文件传输、paged KV 零拷贝或吞吐优化。不要将三步通过视为长训收敛或性能复现。

## 共用训练接口、指标与恢复

三组共用 `ExportTrainer` 的 DDP/更新/保存生命周期。baseline 的 batch 适配器与原 `DSparkTrainerBackend` 共用 `DSparkLossInterface.compute_loss`，LinearSpec 实现同样的 loss/diagnostics 接口。原 `DrafterBaseTrainer` 与新入口共用 `TrainingMetricsMixin`；AdamW 和 cosine 调度调用已有 builder。没有初始化旧 actor/rollout/FSDP 管理器，也没有把原 backend 的损失复制一份。

`training.log` 中逐步输出 JSON，同一份指标保存为 `$OUTPUT_DIR/run/checkpoint/metrics.jsonl`。baseline 前缀为 `dspark/`，两组 GDN 为 `linearspec/`，包括：

- `mean_acceptance_length`：`1 + 全卡连续正确前缀token总数 / 全卡有效block总数`。本配置3个预测位置，范围1–4；前导1是沿用原指标口径的目标模型自发token，不是把anchor预测正确算进去。这是训练 teacher-forcing 块上的估计，不是在线解码实测。
- `accuracy`、`accuracy_per_position/0..2`、`loss_per_position/0..2`、`ce_loss`；GDN另有 `feature_loss`。CE保留各自原D-PACE目标，不能把不同算法的loss直接当作质量排名。
- `lr` / `lr_groups` 为本步实际使用的学习率；原口径 `drafter/current_lr` 为scheduler更新后、供下一步使用的学习率。
- `timing_s/drafter_batch_readiness`、`timing_s/drafter_train_compute`、`step_seconds`；各阶段耗时取最慢训练rank，CUDA计时在边界同步。等待时间包括等待TQ数据；step包括取数、更新、ack和主要指标汇总，不含checkpoint与日志写盘。阶段分别取max，因此阶段之和不必等于整步时间。
- `supervised_token_count` / `supervised_tokens_per_second` 使用全卡实际监督位置数，不使用DSpark带D-PACE权重的 `valid_token_count`，也不是端到端推理生成吞吐；`elapsed_seconds` / `eta_seconds` 是本次调用训练循环的墙钟时间与估计，包含中间保存，不含启动vLLM和模型初始化。

三组默认 `SAVE_INTERVAL=1000`，周期checkpoint写在 `$OUTPUT_DIR/run/checkpoint/step-00001000/` 等目录，先写临时目录、完整后重命名发布。`SAVE_INTERVAL=0` 可关闭周期保存，结束时仍保存到 `checkpoint/`。周期checkpoint全部保留，按可用磁盘选择间隔。保存模型、优化器、scheduler、已完成step、逐rank Torch/CPU/CUDA/Python/NumPy随机状态；恢复按 `step*world_size+rank` 继续取数。

例如恢复baseline，保留原 `STEPS=50000` 和其他公共参数，使用新的输出目录：

```bash
RESUME=/model/ljh/attention-affinity/verl-SpeCo-linearspec/outputs/旧实验/run/checkpoint/step-00001000 \
SAVE_INTERVAL=1000 STEPS=50000 \
OUTPUT_DIR=/model/ljh/attention-affinity/verl-SpeCo-linearspec/outputs/新的恢复实验 \
bash scripts/linearspec/01_baseline_gqa.sh
```

恢复时启动新的vLLM/Ray/TQ流，不接管旧流。要求数据、目标权重、实验配置、总训练步数和训练rank数一致；可更换物理卡但不能改变rank数。旧baseline checkpoint缺少完整plan/RNG，不能通过本恢复入口续训。非零warmup现在遵循原项目共用 `global_cosine` 调度器，从0开始线性warmup；默认warmup=0的学习率序列保持一致。

本次重构已做本地真实模型 CPU/Gloo 验证；此前2B GPU冒烟属于重构前证据。本次没有重新验证GPU/NCCL或9B长训。
