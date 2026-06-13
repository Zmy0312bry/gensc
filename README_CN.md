# CA-GenSC 中文实验说明

本文档用于说明本仓库当前版本的代码结构、CA-GenSC 改进内容、实验运行顺序、参数设置和结果保存位置。原始 GenSC 项目的英文说明见 `ORIGIN_README.md`。

## 1. 项目背景

原始 GenSC 是一种基于 BART-like 编码器-解码器结构的生成式语义通信系统。其基本流程是：

```text
Input Sentence
  -> Semantic Encoder
  -> Channel Encoder
  -> Physical Channel
  -> Channel Decoder
  -> Semantic Decoder
  -> Greedy Decoding
  -> Recovered Sentence
```

原始模型可以在信道扰动下恢复语义信息，但它没有显式感知当前信道状态。也就是说，模型不知道当前信道是 AWGN、Rayleigh 还是 Rician，也不知道当前 SNR 是多少。

本项目在原始 GenSC 基础上实现了 CA-GenSC，即 Channel-Adaptive GenSC。核心思想是：把信道类型和 SNR 输入模型，让接收端和语义解码过程具备信道自适应能力。

## 2. 当前改进版架构简述

CA-GenSC 的整体流程是：

```text
Input Sentence + Channel State
  -> Semantic Encoder
  -> Channel Encoder
  -> AWGN / Rayleigh / Rician Channel
  -> Channel State Encoder
  -> Conditional Channel Decoder with FiLM
  -> Channel-aware Semantic Feature Adaptation
  -> Semantic Decoder
  -> Adaptive Beam Search
  -> Recovered Sentence
```

相比原始 GenSC，主要新增了以下模块：

- `Channel State Encoder`：把 `[channel_type_onehot, normalized_snr]` 编码成 `channel_embedding`。
- `FiLM`：根据 `channel_embedding` 生成 `gamma` 和 `beta`，对中间特征进行条件化调制。
- `Conditional Channel Decoder`：在接收端 Channel Decoder 内部加入 FiLM，让恢复过程感知信道条件。
- `Channel-aware Semantic Feature`：在进入 Semantic Decoder 前再次使用 FiLM 调整恢复特征。
- `Multi-channel Joint Training`：训练时每个 batch 随机采样 AWGN、Rayleigh、Rician 和 SNR。
- `Low-SNR Weighted Loss`：低 SNR 样本使用更高 loss 权重。
- `Adaptive Beam Search`：低 SNR 或困难信道下使用更大的 beam size，高 SNR 下退化为 greedy。

相关实现位置：

- `ca_components.py`：CA-GenSC 的新增模块。
- `GenSC_finall_all.py`：主模型、训练、验证、解码和命令行参数。
- `channels.py`：AWGN、Rayleigh、Rician 信道。
- `evaluation.py`：BLEU、Semantic Similarity、预测样例和耗时统计。
- `experiments/`：分步实验脚本。
- `docs/`：更详细的实验和架构说明。
- `report/`：已整理好的实验图片、关键数据和结果分析。

## 3. 环境准备

推荐使用 conda 环境 `gensc`。

第一次运行时：

```bash
conda env create -f environment.yml
```

之后每次运行：

```bash
conda activate gensc
```

如果环境已经存在，直接激活即可。

## 4. 主程序运行格式

主程序是：

```bash
python GenSC_finall_all.py [参数]
```

最基本示例：

```bash
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel Rayleigh
```

如果只评估已有 checkpoint：

```bash
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel Rayleigh \
  --eval_only \
  --checkpoint_name ca_checkpoint.pth \
  --output runs/ca_Rayleigh_eval
```

## 5. 重要参数说明

### 5.1 模型版本：`--model_variant`

```bash
--model_variant original
--model_variant multi
--model_variant channel_aware
--model_variant ca
```

- `original`：原始 GenSC，不输入 channel state。
- `multi`：多信道联合训练，但不输入 channel state。
- `channel_aware`：多信道联合训练，输入 channel type + SNR，使用 FiLM。
- `ca`：完整 CA-GenSC，包含 channel state、FiLM、低 SNR 加权 loss 和 adaptive beam search。

### 5.2 解码方式：`--decode_strategy`

```bash
--decode_strategy greedy
--decode_strategy beam3
--decode_strategy beam5
--decode_strategy adaptive
```

- `greedy`：贪心解码，最快。
- `beam3`：固定 beam size = 3。
- `beam5`：固定 beam size = 5，较慢。
- `adaptive`：根据 channel 和 SNR 自动选择 beam size。

adaptive 规则：

```text
SNR >= 12 dB: beam size = 1
6 <= SNR < 12 dB: beam size = 3
SNR < 6 dB: beam size = 5
Rayleigh 且 SNR <= 6 dB: beam size = 5
```

### 5.3 信道类型：`--channel`

```bash
--channel AWGN
--channel Rayleigh
--channel Rician
```

- `AWGN`：加性高斯白噪声信道。
- `Rayleigh`：瑞利衰落信道，低 SNR 下更困难。
- `Rician`：莱斯衰落信道，难度通常介于 AWGN 和 Rayleigh 之间。

### 5.4 训练参数

- `--epochs`：训练轮数，默认 50。
- `--batch_size`：batch 大小，默认 128。
- `--num_workers`：DataLoader 并行进程数，默认 4。
- `--checkpoint_path`：checkpoint 保存目录，默认 `pretrained_model/`。
- `--checkpoint_name`：checkpoint 文件名。
- `--output`：输出目录。

### 5.5 评估规模参数

完整测试集较慢，尤其是 `adaptive`、`beam3`、`beam5`。当前推荐使用 `--eval_max_samples` 控制每个 SNR 的测试样本数。

```bash
--eval_max_samples 800
```

含义：

- `0`：使用完整测试集。
- `800`：每个 SNR 使用前 800 个测试样本。
- 主对比和消融实验推荐 800。
- 解码策略实验推荐 400。

其他评估参数：

- `--eval_text_batch_size`：SentenceTransformer 计算语义相似度时的 batch size。
- `--eval_max_batches`：每个 SNR 最多评估多少个 batch，通常不需要设置。
- `--eval_max_samples_per_batch`：每个 batch 最多取多少样本，通常不需要设置。
- `--skip_semantic_similarity`：跳过语义相似度，只计算 BLEU。
- `--skip_final_eval`：训练结束后跳过最终评估。

## 6. 推荐实验运行顺序

如果你已经训练好了 CA 模型，并且 `pretrained_model/ca_checkpoint.pth` 已存在，可以从主对比实验开始。

### 第 0 步：激活环境

```bash
conda activate gensc
```

### 第 1 步：检查 checkpoint

```bash
ls -lh pretrained_model
```

建议至少有：

```text
checkpoint.pth
ca_checkpoint.pth
```

其中：

- `checkpoint.pth`：Original GenSC baseline。
- `ca_checkpoint.pth`：Full CA-GenSC。

如果没有 original baseline，可以运行：

```bash
bash experiments/00_train_original.sh
```

### 第 2 步：主对比实验

主对比实验比较：

```text
Original GenSC + greedy
Full CA-GenSC + adaptive
```

在三个信道上测试：

```text
AWGN, Rayleigh, Rician
```

推荐运行：

```bash
EVAL_MAX_SAMPLES=800 bash experiments/02_eval_main_comparison.sh
```

输出目录：

```text
runs/main_comparison/
```

如果某个子任务中断，例如 `ca_Rician` 显存不足，可以只补跑：

```bash
BATCH_SIZE=32 EVAL_TEXT_BATCH_SIZE=32 EVAL_MAX_SAMPLES=800 bash experiments/02b_eval_ca_rician_low_resource.sh
```

### 第 3 步：消融实验

消融实验比较：

```text
Original GenSC
Multi-channel GenSC
Channel-aware GenSC
Full CA-GenSC
```

推荐运行：

```bash
EVAL_MAX_SAMPLES=800 bash experiments/03_ablation_channel_state.sh
```

输出目录：

```text
runs/ablation/
```

说明：

- 该脚本可能会训练 `multi`、`channel_aware`、`ca`。
- 如果已有对应 checkpoint，仍要注意脚本是否会重新训练。
- 消融实验耗时较长，是证明“多信道训练”和“信道状态感知”是否有效的重要实验。

### 第 4 步：解码策略实验，可选

该实验比较：

```text
greedy, beam3, beam5, adaptive
```

默认会在 AWGN、Rayleigh、Rician 三个信道上分别评估，共：

```text
3 个信道 × 4 种解码方式 = 12 轮评估
```

该实验很慢，尤其是 `beam5` 和 `adaptive`。如果时间有限，可以不跑，不影响主对比和消融的核心分析。

如果要跑，建议抽样：

```bash
EVAL_MAX_SAMPLES=400 bash experiments/04_decode_strategy.sh
```

输出目录：

```text
runs/decode_strategy/
```

### 第 5 步：汇总结果

只汇总主对比实验：

```bash
python experiments/collect_results.py --runs_root runs/main_comparison --output runs/summary_main
```

只汇总消融实验：

```bash
python experiments/collect_results.py --runs_root runs/ablation --output runs/summary_ablation
```

如果想汇总全部 runs：

```bash
python experiments/collect_results.py --runs_root runs --output runs/summary
```

注意：如果 `runs/decode_strategy/` 只有部分结果，建议不要把它和主实验混在一起汇总。

## 7. 实验脚本说明

### `experiments/00_train_original.sh`

训练 Original GenSC baseline。

```bash
bash experiments/00_train_original.sh
```

常用变量：

```bash
CHANNEL=Rayleigh EPOCHS=50 BATCH_SIZE=128 bash experiments/00_train_original.sh
```

### `experiments/01_train_ca.sh`

训练 Full CA-GenSC。

```bash
bash experiments/01_train_ca.sh
```

如果只想训练，不想训练后立刻评估：

```bash
SKIP_FINAL_EVAL=1 bash experiments/01_train_ca.sh
```

### `experiments/02_eval_main_comparison.sh`

运行主对比实验。

```bash
EVAL_MAX_SAMPLES=800 bash experiments/02_eval_main_comparison.sh
```

### `experiments/02b_eval_ca_rician_low_resource.sh`

只补跑 `Full CA-GenSC + adaptive + Rician`，适合显存不足时使用。

```bash
BATCH_SIZE=32 EVAL_TEXT_BATCH_SIZE=32 EVAL_MAX_SAMPLES=800 bash experiments/02b_eval_ca_rician_low_resource.sh
```

### `experiments/03_ablation_channel_state.sh`

运行消融实验。

```bash
EVAL_MAX_SAMPLES=800 bash experiments/03_ablation_channel_state.sh
```

### `experiments/04_decode_strategy.sh`

运行解码策略实验。

```bash
EVAL_MAX_SAMPLES=400 bash experiments/04_decode_strategy.sh
```

## 8. 输出目录说明

### `pretrained_model/`

保存模型权重：

- `checkpoint.pth`：Original GenSC。
- `ca_checkpoint.pth`：Full CA-GenSC。
- `multi_checkpoint.pth`：Multi-channel GenSC。
- `channel_aware_checkpoint.pth`：Channel-aware GenSC。

### `runs/main_comparison/`

主对比实验结果：

```text
original_AWGN/
original_Rayleigh/
original_Rician/
ca_AWGN/
ca_Rayleigh/
ca_Rician/
```

每个目录通常包含：

- `eval_metrics_*.csv`
- `summary.csv`
- `BleuScore_img.png`
- `SimilarScore_img.png`
- `Text_eval.txt`
- `sample_predictions_*.csv`
- `eval_predictions_*.csv`

### `runs/ablation/`

消融实验结果，包含：

```text
original_*
multi_*
channel_aware_*
ca_*
```

### `runs/decode_strategy/`

解码策略实验结果，包含：

```text
AWGN_greedy/
AWGN_beam3/
AWGN_beam5/
AWGN_adaptive/
...
```

### `runs/summary_main/`

主对比汇总结果。

### `runs/summary_ablation/`

消融实验汇总结果。

### `report/`

已经整理好的报告材料，包括：

- `实验结果整理与分析.md`
- 中文重命名后的关键图片
- 实验一、实验二的关键 CSV 表格
- CA 训练过程数据
- baseline 复现数据

## 9. 当前报告材料

当前已经整理好的最终分析文档是：

```text
report/实验结果整理与分析.md
```

该文档包含：

- CA-GenSC 架构中文说明
- 主对比实验分析
- 消融实验分析
- 关键图片引用
- 关键数据表说明
- 论文中建议使用的结论表述
- 注意事项

如果需要打包报告：

```bash
zip -r report.zip report
```

## 10. 常见问题

### 10.1 为什么 CA adaptive 很慢？

因为 adaptive 在低 SNR 下会启用 beam search。当前 beam search 基本按句子展开，比 greedy 慢很多。尤其是 Rayleigh 低 SNR，耗时会明显增加。

### 10.2 可以不跑解码策略实验吗？

可以。主实验内容主要依赖：

```text
runs/main_comparison/
runs/ablation/
```

`runs/decode_strategy/` 是补充实验，不跑不会影响 CA-GenSC 主对比和消融分析。

### 10.3 结果是否一定要完整测试集？

不一定。当前实验使用 `EVAL_MAX_SAMPLES=800`，属于 800-sample evaluation subset。写论文时应如实说明。如果时间充足，可以把 `EVAL_MAX_SAMPLES=0` 改为完整测试集。

### 10.4 汇总时如何避免混入不完整解码策略结果？

分别汇总：

```bash
python experiments/collect_results.py --runs_root runs/main_comparison --output runs/summary_main
python experiments/collect_results.py --runs_root runs/ablation --output runs/summary_ablation
```

不要直接把 `runs/` 全部汇总到一个表里，除非所有实验都完整。

## 11. 原始项目引用

原始项目来自 GenSC: Generative Semantic Communication Systems Using BART-Like Model。原始 README 见：

```text
ORIGIN_README.md
```

如需引用原论文，请参考 `ORIGIN_README.md` 中的 citation 信息。
