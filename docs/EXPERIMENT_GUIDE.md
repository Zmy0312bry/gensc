# CA-GenSC 实验运行说明

本文档说明本项目改造后的文件结构、启动命令、参数含义、实验脚本作用，以及每个输出文件代表什么。

## 0. 推荐运行方式

你习惯先激活 conda 环境后直接运行 Python，因此本项目推荐这样运行：

```bash
conda activate gensc
python GenSC_finall_all.py --model_variant ca --decode_strategy adaptive
```

或者运行分步实验脚本：

```bash
conda activate gensc
bash experiments/01_train_ca.sh
```

如果当前环境里的 Python 命令不是 `python`，可以指定：

```bash
PYTHON_BIN=python3 bash experiments/01_train_ca.sh
```

如果只想最快跑通流程，可以显式跳过语义相似度：

```bash
SKIP_SEMANTIC_SIMILARITY=1 bash experiments/01_train_ca.sh
```

当前脚本默认采用正式评估标准：

- 每个 SNR 默认评估完整测试集。
- 每个 batch 默认使用全部样本。
- `01_train_ca.sh` 默认训练结束后会做最终评估。
- `02_eval_main_comparison.sh` 中 CA-GenSC 默认使用 `adaptive`。
- 不做多轮重复平均；每个实验命令只跑一次，CSV 里保存本次评估结果。
- BLEU 和 Semantic Similarity 仍然会对测试样本求均值，这是指标本身的定义，不是多轮实验平均。

如果只是临时排错，可以显式使用快速抽样：

```bash
EVAL_MAX_SAMPLES=800 bash experiments/02_eval_main_comparison.sh
```

## 1. 主要代码文件

- `GenSC_finall_all.py`：主入口文件，负责训练、验证、评估、画图和保存结果。现在支持原始 GenSC、多信道训练、信道感知训练和完整 CA-GenSC。
- `ca_components.py`：新增的 CA-GenSC 核心模块，包括 Channel State Encoder、FiLM、Conditional Channel Decoder、低 SNR loss 权重、自适应 beam search 规则。
- `channels.py`：信道模拟模块，包括 AWGN、Rayleigh、Rician。
- `evaluation.py`：评估模块，计算 BLEU、Semantic Similarity，并保存预测样例和解码耗时。
- `experiment_utils.py`：实验辅助模块，负责保存 CSV、JSONL、图表等。
- `experiments/`：分步实验脚本目录。
- `docs/`：说明文档目录。

## 2. 主程序参数说明

主程序格式：

```bash
python GenSC_finall_all.py [参数]
```

常用参数如下。

### `--model_variant`

选择模型版本。

```bash
--model_variant original
--model_variant multi
--model_variant channel_aware
--model_variant ca
```

- `original`：原始 GenSC，不输入信道状态，不使用 FiLM。适合作为 baseline。
- `multi`：多信道联合训练，但不显式输入信道状态。用于验证“只是混合训练”能带来多少提升。
- `channel_aware`：多信道联合训练，并输入信道类型和 SNR，使用 FiLM 条件化接收端，但评估默认可用 greedy。
- `ca`：完整 CA-GenSC，包含信道状态输入、FiLM 条件化接收端、低 SNR 加权 loss、自适应 beam search。

### `--decode_strategy`

选择评估时的解码方式。

```bash
--decode_strategy greedy
--decode_strategy beam3
--decode_strategy beam5
--decode_strategy adaptive
```

- `greedy`：贪心解码，速度最快。
- `beam3`：固定 beam size = 3，速度中等。
- `beam5`：固定 beam size = 5，低 SNR 下可能更稳，但速度最慢。
- `adaptive`：自适应 beam search。高 SNR 用 greedy，中等 SNR 用 beam3，低 SNR 或 Rayleigh 困难场景用 beam5。

### `--channel`

选择训练或评估使用的信道。

```bash
--channel AWGN
--channel Rayleigh
--channel Rician
```

- `AWGN`：加性高斯白噪声信道。
- `Rayleigh`：瑞利衰落信道，低 SNR 下更困难。
- `Rician`：莱斯衰落信道，难度通常介于 AWGN 和 Rayleigh 之间。

说明：

- `original` 训练时使用这个参数指定的单一信道。
- `multi`、`channel_aware`、`ca` 训练时会在每个 batch 随机采样 AWGN、Rayleigh、Rician；此时 `--channel` 主要用于验证和评估阶段。

### `--epochs`

训练轮数。

```bash
--epochs 50
```

调试时建议先用：

```bash
--epochs 1
```

确认输出文件正常后再正式训练。

### `--batch_size`

batch 大小。

```bash
--batch_size 128
```

- 显存不够时可以改成 `64` 或 `32`。
- batch 越大通常越快，但显存占用越高。

### `--num_workers`

DataLoader 并行读取数据的进程数。

```bash
--num_workers 4
```

- CPU 核心较多时可以适当增大。
- Windows 或环境不稳定时可以设为 `0`。
- CUDA 环境下会配合 pinned memory 和 persistent workers 提升加载速度。

### `--eval_text_batch_size`

SentenceTransformer 计算语义相似度时的文本编码 batch 大小。

```bash
--eval_text_batch_size 128
```

- 显存足够可以调大，提高评估速度。
- 显存不足可以调小，例如 `64` 或 `32`。

### `--eval_max_samples`

每个 SNR 最多评估多少个测试样本。

```bash
--eval_max_samples 800
```

- 默认主程序为 `0`。
- 实验脚本默认也是 `0`。
- 设置为 `0` 表示使用完整测试集。
- 设置为 `800` 表示每个 SNR 都使用测试集前 800 个样本。
- 推荐：主对比和消融实验可用 `800`，解码策略实验可用 `400`。
- 这个参数比 `--eval_max_batches` 更直观，建议优先用它控制评估规模。

### `--eval_max_batches`

每个 SNR 最多评估多少个 batch。

```bash
--eval_max_batches 0
```

- 默认主程序为 `0`。
- 实验脚本默认也是 `0`。
- 设置为 `0` 表示评估完整测试集。
- 这个参数是临时快速排错用的，正式实验建议保持 `0`。
- 如果已经使用 `--eval_max_samples`，一般不需要再设置这个参数。

### `--eval_max_samples_per_batch`

每个评估 batch 最多取多少个样本。

```bash
--eval_max_samples_per_batch 0
```

- 默认主程序为 `0`。
- 实验脚本默认也是 `0`。
- 设置为 `0` 表示使用 batch 内全部样本。
- 这个参数是临时快速排错用的，正式实验建议保持 `0`。

### `--skip_semantic_similarity`

跳过 SentenceTransformer 语义相似度，只计算 BLEU 和保存预测文本。

```bash
--skip_semantic_similarity
```

使用场景：

- 只想确认训练和解码流程是否跑通。
- 机器上 SentenceTransformer 下载或编码很慢。
- 暂时不需要 Semantic Similarity。

跳过后，`semantic_similarity` 会保存为 `NaN`。

### `--skip_final_eval`

训练结束后跳过最终 BLEU / Semantic Similarity 评估。

```bash
--skip_final_eval
```

使用场景：

- 只想先训练并保存 checkpoint。
- 训练已经很久，不想在训练结束后再等评估。
- 打算后面用 `--eval_only` 单独评估。

### `--checkpoint_path`

模型权重保存目录。

```bash
--checkpoint_path pretrained_model/
```

默认保存到项目里的 `pretrained_model/`。

### `--checkpoint_name`

模型权重文件名。

```bash
--checkpoint_name checkpoint.pth
--checkpoint_name ca_checkpoint.pth
```

默认规则：

- `original` 默认使用 `checkpoint.pth`，兼容原始项目。
- `multi` 默认使用 `multi_checkpoint.pth`。
- `channel_aware` 默认使用 `channel_aware_checkpoint.pth`。
- `ca` 默认使用 `ca_checkpoint.pth`。

### `--data_path`

数据集目录。

```bash
--data_path dataset/
```

目录中需要有：

- `train_data.pkl`
- `test_data.pkl`
- `vocab.json`

### `--output`

实验输出目录。

```bash
--output runs/ca_joint
```

训练日志、CSV、图片、预测样例都会保存到这个目录。

### `--eval_only`

只评估，不训练。

```bash
python GenSC_finall_all.py --model_variant ca --eval_only --checkpoint_name ca_checkpoint.pth
```

使用场景：

- 已经训练好模型，只想换信道评估。
- 已经训练好模型，只想比较 greedy、beam3、beam5、adaptive。

## 3. 单条命令示例

### 3.1 训练原始 GenSC baseline

```bash
conda activate gensc
python GenSC_finall_all.py \
  --model_variant original \
  --decode_strategy greedy \
  --channel Rayleigh \
  --epochs 50 \
  --batch_size 128 \
  --checkpoint_name checkpoint.pth \
  --output runs/original_Rayleigh
```

含义：

- 用原始 GenSC 在 Rayleigh 信道上训练。
- 使用 greedy 解码评估。
- 权重保存为 `pretrained_model/checkpoint.pth`。
- 输出保存到 `runs/original_Rayleigh/`。

### 3.2 训练完整 CA-GenSC

```bash
conda activate gensc
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel Rayleigh \
  --epochs 50 \
  --batch_size 128 \
  --checkpoint_name ca_checkpoint.pth \
  --output runs/ca_joint
```

含义：

- 每个 batch 随机采样 AWGN、Rayleigh、Rician 和 SNR。
- 输入 channel type + SNR。
- 使用 FiLM 条件化接收端。
- 使用低 SNR 加权 loss。
- 评估时使用 adaptive beam search，并默认对完整测试集做单次评估。

### 3.3 只评估 CA-GenSC 在 AWGN 信道上的表现

```bash
conda activate gensc
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel AWGN \
  --eval_only \
  --checkpoint_name ca_checkpoint.pth \
  --output runs/eval_ca_AWGN
```

含义：

- 不重新训练。
- 加载 `pretrained_model/ca_checkpoint.pth`。
- 在 AWGN 的多个 SNR 上测试 BLEU 和 Semantic Similarity。

### 3.4 比较同一个 CA 模型的不同解码方式

```bash
conda activate gensc
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy beam5 \
  --channel Rayleigh \
  --eval_only \
  --checkpoint_name ca_checkpoint.pth \
  --output runs/decode_rayleigh_beam5
```

把 `--decode_strategy beam5` 换成 `greedy`、`beam3`、`adaptive` 即可做解码策略对比。

## 4. 实验脚本说明

脚本默认要求你已经执行：

```bash
conda activate gensc
```

### `experiments/00_train_original.sh`

训练原始 GenSC baseline。

```bash
bash experiments/00_train_original.sh
```

可调变量：

```bash
CHANNEL=Rayleigh EPOCHS=10 BATCH_SIZE=64 OUT=runs/test_original bash experiments/00_train_original.sh
```

- `CHANNEL`：baseline 训练信道，默认 `Rayleigh`。
- `EPOCHS`：训练轮数，默认 `50`。
- `BATCH_SIZE`：batch 大小，默认 `128`。
- `OUT`：输出目录，默认 `runs/original_${CHANNEL}`。
- `PYTHON_BIN`：Python 命令，默认 `python`。
- `NUM_WORKERS`：DataLoader 并行进程数，默认 `4`。
- `EVAL_MAX_SAMPLES`：每个 SNR 评估多少个测试样本，默认 `0`，表示完整测试集。
- `EVAL_MAX_BATCHES`：每个 SNR 评估几个 batch，默认 `0`，表示完整测试集。
- `EVAL_MAX_SAMPLES_PER_BATCH`：每个 batch 取几个样本，默认 `0`，表示全部样本。
- `SKIP_SEMANTIC_SIMILARITY`：设为 `1` 时跳过 SentenceTransformer 语义相似度，默认 `0`。
- `SKIP_FINAL_EVAL`：设为 `1` 时训练结束后不做最终评估，默认 `0`。适用于 `00_train_original.sh` 和 `01_train_ca.sh`。

### `experiments/01_train_ca.sh`

训练完整 CA-GenSC。

```bash
bash experiments/01_train_ca.sh
```

注意：这个脚本默认 `SKIP_FINAL_EVAL=0`，也就是训练结束后会做一次最终评估。这个评估是单次评估，不是多轮平均。

可调变量：

```bash
EPOCHS=10 BATCH_SIZE=64 OUT=runs/test_ca bash experiments/01_train_ca.sh
```

如果训练已经完成，只是卡在最后评估阶段，可以中断后用更小的评估规模重新跑评估：

```bash
EVAL_MAX_SAMPLES=800 bash experiments/02_eval_main_comparison.sh
```

如果还觉得慢，可以再跳过语义相似度：

```bash
SKIP_SEMANTIC_SIMILARITY=1 EVAL_MAX_SAMPLES=800 bash experiments/02_eval_main_comparison.sh
```

如果你只想训练并保存模型，暂时不评估，可以显式设置：

```bash
SKIP_FINAL_EVAL=1 bash experiments/01_train_ca.sh
```

### `experiments/02_eval_main_comparison.sh`

主对比实验：Original GenSC vs CA-GenSC。

```bash
bash experiments/02_eval_main_comparison.sh
```

它会依次评估：

- Original GenSC + greedy
- CA-GenSC + adaptive
- AWGN、Rayleigh、Rician 三种信道

输出目录：

- `runs/main_comparison/original_AWGN`
- `runs/main_comparison/original_Rayleigh`
- `runs/main_comparison/original_Rician`
- `runs/main_comparison/ca_AWGN`
- `runs/main_comparison/ca_Rayleigh`
- `runs/main_comparison/ca_Rician`

如果只有 `ca_Rician` 因为显存不足中断，可以只补跑这一项：

```bash
BATCH_SIZE=32 EVAL_TEXT_BATCH_SIZE=32 EVAL_MAX_SAMPLES=800 bash experiments/02b_eval_ca_rician_low_resource.sh
```

该脚本会写入：

```text
runs/main_comparison/ca_Rician/
```

并且默认启用较低资源配置和 CUDA 显存碎片缓解参数。

### `experiments/03_ablation_channel_state.sh`

信道状态感知消融实验。

```bash
bash experiments/03_ablation_channel_state.sh
```

它会训练并评估：

- `multi`：多信道训练，无 channel state。
- `channel_aware`：多信道训练，有 channel state + FiLM，greedy 解码。
- `ca`：完整 CA-GenSC。
- 同时评估已有的 `original` baseline。

注意：这个脚本耗时较长，因为包含训练和多信道评估。

### `experiments/04_decode_strategy.sh`

解码策略对比实验。

```bash
bash experiments/04_decode_strategy.sh
```

它会在同一个 CA-GenSC checkpoint 上比较：

- `greedy`
- `beam3`
- `beam5`
- `adaptive`

并在 AWGN、Rayleigh、Rician 三个信道上分别评估。

注意：这个脚本包含 beam3、beam5、adaptive，会比主对比慢。建议先用 `EVAL_MAX_SAMPLES=400` 跑趋势。

### `experiments/collect_results.py`

汇总所有实验结果，生成总 CSV 和对比图。

```bash
python experiments/collect_results.py --runs_root runs --output runs/summary
```

参数：

- `--runs_root`：要扫描的实验输出根目录，默认 `runs`。
- `--output`：汇总结果保存目录，默认 `runs/summary`。

## 5. 推荐实验流程

先快速跑通：

```bash
conda activate gensc
EPOCHS=1 BATCH_SIZE=32 SKIP_FINAL_EVAL=1 OUT=runs/smoke_ca bash experiments/01_train_ca.sh
```

确认 `runs/smoke_ca/` 里有训练 CSV 和 loss 图片后，再正式训练。

正式流程：

```bash
conda activate gensc
bash experiments/00_train_original.sh
bash experiments/01_train_ca.sh
bash experiments/02_eval_main_comparison.sh
bash experiments/03_ablation_channel_state.sh
bash experiments/04_decode_strategy.sh
python experiments/collect_results.py --runs_root runs --output runs/summary
```

如果时间有限，建议只跑前三步：

```bash
conda activate gensc
bash experiments/00_train_original.sh
bash experiments/01_train_ca.sh
bash experiments/02_eval_main_comparison.sh
python experiments/collect_results.py --runs_root runs --output runs/summary
```

## 6. 输出文件说明

每个实验输出目录一般包含：

- `train_history.csv`：每个 epoch 的训练 loss。
- `val_loss_by_snr.csv`：每个 epoch、每个 SNR 的验证 loss。
- `batch_train_log.jsonl`：每个 batch 随机采样到的 channel、SNR 和 loss。用于检查多信道联合训练过程。
- `eval_metrics_<channel>_<decoder>.csv`：每个 SNR 的 BLEU、Semantic Similarity、平均解码耗时。
- `eval_metrics_<channel>_<decoder>_partial.csv`：评估过程中每完成一个 SNR 就保存一次的临时结果，防止中途崩溃后完全丢失。
- `sample_predictions_<channel>.csv`：抽样保存的 prediction 和 target，方便查看恢复句子质量。
- `Text_eval.txt`：文本形式的抽样预测结果。
- `Lossimg.png`：训练/验证 loss 曲线。
- `BleuScore_img.png`：BLEU-SNR 曲线。
- `SimilarScore_img.png`：Semantic Similarity-SNR 曲线。
- `summary.csv`：当前 run 的简要汇总，包括模型版本、解码方式、参数量、训练时间等。

汇总目录 `runs/summary/` 一般包含：

- `all_eval_metrics.csv`：所有 `eval_metrics_*.csv` 合并后的总表。
- `low_snr_rows.csv`：SNR 为 0、3、6 dB 时的原始结果行，不默认做跨 SNR 平均。
- `bleu_<channel>.png`：不同方法在某个信道下的 BLEU 对比图。
- `semantic_similarity_<channel>.png`：不同方法在某个信道下的语义相似度对比图。
- `avg_decode_time_sec_<channel>.png`：不同解码策略耗时对比图。

## 7. 速度和并行建议

- 训练时优先调大 `--batch_size`，显存不够再降。
- 数据读取默认使用 `NUM_WORKERS=4`，可按 CPU 情况增大。
- 语义相似度评估使用 `--eval_text_batch_size` 批量编码，显存足够可调大，显存不足时减小。
- beam 解码已加入 EOS 提前停止：生成 `<end>` 后不再继续展开无效 token，不改变最终文本指标。
- 不建议把多个评估脚本同时扔到同一张 GPU 上并发跑，容易互相抢显存、反而更慢。
- 正式结果保持 `--eval_max_batches 0 --eval_max_samples_per_batch 0`。
- 评估太慢时，优先使用 `--eval_max_samples 800` 或脚本变量 `EVAL_MAX_SAMPLES=800`。
- 更细粒度排错时，才使用 `--eval_max_batches` 和 `--eval_max_samples_per_batch`。
- 只想确认流程时，可以临时加 `--skip_semantic_similarity`，正式结果不要加。
- `beam5` 和低 SNR 下的 `adaptive` 最慢，解码策略实验会明显耗时。
- 先用 `EPOCHS=1 BATCH_SIZE=32` 做 smoke test，确认中间 CSV 和图片正常，再长时间训练。

## 8. 全量评估方式

当前默认就是全量单次评估。你也可以显式写出全量参数，避免混淆：

```bash
conda activate gensc
python GenSC_finall_all.py \
  --model_variant ca \
  --decode_strategy adaptive \
  --channel Rayleigh \
  --eval_only \
  --eval_max_samples 0 \
  --eval_max_batches 0 \
  --eval_max_samples_per_batch 0 \
  --checkpoint_name ca_checkpoint.pth \
  --output runs/full_eval_ca_Rayleigh
```

注意：全量评估尤其是 `beam5` 和 `adaptive` 会非常慢，建议最后确认模型后再跑。
