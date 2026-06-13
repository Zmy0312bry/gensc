# CA-GenSC Architecture Notes

## Where The Architecture Changed

The original GenSC data path is:

`input sentence -> Semantic Encoder -> Channel Encoder -> Channel -> Channel Decoder -> Semantic Decoder -> Greedy Decoding -> output sentence`

The redesigned CA-GenSC path is:

`input sentence + channel state -> Semantic Encoder -> Channel Encoder -> Channel -> Conditional Channel Decoder -> Channel-aware Semantic Feature -> Semantic Decoder -> Adaptive Beam Search -> output sentence`

The added components are implemented mainly in `ca_components.py` and assembled in `GenSC_finall_all.py`.

## Added Module 1: Channel State Encoder

Location:

- `ca_components.py`: `make_channel_state`, `ChannelStateEncoder`
- `GenSC_finall_all.py`: `CAGenSC.channel_state_encoder`

Input channel state:

`[channel_type_onehot, normalized_snr]`

Examples:

- AWGN, 6 dB: `[1, 0, 0, 6/18]`
- Rayleigh, 6 dB: `[0, 1, 0, 6/18]`
- Rician, 6 dB: `[0, 0, 1, 6/18]`

Principle:

The model should not use the same receiver behavior for all channels. Channel type indicates the impairment family, while SNR indicates channel quality. The small MLP converts this compact physical state into a dense conditioning vector.

## Added Module 2: FiLM-based Conditional Channel Decoder

Location:

- `ca_components.py`: `FiLM`, `ConditionalChannelDecoder`
- `GenSC_finall_all.py`: `CAGenSC.channel_decoder`

Original receiver:

`Rx = ChannelDecoder(fading_signal)`

CA receiver:

`channel_embedding = ChannelStateEncoder(channel_state)`

`Rx = ConditionalChannelDecoder(fading_signal, channel_embedding)`

Principle:

FiLM generates feature-wise `gamma` and `beta` from the channel embedding:

`h_adapt = (1 + gamma) * h + beta`

This lets the receiver adjust intermediate recovery features according to AWGN, Rayleigh, or Rician conditions. The most important insertion point is the receiver side because the received signal is where channel impairment directly appears.

## Added Module 3: Channel-aware Semantic Feature Before Decoder

Location:

- `GenSC_finall_all.py`: `CAGenSC.semantic_film`
- `GenSC_finall_all.py`: `decode_channel_features`

CA path:

`Rx = ConditionalChannelDecoder(...)`

`Rx_adapt = FiLM(Rx, channel_embedding)`

`tokens = SemanticDecoder(Rx_adapt)`

Principle:

The semantic decoder receives features with different reliability under different channels. Low-SNR Rayleigh features are less reliable, so the decoder should rely more on language context. High-SNR AWGN features are cleaner, so the decoder can rely more on received information.

## Added Module 4: Multi-channel Joint Training

Location:

- `GenSC_finall_all.py`: `train_loop`

Training behavior:

- `original`: one selected channel, random SNR from `[0, 3, 6, 9, 12, 15, 18]`.
- `multi`: random channel and random SNR per batch, no channel-state input.
- `channel_aware`: random channel and random SNR per batch, with channel-state input.
- `ca`: same as `channel_aware`, plus low-SNR weighted cross entropy.

Principle:

The `multi` variant checks whether mixed channel exposure alone helps. The `channel_aware` and `ca` variants test whether explicit channel state gives the model a useful control signal.

## Added Module 5: Low-SNR Weighted Cross Entropy

Location:

- `ca_components.py`: `low_snr_loss_weight`
- `GenSC_finall_all.py`: `train_step`

Weights:

- SNR <= 3 dB: `1.5`
- SNR = 6 dB: `1.2`
- Otherwise: `1.0`

Principle:

Low-SNR cases are harder and more important for robustness. The weighted token-level cross entropy increases their training influence without adding unstable feature-level losses.

## Added Module 6: Adaptive Beam Search

Location:

- `ca_components.py`: `adaptive_beam_size`
- `GenSC_finall_all.py`: `beam_decode`, `adaptive_decode`

Rules:

- SNR >= 12 dB: beam size 1
- 6 dB <= SNR < 12 dB: beam size 3
- SNR < 6 dB: beam size 5
- Rayleigh and SNR <= 6 dB: beam size 5

Principle:

Bad channels increase decoding uncertainty, so keeping multiple token candidates can improve recovery stability. Good channels use greedy decoding to save inference time.

## Prompt For Architecture Figure Generation AI

请生成一张科研论文风格的 CA-GenSC 架构图，横向流程图，白色背景，简洁学术配色，模块边框清晰。左侧是 “Input Sentence”，进入 “Semantic Encoder”，再进入 “Channel Encoder”，中间经过三个可选信道模块 “AWGN / Rayleigh / Rician Channel”，然后到右侧接收端。请重点突出新增模块：在输入句子旁边增加 “Channel State: channel type one-hot + normalized SNR”，该状态进入 “Channel State Encoder (MLP)” 得到 “Channel Embedding”。用虚线箭头从 Channel Embedding 指向接收端的两个插入位置：第一处是 “Conditional Channel Decoder with FiLM”，标注 “FiLM: gamma, beta adapt received features”；第二处是在 Semantic Decoder 前面的 “Channel-aware FiLM Adaptation”。最后连接 “Semantic Decoder” 和 “Adaptive Beam Search”，输出 “Recovered Sentence”。请用不同颜色高亮新增的 CA-GenSC 模块，并在图中标注 “Added channel-adaptive receiver side conditioning”。整体风格要像通信与深度学习论文中的方法框图，英文模块名，中文说明可作为图注。
