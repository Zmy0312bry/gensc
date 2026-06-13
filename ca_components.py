import torch
import torch.nn as nn
import torch.nn.functional as F


CHANNEL_TYPES = ("AWGN", "Rayleigh", "Rician")
CHANNEL_TO_INDEX = {name: idx for idx, name in enumerate(CHANNEL_TYPES)}


def make_channel_state(channel, snr, batch_size, device, max_snr=18.0):
    state = torch.zeros(batch_size, len(CHANNEL_TYPES) + 1, device=device)
    state[:, CHANNEL_TO_INDEX[channel]] = 1.0
    state[:, -1] = float(snr) / max_snr
    return state


def low_snr_loss_weight(snr):
    if snr <= 3:
        return 1.5
    if snr == 6:
        return 1.2
    return 1.0


def adaptive_beam_size(channel, snr):
    if channel == "Rayleigh" and snr <= 6:
        return 5
    if snr < 6:
        return 5
    if snr < 12:
        return 3
    return 1


class ChannelStateEncoder(nn.Module):
    def __init__(self, state_dim=4, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, channel_state):
        return self.net(channel_state)


class FiLM(nn.Module):
    def __init__(self, cond_dim, feature_dim):
        super().__init__()
        self.to_gamma_beta = nn.Linear(cond_dim, feature_dim * 2)

    def forward(self, x, cond):
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=-1)
        while gamma.dim() < x.dim():
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * x + beta


class ConditionalChannelDecoder(nn.Module):
    def __init__(self, in_features, size1, size2, cond_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_features, size1)
        self.linear2 = nn.Linear(size1, size2)
        self.linear3 = nn.Linear(size2, size1)
        self.film1 = FiLM(cond_dim, size1)
        self.film2 = FiLM(cond_dim, size2)
        self.layernorm = nn.LayerNorm(size1, eps=1e-6)

    def forward(self, x, channel_embedding):
        x1 = self.linear1(x)
        x2 = F.relu(self.film1(x1, channel_embedding))
        x3 = self.linear2(x2)
        x4 = F.relu(self.film2(x3, channel_embedding))
        x5 = self.linear3(x4)
        return self.layernorm(x1 + x5)
