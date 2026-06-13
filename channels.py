import math

import numpy as np
import torch


VALID_CHANNELS = ("Pass", "AWGN", "Rayleigh", "Rician")


def snr_to_noise(snr):
    snr_v = 10 ** (snr / 10)
    return 1 / np.sqrt(2 * snr_v)


def power_normalize(x):
    power = torch.mul(x, x).mean().sqrt()
    if power.item() > 1:
        return torch.div(x, power)
    return x


class Channels:
    def pass_through(self, tx_sig):
        return tx_sig

    def awgn(self, tx_sig, noise_std):
        return tx_sig + torch.normal(
            mean=0.0,
            std=noise_std,
            size=tx_sig.shape,
            device=tx_sig.device,
            dtype=tx_sig.dtype,
        )

    def rayleigh(self, tx_sig, noise_std):
        shape = tx_sig.shape
        h = self._complex_channel_matrix(tx_sig, mean=0.0, std=math.sqrt(1 / 2))
        faded = torch.matmul(tx_sig.view(shape[0], -1, 2), h)
        rx_sig = self.awgn(faded, noise_std)
        return torch.matmul(rx_sig, torch.inverse(h)).view(shape)

    def rician(self, tx_sig, noise_std, k=1):
        shape = tx_sig.shape
        mean = math.sqrt(k / (k + 1))
        std = math.sqrt(1 / (k + 1))
        h = self._complex_channel_matrix(tx_sig, mean=mean, std=std)
        faded = torch.matmul(tx_sig.view(shape[0], -1, 2), h)
        rx_sig = self.awgn(faded, noise_std)
        return torch.matmul(rx_sig, torch.inverse(h)).view(shape)

    @staticmethod
    def _complex_channel_matrix(tx_sig, mean, std):
        h_real = torch.normal(mean, std, size=(), device=tx_sig.device, dtype=tx_sig.dtype)
        h_imag = torch.normal(mean, std, size=(), device=tx_sig.device, dtype=tx_sig.dtype)
        return torch.stack(
            (
                torch.stack((h_real, -h_imag)),
                torch.stack((h_imag, h_real)),
            )
        )


def channel_fading(tx_sig, noise_std, channel="Rayleigh"):
    channels = Channels()
    tx_sig = power_normalize(tx_sig)

    if channel == "Pass":
        return channels.pass_through(tx_sig)
    if channel == "AWGN":
        return channels.awgn(tx_sig, noise_std)
    if channel == "Rayleigh":
        return channels.rayleigh(tx_sig, noise_std)
    if channel == "Rician":
        return channels.rician(tx_sig, noise_std)

    raise ValueError(f"Please choose from {', '.join(VALID_CHANNELS)}")


# Backward-compatible alias for older notebooks/scripts.
channel_Fading = channel_fading
SNR_to_noise = snr_to_noise
