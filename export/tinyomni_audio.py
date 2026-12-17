"""Módulos de audio compartidos por la medición de WER (1.2) y la exportación ONNX (2.3).

- WhisperLogMel: log-mel de Whisper en torch puro. La STFT va como Conv1d con base DFT para que se
  exporte a ONNX sin tensores complejos. Equivale a WhisperFeatureExtractor sobre el audio dado,
  sin relleno a 30 s; el relleno lo decide quien llama.
- TrimmableWhisperEncoder: el encoder de Whisper-small con embed_positions[:T], para aceptar
  menos de 3000 frames de mel. Con 3000 frames es idéntico a WhisperEncoder.forward.
- AudioEncoder: PCM float32 [1, N] -> log-mel -> encoder -> AudioProjector -> [1, T, 1024].
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FFT = 400
HOP = 160
N_MELS = 80
N_SAMPLES_30S = 480000


def tokens_for_samples(n_samples: int) -> int:
    """Tokens de audio que produce el encoder para n muestras (16 kHz)."""
    frames = n_samples // HOP  # STFT centrada da 1 + n//160 frames; Whisper descarta el último
    return math.ceil(frames / 2)  # conv2: stride 2, padding 1, kernel 3


class WhisperLogMel(nn.Module):
    def __init__(self, mel_filters: np.ndarray):
        super().__init__()
        n_freq = N_FFT // 2 + 1
        window = torch.hann_window(N_FFT, periodic=True, dtype=torch.float64)
        k = torch.arange(n_freq, dtype=torch.float64)[:, None]
        n = torch.arange(N_FFT, dtype=torch.float64)[None, :]
        ang = 2 * math.pi * k * n / N_FFT
        real = (torch.cos(ang) * window).float()
        imag = (-torch.sin(ang) * window).float()
        self.register_buffer("dft", torch.cat([real, imag], 0)[:, None, :])  # [402, 1, 400]
        self.register_buffer("mel", torch.from_numpy(np.asarray(mel_filters, dtype=np.float32)).T.contiguous())  # [80, 201]
        self.n_freq = n_freq

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        """pcm [1, N] float32 -> log-mel [1, 80, N//160]"""
        x = F.pad(pcm[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.dft, stride=HOP)  # [1, 402, 1 + N//160]
        re, im = spec[:, : self.n_freq], spec[:, self.n_freq:]
        power = (re * re + im * im)[:, :, :-1]
        mel = torch.matmul(self.mel, power)  # [1, 80, frames]
        log_spec = torch.log10(torch.clamp(mel, min=1e-10))
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0


class TrimmableWhisperEncoder(nn.Module):
    def __init__(self, whisper_encoder):
        super().__init__()
        self.enc = whisper_encoder

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        e = self.enc
        h = F.gelu(e.conv1(mel))
        h = F.gelu(e.conv2(h))
        h = h.permute(0, 2, 1)
        T = h.shape[1]
        h = h + e.embed_positions.weight[:T].to(h.dtype)
        for layer in e.layers:
            out = layer(h, attention_mask=None)
            h = out[0] if isinstance(out, tuple) else out
        return e.layer_norm(h)


class AudioEncoder(nn.Module):
    def __init__(self, mel_filters, whisper_encoder, projector):
        super().__init__()
        self.logmel = WhisperLogMel(mel_filters)
        self.encoder = TrimmableWhisperEncoder(whisper_encoder)
        self.projector = projector

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(self.logmel(pcm)))


def load_projector(path, device="cpu"):
    """Carga audio_projector.pt de forma estricta. Las claves 0/3/4 corresponden a dropout>0 (Linear, GELU, Dropout, Linear, LayerNorm)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("audio_projector", str(Path(path).parent / "audio_projector.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    state = torch.load(path, map_location="cpu", weights_only=True)
    has_dropout = "projector.4.weight" in state
    proj = mod.AudioProjector(whisper_dim=768, qwen_dim=1024, hidden_dim=2048, downsample_factor=1,
                              dropout=0.1 if has_dropout else 0.0)
    proj.load_state_dict(state, strict=True)
    return proj.to(device).eval()
