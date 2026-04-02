# features.py
import math
import torch
import torch.nn.functional as F

def hz_to_mel(hz):
    return 2595.0 * torch.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def mel_filterbank(sr, n_fft, n_mels, fmin=40.0, fmax=None, device="cpu", dtype=torch.float32):
    if fmax is None:
        fmax = sr / 2.0
    fmin = torch.tensor(fmin, device=device, dtype=dtype)
    fmax = torch.tensor(fmax, device=device, dtype=dtype)

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, device=device, dtype=dtype)
    hz = mel_to_hz(mels)
    bins = torch.floor((n_fft + 1) * hz / sr).long().clamp(0, n_fft // 2)

    fb = torch.zeros(n_mels, n_fft // 2 + 1, device=device, dtype=dtype)
    for m in range(n_mels):
        left, center, right = bins[m].item(), bins[m + 1].item(), bins[m + 2].item()
        if center == left: center += 1
        if right == center: right += 1
        fb[m, left:center] = torch.linspace(0, 1, center - left, device=device, dtype=dtype)
        fb[m, center:right] = torch.linspace(1, 0, right - center, device=device, dtype=dtype)
    fb = fb / (fb.sum(dim=1, keepdim=True) + 1e-8)
    return fb

def log_mel_spectrogram_extr(x, sr=16000, n_fft=1024, hop=256, n_mels=64, fmin=40.0, fmax=None):

    window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    X = torch.stft(
        x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        window=window, center=True, return_complex=True
    )
    mag = (X.real**2 + X.imag**2).sqrt() 
    fb = mel_filterbank(sr, n_fft, n_mels, fmin=fmin, fmax=fmax, device=x.device, dtype=x.dtype)  # [M, F]
    mel = torch.matmul(fb, mag) 
    mel = mel.transpose(1, 2) 
    logmel = torch.log(mel + 1e-5)
    return logmel