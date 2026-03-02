# tiny_synth.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def hz_to_angular(hz, sr):
    return 2.0 * math.pi * hz / sr

def frame_to_samples(x_frames, hop):
    B, T, C = x_frames.shape
    N = (T - 1) * hop + 1
    x = x_frames.transpose(1, 2)  
    x_up = F.interpolate(x, size=N, mode="linear", align_corners=True)
    return x_up.transpose(1, 2) 

def one_pole_lowpass_coeff(cutoff_hz, sr):
    a = torch.exp(-2.0 * math.pi * cutoff_hz / sr)
    return a.clamp(0.0, 0.9999)

def one_pole_lowpass(x, a):
    B, N = x.shape
    y = torch.zeros_like(x)
    y_prev = torch.zeros(B, device=x.device, dtype=x.dtype)
    for n in range(N):
        y_prev = (1.0 - a[:, n]) * x[:, n] + a[:, n] * y_prev
        y[:, n] = y_prev
    return y

class HarmonicNoiseSynth(nn.Module):
    def __init__(self, 
                 sr=16000, 
                 n_harmonics=32, 
                 hop=256):
        super().__init__()
        self.sr = sr
        self.n_harmonics = n_harmonics
        self.hop = hop

    def forward(self, controls):
        f0 = controls["f0_hz"]
        amp = controls["amp"]
        bright = controls["harm_brightness"]
        rich = controls["harm_richness"]
        noise_amp = controls["noise_amp"]
        noise_cut = controls["noise_cutoff"]
        vib = controls["vibrato_depth"]
        inharm = controls.get("inharm", torch.zeros_like(f0))
        detune = controls.get("detune", torch.zeros_like(f0))

        f0_s = frame_to_samples(f0.unsqueeze(-1), self.hop).squeeze(-1) 
        amp_s = frame_to_samples(amp.unsqueeze(-1), self.hop).squeeze(-1)
        bright_s = frame_to_samples(bright.unsqueeze(-1), self.hop).squeeze(-1)
        rich_s = frame_to_samples(rich.unsqueeze(-1), self.hop).squeeze(-1)
        noise_amp_s = frame_to_samples(noise_amp.unsqueeze(-1), self.hop).squeeze(-1)
        noise_cut_s = frame_to_samples(noise_cut.unsqueeze(-1), self.hop).squeeze(-1)
        vib_s = frame_to_samples(vib.unsqueeze(-1), self.hop).squeeze(-1)

        inharm_s = frame_to_samples(inharm.unsqueeze(-1), self.hop).squeeze(-1)
        detune_s = frame_to_samples(detune.unsqueeze(-1), self.hop).squeeze(-1)

        B, N = f0_s.shape
        device = f0_s.device
        dtype = f0_s.dtype

        t = torch.arange(N, device=device, dtype=dtype) / self.sr
        lfo = torch.sin(2.0 * math.pi * 5.0 * t)[None, :] 
        cents = 40.0 * vib_s * lfo
        f0_mod = f0_s * (2.0 ** (cents / 1200.0))

        tilt = 0.02 + 0.23 * bright_s
        kmax = 4.0 + (self.n_harmonics - 4.0) * rich_s

        ks = torch.arange(1, self.n_harmonics + 1, device=device, dtype=dtype)[None, None, :]  
        w_tilt = torch.exp(-tilt.unsqueeze(-1) * ks)
        gate = torch.sigmoid(8.0 * (kmax.unsqueeze(-1) - ks))
        w = w_tilt * gate
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-6)

        b = (0.015 * inharm_s).unsqueeze(-1)
        stretch = torch.sqrt(1.0 + b * (ks ** 2)) 

        spread_cents = 25.0 * detune_s 
        rand = torch.randn(B, 1, self.n_harmonics, device=device, dtype=dtype)
        detune_factor = 2.0 ** ((rand * spread_cents.mean(dim=1, keepdim=True).unsqueeze(-1)) / 1200.0)  

        f_partials = (f0_mod.unsqueeze(-1) * ks) * stretch * detune_factor  
        omega_partials = hz_to_angular(f_partials, self.sr) 
        phase_partials = torch.cumsum(omega_partials, dim=1)
        harm = torch.sin(phase_partials) 
        harm = (harm * w).sum(dim=-1) 
        harm = harm * amp_s

        white = torch.randn_like(harm)
        a = one_pole_lowpass_coeff(noise_cut_s.clamp(20.0, self.sr * 0.45), self.sr)
        colored = one_pole_lowpass(white, a)
        noise = (colored * noise_amp_s * 0.8)

        out = torch.tanh(harm + noise)
        return out