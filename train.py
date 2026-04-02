# train.py
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F

from synth import HarmonicNoiseSynth

from features_extr import log_mel_spectrogram_extr
from model import TinyDDSP

PT_DATA_DIR = "/Users/ardan/Desktop/PedalinY/TINY_DDSP/dataset_pt"
SR = 16000
HOP = 256
N_FFT = 1024
N_MELS = 64

EPOCHS = 10
BATCH = 48
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = "tinyddsp_ckpt.pt"

STFT_WEIGHT = 1.0
PARAM_MSE_WEIGHT = 0.5   
SMOOTH_REG_WEIGHT = 0.02

GRAD_CLIP_NORM = 1.0

F0_MIN, F0_MAX = 2.0, 4500.0
CUT_MIN, CUT_MAX = 60.0, 8000.0

EPS = 1e-8



class PTDataset(Dataset):

    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, "*.pt")))
        if not self.files:
            raise RuntimeError(f"No .pt files found in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
       
        data = torch.load(self.files[idx], map_location="cpu")

        audio = data["audio"].float()  
        c = data["controls"]

        ctrl = torch.stack([
            c["f0_hz"],
            c["amp"],
            c["harm_brightness"],
            c["harm_richness"],
            c["noise_amp"],
            c["noise_cutoff"],
            c["vibrato_depth"],
            c.get("inharm", torch.zeros_like(c["amp"])),
            c.get("detune", torch.zeros_like(c["amp"])),
        ], dim=-1)  # [T,9]

        return audio, ctrl


def collate_fn(batch):
    audios, ctrls = zip(*batch)
    return torch.stack(audios, 0), torch.stack(ctrls, 0)


def controls_dict_from_tensor(ctrl_tensor):
    return {
        "f0_hz": ctrl_tensor[..., 0],
        "amp": ctrl_tensor[..., 1],
        "harm_brightness": ctrl_tensor[..., 2],
        "harm_richness": ctrl_tensor[..., 3],
        "noise_amp": ctrl_tensor[..., 4],
        "noise_cutoff": ctrl_tensor[..., 5],
        "vibrato_depth": ctrl_tensor[..., 6],
        "inharm": ctrl_tensor[..., 7],
        "detune": ctrl_tensor[..., 8],
    }


def hz_to_log_norm(x_hz, hz_min, hz_max):

    x = x_hz.clamp(min=hz_min, max=hz_max)
    lo = torch.log(torch.tensor(hz_min, device=x.device, dtype=x.dtype))
    hi = torch.log(torch.tensor(hz_max, device=x.device, dtype=x.dtype))
    xn = (torch.log(x) - lo) / (hi - lo + EPS)
    return xn.clamp(0.0, 1.0)


def normalize_controls_for_loss(ctrl_dict):

    out = {}

    out["f0_hz"] = hz_to_log_norm(ctrl_dict["f0_hz"], F0_MIN, F0_MAX)

    for k in ["amp", "harm_brightness", "harm_richness", "noise_amp", "vibrato_depth", "inharm", "detune"]:
        out[k] = ctrl_dict[k].clamp(0.0, 1.0)

    out["noise_cutoff"] = hz_to_log_norm(ctrl_dict["noise_cutoff"], CUT_MIN, CUT_MAX)

    return out


def mse_param_loss(pred_controls, target_controls):

    pred_n = normalize_controls_for_loss(pred_controls)
    targ_n = normalize_controls_for_loss(target_controls)

    loss = 0.0
    keys = list(pred_n.keys())
    for k in keys:
        loss = loss + nn.functional.mse_loss(pred_n[k], targ_n[k])
    return loss / float(len(keys))


def smoothness_reg(controls):
    reg = 0.0
    for v in controls.values():
        reg = reg + (v[:, 1:] - v[:, :-1]).abs().mean()
    return reg / float(len(controls))


def has_nan(x):
    return torch.isnan(x).any() or torch.isinf(x).any()



def stft_mag(x, n_fft, hop):
    window = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    X = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                   window=window, center=True, return_complex=True)
    mag = (X.real**2 + X.imag**2).sqrt()
    return mag

def multi_res_stft_loss(x, y, fft_sizes=(256, 512, 1024), hops=(64, 128, 256)):
    total = 0.0
    for n_fft, hop in zip(fft_sizes, hops):
        mx = stft_mag(x, n_fft, hop)
        my = stft_mag(y, n_fft, hop)
        sc = (mx - my).norm(p='fro') / (mx.norm(p='fro') + 1e-6)
        mag = F.l1_loss(torch.log(mx + 1e-5), torch.log(my + 1e-5))
        total = total + sc + mag
    return total / len(fft_sizes)


def main():
    ds = PTDataset(PT_DATA_DIR)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, collate_fn=collate_fn, num_workers=0)

    synth = HarmonicNoiseSynth(sr=SR, n_harmonics=32, hop=HOP).to(DEVICE)
    synth.eval()

    net = TinyDDSP(n_mels=N_MELS, hidden=96).to(DEVICE)
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    opt = optim.AdamW(net.parameters(), lr=LR)

    use_amp = DEVICE.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for ep in range(1, EPOCHS + 1):
        net.train()
        pbar = tqdm(dl, desc=f"Epoch {ep}/{EPOCHS}", unit="batch")
        running = 0.0
        n_ok = 0

        for audios, ctrls in pbar:
            audios = audios.to(DEVICE)   
            ctrls = ctrls.to(DEVICE) 
            target_ctrl_dict = controls_dict_from_tensor(ctrls)

            with torch.no_grad():
                feats = log_mel_spectrogram_extr(audios, sr=SR, n_fft=N_FFT, hop=HOP, n_mels=N_MELS)

            opt.zero_grad(set_to_none=True)

            if use_amp:
                autocast_ctx = torch.cuda.amp.autocast()
            else:
                from contextlib import nullcontext
                autocast_ctx = nullcontext()

            with autocast_ctx:
                pred_ctrl_dict = net(feats)
                pred_audio = synth(pred_ctrl_dict)[:, :audios.shape[1]]

                if has_nan(pred_audio):
                    pbar.set_postfix({"skip": "nan_audio"})
                    continue

                stft_l = multi_res_stft_loss(audios, pred_audio)
                param_l = mse_param_loss(pred_ctrl_dict, target_ctrl_dict)
                smooth_l = smoothness_reg(pred_ctrl_dict)

                loss = STFT_WEIGHT * stft_l + PARAM_MSE_WEIGHT * param_l + SMOOTH_REG_WEIGHT * smooth_l

            if has_nan(loss):
                pbar.set_postfix({"skip": "nan_loss"})
                continue

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP_NORM)
                opt.step()

            running += loss.item()
            n_ok += 1
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "stft": f"{stft_l.item():.4f}",
                "p_mse": f"{param_l.item():.5f}",
            })

        avg = running / max(1, n_ok)
        print(f"Epoch {ep:03d} avg loss {avg:.4f} (ok batches: {n_ok}/{len(dl)})")

        torch.save({
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "epoch": ep,
            "cfg": {
                "SR": SR, "HOP": HOP, "N_FFT": N_FFT, "N_MELS": N_MELS,
                "F0_MIN": F0_MIN, "F0_MAX": F0_MAX, "CUT_MIN": CUT_MIN, "CUT_MAX": CUT_MAX
            }
        }, CKPT_PATH)

    print("Saved:", CKPT_PATH)


if __name__ == "__main__":
    main()