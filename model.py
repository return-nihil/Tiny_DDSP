
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyDDSP(nn.Module):
    def __init__(self, 
                 n_mels=64, 
                 hidden=96, 
                 latent_dim=8):
        super().__init__()
        self.n_mels = n_mels
        self.hidden = hidden
        self.latent_dim = latent_dim

        self.enc = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.project = nn.Sequential(
            nn.Conv1d(hidden, latent_dim, kernel_size=1),
            nn.Tanh(),
        )

        self.decode = nn.Sequential(
            nn.Conv1d(latent_dim, 32, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(32, 32, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(32, 9, kernel_size=1),
        )

    def forward(self, logmel):
        x = logmel.transpose(1, 2)
        h = self.enc(x)   
        z = self.project(h) 
        y = self.decode(z) 
        y = y.transpose(1, 2) 
        s = torch.sigmoid(y)

        f0 = 2.0 + (4500.0 - 2.0) * s[..., 0]
        amp = s[..., 1]
        bright = s[..., 2]
        rich = s[..., 3]
        noise_amp = s[..., 4]
        noise_cut = 60.0 + (8000.0 - 60.0) * s[..., 5]
        vib = s[..., 6]
        inharm = s[..., 7]
        detune = s[..., 8]

        return {
            "f0_hz": f0,
            "amp": amp,
            "harm_brightness": bright,
            "harm_richness": rich,
            "noise_amp": noise_amp,
            "noise_cutoff": noise_cut,
            "vibrato_depth": vib,
            "inharm": inharm,
            "detune": detune,
        }
    

if __name__ == "__main__":
    model = TinyDDSP()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,}")

    input = torch.randn(1, 1, 64)
    out = model(input)
    print(out)