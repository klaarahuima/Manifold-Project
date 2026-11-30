import torch
import torch.nn as nn
import torch.nn.functional as F

IMG = 128
IN_DIM = IMG * IMG


class CNNDecoder(nn.Module):
    """
    Takes a 2D latent coordinate and upscales it to a 128x128 image.
    """
    def __init__(self, latent_dim: int = 2):
        super().__init__()
        # project the coordinate to a 256 channel 8x8 grid
        self.projection = nn.Linear(latent_dim, 256 * 8 * 8)

        # each layer doubles the size: 8 -> 16 -> 32 -> 64 -> 128
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # pixel values between 0 and 1
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.projection(z).view(-1, 256, 8, 8)
        return self.net(x)


class MLPDecoder(nn.Module):
    """Small fully connected decoder, outputs a flat image."""
    def __init__(self, latent_dim: int = 2, out_dim: int = IN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Autoencoder(nn.Module):
    """
    MLP encoder with a 2D bottleneck and either an MLP or CNN decoder.
    With normalize_latent=True the latent is projected onto the unit circle,
    so the model knows the data is a loop (circular prior).
    """
    def __init__(self, latent_dim: int = 2, decoder: str = "mlp", normalize_latent: bool = False):
        super().__init__()
        self.normalize_latent = normalize_latent
        self.encoder = nn.Sequential(
            nn.Linear(IN_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        if decoder == "mlp":
            self.decoder = MLPDecoder(latent_dim)
        elif decoder == "cnn":
            self.decoder = CNNDecoder(latent_dim)
        else:
            raise ValueError(f"unknown decoder '{decoder}'")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return F.normalize(h, dim=-1) if self.normalize_latent else h

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # always returns flat images (batch, 16384)
        return self.decoder(z).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


class VAE(nn.Module):
    """Variational autoencoder with a 2D latent space."""
    def __init__(self, latent_dim: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(IN_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
        )
        self.f_mu = nn.Linear(64, latent_dim)
        self.f_logvar = nn.Linear(64, latent_dim)
        self.decoder = MLPDecoder(latent_dim)

    def encode(self, x: torch.Tensor):
        h = self.encoder(x)
        return self.f_mu(h), self.f_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        # reparameterization trick: z = mu + std * epsilon
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar
