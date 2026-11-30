"""
All the methods compared in the project. Each fit_ function takes the training
images and returns an object with generate(positions, mode), where positions
are places along the loop of training views (2.5 = halfway between view 2 and 3).

nearest        copy the closest training view
pixel_lerp     cross-fade the two neighbouring views
optical_flow   warp the two neighbouring views with optical flow
pca_cnn        PCA coordinates -> CNN decoder
ae_mlp         autoencoder with an MLP decoder
ae_cnn         autoencoder with a CNN decoder
ae_circ        autoencoder with the latent forced onto a circle
vae            variational autoencoder
spectral_cnn   Laplacian eigenmap coordinates -> CNN decoder
spectral_rank  eigenmap order only, evenly spaced -> CNN decoder
oracle_cnn     true angle (cos, sin) -> CNN decoder, as an upper bound
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA

from .flow import FlowGenerator
from .interpolate import interpolate_many
from .models import VAE, Autoencoder, CNNDecoder
from .spectral import NystromEigenmap, laplacian_eigenmap, seriation_coords


@dataclass
class TrainConfig:
    epochs: int = 500
    lr_cnn: float = 5e-3  # learning rate for models with the CNN decoder
    lr_mlp: float = 1e-3  # learning rate for models with the MLP decoder
    knn: int = 4  # neighbours in the spectral graph
    vae_beta: float = 0.1  # weight of the KL term
    seed: int = 0
    device: str = "auto"
    log_every: int = 100  # print the loss every N epochs, 0 = never


def resolve_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LatentGenerator:
    """Interpolates in a 2D latent space and decodes the result."""
    modes = ("linear", "polar")

    def __init__(self, name, coords, decode_fn, history=None, loss_name="", embed=None, pose_coords=None):
        self.name = name
        self.coords = coords
        self.decode_fn = decode_fn
        self.history = history or []
        self.loss_name = loss_name
        # for pose estimation: embed(new_images) gives points in the same space as pose_coords
        self.embed = embed
        self.pose_coords = coords if pose_coords is None else pose_coords

    def generate(self, positions, mode="polar"):
        return self.decode_fn(interpolate_many(self.coords, positions, mode))


class PixelGenerator:
    """Cross-fades the two neighbouring training images."""
    modes = ("linear",)
    coords = None
    history = []
    loss_name = ""

    def __init__(self, name, images):
        self.name = name
        self.images = images

    def generate(self, positions, mode="linear"):
        n = len(self.images)
        out = []
        for p in positions:
            lower = int(np.floor(p))
            w = p - lower
            out.append((1 - w) * self.images[lower % n] + w * self.images[(lower + 1) % n])
        return np.stack(out).astype(np.float32)


class NearestGenerator(PixelGenerator):
    """Returns the closest training image, no interpolation at all."""
    modes = ("nearest",)

    def generate(self, positions, mode="nearest"):
        n = len(self.images)
        # halfway points round up to the next view
        return np.stack([self.images[int(np.floor(p + 0.5)) % n] for p in positions]).astype(np.float32)


# these have no randomness, so one run is enough
DETERMINISTIC = {"nearest", "pixel_lerp", "optical_flow"}


def frame_positions(n_train, n_frames=360):
    """Loop positions for n_frames evenly spaced angles."""
    return np.arange(n_frames) * n_train / n_frames


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_loop(name, params, lr, cfg, loss_fn):
    """Full batch Adam training. Returns the loss of every epoch."""
    optimizer = torch.optim.Adam(params, lr=lr)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        optimizer.step()
        history.append(loss.item())

        if not math.isfinite(history[-1]):
            raise FloatingPointError(f"{name}: loss became {history[-1]} at epoch {epoch}, try a lower learning rate")
        if cfg.log_every and (epoch == 1 or epoch % cfg.log_every == 0):
            print(f"{name} | Epoch {epoch}/{cfg.epochs} | Loss: {history[-1]:.5f}")
    return history


def make_decoder_fn(decode, device):
    """Wraps a torch decoder so it takes and returns numpy arrays."""
    def decode_numpy(z):
        with torch.no_grad():
            out = decode(torch.as_tensor(z, dtype=torch.float32, device=device))
        return out.reshape(len(z), -1).clamp(0, 1).cpu().numpy()
    return decode_numpy


def make_encoder_fn(encode, device):
    def encode_numpy(x):
        with torch.no_grad():
            x = torch.as_tensor(np.atleast_2d(x), dtype=torch.float32, device=device)
            return encode(x).cpu().numpy()
    return encode_numpy


def standardise(coords):
    """Centres the coordinates and scales them so the average radius is 1."""
    c = coords - coords.mean(axis=0)
    return c / np.sqrt((c ** 2).sum(axis=1).mean())


def fit_cnn_decoder(name, coords, images, cfg, embed=None, pose_coords=None):
    """Trains a CNN decoder to turn fixed 2D coordinates into the images (L1 loss)."""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    coords = standardise(coords)
    z = torch.as_tensor(coords, dtype=torch.float32, device=device)
    target = torch.as_tensor(images, dtype=torch.float32, device=device)

    model = CNNDecoder(latent_dim=2).to(device)
    loss_fn = nn.L1Loss()
    model.train()
    history = train_loop(name, model.parameters(), cfg.lr_cnn, cfg, lambda: loss_fn(model(z).flatten(1), target))
    model.eval()
    return LatentGenerator(name, coords, make_decoder_fn(model, device), history, "L1", embed, pose_coords)


def fit_nearest(images, cfg):
    return NearestGenerator("nearest", images)


def fit_pixel_lerp(images, cfg):
    return PixelGenerator("pixel_lerp", images)


def fit_optical_flow(images, cfg):
    return FlowGenerator("optical_flow", images)


def fit_pca_cnn(images, cfg):
    pca = PCA(n_components=2, random_state=cfg.seed)
    coords = pca.fit_transform(images)
    return fit_cnn_decoder("pca_cnn", coords, images, cfg, embed=pca.transform, pose_coords=coords)


def fit_spectral_cnn(images, cfg):
    coords, _ = laplacian_eigenmap(images, k=cfg.knn)
    nystrom = NystromEigenmap(images, k=cfg.knn)
    return fit_cnn_decoder("spectral_cnn", coords, images, cfg,
                           embed=nystrom.transform, pose_coords=nystrom.coords)


def fit_spectral_rank(images, cfg):
    # same as spectral_cnn, but only the order of the points is kept
    coords, _ = laplacian_eigenmap(images, k=cfg.knn)
    nystrom = NystromEigenmap(images, k=cfg.knn)
    return fit_cnn_decoder("spectral_rank", seriation_coords(coords), images, cfg,
                           embed=nystrom.transform, pose_coords=nystrom.coords)


def fit_oracle_cnn(images, cfg):
    # the decoder gets the real angle, which the other methods don't know
    t = 2 * np.pi * np.arange(len(images)) / len(images)
    return fit_cnn_decoder("oracle_cnn", np.c_[np.cos(t), np.sin(t)], images, cfg)


def fit_autoencoder(name, decoder, images, cfg, circular=False):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    x = torch.as_tensor(images, dtype=torch.float32, device=device)

    model = Autoencoder(latent_dim=2, decoder=decoder, normalize_latent=circular).to(device)
    lr = cfg.lr_cnn if decoder == "cnn" else cfg.lr_mlp
    loss_fn = nn.L1Loss()
    model.train()
    history = train_loop(name, model.parameters(), lr, cfg, lambda: loss_fn(model(x), x))
    model.eval()

    with torch.no_grad():
        coords = model.encode(x).cpu().numpy()
    return LatentGenerator(name, coords, make_decoder_fn(model.decode, device), history, "L1",
                           embed=make_encoder_fn(model.encode, device))


def fit_ae_mlp(images, cfg):
    return fit_autoencoder("ae_mlp", "mlp", images, cfg)


def fit_ae_cnn(images, cfg):
    return fit_autoencoder("ae_cnn", "cnn", images, cfg)


def fit_ae_circ(images, cfg):
    return fit_autoencoder("ae_circ", "cnn", images, cfg, circular=True)


def fit_vae(images, cfg):
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    x = torch.as_tensor(images, dtype=torch.float32, device=device)
    model = VAE(latent_dim=2).to(device)

    def loss_fn():
        recon, mu, logvar = model(x)
        mse = nn.functional.mse_loss(recon, x, reduction="sum")
        # KL divergence pushes the latent space towards a standard normal
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return mse + cfg.vae_beta * kld

    model.train()
    history = train_loop("vae", model.parameters(), cfg.lr_mlp, cfg, loss_fn)
    model.eval()

    with torch.no_grad():
        coords = model.encode(x)[0].cpu().numpy()  # use the mean, not a sample
    return LatentGenerator("vae", coords, make_decoder_fn(model.decode, device), history, "MSE + KL",
                           embed=make_encoder_fn(lambda t: model.encode(t)[0], device))


METHODS = {
    "nearest": fit_nearest,
    "pixel_lerp": fit_pixel_lerp,
    "optical_flow": fit_optical_flow,
    "pca_cnn": fit_pca_cnn,
    "ae_mlp": fit_ae_mlp,
    "ae_cnn": fit_ae_cnn,
    "ae_circ": fit_ae_circ,
    "vae": fit_vae,
    "spectral_cnn": fit_spectral_cnn,
    "spectral_rank": fit_spectral_rank,
    "oracle_cnn": fit_oracle_cnn,
}
