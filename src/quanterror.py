"""
Held-out comparison: fit on every 2nd view (36 views, 10 deg apart), then synthesise
the 36 in-between views and score them against the real images.
Nothing about a held-out image is used when fitting, including the spectral graph
(it is built from the 36 training views only).
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csgraph
from sklearn.neighbors import kneighbors_graph
from skimage.metrics import structural_similarity
from skimage.registration import optical_flow_tvl1
from skimage.transform import warp

from dataloader import fetch_object
from cnn_decoder import SpectralCNNDecoder
from export_ae_cnn import DeepCNNAutoencoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
def load_sorted(object_id):
    """(72, 16384) images in [0,1], in angular order. fetch_object returns them in
    string-sorted filename order (obj1__10 before obj1__2), so sort by view index."""
    images, labels = fetch_object(object_id=object_id)
    return images[np.argsort(labels)].astype(np.float32) / 255.0


# ---------------------------------------------------------------- latent coordinates
def spectral_coords(images, k=4):
    """Same as your compute_laplacian_eigenmaps, but on an array (no file loading/saving)."""
    W = kneighbors_graph(images, n_neighbors=k, mode="connectivity", include_self=False)
    W = 0.5 * (W + W.T)
    _, vecs = np.linalg.eigh(csgraph.laplacian(W.toarray(), normed=True))
    return vecs[:, 1:3]


def standardise(z):
    """Centre and scale to unit RMS radius so the decoder sees unit-scale inputs.
    (Spectral coords are ~0.1; remove this call to match your original training.)"""
    z = z - z.mean(0)
    return z / np.sqrt((z ** 2).sum(1).mean())


def midpoints(z, mode):
    """Latent point halfway between z[m] and z[m+1] for every m (closed loop).
    'polar' interpolates radius and angle around the centroid, shortest arc."""
    a, b = z, np.roll(z, -1, axis=0)
    if mode == "linear":
        return 0.5 * (a + b)
    c = z.mean(0)
    ra, rb = a - c, b - c
    ta, tb = np.arctan2(ra[:, 1], ra[:, 0]), np.arctan2(rb[:, 1], rb[:, 0])
    dt = (tb - ta + np.pi) % (2 * np.pi) - np.pi
    r, t = 0.5 * (np.hypot(*ra.T) + np.hypot(*rb.T)), ta + 0.5 * dt
    return c + np.c_[r * np.cos(t), r * np.sin(t)]


def winding(z):
    """Times the ordered trajectory circles its centroid: +-1 = clean loop, 0/+-2 = folded."""
    c = z - z.mean(0)
    th = np.arctan2(c[:, 1], c[:, 0])
    return float(((np.roll(th, -1) - th + np.pi) % (2 * np.pi) - np.pi).sum() / (2 * np.pi))


# ---------------------------------------------------------------- non-learned baselines
def flow_midpoints(train_imgs):
    """Optical-flow warp halfway between each consecutive pair of training views."""
    n = len(train_imgs)
    im = train_imgs.reshape(n, 128, 128)
    rr, cc = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    out = []
    for m in range(n):
        a, b = im[m], im[(m + 1) % n]
        v, u = optical_flow_tvl1(a, b)                      # a(y) ~ b(y + flow)
        wa = warp(a, np.array([rr - 0.5 * v, cc - 0.5 * u]), order=1, mode="edge")
        wb = warp(b, np.array([rr + 0.5 * v, cc + 0.5 * u]), order=1, mode="edge")
        out.append((0.5 * (wa + wb)).ravel())
    return np.stack(out)


# ---------------------------------------------------------------- training / decoding
def train(model, inputs, target, lr=5e-3, epochs=500):
    """Full-batch Adam, L1 loss. `inputs` is z for a decoder, the images for an autoencoder."""
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=lr), nn.L1Loss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(model(inputs), target).backward()
        opt.step()
    model.eval()


def decode(fn, z):
    with torch.no_grad():
        out = fn(torch.tensor(z, dtype=torch.float32, device=device))
    return out.cpu().numpy().reshape(len(z), -1)


# ---------------------------------------------------------------- metrics
def score(pred, true):
    pred = np.clip(pred, 0, 1)
    l1 = np.abs(pred - true).mean()
    mse = np.maximum(((pred - true) ** 2).mean(1), 1e-10)
    psnr = (10 * np.log10(1.0 / mse)).mean()
    ssim = np.mean([structural_similarity(p.reshape(128, 128), t.reshape(128, 128), data_range=1.0)
                    for p, t in zip(pred, true)])
    return l1, psnr, ssim


# ---------------------------------------------------------------- the comparison
def heldout_comparison(object_id=1, epochs=500, seed=0):
    imgs = load_sorted(object_id)
    train_imgs, test_imgs = imgs[::2], imgs[1::2]      # test[m] lies between train[m] and train[m+1]
    x = torch.tensor(train_imgs, dtype=torch.float32, device=device)
    target = x.view(-1, 1, 128, 128)

    preds = {  # name -> (predicted held-out images, winding number of the latent or None)
        "pixel_lerp": (0.5 * (train_imgs + np.roll(train_imgs, -1, axis=0)), None),
        "optical_flow": (flow_midpoints(train_imgs), None),
    }

    # spectral coordinates -> CNN decoder
    torch.manual_seed(seed)
    z = standardise(spectral_coords(train_imgs))
    dec = SpectralCNNDecoder(latent_dim=2).to(device)
    train(dec, torch.tensor(z, dtype=torch.float32, device=device), target, epochs=epochs)
    for mode in ("linear", "polar"):
        preds[f"spectral/{mode}"] = (decode(dec, midpoints(z, mode)), winding(z))

    # autoencoders (plain and circular prior)
    for name, circ in (("ae_cnn", False), ("ae_circ", True)):
        torch.manual_seed(seed)
        ae = DeepCNNAutoencoder(circular=circ).to(device)
        train(ae, x, target, epochs=epochs)
        with torch.no_grad():
            z = ae.encode(x).cpu().numpy()
        for mode in ("linear", "polar"):
            preds[f"{name}/{mode}"] = (decode(ae.decode, midpoints(z, mode)), winding(z))

    return {k: (*score(p, test_imgs), w) for k, (p, w) in preds.items()}


if __name__ == "__main__":
    runs = {}
    for obj in range(1, 6):
        for name, row in heldout_comparison(obj, seed=0).items():
            runs.setdefault(name, []).append(row)
        print(f"object {obj} done", flush=True)

    print(f"\n{'method':<18}{'L1':>16}{'PSNR':>16}{'SSIM':>16}{'winding':>14}")
    for name, rows in runs.items():
        a = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
        mean, std = np.nanmean(a, 0), np.nanstd(a, 0)
        wind = "-" if np.isnan(mean[3]) else f"{mean[3]:+.2f}±{std[3]:.2f}"
        print(f"{name:<18}{mean[0]:>9.4f}±{std[0]:.4f}{mean[1]:>9.2f}±{std[1]:.2f}{mean[2]:>9.3f}±{std[2]:.3f}{wind:>14}")
