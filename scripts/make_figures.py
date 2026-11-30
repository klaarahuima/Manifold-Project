"""
Makes the figures in the README.

    python scripts/make_figures.py gap_sweep              (uses the saved results, no training)
    python scripts/make_figures.py embedding --object 3   (trains an autoencoder on all 72 views)
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manifold.data import load_object
from manifold.methods import METHODS, TrainConfig
from manifold.metrics import latent_stats
from manifold.spectral import laplacian_eigenmap

COLORS = {"spectral_cnn": "#2a78d6", "ae_cnn": "#1baf7a", "optical_flow": "#eda100"}
GREY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"
LABELS = {"optical_flow": "optical flow", "ae_cnn": "autoencoder", "spectral_cnn": "spectral",
          "oracle_cnn": "oracle angle"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.8, "font.size": 10,
})


def load_results(results_dirs):
    """Reads the PSNR of each method at each gap, and how well the spectral method keeps the order."""
    psnr, order = {}, {}
    for folder in results_dirs:
        path = Path(folder) / "summary.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for gap, table in data["tables"].items():
            for row in table:
                m = row["method"]
                # use polar interpolation for the latent methods
                has_polar = any(r["method"] == m and r["interp"] == "polar" for r in table)
                if has_polar and row["interp"] != "polar":
                    continue
                psnr.setdefault(m, {})[float(gap)] = row["psnr"]["mean"]
                if m == "spectral_cnn" and "order_acc" in row:
                    order[float(gap)] = row["order_acc"]["mean"]
    return psnr, order


def gap_sweep_figure(results_dirs, out):
    psnr, order = load_results(results_dirs)
    if not psnr:
        print("no results found, run evaluate.py first")
        return

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})

    # left: PSNR on the hidden photos for each gap
    shown = ["oracle_cnn", "optical_flow", "ae_cnn", "spectral_cnn"]

    # move the labels at the end of the lines apart so they don't overlap
    ends = sorted((psnr[m][max(psnr[m])], m) for m in shown if m in psnr)
    label_y, last = {}, None
    for y, m in ends:
        last = y if last is None else max(y, last + 0.55)
        label_y[m] = last

    for m in shown:
        if m not in psnr:
            continue
        gaps = sorted(psnr[m])
        values = [psnr[m][g] for g in gaps]
        if m == "oracle_cnn":
            ax.plot(gaps, values, color=GREY, ls="--", lw=1.5, marker="o", ms=5, markeredgecolor="white")
        else:
            ax.plot(gaps, values, color=COLORS[m], lw=2, marker="o", ms=5, markeredgecolor="white")
        ax.annotate(LABELS[m], (gaps[-1], values[-1]), xytext=(gaps[-1] + 1.2, label_y[m]), textcoords="data",
                    va="center", color=MUTED if m == "oracle_cnn" else INK, fontsize=9)

    all_gaps = sorted({g for v in psnr.values() for g in v})
    ax.set_xticks(all_gaps, [f"{g:g}°" for g in all_gaps])
    ax.set_xlim(min(all_gaps) - 1, max(all_gaps) + 9)
    ax.set_xlabel("Angle between training views")
    ax.set_ylabel("Held-out PSNR (dB)")
    ax.set_title("Accuracy on hidden photos (mean of 5 objects)", loc="left")

    # right: how much of the viewing order the spectral embedding gets right
    gaps = sorted(order)
    ax2.bar(range(len(gaps)), [100 * order[g] for g in gaps], width=0.6, color=COLORS["spectral_cnn"])
    for i, g in enumerate(gaps):
        ax2.text(i, 100 * order[g] + 1.5, f"{100 * order[g]:.0f}%", ha="center", color=INK, fontsize=9)
    ax2.set_xticks(range(len(gaps)), [f"{g:g}°" for g in gaps])
    ax2.set_ylim(0, 110)
    ax2.set_xlabel("Angle between training views")
    ax2.set_ylabel("Viewing order recovered (%)")
    ax2.set_title("Spectral: correct neighbours", loc="left")
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(out / "gap_sweep.png", dpi=180)
    plt.close(fig)


def embedding_figure(images, obj, cfg, out, cache_dir=Path("results/cache")):
    """Spectral embedding next to the autoencoder latent space for all views of one object."""
    n = len(images)
    degrees = np.arange(n) * 360.0 / n
    cmap, norm = plt.get_cmap("twilight"), Normalize(0, 360)  # cyclic colour map, 0 and 360 look the same

    spectral, _ = laplacian_eigenmap(images, k=cfg.knn)

    # training the autoencoder takes a while, so the result is saved
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"ae_cnn_all_views_obj{obj}_seed{cfg.seed}_ep{cfg.epochs}.npz"
    if cache.exists():
        autoencoder = np.load(cache)["coords"]
    else:
        print(f"training the autoencoder on all {n} views of object {obj}")
        autoencoder = METHODS["ae_cnn"](images, cfg).coords
        np.savez(cache, coords=autoencoder)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    panels = [(axes[0], spectral, "Spectral embedding (eigenvectors 2 and 3)"),
              (axes[1], autoencoder, "Autoencoder latent (2-D bottleneck)")]
    for ax, z, title in panels:
        stats = latent_stats(z)
        ax.plot(*np.vstack([z, z[:1]]).T, color="#c9c8c3", lw=1, zorder=1)
        ax.scatter(z[:, 0], z[:, 1], c=cmap(norm(degrees)), s=46, edgecolor="#6b6a66", linewidth=0.5, zorder=2)
        ax.set_title(f"{title}\nviewing order recovered: {100 * stats['order_acc']:.0f}% · "
                     f"winding {stats['winding']:+.0f}", loc="left")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)

    # small pictures of the object at 0, 90, 180 and 270 degrees outside the circle
    ax = axes[0]
    centre = spectral.mean(0)
    radius = np.hypot(*(spectral - centre).T).mean()
    for d in (0, 90, 180, 270):
        i = int(round(d / (360.0 / n)))
        point = spectral[i]
        direction = (point - centre) / np.linalg.norm(point - centre)
        thumbnail = OffsetImage(images[i].reshape(128, 128), cmap="gray", zoom=0.42, norm=Normalize(0, 1))
        box = AnnotationBbox(thumbnail, point, xybox=tuple(centre + direction * radius * 1.75), xycoords="data",
                             boxcoords="data", frameon=True, bboxprops=dict(edgecolor=cmap(norm(d)), linewidth=2.5),
                             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8), zorder=3)
        ax.add_artist(box)
        ax.text(*(centre + direction * radius * 1.2), f"{d}°", ha="center", va="center", color=INK, fontsize=9,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.set_xlim(centre[0] - 2.2 * radius, centre[0] + 2.2 * radius)
    ax.set_ylim(centre[1] - 2.2 * radius, centre[1] + 2.2 * radius)

    bar = fig.colorbar(ScalarMappable(norm, cmap), ax=axes, orientation="horizontal", fraction=0.04, pad=0.04,
                       aspect=50, ticks=[0, 90, 180, 270, 360])
    bar.set_label("Turntable angle (degrees) · cyclic colour map: 0° and 360° share a colour", color=MUTED)
    bar.outline.set_visible(False)
    fig.suptitle(f"The same {n} photos of object {obj}, embedded in 2-D. Grey line joins neighbouring angles.",
                 x=0.06, y=1.04, ha="left", color=INK, fontsize=12)
    fig.savefig(out / f"embedding_obj{obj}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=["gap_sweep", "embedding"])
    parser.add_argument("--object", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results", nargs="+", default=["results/main", "results/gap_sweep"])
    parser.add_argument("--out", default="assets")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.figure == "gap_sweep":
        gap_sweep_figure(args.results, out)
    else:
        images, _ = load_object(args.object, args.data_dir)
        cfg = TrainConfig(epochs=args.epochs, log_every=100)
        embedding_figure(images, args.object, cfg, out)
    print(f"saved figure to {out}/")


if __name__ == "__main__":
    main()
