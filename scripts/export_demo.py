"""
Exports the images and numbers used by the web demo (app/index.html).
Models are trained the same way as in evaluate.py (every 2nd view, seed 0).

Saves to app/data/:
    obj{N}_real.webp       the 72 real photos in one image (9 x 8 grid)
    obj{N}_{method}.webp   360 generated frames, one per degree (20 x 18 grid)
    demo.json              latent coordinates, scores on the hidden photos and the benchmark results

    python scripts/export_demo.py                  (all 5 objects, takes a while on CPU)
    python scripts/export_demo.py --results-only   (only update the benchmark results)
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manifold.data import load_object, train_test_split_views
from manifold.interpolate import interpolate_many
from manifold.methods import METHODS, TrainConfig
from manifold.metrics import latent_stats, psnr, ssim

N_FRAMES = 360
SPRITE_COLS = 20
REAL_COLS = 9
DEMO_METHODS = ["ae_cnn", "spectral_cnn", "spectral_rank", "optical_flow"]


def save_sprite(frames, cols, path):
    """Puts all the frames into one grid image."""
    rows = int(np.ceil(len(frames) / cols))
    sheet = np.zeros((rows * 128, cols * 128), dtype=np.uint8)
    for i, frame in enumerate(frames):
        r, c = divmod(i, cols)
        sheet[r * 128:(r + 1) * 128, c * 128:(c + 1) * 128] = np.clip(frame.reshape(128, 128) * 255 + 0.5, 0, 255)
    Image.fromarray(sheet, mode="L").save(path, "WEBP", quality=82, method=6)


def rounded(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


def export_object(obj, stride, epochs, data_dir, out, threads):
    import torch
    torch.set_num_threads(threads)
    out = Path(out)

    images, _ = load_object(obj, data_dir)
    train_idx, test_idx = train_test_split_views(len(images), stride=stride)
    train = images[train_idx]
    positions = np.arange(N_FRAMES) * len(train) / N_FRAMES
    frames_per_view = N_FRAMES / len(images)  # 5 frames between two photos

    save_sprite(images, REAL_COLS, out / f"obj{obj}_real.webp")
    entry = {"real": f"data/obj{obj}_real.webp", "train_views": train_idx.tolist(),
             "heldout_views": test_idx.tolist(), "methods": {}}

    cfg = TrainConfig(epochs=epochs, seed=0, device="cpu", log_every=0)
    for name in DEMO_METHODS:
        print(f"object {obj} | {name}", flush=True)
        gen = METHODS[name](train, cfg)
        mode = "polar" if "polar" in gen.modes else gen.modes[0]
        frames = gen.generate(positions, mode)
        save_sprite(frames, SPRITE_COLS, out / f"obj{obj}_{name}.webp")

        # scores on the hidden photos
        heldout = {}
        for v in test_idx:
            k = int(round(v * frames_per_view))
            heldout[int(v)] = [round(psnr(frames[k], images[v]), 2), round(ssim(frames[k], images[v]), 3)]

        result = {"sprite": f"data/obj{obj}_{name}.webp", "interp": mode, "heldout": heldout,
                  "mean_psnr": round(float(np.mean([h[0] for h in heldout.values()])), 2),
                  "mean_ssim": round(float(np.mean([h[1] for h in heldout.values()])), 3)}
        if gen.coords is not None:
            stats = latent_stats(gen.coords)
            result["latent"] = {"train": rounded(gen.coords),
                                "sweep": rounded(interpolate_many(gen.coords, positions, mode)),
                                "stats": {k: round(v, 3) for k, v in stats.items()}}
        entry["methods"][name] = result
    return entry


def remove_nan(x):
    # json can't store NaN (the browser refuses to read it), so use null instead
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: remove_nan(v) for k, v in x.items()}
    if isinstance(x, list):
        return [remove_nan(v) for v in x]
    return x


def load_results(folders):
    """Reads the tables from the summary.json files made by evaluate.py."""
    results = {"tables": {}, "paired": [], "graph": []}
    for folder in folders:
        path = Path(folder) / "summary.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for gap, table in data["tables"].items():
            rows = []
            for r in table:
                row = {"method": r["method"], "interp": r["interp"], "n": r["n"]}
                for k, v in r.items():
                    if isinstance(v, dict):
                        row[k] = [round(v["mean"], 4), round(v["std"], 4)]
                rows.append(row)
            results["tables"][gap] = rows
        results["paired"] += data.get("paired", [])
        results["graph"] += data.get("graph", [])
        results.setdefault("config", data.get("config"))
    return results if results["tables"] else {}


def save_json(demo, path):
    path.write_text(json.dumps(remove_nan(demo), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="app/data")
    parser.add_argument("--results", nargs="+", default=["results/main", "results/gap_sweep"])
    parser.add_argument("--jobs", type=int, default=5, help="objects exported at the same time")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--results-only", action="store_true", help="only update the benchmark results")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.results_only:
        demo = json.loads((out / "demo.json").read_text(encoding="utf-8"))
        demo["results"] = load_results(args.results)
        save_json(demo, out / "demo.json")
        print("updated the results in demo.json")
        return

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {o: pool.submit(export_object, o, args.stride, args.epochs, args.data_dir, str(out), args.threads)
                   for o in args.objects}
        objects = {str(o): f.result() for o, f in futures.items()}

    demo = {
        "frames": N_FRAMES, "deg_per_frame": 360 / N_FRAMES, "stride": args.stride,
        "gap_deg": args.stride * 5, "epochs": args.epochs, "sprite_cols": SPRITE_COLS, "real_cols": REAL_COLS,
        "objects": objects, "results": load_results(args.results),
    }
    save_json(demo, out / "demo.json")
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e6
    print(f"saved demo data to {out}/ ({size:.1f} MB)")


if __name__ == "__main__":
    main()
