"""
Held-out evaluation of all the methods.

Each method is trained on every stride-th view (stride 2 = training views 10 degrees
apart) and has to generate the views in between, which are compared with the real
photos. The spectral graph is also built from the training views only.

Saves metrics.csv, per_view.csv, summary.md and summary.json to --out.

    python scripts/evaluate.py --jobs 8 --threads 1 --out results/main
    python scripts/evaluate.py --strides 3 4 6 --seeds 0 --out results/gap_sweep
    python scripts/evaluate.py --synthetic --epochs 20 --seeds 0    (quick test)
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manifold.data import load_object, synthetic_object, train_test_split_views
from manifold.methods import DETERMINISTIC, METHODS, TrainConfig, frame_positions, resolve_device
from manifold.metrics import (circular_error_deg, jump_ratio, l1, latent_stats, loop_position, psnr,
                              ring_edge_fraction, sharpness_ratio, ssim)
from manifold.spectral import knn_graph

# pairs of methods to compare view by view
PAIRS = [
    ("spectral_cnn", "ae_cnn"),
    ("spectral_rank", "spectral_cnn"),
    ("oracle_cnn", "spectral_rank"),
    ("optical_flow", "spectral_rank"),
    ("optical_flow", "oracle_cnn"),
]

# metrics saved to summary.json
SUMMARY_KEYS = ["psnr", "ssim", "l1", "sharpness", "train_l1", "jump", "pose_err", "angle_err_mean",
                "angle_err_max", "spacing_cv", "radius_cv", "winding", "order_acc", "ring_edges"]


def set_threads(threads):
    import torch
    torch.set_num_threads(threads)


def run_job(obj, seed, stride, methods, first_seed, cfg_kwargs, data_dir, synthetic):
    """Trains and scores the given methods for one object, seed and stride."""
    cfg = TrainConfig(seed=seed, **cfg_kwargs)
    if synthetic:
        images, degrees = synthetic_object(seed=obj)
    else:
        images, degrees = load_object(obj, data_dir)
    degrees = np.asarray(degrees, dtype=float)

    train_idx, test_idx = train_test_split_views(len(images), stride=stride)
    train, test = images[train_idx], images[test_idx]
    positions = test_idx / stride  # where the held-out views are on the training loop
    deg_per_position = 360.0 / len(train)
    gap = stride * (360.0 / len(images))
    ring_edges = ring_edge_fraction(knn_graph(train, cfg.knn))

    rows, view_rows, histories = [], [], {}
    for name in methods:
        # deterministic methods give the same result for every seed
        if name in DETERMINISTIC and not first_seed:
            continue
        start = time.time()
        gen = METHODS[name](train, cfg)
        key = dict(object=obj, seed=seed, gap=gap, method=name)
        if gen.history:
            histories[f"object{obj}/seed{seed}/gap{gap:g}/{name}"] = {"loss": gen.loss_name, "values": gen.history}

        extra = {}
        if gen.coords is not None:
            extra.update(latent_stats(gen.coords))
        if name.startswith("spectral"):
            extra["ring_edges"] = ring_edges

        # pose estimation: place each held-out photo on the latent loop and read off its angle
        if getattr(gen, "embed", None) is not None:
            pos = loop_position(gen.pose_coords, gen.embed(test))
            extra["pose_err"] = float(circular_error_deg(pos * deg_per_position, degrees[test_idx]).mean())
        elif name == "nearest":
            # baseline: angle of the closest training photo
            dist = ((test[:, None, :] - train[None, :, :]) ** 2).sum(-1)
            closest = degrees[train_idx][dist.argmin(1)]
            extra["pose_err"] = float(circular_error_deg(closest, degrees[test_idx]).mean())

        for mode in gen.modes:
            pred = gen.generate(positions, mode)
            per_view = []
            for v, p, t in zip(test_idx, pred, test):
                per_view.append(dict(**key, interp=mode, view=int(v), degrees=float(degrees[v]),
                                     l1=l1(p, t), psnr=psnr(p, t), ssim=ssim(p, t),
                                     sharpness=sharpness_ratio(p, t)))
            view_rows += per_view

            # how well it reproduces the training views, and how smooth a full rotation is
            fit = gen.generate(np.arange(len(train), dtype=float), mode)
            sweep = gen.generate(frame_positions(len(train)), mode)

            row = {**key, "interp": mode}
            for m in ["l1", "psnr", "ssim", "sharpness"]:
                row[m] = float(np.mean([r[m] for r in per_view]))
            row["train_l1"] = float(np.mean(np.abs(fit - train)))
            row["jump"] = jump_ratio(sweep)
            row.update(extra)
            row["seconds"] = round(time.time() - start, 1)
            rows.append(row)
    return rows, view_rows, histories


def finite(values):
    return [v for v in values if v is not None and np.isfinite(v)]


def mean_std(values, fmt):
    values = finite(values)
    if not values:
        return "-"
    return f"{np.mean(values):{fmt}} ± {np.std(values):{fmt}}"


def main_interp(method, rows):
    """Polar interpolation for latent methods, otherwise whatever the method has."""
    modes = {r["interp"] for r in rows if r["method"] == method}
    return "polar" if "polar" in modes else sorted(modes)[0]


def paired(view_rows, a, b, gap, metric="psnr", n_boot=10000, seed=0):
    """
    Difference between methods a and b on the same held-out views. The confidence
    interval is a bootstrap over objects, since views of one object aren't independent.
    """
    def per_view_scores(method):
        mode = main_interp(method, view_rows)
        scores = defaultdict(list)
        for r in view_rows:
            if r["method"] == method and r["interp"] == mode and r["gap"] == gap:
                scores[(r["object"], r["view"])].append(r[metric])
        return {k: np.mean(v) for k, v in scores.items()}  # average over seeds

    scores_a, scores_b = per_view_scores(a), per_view_scores(b)
    keys = sorted(set(scores_a) & set(scores_b))
    if not keys:
        return None

    diff = np.array([scores_a[k] - scores_b[k] for k in keys])
    objects = np.array([k[0] for k in keys])
    unique_objects = np.unique(objects)
    per_object = np.array([diff[objects == o].mean() for o in unique_objects])

    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(unique_objects), size=(n_boot, len(unique_objects)))
    boots = per_object[samples].mean(1)
    low, high = np.percentile(boots, [2.5, 97.5])

    return {"a": a, "b": b, "gap": gap, "metric": metric, "mean_diff": float(per_object.mean()),
            "ci_low": float(low), "ci_high": float(high), "win_rate": float(np.mean(diff > 0)),
            "n_objects": int(len(unique_objects)), "n_views": int(len(keys))}


def summarise(rows, view_rows, args):
    """Builds the markdown summary and the json used by the figures and the demo."""
    gaps = sorted({r["gap"] for r in rows})
    methods = list(dict.fromkeys(r["method"] for r in rows))
    data = {"config": vars(args), "gaps": gaps, "tables": {}, "paired": [], "graph": []}
    lines = [f"Held-out evaluation: objects {args.objects}, seeds {args.seeds}, {args.epochs} epochs. "
             "Mean ± std over objects × seeds.", ""]

    for gap in gaps:
        gap_rows = [r for r in rows if r["gap"] == gap]
        n_test = len({(r["object"], r["view"]) for r in view_rows if r["gap"] == gap}) // max(1, len(args.objects))

        # image quality table
        lines += [f"### Gap {gap:g}° between training views ({n_test} held-out views per object)", "",
                  "| Method | Interp. | PSNR (dB) ↑ | SSIM ↑ | L1 ↓ | Sharpness (→1) | Train L1 | Jump ratio ↓ |",
                  "|---|---|---|---|---|---|---|---|"]
        groups = defaultdict(list)
        for r in gap_rows:
            groups[(r["method"], r["interp"])].append(r)

        table = []
        for (m, mode), group in groups.items():
            col = lambda k: [r.get(k) for r in group]
            lines.append(f"| {m} | {mode} | {mean_std(col('psnr'), '.2f')} | {mean_std(col('ssim'), '.3f')} | "
                         f"{mean_std(col('l1'), '.4f')} | {mean_std(col('sharpness'), '.2f')} | "
                         f"{mean_std(col('train_l1'), '.4f')} | {mean_std(col('jump'), '.1f')} |")
            entry = {"method": m, "interp": mode, "n": len(group)}
            for k in SUMMARY_KEYS:
                if any(r.get(k) is not None for r in group):
                    values = finite(col(k)) or [np.nan]
                    entry[k] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
            table.append(entry)
        data["tables"][f"{gap:g}"] = table

        # latent space and pose table
        lines += ["", "| Method | Pose error (°) ↓ | Angle error mean / max (°) ↓ | Order acc. ↑ | Spacing CV ↓ | Winding |",
                  "|---|---|---|---|---|---|"]
        for m in methods:
            group = [r for r in gap_rows if r["method"] == m and r["interp"] == main_interp(m, rows)]
            if not any("pose_err" in r or "winding" in r for r in group):
                continue
            col = lambda k: [r.get(k) for r in group if k in r]
            lines.append(f"| {m} | {mean_std(col('pose_err'), '.1f')} | {mean_std(col('angle_err_mean'), '.1f')} / "
                         f"{mean_std(col('angle_err_max'), '.0f')} | {mean_std(col('order_acc'), '.2f')} | "
                         f"{mean_std(col('spacing_cv'), '.2f')} | {mean_std(col('winding'), '+.2f')} |")
        lines.append("")

        # paired comparisons
        comparisons = []
        for a, b in PAIRS:
            if a in methods and b in methods:
                result = paired(view_rows, a, b, gap)
                if result:
                    comparisons.append(result)
        if comparisons:
            lines += ["| Comparison (PSNR) | Δ dB | 95% CI (objects bootstrap) | Views won |", "|---|---|---|---|"]
            for c in comparisons:
                lines.append(f"| {c['a']} − {c['b']} | {c['mean_diff']:+.2f} | "
                             f"[{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | {100 * c['win_rate']:.0f}% |")
            lines.append("")
        data["paired"] += comparisons

    # how good the spectral graph is for each object
    spectral = [r for r in rows if r["method"] == "spectral_cnn" and r["interp"] == "polar"]
    if spectral:
        lines += ["### Spectral graph quality per object", "",
                  "| Gap | " + " | ".join(f"obj {o}" for o in args.objects) + " |",
                  "|---|" + "---|" * len(args.objects)]
        for gap in gaps:
            cells = []
            for o in args.objects:
                match = [r for r in spectral if r["gap"] == gap and r["object"] == o]
                if not match:
                    cells.append("-")
                    continue
                r = match[0]
                cells.append(f"{100 * r['ring_edges']:.0f}% ring, wind {r['winding']:+.0f}, max err {r['angle_err_max']:.0f}°")
                data["graph"].append({"gap": gap, "object": o, "ring_edges": r["ring_edges"], "winding": r["winding"],
                                      "angle_err_mean": r["angle_err_mean"], "angle_err_max": r["angle_err_max"],
                                      "order_acc": r["order_acc"]})
            lines.append(f"| {gap:g}° | " + " | ".join(cells) + " |")
        lines.append("")

    lines += [
        "Latent methods are summarised with polar interpolation (both modes are in metrics.csv).",
        "nearest, pixel_lerp and optical_flow run once per object. ae_circ has radius CV = 0 by construction.",
        "oracle_cnn is given the true angle, so it is an upper bound rather than a competitor.",
    ]
    return "\n".join(lines), data


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    def convert(key, value):
        if key in ("method", "interp"):
            return value
        x = float(value)
        return int(x) if key in ("object", "seed", "view") else x

    with open(path, newline="") as f:
        return [{k: convert(k, v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--strides", type=int, nargs="+", default=[2], help="2 = 10 degrees, 3 = 15, 4 = 20, 6 = 30")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1, help="number of processes")
    parser.add_argument("--threads", type=int, default=4, help="torch threads per process")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out", default="results")
    parser.add_argument("--summarise-only", action="store_true", help="only rebuild the summary from the csv files")
    args = parser.parse_args()

    # the windows console can't print some of the symbols in the tables
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.summarise_only:
        rows = read_csv(out / "metrics.csv")
        view_rows = read_csv(out / "per_view.csv")
    else:
        print(f"device: {resolve_device(args.device)}")
        cfg_kwargs = dict(epochs=args.epochs, device=args.device, log_every=0)

        # one job per method, the slow CNN ones first so the processes stay busy
        slow = [m for m in args.methods if m.endswith("cnn") or m in ("ae_circ", "spectral_rank")]
        order = slow + [m for m in args.methods if m not in slow]
        jobs = []
        for m in order:
            for stride in args.strides:
                for o in args.objects:
                    for s in args.seeds:
                        if m in DETERMINISTIC and s != args.seeds[0]:
                            continue
                        jobs.append((o, s, stride, [m], s == args.seeds[0], cfg_kwargs, args.data_dir, args.synthetic))

        rows, view_rows, histories = [], [], {}
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=set_threads, initargs=(args.threads,)) as pool:
            futures = {pool.submit(run_job, *job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                r, v, h = future.result()
                rows += r
                view_rows += v
                histories.update(h)
                o, s, stride, m = futures[future][:4]
                print(f"[{i}/{len(jobs)}] {m[0]} | object {o} | seed {s} | stride {stride} done", flush=True)

        rows.sort(key=lambda r: (r["gap"], r["object"], r["seed"], list(METHODS).index(r["method"])))
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "per_view.csv", view_rows)
        (out / "loss_history.json").write_text(json.dumps(histories))

    summary, data = summarise(rows, view_rows, args)
    (out / "summary.md").write_text(summary + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
