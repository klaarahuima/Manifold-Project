import re
from pathlib import Path

import numpy as np
from PIL import Image

IMG_SIZE = 128
N_VIEWS = 72
DEG_PER_VIEW = 5  # COIL-20 has one photo every 5 degrees

FILE_PATTERN = re.compile(r"obj(\d+)__(\d+)\.png$")


def load_object(object_id=1, data_dir="data"):
    """
    Loads the 72 views of one object as (72, 16384) vectors in the 0-1 range,
    sorted by rotation angle. Also returns the angle of each view in degrees.
    """
    found = []
    for path in Path(data_dir).glob(f"obj{object_id}__*.png"):
        match = FILE_PATTERN.search(path.name)
        if match and int(match.group(1)) == object_id:
            found.append((int(match.group(2)), path))

    if not found:
        raise FileNotFoundError(f"No images for object {object_id} in '{data_dir}'. "
                                "Run scripts/download_data.py first.")

    # sort by the view number, not the file name (obj1__10 would come before obj1__2)
    found.sort(key=lambda item: item[0])

    images = []
    for _, path in found:
        # gray scale, resized to 128 x 128
        img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS)
        images.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)

    degrees = np.array([index for index, _ in found]) * DEG_PER_VIEW
    return np.stack(images), degrees


def synthetic_object(n_views=N_VIEWS, size=IMG_SIZE, seed=0):
    """
    Two blurry blobs rotating around the centre. Used in the tests so they
    don't need the real data.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    centre = (size - 1) / 2
    phase = rng.uniform(0, 2 * np.pi)

    images = []
    for i in range(n_views):
        angle = 2 * np.pi * i / n_views + phase
        img = np.zeros((size, size), dtype=np.float32)
        for radius, offset, sigma, brightness in [(0.30, 0.0, 0.10, 1.0), (0.18, 2.1, 0.06, 0.7)]:
            cx = centre + radius * size * np.cos(angle + offset)
            cy = centre + radius * size * np.sin(angle + offset)
            img += brightness * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (sigma * size) ** 2))
        images.append(np.clip(img, 0, 1).ravel())

    degrees = np.arange(n_views) * (360 / n_views)
    return np.stack(images).astype(np.float32), degrees


def train_test_split_views(n_views, stride=2):
    """
    Every stride-th view is used for training, the rest are held out.
    With stride 2 each held-out view sits halfway between two training views.
    """
    index = np.arange(n_views)
    return index[index % stride == 0], index[index % stride != 0]
