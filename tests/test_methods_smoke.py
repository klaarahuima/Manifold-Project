# quick checks that every method runs (2 epochs on a small synthetic object)
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from manifold.data import synthetic_object
from manifold.methods import DETERMINISTIC, METHODS, TrainConfig

EPOCHS = 2


def config():
    return TrainConfig(epochs=EPOCHS, device="cpu", log_every=0)


@pytest.fixture(scope="module")
def images():
    return synthetic_object(n_views=12)[0]


@pytest.mark.parametrize("name", list(METHODS))
def test_every_method_generates_valid_images(name, images):
    gen = METHODS[name](images, config())
    out = gen.generate([0.0, 2.5, 11.5], gen.modes[-1])  # 11.5 wraps around to the start
    assert out.shape == (3, 128 * 128)
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0
    if name in DETERMINISTIC:
        assert gen.history == []
    else:
        assert len(gen.history) == EPOCHS and all(np.isfinite(gen.history))


def test_circular_autoencoder_latent_is_on_unit_circle(images):
    gen = METHODS["ae_circ"](images, config())
    assert np.allclose(np.linalg.norm(gen.coords, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("name", [n for n in METHODS if n not in DETERMINISTIC and n != "oracle_cnn"])
def test_latent_methods_can_embed_new_images(name, images):
    gen = METHODS[name](images, config())
    z = gen.embed(images[:3])
    assert z.shape == (3, 2) and gen.pose_coords.shape == (len(images), 2)


def test_nearest_copies_training_views():
    gen = METHODS["nearest"](synthetic_object(n_views=6, size=128)[0], TrainConfig())
    out = gen.generate([0.0, 0.4, 0.5, 5.7])
    assert np.allclose(out[0], gen.images[0]) and np.allclose(out[1], gen.images[0])
    assert np.allclose(out[2], gen.images[1]) and np.allclose(out[3], gen.images[0])


def test_evaluate_script_runs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts" / "evaluate.py"), "--synthetic", "--epochs", "2", "--objects", "1",
           "--seeds", "0", "--methods", "nearest", "pixel_lerp", "spectral_cnn", "spectral_rank", "ae_cnn",
           "oracle_cnn", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True, capture_output=True, cwd=root)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "spectral_rank" in summary and "Pose error" in summary
    assert (tmp_path / "per_view.csv").exists() and (tmp_path / "summary.json").exists()
