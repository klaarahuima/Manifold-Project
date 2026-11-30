import numpy as np

from manifold.data import synthetic_object
from manifold.flow import FlowGenerator


def blob(cx, cy, size=64, sigma=6.0):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).ravel()


def test_flow_follows_a_moving_blob():
    # blob moves 8 pixels to the right, so halfway it should be 4 pixels along
    a, b, middle = blob(24, 32), blob(32, 32), blob(28, 32)
    gen = FlowGenerator("flow", np.stack([a, b]), size=64)
    pred = gen.generate([0.5])[0]
    crossfade = 0.5 * (a + b)
    assert np.abs(pred - middle).mean() < 0.4 * np.abs(crossfade - middle).mean()


def test_whole_positions_give_the_training_images():
    images, _ = synthetic_object(n_views=6, size=32)
    gen = FlowGenerator("flow", images, size=32)
    out = gen.generate([0.0, 3.0, 6.0])
    assert np.allclose(out[0], images[0]) and np.allclose(out[1], images[3])
    assert np.allclose(out[2], images[0])  # 6 wraps around to 0


def test_flow_beats_crossfade_on_rotating_object():
    images, _ = synthetic_object(n_views=72, size=64)
    train, test = images[::2], images[1::2]
    pred = FlowGenerator("flow", train, size=64).generate(np.arange(36) + 0.5)
    crossfade = 0.5 * (train + np.roll(train, -1, axis=0))
    assert np.abs(pred - test).mean() < np.abs(crossfade - test).mean()
