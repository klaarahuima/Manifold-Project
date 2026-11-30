import numpy as np
import pytest

from manifold.data import synthetic_object
from manifold.metrics import (angle_error, circular_error_deg, jump_ratio, loop_position, order_accuracy,
                              ring_edge_fraction, sharpness_ratio)
from manifold.spectral import NystromEigenmap, knn_graph, laplacian_eigenmap, seriation_coords


def circle(n=36, start=0.0, direction=1.0, scale=1.0):
    t = direction * 2 * np.pi * np.arange(n) / n + start
    return scale * np.c_[np.cos(t), np.sin(t)]


@pytest.mark.parametrize("start,direction", [(0.0, 1.0), (1.3, 1.0), (2.0, -1.0)])
def test_angle_error_ignores_rotation_and_direction(start, direction):
    err = angle_error(circle(start=start, direction=direction, scale=7.0) + 3.0)
    assert err["angle_err_mean"] < 1e-9 and err["angle_err_max"] < 1e-9


def test_angle_error_finds_a_misplaced_view():
    z = circle(36)
    z[5] = circle(36)[23]  # put view 5 where view 23 should be
    assert angle_error(z)["angle_err_max"] == pytest.approx(180.0, abs=15)


def test_order_accuracy():
    z = circle(20)
    assert order_accuracy(z) == 1.0
    z[[3, 12]] = z[[12, 3]]  # swap two views
    assert 0.7 < order_accuracy(z) < 1.0


def test_loop_position():
    z = circle(12)
    points = np.array([z[3], 0.5 * (z[3] + z[4]), 0.5 * (z[11] + z[0])])
    assert np.allclose(loop_position(z, points), [3.0, 3.5, 11.5])


def test_circular_error_wraps_around():
    assert np.allclose(circular_error_deg([355, 10, 180], [5, 350, 0]), [10, 20, 180])


def test_sharpness_ratio_detects_blur():
    rng = np.random.default_rng(0)
    img = rng.random((32, 32))
    blurred = 0.25 * (img + np.roll(img, 1, 0) + np.roll(img, 1, 1) + np.roll(img, (1, 1), (0, 1)))
    assert sharpness_ratio(img.ravel(), img.ravel(), 32) == pytest.approx(1.0)
    assert sharpness_ratio(blurred.ravel(), img.ravel(), 32) < 0.5


def test_jump_ratio_detects_a_jump():
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    smooth = np.c_[np.cos(t), np.sin(t)]
    jumpy = smooth.copy()
    jumpy[40:] = np.roll(jumpy[40:], 20, axis=0)
    assert jump_ratio(smooth) < 1.5
    assert jump_ratio(jumpy) > 5


def test_dense_views_give_a_perfect_ring():
    images, _ = synthetic_object(n_views=72)
    assert ring_edge_fraction(knn_graph(images, 4)) == 1.0
    coords, _ = laplacian_eigenmap(images, k=4)
    assert angle_error(coords)["angle_err_max"] < 2.0


def test_seriation_gives_the_true_angles_when_the_order_is_right():
    images, _ = synthetic_object(n_views=36)
    coords, _ = laplacian_eigenmap(images, k=4)
    s = seriation_coords(coords)
    assert np.allclose(np.hypot(*s.T), 1.0)
    assert angle_error(s)["angle_err_max"] < 1e-9


def test_nystrom_places_new_views():
    images, degrees = synthetic_object(n_views=72)
    train, test = images[::2], images[1::2]
    nystrom = NystromEigenmap(train, k=4)
    pos = loop_position(nystrom.coords, nystrom.transform(test))
    err = circular_error_deg(pos * 10.0, degrees[1::2])
    assert err.mean() < 5.0  # better than just picking the closest training view
