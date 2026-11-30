import numpy as np

from manifold.data import synthetic_object
from manifold.metrics import circle_stats
from manifold.spectral import laplacian_eigenmap


def test_rotating_object_gives_a_circle():
    images, _ = synthetic_object(n_views=72)
    coords, eigenvalues = laplacian_eigenmap(images, k=4)
    stats = circle_stats(coords)
    assert coords.shape == (72, 2)
    assert stats["radius_cv"] < 0.15
    assert abs(abs(stats["winding"]) - 1.0) < 1e-6  # goes around once
    assert stats["spacing_cv"] < 0.3
    # the 2nd and 3rd eigenvalues are almost equal, then there is a gap
    assert eigenvalues[2] - eigenvalues[1] < 0.2 * (eigenvalues[3] - eigenvalues[2])


def test_circle_with_half_the_views():
    images, _ = synthetic_object(n_views=72)
    coords, _ = laplacian_eigenmap(images[::2], k=4)
    assert abs(abs(circle_stats(coords)["winding"]) - 1.0) < 1e-6


def test_circle_stats():
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = np.c_[np.cos(t), np.sin(t)]
    squashed = np.c_[3 * np.cos(t), 0.2 * np.sin(t)]
    assert circle_stats(circle)["radius_cv"] < 1e-9
    assert circle_stats(squashed)["radius_cv"] > 0.3
    assert circle_stats(circle[:, ::-1].copy())["winding"] < 0  # other direction
