import numpy as np
import pytest

from manifold.interpolate import interpolate_loop, interpolate_many


def ring(n=12, r=2.0, center=(0.0, 0.0)):
    t = 2 * np.pi * np.arange(n) / n
    return np.c_[center[0] + r * np.cos(t), center[1] + r * np.sin(t)]


@pytest.mark.parametrize("mode", ["linear", "polar"])
def test_whole_positions_return_the_points(mode):
    z = ring()
    assert np.allclose(interpolate_loop(z, 3.0, mode), z[3])
    assert np.allclose(interpolate_loop(z, 3.999999999, mode), z[4], atol=1e-6)


@pytest.mark.parametrize("mode", ["linear", "polar"])
def test_wraps_around(mode):
    z = ring(12)
    mid = interpolate_loop(z, 11.5, mode)
    # halfway between the last and first point is at -15 degrees
    assert np.arctan2(mid[1], mid[0]) == pytest.approx(-np.pi / 12, abs=0.05)
    assert np.allclose(interpolate_loop(z, 12.0, mode), z[0])
    assert np.allclose(interpolate_loop(z, 12.5, mode), interpolate_loop(z, 0.5, mode))


def test_polar_stays_on_the_circle():
    z = ring(8, r=1.0)
    assert np.hypot(*interpolate_loop(z, 2.5, "polar")) == pytest.approx(1.0)
    assert np.hypot(*interpolate_loop(z, 2.5, "linear")) < 1.0


def test_polar_takes_the_short_way_around():
    # points at +170 and -170 degrees, the midpoint should be at 180 not 0
    a, b = np.deg2rad(170), np.deg2rad(-170)
    z = np.array([[np.cos(a), np.sin(a)], [np.cos(b), np.sin(b)], [0.0, 3.0], [0.0, -3.0]])
    mid = interpolate_loop(z, 0.5, "polar", center=np.zeros(2))
    assert mid[0] < -0.9


def test_polar_uses_the_centre_of_the_points():
    z = ring(8, r=1.0, center=(50.0, -20.0))
    mid = interpolate_loop(z, 2.5, "polar")
    assert np.hypot(mid[0] - 50.0, mid[1] + 20.0) == pytest.approx(1.0)


def test_unknown_mode():
    with pytest.raises(ValueError):
        interpolate_loop(ring(), 0.5, "cubic")


def test_interpolate_many_shape():
    assert interpolate_many(ring(), np.arange(0, 12, 0.5)).shape == (24, 2)
