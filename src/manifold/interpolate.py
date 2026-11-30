import numpy as np


def interpolate_loop(z, position, mode="polar", center=None):
    """
    Latent point at a fractional position along a closed loop of points.
    Position 2.5 is halfway between z[2] and z[3], and it wraps around.
    'linear' cuts straight across, 'polar' follows the arc around the centre.
    """
    n = len(z)
    lower = int(np.floor(position))
    w = position - lower
    a, b = z[lower % n], z[(lower + 1) % n]

    if mode == "linear":
        return (1.0 - w) * a + w * b
    if mode != "polar":
        raise ValueError(f"unknown mode '{mode}'")

    c = z.mean(axis=0) if center is None else np.asarray(center)
    ra, rb = a - c, b - c
    r_a, r_b = np.hypot(*ra), np.hypot(*rb)
    theta_a, theta_b = np.arctan2(ra[1], ra[0]), np.arctan2(rb[1], rb[0])

    # take the shorter way around the circle
    d_theta = (theta_b - theta_a + np.pi) % (2 * np.pi) - np.pi
    r = (1.0 - w) * r_a + w * r_b
    theta = theta_a + w * d_theta
    return c + np.array([r * np.cos(theta), r * np.sin(theta)])


def interpolate_many(z, positions, mode="polar"):
    center = z.mean(axis=0)
    return np.stack([interpolate_loop(z, p, mode, center) for p in positions])
