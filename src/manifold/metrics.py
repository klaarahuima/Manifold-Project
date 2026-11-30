import numpy as np
from skimage.metrics import structural_similarity


# image quality

def l1(a, b):
    return float(np.mean(np.abs(a - b)))


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def ssim(a, b, size=128):
    return float(structural_similarity(a.reshape(size, size), b.reshape(size, size), data_range=1.0))


def gradient_energy(img):
    gy, gx = np.gradient(img)
    return float(np.mean(gx ** 2 + gy ** 2))


def sharpness_ratio(pred, true, size=128):
    """
    Edge strength of the prediction compared to the real image.
    1 = as sharp as the photo, below 1 = blurrier. PSNR doesn't punish blur much,
    so this is reported next to it.
    """
    t = gradient_energy(true.reshape(size, size))
    return float("nan") if t == 0 else gradient_energy(pred.reshape(size, size)) / t


def jump_ratio(frames):
    """
    Largest change between two consecutive frames divided by the average change.
    A smooth rotation gives a value close to 1, a sudden jump gives a big value.
    """
    steps = np.abs(np.roll(frames, -1, axis=0) - frames).mean(axis=1)
    mean = float(steps.mean())
    return float("nan") if mean == 0 else float(steps.max() / mean)


# latent space

def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circle_stats(z):
    """
    How circle-like the latent points are (points in viewing order).
    radius_cv: 0 for a perfect circle
    spacing_cv: 0 when the points are evenly spaced
    winding: how many times the path goes around the centre (+-1 for a clean loop)
    """
    c = z - z.mean(axis=0)
    r = np.hypot(c[:, 0], c[:, 1])
    theta = np.arctan2(c[:, 1], c[:, 0])
    step = wrap_angle(np.roll(theta, -1) - theta)
    return {
        "radius_cv": float(r.std() / r.mean()),
        "spacing_cv": float(np.abs(step).std() / np.abs(step).mean()),
        "winding": float(step.sum() / (2 * np.pi)),
    }


def angle_error(z, true_deg=None):
    """
    Difference between the angle of each latent point (around the centre) and
    the true turntable angle, in degrees. The latent circle can start anywhere
    and go either way, so the best offset and direction are fitted first.
    """
    n = len(z)
    if true_deg is None:
        true_deg = np.arange(n) * 360.0 / n
    true = np.deg2rad(np.asarray(true_deg, dtype=float))

    c = z - z.mean(axis=0)
    theta = np.arctan2(c[:, 1], c[:, 0])

    best = None
    for direction in (1.0, -1.0):
        diff = direction * theta - true
        offset = np.angle(np.exp(1j * diff).mean())  # circular mean
        err = np.abs(wrap_angle(diff - offset))
        if best is None or err.mean() < best.mean():
            best = err
    return {"angle_err_mean": float(np.degrees(best.mean())), "angle_err_max": float(np.degrees(best.max()))}


def order_accuracy(z):
    """
    Sorts the latent points by angle and checks how often two points next to
    each other are also next to each other on the turntable. 1 = perfect order.
    """
    n = len(z)
    c = z - z.mean(axis=0)
    order = np.argsort(np.arctan2(c[:, 1], c[:, 0]))
    gap = np.abs(order - np.roll(order, -1))
    return float(np.mean(np.minimum(gap, n - gap) == 1))


def latent_stats(z):
    return {**circle_stats(z), **angle_error(z), "order_acc": order_accuracy(z)}


def ring_edge_fraction(W, max_step=2):
    """
    Fraction of graph edges that connect views close to each other on the
    turntable. 1 = perfect ring, lower = some views linked to the wrong ones.
    """
    n = W.shape[0]
    W = W.tocoo()
    d = np.abs(W.row - W.col)
    return float(np.mean(np.minimum(d, n - d) <= max_step))


# pose estimation

def loop_position(train_z, z):
    """
    Projects each point onto the loop through the training points and returns
    its position along the loop (3.4 = 40% of the way from view 3 to view 4).
    """
    a = train_z
    ab = np.roll(train_z, -1, axis=0) - a
    length_sq = np.maximum((ab ** 2).sum(1), 1e-12)

    out = []
    for p in np.atleast_2d(z):
        t = np.clip(((p - a) * ab).sum(1) / length_sq, 0.0, 1.0)
        projected = a + t[:, None] * ab
        i = int(np.argmin(((projected - p) ** 2).sum(1)))
        out.append(i + t[i])
    return np.array(out)


def circular_error_deg(pred_deg, true_deg):
    d = (np.asarray(pred_deg, dtype=float) - np.asarray(true_deg, dtype=float)) % 360.0
    return np.minimum(d, 360.0 - d)
