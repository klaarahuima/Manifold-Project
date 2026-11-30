import numpy as np
from skimage.registration import optical_flow_tvl1
from skimage.transform import warp


class FlowGenerator:
    """
    Optical flow baseline. Estimates how pixels move between two neighbouring
    views, warps both images part of the way and blends them. No learning.
    """
    modes = ("warp",)
    coords = None
    history = []
    loss_name = ""

    def __init__(self, name, images, size=128):
        self.name = name
        self.images = images
        self.size = size
        self.flows = {}
        self.grid = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")

    def get_image(self, i):
        return self.images[i % len(self.images)].reshape(self.size, self.size)

    def get_flow(self, i):
        # flow from view i to view i+1, computed once and cached
        i = i % len(self.images)
        if i not in self.flows:
            self.flows[i] = optical_flow_tvl1(self.get_image(i), self.get_image(i + 1))
        return self.flows[i]

    def generate(self, positions, mode="warp"):
        rows, cols = self.grid
        out = []
        for p in positions:
            lower = int(np.floor(p))
            t = float(p - lower)
            a, b = self.get_image(lower), self.get_image(lower + 1)
            if t < 1e-9:
                out.append(a.copy().ravel())
                continue

            # move a forward by t and b backward by (1 - t), then cross-fade
            v, u = self.get_flow(lower)
            warped_a = warp(a, np.array([rows - t * v, cols - t * u]), order=1, mode="edge")
            warped_b = warp(b, np.array([rows + (1 - t) * v, cols + (1 - t) * u]), order=1, mode="edge")
            out.append(np.clip((1 - t) * warped_a + t * warped_b, 0, 1).ravel())
        return np.stack(out).astype(np.float32)
