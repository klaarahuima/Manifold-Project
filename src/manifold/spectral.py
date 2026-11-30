import numpy as np
from scipy.sparse import csgraph
from sklearn.neighbors import NearestNeighbors, kneighbors_graph


def knn_graph(images, k=4):
    """Adjacency matrix connecting each image to its k nearest neighbours."""
    W = kneighbors_graph(images, n_neighbors=k, mode="connectivity", include_self=False)
    return 0.5 * (W + W.T)  # make it symmetric


def laplacian_eigenmap(images, k=4, n_components=2):
    """
    2D embedding from the 2nd and 3rd eigenvectors of the normalized graph Laplacian.
    For a rotating object the graph is close to a ring, so the points form a circle.
    Returns the coordinates and all eigenvalues.
    """
    W = knn_graph(images, k)
    L = csgraph.laplacian(W.toarray(), normed=True)
    eigenvalues, eigenvectors = np.linalg.eigh(L)

    # skip the first eigenvector, it is constant
    return eigenvectors[:, 1:1 + n_components], eigenvalues


class NystromEigenmap:
    """
    Laplacian eigenmap that can also place new images (Nystrom extension).
    A new image gets the average position of its k nearest training images,
    divided by (1 - eigenvalue).
    """
    def __init__(self, images, k=4, n_components=2):
        self.k = k
        W = knn_graph(images, k).toarray()
        degree = W.sum(1)
        L = csgraph.laplacian(W, normed=True)
        eigenvalues, eigenvectors = np.linalg.eigh(L)

        self.eigenvalues = eigenvalues
        self.lam = eigenvalues[1:1 + n_components]
        # random walk version of the eigenvectors, so new points are on the same scale
        self.coords = eigenvectors[:, 1:1 + n_components] / np.sqrt(degree)[:, None]
        self.neighbours = NearestNeighbors(n_neighbors=k).fit(images)

    def transform(self, new_images):
        index = self.neighbours.kneighbors(np.atleast_2d(new_images), return_distance=False)
        return self.coords[index].mean(axis=1) / (1.0 - self.lam)


def seriation_coords(coords):
    """
    Keeps only the order of the points around the spectral circle and spaces
    them evenly (the photos were taken at equal steps).
    """
    n = len(coords)
    c = coords - coords.mean(axis=0)
    order = np.argsort(np.arctan2(c[:, 1], c[:, 0]))
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    t = 2 * np.pi * rank / n
    return np.c_[np.cos(t), np.sin(t)]
