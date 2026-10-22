import numpy as np
from sklearn.neighbors import kneighbors_graph
from scipy.sparse import csgraph
from dataloader import fetch_object

def compute_laplacian_eigenmaps(k : int = 4, object_id : int = 1):
    images, labels = fetch_object(object_id=object_id)
    
    # Define an adjacency matrix using k nearest neighbors (using euclidean distance between vectors)
    W = kneighbors_graph(images, n_neighbors=k, mode='connectivity', include_self=False)
    W = 0.5 * (W + W.T) # ensuring symmetricity
    W = W.toarray()
    
    # computing Laplacian matrix of graph
    L = csgraph.laplacian(W, normed=True)
    
    # Laplacian eigenvalues and -vectors
    eigenvals, eigenvectors = np.linalg.eigh(L)
    lambda2, lambda2_vec = eigenvals[1], eigenvectors[:, 1]
    lambda3, lambda3_vec = eigenvals[2], eigenvectors[:, 2]

    # 2D embedding of kNN graph based on theory from Spectral graph theory research project
    # www.github.com/klaarahuima/Spectral-Graph-Theory-Project
    spectral_coords = np.column_stack((lambda2_vec, lambda3_vec))

    np.savez(f"spectral_manifold{object_id}.npz", coords=spectral_coords, labels=labels)
    print(f"Saved Spectral 2D coordinates to spectral_manifold{object_id}.npz")

    return {'coords': spectral_coords, 'labels': labels}

if __name__ == "__main__":
    compute_laplacian_eigenmaps()