# Image Generation: Spectral vs. Learned Latent Spaces

An interactive comparison analyzing how latent space geometry affects image synthesis quality when modeling small, continuous manifolds (e.g., 360° rotating objects).

---

## Goal

When training deep learning models on continuous trajectories (such as 360-degree object rotations), standard latent representations often become distorted or twisted during optimization. This leads to visible artifacts, discontinuous jumps, and shape-morphing when interpolating between angles. 

This project benchmarks whether deriving coordinates analytically using **Spectral Graph Theory** produces a smoother, more topologically faithful manifold than relying purely on end-to-end gradient descent.

---

## Methods

Both pipelines render output frames using the **exact same Convolutional Neural Network (CNN) decoder architecture** and optimize against an identical **L1 reconstruction loss**. The only variable is how the 2D latent coordinates are determined:

1. **Learned Latent Space (Autoencoder):**
   * Latent coordinates are discovered via backpropagation using standard gradient-based optimization (Adam).
   * The network is tasked with simultaneously learning both the underlying coordinate manifold and the pixel reconstruction.

2. **Spectral Latent Space (Laplacian Eigenmaps):**
   * Coordinates are calculated analytically by constructing a nearest-neighbor graph directly over the training images.
   * Eigenvectors corresponding to the smallest non-zero eigenvalues of the graph Laplacian define a closed 2D circular trajectory without any gradient-based trial and error.
   * The CNN decoder is then trained conditionally on these fixed analytical coordinates.

---

## Results

* **Topological Continuity:** The spectral approach successfully embeds the true circular manifold ($S^1$). Rotating through angles yields smooth, artifact-free transitions across all 360 degrees.
* **Failure Modes in Standard Autoencoders:** The learned latent space exhibits geometric twists and folds at specific critical angles. These non-convex local minima cause the autoencoder to jump discontinuously or blur/warp features during intermediate angle transitions.
* **Key Takeaway:** For low-dimensional closed manifolds, spectral priors prevent the topological tearing typical of end-to-end parametric encoders.
