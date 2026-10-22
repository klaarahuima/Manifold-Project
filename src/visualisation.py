import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def plot_manifold():
    # 1. Load the generated coordinates
    print("Loading manifold coordinates...")
    ae_data = np.load("vae_manifold.npz")
    spectral_data = np.load("spectral_manifold.npz")
    
    ae_coords = ae_data['coords']
    spectral_coords = spectral_data['coords']
    labels = ae_data['labels']  # The angles (0, 5, 10... 355)
    
    # Sort everything chronologically by angle to draw continuous lines
    sort_idx = np.argsort(labels)
    labels = labels[sort_idx]
    ae_coords = ae_coords[sort_idx]
    spectral_coords = spectral_coords[sort_idx]
    
    # Set up a wide figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Colormap to show the 0-360 degree rotation (hsv is cyclic)
    cmap = plt.get_cmap('hsv')
    colors = cmap(labels / 360.0)

    # Helper function to draw connected paths
    def plot_connected_scatter(ax, coords, title):
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=50, zorder=2, edgecolor='k')
        ax.plot(coords[:, 0], coords[:, 1], color='gray', linewidth=1, alpha=0.7, zorder=1)
        # Connect the last point to the first point to close the loop
        ax.plot([coords[-1, 0], coords[0, 0]], [coords[-1, 1], coords[0, 1]], 
                color='gray', linewidth=1, alpha=0.7, linestyle='--')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.axis('equal')  # Ensure the aspect ratio isn't distorted
        ax.grid(True, linestyle=':', alpha=0.6)

    # Autoencoder
    plot_connected_scatter(axes[0], ae_coords, "Variational Autoencoder \nSquashed Manifold")
    axes[0].set_xlabel("Latent Dimension 1")
    axes[0].set_ylabel("Latent Dimension 2")

    # Spectral encoding
    plot_connected_scatter(axes[1], spectral_coords, "Spectral Graph Laplacian\nPerfect Topological Circle")
    axes[1].set_xlabel("Fiedler Vector (λ2)")
    axes[1].set_ylabel("3rd Eigenvector (λ3)")

    # --- Panel 3: The Sinusoidal Research Proof ---
    axes[2].plot(labels, spectral_coords[:, 0], label="λ2 (Fiedler Vector)", color='blue', linewidth=2)
    axes[2].plot(labels, spectral_coords[:, 1], label="λ3 (3rd Eigenvector)", color='red', linewidth=2)
    axes[2].set_title("Spectral Eigenvectors over Rotation Angle\n(Sinusoidal Proof)", fontsize=14, fontweight='bold')
    axes[2].set_xlabel("Turntable Angle (Degrees)")
    axes[2].set_ylabel("Eigenvector Value")
    axes[2].legend()
    axes[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig("vae_comparaison.png", dpi=300, bbox_inches='tight')
    print("Plot saved as 'vae_comparaison.png'.")
    plt.show()

if __name__ == "__main__":
    plot_manifold()