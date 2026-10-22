import torch
import numpy as np
import matplotlib.pyplot as plt

# Import our data loader and the CNN architecture
from dataloader import fetch_object
from cnn_decoder import SpectralCNNDecoder

def run_inference():
    print("Loading saved CNN weights...")
    # 1. Initialize the empty model architecture
    model = SpectralCNNDecoder(latent_dim=2)
    
    # 2. Load the "brain" (the trained weights) into the model
    model.load_state_dict(torch.load("cnn_weights.pth"))
    model.eval()  # Set to evaluation mode (turns off gradients and batch norm updates)
    
    # 3. Load the reference images and the Spectral coordinates
    images, labels = fetch_object("data", object_id=1)
    target_images = torch.tensor(images, dtype=torch.float32) / 255.0
    img_shape = (128, 128)
    
    spectral_data = np.load("spectral_manifold.npz")
    latent_z = torch.tensor(spectral_data['coords'], dtype=torch.float32)
    
    # 4. Generate the new image
    print("Synthesizing 2.5° image...")
    with torch.no_grad():
        # Find the index for the 0-degree and 5-degree images
        idx_0 = np.where(labels == 0)[0][0]
        idx_5 = np.where(labels == 5)[0][0]
        
        # Grab their 2D spectral coordinates
        z_0 = latent_z[idx_0]
        z_5 = latent_z[idx_5]
        
        # Mathematically interpolate exactly halfway between them
        z_halfway = (z_0 + z_5) / 2.0
        
        # Pass the fake coordinate into the decoder to synthesize a fake image
        generated_tensor = model(z_halfway.unsqueeze(0))
        
        # Reshape vectors back into 2D images
        img_0 = target_images[idx_0].numpy().reshape(img_shape)
        img_gen = generated_tensor.squeeze().numpy().reshape(img_shape)
        img_5 = target_images[idx_5].numpy().reshape(img_shape)
        
    # 5. Plotting the Generative Proof
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    axes[0].imshow(img_0, cmap='gray')
    axes[0].set_title("Real Image (0°)")
    axes[0].axis('off')
    
    axes[1].imshow(img_gen, cmap='gray')
    axes[1].set_title("Synthesized Image (2.5°)\n(CNN Generation)")
    axes[1].axis('off')
    
    axes[2].imshow(img_5, cmap='gray')
    axes[2].set_title("Real Image (5°)")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig("cnn_spectral_generation.png", dpi=300, bbox_inches='tight')
    print("Saved CNN Generative proof to cnn_spectral_generation.png")
    plt.show()

if __name__ == "__main__":
    run_inference()