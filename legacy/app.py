import torch
import numpy as np
import gradio as gr
from PIL import Image

from src.cnn_decoder import SpectralCNNDecoder

object_id = 2


model = SpectralCNNDecoder(latent_dim=2)
model.load_state_dict(torch.load(f"cnn_weights_L1loss_{object_id}.pth"))
model.eval()

# 2. Load and Sort the Spectral Coordinates
spectral_data = np.load(f"spectral_manifold{object_id}.npz")
raw_z = spectral_data['coords']
raw_labels = spectral_data['labels']

sort_idx = np.argsort(raw_labels)
sorted_z = raw_z[sort_idx]
latent_z = torch.tensor(sorted_z, dtype=torch.float32)

# 3. PRECOMPUTE ALL 360 IMAGES
print("Precomputing 360-degree inference cache. Please wait a few seconds...")
precomputed_images = {}

with torch.no_grad():
    for target_angle in range(360):
        # 1 array index step = 5 degrees (360 / 72 = 5)
        float_index = target_angle / 5.0
        
        idx_lower = int(np.floor(float_index)) % 72
        idx_upper = (idx_lower + 1) % 72
        
        z_lower = latent_z[idx_lower].numpy()
        z_upper = latent_z[idx_upper].numpy()
        
        weight = float_index - np.floor(float_index)
        
        # Convert to Polar
        r_lower, theta_lower = np.hypot(z_lower[0], z_lower[1]), np.arctan2(z_lower[1], z_lower[0])
        r_upper, theta_upper = np.hypot(z_upper[0], z_upper[1]), np.arctan2(z_upper[1], z_upper[0])
        
        if theta_upper - theta_lower > np.pi:
            theta_lower += 2 * np.pi
        elif theta_lower - theta_upper > np.pi:
            theta_upper += 2 * np.pi
            
        # Interpolate along arc
        r_target = (1.0 - weight) * r_lower + weight * r_upper
        theta_target = (1.0 - weight) * theta_lower + weight * theta_upper
        
        z_target = torch.tensor([r_target * np.cos(theta_target), r_target * np.sin(theta_target)], dtype=torch.float32)
        
        # Generate and save image
        generated_tensor = model(z_target.unsqueeze(0))
        img_array = generated_tensor.squeeze().numpy() * 255.0
        
        # Cache the PIL Image in our dictionary
        precomputed_images[target_angle] = Image.fromarray(img_array.astype(np.uint8))

print("Precomputation complete! Launching UI...")

# 4. Instant Generation Function
def fetch_cached_angle(target_angle):
    # Instead of running PyTorch, just fetch the image from RAM!
    return precomputed_images[target_angle]

with gr.Blocks(title="Generative Manifold Interpolation") as interface:
    gr.Markdown("# Generative Manifold Interpolation")
    gr.Markdown("Slide to rotate. This app uses Spectral Graph Theory to map the 1D rotational manifold, and a Convolutional Neural Network (CNN) to mathematically synthesize high-dimensional pixels.\n\n*Note: All 360 inference states are precomputed and cached in RAM at startup for zero-latency slider rendering.*")
    
    with gr.Row():
        with gr.Column():
            angle_slider = gr.Slider(minimum=0, maximum=359, step=1, label="Rotate Object (Degrees)", value=0)
        with gr.Column():
            # Initialize the UI with the 0-degree image already loaded
            output_image = gr.Image(label="AI Synthesized Image", value=precomputed_images[0], interactive=False)
            
    # The magic parameter: show_progress=False completely disables the loading flicker
    angle_slider.change(
        fn=fetch_cached_angle,
        inputs=angle_slider,
        outputs=output_image,
        show_progress=False
    )

if __name__ == "__main__":
    interface.launch()