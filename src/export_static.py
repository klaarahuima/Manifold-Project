import torch
import numpy as np
import os
from PIL import Image

from cnn_decoder import SpectralCNNDecoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def export(object_id : int = 1):
    model = SpectralCNNDecoder(latent_dim=2)
    model.load_state_dict(torch.load(f"cnn_weights_L1loss_{object_id}.pth"))
    model.eval()

    spectral_data = np.load(f"spectral_manifold{object_id}.npz")
    latent_z = torch.tensor(spectral_data['coords'][np.argsort(spectral_data['labels'])], dtype=torch.float32)

    # Create an export folder
    export_dir = f"static_app/images_object{object_id}"
    os.makedirs(export_dir, exist_ok=True)

    with torch.no_grad():
        for target_angle in range(360):
            float_index = target_angle / 5.0
            idx_lower, idx_upper = int(np.floor(float_index)) % 72, (int(np.floor(float_index)) + 1) % 72
            
            z_lower, z_upper = latent_z[idx_lower].numpy(), latent_z[idx_upper].numpy()
            weight = float_index - np.floor(float_index)
            
            r_lower, theta_lower = np.hypot(z_lower[0], z_lower[1]), np.arctan2(z_lower[1], z_lower[0])
            r_upper, theta_upper = np.hypot(z_upper[0], z_upper[1]), np.arctan2(z_upper[1], z_upper[0])
            
            if theta_upper - theta_lower > np.pi: theta_lower += 2 * np.pi
            elif theta_lower - theta_upper > np.pi: theta_upper += 2 * np.pi
                
            r_target = (1.0 - weight) * r_lower + weight * r_upper
            theta_target = (1.0 - weight) * theta_lower + weight * theta_upper
            
            z_target = torch.tensor([r_target * np.cos(theta_target), r_target * np.sin(theta_target)], dtype=torch.float32)
            
            generated_tensor = model(z_target.unsqueeze(0))
            img_array = (generated_tensor.squeeze().numpy() * 255.0).astype(np.uint8)
            
            Image.fromarray(img_array).save(f"{export_dir}/{target_angle}.png")

    print(f"Export complete! 360 images saved to {export_dir}")

for i in range(2,6):
    export(object_id=i)
