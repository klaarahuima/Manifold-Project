import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image

from dataloader import fetch_object
from autoencoder import LinearAutoencoder, DeepAutoencoder

def train_and_export_ae(object_id: int):
    
    images, labels = fetch_object(object_id = object_id)
    target_images = torch.tensor(images, dtype=torch.float32) / 255.0
    
    in_dim = target_images.shape[1]
    model = DeepAutoencoder(in_dim=in_dim, hidden_dim=2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fc = nn.L1Loss()

    epochs = 500
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        recon_x = model(target_images)
        loss = loss_fc(recon_x, target_images)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Deep Autoencoder MSE Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        latent_z = model.encode(target_images)
    
    # Sort them chronologically (0 to 355 degrees)
    sort_idx = np.argsort(labels)
    latent_z = latent_z[sort_idx]
    
    export_dir = f"static_app/images_ae_object{object_id}"
    os.makedirs(export_dir, exist_ok=True)
    
    with torch.no_grad():
        for target_angle in range(360):
            float_index = target_angle / 5.0
            idx_lower, idx_upper = int(np.floor(float_index)) % 72, (int(np.floor(float_index)) + 1) % 72
            
            z_lower, z_upper = latent_z[idx_lower].numpy(), latent_z[idx_upper].numpy()
            weight = float_index - np.floor(float_index)
            
            # Polar interpolation forces the math to cut straight through the tangled loops
            r_lower, theta_lower = np.hypot(z_lower[0], z_lower[1]), np.arctan2(z_lower[1], z_lower[0])
            r_upper, theta_upper = np.hypot(z_upper[0], z_upper[1]), np.arctan2(z_upper[1], z_upper[0])
            
            if theta_upper - theta_lower > np.pi: theta_lower += 2 * np.pi
            elif theta_lower - theta_upper > np.pi: theta_upper += 2 * np.pi
                
            r_target = (1.0 - weight) * r_lower + weight * r_upper
            theta_target = (1.0 - weight) * theta_lower + weight * theta_upper
            
            z_target = torch.tensor([r_target * np.cos(theta_target), r_target * np.sin(theta_target)], dtype=torch.float32)
            
            # Decode the point
            generated_tensor = model.decode(z_target.unsqueeze(0))
            
            # Reshape back to 128x128 image
            img_array = generated_tensor.squeeze().numpy() * 255.0
            img_array = img_array.reshape(128, 128).astype(np.uint8)
            
            Image.fromarray(img_array).save(f"{export_dir}/{target_angle}.png")

    print(f"Export complete! Images saved to {export_dir}")

if __name__ == "__main__":
    for i in range(1, 6):
        train_and_export_ae(object_id=i)