import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image

from dataloader import fetch_object

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DeepCNNAutoencoder(nn.Module):
    def __init__(self, in_dim: int = 16384, latent_dim: int = 2, circular:bool = False):
        super().__init__()
        self.circular = circular

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        # CNN Decoder (The exact same crisp renderer used by the Spectral model)
        self.projection = nn.Linear(latent_dim, 256 * 8 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        t = self.encoder(x)
        return nn.functional.normalize(t, dim=-1) if self.circular else t
        
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        x = self.projection(z)
        x = x.view(-1, 256, 8, 8)
        return self.decoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

def train_and_export_ae_cnn(object_id: int, circular:bool = False):
    
    # loading data
    images, labels = fetch_object(object_id=object_id)
    target_images = (torch.tensor(images, dtype=torch.float32) / 255.0).to(device)
    # Ensure targets are 2D grids for the CNN loss calculation
    target_images_2d = target_images.view(-1, 1, 128, 128).to(device)
    
    # model initialisation
    in_dim = target_images.shape[1]
    model = DeepCNNAutoencoder(in_dim=in_dim, latent_dim=2, circular=circular).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    loss_fc = nn.L1Loss() # Match the exact L1 Loss used in the Spectral training

    # 3. Train
    epochs = 500
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        recon_x = model(target_images)

        loss = loss_fc(recon_x, target_images_2d)

        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | L1 Loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        latent_z = model.encode(target_images).cpu()
    
    sort_idx = np.argsort(labels)
    latent_z = latent_z[sort_idx]
    
    export_dir = f"static_app/images_ae_{'circ' if circular else 'cnn'}_object{object_id}"
    os.makedirs(export_dir, exist_ok=True)
    
    print("Synthesizing 360 frames...")
    with torch.no_grad():
        for target_angle in range(360):
            float_index = target_angle / 5.0
            idx_lower, idx_upper = int(np.floor(float_index)) % 72, (int(np.floor(float_index)) + 1) % 72
            
            z_lower, z_upper = latent_z[idx_lower].numpy(), latent_z[idx_upper].numpy()
            weight = float_index - np.floor(float_index)
            
            # Polar Interpolation
            r_lower, theta_lower = np.hypot(z_lower[0], z_lower[1]), np.arctan2(z_lower[1], z_lower[0])
            r_upper, theta_upper = np.hypot(z_upper[0], z_upper[1]), np.arctan2(z_upper[1], z_upper[0])
            
            if theta_upper - theta_lower > np.pi: theta_lower += 2 * np.pi
            elif theta_lower - theta_upper > np.pi: theta_upper += 2 * np.pi
                
            r_target = (1.0 - weight) * r_lower + weight * r_upper
            theta_target = (1.0 - weight) * theta_lower + weight * theta_upper
            
            z_target = torch.tensor([r_target * np.cos(theta_target), r_target * np.sin(theta_target)], dtype=torch.float32, device=device)
            
            generated_tensor = model.decode(z_target.unsqueeze(0))
            img_array = (generated_tensor.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
            
            Image.fromarray(img_array).save(f"{export_dir}/{target_angle}.png")

    print(f"Export complete! Saved to {export_dir}")

if __name__ == "__main__":
    for i in range(1, 6):
        train_and_export_ae_cnn(object_id=i)