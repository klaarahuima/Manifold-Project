import glob
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Import our data loader
from dataloader import fetch_object
from cnn_decoder import SpectralCNNDecoder
from spectral_method import compute_laplacian_eigenmaps

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SpectralDecoder(nn.Module):
    """
    Takes 2D coordinates from the Spectral Graph and synthesizes high-dimensional images.
    """
    def __init__(self, latent_dim: int = 2, out_dim: int = 16384):
        super().__init__()
        # A deep non-linear decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim),
            nn.Sigmoid()  # Bounds generated pixel values to [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

def train_and_generate(object_id : int = 1):

    images, labels = fetch_object(object_id=object_id)

    target_images = (torch.tensor(images, dtype=torch.float32) / 255.0).to(device)
    
    # 128x128 grid to align with image generation
    img_shape = (128, 128)
    
    # spectral coordinates
    spectral_data = compute_laplacian_eigenmaps(k=4, object_id=object_id)
    latent_z = torch.tensor(spectral_data['coords'], dtype=torch.float32, device=device)
    
    # initializaing decoder
    model = SpectralCNNDecoder(latent_dim=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005)

    # MSE loss produces blurry images
    # loss_fc = nn.MSELoss()
    loss_fc = nn.L1Loss()

    # training model
    epochs = 500
    model.train()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # predicting images from 2-dimensional coordinates
        predicted_images = model(latent_z)

        target_images_2d = target_images.view(-1, 1, 128, 128).to(device)
        loss = loss_fc(predicted_images, target_images_2d)
        
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Reconstruction Loss: {loss.item():.4f} | Object {object_id}")
            
    torch.save(model.state_dict(), f"cnn_weights_L1loss_{object_id}.pth")
    print(f"saved weights for object {object_id}")

if __name__ == "__main__":
    for i in range(2,6):
        train_and_generate(object_id = i)
