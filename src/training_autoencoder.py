import torch
from torch.utils.data import DataLoader
import numpy as np

from dataloader import fetch_object, COIL20Dataset
from autoencoder import LinearAutoencoder, DeepAutoencoder, VariationalAutoencoder

def vae_loss_function(recon_x, x, mu, logvar):
    # Reconstruction loss (MSE)
    MSE = torch.nn.functional.mse_loss(recon_x, x, reduction='sum')

    # KL Divergence forces the latent space to follow a standard normal distribution
    divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    # weighting the KLD (beta-VAE) tunes the smoothness
    return MSE + 0.1 * divergence

def train_and_extract(epochs: int = 200, lr: float = 0.005, mode : str = 'Linear'):
    # Loading data
    images, labels = fetch_object(object_id=2)
    dataset = COIL20Dataset(images, labels)
    
    # We keep the images in chronological order (shuffle = False)
    dataloader = DataLoader(dataset, shuffle=False, batch_size=72)
    
    # Building model
    in_dim = dataset.data.shape[1] # image size in pixels

    if mode == 'Linear':
        model = LinearAutoencoder(in_dim=in_dim, hidden_dim=2)
        lossfunction = torch.nn.MSELoss()
    elif mode == 'Deep':
        model = DeepAutoencoder(in_dim=in_dim, hidden_dim=2)
        lossfunction = torch.nn.MSELoss()
    elif mode == 'VAE':
        model = VariationalAutoencoder(in_dim=in_dim, hidden_dim=2)
        lossfunction = vae_loss_function
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    #Training model
    model.train()
    epochs = 500
    for epoch in range(epochs):
        train_loss = 0.0
        
        for x, _ in dataloader:
            optim.zero_grad()

            if mode == 'VAE':
                recon_x, mu, logvar = model(x)
                loss = vae_loss_function(recon_x, x, mu, logvar)

            else:
                xhat = model(x) # encoded and decoded
                loss = lossfunction(xhat, x) # compare reconstruction to original
            
            loss.backward() 
            optim.step() 
            
            train_loss += loss.item() * x.size(0) 
            
        train_loss /= len(dataset)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{epochs} | Loss: {train_loss:.4f}")

    # Manifold coordinates in latent space
    model.eval()
    with torch.no_grad():
        # Pass the un-shuffled dataset through the encoder
        if mode == 'VAE':
            mu, logvar = model.encode(dataset.data)
            latent_coords = mu
        else:
            latent_coords = model.encode(dataset.data)
    
    latent_coords_np = latent_coords.numpy()
    labels_np = dataset.labels.numpy()
    
    # save the coordinates to disk so the visualization script can read them
    np.savez("vae_manifold.npz", coords=latent_coords_np, labels=labels_np)

if __name__ == "__main__":
    train_and_extract(mode='VAE')