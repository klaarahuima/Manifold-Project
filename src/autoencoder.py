import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearAutoencoder(nn.Module):
    """
    Linear Autoencoder with tied weights for linear dimensionality reduction.
    Neural network equivalent to Principal Component Analysis (PCA).
    """
    def __init__(self, in_dim: int, hidden_dim: int = 2):
        super().__init__()

        # Linear encoder mapping to 2-dimensional latent space
        self.encoder = nn.Linear(in_dim, hidden_dim)
        
        # Decoder is linear, direct transpose of encoder weights + bias
        # initialized zeros for bias
        self.decoder_bias = nn.Parameter(torch.zeros(in_dim))
        
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Projects input into latent space"""
        # Linear encoding replicates PCA behavior
        return self.encoder(x)

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        """Reconstructs the original input from the latent space"""
        # Use transposed encoder weights W^T * x + b
        weights_t = self.encoder.weight.t()
        h = F.linear(y, weights_t, self.decoder_bias)
        
        # Map output between 0 and 1 with sigmoid function
        return torch.sigmoid(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

class VariationalAutoencoder(nn.Module):
    """
    Probabilistic Deep Autoencoder.
    Uses the reparameterization trick for a smooth, regularized latent space.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 2):
        super().__init__()

        # output dimension 64
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        
        # Functions to get latent space distribution parameters
        self.f_mu = nn.Linear(64, hidden_dim)
        self.f_logvar = nn.Linear(64, hidden_dim)
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, in_dim),
            nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor):
        h = self.encoder(x)
        return self.f_mu(h), self.f_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """The Reparameterization Trick : z = mu + std * epsilon"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
    
class DeepAutoencoder(nn.Module):
    """
    Deep Non-Linear Autoencoder
    Uses nonlinear ReLU activations and multiple layers to non-linearly warp the manifold space.
    
    Results in overfitting since data set is only 72 images.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 2, circular :bool= False):
        super().__init__()
        self.circular = circular
        
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, hidden_dim)  # 2 dimensional latent space
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, in_dim),
            nn.Sigmoid()  # normalisation into 0-1
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        t = self.decoder(y)
        return F.normalize(t, dim=-1) if self.circular else t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))