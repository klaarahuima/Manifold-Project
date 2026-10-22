import torch
import torch.nn as nn

class SpectralCNNDecoder(nn.Module):
    """
    Convolutional Decoder for Generative Synthesis.
    Takes a 2D latent coordinate and spatially upscales it to a 128x128 image.
    """
    def __init__(self, latent_dim: int = 2):
        super().__init__()
        
        # 1. Project the 2D coordinate into a high-dimensional vector
        # We want our base spatial grid to be 8x8 pixels with 256 feature channels
        self.projection = nn.Linear(latent_dim, 256 * 8 * 8)
        
        # 2. Upsample using Transposed Convolutions (Deconvolutions)
        # Each layer doubles the height and width (stride=2, padding=1, kernel=4)
        self.decoder = nn.Sequential(
            # Input: (256 channels, 8x8) -> Output: (128 channels, 16x16)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            # Input: (128 channels, 16x16) -> Output: (64 channels, 32x32)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            # Input: (64 channels, 32x32) -> Output: (32 channels, 64x64)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            
            # Input: (32 channels, 64x64) -> Output: (1 channel, 128x128)
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()  # Bounds final pixel intensities between 0 and 1
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Step 1: Linear projection
        x = self.projection(z)
        
        # Step 2: Unflatten the 1D vector into a 2D spatial feature map
        # -1 means "batch size", followed by channels, height, width
        x = x.view(-1, 256, 8, 8)
        
        # Step 3: Pass through the convolutional upsampling layers
        x = self.decoder(x)
        
        return x