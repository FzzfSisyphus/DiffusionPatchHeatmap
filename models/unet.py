import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def get_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal timestep embeddings."""
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResNetBlock(nn.Module):
    """ResNet block with timestep conditioning."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_channels * 2),  # Scale and shift
        )
        
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        
        # Add timestep conditioning (scale and shift)
        t_out = self.time_mlp(t_emb)
        scale, shift = t_out.chunk(2, dim=-1)
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        return h + self.skip(x)


class DownBlock(nn.Module):
    """Downsampling block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        downsample: bool = True,
    ):
        super().__init__()
        
        self.resnet = ResNetBlock(in_channels, out_channels, time_dim)
        
        if downsample:
            self.down = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        else:
            self.down = nn.Identity()
    
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple:
        h = self.resnet(x, t_emb)
        skip = h
        h = self.down(h)
        return h, skip


class UpBlock(nn.Module):
    """Upsampling block with skip connection."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int,
        upsample: bool = True,
    ):
        super().__init__()
        
        self.resnet = ResNetBlock(in_channels + out_channels, out_channels, time_dim)
        
        if upsample:
            self.up = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        else:
            self.up = nn.Identity()
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.resnet(x, t_emb)
        return x


class ConditionalUNet(nn.Module):
    """Conditional U-Net for noise prediction."""
    
    def __init__(
        self,
        in_channels: int,  # K (action channels) + condition_dim
        out_channels: int,  # K
        channels: list = [128, 256, 256],
        time_dim: int = 256,
    ):
        super().__init__()
        
        self.time_dim = time_dim
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        
        # Initial convolution
        self.init_conv = nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1)
        
        # Downsampling path
        self.down_blocks = nn.ModuleList()
        ch_in = channels[0]
        for i, ch_out in enumerate(channels[1:]):
            self.down_blocks.append(DownBlock(ch_in, ch_out, time_dim, downsample=True))
            ch_in = ch_out
        
        # Middle block
        self.mid_block = ResNetBlock(channels[-1], channels[-1], time_dim)
        
        # Upsampling path
        self.up_blocks = nn.ModuleList()
        channels_rev = list(reversed(channels))
        for i in range(len(channels) - 1):
            ch_in = channels_rev[i]
            ch_out = channels_rev[i + 1]
            self.up_blocks.append(UpBlock(ch_in, ch_out, time_dim, upsample=True))
        
        # Output
        self.out_norm = nn.GroupNorm(8, channels[0])
        self.out_conv = nn.Conv2d(channels[0], out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_channels, H, W] - concatenated noisy action and condition
            t: [B] - timesteps
        
        Returns:
            noise_pred: [B, out_channels, H, W]
        """
        # Time embedding
        t_emb = get_timestep_embedding(t, self.time_dim)
        t_emb = self.time_mlp(t_emb)
        
        # Initial conv
        h = self.init_conv(x)
        
        # Downsampling
        skips = []
        for down_block in self.down_blocks:
            h, skip = down_block(h, t_emb)
            skips.append(skip)
        
        # Middle
        h = self.mid_block(h, t_emb)
        
        # Upsampling
        for up_block, skip in zip(self.up_blocks, reversed(skips)):
            h = up_block(h, skip, t_emb)
        
        # Output
        h = self.out_norm(h)
        h = F.silu(h)
        h = self.out_conv(h)
        
        return h