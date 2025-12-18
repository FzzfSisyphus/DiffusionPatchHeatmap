import torch
import torch.nn as nn
from typing import Dict, Optional
import math 

from .backbone import DINOv2Backbone, FeatureAdapter
from .unet import ConditionalUNet


class DDIMScheduler:
    """DDIM scheduler for fast inference."""
    
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        num_inference_steps: int = 16,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
    ):
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps
        
        # Create beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "cosine":
            steps = torch.linspace(0, num_train_timesteps, num_train_timesteps + 1)
            alpha_bar = torch.cos((steps / num_train_timesteps + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
            self.betas = torch.clamp(betas, max=0.999)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # Inference timesteps (evenly spaced)
        self.timesteps = torch.linspace(
            num_train_timesteps - 1, 0, num_inference_steps
        ).long()
    
    def add_noise(
        self,
        x0: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Add noise to x0 according to the diffusion process."""
        device = x0.device
        alphas_cumprod = self.alphas_cumprod.to(device)
        
        sqrt_alpha_cumprod = alphas_cumprod[timesteps].sqrt()
        sqrt_one_minus_alpha_cumprod = (1 - alphas_cumprod[timesteps]).sqrt()
        
        # Reshape for broadcasting
        while sqrt_alpha_cumprod.dim() < x0.dim():
            sqrt_alpha_cumprod = sqrt_alpha_cumprod.unsqueeze(-1)
            sqrt_one_minus_alpha_cumprod = sqrt_one_minus_alpha_cumprod.unsqueeze(-1)
        
        return sqrt_alpha_cumprod * x0 + sqrt_one_minus_alpha_cumprod * noise
    
    def step(
        self,
        noise_pred: torch.Tensor,
        t: int,
        t_prev: int,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        """DDIM step: denoise from t to t_prev."""
        device = x_t.device
        alphas_cumprod = self.alphas_cumprod.to(device)
        
        alpha_t = alphas_cumprod[t]
        alpha_t_prev = alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)
        
        # Predict x0
        sqrt_alpha_t = alpha_t.sqrt()
        sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
        x0_pred = (x_t - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_t
        
        # DDIM formula
        sqrt_alpha_t_prev = alpha_t_prev.sqrt()
        sqrt_one_minus_alpha_t_prev = (1 - alpha_t_prev).sqrt()
        
        x_t_prev = sqrt_alpha_t_prev * x0_pred + sqrt_one_minus_alpha_t_prev * noise_pred
        
        return x_t_prev


class GraspDiffusionPolicy(nn.Module):
    """Full diffusion policy model for grasp point detection."""
    
    def __init__(self, config: Dict):
        super().__init__()
        
        self.config = config
        model_cfg = config['model']
        diff_cfg = config['diffusion']
        
        # Components
        self.backbone = DINOv2Backbone(model_cfg['backbone'])
        self.adapter = FeatureAdapter(
            in_dim=model_cfg['backbone_dim'],
            out_dim=model_cfg['adapter_dim'],
        )
        
        action_channels = model_cfg['action_channels']
        adapter_dim = model_cfg['adapter_dim']
        
        self.unet = ConditionalUNet(
            in_channels=action_channels + adapter_dim,
            out_channels=action_channels,
            channels=model_cfg['unet_channels'],
        )
        
        # Scheduler
        self.scheduler = DDIMScheduler(
            num_train_timesteps=diff_cfg['num_train_timesteps'],
            num_inference_steps=diff_cfg['num_inference_steps'],
            beta_start=diff_cfg['beta_start'],
            beta_end=diff_cfg['beta_end'],
            beta_schedule=diff_cfg['beta_schedule'],
        )
        
        self.action_channels = action_channels
    
    def forward(
        self,
        images: torch.Tensor,
        heatmaps: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            images: [B, 3, H, W] RGB images
            heatmaps: [B, K, h, w] ground truth heatmaps
            timesteps: [B] optional timesteps (randomly sampled if None)
        
        Returns:
            dict with 'noise_pred', 'noise', 'loss'
        """
        B, K, h, w = heatmaps.shape
        device = images.device
        
        # Extract features (frozen backbone)
        with torch.no_grad():
            features = self.backbone(images)
        
        # Adapt features
        cond = self.adapter(features)
        
        # Sample random timesteps if not provided
        if timesteps is None:
            timesteps = torch.randint(
                0, self.scheduler.num_train_timesteps, (B,), device=device
            )
        
        # Sample noise
        noise = torch.randn_like(heatmaps)
        
        # Add noise to heatmaps
        noisy_heatmaps = self.scheduler.add_noise(heatmaps, noise, timesteps)
        
        # Concatenate noisy action with condition
        unet_input = torch.cat([noisy_heatmaps, cond], dim=1)
        
        # Predict noise
        noise_pred = self.unet(unet_input, timesteps)
        
        # Compute loss
        loss = nn.functional.mse_loss(noise_pred, noise)
        
        return {
            'noise_pred': noise_pred,
            'noise': noise,
            'loss': loss,
        }
    
    @torch.no_grad()
    def generate(self, images: torch.Tensor) -> torch.Tensor:
        """
        Generate heatmaps from images using DDIM sampling.
        
        Args:
            images: [B, 3, H, W] RGB images
        
        Returns:
            heatmaps: [B, K, h, w] generated heatmaps
        """
        B = images.shape[0]
        device = images.device
        
        # Extract features
        features = self.backbone(images)
        cond = self.adapter(features)
        
        h, w = cond.shape[-2:]
        
        # Start from pure noise
        x_t = torch.randn(B, self.action_channels, h, w, device=device)
        
        # DDIM sampling loop
        timesteps = self.scheduler.timesteps.to(device)
        
        for i, t in enumerate(timesteps):
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
            
            # Predict noise
            unet_input = torch.cat([x_t, cond], dim=1)
            noise_pred = self.unet(unet_input, t_tensor)
            
            # DDIM step
            t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else -1
            x_t = self.scheduler.step(noise_pred, t.item(), t_prev.item() if t_prev >= 0 else -1, x_t)
        
        # Apply sigmoid to get [0, 1] range
        heatmaps = torch.sigmoid(x_t)
        
        return heatmaps
    
    def get_grasp_point(self, heatmap: torch.Tensor) -> torch.Tensor:
        """
        Extract grasp point from heatmap.
        
        Args:
            heatmap: [B, 1, H, W] or [1, H, W]
        
        Returns:
            uv: [B, 2] normalized UV coordinates
        """
        if heatmap.dim() == 3:
            heatmap = heatmap.unsqueeze(0)
        
        B, _, H, W = heatmap.shape
        
        # Apply Gaussian smoothing
        heatmap_smooth = nn.functional.avg_pool2d(
            heatmap, kernel_size=3, stride=1, padding=1
        )
        
        # Find argmax
        flat = heatmap_smooth.view(B, -1)
        max_idx = flat.argmax(dim=-1)
        
        # Convert to UV coordinates
        v = (max_idx // W).float() / (H - 1)
        u = (max_idx % W).float() / (W - 1)
        
        return torch.stack([u, v], dim=-1)
