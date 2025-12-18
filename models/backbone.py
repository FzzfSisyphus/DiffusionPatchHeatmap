import torch
import torch.nn as nn


class DINOv2Backbone(nn.Module):
    """DINOv2 feature extractor (frozen)."""
    
    def __init__(self, model_name: str = 'dinov2_vitb14'):
        super().__init__()
        
        # Load pretrained DINOv2
        self.backbone = torch.hub.load('facebookresearch/dinov2', model_name)
        self.backbone.eval()
        
        # Freeze all parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Get embedding dimension
        self.embed_dim = self.backbone.embed_dim  # 768 for ViT-B
        self.patch_size = self.backbone.patch_size  # 14
    
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] input images
        
        Returns:
            features: [B, embed_dim, H//patch_size, W//patch_size]
        """
        B, C, H, W = x.shape
        
        # Get patch tokens (excluding CLS token)
        features = self.backbone.forward_features(x)
        patch_tokens = features['x_norm_patchtokens']  # [B, N, embed_dim]
        
        # Reshape to spatial format
        h = H // self.patch_size
        w = W // self.patch_size
        patch_tokens = patch_tokens.permute(0, 2, 1)  # [B, embed_dim, N]
        patch_tokens = patch_tokens.reshape(B, self.embed_dim, h, w)
        
        return patch_tokens


class FeatureAdapter(nn.Module):
    """Adapter to reduce DINOv2 feature dimension."""
    
    def __init__(self, in_dim: int = 768, out_dim: int = 128):
        super().__init__()
        
        self.adapter = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1),
            nn.GroupNorm(8, out_dim),
            nn.SiLU(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)