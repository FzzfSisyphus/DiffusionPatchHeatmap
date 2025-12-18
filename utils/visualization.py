import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional


def visualize_prediction(
    image: torch.Tensor,
    pred_heatmap: torch.Tensor,
    gt_heatmap: Optional[torch.Tensor] = None,
    pred_uv: Optional[torch.Tensor] = None,
    gt_uv: Optional[torch.Tensor] = None,
    save_path: Optional[str] = None,
):
    """
    Visualize model prediction.
    
    Args:
        image: [3, H, W] normalized image tensor
        pred_heatmap: [1, h, w] predicted heatmap
        gt_heatmap: [1, h, w] ground truth heatmap (optional)
        pred_uv: [2] predicted UV coordinates (optional)
        gt_uv: [2] ground truth UV coordinates (optional)
        save_path: path to save figure (optional)
    """
    # Denormalize image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = image.permute(1, 2, 0).numpy()
    image = np.clip(image, 0, 1)
    
    H, W = image.shape[:2]
    
    # Create figure
    n_cols = 2 if gt_heatmap is None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    # Original image with points
    axes[0].imshow(image)
    axes[0].set_title("Image with Grasp Points")
    
    if pred_uv is not None:
        px, py = pred_uv[0].item() * W, pred_uv[1].item() * H
        axes[0].scatter([px], [py], c='red', s=100, marker='x', linewidths=2, label='Predicted')
    
    if gt_uv is not None:
        gx, gy = gt_uv[0].item() * W, gt_uv[1].item() * H
        axes[0].scatter([gx], [gy], c='green', s=100, marker='o', facecolors='none', linewidths=2, label='Ground Truth')
    
    axes[0].legend()
    axes[0].axis('off')
    
    # Predicted heatmap
    pred_heatmap_np = pred_heatmap.squeeze().numpy()
    axes[1].imshow(pred_heatmap_np, cmap='hot', interpolation='nearest')
    axes[1].set_title("Predicted Heatmap")
    axes[1].axis('off')
    
    # Ground truth heatmap
    if gt_heatmap is not None:
        gt_heatmap_np = gt_heatmap.squeeze().numpy()
        axes[2].imshow(gt_heatmap_np, cmap='hot', interpolation='nearest')
        axes[2].set_title("Ground Truth Heatmap")
        axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_batch(
    model: torch.nn.Module,
    batch: dict,
    device: torch.device,
    output_dir: str,
    num_samples: int = 8,
):
    """Visualize predictions for a batch of samples."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    with torch.no_grad():
        images = batch['image'][:num_samples].to(device)
        gt_heatmaps = batch['heatmap'][:num_samples]
        gt_uv = batch['uv'][:num_samples]
        
        pred_heatmaps = model.generate(images)
        pred_uv = model.get_grasp_point(pred_heatmaps)
    
    for i in range(min(num_samples, len(images))):
        visualize_prediction(
            image=images[i].cpu(),
            pred_heatmap=pred_heatmaps[i].cpu(),
            gt_heatmap=gt_heatmaps[i],
            pred_uv=pred_uv[i].cpu(),
            gt_uv=gt_uv[i],
            save_path=output_dir / f"sample_{i}.png",
        )
