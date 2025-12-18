import torch
import numpy as np
from typing import Dict, List, Tuple


def compute_peak_distance(
    pred_heatmap: torch.Tensor,
    gt_uv: torch.Tensor,
    image_size: int = 224,
) -> float:
    """
    Compute distance between predicted peak and ground truth.
    
    Args:
        pred_heatmap: [1, H, W] predicted heatmap
        gt_uv: [2] ground truth UV coordinates (normalized)
        image_size: original image size for pixel distance
    
    Returns:
        distance in pixels
    """
    H, W = pred_heatmap.shape[-2:]
    
    # Find peak
    flat = pred_heatmap.view(-1)
    max_idx = flat.argmax()
    pred_v = (max_idx // W).float() / (H - 1)
    pred_u = (max_idx % W).float() / (W - 1)
    
    # Compute pixel distance
    pred_px = torch.tensor([pred_u * image_size, pred_v * image_size])
    gt_px = gt_uv * image_size
    
    distance = torch.norm(pred_px - gt_px).item()
    return distance


def compute_success_rate(
    pred_uv: torch.Tensor,
    gt_uv: torch.Tensor,
    threshold: float = 0.1,  # 10% of image size
) -> float:
    """
    Compute success rate based on UV distance threshold.
    
    Args:
        pred_uv: [N, 2] predicted UV coordinates
        gt_uv: [N, 2] ground truth UV coordinates
        threshold: success threshold (normalized)
    
    Returns:
        success rate [0, 1]
    """
    distances = torch.norm(pred_uv - gt_uv, dim=-1)
    successes = (distances < threshold).float()
    return successes.mean().item()


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    thresholds: List[float] = [0.05, 0.1, 0.15],
) -> Dict[str, float]:
    """
    Comprehensive model evaluation.
    
    Returns:
        Dictionary of metrics
    """
    model.eval()
    
    all_pred_uv = []
    all_gt_uv = []
    all_distances = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            gt_uv = batch['uv'].to(device)
            
            # Generate heatmaps
            pred_heatmaps = model.generate(images)
            pred_uv = model.get_grasp_point(pred_heatmaps)
            
            all_pred_uv.append(pred_uv.cpu())
            all_gt_uv.append(gt_uv.cpu())
            
            # Compute distances
            distances = torch.norm(pred_uv - gt_uv, dim=-1)
            all_distances.append(distances.cpu())
    
    all_pred_uv = torch.cat(all_pred_uv)
    all_gt_uv = torch.cat(all_gt_uv)
    all_distances = torch.cat(all_distances)
    
    # Compute metrics
    metrics = {
        'mean_distance': all_distances.mean().item(),
        'median_distance': all_distances.median().item(),
        'std_distance': all_distances.std().item(),
        'max_distance': all_distances.max().item(),
    }
    
    # Success rates at different thresholds
    for thresh in thresholds:
        sr = (all_distances < thresh).float().mean().item()
        metrics[f'success_rate@{thresh}'] = sr
    
    return metrics