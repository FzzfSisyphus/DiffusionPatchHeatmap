import os
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class GraspDataset(Dataset):
    """Dataset for grasp point detection with diffusion policy."""
    
    def __init__(
        self,
        root_dir: str,
        image_size: int = 224,
        heatmap_size: int = 16,
        sigma: float = 1.5,
        augment: bool = True,
        augment_config: Optional[Dict] = None,
        episode_ids: Optional[List[str]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.augment = augment
        self.augment_config = augment_config or {}
        
        # Load all successful episodes
        self.samples = self._load_samples(episode_ids)
        
        # Normalization for DINOv2
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # Color jitter for augmentation
        if augment and self.augment_config.get('color_jitter', False):
            self.color_jitter = T.ColorJitter(
                brightness=self.augment_config.get('jitter_brightness', 0.2),
                contrast=self.augment_config.get('jitter_contrast', 0.2),
                saturation=self.augment_config.get('jitter_saturation', 0.2),
                hue=self.augment_config.get('jitter_hue', 0.1),
            )
        else:
            self.color_jitter = None
    
    def _load_samples(self, episode_ids: Optional[List[str]] = None) -> List[Dict]:
        """Load all successful grasp samples."""
        samples = []
        
        episode_dirs = sorted(self.root_dir.iterdir())
        for episode_dir in episode_dirs:
            if not episode_dir.is_dir():
                continue
            
            # Filter by episode_ids if provided
            if episode_ids is not None and episode_dir.name not in episode_ids:
                continue
            
            meta_path = episode_dir / "meta.json"
            if not meta_path.exists():
                continue
            
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            
            # Only use successful episodes
            if meta.get('outcome') != 'success':
                continue
            
            # Extract each step as a sample
            for step_info in meta.get('steps', []):
                step_idx = step_info['step']
                rgb_path = episode_dir / f"step{step_idx}_rgb.png"
                depth_path = episode_dir / f"step{step_idx}_depth.npy"
                
                if not rgb_path.exists():
                    continue
                
                # UV coordinates are normalized [0, 1]
                uv = step_info.get('uv', [])
                if len(uv) != 2:
                    continue
                
                samples.append({
                    'episode_id': meta['episode_id'],
                    'step': step_idx,
                    'rgb_path': str(rgb_path),
                    'depth_path': str(depth_path) if depth_path.exists() else None,
                    'uv': uv,  # [u, v] normalized coordinates
                    'pixel': step_info.get('extra', {}).get('pixel', None),
                })
        
        print(f"Loaded {len(samples)} successful grasp samples from {self.root_dir}")
        return samples
    
    def _create_heatmap(self, uv: Tuple[float, float], size: int) -> torch.Tensor:
        """Create a Gaussian heatmap at the given UV coordinate."""
        u, v = uv  # Normalized coordinates [0, 1]
        
        # Convert to pixel coordinates in heatmap space
        cx = u * (size - 1)
        cy = v * (size - 1)
        
        # Create coordinate grids
        y_coords = torch.arange(size, dtype=torch.float32)
        x_coords = torch.arange(size, dtype=torch.float32)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Gaussian distribution
        heatmap = torch.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * self.sigma**2))
        
        # Normalize to [0, 1]
        heatmap = heatmap / (heatmap.max() + 1e-8)
        
        return heatmap.unsqueeze(0)  # [1, H, W]
    
    def _apply_augmentation(
        self, 
        image: Image.Image, 
        uv: Tuple[float, float]
    ) -> Tuple[torch.Tensor, Tuple[float, float]]:
        """Apply augmentation to image and transform UV coordinates accordingly."""
        u, v = uv
        
        # Random rotation (0-360 degrees)
        if self.augment_config.get('random_rotation', False):
            angle = random.uniform(0, 360)
            image = TF.rotate(image, angle, fill=0)
            
            # Rotate UV coordinates around center (0.5, 0.5)
            rad = np.radians(-angle)  # Negative because image rotation is counter-clockwise
            cos_a, sin_a = np.cos(rad), np.sin(rad)
            u_centered, v_centered = u - 0.5, v - 0.5
            u_new = cos_a * u_centered - sin_a * v_centered + 0.5
            v_new = sin_a * u_centered + cos_a * v_centered + 0.5
            u, v = u_new, v_new
        
        # Random crop
        if self.augment_config.get('random_crop', False):
            scale_range = self.augment_config.get('crop_scale', [0.8, 1.0])
            scale = random.uniform(*scale_range)
            
            orig_w, orig_h = image.size
            new_w = int(orig_w * scale)
            new_h = int(orig_h * scale)
            
            # Random crop position (ensure grasp point is in view)
            max_left = min(int(u * orig_w), orig_w - new_w)
            max_top = min(int(v * orig_h), orig_h - new_h)
            min_left = max(0, int(u * orig_w) - new_w + 1)
            min_top = max(0, int(v * orig_h) - new_h + 1)
            
            if max_left >= min_left and max_top >= min_top:
                left = random.randint(min_left, max_left)
                top = random.randint(min_top, max_top)
                
                image = TF.crop(image, top, left, new_h, new_w)
                image = TF.resize(image, (orig_h, orig_w))
                
                # Transform UV coordinates
                u = (u * orig_w - left) / new_w
                v = (v * orig_h - top) / new_h
        
        # Clamp UV to valid range
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
        
        # Color jitter
        if self.color_jitter is not None:
            image = self.color_jitter(image)
        
        # Convert to tensor
        image_tensor = TF.to_tensor(image)
        
        return image_tensor, (u, v)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load RGB image
        image = Image.open(sample['rgb_path']).convert('RGB')
        
        # Resize to target size
        image = TF.resize(image, (self.image_size, self.image_size))
        
        # Get UV coordinates
        uv = tuple(sample['uv'])
        
        # Apply augmentation
        if self.augment:
            image_tensor, uv = self._apply_augmentation(image, uv)
        else:
            image_tensor = TF.to_tensor(image)
        
        # Normalize for DINOv2
        image_tensor = self.normalize(image_tensor)
        
        # Create ground truth heatmap
        heatmap = self._create_heatmap(uv, self.heatmap_size)
        
        return {
            'image': image_tensor,  # [3, 224, 224]
            'heatmap': heatmap,      # [1, 16, 16]
            'uv': torch.tensor(uv, dtype=torch.float32),  # [2]
            'episode_id': sample['episode_id'],
        }


def create_dataloaders(
    config: Dict,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    
    root_dir = config['data']['root_dir']
    
    # Get all episode directories
    all_episodes = []
    for episode_dir in sorted(Path(root_dir).iterdir()):
        if not episode_dir.is_dir():
            continue
        meta_path = episode_dir / "meta.json"
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            if meta.get('outcome') == 'success':
                all_episodes.append(episode_dir.name)
    
    # Split into train and validation
    random.seed(seed)
    random.shuffle(all_episodes)
    
    split_idx = int(len(all_episodes) * config['data']['train_split'])
    train_episodes = all_episodes[:split_idx]
    val_episodes = all_episodes[split_idx:]
    
    print(f"Train episodes: {len(train_episodes)}, Val episodes: {len(val_episodes)}")
    
    # Create datasets
    train_dataset = GraspDataset(
        root_dir=root_dir,
        image_size=config['data']['image_size'],
        heatmap_size=config['data']['heatmap_size'],
        sigma=config['data']['sigma'],
        augment=True,
        augment_config=config['augmentation'],
        episode_ids=train_episodes,
    )
    
    val_dataset = GraspDataset(
        root_dir=root_dir,
        image_size=config['data']['image_size'],
        heatmap_size=config['data']['heatmap_size'],
        sigma=config['data']['sigma'],
        augment=False,
        episode_ids=val_episodes,
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True,
    )
    
    return train_loader, val_loader