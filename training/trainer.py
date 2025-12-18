import os
import time
import sys
from pathlib import Path
from typing import Dict, Optional


import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class Trainer:
    """Trainer for grasp diffusion policy."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        output_dir: str = "./outputs",
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device(config.get('device', 'cuda'))
        self.model = self.model.to(self.device)
        
        # Training config
        train_cfg = config['training']
        self.epochs = train_cfg['epochs']
        self.gradient_clip = train_cfg['gradient_clip']
        self.log_interval = train_cfg['log_interval']
        self.save_interval = train_cfg['save_interval']
        self.eval_interval = train_cfg['eval_interval']
        
        # Optimizer
        # Only train adapter and unet (backbone is frozen)
        trainable_params = [
            {'params': model.adapter.parameters()},
            {'params': model.unet.parameters()},
        ]
        self.optimizer = AdamW(
            trainable_params,
            lr=train_cfg['learning_rate'],
            weight_decay=train_cfg['weight_decay'],
        )
        
        # Learning rate scheduler with warmup
        warmup_steps = train_cfg['warmup_steps']
        total_steps = len(train_loader) * self.epochs
        
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-6,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
        
        # Tensorboard
        self.writer = SummaryWriter(self.output_dir / "logs")
        
        # State
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            images = batch['image'].to(self.device)
            heatmaps = batch['heatmap'].to(self.device)
            
            # Forward pass
            outputs = self.model(images, heatmaps)
            loss = outputs['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clip
                )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            self.global_step += 1
            
            if self.global_step % self.log_interval == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar(
                    'train/lr', self.scheduler.get_last_lr()[0], self.global_step
                )
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        total_distance = 0.0
        num_samples = 0
        
        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch['image'].to(self.device)
            heatmaps = batch['heatmap'].to(self.device)
            gt_uv = batch['uv'].to(self.device)
            
            # Compute loss
            outputs = self.model(images, heatmaps)
            total_loss += outputs['loss'].item() * images.shape[0]
            
            # Generate heatmaps and compute distance
            pred_heatmaps = self.model.generate(images)
            pred_uv = self.model.get_grasp_point(pred_heatmaps)
            
            # Euclidean distance in UV space
            distance = torch.norm(pred_uv - gt_uv, dim=-1)
            total_distance += distance.sum().item()
            num_samples += images.shape[0]
        
        metrics = {
            'val_loss': total_loss / num_samples,
            'val_uv_distance': total_distance / num_samples,
        }
        
        return metrics
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config,
            'best_val_loss': self.best_val_loss,
        }
        
        # Save latest
        torch.save(checkpoint, self.output_dir / "checkpoint_latest.pt")
        
        # Save periodic
        if epoch % self.save_interval == 0:
            torch.save(checkpoint, self.output_dir / f"checkpoint_epoch{epoch}.pt")
        
        # Save best
        if is_best:
            torch.save(checkpoint, self.output_dir / "checkpoint_best.pt")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        return checkpoint['epoch']
    
    def train(self, resume_from: Optional[str] = None):
        """Full training loop."""
        start_epoch = 0
        
        if resume_from:
            start_epoch = self.load_checkpoint(resume_from) + 1
            print(f"Resuming from epoch {start_epoch}")
        
        for epoch in range(start_epoch, self.epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch}: train_loss = {train_loss:.4f}")
            
            # Validate
            if epoch % self.eval_interval == 0 or epoch == self.epochs - 1:
                metrics = self.validate()
                
                for key, value in metrics.items():
                    self.writer.add_scalar(key, value, epoch)
                
                print(f"  val_loss = {metrics['val_loss']:.4f}, "
                      f"val_uv_distance = {metrics['val_uv_distance']:.4f}")
                
                # Save best model
                is_best = metrics['val_loss'] < self.best_val_loss
                if is_best:
                    self.best_val_loss = metrics['val_loss']
                
                self.save_checkpoint(epoch, is_best)
            else:
                self.save_checkpoint(epoch)
        
        self.writer.close()
        print("Training completed!")
