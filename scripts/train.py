import argparse
import os
import random
import yaml
from pathlib import Path

import numpy as np
import torch

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import create_dataloaders
from models.policy import GraspDiffusionPolicy
from training.trainer import Trainer


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train grasp diffusion policy")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./outputs",
        help="Output directory"
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Override data directory from config"
    )
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override data directory if specified
    if args.data_dir:
        config['data']['root_dir'] = args.data_dir
    
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(output_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)
    
    print("=" * 60)
    print("Grasp Diffusion Policy Training")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Output: {args.output_dir}")
    print(f"Data: {config['data']['root_dir']}")
    print("=" * 60)
    
    # Create dataloaders
    print("\nLoading data...")
    train_loader, val_loader = create_dataloaders(config, seed=config.get('seed', 42))
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    print("\nInitializing model...")
    model = GraspDiffusionPolicy(config)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        output_dir=args.output_dir,
    )
    
    # Train
    print("\nStarting training...")
    trainer.train(resume_from=args.resume)


if __name__ == "__main__":
    main()