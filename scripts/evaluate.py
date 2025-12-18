
import argparse
import yaml
from pathlib import Path

import torch
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
# 添加项目根目录到 sys.path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import create_dataloaders
from models.policy import GraspDiffusionPolicy
from evaluation.metrics import evaluate_model
from utils.visualization import visualize_batch


def main():
    parser = argparse.ArgumentParser(description="Evaluate grasp diffusion policy")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./eval_outputs",
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--num_vis", type=int, default=16,
        help="Number of samples to visualize"
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Override data directory"
    )
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    config = checkpoint['config']
    
    if args.data_dir:
        config['data']['root_dir'] = args.data_dir
    
    device = torch.device(config.get('device', 'cuda') if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create dataloader (validation set)
    _, val_loader = create_dataloaders(config)
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Create model and load weights
    model = GraspDiffusionPolicy(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Run evaluation
    print("\nRunning evaluation...")
    metrics = evaluate_model(
        model=model,
        dataloader=val_loader,
        device=device,
        thresholds=[0.05, 0.1, 0.15, 0.2],
    )
    
    print("\n" + "=" * 40)
    print("Evaluation Results")
    print("=" * 40)
    for key, value in metrics.items():
        if 'success_rate' in key:
            print(f"{key}: {value * 100:.2f}%")
        else:
            print(f"{key}: {value:.4f}")
    print("=" * 40)
    
    # Save metrics
    with open(output_dir / "metrics.yaml", 'w') as f:
        yaml.dump(metrics, f)
    
    # Visualize samples
    print(f"\nGenerating visualizations ({args.num_vis} samples)...")
    
    # Get a batch for visualization
    vis_batch = next(iter(val_loader))
    visualize_batch(
        model=model,
        batch=vis_batch,
        device=device,
        output_dir=output_dir / "visualizations",
        num_samples=args.num_vis,
    )
    
    print(f"Visualizations saved to: {output_dir / 'visualizations'}")
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()