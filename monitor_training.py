"""
Training Monitor Script
Check status of all model training and checkpoints
"""

import os
from pathlib import Path

def check_training_status():
    """Check status of all baseline model training"""
    
    checkpoint_dir = Path("checkpoints")
    
    print("=" * 70)
    print("TRAINING STATUS MONITOR")
    print("=" * 70)
    
    models = {
        "ResNet-50": "resnet50_baseline.pth",
        "EfficientNet-B0": "efficientnet_b0_baseline.pth",
        "ViT-B/16": "vit_b_16_baseline.pth"
    }
    
    print("\nBaseline Models:")
    print("-" * 70)
    
    for model_name, checkpoint_file in models.items():
        checkpoint_path = checkpoint_dir / checkpoint_file
        
        if checkpoint_path.exists():
            size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
            print(f"✓ {model_name:<20} COMPLETE ({size_mb:.1f} MB)")
        else:
            print(f"✗ {model_name:<20} PENDING")
    
    print("\n" + "=" * 70)
    
    # Check data splits
    print("\nData Splits:")
    print("-" * 70)
    
    splits = {
        "Train": "data_splits/train.csv",
        "Validation": "data_splits/val.csv",
        "Test": "data_splits/test.csv",
        "Few-shot 10%": "data_splits/train_fewshot_10p.csv",
        "Few-shot 20%": "data_splits/train_fewshot_20p.csv"
    }
    
    for split_name, split_file in splits.items():
        if Path(split_file).exists():
            with open(split_file) as f:
                lines = len(f.readlines()) - 1  # Subtract header
            print(f"✓ {split_name:<20} {lines:>5} images")
        else:
            print(f"✗ {split_name:<20} MISSING")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    check_training_status()
