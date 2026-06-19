"""
Dataset Splitting Script for TrashType Image Classification
Creates stratified train/val/test splits (70%/15%/15%) with reproducibility
"""

import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import argparse

def create_dataset_splits(dataset_root, output_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """
    Create stratified train/val/test splits from dataset directory structure.
    
    Args:
        dataset_root: Path to TrashType_Image_Dataset directory
        output_dir: Path to save CSV split files
        train_ratio: Proportion of training data (default: 0.70)
        val_ratio: Proportion of validation data (default: 0.15)
        test_ratio: Proportion of test data (default: 0.15)
        random_seed: Random seed for reproducibility (default: 42)
    """
    
    # Verify ratios sum to 1.0
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Collect all image paths and labels
    data = []
    class_names = sorted([d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d))])
    
    print(f"Found {len(class_names)} classes: {class_names}")
    print("\nClass distribution:")
    
    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(dataset_root, class_name)
        image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"  {class_name}: {len(image_files)} images")
        
        for img_file in image_files:
            img_path = os.path.join(class_dir, img_file)
            data.append({
                'image_path': img_path,
                'class_name': class_name,
                'label_idx': label_idx
            })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    print(f"\nTotal images: {len(df)}")
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_ratio + test_ratio),
        stratify=df['class_name'],
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df['class_name'],
        random_state=random_seed
    )
    
    # Save to CSV
    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\nSplit summary:")
    print(f"  Train: {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%) -> {train_path}")
    print(f"  Val:   {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%) -> {val_path}")
    print(f"  Test:  {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%) -> {test_path}")
    
    # Print per-class distribution in each split
    print("\nPer-class distribution:")
    print(f"{'Class':<12} {'Train':<8} {'Val':<8} {'Test':<8} {'Total':<8}")
    print("-" * 50)
    for class_name in class_names:
        train_count = len(train_df[train_df['class_name'] == class_name])
        val_count = len(val_df[val_df['class_name'] == class_name])
        test_count = len(test_df[test_df['class_name'] == class_name])
        total_count = train_count + val_count + test_count
        print(f"{class_name:<12} {train_count:<8} {val_count:<8} {test_count:<8} {total_count:<8}")
    
    print("\n[SUCCESS] Dataset splits created successfully!")
    return train_df, val_df, test_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create train/val/test splits for TrashType dataset")
    parser.add_argument('--dataset_root', type=str, default='TrashType_Image_Dataset',
                        help='Path to dataset root directory')
    parser.add_argument('--output_dir', type=str, default='data_splits',
                        help='Directory to save CSV split files')
    parser.add_argument('--train_ratio', type=float, default=0.70,
                        help='Training set ratio (default: 0.70)')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                        help='Validation set ratio (default: 0.15)')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                        help='Test set ratio (default: 0.15)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    create_dataset_splits(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed
    )
