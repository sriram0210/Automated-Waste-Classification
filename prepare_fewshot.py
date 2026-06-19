"""
Few-Shot Dataset Preparation Script
Creates 10% and 20% stratified subsets of training data
"""

import os
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

def create_fewshot_split(train_csv, output_dir, percentage, random_seed=42):
    """
    Create stratified few-shot split from training data
    
    Args:
        train_csv: Path to original training CSV
        output_dir: Directory to save few-shot CSV
        percentage: Percentage of data to sample (e.g., 10 for 10%)
        random_seed: Random seed for reproducibility
    """
    
    # Load training data
    train_df = pd.read_csv(train_csv)
    
    print(f"Original training set: {len(train_df)} images")
    print(f"Creating {percentage}% stratified subset...")
    
    # Stratified sampling
    fewshot_df, _ = train_test_split(
        train_df,
        train_size=percentage / 100.0,
        stratify=train_df['class_name'],
        random_state=random_seed
    )
    
    # Save few-shot split
    output_path = os.path.join(output_dir, f'train_fewshot_{percentage}p.csv')
    fewshot_df.to_csv(output_path, index=False)
    
    print(f"\nFew-shot split created: {len(fewshot_df)} images ({len(fewshot_df)/len(train_df)*100:.1f}%)")
    print(f"Saved to: {output_path}")
    
    # Print per-class distribution
    print("\nPer-class distribution:")
    print(f"{'Class':<12} {'Original':<10} {'Few-shot':<10} {'Percentage':<12}")
    print("-" * 50)
    
    class_names = sorted(train_df['class_name'].unique())
    for class_name in class_names:
        orig_count = len(train_df[train_df['class_name'] == class_name])
        fewshot_count = len(fewshot_df[fewshot_df['class_name'] == class_name])
        pct = fewshot_count / orig_count * 100
        print(f"{class_name:<12} {orig_count:<10} {fewshot_count:<10} {pct:.1f}%")
    
    print("\n[SUCCESS] Few-shot split created!")
    return fewshot_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create few-shot training splits")
    parser.add_argument('--train_csv', type=str, default='data_splits/train.csv',
                        help='Path to original training CSV file')
    parser.add_argument('--output_dir', type=str, default='data_splits',
                        help='Directory to save few-shot CSV files')
    parser.add_argument('--percentages', type=int, nargs='+', default=[10, 20],
                        help='Percentages to create (default: 10 20)')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create few-shot splits for each percentage
    for percentage in args.percentages:
        print(f"\n{'='*60}")
        print(f"Creating {percentage}% few-shot split")
        print(f"{'='*60}")
        create_fewshot_split(
            train_csv=args.train_csv,
            output_dir=args.output_dir,
            percentage=percentage,
            random_seed=args.random_seed
        )
