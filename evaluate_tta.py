"""
Test-Time Augmentation (TTA) Evaluation
Applies multiple augmentations at inference and averages predictions
Expected improvement: +1-2% accuracy over baseline
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import pandas as pd
from PIL import Image
import numpy as np
from pathlib import Path
import argparse
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

class TTADataset(Dataset):
    """Dataset with multiple augmentation views per image"""
    
    def __init__(self, csv_file, img_dir, num_augmentations=5):
        self.data = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.num_augmentations = num_augmentations
        
        # Define multiple augmentation transforms
        self.tta_transforms = [
            # Original (center crop)
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Horizontal flip
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Rotation +10 degrees
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomRotation(degrees=(10, 10)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Rotation -10 degrees
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomRotation(degrees=(-10, -10)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Slight zoom (resize to 280 then crop)
            transforms.Compose([
                transforms.Resize(280),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Color jitter
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            # Flip + Rotation
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.RandomRotation(degrees=(5, 5)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        ]
        
        # Use only the requested number of augmentations
        self.tta_transforms = self.tta_transforms[:num_augmentations]
        
        # Class mapping
        self.classes = sorted(self.data['class_name'].unique())
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = Path(row['image_path'])
        image = Image.open(img_path).convert('RGB')
        label = self.class_to_idx[row['class_name']]
        
        # Apply all TTA transforms
        augmented_images = []
        for transform in self.tta_transforms:
            augmented_images.append(transform(image))
        
        # Stack into tensor: [num_augmentations, C, H, W]
        augmented_images = torch.stack(augmented_images)
        
        return augmented_images, label, row['filename']


def load_model(checkpoint_path, arch, num_classes, device):
    """Load trained model from checkpoint"""
    
    # Create model
    if arch == 'resnet50':
        model = models.resnet50(pretrained=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch == 'vit_b_16':
        model = models.vit_b_16(pretrained=False)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def evaluate_with_tta(model, dataloader, device, num_augmentations):
    """Evaluate model with Test-Time Augmentation"""
    
    all_preds = []
    all_labels = []
    all_filenames = []
    
    print(f"\nEvaluating with {num_augmentations} augmentations per image...")
    print("="*70)
    
    with torch.no_grad():
        for batch_idx, (images, labels, filenames) in enumerate(dataloader):
            # images shape: [batch_size, num_augmentations, C, H, W]
            batch_size = images.size(0)
            
            # Reshape to [batch_size * num_augmentations, C, H, W]
            images = images.view(-1, images.size(2), images.size(3), images.size(4))
            images = images.to(device)
            
            # Get predictions for all augmented versions
            outputs = model(images)  # [batch_size * num_augmentations, num_classes]
            
            # Reshape back to [batch_size, num_augmentations, num_classes]
            outputs = outputs.view(batch_size, num_augmentations, -1)
            
            # Average predictions across augmentations
            avg_outputs = outputs.mean(dim=1)  # [batch_size, num_classes]
            
            # Get final predictions
            _, preds = torch.max(avg_outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_filenames.extend(filenames)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {(batch_idx + 1) * batch_size}/{len(dataloader.dataset)} images")
    
    return np.array(all_preds), np.array(all_labels), all_filenames


def main():
    parser = argparse.ArgumentParser(description='Evaluate model with Test-Time Augmentation')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--arch', type=str, default='efficientnet_b0', 
                        choices=['resnet50', 'efficientnet_b0', 'vit_b_16'])
    parser.add_argument('--data_dir', type=str, default='TrashType_Image_Dataset')
    parser.add_argument('--test_csv', type=str, default='data_splits/test.csv')
    parser.add_argument('--num_augmentations', type=int, default=5, 
                        help='Number of augmentations per image (1-7)')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size (reduce if memory issues)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading test dataset with {args.num_augmentations} augmentations per image...")
    test_dataset = TTADataset(args.test_csv, args.data_dir, num_augmentations=args.num_augmentations)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                             num_workers=0, pin_memory=False)
    
    classes = test_dataset.classes
    num_classes = len(classes)
    
    print(f"Classes: {classes}")
    print(f"Test set: {len(test_dataset)} images")
    print(f"Augmentations per image: {args.num_augmentations}")
    print(f"Total predictions per image: {args.num_augmentations}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = load_model(args.checkpoint, args.arch, num_classes, device)
    
    # Evaluate with TTA
    predictions, labels, filenames = evaluate_with_tta(model, test_loader, device, args.num_augmentations)
    
    # Calculate accuracy
    accuracy = accuracy_score(labels, predictions)
    
    print("\n" + "="*70)
    print(f"Test Accuracy with TTA ({args.num_augmentations} augs): {accuracy*100:.2f}%")
    print("="*70)
    
    # Classification report
    report = classification_report(labels, predictions, target_names=classes, digits=4)
    print("\nClassification Report:")
    print(report)
    
    # Save classification report
    checkpoint_name = Path(args.checkpoint).stem
    report_path = f"research_docs/reports/classification_report_{checkpoint_name}_tta{args.num_augmentations}.txt"
    Path("research_docs/reports").mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write(f"Classification Report - {checkpoint_name} with TTA ({args.num_augmentations} augmentations)\n")
        f.write(f"Overall Accuracy: {accuracy*100:.2f}%\n")
        f.write("="*70 + "\n\n")
        f.write(report)
    
    print(f"\nClassification report saved to: {report_path}")
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - {checkpoint_name} with TTA ({args.num_augmentations} augs)\nAccuracy: {accuracy*100:.2f}%')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    cm_path = f"plots/confusion_matrix_{checkpoint_name}_tta{args.num_augmentations}.png"
    Path("plots").mkdir(exist_ok=True)
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {cm_path}")
    
    print("\n[SUCCESS] TTA Evaluation completed!")
    
    # Compare with baseline (if available)
    baseline_report_path = f"research_docs/reports/classification_report_{checkpoint_name}.txt"
    if Path(baseline_report_path).exists():
        with open(baseline_report_path, 'r') as f:
            for line in f:
                if 'Overall Accuracy:' in line:
                    baseline_acc = float(line.split(':')[1].strip().rstrip('%'))
                    improvement = accuracy * 100 - baseline_acc
                    print(f"\n{'='*70}")
                    print(f"Baseline Accuracy: {baseline_acc:.2f}%")
                    print(f"TTA Accuracy:      {accuracy*100:.2f}%")
                    print(f"Improvement:       +{improvement:.2f}%")
                    print(f"{'='*70}")
                    break


if __name__ == "__main__":
    main()
